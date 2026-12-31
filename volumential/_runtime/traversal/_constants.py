# SPDX-License-Identifier: MIT
"""Constants, canonical Morton codecs, and stencil offset tables for traversal."""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Literal

import numpy as np


TraversalMode = Literal[
    "colleague", "cooperative_dual_tree", "implicit_morton",
    "dual_tree", "explicit_csr", "auto",
]
ResolvedTraversalMode = Literal[
    "colleague", "cooperative_dual_tree", "implicit_morton",
    "dual_tree", "explicit_csr",
]

_MAX_LEVEL_2D, _MAX_LEVEL_3D = 28, 19
MAX_MORTON_LEVEL_2D, MAX_MORTON_LEVEL_3D = 31, 21
_LEVEL_MULTIPLIER, _POW2_TABLE_LEN = 32, 32
_POW2_DIFF_OFFSET, _POW2_DIFF_LEN = 32, 64


def _check_dim(dim: int) -> int:
    """Validate that *dim* is 2 or 3 and return it as an ``int``."""
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    return d


@lru_cache(maxsize=2)
def _morton_dilation_lut(dim: int) -> np.ndarray:
    """Return a 256-entry int64 bit-dilation LUT for 2D or 3D Morton keys."""
    d = _check_dim(dim)
    lut = np.zeros(256, dtype=np.int64)
    for val in range(256):
        lut[val] = sum((1 << (d * b)) for b in range(8) if (val >> b) & 1)
    return lut


@lru_cache(maxsize=2)
def _morton_compact_lut_u64(dim: int) -> np.ndarray:
    """Return a uint64 bit-compaction LUT inverting ``dim``-strided bits."""
    d = _check_dim(dim)
    bits = 8 if d == 2 else 9
    n_out = bits // d
    lut = np.zeros(1 << bits, dtype=np.uint64)
    for val in range(1 << bits):
        lut[val] = sum((1 << b) for b in range(n_out) if (val >> (d * b)) & 1)
    return lut


def _check_dim_level(dim: int, level: int | None) -> tuple[int, int]:
    """Validate *dim* and optional *level* against int64 Morton bounds."""
    d = _check_dim(dim)
    max_lev = MAX_MORTON_LEVEL_2D if d == 2 else MAX_MORTON_LEVEL_3D
    if level is not None and not (0 <= int(level) <= max_lev):
        raise ValueError(f"level={level} out of int64 Morton range [0, {max_lev}]")
    return d, max_lev if level is None else int(level)


def encode_morton_level_i64(
    coords: np.ndarray, dim: int, level: int | None = None
) -> np.ndarray:
    """Encode ``(N, dim)`` grid coordinates into signed ``int64`` Morton keys."""
    d, eff_lev = _check_dim_level(dim, level)
    arr = np.asarray(coords, dtype=np.int64)
    if arr.ndim != 2 or arr.shape[1] != d:
        raise ValueError(f"coords must have shape (N, {d}), got {arr.shape!r}")
    if arr.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    if int(arr.min()) < 0:
        raise ValueError("Morton coordinates must be non-negative")
    if int(arr.max()) >= (1 << eff_lev):
        raise OverflowError(
            f"coordinate exceeds limit {(1 << eff_lev) - 1} for {d}D Morton"
        )
    lut = _morton_dilation_lut(d).astype(np.uint64, copy=False)
    u, code = arr.astype(np.uint64, copy=False), np.zeros(arr.shape[0], np.uint64)
    for b in range(max(1, (eff_lev + 7) // 8)):
        sh = np.uint64(8 * b)
        chunk = lut[(u[:, 0] >> sh) & np.uint64(255)]
        for ax in range(1, d):
            chunk |= lut[(u[:, ax] >> sh) & np.uint64(255)] << np.uint64(ax)
        code |= chunk << np.uint64(8 * d * b)
    return np.ascontiguousarray(code.astype(np.int64, copy=False))


def decode_morton_level_i64(
    keys: np.ndarray, dim: int, level: int | None = None
) -> np.ndarray:
    """Decode signed ``int64`` Morton keys back to ``(N, dim)`` coords."""
    d, eff_lev = _check_dim_level(dim, level)
    c = np.asarray(keys, dtype=np.int64)
    if c.ndim != 1:
        raise ValueError(f"keys must be 1D, got shape {c.shape!r}")
    if c.size == 0:
        return np.empty((0, d), dtype=np.int64)
    if int(c.min()) < 0:
        raise ValueError("Morton keys must be non-negative")
    u, lut = c.astype(np.uint64, copy=False), _morton_compact_lut_u64(d)
    bits = 8 if d == 2 else 9
    step, mask = bits // d, np.uint64((1 << bits) - 1)
    out = np.zeros((c.size, d), dtype=np.uint64)
    for k in range(max(1, (eff_lev + step - 1) // step)):
        sh_in, sh_out = np.uint64(bits * k), np.uint64(step * k)
        for ax in range(d):
            out[:, ax] |= lut[(u >> (sh_in + np.uint64(ax))) & mask] << sh_out
    return np.ascontiguousarray(out.astype(np.int64, copy=False))


def morton_superbox_leaf_range_i64(
    super_idx: int, *, level: int, l_cut: int, dim: int
) -> tuple[int, int]:
    """Return ``(leaf_start_i64, leaf_end_i64)`` for Morton super-box *super_idx*."""
    d = _check_dim(dim)
    if not (0 <= int(l_cut) <= int(level)):
        raise ValueError(f"require 0 <= l_cut <= level, got {l_cut}, {level}")
    n_super, s = 1 << (d * int(l_cut)), int(super_idx)
    if not (0 <= s < n_super):
        raise ValueError(f"super_idx={s} out of range [0, {n_super})")
    lps = 1 << (d * (int(level) - int(l_cut)))
    return s * lps, (s + 1) * lps


@lru_cache(maxsize=1)
def _pow2_table() -> np.ndarray:
    """Return int64 powers of two ``2**k`` for ``k in 0..31``."""
    return np.int64(1) << np.arange(_POW2_TABLE_LEN, dtype=np.int64)


@lru_cache(maxsize=1)
def _pow2_diff_table() -> np.ndarray:
    """Return int64 symmetric ``2**abs(k - 32)`` table of length 64."""
    ks = np.abs(np.arange(_POW2_DIFF_LEN, dtype=np.int64) - _POW2_DIFF_OFFSET)
    return np.int64(1) << np.minimum(ks, 29)


@lru_cache(maxsize=2)
def _div_mod_luts(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(div_lut, mod_lut)`` of shape ``(max_ch + 1, max_ch**2)``."""
    mc = 1 << _check_dim(dim)
    ks = np.arange(mc * mc, dtype=np.int32)
    div_l = np.zeros((mc + 1, mc * mc), dtype=np.int32)
    mod_l = np.zeros((mc + 1, mc * mc), dtype=np.int32)
    for cs in range(1, mc + 1):
        div_l[cs], mod_l[cs] = np.minimum(ks // cs, mc - 1), ks % cs
    return div_l, mod_l


@lru_cache(maxsize=2)
def list1_case_specs_for_dim(dim: int) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Return ordered ``(dlev, offset)`` case specifications for 2:1 List 1."""
    d = _check_dim(dim)
    same = [(0, o) for o in itertools.product((-1, 0, 1), repeat=d)]
    coarser = [(-1, o) for o in itertools.product((-1, 0, 1), repeat=d) if any(o)]
    finer = [
        (1, o)
        for o in itertools.product((-1, 0, 1, 2), repeat=d)
        if not all(0 <= v <= 1 for v in o)
    ]
    return tuple(same + coarser + finer)


@lru_cache(maxsize=2)
def _list2_offset_table(dim: int) -> np.ndarray:
    """Return int32 List-2 offset table of shape ``(2**d, 6**d - 3**d, d)``."""
    d = _check_dim(dim)
    tbl = np.zeros((1 << d, (6**d) - (3**d), d), dtype=np.int32)
    dp_all = tuple(itertools.product((-1, 0, 1), repeat=d))
    q_all = tuple(itertools.product((0, 1), repeat=d))
    for p in itertools.product((0, 1), repeat=d):
        pidx = sum(p[a] << a for a in range(d))
        tbl[pidx] = np.asarray(
            [
                tuple(2 * dp[a] + q[a] - p[a] for a in range(d))
                for dp in dp_all
                for q in q_all
                if max(abs(2 * dp[a] + q[a] - p[a]) for a in range(d)) >= 2
            ],
            dtype=np.int32,
        )
    return tbl


@lru_cache(maxsize=2)
def _list3_fine_offsets(dim: int) -> np.ndarray:
    """Return int64 fine-child offsets ``w in {-2..3}**d \\ {-1..2}**d``."""
    d = _check_dim(dim)
    return np.asarray(
        [
            o
            for o in itertools.product(range(-2, 4), repeat=d)
            if not all(-1 <= v <= 2 for v in o)
        ],
        dtype=np.int64,
    )


@lru_cache(maxsize=2)
def _list4_parent_offsets(dim: int) -> np.ndarray:
    """Return int64 non-zero parent-colleague offsets in ``{-1, 0, 1}**d``."""
    d = _check_dim(dim)
    return np.asarray(
        [o for o in itertools.product((-1, 0, 1), repeat=d) if any(o)],
        dtype=np.int64,
    )


def _hash_key_np(keys: np.ndarray, capacity: int) -> np.ndarray:
    """Compute overflow-free Knuth-folded hash slots matching Loopty kernel."""
    k = np.asarray(keys, dtype=np.int64)
    mixed = (
        (k & np.int64(0xFFFF)) * np.int64(40503)
        + ((k >> np.int64(16)) & np.int64(0xFFFF)) * np.int64(25013)
        + ((k >> np.int64(32)) & np.int64(0xFFFF)) * np.int64(15731)
    )
    cap = int(capacity)
    return (
        mixed & np.int64(cap - 1)
        if cap > 0 and (cap & (cap - 1)) == 0
        else mixed % np.int64(cap)
    )


def _encode_morton_np(
    coords: np.ndarray, levels: np.ndarray, dim: int
) -> np.ndarray:
    """Encode integer grid coordinates and levels into packed int64 keys."""
    d = _check_dim(dim)
    if coords.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    lut = _morton_dilation_lut(d)
    lv = np.asarray(levels, dtype=np.int64)
    axes = tuple(np.asarray(coords[:, a], dtype=np.int64) for a in range(d))
    max_c = int(coords.max())
    n_bytes = 1 if max_c < 256 else (2 if max_c < 65536 else (4 if d == 2 else 3))
    code = np.zeros(coords.shape[0], dtype=np.int64)
    for b in range(n_bytes):
        sh = np.int64(8 * b)
        chunk = lut[(axes[0] >> sh) & 255 if b else (axes[0] & 255)]
        for ax in range(1, d):
            ca = (axes[ax] >> sh) & 255 if b else (axes[ax] & 255)
            chunk = chunk | (lut[ca] << np.int64(ax))
        code = chunk if b == 0 else (code | (chunk << np.int64(8 * d * b)))
    return (code << np.int64(5)) | lv
