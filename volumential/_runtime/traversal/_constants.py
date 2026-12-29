# SPDX-License-Identifier: MIT
"""Constants, Morton encoding LUTs, and stencil offset tables for traversal."""

from __future__ import annotations

import itertools
from functools import lru_cache
from typing import Literal

import numpy as np


TraversalMode = Literal[
    "colleague",
    "cooperative_dual_tree",
    "implicit_morton",
    "dual_tree",
    "explicit_csr",
    "auto",
]
ResolvedTraversalMode = Literal[
    "colleague",
    "cooperative_dual_tree",
    "implicit_morton",
    "dual_tree",
    "explicit_csr",
]

# {{{ Constants & lookup tables for bit-free Morton encoding and stencil offsets

_MAX_LEVEL_2D = 28
_MAX_LEVEL_3D = 19
_LEVEL_MULTIPLIER = 32
_POW2_TABLE_LEN = 32
_POW2_DIFF_OFFSET = 32
_POW2_DIFF_LEN = 64


def _check_dim(dim: int) -> int:
    """Validate that *dim* is 2 or 3 and return it as an ``int``."""
    d = int(dim)
    if d not in (2, 3):
        raise ValueError(f"unsupported dim={dim!r}; expected 2 or 3")
    return d


@lru_cache(maxsize=2)
def _morton_dilation_lut(dim: int) -> np.ndarray:
    """Return a 256-entry int64 bit-dilation lookup table for 2D or 3D Morton."""
    d = _check_dim(dim)
    lut = np.zeros(256, dtype=np.int64)
    for val in range(256):
        out = 0
        for bit in range(8):
            if (val >> bit) & 1:
                out |= 1 << (d * bit)
        lut[val] = out
    return lut


@lru_cache(maxsize=1)
def _pow2_table() -> np.ndarray:
    """Return int64 powers of two ``2**k`` for ``k in 0..31``."""
    return np.int64(1) << np.arange(_POW2_TABLE_LEN, dtype=np.int64)


@lru_cache(maxsize=1)
def _pow2_diff_table() -> np.ndarray:
    """Return int64 symmetric ``2**abs(k - 32)`` table of length 64.

    Indexing ``pow2_diff[32 + (ls - lt)]`` is unconditionally in bounds for any
    ``ls, lt in Fin[30]`` without branch-dependent bounds reasoning.
    """
    ks = np.abs(np.arange(_POW2_DIFF_LEN, dtype=np.int64) - _POW2_DIFF_OFFSET)
    return np.int64(1) << np.minimum(ks, 29)


@lru_cache(maxsize=2)
def _div_mod_luts(dim: int) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(div_lut, mod_lut)`` of shape ``(max_ch + 1, max_ch**2)``."""
    max_ch = 1 << _check_dim(dim)
    max_ch2 = max_ch * max_ch
    div_lut = np.zeros((max_ch + 1, max_ch2), dtype=np.int32)
    mod_lut = np.zeros((max_ch + 1, max_ch2), dtype=np.int32)
    ks = np.arange(max_ch2, dtype=np.int32)
    for cs in range(1, max_ch + 1):
        div_lut[cs] = np.minimum(ks // cs, max_ch - 1)
        mod_lut[cs] = ks % cs
    return div_lut, mod_lut


@lru_cache(maxsize=2)
def list1_case_specs_for_dim(dim: int) -> tuple[tuple[int, tuple[int, ...]], ...]:
    """Return ordered ``(dlev, offset)`` case specifications for 2:1 List 1.

    Order:
    1. Same-level colleagues (``dlev == 0``): ``3**dim`` offsets in
       ``{-1, 0, 1}**dim``.
    2. Coarser touching neighbors (``dlev == -1``): ``3**dim - 1`` non-zero
       parent-colleague offsets in ``{-1, 0, 1}**dim``.
    3. Finer touching neighbors (``dlev == +1``): ``4**dim - 2**dim`` fine
       child offsets in ``{-1, 0, 1, 2}**dim \\ {0, 1}**dim``.
    """
    d = _check_dim(dim)
    same = [(0, off) for off in itertools.product((-1, 0, 1), repeat=d)]
    coarser = [
        (-1, off) for off in itertools.product((-1, 0, 1), repeat=d) if any(off)
    ]
    finer = [
        (1, off)
        for off in itertools.product((-1, 0, 1, 2), repeat=d)
        if not all(0 <= v <= 1 for v in off)
    ]
    return tuple(same + coarser + finer)


@lru_cache(maxsize=2)
def _list2_offset_table(dim: int) -> np.ndarray:
    """Return int32 List-2 offset table of shape ``(2**dim, 6**dim - 3**dim, dim)``.

    For a box at integer coordinate ``c_t`` with child parity
    ``p = c_t % 2``, every same-level well-separated cousin (List 2 under
    ``well_sep_is_n_away == 1``) has coordinate
    ``c_s = c_t + table[par_idx, slot]``.
    """
    d = _check_dim(dim)
    n_par = 1 << d
    n_slots = (6**d) - (3**d)
    table = np.zeros((n_par, n_slots, d), dtype=np.int32)
    dp_all = tuple(itertools.product((-1, 0, 1), repeat=d))
    q_all = tuple(itertools.product((0, 1), repeat=d))
    for p in itertools.product((0, 1), repeat=d):
        pidx = sum(p[ax] << ax for ax in range(d))
        offs = [
            tuple(2 * dp[ax] + q[ax] - p[ax] for ax in range(d))
            for dp in dp_all
            for q in q_all
            if max(abs(2 * dp[ax] + q[ax] - p[ax]) for ax in range(d)) >= 2
        ]
        table[pidx] = np.asarray(offs, dtype=np.int32)
    return table


@lru_cache(maxsize=2)
def _list3_fine_offsets(dim: int) -> np.ndarray:
    """Return int64 fine-child offsets ``w in {-2..3}**d \\ {-1..2}**d``."""
    d = _check_dim(dim)
    offs = [
        off
        for off in itertools.product(range(-2, 4), repeat=d)
        if not all(-1 <= v <= 2 for v in off)
    ]
    return np.asarray(offs, dtype=np.int64)


@lru_cache(maxsize=2)
def _list4_parent_offsets(dim: int) -> np.ndarray:
    """Return int64 non-zero parent-colleague offsets in ``{-1, 0, 1}**d``."""
    d = _check_dim(dim)
    offs = [off for off in itertools.product((-1, 0, 1), repeat=d) if any(off)]
    return np.asarray(offs, dtype=np.int64)


def _hash_key_np(keys: np.ndarray, capacity: int) -> np.ndarray:
    """Compute overflow-free Knuth-folded hash slots matching the Loopty kernel."""
    k = np.asarray(keys, dtype=np.int64)
    c0 = k & np.int64(0xFFFF)
    c1 = (k >> np.int64(16)) & np.int64(0xFFFF)
    c2 = (k >> np.int64(32)) & np.int64(0xFFFF)
    mixed = c0 * np.int64(40503) + c1 * np.int64(25013) + c2 * np.int64(15731)
    cap = int(capacity)
    if cap > 0 and (cap & (cap - 1)) == 0:
        return mixed & np.int64(cap - 1)
    return mixed % np.int64(cap)


def _encode_morton_np(
    coords: np.ndarray,
    levels: np.ndarray,
    dim: int,
) -> np.ndarray:
    """Encode integer grid coordinates and levels into packed int64 Morton keys."""
    d = _check_dim(dim)
    if coords.shape[0] == 0:
        return np.empty(0, dtype=np.int64)
    lut = _morton_dilation_lut(d)
    lv = np.asarray(levels, dtype=np.int64)
    axes = tuple(np.asarray(coords[:, ax], dtype=np.int64) for ax in range(d))
    max_c = int(coords.max())
    if max_c < 256:
        code = lut[axes[0]] | (lut[axes[1]] << np.int64(1))
        if d == 3:
            code = code | (lut[axes[2]] << np.int64(2))
        return (code << np.int64(5)) | lv
    n_bytes = 2 if max_c < 65536 else (4 if d == 2 else 3)
    code = np.zeros(coords.shape[0], dtype=np.int64)
    for b in range(n_bytes):
        sh = np.int64(8 * b)
        c0 = (axes[0] >> sh) & 255 if b else (axes[0] & 255)
        chunk = lut[c0]
        for ax in range(1, d):
            ca = (axes[ax] >> sh) & 255 if b else (axes[ax] & 255)
            chunk = chunk | (lut[ca] << np.int64(ax))
        code = chunk if b == 0 else (code | (chunk << np.int64(8 * d * b)))
    return (code << np.int64(5)) | lv
