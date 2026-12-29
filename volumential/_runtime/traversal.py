# SPDX-License-Identifier: MIT
"""Decoupled, multi-mode native FMM tree traversal (Layer 0 runtime module).

Provides a zero-``boxtree`` native traversal stack supporting and blending
three CPU/GPU interaction-list strategies under one unified API:

1. ``"implicit_morton"``: Compact open-addressing Morton hash table with
   on-the-fly :math:`O(1)` List-1/List-2/List-3/List-4 queries and a
   per-case active-pair compactor (one stencil case at a time, avoiding
   whole-tree CSR storage).
2. ``"dual_tree"``: Zero-CSR top-down level-synchronous dual-tree traversal
   (Bonsai / jzfmm style) that handles arbitrary deeply unbalanced non-2:1
   adaptive trees (``max_level_jump >= 2``).
3. ``"explicit_csr"``: Dense case-grouped CSR built directly from the native
   Morton hash table (or dual-tree traversal when non-2:1) for small
   multi-RHS / iterative workloads without ``boxtree.FMMTraversalBuilder``.
4. ``"auto"``: Automatic mode selection and blending based on tree balance,
   box count, multi-RHS reuse hint, and VRAM budget, paired with out-of-core
   Morton subtree halo extraction.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Literal

import numpy as np
from loopty import (
    Arr,
    Const,
    Fin,
    Int,
    Nat,
    Rows,
    Schedule,
    dims,
    kernel,
    reduce_max,
)

from volumential._runtime.device import to_device, to_host
from volumential._runtime.schedule import (
    parallel_1d,
    parallel_2d,
    select_1d_schedule,
    select_2d_schedule,
    specialize_schedule,
)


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


# }}}


# {{{ Pure tracing helpers & top-level Loopty @kernel definitions


def _morton_dilate_2d_expr(x, y, lut2):
    """Pure tracing helper computing bit-free 2D Morton dilation."""
    return (
        (lut2[x % 256] + 2 * lut2[y % 256])
        + 65536 * (lut2[(x // 256) % 256] + 2 * lut2[(y // 256) % 256])
        + 4294967296 * (lut2[(x // 65536) % 256] + 2 * lut2[(y // 65536) % 256])
        + 281474976710656
        * (lut2[(x // 16777216) % 256] + 2 * lut2[(y // 16777216) % 256])
    )


def _morton_dilate_3d_expr(x, y, z, lut3):
    """Pure tracing helper computing bit-free 3D Morton dilation."""
    return (
        (lut3[x % 256] + 2 * lut3[y % 256] + 4 * lut3[z % 256])
        + 16777216
        * (
            lut3[(x // 256) % 256]
            + 2 * lut3[(y // 256) % 256]
            + 4 * lut3[(z // 256) % 256]
        )
        + 281474976710656
        * (
            lut3[(x // 65536) % 256]
            + 2 * lut3[(y // 65536) % 256]
            + 4 * lut3[(z // 65536) % 256]
        )
    )


(
    n_items,
    n_boxes_d,
    n_leaves_d,
    n_hits_d,
    n_query_d,
    n_slots_d,
    n_pairs_d,
    dim_d,
    max_ch_d,
    max_ch_p1_d,
    max_ch2_d,
    row_lens_d,
) = dims(
    "n_items n_boxes_d n_leaves_d n_hits_d n_query_d n_slots_d n_pairs_d "
    "dim_d max_ch_d max_ch_p1_d max_ch2_d row_lens_d"
)


@kernel
def morton_encode_2d_kernel(
    ix: Arr[Fin[n_items], np.int64],
    iy: Arr[Fin[n_items], np.int64],
    levels: Arr[Fin[n_items], np.int32],
    lut2: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_items], np.int64],
):
    """Encode 2D integer grid coordinates and levels into packed Morton keys."""
    for i in ix.dom:
        out_keys[i] = _morton_dilate_2d_expr(ix[i], iy[i], lut2) * 32 + levels[i]


@kernel
def morton_encode_3d_kernel(
    ix: Arr[Fin[n_items], np.int64],
    iy: Arr[Fin[n_items], np.int64],
    iz: Arr[Fin[n_items], np.int64],
    levels: Arr[Fin[n_items], np.int32],
    lut3: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_items], np.int64],
):
    """Encode 3D integer grid coordinates and levels into packed Morton keys."""
    for i in ix.dom:
        out_keys[i] = (
            _morton_dilate_3d_expr(ix[i], iy[i], iz[i], lut3) * 32 + levels[i]
        )


@kernel
def morton_hash_slot_kernel(
    query_keys: Arr[Fin[n_items], np.int64],
    out_h0: Arr[Fin[n_items], np.int64],
    cap_val: Int,
):
    """Compute overflow-free Knuth-folded starting hash slots for Morton keys."""
    for i in query_keys.dom:
        k = query_keys[i]
        if k >= 0 and cap_val > 0:
            c0 = k % 65536
            c1 = (k // 65536) % 65536
            c2 = (k // 4294967296) % 65536
            out_h0[i] = (c0 * 40503 + c1 * 25013 + c2 * 15731) % cap_val
        else:
            out_h0[i] = 0


@kernel(non_polyhedral=True)
def morton_hash_lookup_kernel(
    query_keys: Arr[Fin[n_items], np.int64],
    query_h0: Arr[Fin[n_items], np.int32],
    ht_keys: Arr[Fin[cap], np.int64],  # noqa: F821
    ht_vals: Arr[Fin[cap], np.int32],  # noqa: F821
    out_ids: Arr[Fin[n_items], np.int32],
    max_probe: Nat,
    *,
    cap: Const[int] = 64,
    leaf_only: Const[bool] = False,
):
    """Look up packed Morton keys in an open-addressing linear-probing table.

    ``ht_vals`` stores ``box_id * 2 + is_leaf`` for occupied slots and ``-1``
    for empty slots. When ``leaf_only=True``, non-leaf hits return ``-1``
    without an indirect memory fetch.
    """
    for i in query_keys.dom:
        k = query_keys[i]
        h0 = query_h0[i] % cap
        if k >= 0 and max_probe > 0:
            if leaf_only:
                out_ids[i] = reduce_max(
                    (
                        ht_vals[(h0 + p) % cap] // 2
                        if ht_keys[(h0 + p) % cap] == k
                        and ht_vals[(h0 + p) % cap] % 2 == 1
                        else -1
                    )
                    for p in Fin[max_probe]
                )
            else:
                out_ids[i] = reduce_max(
                    (
                        ht_vals[(h0 + p) % cap] // 2
                        if ht_keys[(h0 + p) % cap] == k
                        else -1
                    )
                    for p in Fin[max_probe]
                )
        else:
            out_ids[i] = -1


def _encode_in_bounds_2d(sx, sy, lim, lut2, sl):
    """Pure helper: encode 2D Morton key if ``0 <= sx, sy < lim`` else ``-1``."""
    return (
        _morton_dilate_2d_expr(sx, sy, lut2) * 32 + sl
        if 0 <= sx < lim and 0 <= sy < lim
        else -1
    )


def _encode_in_bounds_3d(sx, sy, sz, lim, lut3, sl):
    """Pure helper: encode 3D Morton key if ``0 <= sx, sy, sz < lim`` else ``-1``."""
    return (
        _morton_dilate_3d_expr(sx, sy, sz, lut3) * 32 + sl
        if 0 <= sx < lim and 0 <= sy < lim and 0 <= sz < lim
        else -1
    )


@kernel
def morton_list1_case_keys_2d_kernel(
    leaf_ids: Arr[Fin[n_leaves_d], Fin[n_boxes_d]],
    box_cx: Arr[Fin[n_boxes_d], np.int32],
    box_cy: Arr[Fin[n_boxes_d], np.int32],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    pow2_diff: Arr[Fin[64], np.int64],
    lut2: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_leaves_d], np.int64],
    case_dlev: Int,
    dx: Int,
    dy: Int,
):
    """Generate candidate 2D List-1 neighbor Morton keys for one stencil case."""
    for i in leaf_ids.dom:
        t = leaf_ids[i]
        cx, cy, lt = box_cx[t], box_cy[t], box_levels[t]
        sl = lt + case_dlev
        if case_dlev == 0:
            out_keys[i] = _encode_in_bounds_2d(
                cx + dx, cy + dy, pow2_diff[32 + lt], lut2, sl
            )
        elif case_dlev == -1:
            if (
                lt >= 1
                and dx * (2 * (cx % 2) - 1) >= 0
                and dy * (2 * (cy % 2) - 1) >= 0
            ):
                out_keys[i] = _encode_in_bounds_2d(
                    (cx // 2) + dx, (cy // 2) + dy, pow2_diff[31 + lt], lut2, sl
                )
            else:
                out_keys[i] = -1
        else:
            out_keys[i] = _encode_in_bounds_2d(
                (cx + dx) + cx, (cy + dy) + cy, pow2_diff[33 + lt], lut2, sl
            )


@kernel
def morton_list1_case_keys_3d_kernel(
    leaf_ids: Arr[Fin[n_leaves_d], Fin[n_boxes_d]],
    box_cx: Arr[Fin[n_boxes_d], np.int32],
    box_cy: Arr[Fin[n_boxes_d], np.int32],
    box_cz: Arr[Fin[n_boxes_d], np.int32],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    pow2_diff: Arr[Fin[64], np.int64],
    lut3: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_leaves_d], np.int64],
    case_dlev: Int,
    dx: Int,
    dy: Int,
    dz: Int,
):
    """Generate candidate 3D List-1 neighbor Morton keys for one stencil case."""
    for i in leaf_ids.dom:
        t = leaf_ids[i]
        cx, cy, cz, lt = box_cx[t], box_cy[t], box_cz[t], box_levels[t]
        sl = lt + case_dlev
        if case_dlev == 0:
            out_keys[i] = _encode_in_bounds_3d(
                cx + dx, cy + dy, cz + dz, pow2_diff[32 + lt], lut3, sl
            )
        elif case_dlev == -1:
            if (
                lt >= 1
                and dx * (2 * (cx % 2) - 1) >= 0
                and dy * (2 * (cy % 2) - 1) >= 0
                and dz * (2 * (cz % 2) - 1) >= 0
            ):
                out_keys[i] = _encode_in_bounds_3d(
                    (cx // 2) + dx,
                    (cy // 2) + dy,
                    (cz // 2) + dz,
                    pow2_diff[31 + lt],
                    lut3,
                    sl,
                )
            else:
                out_keys[i] = -1
        else:
            out_keys[i] = _encode_in_bounds_3d(
                (cx + dx) + cx,
                (cy + dy) + cy,
                (cz + dz) + cz,
                pow2_diff[33 + lt],
                lut3,
                sl,
            )


@kernel
def morton_list2_keys_2d_kernel(
    query_boxes: Arr[Fin[n_query_d], Fin[n_boxes_d]],
    box_cx: Arr[Fin[n_boxes_d], np.int32],
    box_cy: Arr[Fin[n_boxes_d], np.int32],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    list2_offsets_shifted: Arr[Fin[4], Fin[2], Fin[n_slots_d], Fin[9]],
    pow2_table: Arr[Fin[32], np.int64],
    lut2: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_query_d], Fin[n_slots_d], np.int64],
):
    """Generate candidate 2D same-level List-2 cousin Morton keys."""
    for qi in query_boxes.dom:
        b = query_boxes[qi]
        cx, cy, lev = box_cx[b], box_cy[b], box_levels[b]
        lim = pow2_table[lev]
        par = (cx % 2) + 2 * (cy % 2)
        for slot in out_keys.dom[qi]:
            if lev >= 1:
                out_keys[qi, slot] = _encode_in_bounds_2d(
                    cx + (list2_offsets_shifted[par, 0, slot] - 4),
                    cy + (list2_offsets_shifted[par, 1, slot] - 4),
                    lim,
                    lut2,
                    lev,
                )
            else:
                out_keys[qi, slot] = -1


@kernel
def morton_list2_keys_3d_kernel(
    query_boxes: Arr[Fin[n_query_d], Fin[n_boxes_d]],
    box_cx: Arr[Fin[n_boxes_d], np.int32],
    box_cy: Arr[Fin[n_boxes_d], np.int32],
    box_cz: Arr[Fin[n_boxes_d], np.int32],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    list2_offsets_shifted: Arr[Fin[8], Fin[3], Fin[n_slots_d], Fin[9]],
    pow2_table: Arr[Fin[32], np.int64],
    lut3: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_query_d], Fin[n_slots_d], np.int64],
):
    """Generate candidate 3D same-level List-2 cousin Morton keys."""
    for qi in query_boxes.dom:
        b = query_boxes[qi]
        cx, cy, cz, lev = box_cx[b], box_cy[b], box_cz[b], box_levels[b]
        lim = pow2_table[lev]
        par = (cx % 2) + 2 * (cy % 2) + 4 * (cz % 2)
        for slot in out_keys.dom[qi]:
            if lev >= 1:
                out_keys[qi, slot] = _encode_in_bounds_3d(
                    cx + (list2_offsets_shifted[par, 0, slot] - 4),
                    cy + (list2_offsets_shifted[par, 1, slot] - 4),
                    cz + (list2_offsets_shifted[par, 2, slot] - 4),
                    lim,
                    lut3,
                    lev,
                )
            else:
                out_keys[qi, slot] = -1


@kernel
def compact_case_pairs_kernel(
    leaf_ids: Arr[Fin[n_leaves_d], np.int32],
    hit_sbox: Arr[Fin[n_leaves_d], np.int32],
    active_pos: Arr[Fin[n_hits_d], Fin[n_leaves_d]],
    out_tbox: Arr[Fin[n_hits_d], np.int32],
    out_sbox: Arr[Fin[n_hits_d], np.int32],
):
    """Gather dense contiguous ``(tbox, sbox)`` pairs for one active List-1 case."""
    for k in active_pos.dom:
        idx = active_pos[k]
        out_tbox[k] = leaf_ids[idx]
        out_sbox[k] = hit_sbox[idx]


def _diff_level_gap_expr(fine_c, coarse_c, sc):
    """Pure tracing helper for 1D Chebyshev gap between fine and coarse boxes."""
    g_hi = fine_c - (coarse_c + 1) * sc
    g_lo = coarse_c * sc - (fine_c + 1)
    return g_hi if g_hi >= g_lo else g_lo


@kernel
def dtt_gap_kernel(
    pair_t: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    pair_s: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    box_coords: Arr[Fin[n_boxes_d], Fin[dim_d], Fin[268435456]],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    pow2_diff: Arr[Fin[64], Fin[536870913]],
    out_gap: Arr[Fin[n_pairs_d], np.int64],
):
    """Compute exact fine-grid Chebyshev gap for 2D or 3D dual-tree pairs."""
    for i in pair_t.dom:
        t = pair_t[i]
        s = pair_s[i]
        lt = box_levels[t]
        ls = box_levels[s]
        if dim_d > 0:
            if lt == ls:
                out_gap[i] = (
                    reduce_max(
                        (
                            box_coords[t, a] - box_coords[s, a]
                            if box_coords[t, a] >= box_coords[s, a]
                            else box_coords[s, a] - box_coords[t, a]
                        )
                        for a in Fin[dim_d]
                    )
                    - 1
                )
            elif lt < ls:
                sc = pow2_diff[32 + ls - lt]
                out_gap[i] = reduce_max(
                    _diff_level_gap_expr(box_coords[s, a], box_coords[t, a], sc)
                    for a in Fin[dim_d]
                )
            else:
                sc = pow2_diff[32 + lt - ls]
                out_gap[i] = reduce_max(
                    _diff_level_gap_expr(box_coords[t, a], box_coords[s, a], sc)
                    for a in Fin[dim_d]
                )


@kernel
def dtt_action_kernel(
    pair_t: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    pair_s: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    child_counts: Arr[Fin[n_boxes_d], Fin[9]],
    pair_gap: Arr[Fin[n_pairs_d], np.int64],
    out_action: Arr[Fin[n_pairs_d], np.int32],
    out_child_pairs: Arr[Fin[n_pairs_d], np.int64],
    n_away: Int,
):
    """Classify dual-tree frontier pairs into List 1-4 or child descent.

    Action codes:
    - ``1``: List 1 (adjacent leaf-leaf direct)
    - ``2``: List 2 (same-level well-separated M2L)
    - ``3``: List 3 (leaf target, finer well-separated source)
    - ``4``: List 4 (finer target, coarser well-separated leaf source)
    - ``5``: descend target only
    - ``6``: descend source only
    - ``7``: descend both target and source
    """
    for i in pair_t.dom:
        t = pair_t[i]
        s = pair_s[i]
        lt = box_levels[t]
        ls = box_levels[s]
        ct = child_counts[t]
        cs = child_counts[s]
        g = pair_gap[i]
        if lt == ls:
            if g >= n_away:
                out_action[i] = 2
                out_child_pairs[i] = 0
            elif ct == 0 and cs == 0:
                out_action[i] = 1
                out_child_pairs[i] = 0
            elif ct > 0 and cs > 0:
                out_action[i] = 7
                out_child_pairs[i] = ct * cs
            elif ct > 0:
                out_action[i] = 5
                out_child_pairs[i] = ct
            else:
                out_action[i] = 6
                out_child_pairs[i] = cs
        elif lt < ls:
            if g >= n_away:
                out_action[i] = 3
                out_child_pairs[i] = 0
            elif cs == 0:
                out_action[i] = 1
                out_child_pairs[i] = 0
            else:
                out_action[i] = 6
                out_child_pairs[i] = cs
        elif g >= n_away:
            out_action[i] = 4
            out_child_pairs[i] = 0
        elif ct == 0:
            out_action[i] = 1
            out_child_pairs[i] = 0
        else:
            out_action[i] = 5
            out_child_pairs[i] = ct


@kernel
def dtt_expand_pairs_kernel(
    desc_t: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    desc_s: Arr[Fin[n_pairs_d], Fin[n_boxes_d]],
    desc_action: Arr[Fin[n_pairs_d], np.int32],
    packed_children: Arr[Fin[n_boxes_d], Fin[max_ch_d], np.int64],
    child_counts: Arr[Fin[n_boxes_d], Fin[max_ch_p1_d]],
    div_lut: Arr[Fin[max_ch_p1_d], Fin[max_ch2_d], Fin[max_ch_d]],
    mod_lut: Arr[Fin[max_ch_p1_d], Fin[max_ch2_d], Fin[max_ch_d]],
    row_lens_d: Arr[Fin[n_pairs_d], Nat],
    out_t: Arr[Fin[n_pairs_d], Fin[row_lens_d], np.int64],
    out_s: Arr[Fin[n_pairs_d], Fin[row_lens_d], np.int64],
):
    """Expand descending dual-tree frontier pairs into ragged child pair buffers."""
    for i in desc_t.dom:
        t = desc_t[i]
        s = desc_s[i]
        act = desc_action[i]
        cs = child_counts[s]
        for k in out_t.dom[i]:
            if k < max_ch2_d:
                if act == 5:
                    if k < max_ch_d:
                        out_t[i, k] = packed_children[t, k]
                        out_s[i, k] = s
                elif act == 6:
                    if k < max_ch_d:
                        out_t[i, k] = t
                        out_s[i, k] = packed_children[s, k]
                else:
                    out_t[i, k] = packed_children[t, div_lut[cs, k]]
                    out_s[i, k] = packed_children[s, mod_lut[cs, k]]


def _make_1d_schedule_fn(kern: Any, loop: Any):
    """Return a cached 1D ``Schedule`` builder for *kern*."""

    @lru_cache(maxsize=32)
    def _sched(transform_kind: str = "auto", wg_size: int = 1) -> Schedule:
        return parallel_1d(kern, loop, transform_kind, wg_size)

    return _sched


def _make_2d_schedule_fn(kern: Any, outer_loop: Any, inner_loop: Any):
    """Return a cached 2D ``Schedule`` builder for *kern*."""

    @lru_cache(maxsize=32)
    def _sched(
        transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
    ) -> Schedule:
        return parallel_2d(
            kern, outer_loop, inner_loop, transform_kind, wg_size, outer_wg_size
        )

    return _sched


_morton_encode_2d_schedule = _make_1d_schedule_fn(
    morton_encode_2d_kernel, morton_encode_2d_kernel.i
)
_morton_encode_3d_schedule = _make_1d_schedule_fn(
    morton_encode_3d_kernel, morton_encode_3d_kernel.i
)
_morton_hash_slot_schedule = _make_1d_schedule_fn(
    morton_hash_slot_kernel, morton_hash_slot_kernel.i
)
_morton_hash_lookup_schedule = _make_1d_schedule_fn(
    morton_hash_lookup_kernel, morton_hash_lookup_kernel.i
)
_morton_list1_case_keys_2d_schedule = _make_1d_schedule_fn(
    morton_list1_case_keys_2d_kernel, morton_list1_case_keys_2d_kernel.i
)
_morton_list1_case_keys_3d_schedule = _make_1d_schedule_fn(
    morton_list1_case_keys_3d_kernel, morton_list1_case_keys_3d_kernel.i
)
_morton_list2_keys_2d_schedule = _make_2d_schedule_fn(
    morton_list2_keys_2d_kernel,
    morton_list2_keys_2d_kernel.qi,
    morton_list2_keys_2d_kernel.slot,
)
_morton_list2_keys_3d_schedule = _make_2d_schedule_fn(
    morton_list2_keys_3d_kernel,
    morton_list2_keys_3d_kernel.qi,
    morton_list2_keys_3d_kernel.slot,
)
_compact_case_pairs_schedule = _make_1d_schedule_fn(
    compact_case_pairs_kernel, compact_case_pairs_kernel.k
)
_dtt_gap_schedule = _make_1d_schedule_fn(dtt_gap_kernel, dtt_gap_kernel.i)
_dtt_action_schedule = _make_1d_schedule_fn(dtt_action_kernel, dtt_action_kernel.i)
_dtt_expand_pairs_schedule = _make_1d_schedule_fn(
    dtt_expand_pairs_kernel, dtt_expand_pairs_kernel.i
)


# }}}


# {{{ Core data structures & pure-NumPy tree builders


@dataclass
class NativeTreeGeometry:
    """Zero-``boxtree`` geometric representation of an FMM quadtree or octree.

    Only raw arrays ``(dim, box_centers, box_levels, level_start_box_nrs,
    root_origin, root_extent)`` are required. Optional ``child_box_ids``,
    ``parent_box_ids``, and ``leaf_box_ids`` are reconstructed automatically
    from integer grid coordinates when omitted.
    """

    dim: int
    box_centers: np.ndarray
    box_levels: np.ndarray
    level_start_box_nrs: np.ndarray
    root_origin: np.ndarray
    root_extent: float
    leaf_box_ids: np.ndarray | None = None
    child_box_ids: np.ndarray | None = None
    parent_box_ids: np.ndarray | None = None
    _box_coords: np.ndarray = field(init=False, repr=False)
    _is_leaf_mask: np.ndarray = field(init=False, repr=False)
    _leaf_level_bounds: tuple[int, int] = field(init=False, repr=False)
    _packed_children: np.ndarray | None = field(
        default=None, init=False, repr=False
    )
    _child_counts: np.ndarray | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        """Validate shapes, canonicalize dtypes, and derive integer coordinates."""
        self.dim = _check_dim(self.dim)
        centers = np.asarray(self.box_centers, dtype=np.float64)
        if centers.ndim != 2:
            raise ValueError(
                f"box_centers must be 2D, got shape {centers.shape!r}"
            )
        if centers.shape[0] != self.dim and centers.shape[1] == self.dim:
            centers = centers.T
        if centers.shape[0] != self.dim:
            raise ValueError(
                f"box_centers shape {centers.shape!r} incompatible with "
                f"dim={self.dim}"
            )
        self.box_centers = np.ascontiguousarray(centers, dtype=np.float64)
        n_boxes = int(self.box_centers.shape[1])
        if n_boxes < 1:
            raise ValueError("tree must contain at least one box (root)")

        self.box_levels = np.ascontiguousarray(
            np.asarray(self.box_levels, dtype=np.int32)[:n_boxes]
        )
        max_allowed = _MAX_LEVEL_2D if self.dim == 2 else _MAX_LEVEL_3D
        max_lev = int(np.max(self.box_levels))
        if max_lev > max_allowed:
            raise ValueError(
                f"max box level {max_lev} exceeds {self.dim}D int64 Morton "
                f"limit {max_allowed}"
            )

        self.level_start_box_nrs = np.ascontiguousarray(
            np.asarray(self.level_start_box_nrs, dtype=np.int32)
        )
        self.root_origin = np.ascontiguousarray(
            np.asarray(self.root_origin, dtype=np.float64).reshape(self.dim)
        )
        self.root_extent = float(self.root_extent)
        if self.root_extent <= 0.0:
            raise ValueError(f"root_extent must be > 0, got {self.root_extent!r}")

        scales_i = np.int64(1) << self.box_levels.astype(np.int64)
        rel = (
            (self.box_centers - self.root_origin[:, None]) / self.root_extent
        ) * scales_i.astype(np.float64)[None, :]
        coords = np.floor(rel).astype(np.int64).T
        self._box_coords = np.ascontiguousarray(
            np.clip(coords, 0, scales_i[:, None] - 1), dtype=np.int64
        )

        n_ch = 1 << self.dim
        if self.child_box_ids is not None:
            ch = np.asarray(self.child_box_ids, dtype=np.int32)
            if ch.shape[0] != n_ch and ch.shape[1] == n_ch:
                ch = ch.T
            self.child_box_ids = np.ascontiguousarray(ch[:, :n_boxes])
        if self.parent_box_ids is not None:
            self.parent_box_ids = np.ascontiguousarray(
                np.asarray(self.parent_box_ids, dtype=np.int32)[:n_boxes]
            )

        if self.leaf_box_ids is not None:
            leaves = np.ascontiguousarray(
                np.asarray(self.leaf_box_ids, dtype=np.int32)
            )
            mask = np.zeros(n_boxes, dtype=np.int32)
            mask[leaves] = 1
            self.leaf_box_ids = leaves
            self._is_leaf_mask = mask
        else:
            if self.child_box_ids is None:
                self.ensure_hierarchy()
            assert self.child_box_ids is not None
            self._is_leaf_mask = (~np.any(self.child_box_ids != 0, axis=0)).astype(
                np.int32
            )
            self.leaf_box_ids = np.flatnonzero(self._is_leaf_mask).astype(np.int32)

        if self.leaf_box_ids.size > 0:
            ll = self.box_levels[self.leaf_box_ids]
            self._leaf_level_bounds = (int(ll.min()), int(ll.max()))
        else:
            self._leaf_level_bounds = (0, 0)

    @property
    def n_boxes(self) -> int:
        """Return total number of boxes in the tree."""
        return int(self.box_centers.shape[1])

    @property
    def n_levels(self) -> int:
        """Return number of levels (``max_level + 1``)."""
        return int(np.max(self.box_levels)) + 1

    @property
    def n_leaves(self) -> int:
        """Return number of leaf boxes in the tree."""
        assert self.leaf_box_ids is not None
        return int(self.leaf_box_ids.shape[0])

    @property
    def box_coords(self) -> np.ndarray:
        """Return int64 integer grid coordinates of shape ``(n_boxes, dim)``."""
        return self._box_coords

    @property
    def is_leaf_mask(self) -> np.ndarray:
        """Return int32 mask of shape ``(n_boxes,)`` (``1`` for leaf)."""
        return self._is_leaf_mask

    def ensure_hierarchy(self) -> tuple[np.ndarray, np.ndarray]:
        """Ensure ``child_box_ids`` and ``parent_box_ids`` exist, rebuilding if None.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            ``(packed_children, child_counts)`` where ``packed_children`` has
            shape ``(n_boxes, 2**dim)`` with valid children packed in
            ``[0 : child_counts[b])``.
        """
        if self._packed_children is not None and self._child_counts is not None:
            return self._packed_children, self._child_counts

        n_boxes = self.n_boxes
        n_ch = 1 << self.dim
        if self.child_box_ids is None or self.parent_box_ids is None:
            keys = _encode_morton_np(self._box_coords, self.box_levels, self.dim)
            order = np.argsort(keys)
            sorted_keys = keys[order]
            parents = np.zeros(n_boxes, dtype=np.int32)
            children = np.zeros((n_ch, n_boxes), dtype=np.int32)
            nr_ids = np.flatnonzero(self.box_levels > 0)
            if nr_ids.size > 0:
                nr_coords = self._box_coords[nr_ids]
                p_keys = _encode_morton_np(
                    nr_coords >> 1, self.box_levels[nr_ids] - 1, self.dim
                )
                pos = np.searchsorted(sorted_keys, p_keys)
                p_ids = order[pos].astype(np.int32, copy=False)
                parents[nr_ids] = p_ids
                slots = nr_coords[:, 0] & 1
                for axis in range(1, self.dim):
                    slots = slots | ((nr_coords[:, axis] & 1) << axis)
                children[slots, p_ids] = nr_ids.astype(np.int32, copy=False)
            if self.child_box_ids is None:
                self.child_box_ids = children
            if self.parent_box_ids is None:
                self.parent_box_ids = parents

        assert self.child_box_ids is not None
        packed = np.zeros((n_boxes, n_ch), dtype=np.int32)
        counts = np.zeros(n_boxes, dtype=np.int32)
        ch_t = self.child_box_ids.T
        for slot in range(n_ch):
            cid = ch_t[:, slot]
            rows = np.flatnonzero(cid != 0)
            if rows.size > 0:
                packed[rows, counts[rows]] = cid[rows]
                counts[rows] += 1
        self._packed_children = packed
        self._child_counts = counts
        return packed, counts

    @classmethod
    def from_boxtree(
        cls,
        tree: Any,
        *,
        queue: Any | None = None,
    ) -> NativeTreeGeometry:
        """Construct ``NativeTreeGeometry`` lazily from a ``boxtree.Tree`` object.

        Uses duck-typing without importing ``boxtree`` so Layer-0 stays
        completely decoupled. Accepts both host trees and PyOpenCL device trees.
        """
        n_boxes = int(tree.nboxes)
        dim = int(tree.dimensions)

        def _get(arr: Any) -> np.ndarray:
            if queue is not None:
                return to_host(queue, arr)
            return np.asarray(arr.get() if hasattr(arr, "get") else arr)

        return cls(
            dim=dim,
            box_centers=_get(tree.box_centers)[:, :n_boxes],
            box_levels=_get(tree.box_levels)[:n_boxes],
            level_start_box_nrs=_get(tree.level_start_box_nrs),
            root_origin=np.asarray(tree.bounding_box[0], dtype=np.float64).reshape(
                dim
            ),
            root_extent=float(tree.root_extent),
            child_box_ids=_get(tree.box_child_ids)[:, :n_boxes],
            parent_box_ids=_get(tree.box_parent_ids)[:n_boxes],
        )


def _normalize_origin(
    dim: int, origin: np.ndarray | tuple[float, ...] | None
) -> np.ndarray:
    """Return a float64 origin vector of shape ``(dim,)``."""
    return (
        np.zeros(dim, dtype=np.float64)
        if origin is None
        else np.asarray(origin, dtype=np.float64).reshape(dim)
    )


def _morton_sorted_level_centers(
    coords: np.ndarray, lev: int, d: int, orig: np.ndarray, ext: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return Morton-sorted box centers ``(d, n)`` and levels ``(n,)`` for *lev*."""
    lv_arr = np.full(coords.shape[0], lev, dtype=np.int32)
    order = np.argsort(_encode_morton_np(coords, lv_arr, d), kind="stable")
    h = ext / float(1 << lev)
    centers = orig[:, None] + (coords[order].T.astype(np.float64) + 0.5) * h
    return centers, lv_arr


def build_uniform_tree_geometry(
    dim: int,
    n_levels: int,
    *,
    origin: np.ndarray | tuple[float, ...] | None = None,
    extent: float = 1.0,
) -> NativeTreeGeometry:
    """Build a full uniform quadtree (2D) or octree (3D) purely in NumPy.

    Boxes are ordered level-by-level, and in Morton order within each level.
    """
    d = _check_dim(dim)
    if n_levels < 1:
        raise ValueError(f"n_levels must be >= 1, got {n_levels!r}")
    orig, ext, n_ch = _normalize_origin(d, origin), float(extent), 1 << d

    centers_list: list[np.ndarray] = []
    levels_list: list[np.ndarray] = []
    level_starts = [0]
    for lev in range(n_levels):
        axis_range = np.arange(1 << lev, dtype=np.int64)
        grids = np.meshgrid(*([axis_range] * d), indexing="ij")
        coords = np.stack([g.ravel() for g in grids], axis=1)
        ctrs, lv_arr = _morton_sorted_level_centers(coords, lev, d, orig, ext)
        centers_list.append(ctrs)
        levels_list.append(lv_arr)
        level_starts.append(level_starts[-1] + coords.shape[0])

    box_centers = np.concatenate(centers_list, axis=1)
    box_levels = np.concatenate(levels_list, axis=0)
    n_boxes = box_centers.shape[1]
    child_ids = np.zeros((n_ch, n_boxes), dtype=np.int32)
    parent_ids = np.zeros(n_boxes, dtype=np.int32)

    for lev in range(n_levels - 1):
        p0, c0 = level_starts[lev], level_starts[lev + 1]
        n_parent = c0 - p0
        pids = np.arange(p0, c0, dtype=np.int32)
        cids = c0 + np.arange(n_parent * n_ch, dtype=np.int32).reshape(
            n_parent, n_ch
        )
        child_ids[:, p0:c0] = cids.T
        parent_ids[c0 : c0 + n_parent * n_ch] = np.repeat(pids, n_ch)

    return NativeTreeGeometry(
        dim=d,
        box_centers=box_centers,
        box_levels=box_levels,
        level_start_box_nrs=np.asarray(level_starts, dtype=np.int32),
        root_origin=orig,
        root_extent=ext,
        child_box_ids=child_ids,
        parent_box_ids=parent_ids,
    )


def build_adaptive_tree_geometry(
    dim: int,
    *,
    max_level: int = 5,
    balanced: bool = True,
    refine_centers: np.ndarray | None = None,
    refine_radius: float = 0.14,
    origin: np.ndarray | tuple[float, ...] | None = None,
    extent: float = 1.0,
) -> NativeTreeGeometry:
    """Build an adaptive quadtree/octree in pure NumPy (balanced or unbalanced).

    Parameters
    ----------
    dim:
        Spatial dimension (2 or 3).
    max_level:
        Maximum refinement depth (>= 2).
    balanced:
        If ``True``, enforce strict 2:1 balance (``max_level_jump <= 1``).
        If ``False``, leave deeply unbalanced transitions
        (``max_level_jump >= 2``) intact.
    refine_centers:
        Optional array of shape ``(n_pts, dim)`` attracting refinement.
    refine_radius:
        Base refinement influence radius around each center.
    origin:
        Root box origin (defaults to zeros).
    extent:
        Root box side length.
    """
    d = _check_dim(dim)
    if max_level < 2:
        raise ValueError(f"max_level must be >= 2, got {max_level!r}")
    orig = _normalize_origin(d, origin)
    ext = float(extent)
    if refine_centers is None:
        pts = orig[None, :] + ext * np.array(
            [[0.08] * d, [0.12 if ax == 0 else 0.08 for ax in range(d)]],
            dtype=np.float64,
        )
    else:
        pts = np.asarray(refine_centers, dtype=np.float64).reshape(-1, d)

    boxes_by_level: dict[int, set[tuple[int, ...]]] = {0: {(0,) * d}}
    refined_nodes: set[tuple[int, tuple[int, ...]]] = set()
    child_offsets = tuple(itertools.product((0, 1), repeat=d))

    def _subdivide(lev: int, coord: tuple[int, ...]) -> None:
        if (lev, coord) in refined_nodes or lev >= max_level:
            return
        refined_nodes.add((lev, coord))
        nxt = boxes_by_level.setdefault(lev + 1, set())
        for off in child_offsets:
            nxt.add(tuple(2 * coord[a] + off[a] for a in range(d)))

    _subdivide(0, (0,) * d)
    for lev in range(1, max_level):
        h = ext / float(1 << lev)
        thresh = max(refine_radius * ext / float(1 << max(0, lev - 1)), 0.75 * h)
        for coord in list(boxes_by_level.get(lev, ())):
            center = orig + (np.asarray(coord, dtype=np.float64) + 0.5) * h
            if float(np.min(np.linalg.norm(pts - center[None, :], axis=1))) <= (
                thresh
            ):
                _subdivide(lev, coord)

    if balanced:
        col_offs = tuple(itertools.product((-1, 0, 1), repeat=d))
        changed = True
        while changed:
            changed = False
            for lev in range(max_level, 1, -1):
                side_p = 1 << (lev - 1)
                for coord in list(boxes_by_level.get(lev, ())):
                    p_coord = tuple(c >> 1 for c in coord)
                    for d_off in col_offs:
                        nbr_p = tuple(p_coord[a] + d_off[a] for a in range(d))
                        if all(0 <= nbr_p[a] < side_p for a in range(d)):
                            ancestor_chain = []
                            cur_l, cur_c = lev - 1, nbr_p
                            while cur_c not in boxes_by_level.get(cur_l, set()):
                                cur_c = tuple(c >> 1 for c in cur_c)
                                cur_l -= 1
                                ancestor_chain.append((cur_l, cur_c))
                            for al, ac in reversed(ancestor_chain):
                                if (al, ac) not in refined_nodes:
                                    _subdivide(al, ac)
                                    changed = True

    n_levels = max(boxes_by_level) + 1
    centers_list: list[np.ndarray] = []
    levels_list: list[np.ndarray] = []
    level_starts = [0]
    for lev in range(n_levels):
        coords_set = boxes_by_level.get(lev, set())
        if not coords_set:
            level_starts.append(level_starts[-1])
            continue
        coords = np.asarray(sorted(coords_set), dtype=np.int64)
        ctrs, lv_arr = _morton_sorted_level_centers(coords, lev, d, orig, ext)
        centers_list.append(ctrs)
        levels_list.append(lv_arr)
        level_starts.append(level_starts[-1] + coords.shape[0])

    geom = NativeTreeGeometry(
        dim=d,
        box_centers=np.concatenate(centers_list, axis=1),
        box_levels=np.concatenate(levels_list, axis=0),
        level_start_box_nrs=np.asarray(level_starts, dtype=np.int32),
        root_origin=orig,
        root_extent=ext,
    )
    geom.ensure_hierarchy()
    return geom


# }}}


# {{{ Mode 1: Compact Morton Hash Table & Loopty execution helpers


@dataclass
class MortonHashTable:
    """Compact open-addressing linear-probing Morton hash table.

    Stores ``ht_keys`` (int64, ``-1`` for empty) and ``ht_vals`` (int32,
    ``box_id * 2 + is_leaf`` for occupied, ``-1`` for empty) with power-of-2
    capacity so GPU lookups lower ``% cap`` to a single bitmask.
    """

    dim: int
    capacity: int
    max_probe_len: int
    ht_keys: np.ndarray
    ht_vals: np.ndarray
    box_keys: np.ndarray
    morton_order: np.ndarray
    _dev_cache: dict[int, dict[str, Any]] = field(
        default_factory=dict, init=False, repr=False
    )

    @property
    def nbytes(self) -> int:
        """Return total byte footprint of the hash table arrays."""
        return int(self.ht_keys.nbytes + self.ht_vals.nbytes)

    def _device_buffers(
        self, geom: NativeTreeGeometry, queue: Any
    ) -> dict[str, Any]:
        """Return cached OpenCL device buffers for this hash table and geometry."""
        ctx_id = id(queue.context)
        cached = self._dev_cache.get(ctx_id)
        if cached is not None:
            return cached
        coords = geom.box_coords.astype(np.int32, copy=False)
        bufs: dict[str, Any] = {
            "ht_keys": to_device(queue, self.ht_keys),
            "ht_vals": to_device(queue, self.ht_vals),
            "lut": to_device(queue, _morton_dilation_lut(self.dim)),
            "pow2": to_device(queue, _pow2_table()),
            "pow2_diff": to_device(queue, _pow2_diff_table()),
            "box_cx": to_device(queue, np.ascontiguousarray(coords[:, 0])),
            "box_cy": to_device(queue, np.ascontiguousarray(coords[:, 1])),
            "box_levels": to_device(queue, geom.box_levels),
            "leaf_ids": to_device(queue, geom.leaf_box_ids),
            "list2_offsets_shifted": to_device(
                queue,
                np.ascontiguousarray(
                    np.transpose(_list2_offset_table(self.dim) + 4, (0, 2, 1)),
                    dtype=np.int32,
                ),
            ),
        }
        if self.dim == 3:
            bufs["box_cz"] = to_device(queue, np.ascontiguousarray(coords[:, 2]))
        self._dev_cache[ctx_id] = bufs
        return bufs

    def _lookup_keys_dev(
        self,
        query_keys_dev: Any,
        n_items_val: int,
        queue: Any,
        *,
        transform: str = "auto",
        leaf_only: bool = False,
        ht_keys_dev: Any | None = None,
        ht_vals_dev: Any | None = None,
    ) -> Any:
        """Run ``morton_hash_lookup_kernel`` on device buffers and return output."""
        if ht_keys_dev is None or ht_vals_dev is None:
            cached = self._dev_cache.get(id(queue.context))
            if cached is not None:
                ht_keys_dev, ht_vals_dev = cached["ht_keys"], cached["ht_vals"]
            else:
                ht_keys_dev = to_device(queue, self.ht_keys)
                ht_vals_dev = to_device(queue, self.ht_vals)
        h0_dev_i64 = to_device(queue, np.zeros(n_items_val, dtype=np.int64))
        select_1d_schedule(_morton_hash_slot_schedule, queue, transform).launch(
            queue,
            query_keys=query_keys_dev,
            out_h0=h0_dev_i64,
            cap_val=int(self.capacity),
        )
        out_dev = to_device(queue, np.full(n_items_val, -1, dtype=np.int32))
        base_sched = select_1d_schedule(
            _morton_hash_lookup_schedule, queue, transform
        )
        specialize_schedule(
            base_sched, ("cap", self.capacity), ("leaf_only", bool(leaf_only))
        ).launch(
            queue,
            query_keys=query_keys_dev,
            query_h0=h0_dev_i64.astype(np.int32, queue=queue),
            ht_keys=ht_keys_dev,
            ht_vals=ht_vals_dev,
            out_ids=out_dev,
            max_probe=self.max_probe_len,
        )
        return out_dev

    def lookup_keys(
        self,
        query_keys: np.ndarray,
        *,
        leaf_only: bool = False,
        queue: Any | None = None,
        transform: str = "auto",
    ) -> np.ndarray:
        """Look up packed int64 Morton keys and return int32 box IDs."""
        q = np.ascontiguousarray(query_keys, dtype=np.int64)
        n = int(q.shape[0])
        if n == 0:
            return np.empty(0, dtype=np.int32)
        if queue is not None:
            out_dev = self._lookup_keys_dev(
                to_device(queue, q),
                n,
                queue,
                transform=transform,
                leaf_only=leaf_only,
            )
            return to_host(queue, out_dev).astype(np.int32, copy=False)

        out = np.full(n, -1, dtype=np.int32)
        valid = q >= 0
        if not np.any(valid):
            return out
        all_valid = bool(np.all(valid))
        vq = q if all_valid else q[valid]
        res = out if all_valid else np.full(vq.shape[0], -1, dtype=np.int32)

        cap = int(self.capacity)
        is_pow2 = cap > 0 and (cap & (cap - 1)) == 0
        mask = np.int64(cap - 1)
        ht_keys, ht_vals = self.ht_keys, self.ht_vals
        h0 = _hash_key_np(vq, cap)

        active: np.ndarray | None = None
        a_keys, a_h0 = vq, h0
        for p in range(self.max_probe_len):
            a_slots = (
                a_h0
                if p == 0
                else ((a_h0 + p) & mask if is_pow2 else (a_h0 + p) % cap)
            )
            a_sk = ht_keys[a_slots]
            a_hit = a_sk == a_keys
            if np.any(a_hit):
                fv = ht_vals[a_slots[a_hit]]
                hit_idx = np.flatnonzero(a_hit) if active is None else active[a_hit]
                if leaf_only:
                    is_lf = (fv & 1) == 1
                    if np.any(is_lf):
                        res[hit_idx[is_lf]] = fv[is_lf] >> 1
                else:
                    res[hit_idx] = fv >> 1
            keep = (~a_hit) & (a_sk != -1)
            if not np.any(keep):
                break
            active = np.flatnonzero(keep) if active is None else active[keep]
            a_keys, a_h0 = a_keys[keep], a_h0[keep]

        if not all_valid:
            out[valid] = res
        return out


def build_morton_hash_table(
    geom: NativeTreeGeometry,
    *,
    queue: Any | None = None,
    transform: str = "auto",
    load_factor: float = 0.5,
) -> MortonHashTable:
    """Build a compact open-addressing Morton hash table for *geom*.

    When *queue* is provided, Morton key encoding runs on the OpenCL device via
    ``morton_encode_2d_kernel`` / ``morton_encode_3d_kernel``.
    """
    n_boxes = geom.n_boxes
    coords = geom.box_coords
    if queue is not None:
        out_dev = to_device(queue, np.empty(n_boxes, dtype=np.int64))
        kw: dict[str, Any] = {
            "ix": to_device(queue, np.ascontiguousarray(coords[:, 0])),
            "iy": to_device(queue, np.ascontiguousarray(coords[:, 1])),
            "levels": to_device(queue, geom.box_levels),
            "out_keys": out_dev,
        }
        lut_dev = to_device(queue, _morton_dilation_lut(geom.dim))
        if geom.dim == 2:
            sched_fn, kw["lut2"] = _morton_encode_2d_schedule, lut_dev
        else:
            sched_fn = _morton_encode_3d_schedule
            kw["iz"] = to_device(queue, np.ascontiguousarray(coords[:, 2]))
            kw["lut3"] = lut_dev
        select_1d_schedule(sched_fn, queue, transform).launch(queue, **kw)
        box_keys = to_host(queue, out_dev).astype(np.int64, copy=False)
    else:
        box_keys = _encode_morton_np(coords, geom.box_levels, geom.dim)

    min_cap = max(8, math.ceil(n_boxes / max(0.25, min(0.75, load_factor))))
    cap = 1 << (min_cap - 1).bit_length()
    if n_boxes >= (1 << 30):
        raise OverflowError(
            f"n_boxes={n_boxes} exceeds int32 Morton hash value capacity (< 2**30)"
        )
    ht_keys_list = [-1] * cap
    ht_vals_list = [-1] * cap
    h0 = _hash_key_np(box_keys, cap).tolist()
    keys_list = box_keys.tolist()
    leaf_list = geom.is_leaf_mask.tolist()

    max_probe = 1
    mask = cap - 1
    for b in range(n_boxes):
        slot = h0[b]
        probe = 1
        while ht_keys_list[slot] != -1:
            slot = (slot + 1) & mask
            probe += 1
        ht_keys_list[slot] = keys_list[b]
        ht_vals_list[slot] = (b << 1) | leaf_list[b]
        max_probe = max(max_probe, probe)
    ht_keys = np.asarray(ht_keys_list, dtype=np.int64)
    ht_vals = np.asarray(ht_vals_list, dtype=np.int32)

    max_lev = geom.n_levels - 1
    shifts = (max_lev - geom.box_levels.astype(np.int64)) * geom.dim
    dfs_keys = (
        ((box_keys >> np.int64(5)) << shifts) * _LEVEL_MULTIPLIER + geom.box_levels
    )
    morton_order = np.argsort(dfs_keys, kind="stable").astype(np.int32)

    return MortonHashTable(
        dim=geom.dim,
        capacity=cap,
        max_probe_len=max_probe,
        ht_keys=ht_keys,
        ht_vals=ht_vals,
        box_keys=box_keys,
        morton_order=morton_order,
    )


def _check_balance_and_max_jump(
    geom: NativeTreeGeometry,
    morton_table: MortonHashTable,
) -> tuple[bool, int]:
    """Detect strict 2:1 balance and exact ``max_level_jump`` via Morton hash.

    A tree is strictly 2:1 balanced iff no box at level ``lt + 1`` touching a
    leaf ``t`` at level ``lt`` has children. When any such box has children,
    its touching descendants are walked to measure the exact maximum level
    jump between touching leaves.
    """
    dim = geom.dim
    assert geom.leaf_box_ids is not None
    min_ll, max_ll = geom._leaf_level_bounds
    if geom.leaf_box_ids.size == 0 or min_ll == max_ll:
        return True, 0

    coords = geom.box_coords
    levels = geom.box_levels
    is_leaf = geom.is_leaf_mask
    # Only leaves strictly coarser than max_ll can touch a finer level box.
    cand_leaves = geom.leaf_box_ids[levels[geom.leaf_box_ids] < max_ll]
    leaf_coords = coords[cand_leaves]
    leaf_levels = levels[cand_leaves]
    sl = leaf_levels + 1
    lim = (np.int64(1) << sl.astype(np.int64))[:, None]
    two_coords = leaf_coords << 1

    max_jump = 0
    violations: list[tuple[int, int]] = []
    for dlev, off in list1_case_specs_for_dim(dim):
        if dlev != 1:
            continue
        cand = two_coords + np.asarray(off, dtype=np.int64)[None, :]
        in_bounds = np.all((cand >= 0) & (cand < lim), axis=1)
        if not np.any(in_bounds):
            continue
        idxs = np.flatnonzero(in_bounds)
        found = morton_table.lookup_keys(
            _encode_morton_np(cand[idxs], sl[idxs], dim)
        )
        hits = found >= 0
        if not np.any(hits):
            continue
        hit_s = found[hits]
        hit_t = cand_leaves[idxs[hits]]
        if np.any(is_leaf[hit_s] == 1):
            max_jump = max(max_jump, 1)
        nonleaf = is_leaf[hit_s] == 0
        if np.any(nonleaf):
            violations.extend(
                zip(hit_t[nonleaf].tolist(), hit_s[nonleaf].tolist(), strict=True)
            )

    if not violations:
        return True, max_jump

    packed_ch, ch_counts = geom.ensure_hierarchy()
    stack = list(violations)
    while stack:
        tb, sb = stack.pop()
        lt, ls = int(levels[tb]), int(levels[sb])
        if is_leaf[sb] == 1:
            max_jump = max(max_jump, ls - lt)
            continue
        ct_box = coords[tb]
        sh = (ls + 1) - lt
        lo, hi = ct_box << sh, (ct_box + 1) << sh
        for k in range(int(ch_counts[sb])):
            child = int(packed_ch[sb, k])
            cc = coords[child]
            if int(np.max(np.maximum(cc - hi, lo - (cc + 1)))) < 1:
                stack.append((tb, child))

    return False, max_jump


# }}}


# {{{ Mode 1/2/3/4 output structures & unified TraversalPlan


@dataclass(frozen=True)
class CaseInteractionPairs:
    """Dense contiguous ``(target_boxes, source_boxes)`` pairs for one case."""

    case_id: int
    dlev: int
    offset: tuple[int, ...]
    target_boxes: np.ndarray
    source_boxes: np.ndarray

    @property
    def n_pairs(self) -> int:
        """Return number of active interaction pairs in this case."""
        return int(self.target_boxes.shape[0])

    @property
    def nbytes(self) -> int:
        """Return memory footprint of this case's dense pair arrays in bytes."""
        return int(self.target_boxes.nbytes + self.source_boxes.nbytes)


def _empty_case_pairs(
    case_id: int, dlev: int, offset: tuple[int, ...]
) -> CaseInteractionPairs:
    """Return an empty ``CaseInteractionPairs`` instance."""
    empty = np.empty(0, dtype=np.int32)
    return CaseInteractionPairs(case_id, dlev, offset, empty, empty)


def _empty_pair_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Return a pair of empty int32 arrays."""
    empty = np.empty(0, dtype=np.int32)
    return empty, empty


@dataclass(frozen=True)
class ExplicitCSRLists:
    """Case-grouped explicit CSR interaction lists built without ``boxtree``."""

    list1_targets: np.ndarray
    list1_starts: np.ndarray
    list1_lists: np.ndarray
    list1_case_pairs: tuple[CaseInteractionPairs, ...]
    list2_targets: np.ndarray
    list2_starts: np.ndarray
    list2_lists: np.ndarray
    list3_targets: np.ndarray
    list3_starts: np.ndarray
    list3_lists: np.ndarray
    list4_targets: np.ndarray
    list4_starts: np.ndarray
    list4_lists: np.ndarray

    @property
    def nbytes(self) -> int:
        """Return total byte footprint of all explicit CSR arrays."""
        return int(
            sum(
                getattr(self, f"list{k}_{s}").nbytes
                for k in (1, 2, 3, 4)
                for s in ("targets", "starts", "lists")
            )
        )


@dataclass(frozen=True)
class TraversalMemoryReport:
    """Memory and mode-selection report comparing Morton hash vs explicit CSR."""

    n_boxes: int
    n_leaves: int
    dim: int
    is_2to1_balanced: bool
    max_level_jump: int
    selected_mode: ResolvedTraversalMode
    selection_reason: str
    morton_hash_bytes: int
    per_case_compactor_peak_bytes: int
    explicit_list1_csr_bytes: int
    explicit_list2_csr_bytes: int
    explicit_total_csr_bytes: int
    vram_reduction_ratio: float
    leaf_level_span: int = 0
    spatial_occupancy: float = 1.0
    mode_cost_estimates: tuple[tuple[str, float], ...] = ()


@dataclass(frozen=True)
class SubtreeHaloSpec:
    """Out-of-core surface halo specification for one Morton subtree chunk."""

    chunk_index: int
    start_box: int
    end_box: int
    owned_boxes: np.ndarray
    owned_leaves: np.ndarray
    list1_halo_boxes: np.ndarray
    list2_halo_boxes: np.ndarray
    list3_halo_boxes: np.ndarray
    list4_halo_boxes: np.ndarray
    all_halo_boxes: np.ndarray
    halo_ratio: float


def _pairs_to_csr(
    target_boxes: np.ndarray,
    t_ids: np.ndarray,
    s_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert dense ``(t_ids, s_ids)`` pair arrays to CSR for *target_boxes*."""
    targets = np.ascontiguousarray(target_boxes, dtype=np.int32)
    n_t = int(targets.shape[0])
    if t_ids.size == 0 or n_t == 0:
        return (
            targets,
            np.zeros(n_t + 1, dtype=np.int32),
            np.empty(0, dtype=np.int32),
        )
    max_id = max(int(targets.max()), int(t_ids.max())) + 1
    row_of_box = np.full(max_id, -1, dtype=np.int32)
    row_of_box[targets] = np.arange(n_t, dtype=np.int32)
    rows = row_of_box[t_ids]
    valid = rows >= 0
    rows, s_valid = rows[valid], s_ids[valid]
    packed = (rows.astype(np.int64) << np.int64(32)) | s_valid.astype(np.int64)
    packed.sort()
    rows_sorted = (packed >> np.int64(32)).astype(np.int32)
    lists = np.ascontiguousarray(packed & np.int64(0xFFFFFFFF), dtype=np.int32)
    counts = np.bincount(rows_sorted, minlength=n_t)
    total_edges = int(counts.sum())
    starts_dtype: Any = (
        np.int32 if total_edges <= np.iinfo(np.int32).max else np.int64
    )
    starts = np.zeros(n_t + 1, dtype=starts_dtype)
    np.cumsum(counts, out=starts[1:])
    return targets, starts, lists


def _csr_to_pairs(
    targets: np.ndarray,
    starts: np.ndarray,
    lists: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Expand CSR interaction lists back to dense ``(tboxes, sboxes)`` arrays."""
    if lists.size == 0:
        return _empty_pair_arrays()
    t_ids = np.repeat(targets, np.diff(starts)).astype(np.int32, copy=False)
    return t_ids, np.ascontiguousarray(lists, dtype=np.int32)


def _classify_diff_level_pairs(
    idx: np.ndarray,
    coarse_coords: np.ndarray,
    fine_coords: np.ndarray,
    level_diff: np.ndarray,
    fine_counts: np.ndarray,
    pow2: np.ndarray,
    n_away: int,
    sep_action: int,
    desc_action: int,
    actions: np.ndarray,
    child_pairs: np.ndarray,
) -> None:
    """Classify unequal-level dual-tree pairs on host in-place."""
    scale = pow2[level_diff][:, None]
    lo = coarse_coords * scale
    hi = (coarse_coords + 1) * scale
    g = np.max(np.maximum(fine_coords - hi, lo - (fine_coords + 1)), axis=1)
    sep = g >= n_away
    actions[idx[sep]] = sep_action
    adj = idx[~sep]
    if adj.size > 0:
        cnt_a = fine_counts[adj]
        leaf_m = cnt_a == 0
        actions[adj[leaf_m]] = 1
        actions[adj[~leaf_m]] = desc_action
        child_pairs[adj[~leaf_m]] = cnt_a[~leaf_m]


def _run_dual_tree_traversal(
    geom: NativeTreeGeometry,
    *,
    n_away: int = 1,
    queue: Any | None = None,
    transform: str = "auto",
) -> tuple[
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray],
]:
    """Run zero-CSR level-synchronous dual-tree traversal from root ``(0, 0)``.

    Uses Loopty ``dtt_gap_kernel``, ``dtt_action_kernel``, and
    ``dtt_expand_pairs_kernel`` on *queue* when provided, and exact NumPy
    vectorized kernels on host otherwise. Handles deeply unbalanced trees with
    arbitrary ``max_level_jump >= 2``.
    """
    packed_ch, ch_counts = geom.ensure_hierarchy()
    dim = geom.dim
    coords = geom.box_coords
    levels = geom.box_levels
    pow2 = _pow2_table()
    pow2_diff = _pow2_diff_table()
    div_lut, mod_lut = _div_mod_luts(dim)

    list_t: list[list[np.ndarray]] = [[], [], [], []]
    list_s: list[list[np.ndarray]] = [[], [], [], []]
    ft = np.array([0], dtype=np.int32)
    fs = np.array([0], dtype=np.int32)

    if queue is not None:
        coords_dev = to_device(queue, coords)
        lv_dev = to_device(queue, levels)
        ch_counts_dev = to_device(queue, ch_counts)
        packed_ch_dev = to_device(queue, packed_ch.astype(np.int64, copy=False))
        pow2_diff_dev = to_device(queue, pow2_diff)
        div_lut_dev = to_device(queue, div_lut)
        mod_lut_dev = to_device(queue, mod_lut)
        gap_sched = select_1d_schedule(_dtt_gap_schedule, queue, transform)
        action_sched = select_1d_schedule(_dtt_action_schedule, queue, transform)
        expand_sched = select_1d_schedule(
            _dtt_expand_pairs_schedule, queue, transform
        )

    while ft.size > 0:
        m = int(ft.size)
        if queue is not None:
            ft_dev, fs_dev = to_device(queue, ft), to_device(queue, fs)
            gap_dev = to_device(queue, np.empty(m, dtype=np.int64))
            act_dev = to_device(queue, np.empty(m, dtype=np.int32))
            cnt_dev = to_device(queue, np.empty(m, dtype=np.int64))
            gap_sched.launch(
                queue,
                pair_t=ft_dev,
                pair_s=fs_dev,
                box_coords=coords_dev,
                box_levels=lv_dev,
                pow2_diff=pow2_diff_dev,
                out_gap=gap_dev,
                checking_once=("box_coords", "box_levels", "pow2_diff"),
            )
            action_sched.launch(
                queue,
                pair_t=ft_dev,
                pair_s=fs_dev,
                box_levels=lv_dev,
                child_counts=ch_counts_dev,
                pair_gap=gap_dev,
                out_action=act_dev,
                out_child_pairs=cnt_dev,
                n_away=int(n_away),
                checking_once=("box_levels", "child_counts"),
            )
            actions = to_host(queue, act_dev)
            child_pairs = to_host(queue, cnt_dev)
        else:
            lt, ls = levels[ft], levels[fs]
            ct, cs = ch_counts[ft], ch_counts[fs]
            c_t, c_s = coords[ft], coords[fs]
            actions = np.zeros(m, dtype=np.int32)
            child_pairs = np.zeros(m, dtype=np.int32)

            eq = lt == ls
            if np.any(eq):
                idx = np.flatnonzero(eq)
                sep = (np.max(np.abs(c_t[idx] - c_s[idx]), axis=1) - 1) >= n_away
                actions[idx[sep]] = 2
                adj = idx[~sep]
                if adj.size > 0:
                    ct_a, cs_a = ct[adj], cs[adj]
                    both_leaf = (ct_a == 0) & (cs_a == 0)
                    both_int = (ct_a > 0) & (cs_a > 0)
                    only_t = (ct_a > 0) & (cs_a == 0)
                    only_s = (ct_a == 0) & (cs_a > 0)
                    actions[adj[both_leaf]] = 1
                    actions[adj[both_int]] = 7
                    child_pairs[adj[both_int]] = ct_a[both_int] * cs_a[both_int]
                    actions[adj[only_t]] = 5
                    child_pairs[adj[only_t]] = ct_a[only_t]
                    actions[adj[only_s]] = 6
                    child_pairs[adj[only_s]] = cs_a[only_s]

            lt_less = lt < ls
            if np.any(lt_less):
                idx = np.flatnonzero(lt_less)
                _classify_diff_level_pairs(
                    idx,
                    c_t[idx],
                    c_s[idx],
                    ls[idx] - lt[idx],
                    cs,
                    pow2,
                    n_away,
                    3,
                    6,
                    actions,
                    child_pairs,
                )

            lt_more = lt > ls
            if np.any(lt_more):
                idx = np.flatnonzero(lt_more)
                _classify_diff_level_pairs(
                    idx,
                    c_s[idx],
                    c_t[idx],
                    lt[idx] - ls[idx],
                    ct,
                    pow2,
                    n_away,
                    4,
                    5,
                    actions,
                    child_pairs,
                )

        for code in range(1, 5):
            mask = actions == code
            if np.any(mask):
                list_t[code - 1].append(ft[mask])
                list_s[code - 1].append(fs[mask])

        desc = actions >= 5
        if not np.any(desc):
            break

        desc_t = np.ascontiguousarray(ft[desc], dtype=np.int32)
        desc_s = np.ascontiguousarray(fs[desc], dtype=np.int32)
        desc_act = np.ascontiguousarray(actions[desc], dtype=np.int32)
        row_lens = np.ascontiguousarray(child_pairs[desc], dtype=np.int64)
        offsets_i64 = np.zeros(desc_t.shape[0] + 1, dtype=np.int64)
        np.cumsum(row_lens, out=offsets_i64[1:])
        n_out = int(offsets_i64[-1])
        if n_out == 0:
            break

        if queue is not None:
            offsets = (
                offsets_i64.astype(np.int32, copy=False)
                if n_out <= np.iinfo(np.int32).max
                else offsets_i64
            )
            out_t_dev = to_device(queue, np.empty(n_out, dtype=np.int64))
            out_s_dev = to_device(queue, np.empty(n_out, dtype=np.int64))
            expand_sched.launch(
                queue,
                desc_t=to_device(queue, desc_t),
                desc_s=to_device(queue, desc_s),
                desc_action=to_device(queue, desc_act),
                packed_children=packed_ch_dev,
                child_counts=ch_counts_dev,
                div_lut=div_lut_dev,
                mod_lut=mod_lut_dev,
                row_lens_d=to_device(queue, row_lens),
                out_t=Rows(out_t_dev, offsets=to_device(queue, offsets)),
                out_s=Rows(out_s_dev, offsets=to_device(queue, offsets)),
                checking_once=("child_counts", "div_lut", "mod_lut"),
            )
            ft = to_host(queue, out_t_dev).astype(np.int32, copy=False)
            fs = to_host(queue, out_s_dev).astype(np.int32, copy=False)
        else:
            t_parts: list[np.ndarray] = []
            s_parts: list[np.ndarray] = []

            m5 = desc_act == 5
            if np.any(m5):
                t5, s5 = desc_t[m5], desc_s[m5]
                c5 = ch_counts[t5].astype(np.int64, copy=False)
                tot5 = int(c5.sum())
                if tot5 > 0:
                    cum5 = np.cumsum(c5)
                    pos5 = np.arange(tot5, dtype=np.int64) - np.repeat(cum5 - c5, c5)
                    t_parts.append(packed_ch[np.repeat(t5, c5), pos5])
                    s_parts.append(np.repeat(s5, c5))

            m6 = desc_act == 6
            if np.any(m6):
                t6, s6 = desc_t[m6], desc_s[m6]
                c6 = ch_counts[s6].astype(np.int64, copy=False)
                tot6 = int(c6.sum())
                if tot6 > 0:
                    cum6 = np.cumsum(c6)
                    pos6 = np.arange(tot6, dtype=np.int64) - np.repeat(cum6 - c6, c6)
                    t_parts.append(np.repeat(t6, c6))
                    s_parts.append(packed_ch[np.repeat(s6, c6), pos6])

            m7 = desc_act == 7
            if np.any(m7):
                t7, s7 = desc_t[m7], desc_s[m7]
                ct7 = ch_counts[t7].astype(np.int64, copy=False)
                cs7 = ch_counts[s7].astype(np.int64, copy=False)
                cnt7 = ct7 * cs7
                tot7 = int(cnt7.sum())
                if tot7 > 0:
                    cum7 = np.cumsum(cnt7)
                    k7 = np.arange(tot7, dtype=np.int64) - np.repeat(
                        cum7 - cnt7, cnt7
                    )
                    cs7_rep = np.repeat(cs7, cnt7)
                    t_parts.append(
                        packed_ch[np.repeat(t7, cnt7), div_lut[cs7_rep, k7]]
                    )
                    s_parts.append(
                        packed_ch[np.repeat(s7, cnt7), mod_lut[cs7_rep, k7]]
                    )

            if len(t_parts) == 1:
                ft = np.ascontiguousarray(t_parts[0], dtype=np.int32)
                fs = np.ascontiguousarray(s_parts[0], dtype=np.int32)
            else:
                ft = np.concatenate(t_parts).astype(np.int32, copy=False)
                fs = np.concatenate(s_parts).astype(np.int32, copy=False)

    def _cat(idx: int) -> tuple[np.ndarray, np.ndarray]:
        if not list_t[idx]:
            return _empty_pair_arrays()
        return (
            np.concatenate(list_t[idx]).astype(np.int32, copy=False),
            np.concatenate(list_s[idx]).astype(np.int32, copy=False),
        )

    return _cat(0), _cat(1), _cat(2), _cat(3)


def _normalize_chunks(
    chunks: Iterable[Any],
    n_boxes: int,
) -> list[tuple[int, int]]:
    """Normalize chunk descriptors into validated ``(start, end)`` pairs.

    Accepts ``(start, end)`` tuples, Python ``slice`` objects, or chunk
    descriptors exposing ``.start``/``.stop`` or ``.begin``/``.end``.
    """
    out: list[tuple[int, int]] = []
    for ch in chunks:
        if isinstance(ch, slice):
            start, stop, _ = ch.indices(n_boxes)
        elif hasattr(ch, "start") and hasattr(ch, "stop"):
            start, stop = int(ch.start), int(ch.stop)
        elif hasattr(ch, "begin") and hasattr(ch, "end"):
            start, stop = int(ch.begin), int(ch.end)
        elif hasattr(ch, "start") and hasattr(ch, "end"):
            start, stop = int(ch.start), int(ch.end)
        else:
            start, stop = int(ch[0]), int(ch[1])
        if start < 0 or stop > n_boxes or start > stop:
            raise ValueError(
                f"invalid chunk bounds ({start}, {stop}) for n_boxes={n_boxes}"
            )
        out.append((start, stop))
    return out


_USE_PLAN_QUEUE: Any = object()


class TraversalPlan:
    """Unified multi-mode native FMM traversal plan.

    Exposes the same interaction-list query, per-case compaction, and
    out-of-core halo extraction API regardless of whether the plan resolved to
    ``"implicit_morton"``, ``"dual_tree"``, or ``"explicit_csr"``.
    """

    def __init__(
        self,
        geometry: NativeTreeGeometry,
        requested_mode: TraversalMode,
        resolved_mode: ResolvedTraversalMode,
        morton_table: MortonHashTable,
        memory_report: TraversalMemoryReport,
        *,
        explicit_csr: ExplicitCSRLists | None = None,
        queue: Any | None = None,
        transform: str = "auto",
        colleague_table: Any | None = None,
        cooperative_evaluator: Any | None = None,
        device_tree: Any | None = None,
    ) -> None:
        """Initialize a ``TraversalPlan`` instance."""
        self.geometry = geometry
        self.requested_mode = requested_mode
        self.resolved_mode = resolved_mode
        self.morton_table = morton_table
        self.memory_report = memory_report
        self.explicit_csr = explicit_csr
        self.queue = queue
        self.transform = transform
        self.colleague_table = colleague_table
        self.cooperative_evaluator = cooperative_evaluator
        self.device_tree = device_tree
        self._dtt_cache: (
            tuple[
                tuple[np.ndarray, np.ndarray],
                tuple[np.ndarray, np.ndarray],
                tuple[np.ndarray, np.ndarray],
                tuple[np.ndarray, np.ndarray],
            ]
            | None
        ) = None
        self._level_grid_cache: dict[tuple[int, bool], np.ndarray] = {}

    def _get_level_grid(self, lev: int, *, leaf_only: bool) -> np.ndarray | None:
        """Return dense int32 box-ID grid for *lev* if ``2**(dim*lev) <= 262144``."""
        dim = self.geometry.dim
        grid_size = 1 << (dim * lev)
        if grid_size > 262_144:
            return None
        key = (lev, leaf_only)
        grid = self._level_grid_cache.get(key)
        if grid is not None:
            return grid
        geom = self.geometry
        mask = geom.box_levels == lev
        if leaf_only:
            mask &= geom.is_leaf_mask == 1
        bids = np.flatnonzero(mask).astype(np.int32)
        grid = np.full(grid_size, -1, dtype=np.int32)
        if bids.size > 0:
            c = geom.box_coords[bids]
            if dim == 2:
                flat = (c[:, 0] << lev) | c[:, 1]
            else:
                flat = (c[:, 0] << (2 * lev)) | (c[:, 1] << lev) | c[:, 2]
            grid[flat] = bids
        self._level_grid_cache[key] = grid
        return grid

    def list1_case_specs(self) -> tuple[tuple[int, tuple[int, ...]], ...]:
        """Return ordered ``(dlev, offset)`` specifications for 2:1 List-1 cases."""
        return list1_case_specs_for_dim(self.geometry.dim)

    def _get_dtt_lists(
        self, queue: Any = _USE_PLAN_QUEUE
    ) -> tuple[
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray],
    ]:
        """Run or return cached zero-CSR dual-tree traversal lists."""
        if self._dtt_cache is None:
            q = self.queue if queue is _USE_PLAN_QUEUE else queue
            self._dtt_cache = _run_dual_tree_traversal(
                self.geometry, queue=q, transform=self.transform
            )
        return self._dtt_cache

    def _probe_list1_case_morton(
        self,
        case_id: int,
        leaf_ids: np.ndarray | None = None,
        *,
        queue: Any = _USE_PLAN_QUEUE,
    ) -> CaseInteractionPairs:
        """Probe and compact a single List-1 stencil case via Morton hash."""
        specs = self.list1_case_specs()
        if not (0 <= case_id < len(specs)):
            raise IndexError(
                f"case_id={case_id} out of range [0, {len(specs)})"
            )
        dlev, offset = specs[case_id]
        geom = self.geometry
        dim = geom.dim
        q = self.queue if queue is _USE_PLAN_QUEUE else queue
        assert geom.leaf_box_ids is not None
        l_ids = (
            geom.leaf_box_ids
            if leaf_ids is None
            else np.ascontiguousarray(leaf_ids, dtype=np.int32)
        )
        n_l = int(l_ids.shape[0])
        min_ll, max_ll = geom._leaf_level_bounds
        if n_l == 0 or (dlev != 0 and min_ll == max_ll):
            return _empty_case_pairs(case_id, dlev, offset)

        if q is not None:
            bufs = self.morton_table._device_buffers(geom, q)
            l_dev = bufs["leaf_ids"] if leaf_ids is None else to_device(q, l_ids)
            keys_dev = to_device(q, np.full(n_l, -1, dtype=np.int64))
            chk_once = (
                ("leaf_ids", "box_levels") if leaf_ids is None else ("box_levels",)
            )
            kw: dict[str, Any] = {
                "leaf_ids": l_dev,
                "box_cx": bufs["box_cx"],
                "box_cy": bufs["box_cy"],
                "box_levels": bufs["box_levels"],
                "pow2_diff": bufs["pow2_diff"],
                "out_keys": keys_dev,
                "case_dlev": int(dlev),
                "dx": int(offset[0]),
                "dy": int(offset[1]),
                "checking_once": chk_once,
            }
            if dim == 2:
                sched_fn = _morton_list1_case_keys_2d_schedule
                kw["lut2"] = bufs["lut"]
            else:
                sched_fn = _morton_list1_case_keys_3d_schedule
                kw["box_cz"] = bufs["box_cz"]
                kw["lut3"] = bufs["lut"]
                kw["dz"] = int(offset[2])
            select_1d_schedule(sched_fn, q, self.transform).launch(q, **kw)
            hit_dev = self.morton_table._lookup_keys_dev(
                keys_dev,
                n_l,
                q,
                transform=self.transform,
                leaf_only=True,
                ht_keys_dev=bufs["ht_keys"],
                ht_vals_dev=bufs["ht_vals"],
            )
            active_pos = np.flatnonzero(to_host(q, hit_dev) >= 0).astype(np.int32)
            n_hits = int(active_pos.shape[0])
            if n_hits == 0:
                return _empty_case_pairs(case_id, dlev, offset)
            out_t_dev = to_device(q, np.empty(n_hits, dtype=np.int32))
            out_s_dev = to_device(q, np.empty(n_hits, dtype=np.int32))
            select_1d_schedule(
                _compact_case_pairs_schedule, q, self.transform
            ).launch(
                q,
                leaf_ids=l_dev,
                hit_sbox=hit_dev,
                active_pos=to_device(q, active_pos),
                out_tbox=out_t_dev,
                out_sbox=out_s_dev,
            )
            return CaseInteractionPairs(
                case_id=case_id,
                dlev=dlev,
                offset=offset,
                target_boxes=to_host(q, out_t_dev).astype(np.int32, copy=False),
                source_boxes=to_host(q, out_s_dev).astype(np.int32, copy=False),
            )

        levels = geom.box_levels[l_ids]
        # Prune leaves whose target neighbor level cannot exist in the tree.
        if dlev == -1:
            lev_mask = levels > min_ll
            if not np.any(lev_mask):
                return _empty_case_pairs(case_id, dlev, offset)
            if not np.all(lev_mask):
                l_ids, levels = l_ids[lev_mask], levels[lev_mask]
        elif dlev == 1:
            lev_mask = levels < max_ll
            if not np.any(lev_mask):
                return _empty_case_pairs(case_id, dlev, offset)
            if not np.all(lev_mask):
                l_ids, levels = l_ids[lev_mask], levels[lev_mask]

        coords = geom.box_coords[l_ids]
        off_arr = np.asarray(offset, dtype=np.int64)
        if dlev == 0:
            sl = levels
            cand = coords + off_arr[None, :]
            valid = np.ones(l_ids.shape[0], dtype=bool)
        elif dlev == -1:
            sl = levels - 1
            par = coords & 1
            touching = np.all(off_arr[None, :] * (2 * par - 1) >= 0, axis=1)
            valid = (levels >= 1) & touching
            cand = (coords >> 1) + off_arr[None, :]
        else:
            sl = levels + 1
            cand = (coords << 1) + off_arr[None, :]
            valid = np.ones(l_ids.shape[0], dtype=bool)

        lim = np.int64(1) << np.maximum(sl, 0).astype(np.int64)
        valid &= np.all((cand >= 0) & (cand < lim[:, None]), axis=1)
        if not np.any(valid):
            return _empty_case_pairs(case_id, dlev, offset)
        idxs = np.flatnonzero(valid)
        sl_i, c_i = sl[idxs], cand[idxs]
        lev0 = int(sl_i[0])
        grid = (
            self._get_level_grid(lev0, leaf_only=True)
            if bool(np.all(sl_i == lev0))
            else None
        )
        if grid is not None:
            flat = (
                (c_i[:, 0] << lev0) | c_i[:, 1]
                if dim == 2
                else (c_i[:, 0] << (2 * lev0)) | (c_i[:, 1] << lev0) | c_i[:, 2]
            )
            found = grid[flat]
        else:
            found = self.morton_table.lookup_keys(
                _encode_morton_np(c_i, sl_i, dim), leaf_only=True
            )
        hits = found >= 0
        if not np.any(hits):
            return _empty_case_pairs(case_id, dlev, offset)
        return CaseInteractionPairs(
            case_id=case_id, dlev=dlev, offset=offset,
            target_boxes=np.ascontiguousarray(l_ids[idxs[hits]], dtype=np.int32),
            source_boxes=np.ascontiguousarray(found[hits], dtype=np.int32),
        )

    def compact_list1_case(
        self,
        case_id: int,
        *,
        queue: Any = _USE_PLAN_QUEUE,
    ) -> CaseInteractionPairs:
        """Return dense contiguous ``(tbox, sbox)`` pairs for one List-1 case.

        In ``"implicit_morton"`` mode this probes and compacts only *case_id*
        on-the-fly, requiring roughly ``1/27``th the VRAM of whole-tree List-1
        CSR while keeping GEMM batches dense and branch-free.
        """
        if self.explicit_csr is not None and self.memory_report.is_2to1_balanced:
            return self.explicit_csr.list1_case_pairs[case_id]
        if not self.memory_report.is_2to1_balanced:
            raise ValueError(
                "per-case 2:1 List-1 compaction is only defined for "
                "2:1-balanced trees; use query_list1_pairs() in dual_tree mode"
            )
        if self.resolved_mode == "colleague" and self.colleague_table is not None:
            if queue is _USE_PLAN_QUEUE:
                return self.colleague_table.query_list1_case(case_id)
            return self.colleague_table.query_list1_case(case_id, queue=queue)
        return self._probe_list1_case_morton(case_id, queue=queue)

    def iter_list1_cases(
        self,
        *,
        skip_empty: bool = False,
        queue: Any = _USE_PLAN_QUEUE,
    ) -> Iterator[CaseInteractionPairs]:
        """Yield ``CaseInteractionPairs`` one List-1 stencil case at a time."""
        for cid in range(len(self.list1_case_specs())):
            pairs = self.compact_list1_case(cid, queue=queue)
            if skip_empty and pairs.n_pairs == 0:
                continue
            yield pairs

    def query_list1_pairs(
        self,
        *,
        queue: Any = _USE_PLAN_QUEUE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-1 near-field leaf-leaf pairs as ``(tboxes, sboxes)``."""
        if self.explicit_csr is not None:
            return _csr_to_pairs(
                self.explicit_csr.list1_targets,
                self.explicit_csr.list1_starts,
                self.explicit_csr.list1_lists,
            )
        if self.resolved_mode in ("dual_tree", "cooperative_dual_tree"):
            return self._get_dtt_lists(queue=queue)[0]
        if self.resolved_mode == "colleague" and self.colleague_table is not None:
            if queue is _USE_PLAN_QUEUE:
                return self.colleague_table.query_list1_pairs()
            return self.colleague_table.query_list1_pairs(queue=queue)
        ts, ss = [], []
        for cp in self.iter_list1_cases(skip_empty=True, queue=queue):
            ts.append(cp.target_boxes)
            ss.append(cp.source_boxes)
        if not ts:
            return _empty_pair_arrays()
        return np.concatenate(ts), np.concatenate(ss)

    def _query_list2_morton_for_boxes(
        self,
        query_boxes: np.ndarray,
        *,
        queue: Any = _USE_PLAN_QUEUE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query List-2 same-level cousins for *query_boxes* via Morton hash."""
        qb = np.ascontiguousarray(query_boxes, dtype=np.int32)
        n_q = int(qb.shape[0])
        if n_q == 0:
            return _empty_pair_arrays()
        geom = self.geometry
        dim = geom.dim
        n_slots = 27 if dim == 2 else 189
        q = self.queue if queue is _USE_PLAN_QUEUE else queue

        if q is not None:
            bufs = self.morton_table._device_buffers(geom, q)
            keys_dev = to_device(q, np.full((n_q, n_slots), -1, dtype=np.int64))
            kw: dict[str, Any] = {
                "query_boxes": to_device(q, qb),
                "box_cx": bufs["box_cx"],
                "box_cy": bufs["box_cy"],
                "box_levels": bufs["box_levels"],
                "list2_offsets_shifted": bufs["list2_offsets_shifted"],
                "pow2_table": bufs["pow2"],
                "out_keys": keys_dev,
                "checking_once": ("box_levels", "list2_offsets_shifted"),
            }
            if dim == 2:
                sched_fn, kw["lut2"] = _morton_list2_keys_2d_schedule, bufs["lut"]
            else:
                sched_fn = _morton_list2_keys_3d_schedule
                kw["box_cz"] = bufs["box_cz"]
                kw["lut3"] = bufs["lut"]
            select_2d_schedule(sched_fn, q, self.transform, n_q, n_slots).launch(
                q, **kw
            )
            out_flat_dev = self.morton_table._lookup_keys_dev(
                keys_dev.reshape(n_q * n_slots),
                n_q * n_slots,
                q,
                transform=self.transform,
                leaf_only=False,
                ht_keys_dev=bufs["ht_keys"],
                ht_vals_dev=bufs["ht_vals"],
            )
            out_host = to_host(q, out_flat_dev).reshape(n_q, n_slots)
            qi_idx, slot_idx = np.nonzero(out_host >= 0)
            if qi_idx.size == 0:
                return _empty_pair_arrays()
            return (
                np.ascontiguousarray(qb[qi_idx], dtype=np.int32),
                np.ascontiguousarray(out_host[qi_idx, slot_idx], dtype=np.int32),
            )

        levels = geom.box_levels[qb]
        active = levels >= 1
        if not np.any(active):
            return _empty_pair_arrays()
        qb_a = qb[active]
        lev_a = levels[active]
        off_tbl = _list2_offset_table(dim)
        t_parts: list[np.ndarray] = []
        s_parts: list[np.ndarray] = []
        for lev_raw in np.unique(lev_a).tolist():
            lev = int(lev_raw)
            side = 1 << lev
            lmask = lev_a == lev
            qb_l = qb_a[lmask]
            c_l = geom.box_coords[qb_l].astype(np.int32, copy=False)
            par = (c_l[:, 0] & 1) | ((c_l[:, 1] & 1) << 1)
            if dim == 3:
                par = par | ((c_l[:, 2] & 1) << 2)
            offs = off_tbl[par]
            sx = c_l[:, 0:1] + offs[:, :, 0]
            sy = c_l[:, 1:2] + offs[:, :, 1]
            in_b = (sx >= 0) & (sx < side) & (sy >= 0) & (sy < side)
            if dim == 3:
                sz = c_l[:, 2:3] + offs[:, :, 2]
                in_b &= (sz >= 0) & (sz < side)
            qi_idx, slot_idx = np.nonzero(in_b)
            if qi_idx.size == 0:
                continue
            gx = sx[qi_idx, slot_idx]
            gy = sy[qi_idx, slot_idx]
            grid = self._get_level_grid(lev, leaf_only=False)
            if grid is not None:
                flat = (
                    (gx << lev) | gy
                    if dim == 2
                    else (gx << (2 * lev)) | (gy << lev) | sz[qi_idx, slot_idx]
                )
                found = grid[flat]
            else:
                cand_l = (
                    np.stack([gx, gy], axis=1)
                    if dim == 2
                    else np.stack([gx, gy, sz[qi_idx, slot_idx]], axis=1)
                )
                found = self.morton_table.lookup_keys(
                    _encode_morton_np(
                        cand_l, np.full(qi_idx.size, lev, dtype=np.int32), dim
                    )
                )
            hits = found >= 0
            if np.any(hits):
                t_parts.append(qb_l[qi_idx[hits]])
                s_parts.append(found[hits])
        if not t_parts:
            return _empty_pair_arrays()
        if len(t_parts) == 1:
            return (
                np.ascontiguousarray(t_parts[0], dtype=np.int32),
                np.ascontiguousarray(s_parts[0], dtype=np.int32),
            )
        return (
            np.ascontiguousarray(np.concatenate(t_parts), dtype=np.int32),
            np.ascontiguousarray(np.concatenate(s_parts), dtype=np.int32),
        )

    def query_list2_pairs(
        self,
        *,
        queue: Any = _USE_PLAN_QUEUE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-2 same-level M2L pairs as ``(tboxes, sboxes)``."""
        if self.explicit_csr is not None:
            return _csr_to_pairs(
                self.explicit_csr.list2_targets,
                self.explicit_csr.list2_starts,
                self.explicit_csr.list2_lists,
            )
        if self.resolved_mode in ("dual_tree", "cooperative_dual_tree"):
            return self._get_dtt_lists(queue=queue)[1]
        if self.resolved_mode == "colleague" and self.colleague_table is not None:
            if queue is _USE_PLAN_QUEUE:
                return self.colleague_table.query_list2_pairs()
            return self.colleague_table.query_list2_pairs(queue=queue)
        return self._query_list2_morton_for_boxes(
            np.arange(self.geometry.n_boxes, dtype=np.int32), queue=queue
        )

    def _query_list3_morton_for_leaves(
        self,
        leaf_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query 2:1-balanced List-3 pairs for *leaf_ids* via O(1) Morton hash."""
        geom = self.geometry
        min_ll, max_ll = geom._leaf_level_bounds
        l_ids = np.ascontiguousarray(leaf_ids, dtype=np.int32)
        if l_ids.size == 0 or min_ll == max_ll:
            return _empty_pair_arrays()
        levels = geom.box_levels[l_ids]
        mask = levels < max_ll
        if not np.any(mask):
            return _empty_pair_arrays()
        if not np.all(mask):
            l_ids, levels = l_ids[mask], levels[mask]
        dim = geom.dim
        sl = levels + 1
        cand = (geom.box_coords[l_ids] << 1)[:, None, :] + _list3_fine_offsets(dim)[
            None, :, :
        ]
        lim = (np.int64(1) << sl.astype(np.int64))[:, None, None]
        li_idx, oi_idx = np.nonzero(np.all((cand >= 0) & (cand < lim), axis=2))
        if li_idx.size == 0:
            return _empty_pair_arrays()
        found = self.morton_table.lookup_keys(
            _encode_morton_np(cand[li_idx, oi_idx], sl[li_idx], dim)
        )
        hits = found >= 0
        if not np.any(hits):
            return _empty_pair_arrays()
        return (
            np.ascontiguousarray(l_ids[li_idx[hits]], dtype=np.int32),
            np.ascontiguousarray(found[hits], dtype=np.int32),
        )

    def _query_list4_morton_for_boxes(
        self,
        box_ids: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Query 2:1-balanced List-4 pairs for *box_ids* via O(1) Morton hash."""
        geom = self.geometry
        min_ll, max_ll = geom._leaf_level_bounds
        b_ids = np.ascontiguousarray(box_ids, dtype=np.int32)
        if b_ids.size == 0 or min_ll == max_ll:
            return _empty_pair_arrays()
        levels = geom.box_levels[b_ids]
        active = levels > min_ll
        if not np.any(active):
            return _empty_pair_arrays()
        b_a = b_ids[active]
        coords = geom.box_coords[b_a]
        sl = levels[active] - 1
        offs = _list4_parent_offsets(geom.dim)
        sep_mask = np.any(
            offs[None, :, :] * (2 * (coords & 1)[:, None, :] - 1) < 0, axis=2
        )
        cand = (coords >> 1)[:, None, :] + offs[None, :, :]
        lim = (np.int64(1) << sl.astype(np.int64))[:, None, None]
        bi_idx, oi_idx = np.nonzero(
            sep_mask & np.all((cand >= 0) & (cand < lim), axis=2)
        )
        if bi_idx.size == 0:
            return _empty_pair_arrays()
        found = self.morton_table.lookup_keys(
            _encode_morton_np(cand[bi_idx, oi_idx], sl[bi_idx], geom.dim),
            leaf_only=True,
        )
        hits = found >= 0
        if not np.any(hits):
            return _empty_pair_arrays()
        return (
            np.ascontiguousarray(b_a[bi_idx[hits]], dtype=np.int32),
            np.ascontiguousarray(found[hits], dtype=np.int32),
        )

    def query_list3_pairs(
        self, *, queue: Any = _USE_PLAN_QUEUE
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-3 (leaf target, finer well-separated source) pairs."""
        if self.explicit_csr is not None:
            c = self.explicit_csr
            return _csr_to_pairs(c.list3_targets, c.list3_starts, c.list3_lists)
        if self.resolved_mode in ("dual_tree", "cooperative_dual_tree"):
            return self._get_dtt_lists(queue=queue)[2]
        if self.resolved_mode == "colleague" and self.colleague_table is not None:
            return self.colleague_table.query_list3_pairs()
        assert self.geometry.leaf_box_ids is not None
        return self._query_list3_morton_for_leaves(self.geometry.leaf_box_ids)

    def query_list4_pairs(
        self, *, queue: Any = _USE_PLAN_QUEUE
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-4 (finer target, coarser well-separated leaf) pairs."""
        if self.explicit_csr is not None:
            c = self.explicit_csr
            return _csr_to_pairs(c.list4_targets, c.list4_starts, c.list4_lists)
        if self.resolved_mode in ("dual_tree", "cooperative_dual_tree"):
            return self._get_dtt_lists(queue=queue)[3]
        if self.resolved_mode == "colleague" and self.colleague_table is not None:
            return self.colleague_table.query_list4_pairs()
        return self._query_list4_morton_for_boxes(
            np.arange(self.geometry.n_boxes, dtype=np.int32)
        )

    def evaluate_cooperative(
        self,
        charges: np.ndarray,
        *,
        target_box_ids: np.ndarray | None = None,
    ) -> Any:
        """Evaluate Laplace potentials via the Stage-3 cooperative dual-tree walk."""
        if self.cooperative_evaluator is None:
            raise RuntimeError(
                "evaluate_cooperative() requires a plan constructed with "
                "device_tree (via build_device_traversal_plan or "
                "mode='cooperative_dual_tree')"
            )
        return self.cooperative_evaluator.evaluate(
            charges, target_box_ids=target_box_ids
        )

    def extract_subtree_halos(
        self,
        chunks: Iterable[Any],
        *,
        ordering: Literal["morton", "raw"] = "morton",
        queue: Any | None = None,
        scopes: Iterable[str] | None = None,
    ) -> list[SubtreeHaloSpec]:
        """Extract thin List-1/2/3/4 surface halos for out-of-core subtree chunks."""
        return extract_subtree_halos(
            self.geometry,
            chunks,
            plan=self,
            ordering=ordering,
            queue=queue,
            scopes=scopes,
        )


def _build_explicit_csr_from_plan(
    geom: NativeTreeGeometry,
    morton_table: MortonHashTable,
    is_balanced: bool,
    *,
    queue: Any | None = None,
    transform: str = "auto",
) -> ExplicitCSRLists:
    """Build case-grouped explicit CSR lists without ``boxtree``."""
    assert geom.leaf_box_ids is not None
    all_boxes = np.arange(geom.n_boxes, dtype=np.int32)
    dummy_report = TraversalMemoryReport(
        geom.n_boxes, geom.n_leaves, geom.dim, is_balanced, 1 if is_balanced else 2,
        "implicit_morton" if is_balanced else "dual_tree", "csr build helper",
        morton_table.nbytes, 12 * geom.n_leaves, 0, 0, 0, 1.0,
    )
    build_q = None if geom.n_boxes < 32_768 else queue
    if is_balanced:
        helper = TraversalPlan(
            geom, "implicit_morton", "implicit_morton", morton_table, dummy_report,
            queue=build_q, transform=transform,
        )
        case_pairs = tuple(
            helper.compact_list1_case(cid, queue=build_q)
            for cid in range(len(list1_case_specs_for_dim(geom.dim)))
        )
        non_empty = [c for c in case_pairs if c.n_pairs > 0]
        empty = np.empty(0, dtype=np.int32)
        l1_t = (
            np.concatenate([c.target_boxes for c in non_empty])
            if non_empty
            else empty
        )
        l1_s = (
            np.concatenate([c.source_boxes for c in non_empty])
            if non_empty
            else empty
        )
        l2_t, l2_s = helper.query_list2_pairs(queue=build_q)
        l3_t, l3_s = helper.query_list3_pairs(queue=build_q)
        l4_t, l4_s = helper.query_list4_pairs(queue=build_q)
    else:
        (l1_t, l1_s), (l2_t, l2_s), (l3_t, l3_s), (l4_t, l4_s) = (
            _run_dual_tree_traversal(geom, queue=build_q, transform=transform)
        )
        case_pairs = ()

    l1_tgt, l1_st, l1_ls = _pairs_to_csr(geom.leaf_box_ids, l1_t, l1_s)
    l2_tgt, l2_st, l2_ls = _pairs_to_csr(all_boxes, l2_t, l2_s)
    l3_tgt, l3_st, l3_ls = _pairs_to_csr(geom.leaf_box_ids, l3_t, l3_s)
    l4_tgt, l4_st, l4_ls = _pairs_to_csr(all_boxes, l4_t, l4_s)
    return ExplicitCSRLists(
        l1_tgt, l1_st, l1_ls, case_pairs, l2_tgt, l2_st, l2_ls,
        l3_tgt, l3_st, l3_ls, l4_tgt, l4_st, l4_ls,
    )


_EXPLICIT_CSR_SOFT_CAP_BYTES = 64 * 1024 * 1024
_EXPLICIT_CSR_MAX_BOXES = 65_536


def _tree_topology_metrics(geom: NativeTreeGeometry) -> tuple[int, float]:
    """Return ``(leaf_level_span, spatial_occupancy)`` describing adaptivity.

    ``leaf_level_span`` is ``max_leaf_level - min_leaf_level`` (``0`` for a
    uniform tree). ``spatial_occupancy`` is the box-count-weighted mean fill
    fraction ``n_boxes(lev) / 2**(dim * lev)`` over levels ``lev >= 2``
    (``1.0`` for uniform trees, approaching ``0`` for sparse clustered trees).
    """
    min_ll, max_ll = geom._leaf_level_bounds
    leaf_level_span = max(0, int(max_ll) - int(min_ll))
    if geom.n_levels <= 2:
        return leaf_level_span, 1.0
    counts = np.bincount(geom.box_levels, minlength=geom.n_levels)
    total_w = 0.0
    weighted_occ = 0.0
    for lev in range(2, geom.n_levels):
        cnt = int(counts[lev])
        if cnt <= 0:
            continue
        cap_lev = float(1 << (geom.dim * lev))
        occ = min(1.0, float(cnt) / cap_lev)
        weighted_occ += float(cnt) * occ
        total_w += float(cnt)
    spatial_occupancy = (weighted_occ / total_w) if total_w > 0.0 else 1.0
    return leaf_level_span, float(spatial_occupancy)


def _estimate_traversal_mode_costs(
    geom: NativeTreeGeometry,
    *,
    is_balanced: bool,
    leaf_level_span: int,
    spatial_occupancy: float,
    est_total_csr: int,
    n_rhs_hint: int,
    max_vram_bytes: int | None,
) -> tuple[dict[ResolvedTraversalMode, float], bool]:
    """Estimate normalized multi-RHS traversal cost for each native mode.

    Returns ``(costs, csr_blocked_by_vram)`` where lower cost is faster and
    ``math.inf`` denotes an infeasible mode.
    """
    r_hint = max(1, int(n_rhs_hint))
    dim = geom.dim
    n_boxes = max(1, geom.n_boxes)
    n_leaves = max(1, geom.n_leaves)
    _, max_ll = geom._leaf_level_bounds
    same_l1 = 3**dim
    l2_slots = (6**dim) - same_l1
    n_l1_cases = len(list1_case_specs_for_dim(dim))
    dense_grid_max_lev = 9 if dim == 2 else 6

    # 1) implicit_morton (valid only for strictly 2:1-balanced trees)
    if not is_balanced:
        c_morton_per_rhs = math.inf
        cost_morton = math.inf
    elif leaf_level_span == 0:
        # Uniform tree: only 3^d same-level List-1 cases + direct level-grid.
        grid_factor = 0.35 if max_ll <= dense_grid_max_lev else 0.9
        c_morton_per_rhs = (
            float(n_leaves * same_l1) * grid_factor
            + float(n_boxes * l2_slots) * 0.25
        )
        cost_morton = float(r_hint) * c_morton_per_rhs
    else:
        # Adaptive 2:1 tree: probes all 28 (2D) / 109 (3D) List-1 cases plus
        # List 2/3/4 hash slots; sparse/clustered trees incur empty-probe waste.
        hash_penalty = 1.0 if max_ll <= dense_grid_max_lev else 2.2
        sparsity_penalty = 1.0 + 3.5 * max(0.0, 0.55 - spatial_occupancy) * max(
            1, leaf_level_span
        )
        c_morton_per_rhs = (
            hash_penalty
            * sparsity_penalty
            * (
                float(n_leaves * n_l1_cases) * 0.65
                + float(n_boxes * l2_slots) * 0.45
            )
        )
        cost_morton = float(r_hint) * c_morton_per_rhs

    # 2) dual_tree (valid for all trees; skips empty space on sparse/clustered)
    dtt_work_factor = (0.35 + 0.65 * spatial_occupancy) * (
        1.0 + 0.06 * float(leaf_level_span)
    )
    c_dtt_pass = dtt_work_factor * (
        float(n_leaves * same_l1) * 2.4 + float(n_boxes * l2_slots) * 0.85
    )
    # Dual-tree caches its frontier lists on the plan across repeated RHS on
    # the same tree, while paying per-RHS level slicing.
    cost_dtt = c_dtt_pass + float(r_hint - 1) * (0.30 * c_dtt_pass)

    # 3) explicit_csr (amortizes build across multi-RHS when within VRAM cap)
    vram_cap = (
        int(max_vram_bytes)
        if max_vram_bytes is not None
        else _EXPLICIT_CSR_SOFT_CAP_BYTES
    )
    csr_blocked_by_vram = (
        max_vram_bytes is not None and est_total_csr > int(max_vram_bytes)
    )
    csr_eligible = (
        n_boxes <= _EXPLICIT_CSR_MAX_BOXES and est_total_csr <= vram_cap
    )
    if csr_eligible:
        base_build = c_morton_per_rhs if is_balanced else c_dtt_pass
        # Materializing + sorting all 4 CSR lists amortizes over repeated RHS;
        # each subsequent solve then pays near-zero CSR lookup overhead.
        c_csr_build = 2.6 * min(base_build, c_dtt_pass)
        c_csr_apply = 0.06 * (
            float(n_leaves * same_l1) + float(n_boxes * l2_slots) * 0.25
        )
        cost_csr = c_csr_build + float(r_hint) * c_csr_apply
    else:
        cost_csr = math.inf

    return (
        {
            "implicit_morton": float(cost_morton),
            "dual_tree": float(cost_dtt),
            "explicit_csr": float(cost_csr),
        },
        csr_blocked_by_vram,
    )


def build_traversal_plan(
    geom: NativeTreeGeometry,
    *,
    mode: TraversalMode = "auto",
    queue: Any | None = None,
    transform: str = "auto",
    n_rhs_hint: int = 1,
    max_vram_bytes: int | None = None,
    prefer_device_traversal: bool = False,
    device_backend: Any = "auto",
    device_tree: Any | None = None,
    cooperative_order: int | None = None,
    cooperative_theta: float | None = None,
) -> TraversalPlan:
    """Build a unified ``TraversalPlan`` selecting or honoring *mode*.

    Parameters
    ----------
    geom:
        Raw native tree geometry (no ``boxtree`` dependency).
    mode:
        One of ``"colleague"``, ``"cooperative_dual_tree"``,
        ``"implicit_morton"``, ``"dual_tree"``, ``"explicit_csr"``,
        or ``"auto"``.
    queue:
        Optional PyOpenCL ``CommandQueue``; when given, Loopty OpenCL kernels
        run on the device.
    transform:
        Loopty schedule transform hint (``"auto"``, ``"cpu"``, or ``"gpu"``).
    n_rhs_hint:
        Expected number of right-hand sides / matvecs reusing this traversal.
        Used by the ``"auto"`` cost model to amortize ``"explicit_csr"`` setup
        over repeated applies when within *max_vram_bytes*.
    max_vram_bytes:
        Optional VRAM budget in bytes used by ``"auto"`` mode.
    prefer_device_traversal:
        When ``True`` and ``mode="auto"``, selects the Wave-16 device-resident
        strategies: Stage 2 ``"colleague"`` for uniform / 2:1-balanced trees
        and Stage 3 ``"cooperative_dual_tree"`` for deeply unbalanced non-2:1
        trees (``max_level_jump >= 2``).
    device_backend:
        Backend selector (``"auto"``, ``"loopty-c"``, ``"opencl"``, ``"numpy"``)
        used when constructing Stage-2 ``ColleagueTable`` or Stage-3
        ``DeviceCooperativeDualTree`` structures.
    device_tree:
        Optional Stage-1 :class:`~volumential._runtime.device_traversal.DeviceTree`
        carrying sorted particle ranges for Stage-3 cooperative evaluation.
    cooperative_order:
        Optional multipole order override for Stage-3 cooperative evaluation.
    cooperative_theta:
        Optional MAC opening angle override for Stage-3 cooperative evaluation.
    """
    valid_modes = (
        "colleague",
        "cooperative_dual_tree",
        "implicit_morton",
        "dual_tree",
        "explicit_csr",
        "auto",
    )
    if mode not in valid_modes:
        raise ValueError(f"unknown traversal mode={mode!r}")

    if device_tree is not None and (
        int(device_tree.dim) != geom.dim
        or int(device_tree.n_boxes) != geom.n_boxes
        or int(device_tree.n_levels) != geom.n_levels
        or not np.array_equal(device_tree.levels, geom.box_levels)
        or (
            geom.parent_box_ids is not None
            and not np.array_equal(device_tree.parents, geom.parent_box_ids)
        )
    ):
        raise ValueError(
            "Supplied device_tree does not match geom topology/box numbering"
        )

    morton_table = build_morton_hash_table(
        geom, queue=queue, transform=transform
    )
    is_balanced, max_jump = _check_balance_and_max_jump(geom, morton_table)
    leaf_level_span, spatial_occupancy = _tree_topology_metrics(geom)

    est_l1_bytes = 4 * (geom.n_leaves * (3**geom.dim) + geom.n_leaves + 1)
    est_l2_bytes = 4 * (
        geom.n_boxes * ((6**geom.dim) - (3**geom.dim)) + geom.n_boxes + 1
    )
    est_total_csr = est_l1_bytes + est_l2_bytes
    per_case_peak = 12 * geom.n_leaves

    costs, csr_blocked_by_vram = _estimate_traversal_mode_costs(
        geom,
        is_balanced=is_balanced,
        leaf_level_span=leaf_level_span,
        spatial_occupancy=spatial_occupancy,
        est_total_csr=est_total_csr,
        n_rhs_hint=n_rhs_hint,
        max_vram_bytes=max_vram_bytes,
    )

    resolved: ResolvedTraversalMode
    if mode == "colleague":
        if not is_balanced:
            raise ValueError(
                f"mode='colleague' requires a 2:1-balanced tree "
                f"(got max_level_jump={max_jump}); use "
                f"mode='cooperative_dual_tree' or mode='dual_tree' for "
                f"deeply unbalanced trees"
            )
        resolved = "colleague"
        reason = "explicitly requested Stage-2 colleague[3^d] zero-hash mode"
    elif mode == "cooperative_dual_tree":
        resolved = "cooperative_dual_tree"
        reason = (
            "explicitly requested Stage-3 32-lane cooperative_dual_tree mode"
        )
    elif mode == "implicit_morton":
        if not is_balanced:
            raise ValueError(
                f"mode='implicit_morton' requires a 2:1-balanced tree "
                f"(got max_level_jump={max_jump}); use mode='dual_tree' or "
                f"mode='auto' for deeply unbalanced trees"
            )
        resolved = "implicit_morton"
        reason = "explicitly requested implicit_morton zero-CSR mode"
    elif mode == "dual_tree":
        resolved = "dual_tree"
        reason = "explicitly requested zero-CSR dual_tree mode"
    elif mode == "explicit_csr":
        resolved, reason = (
            "explicit_csr",
            "explicitly requested Morton-built explicit_csr mode",
        )
    elif prefer_device_traversal:
        if is_balanced:
            est_colleague_bytes = (
                4 * (3**geom.dim) * geom.n_boxes * (2 if queue is not None else 1)
            )
            if (
                max_vram_bytes is not None
                and est_colleague_bytes > int(max_vram_bytes)
            ):
                resolved = "implicit_morton"
                reason = (
                    f"colleague[3^d] working set ({est_colleague_bytes} B) "
                    f"exceeds max_vram_bytes ({max_vram_bytes} B); falling back "
                    f"to zero-CSR implicit_morton"
                )
            else:
                resolved = "colleague"
                reason = (
                    f"Stage-4 auto dispatcher selected Stage-2 colleague[3^d] "
                    f"for 2:1-balanced tree (leaf_level_span={leaf_level_span}, "
                    f"max_level_jump={max_jump})"
                )
        elif device_tree is not None:
            resolved = "cooperative_dual_tree"
            reason = (
                f"Stage-4 auto dispatcher selected Stage-3 32-lane "
                f"cooperative_dual_tree for deeply unbalanced non-2:1 tree "
                f"(max_level_jump={max_jump} >= 2)"
            )
        else:
            resolved = "dual_tree"
            reason = (
                f"deeply unbalanced non-2:1 tree (max_level_jump={max_jump} >= 2) "
                f"without DeviceTree particle storage; selected list-only dual_tree"
            )
    else:
        # Cost-model-driven auto selection across implicit_morton, dual_tree,
        # and explicit_csr respecting 2:1 balance and max_vram_bytes.
        resolved = min(
            ("implicit_morton", "dual_tree", "explicit_csr"),
            key=lambda m: costs[m],
        )
        if not is_balanced and resolved == "dual_tree":
            reason = (
                f"deeply unbalanced tree (max_level_jump={max_jump} >= 2) "
                f"requires dual_tree traversal"
            )
        elif resolved == "explicit_csr":
            reason = (
                f"cost model selected explicit_csr (n_boxes={geom.n_boxes}, "
                f"n_rhs_hint={n_rhs_hint}, csr={est_total_csr} B)"
            )
        elif resolved == "dual_tree":
            if csr_blocked_by_vram:
                reason = (
                    f"explicit CSR ({est_total_csr} B) exceeds max_vram_bytes "
                    f"({max_vram_bytes} B); cost model selected dual_tree "
                    f"(leaf_level_span={leaf_level_span}, "
                    f"occupancy={spatial_occupancy:.3f})"
                )
            else:
                reason = (
                    f"deeply adaptive/clustered tree "
                    f"(leaf_level_span={leaf_level_span}, "
                    f"occupancy={spatial_occupancy:.3f}); "
                    f"cost model selected dual_tree"
                )
        elif csr_blocked_by_vram:
            reason = (
                f"explicit CSR ({est_total_csr} B) exceeds max_vram_bytes "
                f"({max_vram_bytes} B); using zero-CSR implicit_morton"
            )
        else:
            reason = (
                f"2:1-balanced tree (leaf_level_span={leaf_level_span}, "
                f"occupancy={spatial_occupancy:.3f}) using zero-CSR "
                f"implicit_morton hash + per-case compactor"
            )

    explicit_csr: ExplicitCSRLists | None = None
    colleague_table: Any | None = None
    cooperative_evaluator: Any | None = None
    l1_bytes, l2_bytes, total_csr_bytes = est_l1_bytes, est_l2_bytes, est_total_csr
    if resolved == "explicit_csr":
        explicit_csr = _build_explicit_csr_from_plan(
            geom, morton_table, is_balanced, queue=queue, transform=transform
        )
        l1_bytes = int(
            explicit_csr.list1_targets.nbytes
            + explicit_csr.list1_starts.nbytes
            + explicit_csr.list1_lists.nbytes
        )
        l2_bytes = int(
            explicit_csr.list2_targets.nbytes
            + explicit_csr.list2_starts.nbytes
            + explicit_csr.list2_lists.nbytes
        )
        total_csr_bytes = explicit_csr.nbytes
    elif resolved == "colleague":
        from volumential._runtime.device_traversal import build_colleague_table

        colleague_table = build_colleague_table(
            device_tree if device_tree is not None else geom,
            backend=device_backend,
            queue=queue,
            transform=transform,
        )
    elif resolved == "cooperative_dual_tree" and device_tree is not None:
        from volumential._runtime.device_traversal import (
            DeviceCooperativeDualTree,
        )

        cooperative_evaluator = DeviceCooperativeDualTree(
            device_tree,
            order=cooperative_order,
            theta=cooperative_theta,
            backend=device_backend,
            queue=queue,
            transform=transform,
        )

    denom = max(1, morton_table.nbytes + per_case_peak)
    cost_items = tuple(
        (m, costs[m]) for m in ("implicit_morton", "dual_tree", "explicit_csr")
    )
    report = TraversalMemoryReport(
        geom.n_boxes,
        geom.n_leaves,
        geom.dim,
        is_balanced,
        max_jump,
        resolved,
        reason,
        morton_table.nbytes,
        per_case_peak,
        l1_bytes,
        l2_bytes,
        total_csr_bytes,
        float(total_csr_bytes) / float(denom),
        leaf_level_span=leaf_level_span,
        spatial_occupancy=spatial_occupancy,
        mode_cost_estimates=cost_items,
    )
    return TraversalPlan(
        geom,
        mode,
        resolved,
        morton_table,
        report,
        explicit_csr=explicit_csr,
        queue=queue,
        transform=transform,
        colleague_table=colleague_table,
        cooperative_evaluator=cooperative_evaluator,
        device_tree=device_tree,
    )


def _csr_slice_sources(
    starts: np.ndarray,
    lists: np.ndarray,
    rows: np.ndarray,
) -> np.ndarray:
    """Gather all CSR neighbor entries for the selected *rows*."""
    if rows.size == 0 or lists.size == 0:
        return np.empty(0, dtype=np.int32)
    r_starts = starts[rows]
    r_counts = starts[rows + 1] - r_starts
    total = int(r_counts.sum())
    if total == 0:
        return np.empty(0, dtype=np.int32)
    nz = r_counts > 0
    r_starts, r_counts = r_starts[nz], r_counts[nz]
    # Vectorized segmented arange: index = repeat(starts, counts) + intra-row offset
    cum = np.cumsum(r_counts)
    offsets = np.arange(total, dtype=np.int64) - np.repeat(cum - r_counts, r_counts)
    return lists[np.repeat(r_starts, r_counts) + offsets]


_ALL_HALO_SCOPE_NAMES = ("list1", "list2", "list3", "list4")


def _extract_disjoint_halos_from_pairs(
    t_ids: np.ndarray,
    s_ids: np.ndarray,
    chunk_of_box: np.ndarray,
    n_chunks: int,
    n_boxes: int,
) -> list[np.ndarray]:
    """Extract sorted unique external source halos per chunk in one O(nnz) pass."""
    empty = np.empty(0, dtype=np.int32)
    if t_ids.size == 0 or n_chunks == 0:
        return [empty] * n_chunks
    tc = chunk_of_box[t_ids]
    sc = chunk_of_box[s_ids]
    ext = (tc >= 0) & (tc != sc)
    if not np.any(ext):
        return [empty] * n_chunks
    nb64 = np.int64(n_boxes)
    keys = tc[ext].astype(np.int64) * nb64 + s_ids[ext].astype(np.int64)
    uniq_keys = np.unique(keys)
    u_chunks = (uniq_keys // nb64).astype(np.intp, copy=False)
    u_sources = np.ascontiguousarray(uniq_keys % nb64, dtype=np.int32)
    counts = np.bincount(u_chunks, minlength=n_chunks)
    offsets = np.zeros(n_chunks + 1, dtype=np.intp)
    np.cumsum(counts, out=offsets[1:])
    return [
        (
            np.ascontiguousarray(u_sources[int(offsets[c]) : int(offsets[c + 1])])
            if offsets[c + 1] > offsets[c]
            else empty
        )
        for c in range(n_chunks)
    ]


def extract_subtree_halos(
    geom: NativeTreeGeometry,
    chunks: Iterable[Any],
    *,
    plan: TraversalPlan | None = None,
    ordering: Literal["morton", "raw"] = "morton",
    queue: Any | None = None,
    scopes: Iterable[str] | None = None,
    precomputed_pairs: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[SubtreeHaloSpec]:
    """Compute thin List-1/2/3/4 surface halos for Morton-ordered subtree chunks.

    Each chunk ``[start_box : end_box)`` owns a contiguous slice of the box
    ordering (depth-first spatial Morton order by default). When *plan*
    already carries ``explicit_csr``, halos are sliced directly from CSR in
    linear time; otherwise 2:1-balanced trees query the compact Morton hash
    table directly without materializing whole-tree CSR.

    When *scopes* is specified (a subset of ``{"list1", "list2", "list3",
    "list4"}``), only the requested interaction lists are extracted while
    unrequested halo arrays remain empty, avoiding costly List-2 queries when
    only List-1 halos are needed.
    """
    if ordering not in ("morton", "raw"):
        raise ValueError(
            f"unsupported ordering={ordering!r}; expected 'morton' or 'raw'"
        )
    active_scopes: frozenset[str]
    if scopes is None:
        active_scopes = frozenset(_ALL_HALO_SCOPE_NAMES)
    else:
        active_scopes = frozenset(scopes)
        unknown = active_scopes - frozenset(_ALL_HALO_SCOPE_NAMES)
        if unknown:
            raise ValueError(
                f"unsupported halo scopes {sorted(unknown)}; "
                f"expected subset of {list(_ALL_HALO_SCOPE_NAMES)}"
            )

    active_plan = (
        build_traversal_plan(geom, mode="auto", queue=queue)
        if plan is None
        else plan
    )
    box_order = (
        active_plan.morton_table.morton_order
        if ordering == "morton"
        else np.arange(geom.n_boxes, dtype=np.int32)
    )
    norm_chunks = _normalize_chunks(chunks, geom.n_boxes)
    n_chunks = len(norm_chunks)
    is_balanced = active_plan.memory_report.is_2to1_balanced
    is_leaf = geom.is_leaf_mask
    csr = active_plan.explicit_csr
    empty_i32 = np.empty(0, dtype=np.int32)

    # Check if chunks are pairwise disjoint so precomputed pair tables can be
    # partitioned in a single O(n_pairs) vectorized pass.
    owned_per_chunk = [
        np.sort(box_order[s_b:e_b]).astype(np.int32, copy=False)
        for s_b, e_b in norm_chunks
    ]
    chunk_of_box = np.full(geom.n_boxes, -1, dtype=np.int32)
    chunks_disjoint = True
    for cid, owned in enumerate(owned_per_chunk):
        if owned.size > 0:
            if np.any(chunk_of_box[owned] != -1):
                chunks_disjoint = False
                break
            chunk_of_box[owned] = cid

    pre_halos: dict[str, list[np.ndarray]] = {}
    if chunks_disjoint and precomputed_pairs:
        for sc_name in _ALL_HALO_SCOPE_NAMES:
            if sc_name in active_scopes and sc_name in precomputed_pairs:
                pt, ps = precomputed_pairs[sc_name]
                pre_halos[sc_name] = _extract_disjoint_halos_from_pairs(
                    pt, ps, chunk_of_box, n_chunks, geom.n_boxes
                )

    need_per_chunk_scopes = active_scopes - frozenset(pre_halos)

    leaf_row_of_box: np.ndarray | None = None
    if csr is not None and (need_per_chunk_scopes & {"list1", "list3"}):
        leaf_row_of_box = np.full(geom.n_boxes, -1, dtype=np.int32)
        leaf_row_of_box[csr.list1_targets] = np.arange(
            csr.list1_targets.shape[0], dtype=np.int32
        )
    dtt_lists = (
        None
        if (
            csr is not None
            or is_balanced
            or not (need_per_chunk_scopes & {"list1", "list3", "list4"})
        )
        else active_plan._get_dtt_lists(queue=queue)
    )

    specs: list[SubtreeHaloSpec] = []
    n_cases = len(list1_case_specs_for_dim(geom.dim))
    for chunk_idx, ((start_b, end_b), owned) in enumerate(
        zip(norm_chunks, owned_per_chunk, strict=True)
    ):
        owned_leaves = owned[is_leaf[owned] == 1]

        if not need_per_chunk_scopes:
            h1 = pre_halos["list1"][chunk_idx] if "list1" in pre_halos else empty_i32
            h2 = pre_halos["list2"][chunk_idx] if "list2" in pre_halos else empty_i32
            h3 = pre_halos["list3"][chunk_idx] if "list3" in pre_halos else empty_i32
            h4 = pre_halos["list4"][chunk_idx] if "list4" in pre_halos else empty_i32
            halos = (h1, h2, h3, h4)
        else:
            owned_mask = np.zeros(geom.n_boxes, dtype=bool)
            owned_mask[owned] = True

            def _resolve_scope(
                sc_name: str,
                raw_src: np.ndarray,
                *,
                cid: int = chunk_idx,
                omask: np.ndarray = owned_mask,
            ) -> np.ndarray:
                if sc_name not in active_scopes:
                    return empty_i32
                if sc_name in pre_halos:
                    return pre_halos[sc_name][cid]
                if raw_src.size == 0:
                    return empty_i32
                ext = raw_src[~omask[raw_src]]
                if ext.size == 0:
                    return empty_i32
                return np.unique(ext).astype(np.int32, copy=False)

            l1_s = l2_s = l3_s = l4_s = empty_i32
            if csr is not None:
                leaf_rows = empty_i32
                if leaf_row_of_box is not None:
                    leaf_rows = leaf_row_of_box[owned_leaves]
                    leaf_rows = leaf_rows[leaf_rows >= 0]
                if "list1" in need_per_chunk_scopes:
                    l1_s = _csr_slice_sources(
                        csr.list1_starts, csr.list1_lists, leaf_rows
                    )
                if "list2" in need_per_chunk_scopes:
                    l2_s = _csr_slice_sources(
                        csr.list2_starts, csr.list2_lists, owned
                    )
                if "list3" in need_per_chunk_scopes:
                    l3_s = _csr_slice_sources(
                        csr.list3_starts, csr.list3_lists, leaf_rows
                    )
                if "list4" in need_per_chunk_scopes:
                    l4_s = _csr_slice_sources(
                        csr.list4_starts, csr.list4_lists, owned
                    )
            elif is_balanced:
                if "list1" in need_per_chunk_scopes:
                    l1_s_parts = [
                        cp.source_boxes
                        for cid in range(n_cases)
                        if (
                            cp := active_plan._probe_list1_case_morton(
                                cid, owned_leaves, queue=queue
                            )
                        ).n_pairs
                        > 0
                    ]
                    l1_s = np.concatenate(l1_s_parts) if l1_s_parts else empty_i32
                if "list2" in need_per_chunk_scopes:
                    _, l2_s = active_plan._query_list2_morton_for_boxes(
                        owned, queue=queue
                    )
                if "list3" in need_per_chunk_scopes:
                    _, l3_s = active_plan._query_list3_morton_for_leaves(
                        owned_leaves
                    )
                if "list4" in need_per_chunk_scopes:
                    _, l4_s = active_plan._query_list4_morton_for_boxes(owned)
            else:
                if dtt_lists is not None:
                    (dl1_t, dl1_s), _, (dl3_t, dl3_s), (dl4_t, dl4_s) = dtt_lists
                    if "list1" in need_per_chunk_scopes:
                        l1_s = dl1_s[owned_mask[dl1_t]]
                    if "list3" in need_per_chunk_scopes:
                        l3_s = dl3_s[owned_mask[dl3_t]]
                    if "list4" in need_per_chunk_scopes:
                        l4_s = dl4_s[owned_mask[dl4_t]]
                if "list2" in need_per_chunk_scopes:
                    _, l2_s = active_plan._query_list2_morton_for_boxes(
                        owned, queue=queue
                    )

            halos = (
                _resolve_scope("list1", l1_s),
                _resolve_scope("list2", l2_s),
                _resolve_scope("list3", l3_s),
                _resolve_scope("list4", l4_s),
            )

        non_empty = [h for h in halos if h.size > 0]
        if len(non_empty) == 1:
            all_h = non_empty[0]
        elif non_empty:
            all_h = np.unique(np.concatenate(non_empty)).astype(np.int32, copy=False)
        else:
            all_h = empty_i32
        specs.append(
            SubtreeHaloSpec(
                chunk_index=chunk_idx,
                start_box=start_b,
                end_box=end_b,
                owned_boxes=owned,
                owned_leaves=owned_leaves,
                list1_halo_boxes=halos[0],
                list2_halo_boxes=halos[1],
                list3_halo_boxes=halos[2],
                list4_halo_boxes=halos[3],
                all_halo_boxes=all_h,
                halo_ratio=float(all_h.size) / float(max(1, owned.size)),
            )
        )
    return specs


# }}}


__all__ = [
    "CaseInteractionPairs",
    "ExplicitCSRLists",
    "MortonHashTable",
    "NativeTreeGeometry",
    "ResolvedTraversalMode",
    "SubtreeHaloSpec",
    "TraversalMemoryReport",
    "TraversalMode",
    "TraversalPlan",
    "build_adaptive_tree_geometry",
    "build_morton_hash_table",
    "build_traversal_plan",
    "build_uniform_tree_geometry",
    "compact_case_pairs_kernel",
    "dtt_action_kernel",
    "dtt_expand_pairs_kernel",
    "dtt_gap_kernel",
    "extract_subtree_halos",
    "list1_case_specs_for_dim",
    "morton_encode_2d_kernel",
    "morton_encode_3d_kernel",
    "morton_hash_lookup_kernel",
    "morton_hash_slot_kernel",
    "morton_list1_case_keys_2d_kernel",
    "morton_list1_case_keys_3d_kernel",
    "morton_list2_keys_2d_kernel",
    "morton_list2_keys_3d_kernel",
]
