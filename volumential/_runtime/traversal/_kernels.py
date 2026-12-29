# SPDX-License-Identifier: MIT
"""Top-level Loopty ``@kernel`` definitions and schedules for native traversal."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Fin,
    Int,
    Nat,
    Schedule,
    dims,
    kernel,
    reduce_max,
)

from volumential._runtime.schedule import parallel_1d, parallel_2d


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
