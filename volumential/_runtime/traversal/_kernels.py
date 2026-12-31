# SPDX-License-Identifier: MIT
"""Dim-generic Loopty ``@kernel`` definitions and schedules for traversal."""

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


def _morton_dilate_2d_expr(x: Any, y: Any, lut2: Any) -> Any:
    """Pure tracing helper computing bit-free 2D Morton dilation."""
    return (
        (lut2[x % 256] + 2 * lut2[y % 256])
        + 65536 * (lut2[(x // 256) % 256] + 2 * lut2[(y // 256) % 256])
        + 4294967296 * (lut2[(x // 65536) % 256] + 2 * lut2[(y // 65536) % 256])
        + 281474976710656
        * (lut2[(x // 16777216) % 256] + 2 * lut2[(y // 16777216) % 256])
    )


def _morton_dilate_3d_expr(x: Any, y: Any, z: Any, lut3: Any) -> Any:
    """Pure tracing helper computing bit-free 3D Morton dilation."""
    b0 = lut3[x % 256] + 2 * lut3[y % 256] + 4 * lut3[z % 256]
    b1 = (
        lut3[(x // 256) % 256]
        + 2 * lut3[(y // 256) % 256]
        + 4 * lut3[(z // 256) % 256]
    )
    b2 = (
        lut3[(x // 65536) % 256]
        + 2 * lut3[(y // 65536) % 256]
        + 4 * lut3[(z // 65536) % 256]
    )
    return b0 + 16777216 * b1 + 281474976710656 * b2


def _encode_in_bounds(
    sx: Any, sy: Any, sz: Any, lim: Any, lut: Any, sl: Any, dim_val: int
) -> Any:
    """Pure helper: encode 2D/3D Morton key if coordinates are in ``[0, lim)``."""
    if dim_val == 2:
        ok = 0 <= sx < lim and 0 <= sy < lim
        return _morton_dilate_2d_expr(sx, sy, lut) * 32 + sl if ok else -1
    ok = 0 <= sx < lim and 0 <= sy < lim and 0 <= sz < lim
    return _morton_dilate_3d_expr(sx, sy, sz, lut) * 32 + sl if ok else -1


def _list1_key_expr(
    cx: Any, cy: Any, cz: Any, lt: Any, dlev: Any, dx: Any, dy: Any, dz: Any,
    pow2_diff: Any, lut: Any, dim_val: int,
) -> Any:
    """Pure helper generating one 2D/3D List-1 candidate neighbor Morton key."""
    sl = lt + dlev
    if dlev == 0:
        return _encode_in_bounds(
            cx + dx, cy + dy, cz + dz, pow2_diff[32 + lt], lut, sl, dim_val
        )
    if dlev == -1:
        touch = (
            lt >= 1 and dx * (2 * (cx % 2) - 1) >= 0
            and dy * (2 * (cy % 2) - 1) >= 0
            and (dim_val == 2 or dz * (2 * (cz % 2) - 1) >= 0)
        )
        return (
            _encode_in_bounds(
                (cx // 2) + dx, (cy // 2) + dy, (cz // 2) + dz,
                pow2_diff[31 + lt], lut, sl, dim_val,
            )
            if touch
            else -1
        )
    return _encode_in_bounds(
        (cx + dx) + cx, (cy + dy) + cy, (cz + dz) + cz,
        pow2_diff[33 + lt], lut, sl, dim_val,
    )


def _list2_key_expr(
    cx: Any, cy: Any, cz: Any, lev: Any, lim: Any,
    offs: Any, slot: Any, lut: Any, dim_val: int,
) -> Any:
    """Pure tracing helper computing one 2D/3D List-2 candidate Morton key."""
    par = (cx % 2) + 2 * (cy % 2) + (4 * (cz % 2) if dim_val == 3 else 0)
    return _encode_in_bounds(
        cx + (offs[par, 0, slot] - 4),
        cy + (offs[par, 1, slot] - 4),
        cz + (offs[par, 2, slot] - 4) if dim_val == 3 else 0,
        lim, lut, lev, dim_val,
    )


(
    n_items, n_boxes_d, n_leaves_d, n_hits_d, n_query_d, n_slots_d,
    n_pairs_d, dim_d, max_ch_d, max_ch_p1_d, max_ch2_d, row_lens_d,
) = dims(
    "n_items n_boxes_d n_leaves_d n_hits_d n_query_d n_slots_d n_pairs_d "
    "dim_d max_ch_d max_ch_p1_d max_ch2_d row_lens_d"
)


@kernel
def morton_encode_kernel(
    coords: Arr[Fin[n_items], Fin[dim], np.int64],  # noqa: F821
    levels: Arr[Fin[n_items], np.int32],
    lut: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_items], np.int64],
    *,
    dim: Const[int] = 3,
):
    """Encode 2D/3D integer grid coords and levels into packed Morton keys."""
    for i in levels.dom:
        c = (
            _morton_dilate_2d_expr(coords[i, 0], coords[i, 1], lut)
            if dim == 2
            else _morton_dilate_3d_expr(
                coords[i, 0], coords[i, 1], coords[i, 2], lut
            )
        )
        out_keys[i] = c * 32 + levels[i]


@kernel
def morton_hash_slot_kernel(
    query_keys: Arr[Fin[n_items], np.int64],
    out_h0: Arr[Fin[n_items], np.int64],
    cap_val: Int,
):
    """Compute overflow-free Knuth-folded starting hash slots for keys."""
    for i in query_keys.dom:
        k = query_keys[i]
        if k >= 0 and cap_val > 0:
            c0, c1 = k % 65536, (k // 65536) % 65536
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
    """Look up packed Morton keys in an open-addressing linear-probing table."""
    for i in query_keys.dom:
        k, h0 = query_keys[i], query_h0[i] % cap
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


@kernel
def morton_list1_case_keys_kernel(
    leaf_ids: Arr[Fin[n_leaves_d], Fin[n_boxes_d]],
    box_coords: Arr[Fin[n_boxes_d], Fin[dim], np.int32],  # noqa: F821
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    pow2_diff: Arr[Fin[64], np.int64],
    lut: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_leaves_d], np.int64],
    case_dlev: Int,
    dx: Int,
    dy: Int,
    dz: Int,
    *,
    dim: Const[int] = 3,
):
    """Generate candidate 2D/3D List-1 neighbor Morton keys for one case."""
    for i in leaf_ids.dom:
        t = leaf_ids[i]
        cx, cy, lt = box_coords[t, 0], box_coords[t, 1], box_levels[t]
        if dim == 2:
            out_keys[i] = _list1_key_expr(
                cx, cy, 0, lt, case_dlev, dx, dy, 0, pow2_diff, lut, 2
            )
        else:
            cz = box_coords[t, 2]
            out_keys[i] = _list1_key_expr(
                cx, cy, cz, lt, case_dlev, dx, dy, dz, pow2_diff, lut, 3
            )


@kernel
def morton_list2_keys_kernel(
    query_boxes: Arr[Fin[n_query_d], Fin[n_boxes_d]],
    box_coords: Arr[Fin[n_boxes_d], Fin[dim], np.int32],  # noqa: F821
    box_levels: Arr[Fin[n_boxes_d], Fin[30]],
    list2_offsets_shifted: Arr[
        Fin[n_par], Fin[dim], Fin[n_slots_d], Fin[9]  # noqa: F821
    ],
    pow2_table: Arr[Fin[32], np.int64],
    lut: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_query_d], Fin[n_slots_d], np.int64],
    *,
    dim: Const[int] = 3,
    n_par: Const[int] = 8,
):
    """Generate candidate 2D/3D same-level List-2 cousin Morton keys."""
    for qi in query_boxes.dom:
        b = query_boxes[qi]
        cx, cy, lev = box_coords[b, 0], box_coords[b, 1], box_levels[b]
        lim = pow2_table[lev]
        for slot in out_keys.dom[qi]:
            if lev >= 1:
                if dim == 2:
                    out_keys[qi, slot] = _list2_key_expr(
                        cx, cy, 0, lev, lim, list2_offsets_shifted, slot, lut, 2
                    )
                else:
                    out_keys[qi, slot] = _list2_key_expr(
                        cx, cy, box_coords[b, 2], lev, lim,
                        list2_offsets_shifted, slot, lut, 3,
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
    """Gather dense contiguous ``(tbox, sbox)`` pairs for one List-1 case."""
    for k in active_pos.dom:
        idx = active_pos[k]
        out_tbox[k], out_sbox[k] = leaf_ids[idx], hit_sbox[idx]


def _diff_level_gap_expr(fine_c: Any, coarse_c: Any, sc: Any) -> Any:
    """Pure tracing helper for 1D Chebyshev gap between fine/coarse boxes."""
    g_hi, g_lo = fine_c - (coarse_c + 1) * sc, coarse_c * sc - (fine_c + 1)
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
        t, s = pair_t[i], pair_s[i]
        lt, ls = box_levels[t], box_levels[s]
        if dim_d > 0:
            if lt == ls:
                out_gap[i] = reduce_max(
                    (
                        box_coords[t, a] - box_coords[s, a]
                        if box_coords[t, a] >= box_coords[s, a]
                        else box_coords[s, a] - box_coords[t, a]
                    )
                    for a in Fin[dim_d]
                ) - 1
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
    """Classify dual-tree frontier pairs into List 1-4 or child descent."""
    for i in pair_t.dom:
        t, s = pair_t[i], pair_s[i]
        lt, ls = box_levels[t], box_levels[s]
        ct, cs, g = child_counts[t], child_counts[s], pair_gap[i]
        if lt == ls:
            if g >= n_away:
                out_action[i], out_child_pairs[i] = 2, 0
            elif ct == 0 and cs == 0:
                out_action[i], out_child_pairs[i] = 1, 0
            elif ct > 0 and cs > 0:
                out_action[i], out_child_pairs[i] = 7, ct * cs
            elif ct > 0:
                out_action[i], out_child_pairs[i] = 5, ct
            else:
                out_action[i], out_child_pairs[i] = 6, cs
        elif lt < ls:
            if g >= n_away:
                out_action[i], out_child_pairs[i] = 3, 0
            elif cs == 0:
                out_action[i], out_child_pairs[i] = 1, 0
            else:
                out_action[i], out_child_pairs[i] = 6, cs
        elif g >= n_away:
            out_action[i], out_child_pairs[i] = 4, 0
        elif ct == 0:
            out_action[i], out_child_pairs[i] = 1, 0
        else:
            out_action[i], out_child_pairs[i] = 5, ct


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
    """Expand descending dual-tree frontier pairs into ragged child buffers."""
    for i in desc_t.dom:
        t, s, act, cs = desc_t[i], desc_s[i], desc_action[i], child_counts[desc_s[i]]
        for k in out_t.dom[i]:
            if k < max_ch2_d:
                if act == 5:
                    if k < max_ch_d:
                        out_t[i, k], out_s[i, k] = packed_children[t, k], s
                elif act == 6:
                    if k < max_ch_d:
                        out_t[i, k], out_s[i, k] = t, packed_children[s, k]
                else:
                    out_t[i, k] = packed_children[t, div_lut[cs, k]]
                    out_s[i, k] = packed_children[s, mod_lut[cs, k]]


def _make_1d_schedule_fn(kern: Any, loop_name: str):
    """Return a cached 1D ``Schedule`` builder for *kern*."""

    @lru_cache(maxsize=32)
    def _sched(transform_kind: str = "auto", wg_size: int = 1) -> Schedule:
        return parallel_1d(kern, getattr(kern, loop_name), transform_kind, wg_size)

    return _sched


def _make_2d_schedule_fn(kern: Any, outer_name: str, inner_name: str):
    """Return a cached 2D ``Schedule`` builder for *kern*."""

    @lru_cache(maxsize=32)
    def _sched(
        transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
    ) -> Schedule:
        return parallel_2d(
            kern, getattr(kern, outer_name), getattr(kern, inner_name),
            transform_kind, wg_size, outer_wg_size,
        )

    return _sched


morton_encode_2d_kernel = morton_encode_kernel.specialize(dim=2)
morton_encode_3d_kernel = morton_encode_kernel.specialize(dim=3)
morton_list1_case_keys_2d_kernel = morton_list1_case_keys_kernel.specialize(dim=2)
morton_list1_case_keys_3d_kernel = morton_list1_case_keys_kernel.specialize(dim=3)
morton_list2_keys_2d_kernel = morton_list2_keys_kernel.specialize(dim=2, n_par=4)
morton_list2_keys_3d_kernel = morton_list2_keys_kernel.specialize(dim=3, n_par=8)

_morton_encode_schedules = {
    2: _make_1d_schedule_fn(morton_encode_2d_kernel, "i"),
    3: _make_1d_schedule_fn(morton_encode_3d_kernel, "i"),
}
_morton_list1_case_schedules = {
    2: _make_1d_schedule_fn(morton_list1_case_keys_2d_kernel, "i"),
    3: _make_1d_schedule_fn(morton_list1_case_keys_3d_kernel, "i"),
}
_morton_list2_schedules = {
    2: _make_2d_schedule_fn(morton_list2_keys_2d_kernel, "qi", "slot"),
    3: _make_2d_schedule_fn(morton_list2_keys_3d_kernel, "qi", "slot"),
}
_morton_encode_2d_schedule = _morton_encode_schedules[2]
_morton_encode_3d_schedule = _morton_encode_schedules[3]
_morton_hash_slot_schedule = _make_1d_schedule_fn(morton_hash_slot_kernel, "i")
_morton_hash_lookup_schedule = _make_1d_schedule_fn(morton_hash_lookup_kernel, "i")
_morton_list1_case_keys_2d_schedule = _morton_list1_case_schedules[2]
_morton_list1_case_keys_3d_schedule = _morton_list1_case_schedules[3]
_morton_list2_keys_2d_schedule = _morton_list2_schedules[2]
_morton_list2_keys_3d_schedule = _morton_list2_schedules[3]
_compact_case_pairs_schedule = _make_1d_schedule_fn(compact_case_pairs_kernel, "k")
_dtt_gap_schedule = _make_1d_schedule_fn(dtt_gap_kernel, "i")
_dtt_action_schedule = _make_1d_schedule_fn(dtt_action_kernel, "i")
_dtt_expand_pairs_schedule = _make_1d_schedule_fn(dtt_expand_pairs_kernel, "i")
