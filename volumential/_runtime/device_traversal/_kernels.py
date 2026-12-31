# SPDX-License-Identifier: MIT
"""Dim-generic Loopty @kernels for 4-stage device-resident FMM traversal."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    Fin,
    Int,
    Nat,
    dims,
    kernel,
    math as lm,
    reduce_sum,
    scratch,
)

from volumential._runtime.device_traversal._backend import _clz64_portable
from volumential._runtime.traversal._kernels import (
    _morton_dilate_2d_expr as _dilate_2d_29bit,
    _morton_dilate_3d_expr as _dilate_3d_20bit,
)


(
    n_pts_d, n_int_d, n_nodes_d, n_blocks_d, n_bins_d, n_boxes_d, n_lev_d,
    n_lev_boxes_d, n_col_d, n_ch_d, n_slots_d, n_leaves_d, n_query_d, dim_d,
    n_coeff_d, stack_cap_d, n_batch_d, emit_cnt_d,
) = dims(
    "n_pts_d n_int_d n_nodes_d n_blocks_d n_bins_d n_boxes_d n_lev_d "
    "n_lev_boxes_d n_col_d n_ch_d n_slots_d n_leaves_d n_query_d dim_d "
    "n_coeff_d stack_cap_d n_batch_d emit_cnt_d"
)


def _sidx(idx: Any, lim: Any) -> Any:
    """Clamp *idx* to ``0`` whenever outside ``[0, lim)``."""
    return lm.where((idx >= 0) & (idx < lim), idx, 0)


def _leaf_hit(cand: Any, n_boxes_sym: Any, is_leaf: Any, min_v: int = 0) -> Any:
    """Return *cand* if ``min_v <= cand < n_boxes_sym`` and it is a leaf."""
    ok = (cand >= min_v) & (cand < n_boxes_sym)
    return lm.where(ok & (is_leaf[lm.where(ok, cand, 0)] == 1), cand, -1)


def _karras_delta_expr(keys: Any, n_pts_sym: Any, i: Any, j: Any) -> Any:
    """Compute Karras (2012) longest-common-prefix ``delta(i, j)``."""
    in_b = (j >= 0) & (j < n_pts_sym)
    j_s = lm.where(in_b, j, 0)
    ki, kj = keys[i], keys[j_s]
    key_lcp = _clz64_portable(lm.bit_xor(ki, kj))
    tie_lcp = 64 + _clz64_portable(
        lm.bit_xor(lm.cast(i, np.int64), lm.cast(j_s, np.int64))
    )
    return lm.where(in_b, lm.where(ki == kj, tie_lcp, key_lcp), -1)


def _clamp_coord(p: Any, orig: Any, inv_ext: Any, scale: Any, max_c: Any) -> Any:
    """Map one floating coordinate to a clamped integer grid index."""
    r = lm.cast(lm.floor((p - orig) * inv_ext * scale), np.int64)
    return lm.where(r < 0, 0, lm.where(r > max_c, max_c, r))


@kernel
def device_morton_encode_kernel(
    pts: Arr[Fin[n_pts_d], Fin[dim], np.float64],  # noqa: F821
    orig: Arr[Fin[dim], np.float64],  # noqa: F821
    lut: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_pts_d], np.int64],
    out_vals: Arr[Fin[n_pts_d], np.int32],
    inv_ext: np.float64,
    grid_scale: np.float64,
    max_coord: Int,
    *,
    dim: Const[int] = 3,
):
    """Encode 2D/3D particle coordinates into 58/60-bit int64 Morton keys."""
    for i in out_keys.dom:
        cx = _clamp_coord(pts[i, 0], orig[0], inv_ext, grid_scale, max_coord)
        cy = _clamp_coord(pts[i, 1], orig[1], inv_ext, grid_scale, max_coord)
        if dim == 2:
            out_keys[i] = _dilate_2d_29bit(cx, cy, lut)
        else:
            cz = _clamp_coord(pts[i, 2], orig[2], inv_ext, grid_scale, max_coord)
            out_keys[i] = _dilate_3d_20bit(cx, cy, cz, lut)
        out_vals[i] = i


@kernel(non_polyhedral=True)
def radix_histogram_8bit_kernel(
    keys: Arr[Fin[n_pts_d], np.int64],
    hist: Arr[Fin[n_bins_d], Fin[n_blocks_d], np.int32],
    blk_len: Nat,
    shift_bits: Int,
    *,
    block_stride: Const[int] = 1024,
):
    """Build per-block 256-bin 8-bit radix histogram in transposed layout."""
    for b in Fin[n_blocks_d]:
        for bin_i in Fin[n_bins_d]:
            hist[bin_i, b] = 0
        for off in Fin[blk_len]:
            idx = b * block_stride + off
            if off < block_stride and idx < n_pts_d and n_bins_d > 0:
                d = lm.bit_and(lm.rshift(keys[idx], shift_bits), 255)
                ds = _sidx(d, n_bins_d)
                hist[ds, b] = hist[ds, b] + 1


@kernel
def blelloch_scan_blocks_i32_kernel(
    inp: Arr[Fin[n_pts_d], np.int32],
    out: Arr[Fin[n_pts_d], np.int32],
    block_sums: Arr[Fin[n_blocks_d], np.int32],
    blk_len: Nat,
    *,
    block_stride: Const[int] = 256,
):
    """Compute per-block exclusive prefix sum and block totals (int32)."""
    for b in Fin[n_blocks_d]:
        block_sums[b] = 0
        for off in Fin[blk_len]:
            idx = b * block_stride + off
            if off < block_stride and idx < n_pts_d:
                cur = block_sums[b]
                out[idx], block_sums[b] = cur, cur + inp[idx]


@kernel
def blelloch_add_offsets_i32_kernel(
    data: Arr[Fin[n_pts_d], np.int32],
    block_offsets: Arr[Fin[n_blocks_d], np.int32],
    *,
    block_stride: Const[int] = 256,
):
    """Add scanned block offsets to every element in parallel (int32)."""
    for i in data.dom:
        b = i // block_stride
        if b < n_blocks_d:
            data[i] = data[i] + block_offsets[b]


@kernel(non_polyhedral=True)
def radix_compute_pos_8bit_kernel(
    in_keys: Arr[Fin[n_pts_d], np.int64],
    offsets: Arr[Fin[n_bins_d], Fin[n_blocks_d], np.int32],
    out_pos: Arr[Fin[n_pts_d], np.int32],
    blk_len: Nat,
    shift_bits: Int,
    *,
    block_stride: Const[int] = 1024,
):
    """Compute stable global scatter positions from scanned block offsets."""
    for b in Fin[n_blocks_d]:
        for off in Fin[blk_len]:
            idx = b * block_stride + off
            if off < block_stride and idx < n_pts_d and n_bins_d > 0:
                ds = _sidx(
                    lm.bit_and(lm.rshift(in_keys[idx], shift_bits), 255), n_bins_d
                )
                pos = offsets[ds, b]
                out_pos[idx], offsets[ds, b] = pos, pos + 1


@kernel
def radix_apply_scatter_kernel(
    in_keys: Arr[Fin[n_pts_d], np.int64],
    in_vals: Arr[Fin[n_pts_d], np.int32],
    pos: Arr[Fin[n_pts_d], Distinct[Fin[n_pts_d]]],
    out_keys: Arr[Fin[n_pts_d], np.int64],
    out_vals: Arr[Fin[n_pts_d], np.int32],
):
    """Scatter ``(key, value)`` pairs using disjoint destination positions."""
    for i in in_keys.dom:
        p = pos[i]
        out_keys[p], out_vals[p] = in_keys[i], in_vals[i]


@kernel
def karras_radix_tree_kernel(
    keys: Arr[Fin[n_pts_d], np.int64],
    out_left: Arr[Fin[n_int_d], np.int32],
    out_right: Arr[Fin[n_int_d], np.int32],
    out_left_leaf: Arr[Fin[n_int_d], np.int32],
    out_right_leaf: Arr[Fin[n_int_d], np.int32],
    out_delta: Arr[Fin[n_int_d], np.int32],
    out_lo: Arr[Fin[n_int_d], np.int32],
    out_hi: Arr[Fin[n_int_d], np.int32],
    n_log: Nat,
):
    """Construct Karras (2012) binary radix tree over sorted 64-bit keys."""
    for i in out_left.dom:
        if i < n_pts_d and n_pts_d > 1:
            dp = _karras_delta_expr(keys, n_pts_d, i, i + 1)
            dm = _karras_delta_expr(keys, n_pts_d, i, i - 1)
            out_left[i] = lm.where(dp > dm, 1, -1)
            out_right[i], out_lo[i] = lm.where(dp > dm, dm, dp), 2
            for _e in Fin[n_log]:
                lm_c, dd, dmin = out_lo[i], out_left[i], out_right[i]
                go = _karras_delta_expr(keys, n_pts_d, i, i + lm_c * dd) > dmin
                out_lo[i] = lm.where(go, lm_c * 2, lm_c)
            out_hi[i], out_lo[i] = out_lo[i] // 2, 0
            for _b1 in Fin[n_log]:
                tc, lc, dd, dmin = out_hi[i], out_lo[i], out_left[i], out_right[i]
                c1 = (tc >= 1) & (
                    _karras_delta_expr(keys, n_pts_d, i, i + (lc + tc) * dd) > dmin
                )
                out_lo[i], out_hi[i] = lm.where(c1, lc + tc, lc), tc // 2
            out_delta[i] = _karras_delta_expr(
                keys, n_pts_d, i, i + out_lo[i] * out_left[i]
            )
            out_left_leaf[i], out_right_leaf[i] = 0, (out_lo[i] + 1) // 2
            for _b2 in Fin[n_log]:
                tsc, sc = out_right_leaf[i], out_left_leaf[i]
                dd, dn = out_left[i], out_delta[i]
                c2 = (tsc >= 1) & (
                    _karras_delta_expr(keys, n_pts_d, i, i + (sc + tsc) * dd) > dn
                )
                out_left_leaf[i] = lm.where(c2, sc + tsc, sc)
                out_right_leaf[i] = lm.where(tsc > 1, (tsc + 1) // 2, 0)
            out_hi[i] = i + out_lo[i] * out_left[i]
            out_right[i] = (
                i + out_left_leaf[i] * out_left[i]
                + lm.where(out_left[i] < 0, -1, 0)
            )
            out_left[i] = out_right[i]
            out_right[i] = out_left[i] + 1
            out_lo[i] = lm.where(i < out_hi[i], i, out_hi[i])
            out_hi[i] = lm.where(i > out_hi[i], i, out_hi[i])
            out_left_leaf[i] = lm.where(out_lo[i] == out_left[i], 1, 0)
            out_right_leaf[i] = lm.where(out_hi[i] == out_right[i], 1, 0)


@kernel
def iota_i32_kernel(out: Arr[Fin[n_pts_d], np.int32]):
    """Fill ``out[i] = i`` on device."""
    for i in out.dom:
        out[i] = i


@kernel
def karras_scatter_parents_side_kernel(
    child_ids: Arr[Fin[n_int_d], Distinct[Fin[n_pts_d]]],
    is_leaf: Arr[Fin[n_int_d], np.int32],
    internal_parent: Arr[Fin[n_int_d], np.int32],
    leaf_parent: Arr[Fin[n_pts_d], np.int32],
):
    """Scatter Karras parent pointers for one child side (left or right)."""
    for i in child_ids.dom:
        c = child_ids[i]
        if is_leaf[i] == 1:
            leaf_parent[c] = i
        elif c < n_int_d:
            internal_parent[c] = i


@kernel(non_polyhedral=True)
def karras_resolve_oct_rep_kernel(
    k_delta: Arr[Fin[n_int_d], np.int32],
    k_parent: Arr[Fin[n_int_d], np.int32],
    out_lev: Arr[Fin[n_int_d], np.int32],
    out_rep: Arr[Fin[n_int_d], np.int32],
    dim_val: Int,
    pad_bits: Int,
    max_level: Int,
):
    """Compute octree level and canonical octree representative per node."""
    for i in k_delta.dom:
        rl = (k_delta[i] - pad_bits) // dim_val
        out_lev[i] = lm.where(rl < 0, 0, lm.where(rl > max_level, max_level, rl))
        out_rep[i] = i
        for _hop in Fin[2]:
            cur = out_rep[i]
            par_s = _sidx(k_parent[_sidx(cur, n_int_d)], n_int_d)
            prl = (k_delta[par_s] - pad_bits) // dim_val
            plev = lm.where(prl < 0, 0, lm.where(prl > max_level, max_level, prl))
            out_rep[i] = lm.where((cur > 0) & (plev == out_lev[i]), par_s, cur)


@kernel(non_polyhedral=True)
def karras_count_octree_boxes_kernel(
    k_lev: Arr[Fin[n_int_d], np.int32],
    k_rep: Arr[Fin[n_int_d], np.int32],
    k_lo: Arr[Fin[n_int_d], np.int32],
    k_hi: Arr[Fin[n_int_d], np.int32],
    k_parent: Arr[Fin[n_int_d], np.int32],
    leaf_parent: Arr[Fin[n_pts_d], np.int32],
    out_emit_cnt: Arr[Fin[n_nodes_d], np.int32],
    out_start_lev: Arr[Fin[n_nodes_d], np.int32],
    out_p_lo: Arr[Fin[n_nodes_d], np.int32],
    out_p_hi: Arr[Fin[n_nodes_d], np.int32],
    max_level: Int,
    max_ppl: Int,
):
    """Count octree/quadtree boxes emitted by each Karras internal/leaf node."""
    for idx in out_emit_cnt.dom:
        if (idx < n_int_d) & (n_int_d > 0):
            lev_u, cnt_u = k_lev[idx], k_hi[idx] - k_lo[idx] + 1
            p0_s = _sidx(k_parent[idx], n_int_d)
            p0_lev, rep_s = k_lev[p0_s], _sidx(k_rep[p0_s], n_int_d)
            rep_cnt = k_hi[rep_s] - k_lo[rep_s] + 1
            act = (p0_lev < lev_u) & (p0_lev < max_level) & (rep_cnt > max_ppl)
            out_emit_cnt[idx] = lm.where(
                idx == 0,
                lm.where(cnt_u <= max_ppl, 1, lev_u + 1),
                lm.where(act, lm.where(cnt_u <= max_ppl, 1, lev_u - p0_lev), 0),
            )
            out_start_lev[idx] = lm.where(idx == 0, 0, lm.where(act, p0_lev + 1, 0))
            out_p_lo[idx], out_p_hi[idx] = k_lo[idx], k_hi[idx]
        else:
            li = idx - n_int_d
            if (li >= 0) & (li < n_pts_d) & (n_int_d > 0):
                p0_s = _sidx(leaf_parent[li], n_int_d)
                p0_lev, rep_s = k_lev[p0_s], _sidx(k_rep[p0_s], n_int_d)
                al = (p0_lev < max_level) & (k_hi[rep_s] - k_lo[rep_s] + 1 > max_ppl)
                out_emit_cnt[idx] = lm.where(al, 1, 0)
                out_start_lev[idx] = lm.where(al, p0_lev + 1, 0)
                out_p_lo[idx], out_p_hi[idx] = li, li
            else:
                out_emit_cnt[idx], out_start_lev[idx] = 0, 0
                out_p_lo[idx], out_p_hi[idx] = 0, 0


@kernel
def karras_emit_octree_boxes_kernel(
    emit_cnt_d: Arr[Fin[n_nodes_d], Nat],
    start_lev: Arr[Fin[n_nodes_d], np.int32],
    p_lo: Arr[Fin[n_nodes_d], np.int32],
    p_hi: Arr[Fin[n_nodes_d], np.int32],
    out_sort_keys: Arr[Fin[n_nodes_d], Fin[emit_cnt_d], np.int64],
    out_levels: Arr[Fin[n_nodes_d], Fin[emit_cnt_d], np.int32],
    out_starts: Arr[Fin[n_nodes_d], Fin[emit_cnt_d], np.int64],
    out_ends: Arr[Fin[n_nodes_d], Fin[emit_cnt_d], np.int64],
):
    """Emit unsorted octree boxes into ragged CSR buffers via ``loopty.Rows``."""
    for idx in emit_cnt_d.dom:
        slev = start_lev[idx]
        lo64, hi64 = lm.cast(p_lo[idx], np.int64), lm.cast(p_hi[idx], np.int64) + 1
        for k in out_sort_keys.dom[idx]:
            lv = slev + k
            out_sort_keys[idx, k] = lm.lshift(lm.cast(lv, np.int64), 32) + lo64
            out_levels[idx, k], out_starts[idx, k], out_ends[idx, k] = lv, lo64, hi64


@kernel(non_polyhedral=True)
def octree_gather_and_geom_kernel(
    order: Arr[Fin[n_boxes_d], Fin[n_boxes_d]],
    raw_levels: Arr[Fin[n_boxes_d], np.int32],
    raw_starts: Arr[Fin[n_boxes_d], np.int64],
    raw_ends: Arr[Fin[n_boxes_d], np.int64],
    sorted_morton: Arr[Fin[n_pts_d], np.int64],
    out_levels: Arr[Fin[n_boxes_d], np.int32],
    out_starts: Arr[Fin[n_boxes_d], np.int64],
    out_ends: Arr[Fin[n_boxes_d], np.int64],
    out_coords: Arr[Fin[n_boxes_d], Fin[dim_d], np.int64],
    out_centers: Arr[Fin[dim_d], Fin[n_boxes_d], np.float64],
    out_child_octant: Arr[Fin[n_boxes_d], np.int32],
    root_origin: Arr[Fin[dim_d], np.float64],
    root_extent: np.float64,
    n_bits_axis: Nat,
):
    """Gather level-Morton-sorted boxes and decode integer coords/centers."""
    for b in order.dom:
        src = order[b]
        lv, st, en = raw_levels[src], raw_starts[src], raw_ends[src]
        out_levels[b], out_starts[b], out_ends[b] = lv, st, en
        code = sorted_morton[_sidx(st, n_pts_d)]
        sh = (n_bits_axis - lv) * dim_d
        code_lv = lm.where(
            lv > 0, lm.rshift(code, lm.where(sh > 0, sh, 0)), lm.cast(0, np.int64)
        )
        h = root_extent / lm.cast(lm.lshift(lm.cast(1, np.int64), lv), np.float64)
        for ax in Fin[dim_d]:
            c_ax = reduce_sum(
                lm.lshift(lm.bit_and(lm.rshift(code_lv, bit * dim_d + ax), 1), bit)
                for bit in Fin[n_bits_axis]
            )
            out_coords[b, ax] = c_ax
            out_centers[ax, b] = (
                root_origin[ax] + (lm.cast(c_ax, np.float64) + 0.5) * h
            )
        out_child_octant[b] = lm.cast(
            reduce_sum(
                lm.lshift(lm.bit_and(lm.rshift(code_lv, ax2), 1), ax2)
                for ax2 in Fin[dim_d]
            ),
            np.int32,
        )


@kernel(non_polyhedral=True)
def octree_link_parents_kernel(
    box_levels: Arr[Fin[n_boxes_d], Fin[n_lev_d]],
    box_starts: Arr[Fin[n_boxes_d], np.int64],
    child_octant: Arr[Fin[n_boxes_d], Fin[8]],
    level_starts: Arr[Fin[n_lev_d], np.int32],
    out_parents: Arr[Fin[n_boxes_d], np.int32],
    out_child_flat_slot: Arr[Fin[n_boxes_d], np.int32],
    out_lo_tmp: Arr[Fin[n_boxes_d], np.int32],
    out_hi_tmp: Arr[Fin[n_boxes_d], np.int32],
    n_log: Nat,
):
    """Find each box's parent via parallel binary search and compute slot."""
    for b in box_levels.dom:
        lv = box_levels[b]
        if lv == 0:
            out_parents[b], out_child_flat_slot[b] = 0, 0
            out_lo_tmp[b], out_hi_tmp[b] = 0, 0
        elif lv >= 1 and lv < n_lev_d:
            p_base = level_starts[lm.where(lv >= 1, lv - 1, 0)]
            hi_lim = level_starts[lv]
            span, st_b = hi_lim - p_base, box_starts[b]
            out_lo_tmp[b] = p_base
            out_hi_tmp[b] = lm.where(span > 1, (span + 1) // 2, 0)
            for _step in Fin[n_log]:
                step = out_hi_tmp[b]
                cand = out_lo_tmp[b] + step
                go_r = (step >= 1) & (cand < hi_lim) & (
                    box_starts[_sidx(cand, n_boxes_d)] <= st_b
                )
                out_lo_tmp[b] = lm.where(go_r, cand, out_lo_tmp[b])
                out_hi_tmp[b] = lm.where(step > 1, (step + 1) // 2, 0)
            p = out_lo_tmp[b]
            out_parents[b] = p
            out_child_flat_slot[b] = child_octant[b] * n_boxes_d + p
        else:
            out_parents[b], out_child_flat_slot[b] = 0, 0


@kernel
def scatter_children_unique_kernel(
    flat_slots: Arr[Fin[n_lev_boxes_d], Distinct[Fin[n_slots_d]]],
    box_ids: Arr[Fin[n_lev_boxes_d], np.int32],
    children_flat: Arr[Fin[n_slots_d], np.int32],
):
    """Scatter non-root box IDs into unique ``children[oct, parent]`` slots."""
    for i in flat_slots.dom:
        children_flat[flat_slots[i]] = box_ids[i]


@kernel
def reorder_points_kernel(
    pts_in: Arr[Fin[n_pts_d], Fin[dim_d], np.float64],
    perm: Arr[Fin[n_pts_d], Fin[n_pts_d]],
    pts_out: Arr[Fin[n_pts_d], Fin[dim_d], np.float64],
):
    """Gather particle coordinates into Morton-sorted order on device."""
    for i in perm.dom:
        src = perm[i]
        for ax in Fin[dim_d]:
            pts_out[i, ax] = pts_in[src, ax]


@kernel(non_polyhedral=True)
def colleague_build_level_kernel(
    level_boxes: Arr[Fin[n_lev_boxes_d], Fin[n_boxes_d]],
    parents: Arr[Fin[n_boxes_d], Fin[n_boxes_d]],
    child_octant: Arr[Fin[n_boxes_d], Fin[n_ch_d]],
    children: Arr[Fin[n_ch_d], Fin[n_boxes_d], np.int32],
    parent_col_lut: Arr[Fin[n_ch_d], Fin[n_col_d], Fin[n_col_d]],
    child_oct_lut: Arr[Fin[n_ch_d], Fin[n_col_d], Fin[n_ch_d]],
    colleagues_in: Arr[Fin[n_boxes_d], Fin[n_col_d], np.int32],
    colleagues_out: Arr[Fin[n_lev_boxes_d], Fin[n_col_d], np.int32],
):
    """Fill one tree level of ``colleagues[box, 0..3^d-1]`` directly top-down."""
    for i in level_boxes.dom:
        b = level_boxes[i]
        p, oct_b = parents[b], child_octant[b]
        for s in Fin[n_col_d]:
            p_nbr = colleagues_in[p, parent_col_lut[oct_b, s]]
            p_ok = (p_nbr >= 0) & (p_nbr < n_boxes_d)
            ch = children[child_oct_lut[oct_b, s], lm.where(p_ok, p_nbr, 0)]
            colleagues_out[i, s] = lm.where(p_ok & (ch > 0), ch, -1)


@kernel(non_polyhedral=True)
def colleague_list1_case_kernel(
    leaf_ids: Arr[Fin[n_leaves_d], Fin[n_boxes_d]],
    box_levels: Arr[Fin[n_boxes_d], np.int32],
    parents: Arr[Fin[n_boxes_d], Fin[n_boxes_d]],
    child_octant: Arr[Fin[n_boxes_d], Fin[n_ch_d]],
    children: Arr[Fin[n_ch_d], Fin[n_boxes_d], np.int32],
    is_leaf: Arr[Fin[n_boxes_d], np.int32],
    colleagues: Arr[Fin[n_boxes_d], Fin[n_col_d], np.int32],
    coarser_slot_by_oct: Arr[Fin[n_ch_d], np.int32],
    out_hit_sbox: Arr[Fin[n_leaves_d], np.int32],
    case_dlev: Int,
    same_slot: Int,
    fine_col_slot: Int,
    fine_child_oct: Int,
):
    """Query one 2:1 List-1 stencil case directly from ``colleagues``."""
    for i in leaf_ids.dom:
        t = leaf_ids[i]
        if case_dlev == 0 and same_slot >= 0 and same_slot < n_col_d:
            out_hit_sbox[i] = _leaf_hit(colleagues[t, same_slot], n_boxes_d, is_leaf)
        elif case_dlev == -1:
            pslot = coarser_slot_by_oct[child_octant[t]]
            if box_levels[t] >= 1 and pslot >= 0 and pslot < n_col_d:
                out_hit_sbox[i] = _leaf_hit(
                    colleagues[parents[t], pslot], n_boxes_d, is_leaf
                )
            else:
                out_hit_sbox[i] = -1
        elif (
            case_dlev == 1 and fine_col_slot >= 0 and fine_col_slot < n_col_d
            and fine_child_oct >= 0 and fine_child_oct < n_ch_d
        ):
            c = colleagues[t, fine_col_slot]
            if c >= 0 and c < n_boxes_d:
                out_hit_sbox[i] = _leaf_hit(
                    children[fine_child_oct, c], n_boxes_d, is_leaf, 1
                )
            else:
                out_hit_sbox[i] = -1
        else:
            out_hit_sbox[i] = -1


@kernel(non_polyhedral=True)
def colleague_list2_query_kernel(
    query_boxes: Arr[Fin[n_query_d], Fin[n_boxes_d]],
    box_levels: Arr[Fin[n_boxes_d], np.int32],
    parents: Arr[Fin[n_boxes_d], Fin[n_boxes_d]],
    child_octant: Arr[Fin[n_boxes_d], Fin[n_ch_d]],
    children: Arr[Fin[n_ch_d], Fin[n_boxes_d], np.int32],
    colleagues: Arr[Fin[n_boxes_d], Fin[n_col_d], np.int32],
    pcol_lut: Arr[Fin[n_ch_d], Fin[n_slots_d], Fin[n_col_d]],
    coct_lut: Arr[Fin[n_ch_d], Fin[n_slots_d], Fin[n_ch_d]],
    out_sboxes: Arr[Fin[n_query_d], Fin[n_slots_d], np.int32],
):
    """Query all List-2 well-separated cousins directly from ``colleagues``."""
    for qi in query_boxes.dom:
        b = query_boxes[qi]
        lv, p, oct_b = box_levels[b], parents[b], child_octant[b]
        for slot in Fin[n_slots_d]:
            if lv >= 1:
                p_nbr = colleagues[p, pcol_lut[oct_b, slot]]
                if p_nbr >= 0 and p_nbr < n_boxes_d:
                    ch = children[coct_lut[oct_b, slot], p_nbr]
                    out_sboxes[qi, slot] = lm.where(ch > 0, ch, -1)
                else:
                    out_sboxes[qi, slot] = -1
            else:
                out_sboxes[qi, slot] = -1


@kernel(non_polyhedral=True)
def coop_ballot_mac_step_kernel(
    target_leaves: Arr[Fin[n_leaves_d], Fin[n_boxes_d]],
    box_centers: Arr[Fin[dim_d], Fin[n_boxes_d], np.float64],
    box_radii: Arr[Fin[n_boxes_d], np.float64],
    packed_children: Arr[Fin[n_boxes_d], Fin[n_ch_d], np.int32],
    child_counts: Arr[Fin[n_boxes_d], np.int32],
    stk_in: Arr[Fin[n_leaves_d], Fin[stack_cap_d], np.int32],
    top_in: Arr[Fin[n_leaves_d], np.int32],
    stk_out: Arr[Fin[n_leaves_d], Fin[stack_cap_d], np.int32],
    top_out: Arr[Fin[n_leaves_d], np.int32],
    out_far: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    out_n_far: Arr[Fin[n_leaves_d], np.int32],
    out_p2p: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    out_n_p2p: Arr[Fin[n_leaves_d], np.int32],
    out_overflow: Arr[Fin[n_leaves_d], np.int32],
    inv_theta: np.float64,
    lanes: Nat,
):
    """Execute one 32-lane cooperative MAC test & portable ``__local`` ballot."""
    cand_p = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    cand = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    cls = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    far_off = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    p2p_off = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    push_off = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    for g in target_leaves.dom:
        t, tp = target_leaves[g], top_in[g]
        pop_cap = lm.where(tp > stack_cap_d - 64, 1, lm.where(tp > 4, 4, tp))
        bt, rt = lm.where(tp > pop_cap, tp - pop_cap, 0), box_radii[t]
        for tid in Fin[lanes]:
            nch_s = lm.where(n_ch_d > 0, n_ch_d, 1)
            p_idx, c_idx = tid // nch_s, tid % nch_s
            act = (tp > 0) & (p_idx < pop_cap) & (n_ch_d > 0)
            p_slot = bt + p_idx
            p_ok = act & (p_slot >= 0) & (p_slot < stack_cap_d)
            parent_s = lm.where(
                act & (stack_cap_d > 0), stk_in[g, lm.where(p_ok, p_slot, 0)], -1
            )
            ps_s = _sidx(parent_s, n_boxes_d)
            n_ch_s = lm.where(n_boxes_d > 0, child_counts[ps_s], 0)
            ch_val = lm.where(
                (n_boxes_d > 0) & (n_ch_d > 0),
                packed_children[ps_s, _sidx(c_idx, n_ch_d)], -1,
            )
            cand_p[g, tid] = lm.where(
                act,
                lm.where(
                    n_ch_s == 0,
                    lm.where(c_idx == 0, parent_s, -1),
                    lm.where(c_idx < n_ch_s, ch_val, -1),
                ),
                -1,
            )
            s_cand = cand_p[g, tid]
            cand[g, tid] = s_cand
            sc_ok = (s_cand >= 0) & (s_cand < n_boxes_d)
            sc_s = lm.where(sc_ok, s_cand, 0)
            d2 = reduce_sum(
                (box_centers[ax, t] - box_centers[ax, sc_s])
                * (box_centers[ax, t] - box_centers[ax, sc_s])
                for ax in Fin[dim_d]
            )
            thresh = rt + box_radii[sc_s] * inv_theta
            is_far = (s_cand != t) & (d2 >= thresh * thresh)
            cls_n = lm.where(child_counts[sc_s] == 0, 2, 3)
            cls[g, tid] = lm.where(sc_ok, lm.where(is_far, 1, cls_n), 0)
        for l_i in Fin[lanes]:
            far_off[g, l_i] = reduce_sum(
                lm.where((k < l_i) & (cls[g, k] == 1), 1, 0) for k in Fin[lanes]
            )
            p2p_off[g, l_i] = reduce_sum(
                lm.where((k < l_i) & (cls[g, k] == 2), 1, 0) for k in Fin[lanes]
            )
            push_off[g, l_i] = reduce_sum(
                lm.where((k < l_i) & (cls[g, k] == 3), 1, 0) for k in Fin[lanes]
            )
        for t_out in out_far.dom[g]:
            out_far[g, t_out] = reduce_sum(
                lm.where(
                    (cls[g, j] == 1) & (far_off[g, j] == t_out), cand[g, j] + 1, 0
                )
                for j in Fin[lanes]
            ) - 1
            out_p2p[g, t_out] = reduce_sum(
                lm.where(
                    (cls[g, j] == 2) & (p2p_off[g, j] == t_out), cand[g, j] + 1, 0
                )
                for j in Fin[lanes]
            ) - 1
        for s_i in stk_out.dom[g]:
            pushed = reduce_sum(
                lm.where(
                    (cls[g, j2] == 3) & (bt + push_off[g, j2] == s_i),
                    cand[g, j2] + 1, 0,
                )
                for j2 in Fin[lanes]
            ) - 1
            stk_out[g, s_i] = lm.where(s_i < bt, stk_in[g, s_i], pushed)
        for t_stat in Fin[lanes]:
            if t_stat == 0:
                out_n_far[g] = reduce_sum(
                    lm.where(cls[g, j3] == 1, 1, 0) for j3 in Fin[lanes]
                )
                out_n_p2p[g] = reduce_sum(
                    lm.where(cls[g, j4] == 2, 1, 0) for j4 in Fin[lanes]
                )
                nxt_tp = bt + reduce_sum(
                    lm.where(cls[g, j5] == 3, 1, 0) for j5 in Fin[lanes]
                )
                out_overflow[g] = lm.where((tp > 0) & (nxt_tp > stack_cap_d), 1, 0)
                clamped = lm.where(nxt_tp < stack_cap_d, nxt_tp, stack_cap_d)
                top_out[g] = lm.where(tp > 0, clamped, 0)


def _p2p_term(
    pts: Any, charges: Any, pi: Any, s0: Any, s1: Any, si: Any,
    n_pts_sym: Any, dim_val: int,
) -> Any:
    """Pure tracing helper for one 2D/3D Laplace P2P particle interaction."""
    sj = s0 + si
    in_pts = (sj >= 0) & (sj < n_pts_sym)
    valid = in_pts & (sj < s1) & (sj != pi)
    sj_s = lm.where(in_pts, sj, 0)
    dx, dy = pts[pi, 0] - pts[sj_s, 0], pts[pi, 1] - pts[sj_s, 1]
    if dim_val == 3:
        dz = pts[pi, 2] - pts[sj_s, 2]
        r2 = lm.where(valid, dx * dx + dy * dy + dz * dz, 1.0)
        return lm.where(valid, charges[sj_s] / lm.sqrt(r2), 0.0)
    return lm.where(
        valid, charges[sj_s] * lm.log(lm.where(valid, dx * dx + dy * dy, 1.0)), 0.0
    )


@kernel(non_polyhedral=True)
def fused_p2p_laplace_kernel(
    target_pts: Arr[Fin[n_query_d], Distinct[Fin[n_pts_d]]],
    pt_leaf_slot: Arr[Fin[n_query_d], Fin[n_leaves_d]],
    p2p_boxes: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    n_p2p: Arr[Fin[n_leaves_d], np.int32],
    box_starts: Arr[Fin[n_boxes_d], np.int64],
    box_ends: Arr[Fin[n_boxes_d], np.int64],
    pts: Arr[Fin[n_pts_d], Fin[dim], np.float64],  # noqa: F821
    charges: Arr[Fin[n_pts_d], np.float64],
    pot: Arr[Fin[n_pts_d], np.float64],
    max_ppl: Nat,
    *,
    dim: Const[int] = 3,
):
    """Evaluate exact 2D/3D Laplace direct P2P per target particle."""
    scale = 1.0 if dim == 3 else (-0.25 / math.pi)
    for qi in target_pts.dom:
        pi, g = target_pts[qi], pt_leaf_slot[qi]
        np2p = n_p2p[g]
        if np2p > 0:
            for bi in p2p_boxes.dom[g]:
                sb = p2p_boxes[g, bi]
                if (bi < np2p) & (sb >= 0) & (sb < n_boxes_d):
                    s0, s1 = box_starts[sb], box_ends[sb]
                    pot[pi] = pot[pi] + scale * reduce_sum(
                        _p2p_term(pts, charges, pi, s0, s1, si, n_pts_d, dim)
                        for si in Fin[max_ppl]
                    )


def _mp_dot(
    mp_a: Any, mp_b: Any, sb: Any, idx: Any, n_c: Any, rc: Any, rs: Any
) -> Any:
    """Pure helper computing guarded ``mp_a[sb, idx]*rc + mp_b[sb, idx]*rs``."""
    ii = lm.where((idx < n_c) & (n_c > 0), idx, 0)
    return lm.where(idx < n_c, mp_a[sb, ii] * rc + mp_b[sb, ii] * rs, 0.0)


@kernel(non_polyhedral=True)
def fused_m2p_laplace_kernel(
    target_pts: Arr[Fin[n_query_d], Distinct[Fin[n_pts_d]]],
    pt_leaf_slot: Arr[Fin[n_query_d], Fin[n_leaves_d]],
    far_boxes: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    n_far: Arr[Fin[n_leaves_d], np.int32],
    box_centers: Arr[Fin[dim], Fin[n_boxes_d], np.float64],  # noqa: F821
    box_half_widths: Arr[Fin[n_boxes_d], np.float64],
    mp_a: Arr[Fin[n_boxes_d], Fin[n_coeff_d], np.float64],
    mp_b: Arr[Fin[n_boxes_d], Fin[n_coeff_d], np.float64],
    pts: Arr[Fin[n_pts_d], Fin[dim], np.float64],  # noqa: F821
    work_st: Arr[Fin[n_query_d], Fin[n_st], np.float64],  # noqa: F821
    pot: Arr[Fin[n_pts_d], np.float64],
    order_p: Nat,
    *,
    dim: Const[int] = 3,
    n_st: Const[int] = 14,
):
    """Evaluate 2D Laurent or 3D solid-harmonic M2P per target particle."""
    inv_2pi = -0.5 / math.pi
    for qi in target_pts.dom:
        pi, g = target_pts[qi], pt_leaf_slot[qi]
        nfar = n_far[g]
        if nfar > 0:
            tx, ty = pts[pi, 0], pts[pi, 1]
            for bi in far_boxes.dom[g]:
                sb = far_boxes[g, bi]
                if (bi < nfar) & (sb >= 0) & (sb < n_boxes_d):
                    if dim == 3:
                        inv_hw = 1.0 / box_half_widths[sb]
                        dx0 = (tx - box_centers[0, sb]) * inv_hw
                        dy0 = (ty - box_centers[1, sb]) * inv_hw
                        dz0 = (pts[pi, 2] - box_centers[2, sb]) * inv_hw
                        r2 = dx0 * dx0 + dy0 * dy0 + dz0 * dz0
                        work_st[qi, 0] = work_st[qi, 0] * 0.0 + 1.0 / lm.sqrt(r2)
                        work_st[qi, 1] = work_st[qi, 1] * 0.0
                        work_st[qi, 6] = work_st[qi, 6] * 0.0
                        work_st[qi, 9] = work_st[qi, 9] * 0.0 + dx0
                        work_st[qi, 10] = work_st[qi, 10] * 0.0 + dy0
                        work_st[qi, 11] = work_st[qi, 11] * 0.0 + dz0
                        work_st[qi, 12] = work_st[qi, 12] * 0.0 + 1.0 / r2
                        work_st[qi, 13] = work_st[qi, 13] * 0.0 + inv_hw
                        for m in Fin[order_p + 1]:
                            fm = lm.cast(m, np.float64)
                            fac_m = (2.0 * fm - 1.0) * work_st[qi, 12]
                            dx_s, dy_s = work_st[qi, 9], work_st[qi, 10]
                            s0c, s0s = work_st[qi, 0], work_st[qi, 1]
                            work_st[qi, 7] = work_st[qi, 7] * 0.0 + lm.where(
                                m > 0, fac_m * (dx_s * s0c - dy_s * s0s), s0c
                            )
                            work_st[qi, 8] = work_st[qi, 8] * 0.0 + lm.where(
                                m > 0, fac_m * (dy_s * s0c + dx_s * s0s), s0s
                            )
                            work_st[qi, 0] = work_st[qi, 0] * 0.0 + work_st[qi, 7]
                            work_st[qi, 1] = work_st[qi, 1] * 0.0 + work_st[qi, 8]
                            work_st[qi, 2] = work_st[qi, 2] * 0.0 + work_st[qi, 0]
                            work_st[qi, 3] = work_st[qi, 3] * 0.0 + work_st[qi, 1]
                            imm = (m * (m + 1)) // 2 + m
                            work_st[qi, 6] = work_st[qi, 6] + _mp_dot(
                                mp_a, mp_b, sb, imm, n_coeff_d,
                                work_st[qi, 2], work_st[qi, 3],
                            )
                            u_z = work_st[qi, 12] * work_st[qi, 11]
                            fsub = (2.0 * fm + 1.0) * u_z
                            w2, w3 = work_st[qi, 2], work_st[qi, 3]
                            work_st[qi, 4] = work_st[qi, 4] * 0.0 + fsub * w2
                            work_st[qi, 5] = work_st[qi, 5] * 0.0 + fsub * w3
                            im1 = ((m + 1) * (m + 2)) // 2 + m
                            t1 = _mp_dot(
                                mp_a, mp_b, sb, im1, n_coeff_d,
                                work_st[qi, 4], work_st[qi, 5],
                            )
                            work_st[qi, 6] = work_st[qi, 6] + lm.where(
                                m + 1 <= order_p, t1, 0.0
                            )
                            for d_n in Fin[order_p]:
                                n_ord = m + 2 + d_n
                                if n_ord <= order_p:
                                    fn = lm.cast(n_ord, np.float64)
                                    a_n = (2.0 * fn - 1.0) * work_st[qi, 11]
                                    b_n = (fn - 1.0 + fm) * (fn - 1.0 - fm)
                                    u_s = work_st[qi, 12]
                                    c2 = a_n * work_st[qi, 4] - b_n * work_st[qi, 2]
                                    s2 = a_n * work_st[qi, 5] - b_n * work_st[qi, 3]
                                    work_st[qi, 7] = work_st[qi, 7] * 0.0 + u_s * c2
                                    work_st[qi, 8] = work_st[qi, 8] * 0.0 + u_s * s2
                                    w4, w5 = work_st[qi, 4], work_st[qi, 5]
                                    w7, w8 = work_st[qi, 7], work_st[qi, 8]
                                    work_st[qi, 2] = work_st[qi, 2] * 0.0 + w4
                                    work_st[qi, 3] = work_st[qi, 3] * 0.0 + w5
                                    work_st[qi, 4] = work_st[qi, 4] * 0.0 + w7
                                    work_st[qi, 5] = work_st[qi, 5] * 0.0 + w8
                                    inm = (n_ord * (n_ord + 1)) // 2 + m
                                    work_st[qi, 6] = work_st[qi, 6] + _mp_dot(
                                        mp_a, mp_b, sb, inm, n_coeff_d,
                                        work_st[qi, 4], work_st[qi, 5],
                                    )
                        pot[pi] = pot[pi] + work_st[qi, 6] * work_st[qi, 13]
                    else:
                        hw = box_half_widths[sb]
                        dx_r, dy_r = tx - box_centers[0, sb], ty - box_centers[1, sb]
                        r2_r = dx_r * dx_r + dy_r * dy_r
                        dx, dy = dx_r / hw, dy_r / hw
                        inv_r2 = 1.0 / (dx * dx + dy * dy)
                        work_st[qi, 0] = work_st[qi, 0] * 0.0
                        work_st[qi, 1] = work_st[qi, 1] * 0.0
                        work_st[qi, 4] = work_st[qi, 4] * 0.0 + dx * inv_r2
                        work_st[qi, 5] = work_st[qi, 5] * 0.0 - dy * inv_r2
                        for step_k in Fin[order_p]:
                            k_ord = order_p - step_k
                            k_ok = (k_ord >= 1) & (k_ord < n_coeff_d)
                            k_s = lm.where(k_ok, k_ord, 0)
                            ar = work_st[qi, 0] + lm.where(k_ok, mp_a[sb, k_s], 0.0)
                            ai = work_st[qi, 1] + lm.where(k_ok, mp_b[sb, k_s], 0.0)
                            wr, wi = work_st[qi, 4], work_st[qi, 5]
                            work_st[qi, 2] = work_st[qi, 2] * 0.0 + ar * wr - ai * wi
                            work_st[qi, 3] = work_st[qi, 3] * 0.0 + ar * wi + ai * wr
                            work_st[qi, 0] = work_st[qi, 0] * 0.0 + work_st[qi, 2]
                            work_st[qi, 1] = work_st[qi, 1] * 0.0 + work_st[qi, 3]
                        m0 = lm.where(n_coeff_d > 0, mp_a[sb, 0], 0.0)
                        pot[pi] = pot[pi] + inv_2pi * (
                            0.5 * m0 * lm.log(r2_r) + work_st[qi, 0]
                        )


device_morton_encode_2d_kernel = device_morton_encode_kernel.specialize(dim=2)
device_morton_encode_3d_kernel = device_morton_encode_kernel.specialize(dim=3)
fused_p2p_laplace_2d_kernel = fused_p2p_laplace_kernel.specialize(dim=2)
fused_p2p_laplace_3d_kernel = fused_p2p_laplace_kernel.specialize(dim=3)
fused_m2p_laplace_2d_kernel = fused_m2p_laplace_kernel.specialize(dim=2, n_st=6)
fused_m2p_laplace_3d_kernel = fused_m2p_laplace_kernel.specialize(dim=3, n_st=14)
