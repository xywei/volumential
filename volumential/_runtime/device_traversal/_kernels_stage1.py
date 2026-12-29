# SPDX-License-Identifier: MIT
"""Stage 1 Loopty @kernels: Morton, radix sort, Blelloch scan, Karras."""

from __future__ import annotations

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
)

from volumential._runtime.device_traversal._backend import _clz64_portable


(
    n_pts_d,
    n_int_d,
    n_nodes_d,
    n_blocks_d,
    n_bins_d,
    n_boxes_d,
    n_lev_d,
    n_lev_boxes_d,
    n_col_d,
    n_ch_d,
    n_slots_d,
    n_leaves_d,
    n_query_d,
    dim_d,
    n_coeff_d,
    stack_cap_d,
    n_batch_d,
    emit_cnt_d,
) = dims(
    "n_pts_d n_int_d n_nodes_d n_blocks_d n_bins_d n_boxes_d n_lev_d "
    "n_lev_boxes_d n_col_d n_ch_d n_slots_d n_leaves_d n_query_d dim_d "
    "n_coeff_d stack_cap_d n_batch_d emit_cnt_d"
)

def _dilate_2d_29bit(x: Any, y: Any, lut2: Any) -> Any:
    """Bit-free 2D Morton dilation for 29-bit coordinates (58-bit int64)."""
    return (
        (lut2[x % 256] + 2 * lut2[y % 256])
        + 65536 * (lut2[(x // 256) % 256] + 2 * lut2[(y // 256) % 256])
        + 4294967296
        * (lut2[(x // 65536) % 256] + 2 * lut2[(y // 65536) % 256])
        + 281474976710656
        * (lut2[(x // 16777216) % 256] + 2 * lut2[(y // 16777216) % 256])
    )

def _dilate_3d_20bit(x: Any, y: Any, z: Any, lut3: Any) -> Any:
    """Bit-free 3D Morton dilation for 20-bit coordinates (60-bit int64)."""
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

def _karras_delta_expr(keys: Any, n_pts_sym: Any, i: Any, j: Any) -> Any:
    """Compute Karras (2012) longest-common-prefix ``delta(i, j)`` with tie-break."""
    in_b = (j >= 0) & (j < n_pts_sym)
    j_safe = lm.where(in_b, j, 0)
    ki = keys[i]
    kj = keys[j_safe]
    key_lcp = _clz64_portable(lm.bit_xor(ki, kj))
    tie_lcp = 64 + _clz64_portable(
        lm.bit_xor(lm.cast(i, np.int64), lm.cast(j_safe, np.int64))
    )
    return lm.where(in_b, lm.where(ki == kj, tie_lcp, key_lcp), -1)

@kernel
def device_morton_encode_2d_kernel(
    px: Arr[Fin[n_pts_d], np.float64],
    py: Arr[Fin[n_pts_d], np.float64],
    lut2: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_pts_d], np.int64],
    out_vals: Arr[Fin[n_pts_d], np.int32],
    orig_x: np.float64,
    orig_y: np.float64,
    inv_ext: np.float64,
    grid_scale: np.float64,
    max_coord: Int,
):
    """Encode 2D particle coordinates into 58-bit int64 Morton keys on device."""
    for i in px.dom:
        rx = lm.cast(lm.floor((px[i] - orig_x) * inv_ext * grid_scale), np.int64)
        ry = lm.cast(lm.floor((py[i] - orig_y) * inv_ext * grid_scale), np.int64)
        cx = lm.where(rx < 0, 0, lm.where(rx > max_coord, max_coord, rx))
        cy = lm.where(ry < 0, 0, lm.where(ry > max_coord, max_coord, ry))
        out_keys[i] = _dilate_2d_29bit(cx, cy, lut2)
        out_vals[i] = i

@kernel
def device_morton_encode_3d_kernel(
    px: Arr[Fin[n_pts_d], np.float64],
    py: Arr[Fin[n_pts_d], np.float64],
    pz: Arr[Fin[n_pts_d], np.float64],
    lut3: Arr[Fin[256], np.int64],
    out_keys: Arr[Fin[n_pts_d], np.int64],
    out_vals: Arr[Fin[n_pts_d], np.int32],
    orig_x: np.float64,
    orig_y: np.float64,
    orig_z: np.float64,
    inv_ext: np.float64,
    grid_scale: np.float64,
    max_coord: Int,
):
    """Encode 3D particle coordinates into 60-bit int64 Morton keys on device."""
    for i in px.dom:
        rx = lm.cast(lm.floor((px[i] - orig_x) * inv_ext * grid_scale), np.int64)
        ry = lm.cast(lm.floor((py[i] - orig_y) * inv_ext * grid_scale), np.int64)
        rz = lm.cast(lm.floor((pz[i] - orig_z) * inv_ext * grid_scale), np.int64)
        cx = lm.where(rx < 0, 0, lm.where(rx > max_coord, max_coord, rx))
        cy = lm.where(ry < 0, 0, lm.where(ry > max_coord, max_coord, ry))
        cz = lm.where(rz < 0, 0, lm.where(rz > max_coord, max_coord, rz))
        out_keys[i] = _dilate_3d_20bit(cx, cy, cz, lut3)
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
                d_safe = lm.where((d >= 0) & (d < n_bins_d), d, 0)
                hist[d_safe, b] = hist[d_safe, b] + 1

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
                out[idx] = cur
                block_sums[b] = cur + inp[idx]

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
    """Compute stable global scatter positions from scanned per-block offsets."""
    for b in Fin[n_blocks_d]:
        for off in Fin[blk_len]:
            idx = b * block_stride + off
            if off < block_stride and idx < n_pts_d and n_bins_d > 0:
                d = lm.bit_and(lm.rshift(in_keys[idx], shift_bits), 255)
                d_safe = lm.where((d >= 0) & (d < n_bins_d), d, 0)
                pos = offsets[d_safe, b]
                out_pos[idx] = pos
                offsets[d_safe, b] = pos + 1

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
        out_keys[p] = in_keys[i]
        out_vals[p] = in_vals[i]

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
    """Construct Karras (2012) binary radix tree over sorted 64-bit Morton keys.

    Stores intermediate search registers inside the output buffers so both
    Native-C and OpenCL backends execute with O(1) per-thread registers and
    zero stack VLAs even for millions of particles.
    """
    for i in out_left.dom:
        if i < n_pts_d and n_pts_d > 1:
            d_plus = _karras_delta_expr(keys, n_pts_d, i, i + 1)
            d_minus = _karras_delta_expr(keys, n_pts_d, i, i - 1)
            out_left[i] = lm.where(d_plus > d_minus, 1, -1)
            out_right[i] = lm.where(d_plus > d_minus, d_minus, d_plus)
            out_lo[i] = 2
            for _e in Fin[n_log]:
                lm_cur = out_lo[i]
                d_dir = out_left[i]
                d_min = out_right[i]
                out_lo[i] = lm.where(
                    _karras_delta_expr(keys, n_pts_d, i, i + lm_cur * d_dir)
                    > d_min,
                    lm_cur * 2,
                    lm_cur,
                )
            out_hi[i] = out_lo[i] // 2
            out_lo[i] = 0
            for _b1 in Fin[n_log]:
                tc = out_hi[i]
                lc = out_lo[i]
                d_dir = out_left[i]
                d_min = out_right[i]
                cond1 = (tc >= 1) & (
                    _karras_delta_expr(keys, n_pts_d, i, i + (lc + tc) * d_dir)
                    > d_min
                )
                out_lo[i] = lm.where(cond1, lc + tc, lc)
                out_hi[i] = tc // 2
            j_end = i + out_lo[i] * out_left[i]
            out_delta[i] = _karras_delta_expr(keys, n_pts_d, i, j_end)
            out_left_leaf[i] = 0
            out_right_leaf[i] = (out_lo[i] + 1) // 2
            for _b2 in Fin[n_log]:
                tsc = out_right_leaf[i]
                sc = out_left_leaf[i]
                d_dir = out_left[i]
                d_node = out_delta[i]
                cond2 = (tsc >= 1) & (
                    _karras_delta_expr(keys, n_pts_d, i, i + (sc + tsc) * d_dir)
                    > d_node
                )
                out_left_leaf[i] = lm.where(cond2, sc + tsc, sc)
                out_right_leaf[i] = lm.where(tsc > 1, (tsc + 1) // 2, 0)
            out_hi[i] = i + out_lo[i] * out_left[i]
            out_right[i] = (
                i
                + out_left_leaf[i] * out_left[i]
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
    """Scatter Karras parent pointers for one child side (left or right).

    Every Karras internal node owns a distinct split index ``gamma`` (left)
    and ``gamma + 1`` (right), so ``child_ids`` is ``Distinct`` and every write
    to ``internal_parent`` and ``leaf_parent`` is provably race-free.
    """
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
    """Compute octree level and canonical octree representative per Karras node.

    Because at most ``dim`` binary Karras hops share the same octree level,
    two parent hops suffice for 2D/3D with zero unbounded loops.
    """
    for i in k_delta.dom:
        rl = (k_delta[i] - pad_bits) // dim_val
        out_lev[i] = lm.where(rl < 0, 0, lm.where(rl > max_level, max_level, rl))
        out_rep[i] = i
        for _hop in Fin[2]:
            cur = out_rep[i]
            cur_s = lm.where((cur >= 0) & (cur < n_int_d), cur, 0)
            par = k_parent[cur_s]
            par_s = lm.where((par >= 0) & (par < n_int_d), par, 0)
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
    """Count octree/quadtree boxes emitted by each Karras internal or leaf node."""
    for idx in out_emit_cnt.dom:
        if (idx < n_int_d) & (n_int_d > 0):
            lev_u = k_lev[idx]
            cnt_u = k_hi[idx] - k_lo[idx] + 1
            p0 = k_parent[idx]
            p0_s = lm.where((p0 >= 0) & (p0 < n_int_d), p0, 0)
            p0_lev = k_lev[p0_s]
            rep_id = k_rep[p0_s]
            rep_s = lm.where((rep_id >= 0) & (rep_id < n_int_d), rep_id, 0)
            p_cnt = k_hi[rep_s] - k_lo[rep_s] + 1
            active = (p0_lev < lev_u) & (p0_lev < max_level) & (p_cnt > max_ppl)
            out_emit_cnt[idx] = lm.where(
                idx == 0,
                lm.where(cnt_u <= max_ppl, 1, lev_u + 1),
                lm.where(active, lm.where(cnt_u <= max_ppl, 1, lev_u - p0_lev), 0),
            )
            out_start_lev[idx] = lm.where(
                idx == 0, 0, lm.where(active, p0_lev + 1, 0)
            )
            out_p_lo[idx] = k_lo[idx]
            out_p_hi[idx] = k_hi[idx]
        else:
            leaf_i = idx - n_int_d
            if (leaf_i >= 0) & (leaf_i < n_pts_d) & (n_int_d > 0):
                p0 = leaf_parent[leaf_i]
                p0_s = lm.where((p0 >= 0) & (p0 < n_int_d), p0, 0)
                p0_lev = k_lev[p0_s]
                rep_id = k_rep[p0_s]
                rep_s = lm.where((rep_id >= 0) & (rep_id < n_int_d), rep_id, 0)
                p_cnt = k_hi[rep_s] - k_lo[rep_s] + 1
                active_l = (p0_lev < max_level) & (p_cnt > max_ppl)
                out_emit_cnt[idx] = lm.where(active_l, 1, 0)
                out_start_lev[idx] = lm.where(active_l, p0_lev + 1, 0)
                out_p_lo[idx] = leaf_i
                out_p_hi[idx] = leaf_i
            else:
                out_emit_cnt[idx] = 0
                out_start_lev[idx] = 0
                out_p_lo[idx] = 0
                out_p_hi[idx] = 0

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
        lo64 = lm.cast(p_lo[idx], np.int64)
        hi64 = lm.cast(p_hi[idx], np.int64) + 1
        for k in out_sort_keys.dom[idx]:
            lv = slev + k
            out_sort_keys[idx, k] = lm.lshift(lm.cast(lv, np.int64), 32) + lo64
            out_levels[idx, k] = lv
            out_starts[idx, k] = lo64
            out_ends[idx, k] = hi64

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
    """Gather level-Morton-sorted boxes and decode integer coords and centers."""
    for b in order.dom:
        src = order[b]
        lv = raw_levels[src]
        st = raw_starts[src]
        en = raw_ends[src]
        out_levels[b] = lv
        out_starts[b] = st
        out_ends[b] = en
        st_safe = lm.where((st >= 0) & (st < n_pts_d), st, 0)
        code = sorted_morton[st_safe]
        shift_lv = (n_bits_axis - lv) * dim_d
        code_lv = lm.where(
            lv > 0,
            lm.rshift(code, lm.where(shift_lv > 0, shift_lv, 0)),
            lm.cast(0, np.int64),
        )
        h = root_extent / lm.cast(lm.lshift(lm.cast(1, np.int64), lv), np.float64)
        for ax in Fin[dim_d]:
            c_ax = reduce_sum(
                lm.lshift(
                    lm.bit_and(lm.rshift(code_lv, bit * dim_d + ax), 1), bit
                )
                for bit in Fin[n_bits_axis]
            )
            out_coords[b, ax] = c_ax
            out_centers[ax, b] = (
                root_origin[ax] + (lm.cast(c_ax, np.float64) + 0.5) * h
            )
        oct_val = reduce_sum(
            lm.lshift(lm.bit_and(lm.rshift(code_lv, ax2), 1), ax2)
            for ax2 in Fin[dim_d]
        )
        out_child_octant[b] = lm.cast(oct_val, np.int32)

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
    """Find each box's parent via parallel binary search and compute child slot."""
    for b in box_levels.dom:
        lv = box_levels[b]
        if lv == 0:
            out_parents[b] = 0
            out_child_flat_slot[b] = 0
            out_lo_tmp[b] = 0
            out_hi_tmp[b] = 0
        elif lv >= 1 and lv < n_lev_d:
            p_lev_s = lm.where(lv >= 1, lv - 1, 0)
            p_base = level_starts[p_lev_s]
            hi_lim = level_starts[lv]
            span = hi_lim - p_base
            out_lo_tmp[b] = p_base
            out_hi_tmp[b] = lm.where(span > 1, (span + 1) // 2, 0)
            st_b = box_starts[b]
            for _step in Fin[n_log]:
                step = out_hi_tmp[b]
                cand = out_lo_tmp[b] + step
                cand_s = lm.where((cand >= 0) & (cand < n_boxes_d), cand, 0)
                go_right = (
                    (step >= 1)
                    & (cand < hi_lim)
                    & (box_starts[cand_s] <= st_b)
                )
                out_lo_tmp[b] = lm.where(go_right, cand, out_lo_tmp[b])
                out_hi_tmp[b] = lm.where(step > 1, (step + 1) // 2, 0)
            p = out_lo_tmp[b]
            out_parents[b] = p
            out_child_flat_slot[b] = child_octant[b] * n_boxes_d + p
        else:
            out_parents[b] = 0
            out_child_flat_slot[b] = 0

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
