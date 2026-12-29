# SPDX-License-Identifier: MIT
"""Stage 2/3 Loopty @kernels: colleague tables and cooperative walk."""

from __future__ import annotations

import math

import numpy as np
from loopty import (
    Arr,
    Distinct,
    Fin,
    Int,
    Nat,
    kernel,
    math as lm,
    reduce_sum,
    scratch,
)

from volumential._runtime.device_traversal._kernels_stage1 import (
    dim_d,
    n_batch_d,
    n_boxes_d,
    n_ch_d,
    n_coeff_d,
    n_col_d,
    n_leaves_d,
    n_lev_boxes_d,
    n_pts_d,
    n_query_d,
    n_slots_d,
    stack_cap_d,
)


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
    """Fill one tree level of ``colleagues[box, 0..3^d-1]`` directly top-down.

    Uses only ``colleagues[parent(box), parent_col_lut[oct, s]]`` and
    ``children[child_oct_lut[oct, s], parent_colleague]`` — zero Morton
    re-encoding, zero hash probing, and 1-cycle lookup per slot.
    """
    for i in level_boxes.dom:
        b = level_boxes[i]
        p = parents[b]
        oct_b = child_octant[b]
        for s in Fin[n_col_d]:
            p_slot = parent_col_lut[oct_b, s]
            c_oct = child_oct_lut[oct_b, s]
            p_nbr = colleagues_in[p, p_slot]
            p_ok = (p_nbr >= 0) & (p_nbr < n_boxes_d)
            p_nbr_s = lm.where(p_ok, p_nbr, 0)
            ch = children[c_oct, p_nbr_s]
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
    """Query one 2:1 List-1 stencil case directly from ``colleagues`` (0 hashing)."""
    for i in leaf_ids.dom:
        t = leaf_ids[i]
        if case_dlev == 0:
            if same_slot >= 0 and same_slot < n_col_d:
                c = colleagues[t, same_slot]
                c_s = lm.where((c >= 0) & (c < n_boxes_d), c, 0)
                out_hit_sbox[i] = lm.where(
                    (c >= 0) & (c < n_boxes_d) & (is_leaf[c_s] == 1), c, -1
                )
            else:
                out_hit_sbox[i] = -1
        elif case_dlev == -1:
            lv = box_levels[t]
            oct_t = child_octant[t]
            pslot = coarser_slot_by_oct[oct_t]
            if lv >= 1 and pslot >= 0 and pslot < n_col_d:
                p = parents[t]
                q = colleagues[p, pslot]
                q_s = lm.where((q >= 0) & (q < n_boxes_d), q, 0)
                out_hit_sbox[i] = lm.where(
                    (q >= 0) & (q < n_boxes_d) & (is_leaf[q_s] == 1), q, -1
                )
            else:
                out_hit_sbox[i] = -1
        elif (
            fine_col_slot >= 0
            and fine_col_slot < n_col_d
            and fine_child_oct >= 0
            and fine_child_oct < n_ch_d
        ):
            c = colleagues[t, fine_col_slot]
            if c >= 0 and c < n_boxes_d:
                ch = children[fine_child_oct, c]
                ch_s = lm.where((ch > 0) & (ch < n_boxes_d), ch, 0)
                out_hit_sbox[i] = lm.where(
                    (ch > 0) & (ch < n_boxes_d) & (is_leaf[ch_s] == 1), ch, -1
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
        lv = box_levels[b]
        p = parents[b]
        oct_b = child_octant[b]
        for slot in Fin[n_slots_d]:
            if lv >= 1:
                pslot = pcol_lut[oct_b, slot]
                co = coct_lut[oct_b, slot]
                p_nbr = colleagues[p, pslot]
                if p_nbr >= 0 and p_nbr < n_boxes_d:
                    ch = children[co, p_nbr]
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
    """Execute one 32-lane cooperative MAC test & portable ``__local`` ballot step.

    One 32-lane cooperative group processes each target leaf ``g``. Up to 32
    candidate source boxes are popped from the bounded stack, classified in
    parallel via the multipole acceptance criterion (MAC), compacted via a
    portable 32-lane ``__local`` ballot prefix-sum into ``out_far`` (M2P) and
    ``out_p2p`` (direct P2P), and non-leaf unaccepted sources push their
    children onto ``stk_out`` (switching to DFS pop-1 whenever
    ``top > stack_cap_d - 64`` and flagging ``out_overflow[g] = 1`` if a
    degenerate tree ever requires more than ``stack_cap_d`` slots).
    """
    cand_p = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    cand = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    cls = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    far_off = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    p2p_off = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    push_off = scratch((target_leaves.dom, Fin[lanes]), dtype=np.int32)
    for g in target_leaves.dom:
        t = target_leaves[g]
        tp = top_in[g]
        # Switch to strict DFS pop-1 with 64 slots of headroom before stack_cap_d.
        pop_cap = lm.where(tp > stack_cap_d - 64, 1, lm.where(tp > 4, 4, tp))
        bt = lm.where(tp > pop_cap, tp - pop_cap, 0)
        rt = box_radii[t]
        # 32 lanes pop up to pop_cap * n_ch_d (<= 32) candidate boxes in parallel!
        for tid in Fin[lanes]:
            nch_safe = lm.where(n_ch_d > 0, n_ch_d, 1)
            p_idx = tid // nch_safe
            c_idx = tid % nch_safe
            active_lane = (tp > 0) & (p_idx < pop_cap) & (n_ch_d > 0)
            p_slot = bt + p_idx
            p_slot_s = lm.where(
                active_lane & (p_slot >= 0) & (p_slot < stack_cap_d),
                p_slot,
                0,
            )
            parent_s = lm.where(
                active_lane & (stack_cap_d > 0), stk_in[g, p_slot_s], -1
            )
            ps_s = lm.where(
                (parent_s >= 0) & (parent_s < n_boxes_d), parent_s, 0
            )
            n_ch_s = lm.where(n_boxes_d > 0, child_counts[ps_s], 0)
            c_idx_s = lm.where((c_idx >= 0) & (c_idx < n_ch_d), c_idx, 0)
            ch_val = lm.where(
                (n_boxes_d > 0) & (n_ch_d > 0),
                packed_children[ps_s, c_idx_s],
                -1,
            )
            cand_p[g, tid] = lm.where(
                active_lane,
                lm.where(
                    n_ch_s == 0,
                    lm.where(c_idx == 0, parent_s, -1),
                    lm.where(c_idx < n_ch_s, ch_val, -1),
                ),
                -1,
            )
            s_cand = cand_p[g, tid]
            cand[g, tid] = s_cand
            sc_valid = (s_cand >= 0) & (s_cand < n_boxes_d)
            sc_s = lm.where(sc_valid, s_cand, 0)
            d2 = reduce_sum(
                (box_centers[ax, t] - box_centers[ax, sc_s])
                * (box_centers[ax, t] - box_centers[ax, sc_s])
                for ax in Fin[dim_d]
            )
            rs = box_radii[sc_s]
            thresh = rt + rs * inv_theta
            accepted = (s_cand != t) & (d2 >= thresh * thresh)
            is_lf = child_counts[sc_s] == 0
            cls[g, tid] = lm.where(
                sc_valid, lm.where(accepted, 1, lm.where(is_lf, 2, 3)), 0
            )

        # Portable 32-lane __local ballot exclusive prefix sums for FAR, P2P, PUSH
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

        # Compact FAR & P2P lists across all 32 lanes
        for t_out in out_far.dom[g]:
            out_far[g, t_out] = (
                reduce_sum(
                    lm.where(
                        (cls[g, j] == 1) & (far_off[g, j] == t_out),
                        cand[g, j] + 1,
                        0,
                    )
                    for j in Fin[lanes]
                )
                - 1
            )
            out_p2p[g, t_out] = (
                reduce_sum(
                    lm.where(
                        (cls[g, j] == 2) & (p2p_off[g, j] == t_out),
                        cand[g, j] + 1,
                        0,
                    )
                    for j in Fin[lanes]
                )
                - 1
            )

        # Write remaining stack + compacted descending boxes into stk_out
        for s_i in stk_out.dom[g]:
            pushed = (
                reduce_sum(
                    lm.where(
                        (cls[g, j2] == 3) & (bt + push_off[g, j2] == s_i),
                        cand[g, j2] + 1,
                        0,
                    )
                    for j2 in Fin[lanes]
                )
                - 1
            )
            stk_out[g, s_i] = lm.where(s_i < bt, stk_in[g, s_i], pushed)

        for t_stat in Fin[lanes]:
            if t_stat == 0:
                out_n_far[g] = reduce_sum(
                    lm.where(cls[g, j3] == 1, 1, 0) for j3 in Fin[lanes]
                )
                out_n_p2p[g] = reduce_sum(
                    lm.where(cls[g, j4] == 2, 1, 0) for j4 in Fin[lanes]
                )
                n_push_tot = reduce_sum(
                    lm.where(cls[g, j5] == 3, 1, 0) for j5 in Fin[lanes]
                )
                nxt_tp = bt + n_push_tot
                out_overflow[g] = lm.where(
                    (tp > 0) & (nxt_tp > stack_cap_d), 1, 0
                )
                top_out[g] = lm.where(
                    tp > 0, lm.where(nxt_tp < stack_cap_d, nxt_tp, stack_cap_d), 0
                )

@kernel(non_polyhedral=True)
def fused_p2p_laplace_3d_kernel(
    target_pts: Arr[Fin[n_query_d], Distinct[Fin[n_pts_d]]],
    pt_leaf_slot: Arr[Fin[n_query_d], Fin[n_leaves_d]],
    p2p_boxes: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    n_p2p: Arr[Fin[n_leaves_d], np.int32],
    box_starts: Arr[Fin[n_boxes_d], np.int64],
    box_ends: Arr[Fin[n_boxes_d], np.int64],
    pts_x: Arr[Fin[n_pts_d], np.float64],
    pts_y: Arr[Fin[n_pts_d], np.float64],
    pts_z: Arr[Fin[n_pts_d], np.float64],
    charges: Arr[Fin[n_pts_d], np.float64],
    pot: Arr[Fin[n_pts_d], np.float64],
    max_ppl: Nat,
):
    """Evaluate exact 3D Laplace direct P2P per target particle (zero padding)."""
    for qi in target_pts.dom:
        pi = target_pts[qi]
        g = pt_leaf_slot[qi]
        np2p = n_p2p[g]
        if np2p > 0:
            tx = pts_x[pi]
            ty = pts_y[pi]
            tz = pts_z[pi]
            for bi in p2p_boxes.dom[g]:
                if (bi < np2p) & (p2p_boxes[g, bi] >= 0) & (
                    p2p_boxes[g, bi] < n_boxes_d
                ):
                    sb = p2p_boxes[g, bi]
                    s0 = box_starts[sb]
                    s1 = box_ends[sb]
                    pot[pi] = pot[pi] + reduce_sum(
                        lm.where(
                            (s0 + si < s1)
                            & (s0 + si >= 0)
                            & (s0 + si < n_pts_d)
                            & (s0 + si != pi),
                            charges[
                                lm.where(
                                    (s0 + si >= 0) & (s0 + si < n_pts_d),
                                    s0 + si,
                                    0,
                                )
                            ]
                            / lm.sqrt(
                                lm.where(
                                    (s0 + si != pi)
                                    & (s0 + si < s1)
                                    & (s0 + si >= 0)
                                    & (s0 + si < n_pts_d),
                                    (
                                        tx
                                        - pts_x[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    * (
                                        tx
                                        - pts_x[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    + (
                                        ty
                                        - pts_y[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    * (
                                        ty
                                        - pts_y[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    + (
                                        tz
                                        - pts_z[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    * (
                                        tz
                                        - pts_z[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    ),
                                    1.0,
                                )
                            ),
                            0.0,
                        )
                        for si in Fin[max_ppl]
                    )

@kernel(non_polyhedral=True)
def fused_p2p_laplace_2d_kernel(
    target_pts: Arr[Fin[n_query_d], Distinct[Fin[n_pts_d]]],
    pt_leaf_slot: Arr[Fin[n_query_d], Fin[n_leaves_d]],
    p2p_boxes: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    n_p2p: Arr[Fin[n_leaves_d], np.int32],
    box_starts: Arr[Fin[n_boxes_d], np.int64],
    box_ends: Arr[Fin[n_boxes_d], np.int64],
    pts_x: Arr[Fin[n_pts_d], np.float64],
    pts_y: Arr[Fin[n_pts_d], np.float64],
    charges: Arr[Fin[n_pts_d], np.float64],
    pot: Arr[Fin[n_pts_d], np.float64],
    max_ppl: Nat,
):
    """Evaluate exact 2D Laplace ``-1/(2*pi) * log(r)`` P2P per target particle."""
    inv_4pi = -0.25 / math.pi
    for qi in target_pts.dom:
        pi = target_pts[qi]
        g = pt_leaf_slot[qi]
        np2p = n_p2p[g]
        if np2p > 0:
            tx = pts_x[pi]
            ty = pts_y[pi]
            for bi in p2p_boxes.dom[g]:
                if (bi < np2p) & (p2p_boxes[g, bi] >= 0) & (
                    p2p_boxes[g, bi] < n_boxes_d
                ):
                    sb = p2p_boxes[g, bi]
                    s0 = box_starts[sb]
                    s1 = box_ends[sb]
                    pot[pi] = pot[pi] + inv_4pi * reduce_sum(
                        lm.where(
                            (s0 + si < s1)
                            & (s0 + si >= 0)
                            & (s0 + si < n_pts_d)
                            & (s0 + si != pi),
                            charges[
                                lm.where(
                                    (s0 + si >= 0) & (s0 + si < n_pts_d),
                                    s0 + si,
                                    0,
                                )
                            ]
                            * lm.log(
                                lm.where(
                                    (s0 + si != pi)
                                    & (s0 + si < s1)
                                    & (s0 + si >= 0)
                                    & (s0 + si < n_pts_d),
                                    (
                                        tx
                                        - pts_x[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    * (
                                        tx
                                        - pts_x[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    + (
                                        ty
                                        - pts_y[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    )
                                    * (
                                        ty
                                        - pts_y[
                                            lm.where(
                                                (s0 + si >= 0)
                                                & (s0 + si < n_pts_d),
                                                s0 + si,
                                                0,
                                            )
                                        ]
                                    ),
                                    1.0,
                                )
                            ),
                            0.0,
                        )
                        for si in Fin[max_ppl]
                    )

@kernel(non_polyhedral=True)
def fused_m2p_laplace_3d_kernel(
    target_pts: Arr[Fin[n_query_d], Distinct[Fin[n_pts_d]]],
    pt_leaf_slot: Arr[Fin[n_query_d], Fin[n_leaves_d]],
    far_boxes: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    n_far: Arr[Fin[n_leaves_d], np.int32],
    box_centers: Arr[Fin[3], Fin[n_boxes_d], np.float64],
    box_half_widths: Arr[Fin[n_boxes_d], np.float64],
    mp_c: Arr[Fin[n_boxes_d], Fin[n_coeff_d], np.float64],
    mp_s: Arr[Fin[n_boxes_d], Fin[n_coeff_d], np.float64],
    pts_x: Arr[Fin[n_pts_d], np.float64],
    pts_y: Arr[Fin[n_pts_d], np.float64],
    pts_z: Arr[Fin[n_pts_d], np.float64],
    work_st: Arr[Fin[n_query_d], Fin[14], np.float64],
    pot: Arr[Fin[n_pts_d], np.float64],
    order_p: Nat,
):
    """Evaluate 3D scale-invariant real solid-harmonic M2P per target particle."""
    for qi in target_pts.dom:
        pi = target_pts[qi]
        g = pt_leaf_slot[qi]
        nfar = n_far[g]
        if nfar > 0:
            tx = pts_x[pi]
            ty = pts_y[pi]
            tz = pts_z[pi]
            for bi in far_boxes.dom[g]:
                if (bi < nfar) & (far_boxes[g, bi] >= 0) & (
                    far_boxes[g, bi] < n_boxes_d
                ):
                    sb = far_boxes[g, bi]
                    inv_hw = 1.0 / box_half_widths[sb]
                    dx0 = (tx - box_centers[0, sb]) * inv_hw
                    dy0 = (ty - box_centers[1, sb]) * inv_hw
                    dz0 = (tz - box_centers[2, sb]) * inv_hw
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
                        work_st[qi, 7] = work_st[qi, 7] * 0.0 + lm.where(
                            m > 0,
                            fac_m
                            * (
                                work_st[qi, 9] * work_st[qi, 0]
                                - work_st[qi, 10] * work_st[qi, 1]
                            ),
                            work_st[qi, 0],
                        )
                        work_st[qi, 8] = work_st[qi, 8] * 0.0 + lm.where(
                            m > 0,
                            fac_m
                            * (
                                work_st[qi, 10] * work_st[qi, 0]
                                + work_st[qi, 9] * work_st[qi, 1]
                            ),
                            work_st[qi, 1],
                        )
                        work_st[qi, 0] = work_st[qi, 0] * 0.0 + work_st[qi, 7]
                        work_st[qi, 1] = work_st[qi, 1] * 0.0 + work_st[qi, 8]
                        work_st[qi, 2] = work_st[qi, 2] * 0.0 + work_st[qi, 0]
                        work_st[qi, 3] = work_st[qi, 3] * 0.0 + work_st[qi, 1]
                        idx_mm = (m * (m + 1)) // 2 + m
                        idx_mm_s = lm.where(
                            (idx_mm < n_coeff_d) & (n_coeff_d > 0), idx_mm, 0
                        )
                        work_st[qi, 6] = work_st[qi, 6] + lm.where(
                            idx_mm < n_coeff_d,
                            mp_c[sb, idx_mm_s] * work_st[qi, 2]
                            + mp_s[sb, idx_mm_s] * work_st[qi, 3],
                            0.0,
                        )
                        fac_sub = (
                            (2.0 * fm + 1.0) * work_st[qi, 12] * work_st[qi, 11]
                        )
                        work_st[qi, 4] = (
                            work_st[qi, 4] * 0.0 + fac_sub * work_st[qi, 2]
                        )
                        work_st[qi, 5] = (
                            work_st[qi, 5] * 0.0 + fac_sub * work_st[qi, 3]
                        )
                        idx_m1 = ((m + 1) * (m + 2)) // 2 + m
                        idx_m1_s = lm.where(
                            (idx_m1 < n_coeff_d) & (n_coeff_d > 0), idx_m1, 0
                        )
                        work_st[qi, 6] = work_st[qi, 6] + lm.where(
                            (m + 1 <= order_p) & (idx_m1 < n_coeff_d),
                            mp_c[sb, idx_m1_s] * work_st[qi, 4]
                            + mp_s[sb, idx_m1_s] * work_st[qi, 5],
                            0.0,
                        )
                        for d_n in Fin[order_p]:
                            n_ord = m + 2 + d_n
                            if n_ord <= order_p:
                                fn = lm.cast(n_ord, np.float64)
                                a_n = (2.0 * fn - 1.0) * work_st[qi, 11]
                                b_n = (fn - 1.0 + fm) * (fn - 1.0 - fm)
                                work_st[qi, 7] = work_st[qi, 7] * 0.0 + work_st[
                                    qi, 12
                                ] * (a_n * work_st[qi, 4] - b_n * work_st[qi, 2])
                                work_st[qi, 8] = work_st[qi, 8] * 0.0 + work_st[
                                    qi, 12
                                ] * (a_n * work_st[qi, 5] - b_n * work_st[qi, 3])
                                work_st[qi, 2] = (
                                    work_st[qi, 2] * 0.0 + work_st[qi, 4]
                                )
                                work_st[qi, 3] = (
                                    work_st[qi, 3] * 0.0 + work_st[qi, 5]
                                )
                                work_st[qi, 4] = (
                                    work_st[qi, 4] * 0.0 + work_st[qi, 7]
                                )
                                work_st[qi, 5] = (
                                    work_st[qi, 5] * 0.0 + work_st[qi, 8]
                                )
                                idx_nm = (n_ord * (n_ord + 1)) // 2 + m
                                idx_nm_s = lm.where(
                                    (idx_nm < n_coeff_d) & (n_coeff_d > 0),
                                    idx_nm,
                                    0,
                                )
                                work_st[qi, 6] = work_st[qi, 6] + lm.where(
                                    idx_nm < n_coeff_d,
                                    mp_c[sb, idx_nm_s] * work_st[qi, 4]
                                    + mp_s[sb, idx_nm_s] * work_st[qi, 5],
                                    0.0,
                                )
                    pot[pi] = pot[pi] + work_st[qi, 6] * work_st[qi, 13]

@kernel(non_polyhedral=True)
def fused_m2p_laplace_2d_kernel(
    target_pts: Arr[Fin[n_query_d], Distinct[Fin[n_pts_d]]],
    pt_leaf_slot: Arr[Fin[n_query_d], Fin[n_leaves_d]],
    far_boxes: Arr[Fin[n_leaves_d], Fin[n_batch_d], np.int32],
    n_far: Arr[Fin[n_leaves_d], np.int32],
    box_centers: Arr[Fin[2], Fin[n_boxes_d], np.float64],
    box_half_widths: Arr[Fin[n_boxes_d], np.float64],
    mp_re: Arr[Fin[n_boxes_d], Fin[n_coeff_d], np.float64],
    mp_im: Arr[Fin[n_boxes_d], Fin[n_coeff_d], np.float64],
    pts_x: Arr[Fin[n_pts_d], np.float64],
    pts_y: Arr[Fin[n_pts_d], np.float64],
    work_st: Arr[Fin[n_query_d], Fin[6], np.float64],
    pot: Arr[Fin[n_pts_d], np.float64],
    order_p: Nat,
):
    """Evaluate 2D scale-invariant complex Laurent M2P per target particle."""
    inv_2pi = -0.5 / math.pi
    for qi in target_pts.dom:
        pi = target_pts[qi]
        g = pt_leaf_slot[qi]
        nfar = n_far[g]
        if nfar > 0:
            tx = pts_x[pi]
            ty = pts_y[pi]
            for bi in far_boxes.dom[g]:
                if (bi < nfar) & (far_boxes[g, bi] >= 0) & (
                    far_boxes[g, bi] < n_boxes_d
                ):
                    sb = far_boxes[g, bi]
                    hw = box_half_widths[sb]
                    dx_raw = tx - box_centers[0, sb]
                    dy_raw = ty - box_centers[1, sb]
                    r2_raw = dx_raw * dx_raw + dy_raw * dy_raw
                    dx = dx_raw / hw
                    dy = dy_raw / hw
                    inv_r2 = 1.0 / (dx * dx + dy * dy)
                    work_st[qi, 0] = work_st[qi, 0] * 0.0
                    work_st[qi, 1] = work_st[qi, 1] * 0.0
                    work_st[qi, 4] = work_st[qi, 4] * 0.0 + dx * inv_r2
                    work_st[qi, 5] = work_st[qi, 5] * 0.0 - dy * inv_r2
                    for step_k in Fin[order_p]:
                        k_ord = order_p - step_k
                        k_safe = lm.where(
                            (k_ord >= 1) & (k_ord < n_coeff_d), k_ord, 0
                        )
                        ar = work_st[qi, 0] + lm.where(
                            (k_ord >= 1) & (k_ord < n_coeff_d),
                            mp_re[sb, k_safe],
                            0.0,
                        )
                        ai = work_st[qi, 1] + lm.where(
                            (k_ord >= 1) & (k_ord < n_coeff_d),
                            mp_im[sb, k_safe],
                            0.0,
                        )
                        work_st[qi, 2] = (
                            work_st[qi, 2] * 0.0
                            + ar * work_st[qi, 4]
                            - ai * work_st[qi, 5]
                        )
                        work_st[qi, 3] = (
                            work_st[qi, 3] * 0.0
                            + ar * work_st[qi, 5]
                            + ai * work_st[qi, 4]
                        )
                        work_st[qi, 0] = work_st[qi, 0] * 0.0 + work_st[qi, 2]
                        work_st[qi, 1] = work_st[qi, 1] * 0.0 + work_st[qi, 3]
                    m0 = lm.where(n_coeff_d > 0, mp_re[sb, 0], 0.0)
                    pot[pi] = pot[pi] + inv_2pi * (
                        0.5 * m0 * lm.log(r2_raw) + work_st[qi, 0]
                    )
