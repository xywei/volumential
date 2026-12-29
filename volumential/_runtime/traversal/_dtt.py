# SPDX-License-Identifier: MIT
"""Interaction-list dataclasses, CSR helpers, and dual-tree traversal engine."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import numpy as np
from loopty import Rows

from volumential._runtime.device import to_device, to_host
from volumential._runtime.schedule import select_1d_schedule
from volumential._runtime.traversal._constants import (
    ResolvedTraversalMode,
    _div_mod_luts,
    _pow2_diff_table,
    _pow2_table,
)
from volumential._runtime.traversal._geometry import NativeTreeGeometry
from volumential._runtime.traversal._kernels import (
    _dtt_action_schedule,
    _dtt_expand_pairs_schedule,
    _dtt_gap_schedule,
)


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
