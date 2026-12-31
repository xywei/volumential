# SPDX-License-Identifier: MIT
"""Interaction lists, CSR helpers, dual-tree traversal, and halo extraction."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
from loopty import Rows

from volumential._runtime.device import to_device, to_host
from volumential._runtime.schedule import select_1d_schedule
from volumential._runtime.traversal._constants import (
    ResolvedTraversalMode,
    _div_mod_luts,
    _pow2_diff_table,
    _pow2_table,
    list1_case_specs_for_dim,
)
from volumential._runtime.traversal._geometry import NativeTreeGeometry
from volumential._runtime.traversal._kernels import (
    _dtt_action_schedule,
    _dtt_expand_pairs_schedule,
    _dtt_gap_schedule,
)


if TYPE_CHECKING:
    from volumential._runtime.traversal._plan import TraversalPlan

_ALL_HALO_SCOPE_NAMES = ("list1", "list2", "list3", "list4")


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
    e = np.empty(0, dtype=np.int32)
    return CaseInteractionPairs(case_id, dlev, offset, e, e)


def _empty_pair_arrays() -> tuple[np.ndarray, np.ndarray]:
    """Return a pair of empty int32 arrays."""
    e = np.empty(0, dtype=np.int32)
    return e, e


def _segmented_offsets(counts: np.ndarray) -> np.ndarray:
    """Return intra-segment offsets ``0..c-1`` for each count in *counts*."""
    c64 = counts.astype(np.int64, copy=False)
    tot = int(c64.sum())
    if tot == 0:
        return np.empty(0, dtype=np.int64)
    return np.arange(tot, dtype=np.int64) - np.repeat(np.cumsum(c64) - c64, c64)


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
    target_boxes: np.ndarray, t_ids: np.ndarray, s_ids: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Convert dense ``(t_ids, s_ids)`` pair arrays to CSR for *target_boxes*."""
    targets = np.ascontiguousarray(target_boxes, dtype=np.int32)
    n_t = int(targets.shape[0])
    if t_ids.size == 0 or n_t == 0:
        return targets, np.zeros(n_t + 1, np.int32), np.empty(0, np.int32)
    row_of = np.full(max(int(targets.max()), int(t_ids.max())) + 1, -1, np.int32)
    row_of[targets] = np.arange(n_t, dtype=np.int32)
    rows = row_of[t_ids]
    v = rows >= 0
    packed = (rows[v].astype(np.int64) << np.int64(32)) | s_ids[v].astype(np.int64)
    packed.sort()
    counts = np.bincount((packed >> np.int64(32)).astype(np.int32), minlength=n_t)
    dt = np.int32 if int(counts.sum()) <= np.iinfo(np.int32).max else np.int64
    starts = np.zeros(n_t + 1, dtype=dt)
    np.cumsum(counts, out=starts[1:])
    lists = np.ascontiguousarray(packed & np.int64(0xFFFFFFFF), np.int32)
    return targets, starts, lists


def _csr_to_pairs(
    targets: np.ndarray, starts: np.ndarray, lists: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Expand CSR interaction lists back to dense ``(tboxes, sboxes)`` arrays."""
    if lists.size == 0:
        return _empty_pair_arrays()
    return (
        np.repeat(targets, np.diff(starts)).astype(np.int32, copy=False),
        np.ascontiguousarray(lists, dtype=np.int32),
    )


def _classify_diff_level_pairs(
    idx: np.ndarray, coarse_c: np.ndarray, fine_c: np.ndarray,
    ldiff: np.ndarray, fine_cnts: np.ndarray, pow2: np.ndarray,
    n_away: int, sep_a: int, desc_a: int, actions: np.ndarray, cp: np.ndarray,
) -> None:
    """Classify unequal-level dual-tree pairs on host in-place."""
    sc = pow2[ldiff][:, None]
    gap = np.maximum(fine_c - (coarse_c + 1) * sc, coarse_c * sc - (fine_c + 1))
    sep = np.max(gap, axis=1) >= n_away
    actions[idx[sep]] = sep_a
    if (adj := idx[~sep]).size > 0:
        cnt_a = fine_cnts[adj]
        lm = cnt_a == 0
        actions[adj[lm]], actions[adj[~lm]] = 1, desc_a
        cp[adj[~lm]] = cnt_a[~lm]


def _run_dual_tree_traversal(
    geom: NativeTreeGeometry,
    *,
    n_away: int = 1,
    queue: Any | None = None,
    transform: str = "auto",
) -> tuple[
    tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray],
    tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray],
]:
    """Run zero-CSR level-synchronous dual-tree traversal from root ``(0, 0)``."""
    packed_ch, ch_counts = geom.ensure_hierarchy()
    coords, levels = geom.box_coords, geom.box_levels
    pow2, pow2_diff = _pow2_table(), _pow2_diff_table()
    div_lut, mod_lut = _div_mod_luts(geom.dim)
    list_t: list[list[np.ndarray]] = [[], [], [], []]
    list_s: list[list[np.ndarray]] = [[], [], [], []]
    ft, fs = np.array([0], dtype=np.int32), np.array([0], dtype=np.int32)

    if queue is not None:
        coords_dev, lv_dev = to_device(queue, coords), to_device(queue, levels)
        ch_counts_dev = to_device(queue, ch_counts)
        packed_ch_dev = to_device(queue, packed_ch.astype(np.int64, copy=False))
        pow2_diff_dev = to_device(queue, pow2_diff)
        div_lut_dev = to_device(queue, div_lut)
        mod_lut_dev = to_device(queue, mod_lut)
        gap_s = select_1d_schedule(_dtt_gap_schedule, queue, transform)
        act_s = select_1d_schedule(_dtt_action_schedule, queue, transform)
        exp_s = select_1d_schedule(_dtt_expand_pairs_schedule, queue, transform)

    while (m := int(ft.size)) > 0:
        if queue is not None:
            ft_d, fs_d = to_device(queue, ft), to_device(queue, fs)
            gap_d = to_device(queue, np.empty(m, dtype=np.int64))
            act_d = to_device(queue, np.empty(m, dtype=np.int32))
            cnt_d = to_device(queue, np.empty(m, dtype=np.int64))
            gap_s.launch(
                queue, pair_t=ft_d, pair_s=fs_d, box_coords=coords_dev,
                box_levels=lv_dev, pow2_diff=pow2_diff_dev, out_gap=gap_d,
                checking_once=("box_coords", "box_levels", "pow2_diff"),
            )
            act_s.launch(
                queue, pair_t=ft_d, pair_s=fs_d, box_levels=lv_dev,
                child_counts=ch_counts_dev, pair_gap=gap_d, out_action=act_d,
                out_child_pairs=cnt_d, n_away=int(n_away),
                checking_once=("box_levels", "child_counts"),
            )
            actions, child_pairs = to_host(queue, act_d), to_host(queue, cnt_d)
        else:
            lt, ls = levels[ft], levels[fs]
            ct, cs, c_t, c_s = ch_counts[ft], ch_counts[fs], coords[ft], coords[fs]
            actions = np.zeros(m, dtype=np.int32)
            child_pairs = np.zeros(m, dtype=np.int32)
            if np.any(eq := lt == ls):
                idx = np.flatnonzero(eq)
                sep = (np.max(np.abs(c_t[idx] - c_s[idx]), axis=1) - 1) >= n_away
                actions[idx[sep]] = 2
                if (adj := idx[~sep]).size > 0:
                    ct_a, cs_a = ct[adj], cs[adj]
                    actions[adj[(ct_a == 0) & (cs_a == 0)]] = 1
                    for ma, ca, cnt_a in (
                        ((ct_a > 0) & (cs_a > 0), 7, ct_a * cs_a),
                        ((ct_a > 0) & (cs_a == 0), 5, ct_a),
                        ((ct_a == 0) & (cs_a > 0), 6, cs_a),
                    ):
                        actions[adj[ma]], child_pairs[adj[ma]] = ca, cnt_a[ma]
            for cond, cc, fc, ld, fcnt, sa, da in (
                (lt < ls, c_t, c_s, ls - lt, cs, 3, 6),
                (lt > ls, c_s, c_t, lt - ls, ct, 4, 5),
            ):
                if np.any(cond):
                    idx = np.flatnonzero(cond)
                    _classify_diff_level_pairs(
                        idx, cc[idx], fc[idx], ld[idx], fcnt,
                        pow2, n_away, sa, da, actions, child_pairs,
                    )

        for code in range(1, 5):
            if np.any(mask := actions == code):
                list_t[code - 1].append(ft[mask])
                list_s[code - 1].append(fs[mask])

        if not np.any(desc := actions >= 5):
            break
        desc_t = np.ascontiguousarray(ft[desc], dtype=np.int32)
        desc_s = np.ascontiguousarray(fs[desc], dtype=np.int32)
        desc_act = np.ascontiguousarray(actions[desc], dtype=np.int32)
        row_lens = np.ascontiguousarray(child_pairs[desc], dtype=np.int64)
        offs_i64 = np.zeros(desc_t.shape[0] + 1, dtype=np.int64)
        np.cumsum(row_lens, out=offs_i64[1:])
        if (n_out := int(offs_i64[-1])) == 0:
            break

        if queue is not None:
            offs = (
                offs_i64.astype(np.int32, copy=False)
                if n_out <= np.iinfo(np.int32).max
                else offs_i64
            )
            out_t_d = to_device(queue, np.empty(n_out, dtype=np.int64))
            os_d = to_device(queue, np.empty(n_out, dtype=np.int64))
            off_d = to_device(queue, offs)
            exp_s.launch(
                queue, desc_t=to_device(queue, desc_t),
                desc_s=to_device(queue, desc_s),
                desc_action=to_device(queue, desc_act),
                packed_children=packed_ch_dev, child_counts=ch_counts_dev,
                div_lut=div_lut_dev, mod_lut=mod_lut_dev,
                row_lens_d=to_device(queue, row_lens),
                out_t=Rows(out_t_d, offsets=off_d),
                out_s=Rows(os_d, offsets=off_d),
                checking_once=("child_counts", "div_lut", "mod_lut"),
            )
            ft = to_host(queue, out_t_d).astype(np.int32, copy=False)
            fs = to_host(queue, os_d).astype(np.int32, copy=False)
        else:
            tp, sp = [], []
            for cd in (5, 6, 7):
                if not np.any(md := desc_act == cd):
                    continue
                td, sd = desc_t[md], desc_s[md]
                if cd == 5 and (pos := _segmented_offsets(c := ch_counts[td])).size:
                    tp.append(packed_ch[np.repeat(td, c), pos])
                    sp.append(np.repeat(sd, c))
                elif cd == 6:
                    c = ch_counts[sd]
                    if (pos := _segmented_offsets(c)).size:
                        tp.append(np.repeat(td, c))
                        sp.append(packed_ch[np.repeat(sd, c), pos])
                elif cd == 7:
                    csd = ch_counts[sd]
                    cnt = ch_counts[td].astype(np.int64) * csd.astype(np.int64)
                    if (k7 := _segmented_offsets(cnt)).size:
                        cs_rep = np.repeat(csd, cnt)
                        tp.append(packed_ch[np.repeat(td, cnt), div_lut[cs_rep, k7]])
                        sp.append(packed_ch[np.repeat(sd, cnt), mod_lut[cs_rep, k7]])
            ft = np.ascontiguousarray(
                tp[0] if len(tp) == 1 else np.concatenate(tp), np.int32
            )
            fs = np.ascontiguousarray(
                sp[0] if len(sp) == 1 else np.concatenate(sp), np.int32
            )

    return tuple(
        _empty_pair_arrays()
        if not list_t[k]
        else (
            np.concatenate(list_t[k]).astype(np.int32, copy=False),
            np.concatenate(list_s[k]).astype(np.int32, copy=False),
        )
        for k in range(4)
    )  # type: ignore[return-value]


def _normalize_chunks(chunks: Iterable[Any], n_boxes: int) -> list[tuple[int, int]]:
    """Normalize chunk descriptors into validated ``(start, end)`` pairs."""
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
            raise ValueError(f"bad chunk ({start}, {stop}) for n_boxes={n_boxes}")
        out.append((start, stop))
    return out


def _csr_slice_sources(
    starts: np.ndarray, lists: np.ndarray, rows: np.ndarray
) -> np.ndarray:
    """Gather all CSR neighbor entries for the selected *rows*."""
    if rows.size == 0 or lists.size == 0:
        return np.empty(0, dtype=np.int32)
    r_st = starts[rows]
    r_cnt = starts[rows + 1] - r_st
    if not np.any(nz := r_cnt > 0):
        return np.empty(0, dtype=np.int32)
    r_st, r_cnt = r_st[nz], r_cnt[nz]
    return lists[np.repeat(r_st, r_cnt) + _segmented_offsets(r_cnt)]


def _extract_disjoint_halos_from_pairs(
    t_ids: np.ndarray, s_ids: np.ndarray,
    chunk_of_box: np.ndarray, n_chunks: int, n_boxes: int,
) -> list[np.ndarray]:
    """Extract sorted unique external source halos per chunk in one O(nnz) pass."""
    empty = np.empty(0, dtype=np.int32)
    if t_ids.size == 0 or n_chunks == 0:
        return [empty] * n_chunks
    tc, sc = chunk_of_box[t_ids], chunk_of_box[s_ids]
    if not np.any(ext := (tc >= 0) & (tc != sc)):
        return [empty] * n_chunks
    nb64 = np.int64(n_boxes)
    uk = np.unique(tc[ext].astype(np.int64) * nb64 + s_ids[ext].astype(np.int64))
    u_src = np.ascontiguousarray(uk % nb64, dtype=np.int32)
    offs = np.zeros(n_chunks + 1, dtype=np.intp)
    cnts = np.bincount((uk // nb64).astype(np.intp, copy=False), minlength=n_chunks)
    np.cumsum(cnts, out=offs[1:])
    return [
        np.ascontiguousarray(u_src[int(offs[c]) : int(offs[c + 1])])
        if offs[c + 1] > offs[c]
        else empty
        for c in range(n_chunks)
    ]


def _validate_halo_options(
    ordering: Literal["morton", "raw"], scopes: Iterable[str] | None
) -> frozenset[str]:
    """Validate *ordering* and *scopes* for subtree halo extraction."""
    if ordering not in ("morton", "raw"):
        raise ValueError(f"unsupported ordering={ordering!r}; expected morton/raw")
    if scopes is None:
        return frozenset(_ALL_HALO_SCOPE_NAMES)
    active = frozenset(scopes)
    if unknown := active - frozenset(_ALL_HALO_SCOPE_NAMES):
        raise ValueError(f"unsupported halo scopes {sorted(unknown)}")
    return active


def _extract_subtree_halos_for_plan(
    geom: NativeTreeGeometry,
    chunks: Iterable[Any],
    active_plan: TraversalPlan,
    *,
    ordering: Literal["morton", "raw"] = "morton",
    queue: Any | None = None,
    active_scopes: frozenset[str],
    precomputed_pairs: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[SubtreeHaloSpec]:
    """Extract List-1/2/3/4 surface halos against an already-built *active_plan*."""
    box_order = (
        active_plan.morton_table.morton_order
        if ordering == "morton"
        else np.arange(geom.n_boxes, dtype=np.int32)
    )
    norm_chunks = _normalize_chunks(chunks, geom.n_boxes)
    n_chunks, is_leaf = len(norm_chunks), geom.is_leaf_mask
    is_bal = active_plan.memory_report.is_2to1_balanced
    csr = active_plan.explicit_csr
    empty_i32 = np.empty(0, dtype=np.int32)
    owned_list = [
        np.sort(box_order[s:e]).astype(np.int32, copy=False)
        for s, e in norm_chunks
    ]

    chunk_of = np.full(geom.n_boxes, -1, dtype=np.int32)
    disjoint = True
    for cid, owned in enumerate(owned_list):
        if owned.size > 0:
            if np.any(chunk_of[owned] != -1):
                disjoint = False
                break
            chunk_of[owned] = cid

    pre_halos = {
        sc: _extract_disjoint_halos_from_pairs(
            precomputed_pairs[sc][0], precomputed_pairs[sc][1],
            chunk_of, n_chunks, geom.n_boxes,
        )
        for sc in _ALL_HALO_SCOPE_NAMES
        if (
            disjoint and precomputed_pairs
            and sc in active_scopes and sc in precomputed_pairs
        )
    }
    need = active_scopes - frozenset(pre_halos)
    leaf_row: np.ndarray | None = None
    if csr is not None and (need & {"list1", "list3"}):
        leaf_row = np.full(geom.n_boxes, -1, dtype=np.int32)
        leaf_row[csr.list1_targets] = np.arange(
            csr.list1_targets.shape[0], dtype=np.int32
        )
    dtt = (
        None
        if (csr is not None or is_bal or not (need & {"list1", "list3", "list4"}))
        else active_plan._get_dtt_lists(queue=queue)
    )

    specs: list[SubtreeHaloSpec] = []
    n_cases = len(list1_case_specs_for_dim(geom.dim))
    for ci, ((s_b, e_b), owned) in enumerate(
        zip(norm_chunks, owned_list, strict=True)
    ):
        owned_leaves = owned[is_leaf[owned] == 1]
        if not need:
            halos = tuple(
                pre_halos[s][ci] if s in pre_halos else empty_i32
                for s in _ALL_HALO_SCOPE_NAMES
            )
        else:
            omask = np.zeros(geom.n_boxes, dtype=bool)
            omask[owned] = True
            raw_s: dict[str, np.ndarray] = dict.fromkeys(
                _ALL_HALO_SCOPE_NAMES, empty_i32
            )
            if csr is not None:
                lrows = (
                    (lr := leaf_row[owned_leaves])[lr >= 0]
                    if leaf_row is not None
                    else empty_i32
                )
                for k, rs in ((1, lrows), (2, owned), (3, lrows), (4, owned)):
                    if (sn := f"list{k}") in need:
                        raw_s[sn] = _csr_slice_sources(
                            getattr(csr, f"{sn}_starts"),
                            getattr(csr, f"{sn}_lists"),
                            rs,
                        )
            else:
                if "list2" in need:
                    raw_s["list2"] = active_plan._query_list2_morton_for_boxes(
                        owned, queue=queue
                    )[1]
                if is_bal:
                    if "list1" in need:
                        p_fn = active_plan._probe_list1_case_morton
                        parts = [
                            cp.source_boxes
                            for k in range(n_cases)
                            if (cp := p_fn(k, owned_leaves, queue=queue)).n_pairs
                        ]
                        raw_s["list1"] = (
                            np.concatenate(parts) if parts else empty_i32
                        )
                    if "list3" in need:
                        raw_s["list3"] = active_plan._query_list3_morton_for_leaves(
                            owned_leaves
                        )[1]
                    if "list4" in need:
                        raw_s["list4"] = active_plan._query_list4_morton_for_boxes(
                            owned
                        )[1]
                elif dtt is not None:
                    for sn, i_d in (("list1", 0), ("list3", 2), ("list4", 3)):
                        if sn in need:
                            raw_s[sn] = dtt[i_d][1][omask[dtt[i_d][0]]]

            def _res(
                sn: str, arr: np.ndarray, *, idx: int = ci, om: np.ndarray = omask
            ) -> np.ndarray:
                if sn not in active_scopes:
                    return empty_i32
                if sn in pre_halos:
                    return pre_halos[sn][idx]
                ext = arr[~om[arr]] if arr.size > 0 else empty_i32
                return (
                    np.unique(ext).astype(np.int32, copy=False)
                    if ext.size > 0
                    else empty_i32
                )

            halos = tuple(_res(s, raw_s[s]) for s in _ALL_HALO_SCOPE_NAMES)

        ne = [h for h in halos if h.size > 0]
        all_h = (
            ne[0] if len(ne) == 1 else (
                np.unique(np.concatenate(ne)).astype(np.int32, copy=False)
                if ne else empty_i32
            )
        )
        specs.append(
            SubtreeHaloSpec(
                ci, s_b, e_b, owned, owned_leaves,
                halos[0], halos[1], halos[2], halos[3],
                all_h, float(all_h.size) / float(max(1, owned.size)),
            )
        )
    return specs
