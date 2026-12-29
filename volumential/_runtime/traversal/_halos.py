# SPDX-License-Identifier: MIT
"""Subtree surface halo extraction for out-of-core Morton chunking."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from volumential._runtime.traversal._constants import list1_case_specs_for_dim
from volumential._runtime.traversal._dtt import SubtreeHaloSpec, _normalize_chunks
from volumential._runtime.traversal._geometry import NativeTreeGeometry


if TYPE_CHECKING:
    from volumential._runtime.traversal._plan import TraversalPlan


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


def _validate_halo_options(
    ordering: Literal["morton", "raw"],
    scopes: Iterable[str] | None,
) -> frozenset[str]:
    """Validate *ordering* and *scopes* for subtree halo extraction."""
    if ordering not in ("morton", "raw"):
        raise ValueError(
            f"unsupported ordering={ordering!r}; expected 'morton' or 'raw'"
        )
    if scopes is None:
        return frozenset(_ALL_HALO_SCOPE_NAMES)
    active_scopes = frozenset(scopes)
    unknown = active_scopes - frozenset(_ALL_HALO_SCOPE_NAMES)
    if unknown:
        raise ValueError(
            f"unsupported halo scopes {sorted(unknown)}; "
            f"expected subset of {list(_ALL_HALO_SCOPE_NAMES)}"
        )
    return active_scopes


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
