# SPDX-License-Identifier: MIT
"""Unified multi-mode ``TraversalPlan`` and explicit CSR materialization."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import Any, Literal

import numpy as np

from volumential._runtime.device import to_device, to_host
from volumential._runtime.schedule import select_1d_schedule, select_2d_schedule
from volumential._runtime.traversal._constants import (
    ResolvedTraversalMode,
    TraversalMode,
    _encode_morton_np,
    _list2_offset_table,
    _list3_fine_offsets,
    _list4_parent_offsets,
    list1_case_specs_for_dim,
)
from volumential._runtime.traversal._dtt import (
    CaseInteractionPairs,
    ExplicitCSRLists,
    SubtreeHaloSpec,
    TraversalMemoryReport,
    _csr_to_pairs,
    _empty_case_pairs,
    _empty_pair_arrays,
    _pairs_to_csr,
    _run_dual_tree_traversal,
)
from volumential._runtime.traversal._geometry import NativeTreeGeometry
from volumential._runtime.traversal._halos import (
    _extract_subtree_halos_for_plan,
    _validate_halo_options,
)
from volumential._runtime.traversal._kernels import (
    _compact_case_pairs_schedule,
    _morton_list1_case_keys_2d_schedule,
    _morton_list1_case_keys_3d_schedule,
    _morton_list2_keys_2d_schedule,
    _morton_list2_keys_3d_schedule,
)
from volumential._runtime.traversal._morton_hash import MortonHashTable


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
        active_scopes = _validate_halo_options(ordering, scopes)
        return _extract_subtree_halos_for_plan(
            self.geometry,
            chunks,
            self,
            ordering=ordering,
            queue=queue,
            active_scopes=active_scopes,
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
