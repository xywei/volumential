# SPDX-License-Identifier: MIT
"""Decoupled, multi-mode native FMM tree traversal (Layer 0 runtime module)."""

from __future__ import annotations

import contextlib
import math
from collections.abc import Iterable, Iterator
from typing import Any, Literal

import numpy as np

from volumential._runtime.device import to_device, to_host
from volumential._runtime.schedule import select_1d_schedule, select_2d_schedule
from volumential._runtime.traversal._core import (
    MAX_MORTON_LEVEL_2D,
    MAX_MORTON_LEVEL_3D,
    CaseInteractionPairs,
    ExplicitCSRLists,
    MortonHashTable,
    NativeTreeGeometry,
    ResolvedTraversalMode,
    SubtreeHaloSpec,
    TraversalMemoryReport,
    TraversalMode,
    _build_children_from_parents as _build_children_from_parents,
    _cached_device_bufs as _cached_device_bufs,
    _check_balance_and_max_jump,
    _check_dim as _check_dim,
    _col_offsets as _col_offsets,
    _compute_level_starts as _compute_level_starts,
    _concat_i32 as _concat_i32,
    _concat_pairs as _concat_pairs,
    _coords_to_octant as _coords_to_octant,
    _csr_to_pairs,
    _empty_case_pairs,
    _empty_pair_arrays,
    _encode_morton_np as _encode_morton_np,
    _extract_subtree_halos_for_plan,
    _i32,
    _list2_offset_table as _list2_offset_table,
    _list3_fine_offsets,
    _list4_parent_offsets,
    _morton_compact_lut_u64 as _morton_compact_lut_u64,
    _morton_dilation_lut as _morton_dilation_lut,
    _pack_children as _pack_children,
    _pairs_to_csr as _pairs_to_csr,
    _run_dual_tree_traversal,
    _segmented_offsets as _segmented_offsets,
    _unique_ext_halo as _unique_ext_halo,
    _validate_halo_options,
    build_adaptive_tree_geometry,
    build_morton_hash_table,
    build_uniform_tree_geometry,
    decode_morton_level_i64,
    encode_morton_level_i64,
    list1_case_specs_for_dim,
    morton_superbox_leaf_range_i64,
)
from volumential._runtime.traversal._kernels import (
    _compact_case_pairs_schedule,
    _dtt_action_schedule as _dtt_action_schedule,
    _dtt_expand_pairs_schedule as _dtt_expand_pairs_schedule,
    _dtt_gap_schedule as _dtt_gap_schedule,
    _morton_encode_2d_schedule as _morton_encode_2d_schedule,
    _morton_encode_3d_schedule as _morton_encode_3d_schedule,
    _morton_hash_lookup_schedule as _morton_hash_lookup_schedule,
    _morton_hash_slot_schedule as _morton_hash_slot_schedule,
    _morton_list1_case_keys_2d_schedule as _morton_list1_case_keys_2d_schedule,
    _morton_list1_case_keys_3d_schedule as _morton_list1_case_keys_3d_schedule,
    _morton_list1_case_schedules,
    _morton_list2_keys_2d_schedule as _morton_list2_keys_2d_schedule,
    _morton_list2_keys_3d_schedule as _morton_list2_keys_3d_schedule,
    _morton_list2_schedules,
    compact_case_pairs_kernel,
    dtt_action_kernel,
    dtt_expand_pairs_kernel,
    dtt_gap_kernel,
    morton_encode_2d_kernel,
    morton_encode_3d_kernel,
    morton_encode_kernel,
    morton_hash_lookup_kernel,
    morton_hash_slot_kernel,
    morton_list1_case_keys_2d_kernel,
    morton_list1_case_keys_3d_kernel,
    morton_list1_case_keys_kernel,
    morton_list2_keys_2d_kernel,
    morton_list2_keys_3d_kernel,
    morton_list2_keys_kernel,
)


_USE_PLAN_QUEUE: Any = object()
_EXPLICIT_CSR_SOFT_CAP_BYTES = 64 * 1024 * 1024
_EXPLICIT_CSR_MAX_BOXES = 65_536
_VALID_MODES = (
    "colleague", "cooperative_dual_tree", "implicit_morton",
    "dual_tree", "explicit_csr", "auto",
)


def _grid_flat_idx(c: np.ndarray, lev: int, dim: int) -> np.ndarray:
    if dim == 2:
        return (c[:, 0] << lev) | c[:, 1]
    return (c[:, 0] << (2 * lev)) | (c[:, 1] << lev) | c[:, 2]


class TraversalPlan:
    """Unified multi-mode native FMM traversal plan."""

    def __init__(
        self, geometry: NativeTreeGeometry, requested_mode: TraversalMode,
        resolved_mode: ResolvedTraversalMode, morton_table: MortonHashTable,
        memory_report: TraversalMemoryReport, *,
        explicit_csr: ExplicitCSRLists | None = None, queue: Any | None = None,
        transform: str = "auto", colleague_table: Any | None = None,
        cooperative_evaluator: Any | None = None, device_tree: Any | None = None,
    ) -> None:
        self.geometry, self.requested_mode = geometry, requested_mode
        self.resolved_mode, self.morton_table = resolved_mode, morton_table
        self.memory_report, self.explicit_csr = memory_report, explicit_csr
        self.queue, self.transform = queue, transform
        self.colleague_table = colleague_table
        self.cooperative_evaluator = cooperative_evaluator
        self.device_tree, self._dtt_cache = device_tree, None
        self._level_grid_cache: dict[tuple[int, bool], np.ndarray] = {}

    def _get_level_grid(self, lev: int, *, leaf_only: bool) -> np.ndarray | None:
        dim, gsz = self.geometry.dim, 1 << (self.geometry.dim * lev)
        if gsz > 262_144:
            return None
        key = (lev, leaf_only)
        if (grid := self._level_grid_cache.get(key)) is not None:
            return grid
        geom = self.geometry
        mask = geom.box_levels == lev
        if leaf_only:
            mask &= geom.is_leaf_mask == 1
        grid = np.full(gsz, -1, dtype=np.int32)
        if (bids := np.flatnonzero(mask).astype(np.int32)).size > 0:
            grid[_grid_flat_idx(geom.box_coords[bids], lev, dim)] = bids
        self._level_grid_cache[key] = grid
        return grid

    def _lookup_level_or_morton(
        self, coords: np.ndarray, levels: np.ndarray, *, leaf_only: bool
    ) -> np.ndarray:
        dim, lev0 = self.geometry.dim, int(levels[0])
        grid = (
            self._get_level_grid(lev0, leaf_only=leaf_only)
            if bool(np.all(levels == lev0)) else None
        )
        if grid is not None:
            return grid[_grid_flat_idx(coords, lev0, dim)]
        return self.morton_table.lookup_keys(
            _encode_morton_np(coords, levels, dim), leaf_only=leaf_only
        )

    def list1_case_specs(self) -> tuple[tuple[int, tuple[int, ...]], ...]:
        """Return ordered ``(dlev, offset)`` specifications for 2:1 List-1 cases."""
        return list1_case_specs_for_dim(self.geometry.dim)

    def _get_dtt_lists(self, queue: Any = _USE_PLAN_QUEUE) -> Any:
        if self._dtt_cache is None:
            q = self.queue if queue is _USE_PLAN_QUEUE else queue
            self._dtt_cache = _run_dual_tree_traversal(
                self.geometry, queue=q, transform=self.transform
            )
        return self._dtt_cache

    def _probe_list1_case_morton(
        self, case_id: int, leaf_ids: np.ndarray | None = None, *,
        queue: Any = _USE_PLAN_QUEUE,
    ) -> CaseInteractionPairs:
        specs = self.list1_case_specs()
        if not (0 <= case_id < len(specs)):
            raise IndexError(f"case_id={case_id} out of range [0, {len(specs)})")
        dlev, offset = specs[case_id]
        geom, dim = self.geometry, self.geometry.dim
        q = self.queue if queue is _USE_PLAN_QUEUE else queue
        assert geom.leaf_box_ids is not None
        l_ids = geom.leaf_box_ids if leaf_ids is None else _i32(leaf_ids)
        n_l, (min_ll, max_ll) = int(l_ids.shape[0]), geom._leaf_level_bounds
        if n_l == 0 or (dlev != 0 and min_ll == max_ll):
            return _empty_case_pairs(case_id, dlev, offset)
        if q is not None:
            bufs = self.morton_table._device_buffers(geom, q)
            l_dev = bufs["leaf_ids"] if leaf_ids is None else to_device(q, l_ids)
            keys_d = to_device(q, np.full(n_l, -1, dtype=np.int64))
            chk = ("leaf_ids", "box_levels") if leaf_ids is None else ("box_levels",)
            select_1d_schedule(
                _morton_list1_case_schedules[dim], q, self.transform
            ).launch(
                q, leaf_ids=l_dev, box_coords=bufs["box_coords"],
                box_levels=bufs["box_levels"], pow2_diff=bufs["pow2_diff"],
                lut=bufs["lut"], out_keys=keys_d, case_dlev=int(dlev),
                dx=int(offset[0]), dy=int(offset[1]),
                dz=int(offset[2]) if dim == 3 else 0, checking_once=chk,
            )
            hit_d = self.morton_table._lookup_keys_dev(
                keys_d, n_l, q, transform=self.transform, leaf_only=True,
                ht_keys_dev=bufs["ht_keys"], ht_vals_dev=bufs["ht_vals"],
            )
            active_pos = np.flatnonzero(to_host(q, hit_d) >= 0).astype(np.int32)
            if (n_hits := int(active_pos.shape[0])) == 0:
                return _empty_case_pairs(case_id, dlev, offset)
            out_t_d = to_device(q, np.empty(n_hits, np.int32))
            out_s_d = to_device(q, np.empty(n_hits, np.int32))
            select_1d_schedule(
                _compact_case_pairs_schedule, q, self.transform
            ).launch(
                q, leaf_ids=l_dev, hit_sbox=hit_d,
                active_pos=to_device(q, active_pos),
                out_tbox=out_t_d, out_sbox=out_s_d,
            )
            return CaseInteractionPairs(
                case_id, dlev, offset,
                _i32(to_host(q, out_t_d)), _i32(to_host(q, out_s_d)),
            )
        levels = geom.box_levels[l_ids]
        if dlev != 0:
            lm = (levels > min_ll) if dlev == -1 else (levels < max_ll)
            if not np.any(lm):
                return _empty_case_pairs(case_id, dlev, offset)
            l_ids, levels = l_ids[lm], levels[lm]
        coords, off_a = geom.box_coords[l_ids], np.asarray(offset, np.int64)
        sl = levels + dlev
        if dlev == -1:
            valid = (levels >= 1) & np.all(
                off_a[None] * (2 * (coords & 1) - 1) >= 0, axis=1
            )
            cand = (coords >> 1) + off_a[None]
        else:
            valid = np.ones(l_ids.shape[0], dtype=bool)
            cand = (coords if dlev == 0 else (coords << 1)) + off_a[None]
        lim = np.int64(1) << np.maximum(sl, 0).astype(np.int64)
        valid &= np.all((cand >= 0) & (cand < lim[:, None]), axis=1)
        if not np.any(valid):
            return _empty_case_pairs(case_id, dlev, offset)
        idxs = np.flatnonzero(valid)
        found = self._lookup_level_or_morton(cand[idxs], sl[idxs], leaf_only=True)
        if not np.any(hits := found >= 0):
            return _empty_case_pairs(case_id, dlev, offset)
        return CaseInteractionPairs(
            case_id, dlev, offset, _i32(l_ids[idxs[hits]]), _i32(found[hits])
        )

    def compact_list1_case(
        self, case_id: int, *, queue: Any = _USE_PLAN_QUEUE
    ) -> CaseInteractionPairs:
        """Return dense contiguous ``(tbox, sbox)`` pairs for one List-1 case."""
        if self.explicit_csr is not None and self.memory_report.is_2to1_balanced:
            return self.explicit_csr.list1_case_pairs[case_id]
        if not self.memory_report.is_2to1_balanced:
            raise ValueError(
                "per-case 2:1 List-1 compaction requires a 2:1-balanced tree"
            )
        if self.resolved_mode == "colleague" and self.colleague_table is not None:
            return (
                self.colleague_table.query_list1_case(case_id)
                if queue is _USE_PLAN_QUEUE
                else self.colleague_table.query_list1_case(case_id, queue=queue)
            )
        return self._probe_list1_case_morton(case_id, queue=queue)

    def iter_list1_cases(
        self, *, skip_empty: bool = False, queue: Any = _USE_PLAN_QUEUE
    ) -> Iterator[CaseInteractionPairs]:
        """Yield ``CaseInteractionPairs`` one List-1 stencil case at a time."""
        for cid in range(len(self.list1_case_specs())):
            pairs = self.compact_list1_case(cid, queue=queue)
            if not (skip_empty and pairs.n_pairs == 0):
                yield pairs

    def _query_list2_morton_for_boxes(
        self, query_boxes: np.ndarray, *, queue: Any = _USE_PLAN_QUEUE
    ) -> tuple[np.ndarray, np.ndarray]:
        qb = _i32(query_boxes)
        if (n_q := int(qb.shape[0])) == 0:
            return _empty_pair_arrays()
        geom, dim = self.geometry, self.geometry.dim
        n_slots = (6**dim) - (3**dim)
        q = self.queue if queue is _USE_PLAN_QUEUE else queue
        if q is not None:
            bufs = self.morton_table._device_buffers(geom, q)
            keys_d = to_device(q, np.full((n_q, n_slots), -1, dtype=np.int64))
            select_2d_schedule(
                _morton_list2_schedules[dim], q, self.transform, n_q, n_slots
            ).launch(
                q, query_boxes=to_device(q, qb), box_coords=bufs["box_coords"],
                box_levels=bufs["box_levels"],
                list2_offsets_shifted=bufs["list2_offsets_shifted"],
                pow2_table=bufs["pow2"], lut=bufs["lut"], out_keys=keys_d,
                checking_once=("box_levels", "list2_offsets_shifted"),
            )
            out_h = to_host(
                q,
                self.morton_table._lookup_keys_dev(
                    keys_d.reshape(n_q * n_slots), n_q * n_slots, q,
                    transform=self.transform, leaf_only=False,
                    ht_keys_dev=bufs["ht_keys"], ht_vals_dev=bufs["ht_vals"],
                ),
            ).reshape(n_q, n_slots)
            qi_i, si_i = np.nonzero(out_h >= 0)
            return (
                _empty_pair_arrays() if qi_i.size == 0
                else (_i32(qb[qi_i]), _i32(out_h[qi_i, si_i]))
            )
        levels = geom.box_levels[qb]
        if not np.any(active := levels >= 1):
            return _empty_pair_arrays()
        qb_a, lev_a, off_tbl = qb[active], levels[active], _list2_offset_table(dim)
        t_parts, s_parts = [], []
        for lev in map(int, np.unique(lev_a).tolist()):
            qb_l = qb_a[lev_a == lev]
            c_l = geom.box_coords[qb_l].astype(np.int32, copy=False)
            par = sum(((c_l[:, a] & 1) << a) for a in range(dim))
            cand = c_l[:, None, :] + off_tbl[par]
            qi_i, si_i = np.nonzero(
                np.all((cand >= 0) & (cand < (1 << lev)), axis=2)
            )
            if qi_i.size == 0:
                continue
            found = self._lookup_level_or_morton(
                cand[qi_i, si_i], np.full(qi_i.size, lev, dtype=np.int32),
                leaf_only=False,
            )
            if np.any(hits := found >= 0):
                t_parts.append(qb_l[qi_i[hits]])
                s_parts.append(found[hits])
        return _concat_pairs(t_parts, s_parts)

    def _query_list34_morton(
        self, box_ids: np.ndarray, *, is_list3: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        geom, (min_ll, max_ll) = self.geometry, self.geometry._leaf_level_bounds
        b_ids = _i32(box_ids)
        if b_ids.size == 0 or min_ll == max_ll:
            return _empty_pair_arrays()
        lv = geom.box_levels[b_ids]
        if not np.any(mask := (lv < max_ll) if is_list3 else (lv > min_ll)):
            return _empty_pair_arrays()
        b_a, coords = b_ids[mask], geom.box_coords[b_ids[mask]]
        if is_list3:
            sl = geom.box_levels[b_a] + 1
            cand = (coords << 1)[:, None, :] + _list3_fine_offsets(geom.dim)[None]
            extra_ok: Any = True
        else:
            sl = geom.box_levels[b_a] - 1
            offs = _list4_parent_offsets(geom.dim)
            extra_ok = np.any(
                offs[None, :, :] * (2 * (coords & 1)[:, None, :] - 1) < 0, axis=2
            )
            cand = (coords >> 1)[:, None, :] + offs[None, :, :]
        lim = (np.int64(1) << sl.astype(np.int64))[:, None, None]
        bi, oi = np.nonzero(extra_ok & np.all((cand >= 0) & (cand < lim), axis=2))
        if bi.size == 0:
            return _empty_pair_arrays()
        found = self.morton_table.lookup_keys(
            _encode_morton_np(cand[bi, oi], sl[bi], geom.dim),
            leaf_only=not is_list3,
        )
        return (
            (_i32(b_a[bi[hits]]), _i32(found[hits]))
            if np.any(hits := found >= 0) else _empty_pair_arrays()
        )

    def _query_list_pairs(
        self, list_num: int, queue: Any
    ) -> tuple[np.ndarray, np.ndarray]:
        if self.explicit_csr is not None:
            c = self.explicit_csr
            return _csr_to_pairs(
                getattr(c, f"list{list_num}_targets"),
                getattr(c, f"list{list_num}_starts"),
                getattr(c, f"list{list_num}_lists"),
            )
        if self.resolved_mode in ("dual_tree", "cooperative_dual_tree"):
            return self._get_dtt_lists(queue=queue)[list_num - 1]
        if self.resolved_mode == "colleague" and self.colleague_table is not None:
            fn = getattr(self.colleague_table, f"query_list{list_num}_pairs")
            return (
                fn(queue=queue)
                if (list_num in (1, 2) and queue is not _USE_PLAN_QUEUE) else fn()
            )
        if list_num == 1:
            parts = list(self.iter_list1_cases(skip_empty=True, queue=queue))
            return _concat_pairs(
                [p.target_boxes for p in parts], [p.source_boxes for p in parts]
            )
        all_b = np.arange(self.geometry.n_boxes, dtype=np.int32)
        if list_num == 2:
            return self._query_list2_morton_for_boxes(all_b, queue=queue)
        assert self.geometry.leaf_box_ids is not None
        return self._query_list34_morton(
            self.geometry.leaf_box_ids if list_num == 3 else all_b,
            is_list3=list_num == 3,
        )

    def query_list1_pairs(
        self, *, queue: Any = _USE_PLAN_QUEUE
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-1 near-field leaf-leaf pairs as ``(tboxes, sboxes)``."""
        return self._query_list_pairs(1, queue)

    def query_list2_pairs(
        self, *, queue: Any = _USE_PLAN_QUEUE
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-2 same-level M2L pairs as ``(tboxes, sboxes)``."""
        return self._query_list_pairs(2, queue)

    def query_list3_pairs(
        self, *, queue: Any = _USE_PLAN_QUEUE
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-3 (leaf target, finer well-separated source) pairs."""
        return self._query_list_pairs(3, queue)

    def query_list4_pairs(
        self, *, queue: Any = _USE_PLAN_QUEUE
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all List-4 (finer target, coarser well-separated leaf) pairs."""
        return self._query_list_pairs(4, queue)

    def evaluate_cooperative(
        self, charges: np.ndarray, *, target_box_ids: np.ndarray | None = None
    ) -> Any:
        """Evaluate Laplace potentials via the Stage-3 cooperative dual-tree walk."""
        if self.cooperative_evaluator is None:
            raise RuntimeError("evaluate_cooperative() requires device_tree")
        return self.cooperative_evaluator.evaluate(
            charges, target_box_ids=target_box_ids
        )

    def extract_subtree_halos(
        self, chunks: Iterable[Any], *,
        ordering: Literal["morton", "raw"] = "morton",
        queue: Any | None = None, scopes: Iterable[str] | None = None,
    ) -> list[SubtreeHaloSpec]:
        """Extract thin List-1/2/3/4 surface halos for out-of-core subtree chunks."""
        return _extract_subtree_halos_for_plan(
            self.geometry, chunks, self, ordering=ordering, queue=queue,
            active_scopes=_validate_halo_options(ordering, scopes),
        )


def _build_explicit_csr_from_plan(
    geom: NativeTreeGeometry, morton_table: MortonHashTable, is_balanced: bool,
    *, queue: Any | None = None, transform: str = "auto",
) -> ExplicitCSRLists:
    assert geom.leaf_box_ids is not None
    all_b = np.arange(geom.n_boxes, dtype=np.int32)
    bq = None if geom.n_boxes < 32_768 else queue
    if is_balanced:
        rep = TraversalMemoryReport(
            geom.n_boxes, geom.n_leaves, geom.dim, True, 1, "implicit_morton", "csr",
            morton_table.nbytes, 12 * geom.n_leaves, 0, 0, 0, 1.0,
        )
        h = TraversalPlan(
            geom, "implicit_morton", "implicit_morton", morton_table, rep,
            queue=bq, transform=transform,
        )
        n_c = len(list1_case_specs_for_dim(geom.dim))
        case_pairs = tuple(h.compact_list1_case(c, queue=bq) for c in range(n_c))
        ne = [c for c in case_pairs if c.n_pairs > 0]
        l1_t, l1_s = _concat_pairs(
            [c.target_boxes for c in ne], [c.source_boxes for c in ne]
        )
        l2_t, l2_s = h.query_list2_pairs(queue=bq)
        l3_t, l3_s = h.query_list3_pairs(queue=bq)
        l4_t, l4_s = h.query_list4_pairs(queue=bq)
    else:
        (l1_t, l1_s), (l2_t, l2_s), (l3_t, l3_s), (l4_t, l4_s) = (
            _run_dual_tree_traversal(geom, queue=bq, transform=transform)
        )
        case_pairs = ()
    return ExplicitCSRLists(
        *_pairs_to_csr(geom.leaf_box_ids, l1_t, l1_s), case_pairs,
        *_pairs_to_csr(all_b, l2_t, l2_s),
        *_pairs_to_csr(geom.leaf_box_ids, l3_t, l3_s),
        *_pairs_to_csr(all_b, l4_t, l4_s),
    )


def _estimate_costs(
    geom: NativeTreeGeometry, is_bal: bool, span: int, occ: float,
    est_tot: int, n_rhs_hint: int, max_vram_bytes: int | None,
) -> tuple[dict[ResolvedTraversalMode, float], bool]:
    r_hint, dim = max(1, int(n_rhs_hint)), geom.dim
    n_b, n_l = max(1, geom.n_boxes), max(1, geom.n_leaves)
    _, max_ll = geom._leaf_level_bounds
    s1, l2s = 3**dim, (6**dim) - (3**dim)
    nl1, dg = len(list1_case_specs_for_dim(dim)), (9 if dim == 2 else 6)
    if not is_bal:
        c_m = cost_m = math.inf
    elif span == 0:
        c_m = (
            float(n_l * s1) * (0.35 if max_ll <= dg else 0.9)
            + float(n_b * l2s) * 0.25
        )
        cost_m = float(r_hint) * c_m
    else:
        hp = 1.0 if max_ll <= dg else 2.2
        sp = 1.0 + 3.5 * max(0.0, 0.55 - occ) * max(1, span)
        c_m = hp * sp * (float(n_l * nl1) * 0.65 + float(n_b * l2s) * 0.45)
        cost_m = float(r_hint) * c_m
    d_sc = (0.35 + 0.65 * occ) * (1.0 + 0.06 * float(span))
    c_d = d_sc * (float(n_l * s1) * 2.4 + float(n_b * l2s) * 0.85)
    cost_d = c_d + float(r_hint - 1) * (0.30 * c_d)
    vcap = (
        _EXPLICIT_CSR_SOFT_CAP_BYTES if max_vram_bytes is None
        else int(max_vram_bytes)
    )
    blocked = max_vram_bytes is not None and est_tot > int(max_vram_bytes)
    c_rhs = 0.06 * (float(n_l * s1) + float(n_b * l2s) * 0.25)
    cost_c = (
        2.6 * min(c_m if is_bal else c_d, c_d) + float(r_hint) * c_rhs
        if (n_b <= _EXPLICIT_CSR_MAX_BOXES and est_tot <= vcap) else math.inf
    )
    return {"implicit_morton": float(cost_m), "dual_tree": float(cost_d),
            "explicit_csr": float(cost_c)}, blocked


def build_traversal_plan(
    geom: NativeTreeGeometry, *, mode: TraversalMode = "auto",
    queue: Any | None = None, transform: str = "auto", n_rhs_hint: int = 1,
    max_vram_bytes: int | None = None, prefer_device_traversal: bool = False,
    device_backend: Any = "auto", device_tree: Any | None = None,
    cooperative_order: int | None = None, cooperative_theta: float | None = None,
) -> TraversalPlan:
    """Build a unified ``TraversalPlan`` selecting or honoring *mode*."""
    if mode not in _VALID_MODES:
        raise ValueError(f"unknown traversal mode={mode!r}")
    if device_tree is not None and (
        int(device_tree.dim) != geom.dim or int(device_tree.n_boxes) != geom.n_boxes
        or int(device_tree.n_levels) != geom.n_levels
        or not np.array_equal(device_tree.levels, geom.box_levels)
        or (geom.parent_box_ids is not None
            and not np.array_equal(device_tree.parents, geom.parent_box_ids))
    ):
        raise ValueError("Supplied device_tree does not match geom topology")
    mt = build_morton_hash_table(geom, queue=queue, transform=transform)
    is_bal, max_j = _check_balance_and_max_jump(geom, mt)
    min_ll, max_ll = geom._leaf_level_bounds
    span = max(0, int(max_ll) - int(min_ll))
    occ = 1.0
    if geom.n_levels > 2:
        counts = np.bincount(geom.box_levels, minlength=geom.n_levels)
        tot_w = w_occ = 0.0
        for lev in range(2, geom.n_levels):
            if (cnt := int(counts[lev])) > 0:
                w_occ += float(cnt) * min(
                    1.0, float(cnt) / float(1 << (geom.dim * lev))
                )
                tot_w += float(cnt)
        occ = float(w_occ / tot_w) if tot_w > 0.0 else 1.0
    est_l1 = 4 * (geom.n_leaves * (3**geom.dim) + geom.n_leaves + 1)
    est_l2 = 4 * (geom.n_boxes * ((6**geom.dim) - (3**geom.dim)) + geom.n_boxes + 1)
    est_tot, peak = est_l1 + est_l2, 12 * geom.n_leaves
    costs, blocked = _estimate_costs(
        geom, is_bal, span, occ, est_tot, n_rhs_hint, max_vram_bytes
    )
    if mode in ("colleague", "implicit_morton") and not is_bal:
        raise ValueError(
            f"mode={mode!r} requires a 2:1-balanced tree (max_level_jump={max_j})"
        )
    resolved: ResolvedTraversalMode
    if mode != "auto":
        resolved, reason = mode, f"explicitly requested {mode} mode"
    elif prefer_device_traversal:
        if is_bal:
            est_col = 4 * (3**geom.dim) * geom.n_boxes * (2 if queue else 1)
            if max_vram_bytes is not None and est_col > int(max_vram_bytes):
                resolved, reason = (
                    "implicit_morton", f"colleague ({est_col} B) > cap"
                )
            else:
                resolved, reason = "colleague", f"auto colleague[3^d] (span={span})"
        elif device_tree is not None:
            resolved, reason = "cooperative_dual_tree", f"auto coop (jump={max_j})"
        else:
            resolved, reason = "dual_tree", f"non-2:1 (jump={max_j}) -> dual_tree"
    else:
        resolved = min(
            ("implicit_morton", "dual_tree", "explicit_csr"), key=lambda m: costs[m]
        )
        reason = (
            f"max_vram_bytes exceeded -> {resolved}" if blocked
            else f"cost model selected {resolved} (span={span}, occ={occ:.3f})"
        )
    ecsr: ExplicitCSRLists | None = None
    col_tbl = coop_ev = None
    l1_b, l2_b, tot_b = est_l1, est_l2, est_tot
    if resolved == "explicit_csr":
        ecsr = _build_explicit_csr_from_plan(
            geom, mt, is_bal, queue=queue, transform=transform
        )
        l1_b = int(
            ecsr.list1_targets.nbytes
            + ecsr.list1_starts.nbytes
            + ecsr.list1_lists.nbytes
        )
        l2_b = int(
            ecsr.list2_targets.nbytes
            + ecsr.list2_starts.nbytes
            + ecsr.list2_lists.nbytes
        )
        tot_b = ecsr.nbytes
    elif resolved == "colleague":
        from volumential._runtime.device_traversal import build_colleague_table

        col_tbl = build_colleague_table(
            device_tree if device_tree is not None else geom,
            backend=device_backend, queue=queue, transform=transform,
        )
    elif resolved == "cooperative_dual_tree" and device_tree is not None:
        from volumential._runtime.device_traversal import DeviceCooperativeDualTree

        coop_ev = DeviceCooperativeDualTree(
            device_tree, order=cooperative_order, theta=cooperative_theta,
            backend=device_backend, queue=queue, transform=transform,
        )
    mode_est = tuple(
        (m, costs[m]) for m in ("implicit_morton", "dual_tree", "explicit_csr")
    )
    rep = TraversalMemoryReport(
        geom.n_boxes, geom.n_leaves, geom.dim, is_bal, max_j, resolved, reason,
        mt.nbytes, peak, l1_b, l2_b, tot_b,
        float(tot_b) / float(max(1, mt.nbytes + peak)),
        leaf_level_span=span, spatial_occupancy=occ, mode_cost_estimates=mode_est,
    )
    return TraversalPlan(
        geom, mode, resolved, mt, rep, explicit_csr=ecsr, queue=queue,
        transform=transform, colleague_table=col_tbl,
        cooperative_evaluator=coop_ev, device_tree=device_tree,
    )


def extract_subtree_halos(
    geom: NativeTreeGeometry, chunks: Iterable[Any], *,
    plan: TraversalPlan | None = None, ordering: Literal["morton", "raw"] = "morton",
    queue: Any | None = None, scopes: Iterable[str] | None = None,
    precomputed_pairs: dict[str, tuple[np.ndarray, np.ndarray]] | None = None,
) -> list[SubtreeHaloSpec]:
    """Compute thin List-1/2/3/4 surface halos for Morton-ordered subtree chunks."""
    active_plan = (
        plan if plan is not None
        else build_traversal_plan(geom, mode="auto", queue=queue)
    )
    return _extract_subtree_halos_for_plan(
        geom, chunks, active_plan, ordering=ordering, queue=queue,
        active_scopes=_validate_halo_options(ordering, scopes),
        precomputed_pairs=precomputed_pairs,
    )


__all__ = [
    "MAX_MORTON_LEVEL_2D", "MAX_MORTON_LEVEL_3D", "CaseInteractionPairs",
    "ExplicitCSRLists", "MortonHashTable", "NativeTreeGeometry",
    "ResolvedTraversalMode", "SubtreeHaloSpec", "TraversalMemoryReport",
    "TraversalMode", "TraversalPlan", "build_adaptive_tree_geometry",
    "build_morton_hash_table", "build_traversal_plan",
    "build_uniform_tree_geometry", "compact_case_pairs_kernel",
    "decode_morton_level_i64", "dtt_action_kernel", "dtt_expand_pairs_kernel",
    "dtt_gap_kernel", "encode_morton_level_i64", "extract_subtree_halos",
    "list1_case_specs_for_dim", "morton_encode_2d_kernel",
    "morton_encode_3d_kernel", "morton_encode_kernel",
    "morton_hash_lookup_kernel", "morton_hash_slot_kernel",
    "morton_list1_case_keys_2d_kernel", "morton_list1_case_keys_3d_kernel",
    "morton_list1_case_keys_kernel", "morton_list2_keys_2d_kernel",
    "morton_list2_keys_3d_kernel", "morton_list2_keys_kernel",
    "morton_superbox_leaf_range_i64",
]

for _n in __all__:
    if (_o := globals().get(_n)) is not None and getattr(
        _o, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o, contextlib
