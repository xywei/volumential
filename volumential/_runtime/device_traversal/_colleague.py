# SPDX-License-Identifier: MIT
"""Stage 2 Colleague[3^d] table and Stage 4 hybrid OOC dispatcher."""

from __future__ import annotations

import contextlib
import time
import weakref
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from volumential._runtime.device import to_device
from volumential._runtime.device_traversal._backend import (
    DeviceBackend,
    DeviceTraversalMode,
    ResolvedDeviceBackend,
    _colleague_list1_case_lut,
    _colleague_list2_lut,
    _colleague_list34_luts,
    _colleague_lut,
    resolve_device_backend,
)
from volumential._runtime.device_traversal._cooperative import (
    CooperativeEvalResult,
    DeviceCooperativeDualTree,
)
from volumential._runtime.device_traversal._schedules import _DeviceExec
from volumential._runtime.device_traversal._tree import DeviceTree, build_device_tree
from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.traversal import (
    CaseInteractionPairs,
    NativeTreeGeometry,
    list1_case_specs_for_dim,
)


_USE_TABLE_QUEUE: Any = object()


def _i32(arr: np.ndarray) -> np.ndarray:
    """Return a C-contiguous int32 view/copy of *arr*."""
    return np.ascontiguousarray(arr, dtype=np.int32)


def _empty_pairs() -> tuple[np.ndarray, np.ndarray]:
    """Return an empty ``(tboxes, sboxes)`` int32 pair."""
    e = np.empty(0, dtype=np.int32)
    return e, e


def _extract_tree_arrays(
    tree: DeviceTree | NativeTreeGeometry,
) -> tuple[
    int, int, int, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """Extract canonical hierarchy arrays from ``DeviceTree`` or geometry."""
    if isinstance(tree, DeviceTree):
        return (
            tree.dim, tree.n_boxes, tree.n_levels, tree.levels,
            tree.level_start_box_nrs, tree.parents, tree.children,
            tree.child_octant, tree.is_leaf_mask, tree.leaf_box_ids,
        )
    tree.ensure_hierarchy()
    assert tree.parent_box_ids is not None
    assert tree.child_box_ids is not None and tree.leaf_box_ids is not None
    coords = tree.box_coords
    child_oct = np.zeros(tree.n_boxes, dtype=np.int32)
    for ax in range(tree.dim):
        child_oct |= ((coords[:, ax] & 1).astype(np.int32)) << ax
    child_oct[tree.box_levels == 0] = 0
    children = np.zeros((1 << tree.dim, tree.n_boxes), dtype=np.int32)
    if (nr := np.flatnonzero(tree.box_levels > 0)).size > 0:
        children[child_oct[nr], tree.parent_box_ids[nr]] = nr.astype(np.int32)
    return (
        tree.dim, tree.n_boxes, tree.n_levels, tree.box_levels,
        tree.level_start_box_nrs, tree.parent_box_ids, children,
        child_oct, tree.is_leaf_mask, tree.leaf_box_ids,
    )


@dataclass
class ColleagueTable:
    """Direct ``colleague[3^d]`` neighbor table with zero hash probing."""

    dim: int
    n_boxes: int
    n_levels: int
    colleagues: np.ndarray
    box_levels: np.ndarray
    parents: np.ndarray
    children: np.ndarray
    child_octant: np.ndarray
    is_leaf_mask: np.ndarray
    leaf_box_ids: np.ndarray
    backend: ResolvedDeviceBackend
    build_seconds: float
    queue: Any | None = None
    transform: str = "auto"
    _dev_cache: weakref.WeakKeyDictionary[Any, dict[str, Any]] = field(
        default_factory=weakref.WeakKeyDictionary, init=False, repr=False
    )

    @property
    def nbytes(self) -> int:
        """Return total byte footprint of the ``colleagues`` table."""
        return int(self.colleagues.nbytes)

    @property
    def bytes_per_box(self) -> float:
        """Return exact byte footprint per box (``36`` in 2D, ``108`` in 3D)."""
        return float(self.colleagues.nbytes) / float(max(1, self.n_boxes))

    def _host_arrays(self) -> dict[str, Any]:
        """Return host array dictionary matching ``_device_bufs`` keys."""
        pcol_l2, coct_l2 = _colleague_list2_lut(self.dim)
        return {
            "colleagues": self.colleagues, "box_levels": self.box_levels,
            "parents": self.parents, "children": self.children,
            "child_octant": self.child_octant, "is_leaf": self.is_leaf_mask,
            "leaf_ids": self.leaf_box_ids, "pcol_l2": pcol_l2, "coct_l2": coct_l2,
        }

    def _device_bufs(self, queue: Any) -> dict[str, Any]:
        """Return cached OpenCL device buffers for zero-CSR colleague queries."""
        ctx = queue.context
        with contextlib.suppress(TypeError):
            if (cached := self._dev_cache.get(ctx)) is not None:
                return cached
        bufs = {k: to_device(queue, v) for k, v in self._host_arrays().items()}
        with contextlib.suppress(TypeError):
            self._dev_cache[ctx] = bufs
        return bufs

    def _resolve_query_backend(
        self, backend: DeviceBackend | None, queue: Any
    ) -> tuple[ResolvedDeviceBackend, Any | None]:
        """Resolve ``(backend, queue)``, preserving explicit ``queue=None``."""
        if queue is _USE_TABLE_QUEUE:
            aq, req = self.queue, self.backend if backend is None else backend
        elif queue is None:
            aq = None
            fb: DeviceBackend = "loopty-c" if native_c_available() else "numpy"
            req = (
                backend if backend is not None
                else (fb if self.backend == "opencl" else self.backend)
            )
        else:
            aq, req = queue, "opencl" if backend is None else backend
        return resolve_device_backend(req, queue=aq), aq

    def _is_uniform_leaves(self) -> bool:
        """Return True if all leaf boxes reside on a single tree level."""
        if self.leaf_box_ids.size == 0:
            return False
        ll = self.box_levels[self.leaf_box_ids]
        return int(ll.min()) == int(ll.max())

    def _all_or(self, box_ids: np.ndarray | None) -> np.ndarray:
        """Return all box IDs if *box_ids* is None, else contiguous int32."""
        return (
            np.arange(self.n_boxes, dtype=np.int32)
            if box_ids is None
            else _i32(box_ids)
        )

    def query_list1_case(
        self, case_id: int, leaf_ids: np.ndarray | None = None, *,
        backend: DeviceBackend | None = None, queue: Any = _USE_TABLE_QUEUE,
    ) -> CaseInteractionPairs:
        """Return dense contiguous ``(tbox, sbox)`` pairs for one 2:1 List-1 case."""
        specs = list1_case_specs_for_dim(self.dim)
        if not (0 <= case_id < len(specs)):
            raise IndexError(f"case_id={case_id} out of range [0, {len(specs)})")
        dlev, offset = specs[case_id]
        l_ids = self.leaf_box_ids if leaf_ids is None else _i32(leaf_ids)
        if (n_l := int(l_ids.shape[0])) == 0:
            return CaseInteractionPairs(case_id, dlev, offset, *_empty_pairs())

        _, same_arr, coarser_arr, finer_arr = _colleague_list1_case_lut(self.dim)
        same_slot, coarser_row = int(same_arr[case_id]), _i32(coarser_arr[case_id])
        fine_col, fine_oct = int(finer_arr[case_id, 0]), int(finer_arr[case_id, 1])

        eff_b, aq = self._resolve_query_backend(backend, queue)
        if eff_b in ("opencl", "loopty-c"):
            ex = _DeviceExec(eff_b, queue=aq, transform=self.transform)
            arrs = self._device_bufs(aq) if ex.is_opencl else self._host_arrays()
            lid_d = arrs["leaf_ids"] if leaf_ids is None else ex.to_dev(l_ids)
            out_d = ex.empty(n_l, np.int32)
            ex.run(
                "colleague_l1_case", n_items=n_l, leaf_ids=lid_d,
                box_levels=arrs["box_levels"], parents=arrs["parents"],
                child_octant=arrs["child_octant"], children=arrs["children"],
                is_leaf=arrs["is_leaf"], colleagues=arrs["colleagues"],
                coarser_slot_by_oct=ex.to_dev(coarser_row), out_hit_sbox=out_d,
                case_dlev=dlev, same_slot=same_slot,
                fine_col_slot=fine_col, fine_child_oct=fine_oct,
            )
            hits = ex.to_host(out_d, np.int32)
        else:
            hits, cand = np.full(n_l, -1, np.int32), np.full(n_l, -1, np.int32)
            if dlev == 0:
                cand = self.colleagues[l_ids, same_slot]
            elif dlev == -1:
                ps = coarser_row[self.child_octant[l_ids]]
                if np.any(ok1 := (self.box_levels[l_ids] >= 1) & (ps >= 0)):
                    cand[ok1] = self.colleagues[self.parents[l_ids[ok1]], ps[ok1]]
            elif np.any(ok1 := (c := self.colleagues[l_ids, fine_col]) >= 0):
                ch = self.children[fine_oct, c[ok1]]
                cand[ok1] = np.where(ch > 0, ch, -1)
            if np.any(ok := cand >= 0):
                oi = np.flatnonzero(ok)
                lf = self.is_leaf_mask[cand[oi]] == 1
                hits[oi[lf]] = cand[oi[lf]]

        if not np.any(valid := hits >= 0):
            return CaseInteractionPairs(case_id, dlev, offset, *_empty_pairs())
        return CaseInteractionPairs(
            case_id, dlev, offset, _i32(l_ids[valid]), _i32(hits[valid])
        )

    def iter_list1_cases(
        self, *, skip_empty: bool = False, leaf_ids: np.ndarray | None = None,
        backend: DeviceBackend | None = None, queue: Any = _USE_TABLE_QUEUE,
    ) -> Iterator[CaseInteractionPairs]:
        """Yield zero-CSR List-1 ``CaseInteractionPairs`` from ``colleagues``."""
        uniform, empty = self._is_uniform_leaves(), _empty_pairs()
        for cid, (dlev, offset) in enumerate(list1_case_specs_for_dim(self.dim)):
            if uniform and dlev != 0:
                if not skip_empty:
                    yield CaseInteractionPairs(cid, dlev, offset, *empty)
                continue
            cp = self.query_list1_case(
                cid, leaf_ids=leaf_ids, backend=backend, queue=queue
            )
            if not (skip_empty and cp.n_pairs == 0):
                yield cp

    def query_list1_pairs(
        self, *, leaf_ids: np.ndarray | None = None,
        backend: DeviceBackend | None = None, queue: Any = _USE_TABLE_QUEUE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all 2:1 List-1 near-field pairs directly from ``colleagues``."""
        l_ids = self.leaf_box_ids if leaf_ids is None else _i32(leaf_ids)
        if l_ids.size == 0:
            return _empty_pairs()
        if self._is_uniform_leaves():
            cols = self.colleagues[l_ids]
            ri, ci = np.nonzero(cols >= 0)
            return _i32(l_ids[ri]), _i32(cols[ri, ci])
        parts = list(
            self.iter_list1_cases(
                skip_empty=True, leaf_ids=l_ids, backend=backend, queue=queue
            )
        )
        if not parts:
            return _empty_pairs()
        return (
            np.concatenate([p.target_boxes for p in parts]),
            np.concatenate([p.source_boxes for p in parts]),
        )

    def query_list2_table(
        self, query_boxes: np.ndarray | None = None, *,
        backend: DeviceBackend | None = None, queue: Any = _USE_TABLE_QUEUE,
    ) -> np.ndarray:
        """Return dense ``(n_query, 6^d - 3^d)`` List-2 box IDs (``-1`` absent)."""
        qb = self._all_or(query_boxes)
        n_q, n_slots = int(qb.shape[0]), (6**self.dim) - (3**self.dim)
        if n_q == 0:
            return np.empty((0, n_slots), dtype=np.int32)
        eff_b, aq = self._resolve_query_backend(backend, queue)
        if eff_b in ("opencl", "loopty-c"):
            ex = _DeviceExec(eff_b, queue=aq, transform=self.transform)
            arrs = self._device_bufs(aq) if ex.is_opencl else self._host_arrays()
            out_d = ex.empty((n_q, n_slots), np.int32)
            ex.run(
                "colleague_l2", n_items=n_q, query_boxes=ex.to_dev(qb),
                box_levels=arrs["box_levels"], parents=arrs["parents"],
                child_octant=arrs["child_octant"], children=arrs["children"],
                colleagues=arrs["colleagues"], pcol_lut=arrs["pcol_l2"],
                coct_lut=arrs["coct_l2"], out_sboxes=out_d,
            )
            return ex.to_host(out_d, np.int32)
        pcol_l2, coct_l2 = _colleague_list2_lut(self.dim)
        out = np.full((n_q, n_slots), -1, dtype=np.int32)
        if np.any(active := self.box_levels[qb] >= 1):
            ia = np.flatnonzero(active)
            ba, oa = qb[ia], self.child_octant[qb[ia]]
            pnbr = self.colleagues[self.parents[ba][:, None], pcol_l2[oa]]
            rr, cc = np.nonzero(pnbr >= 0)
            if rr.size > 0:
                ch = self.children[coct_l2[oa][rr, cc], pnbr[rr, cc]]
                out[ia[rr], cc] = np.where(ch > 0, ch, -1)
        return out

    def query_list2_pairs(
        self, query_boxes: np.ndarray | None = None, *,
        backend: DeviceBackend | None = None, queue: Any = _USE_TABLE_QUEUE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all same-level List-2 cousin pairs directly from ``colleagues``."""
        qb = self._all_or(query_boxes)
        tbl = self.query_list2_table(qb, backend=backend, queue=queue)
        qi, si = np.nonzero(tbl >= 0)
        return _empty_pairs() if qi.size == 0 else (_i32(qb[qi]), _i32(tbl[qi, si]))

    def query_list3_pairs(
        self, leaf_ids: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all 2:1 List-3 pairs (leaf target, finer well-separated source)."""
        l_ids = self.leaf_box_ids if leaf_ids is None else _i32(leaf_ids)
        if l_ids.size == 0:
            return _empty_pairs()
        l3_cols, l3_octs, _ = _colleague_list34_luts(self.dim)
        nbrs = self.colleagues[l_ids[:, None], l3_cols[None, :]]
        ri, ci = np.nonzero(nbrs >= 0)
        if ri.size == 0:
            return _empty_pairs()
        ch = self.children[l3_octs[ci], nbrs[ri, ci]]
        if not np.any(valid := ch > 0):
            return _empty_pairs()
        return _i32(l_ids[ri[valid]]), _i32(ch[valid])

    def query_list4_pairs(
        self, query_boxes: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all 2:1 List-4 pairs (finer target, coarser separated leaf)."""
        qb = self._all_or(query_boxes)
        if not np.any(active := self.box_levels[qb] >= 1):
            return _empty_pairs()
        ba = qb[active]
        _, _, l4_mask = _colleague_list34_luts(self.dim)
        pnbr = self.colleagues[self.parents[ba]]
        ri, ci = np.nonzero((l4_mask[self.child_octant[ba]] == 1) & (pnbr >= 0))
        if ri.size == 0:
            return _empty_pairs()
        src = pnbr[ri, ci]
        if not np.any(lf := self.is_leaf_mask[src] == 1):
            return _empty_pairs()
        return _i32(ba[ri[lf]]), _i32(src[lf])


def build_colleague_table(
    tree: DeviceTree | NativeTreeGeometry, *, backend: DeviceBackend = "auto",
    queue: Any | None = None, transform: str = "auto",
) -> ColleagueTable:
    """Build direct ``colleague[3^d]`` table in one top-down level-by-level pass."""
    (
        dim, n_boxes, n_levels, box_levels, level_starts,
        parents, children, child_octant, is_leaf_mask, leaf_box_ids,
    ) = _extract_tree_arrays(tree)
    n_col = 3**dim
    pcol_lut, coct_lut = _colleague_lut(dim)
    resolved = resolve_device_backend(backend, queue=queue)

    t0 = time.perf_counter()
    col_init = np.full((n_boxes, n_col), -1, dtype=np.int32)
    col_init[0, n_col // 2] = 0
    if resolved in ("opencl", "loopty-c"):
        ex = _DeviceExec(resolved, queue=queue, transform=transform)
        col_d, p_d = ex.to_dev(col_init), ex.to_dev(parents)
        co_d, ch_d = ex.to_dev(child_octant), ex.to_dev(children)
        pl_d, cl_d = ex.to_dev(pcol_lut), ex.to_dev(coct_lut)
        for lev in range(1, n_levels):
            b0, b1 = int(level_starts[lev]), int(level_starts[lev + 1])
            if b1 > b0:
                col_out = ex.empty((b1 - b0, n_col), np.int32)
                ex.run(
                    "colleague_level", n_items=b1 - b0,
                    level_boxes=ex.to_dev(np.arange(b0, b1, dtype=np.int32)),
                    parents=p_d, child_octant=co_d, children=ch_d,
                    parent_col_lut=pl_d, child_oct_lut=cl_d,
                    colleagues_in=col_d, colleagues_out=col_out,
                )
                col_d[b0:b1] = col_out
        ex.finish()
        colleagues = ex.to_host(col_d, np.int32)
    else:
        colleagues = col_init
        for lev in range(1, n_levels):
            b0, b1 = int(level_starts[lev]), int(level_starts[lev + 1])
            if b1 > b0:
                bids = np.arange(b0, b1, dtype=np.int32)
                octs = child_octant[bids]
                p_nbrs = colleagues[parents[bids][:, None], pcol_lut[octs]]
                out_lev = np.full((b1 - b0, n_col), -1, dtype=np.int32)
                rr, cc = np.nonzero(p_nbrs >= 0)
                if rr.size > 0:
                    ch = children[coct_lut[octs][rr, cc], p_nbrs[rr, cc]]
                    out_lev[rr, cc] = np.where(ch > 0, ch, -1)
                colleagues[b0:b1] = out_lev

    return ColleagueTable(
        dim, n_boxes, n_levels, colleagues, box_levels, parents, children,
        child_octant, is_leaf_mask, leaf_box_ids, resolved, time.perf_counter() - t0,
        queue=queue, transform=transform,
    )


@dataclass(frozen=True)
class BrickLocalTraversal:
    """Brick-local device traversal view compatible with Wave-15 OOC streaming."""

    brick_index: int
    owned_boxes: np.ndarray
    owned_leaves: np.ndarray
    list1_halo_boxes: np.ndarray
    list2_halo_boxes: np.ndarray
    resolved_mode: str
    colleague_table: ColleagueTable | None = None
    cooperative_evaluator: DeviceCooperativeDualTree | None = None

    def query_list1_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Return List-1 pairs targeting ``owned_leaves`` of this brick."""
        if self.colleague_table is None:
            raise RuntimeError("BrickLocalTraversal requires colleague mode")
        return self.colleague_table.query_list1_pairs(leaf_ids=self.owned_leaves)

    def query_list2_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Return List-2 pairs targeting ``owned_boxes`` of this brick."""
        if self.colleague_table is None:
            raise RuntimeError("BrickLocalTraversal requires colleague mode")
        return self.colleague_table.query_list2_pairs(query_boxes=self.owned_boxes)

    def evaluate_cooperative(self, charges: np.ndarray) -> CooperativeEvalResult:
        """Execute Stage-3 cooperative fused walk restricted to this brick."""
        if self.cooperative_evaluator is None:
            raise RuntimeError(
                "BrickLocalTraversal lacks a DeviceCooperativeDualTree evaluator"
            )
        return self.cooperative_evaluator.evaluate(
            charges, target_box_ids=self.owned_leaves
        )


def build_device_traversal_plan(
    points_or_tree: np.ndarray | DeviceTree | NativeTreeGeometry,
    *, dim: int | None = None, max_particles_per_leaf: int = 16,
    traversal_mode: DeviceTraversalMode = "auto", backend: DeviceBackend = "auto",
    queue: Any | None = None, transform: str = "auto", order: int | None = None,
    theta: float | None = None, n_rhs_hint: int = 1,
    max_vram_bytes: int | None = None,
) -> Any:
    """Build a unified Stage-4 device-resident :class:`TraversalPlan`."""
    from volumential._runtime.traversal import build_traversal_plan

    dev_tree: DeviceTree | None = None
    if isinstance(points_or_tree, DeviceTree):
        dev_tree, geom = points_or_tree, points_or_tree.to_native_tree_geometry()
    elif isinstance(points_or_tree, NativeTreeGeometry):
        geom = points_or_tree
    else:
        dev_tree = build_device_tree(
            points_or_tree, dim=dim, max_particles_per_leaf=max_particles_per_leaf,
            backend=backend, queue=queue, transform=transform,
        )
        geom = dev_tree.to_native_tree_geometry()

    return build_traversal_plan(
        geom, mode=traversal_mode, queue=queue, transform=transform,
        n_rhs_hint=n_rhs_hint, max_vram_bytes=max_vram_bytes,
        prefer_device_traversal=True, device_backend=backend, device_tree=dev_tree,
        cooperative_order=order, cooperative_theta=theta,
    )


def extract_brick_local_traversal(
    plan: Any, brick_box_ids: np.ndarray, *, brick_index: int = 0
) -> BrickLocalTraversal:
    """Create a Wave-15 OOC-compatible :class:`BrickLocalTraversal` for one brick."""
    geom = plan.geometry
    owned = np.unique(_i32(brick_box_ids))
    owned_leaves = _i32(owned[geom.is_leaf_mask[owned] == 1])
    omask = np.zeros(geom.n_boxes, dtype=bool)
    omask[owned] = True
    col_tbl = getattr(plan, "colleague_table", None)
    coop_ev = getattr(plan, "cooperative_evaluator", None)
    e = np.empty(0, dtype=np.int32)

    def _ext(arr: np.ndarray) -> np.ndarray:
        ext = arr[~omask[arr]] if arr.size > 0 else e
        return np.unique(ext).astype(np.int32, copy=False) if ext.size > 0 else e

    if col_tbl is not None:
        _, s1 = col_tbl.query_list1_pairs(leaf_ids=owned_leaves)
        _, s2 = col_tbl.query_list2_pairs(query_boxes=owned)
    else:
        l1_t, l1_s = plan.query_list1_pairs()
        l2_t, l2_s = plan.query_list2_pairs()
        s1 = l1_s[omask[l1_t]] if l1_t.size > 0 else e
        s2 = l2_s[omask[l2_t]] if l2_t.size > 0 else e
    return BrickLocalTraversal(
        int(brick_index), owned, owned_leaves, _ext(s1), _ext(s2),
        str(plan.resolved_mode), col_tbl, coop_ev,
    )
