# SPDX-License-Identifier: MIT
"""Stage 2 top-down Colleague[3^d] table and interaction-list queries."""

from __future__ import annotations

import contextlib
import time
import weakref
from collections.abc import Iterator
from dataclasses import (
    dataclass,
    field,
)
from typing import Any

import numpy as np

from volumential._runtime.device import (
    to_device,
    to_host,
)
from volumential._runtime.device_traversal._backend import (
    DeviceBackend,
    ResolvedDeviceBackend,
    _colleague_list1_case_lut,
    _colleague_list2_lut,
    _colleague_list34_luts,
    _colleague_lut,
    resolve_device_backend,
)
from volumential._runtime.device_traversal._schedules import (
    _colleague_l1_case_c,
    _colleague_l1_case_ocl,
    _colleague_l2_c,
    _colleague_l2_ocl,
    _colleague_level_c,
    _colleague_level_ocl,
    _launch_ocl_schedule,
)
from volumential._runtime.device_traversal._tree import DeviceTree
from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.schedule import select_1d_schedule
from volumential._runtime.traversal import (
    CaseInteractionPairs,
    NativeTreeGeometry,
    list1_case_specs_for_dim,
)


def _extract_tree_arrays(
    tree: DeviceTree | NativeTreeGeometry,
) -> tuple[
    int,
    int,
    int,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Extract canonical hierarchy arrays from ``DeviceTree`` or geometry."""
    if isinstance(tree, DeviceTree):
        return (
            tree.dim,
            tree.n_boxes,
            tree.n_levels,
            tree.levels,
            tree.level_start_box_nrs,
            tree.parents,
            tree.children,
            tree.child_octant,
            tree.is_leaf_mask,
            tree.leaf_box_ids,
        )
    tree.ensure_hierarchy()
    assert tree.parent_box_ids is not None
    assert tree.child_box_ids is not None
    assert tree.leaf_box_ids is not None
    coords = tree.box_coords
    child_oct = np.zeros(tree.n_boxes, dtype=np.int32)
    for ax in range(tree.dim):
        child_oct |= ((coords[:, ax] & 1).astype(np.int32)) << ax
    child_oct[tree.box_levels == 0] = 0
    # Canonicalize child slots to bit ``a`` = axis ``a`` parity so external
    # trees (e.g. boxtree.Tree) match _colleague_lut bit-for-bit.
    children = np.zeros((1 << tree.dim, tree.n_boxes), dtype=np.int32)
    nr = np.flatnonzero(tree.box_levels > 0)
    if nr.size > 0:
        children[child_oct[nr], tree.parent_box_ids[nr]] = nr.astype(
            np.int32, copy=False
        )
    return (
        tree.dim,
        tree.n_boxes,
        tree.n_levels,
        tree.box_levels,
        tree.level_start_box_nrs,
        tree.parent_box_ids,
        children,
        child_oct,
        tree.is_leaf_mask,
        tree.leaf_box_ids,
    )

_USE_TABLE_QUEUE: Any = object()

@dataclass
class ColleagueTable:
    """Direct ``colleague[3^d]`` neighbor table with zero hash probing.

    Stores ``colleagues[box, 0..3^d-1]`` as ``int32`` (``36 B/box`` in 2D,
    ``108 B/box`` in 3D, ``-1`` for absent colleagues) and exposes direct
    zero-CSR List-1, List-2, List-3, and List-4 query methods.
    """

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

    def _device_bufs(self, queue: Any) -> dict[str, Any]:
        """Return cached OpenCL device buffers for zero-CSR colleague queries."""
        ctx = queue.context
        try:
            cached = self._dev_cache.get(ctx)
        except TypeError:
            cached = None
        if cached is not None:
            return cached
        pcol_l2, coct_l2 = _colleague_list2_lut(self.dim)
        bufs: dict[str, Any] = {
            "colleagues": to_device(queue, self.colleagues),
            "box_levels": to_device(queue, self.box_levels),
            "parents": to_device(queue, self.parents),
            "children": to_device(queue, self.children),
            "child_octant": to_device(queue, self.child_octant),
            "is_leaf": to_device(queue, self.is_leaf_mask),
            "leaf_ids": to_device(queue, self.leaf_box_ids),
            "pcol_l2": to_device(queue, pcol_l2),
            "coct_l2": to_device(queue, coct_l2),
        }
        with contextlib.suppress(TypeError):
            self._dev_cache[ctx] = bufs
        return bufs

    def _resolve_query_backend(
        self,
        backend: DeviceBackend | None,
        queue: Any,
    ) -> tuple[ResolvedDeviceBackend, Any | None]:
        """Resolve ``(backend, queue)``, preserving explicit ``queue=None``."""
        if queue is _USE_TABLE_QUEUE:
            active_q = self.queue
            req_backend: DeviceBackend = (
                self.backend if backend is None else backend
            )
        elif queue is None:
            active_q = None
            if backend is not None:
                req_backend = backend
            elif self.backend == "opencl":
                req_backend = "loopty-c" if native_c_available() else "numpy"
            else:
                req_backend = self.backend
        else:
            active_q = queue
            req_backend = "opencl" if backend is None else backend
        return resolve_device_backend(req_backend, queue=active_q), active_q

    def query_list1_case(
        self,
        case_id: int,
        leaf_ids: np.ndarray | None = None,
        *,
        backend: DeviceBackend | None = None,
        queue: Any = _USE_TABLE_QUEUE,
    ) -> CaseInteractionPairs:
        """Return dense contiguous ``(tbox, sbox)`` pairs for one 2:1 List-1 case."""
        specs = list1_case_specs_for_dim(self.dim)
        if not (0 <= case_id < len(specs)):
            raise IndexError(
                f"case_id={case_id} out of range [0, {len(specs)})"
            )
        dlev, offset = specs[case_id]
        l_ids = (
            self.leaf_box_ids
            if leaf_ids is None
            else np.ascontiguousarray(leaf_ids, dtype=np.int32)
        )
        n_l = int(l_ids.shape[0])
        if n_l == 0:
            empty = np.empty(0, dtype=np.int32)
            return CaseInteractionPairs(case_id, dlev, offset, empty, empty)

        _, same_slot_arr, coarser_arr, finer_arr = _colleague_list1_case_lut(
            self.dim
        )
        same_slot = int(same_slot_arr[case_id])
        coarser_row = np.ascontiguousarray(coarser_arr[case_id], dtype=np.int32)
        fine_col = int(finer_arr[case_id, 0])
        fine_oct = int(finer_arr[case_id, 1])

        eff_backend, active_q = self._resolve_query_backend(backend, queue)

        if eff_backend == "opencl":
            import pyopencl.array as cla

            assert active_q is not None
            bufs = self._device_bufs(active_q)
            l_dev = (
                bufs["leaf_ids"]
                if leaf_ids is None
                else to_device(active_q, l_ids)
            )
            out_dev = cla.empty(active_q, (n_l,), dtype=np.int32)
            _launch_ocl_schedule(
                select_1d_schedule(
                    _colleague_l1_case_ocl, active_q, self.transform
                ),
                active_q,
                n_items=n_l,
                leaf_ids=l_dev,
                box_levels=bufs["box_levels"],
                parents=bufs["parents"],
                child_octant=bufs["child_octant"],
                children=bufs["children"],
                is_leaf=bufs["is_leaf"],
                colleagues=bufs["colleagues"],
                coarser_slot_by_oct=to_device(active_q, coarser_row),
                out_hit_sbox=out_dev,
                case_dlev=dlev,
                same_slot=same_slot,
                fine_col_slot=fine_col,
                fine_child_oct=fine_oct,
            )
            hits = to_host(active_q, out_dev).astype(np.int32, copy=False)
        elif eff_backend == "loopty-c":
            hits = np.empty(n_l, dtype=np.int32)
            _colleague_l1_case_c()(
                leaf_ids=l_ids,
                box_levels=self.box_levels,
                parents=self.parents,
                child_octant=self.child_octant,
                children=self.children,
                is_leaf=self.is_leaf_mask,
                colleagues=self.colleagues,
                coarser_slot_by_oct=coarser_row,
                out_hit_sbox=hits,
                case_dlev=dlev,
                same_slot=same_slot,
                fine_col_slot=fine_col,
                fine_child_oct=fine_oct,
            )
        else:
            hits = np.full(n_l, -1, dtype=np.int32)
            if dlev == 0:
                c = self.colleagues[l_ids, same_slot]
                ok = c >= 0
                if np.any(ok):
                    ok_idx = np.flatnonzero(ok)
                    c_ok = c[ok_idx]
                    lf = self.is_leaf_mask[c_ok] == 1
                    hits[ok_idx[lf]] = c_ok[lf]
            elif dlev == -1:
                ps = coarser_row[self.child_octant[l_ids]]
                ok = (self.box_levels[l_ids] >= 1) & (ps >= 0)
                if np.any(ok):
                    ok_idx = np.flatnonzero(ok)
                    q_box = self.colleagues[
                        self.parents[l_ids[ok_idx]], ps[ok_idx]
                    ]
                    q_ok = q_box >= 0
                    if np.any(q_ok):
                        idx2 = ok_idx[q_ok]
                        qb2 = q_box[q_ok]
                        lf = self.is_leaf_mask[qb2] == 1
                        hits[idx2[lf]] = qb2[lf]
            else:
                c = self.colleagues[l_ids, fine_col]
                ok = c >= 0
                if np.any(ok):
                    ok_idx = np.flatnonzero(ok)
                    ch = self.children[fine_oct, c[ok_idx]]
                    c_ok = ch > 0
                    if np.any(c_ok):
                        idx2 = ok_idx[c_ok]
                        ch2 = ch[c_ok]
                        lf = self.is_leaf_mask[ch2] == 1
                        hits[idx2[lf]] = ch2[lf]

        valid = hits >= 0
        if not np.any(valid):
            empty = np.empty(0, dtype=np.int32)
            return CaseInteractionPairs(case_id, dlev, offset, empty, empty)
        return CaseInteractionPairs(
            case_id=case_id,
            dlev=dlev,
            offset=offset,
            target_boxes=np.ascontiguousarray(l_ids[valid], dtype=np.int32),
            source_boxes=np.ascontiguousarray(hits[valid], dtype=np.int32),
        )

    def iter_list1_cases(
        self,
        *,
        skip_empty: bool = False,
        leaf_ids: np.ndarray | None = None,
        backend: DeviceBackend | None = None,
        queue: Any = _USE_TABLE_QUEUE,
    ) -> Iterator[CaseInteractionPairs]:
        """Yield zero-CSR List-1 ``CaseInteractionPairs`` from ``colleagues``."""
        specs = list1_case_specs_for_dim(self.dim)
        uniform_leaves = (
            self.leaf_box_ids.size > 0
            and int(self.box_levels[self.leaf_box_ids].min())
            == int(self.box_levels[self.leaf_box_ids].max())
        )
        for cid, (dlev, offset) in enumerate(specs):
            if uniform_leaves and dlev != 0:
                if skip_empty:
                    continue
                empty = np.empty(0, dtype=np.int32)
                yield CaseInteractionPairs(
                    case_id=cid,
                    dlev=dlev,
                    offset=offset,
                    target_boxes=empty,
                    source_boxes=empty,
                )
                continue
            cp = self.query_list1_case(
                cid, leaf_ids=leaf_ids, backend=backend, queue=queue
            )
            if skip_empty and cp.n_pairs == 0:
                continue
            yield cp

    def query_list1_pairs(
        self,
        *,
        leaf_ids: np.ndarray | None = None,
        backend: DeviceBackend | None = None,
        queue: Any = _USE_TABLE_QUEUE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all 2:1 List-1 near-field pairs directly from ``colleagues``."""
        l_ids = (
            self.leaf_box_ids
            if leaf_ids is None
            else np.ascontiguousarray(leaf_ids, dtype=np.int32)
        )
        if l_ids.size == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        # Fast path for uniform trees: every non-negative colleague is a leaf.
        if (
            self.leaf_box_ids.size > 0
            and int(self.box_levels[self.leaf_box_ids].min())
            == int(self.box_levels[self.leaf_box_ids].max())
        ):
            cols = self.colleagues[l_ids]
            valid = cols >= 0
            ri, ci = np.nonzero(valid)
            return (
                np.ascontiguousarray(l_ids[ri], dtype=np.int32),
                np.ascontiguousarray(cols[ri, ci], dtype=np.int32),
            )
        ts: list[np.ndarray] = []
        ss: list[np.ndarray] = []
        for cp in self.iter_list1_cases(
            skip_empty=True, leaf_ids=l_ids, backend=backend, queue=queue
        ):
            ts.append(cp.target_boxes)
            ss.append(cp.source_boxes)
        if not ts:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        return np.concatenate(ts), np.concatenate(ss)

    def query_list2_table(
        self,
        query_boxes: np.ndarray | None = None,
        *,
        backend: DeviceBackend | None = None,
        queue: Any = _USE_TABLE_QUEUE,
    ) -> np.ndarray:
        """Return dense ``(n_query, 6^d - 3^d)`` List-2 box IDs (``-1`` absent)."""
        qb = (
            np.arange(self.n_boxes, dtype=np.int32)
            if query_boxes is None
            else np.ascontiguousarray(query_boxes, dtype=np.int32)
        )
        n_q = int(qb.shape[0])
        n_slots = (6**self.dim) - (3**self.dim)
        if n_q == 0:
            return np.empty((0, n_slots), dtype=np.int32)
        pcol_l2, coct_l2 = _colleague_list2_lut(self.dim)
        eff_backend, active_q = self._resolve_query_backend(backend, queue)
        if eff_backend == "opencl":
            import pyopencl.array as cla

            assert active_q is not None
            bufs = self._device_bufs(active_q)
            out_dev = cla.empty(active_q, (n_q, n_slots), dtype=np.int32)
            _launch_ocl_schedule(
                select_1d_schedule(_colleague_l2_ocl, active_q, self.transform),
                active_q,
                n_items=n_q,
                query_boxes=to_device(active_q, qb),
                box_levels=bufs["box_levels"],
                parents=bufs["parents"],
                child_octant=bufs["child_octant"],
                children=bufs["children"],
                colleagues=bufs["colleagues"],
                pcol_lut=bufs["pcol_l2"],
                coct_lut=bufs["coct_l2"],
                out_sboxes=out_dev,
            )
            return to_host(active_q, out_dev).astype(np.int32, copy=False)
        if eff_backend == "loopty-c":
            out = np.empty((n_q, n_slots), dtype=np.int32)
            _colleague_l2_c()(
                query_boxes=qb,
                box_levels=self.box_levels,
                parents=self.parents,
                child_octant=self.child_octant,
                children=self.children,
                colleagues=self.colleagues,
                pcol_lut=pcol_l2,
                coct_lut=coct_l2,
                out_sboxes=out,
            )
            return out
        out = np.full((n_q, n_slots), -1, dtype=np.int32)
        active = self.box_levels[qb] >= 1
        if not np.any(active):
            return out
        idx_a = np.flatnonzero(active)
        ba = qb[idx_a]
        pa = self.parents[ba]
        oa = self.child_octant[ba]
        pslots = pcol_l2[oa]
        cocts = coct_l2[oa]
        pnbr = self.colleagues[pa[:, None], pslots]
        ok = pnbr >= 0
        if np.any(ok):
            rr, cc = np.nonzero(ok)
            ch = self.children[cocts[rr, cc], pnbr[rr, cc]]
            out[idx_a[rr], cc] = np.where(ch > 0, ch, -1)
        return out

    def query_list2_pairs(
        self,
        query_boxes: np.ndarray | None = None,
        *,
        backend: DeviceBackend | None = None,
        queue: Any = _USE_TABLE_QUEUE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all same-level List-2 cousin pairs directly from ``colleagues``."""
        qb = (
            np.arange(self.n_boxes, dtype=np.int32)
            if query_boxes is None
            else np.ascontiguousarray(query_boxes, dtype=np.int32)
        )
        tbl = self.query_list2_table(qb, backend=backend, queue=queue)
        qi, si = np.nonzero(tbl >= 0)
        if qi.size == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        return (
            np.ascontiguousarray(qb[qi], dtype=np.int32),
            np.ascontiguousarray(tbl[qi, si], dtype=np.int32),
        )

    def query_list3_pairs(
        self,
        leaf_ids: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all 2:1 List-3 pairs (leaf target, finer well-separated source)."""
        l_ids = (
            self.leaf_box_ids
            if leaf_ids is None
            else np.ascontiguousarray(leaf_ids, dtype=np.int32)
        )
        if l_ids.size == 0:
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        l3_cols, l3_octs, _ = _colleague_list34_luts(self.dim)
        nbrs = self.colleagues[l_ids[:, None], l3_cols[None, :]]
        ok = nbrs >= 0
        if not np.any(ok):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        ri, ci = np.nonzero(ok)
        ch = self.children[l3_octs[ci], nbrs[ri, ci]]
        valid = ch > 0
        if not np.any(valid):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        return (
            np.ascontiguousarray(l_ids[ri[valid]], dtype=np.int32),
            np.ascontiguousarray(ch[valid], dtype=np.int32),
        )

    def query_list4_pairs(
        self,
        query_boxes: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all 2:1 List-4 pairs (finer target, coarser separated leaf)."""
        qb = (
            np.arange(self.n_boxes, dtype=np.int32)
            if query_boxes is None
            else np.ascontiguousarray(query_boxes, dtype=np.int32)
        )
        active = self.box_levels[qb] >= 1
        if not np.any(active):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        ba = qb[active]
        _, _, l4_mask = _colleague_list34_luts(self.dim)
        mask = l4_mask[self.child_octant[ba]] == 1
        pnbr = self.colleagues[self.parents[ba]]
        ok = mask & (pnbr >= 0)
        if not np.any(ok):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        ri, ci = np.nonzero(ok)
        src = pnbr[ri, ci]
        lf = self.is_leaf_mask[src] == 1
        if not np.any(lf):
            empty = np.empty(0, dtype=np.int32)
            return empty, empty
        return (
            np.ascontiguousarray(ba[ri[lf]], dtype=np.int32),
            np.ascontiguousarray(src[lf], dtype=np.int32),
        )

def build_colleague_table(
    tree: DeviceTree | NativeTreeGeometry,
    *,
    backend: DeviceBackend = "auto",
    queue: Any | None = None,
    transform: str = "auto",
) -> ColleagueTable:
    """Build direct ``colleague[3^d]`` table in one top-down level-by-level pass.

    Executes :func:`colleague_build_level_kernel` top-down for ``lev = 1 .. L-1``
    on Native-C AVX-512 OpenMP or OpenCL GPU/CPU with zero hash probing and
    ``36 B/box`` (2D) / ``108 B/box`` (3D) storage.
    """
    (
        dim,
        n_boxes,
        n_levels,
        box_levels,
        level_starts,
        parents,
        children,
        child_octant,
        is_leaf_mask,
        leaf_box_ids,
    ) = _extract_tree_arrays(tree)
    n_col = 3**dim
    center_slot = n_col // 2
    pcol_lut, coct_lut = _colleague_lut(dim)
    resolved = resolve_device_backend(backend, queue=queue)

    t0 = time.perf_counter()
    if resolved == "opencl":
        import pyopencl.array as cla

        assert queue is not None
        col_host = np.full((n_boxes, n_col), -1, dtype=np.int32)
        col_host[0, center_slot] = 0
        col_dev = to_device(queue, col_host)
        parents_dev = to_device(queue, parents)
        coct_dev = to_device(queue, child_octant)
        children_dev = to_device(queue, children)
        pcol_lut_dev = to_device(queue, pcol_lut)
        coct_lut_dev = to_device(queue, coct_lut)
        sched = select_1d_schedule(_colleague_level_ocl, queue, transform)
        # Level-by-level top-down pass; boxes at level L read strictly level L-1.
        for lev in range(1, n_levels):
            b0, b1 = int(level_starts[lev]), int(level_starts[lev + 1])
            if b1 <= b0:
                continue
            lev_ids = np.arange(b0, b1, dtype=np.int32)
            col_out_dev = cla.empty(queue, (b1 - b0, n_col), dtype=np.int32)
            _launch_ocl_schedule(
                sched,
                queue,
                n_items=b1 - b0,
                level_boxes=to_device(queue, lev_ids),
                parents=parents_dev,
                child_octant=coct_dev,
                children=children_dev,
                parent_col_lut=pcol_lut_dev,
                child_oct_lut=coct_lut_dev,
                colleagues_in=col_dev,
                colleagues_out=col_out_dev,
            )
            col_dev[b0:b1] = col_out_dev
        queue.finish()
        colleagues = to_host(queue, col_dev).astype(np.int32, copy=False)
    elif resolved == "loopty-c":
        colleagues = np.full((n_boxes, n_col), -1, dtype=np.int32)
        colleagues[0, center_slot] = 0
        fn = _colleague_level_c()
        for lev in range(1, n_levels):
            b0, b1 = int(level_starts[lev]), int(level_starts[lev + 1])
            if b1 <= b0:
                continue
            lev_ids = np.arange(b0, b1, dtype=np.int32)
            col_out = np.empty((b1 - b0, n_col), dtype=np.int32)
            fn(
                level_boxes=lev_ids,
                parents=parents,
                child_octant=child_octant,
                children=children,
                parent_col_lut=pcol_lut,
                child_oct_lut=coct_lut,
                colleagues_in=colleagues,
                colleagues_out=col_out,
            )
            colleagues[b0:b1] = col_out
    else:
        colleagues = np.full((n_boxes, n_col), -1, dtype=np.int32)
        colleagues[0, center_slot] = 0
        for lev in range(1, n_levels):
            b0, b1 = int(level_starts[lev]), int(level_starts[lev + 1])
            if b1 <= b0:
                continue
            bids = np.arange(b0, b1, dtype=np.int32)
            p_ids = parents[bids]
            octs = child_octant[bids]
            pslots = pcol_lut[octs]
            cocts = coct_lut[octs]
            p_nbrs = colleagues[p_ids[:, None], pslots]
            ok = p_nbrs >= 0
            out_lev = np.full((b1 - b0, n_col), -1, dtype=np.int32)
            if np.any(ok):
                rr, cc = np.nonzero(ok)
                ch = children[cocts[rr, cc], p_nbrs[rr, cc]]
                out_lev[rr, cc] = np.where(ch > 0, ch, -1)
            colleagues[b0:b1] = out_lev
    elapsed = time.perf_counter() - t0

    return ColleagueTable(
        dim=dim,
        n_boxes=n_boxes,
        n_levels=n_levels,
        colleagues=colleagues,
        box_levels=box_levels,
        parents=parents,
        children=children,
        child_octant=child_octant,
        is_leaf_mask=is_leaf_mask,
        leaf_box_ids=leaf_box_ids,
        backend=resolved,
        build_seconds=elapsed,
        queue=queue,
        transform=transform,
    )
