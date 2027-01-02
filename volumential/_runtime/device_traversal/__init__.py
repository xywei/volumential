# SPDX-License-Identifier: MIT
"""Fully device-resident 4-stage FMM tree construction and traversal (Layer 0)."""

from __future__ import annotations

import contextlib
import math
import time
import weakref
from collections.abc import Iterator
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import numpy as np

from volumential._runtime.device import to_device
from volumential._runtime.device_traversal._kernels import (
    blelloch_add_offsets_i32_kernel,
    blelloch_scan_blocks_i32_kernel,
    colleague_build_level_kernel,
    colleague_list1_case_kernel,
    colleague_list2_query_kernel,
    coop_ballot_mac_step_kernel,
    device_morton_encode_2d_kernel,
    device_morton_encode_3d_kernel,
    device_morton_encode_kernel,
    fused_m2p_laplace_2d_kernel,
    fused_m2p_laplace_3d_kernel,
    fused_m2p_laplace_kernel,
    fused_p2p_laplace_2d_kernel,
    fused_p2p_laplace_3d_kernel,
    fused_p2p_laplace_kernel,
    iota_i32_kernel,
    karras_count_octree_boxes_kernel,
    karras_emit_octree_boxes_kernel,
    karras_radix_tree_kernel,
    karras_resolve_oct_rep_kernel,
    karras_scatter_parents_side_kernel,
    octree_gather_and_geom_kernel,
    octree_link_parents_kernel,
    radix_apply_scatter_kernel,
    radix_compute_pos_8bit_kernel,
    radix_histogram_8bit_kernel,
    reorder_points_kernel,
    scatter_children_unique_kernel,
)
from volumential._runtime.device_traversal._runtime import (
    _C_WALK_LEAF_BATCH,
    _COOP_LANES,
    _COOP_STACK_CAP,
    _KERNEL_SPECS as _KERNEL_SPECS,
    DeviceBackend,
    DeviceTraversalMode,
    DeviceTree,
    DeviceTreeBuilder,
    ResolvedDeviceBackend,
    _colleague_list1_case_lut,
    _colleague_list2_lut,
    _colleague_list34_luts,
    _colleague_lut,
    _coop_ballot_step_c as _coop_ballot_step_c,
    _coop_ballot_step_ocl as _coop_ballot_step_ocl,
    _DeviceExec,
    _ocl_schedule as _ocl_schedule,
    build_device_tree,
    detect_device_primitives,
    device_exclusive_scan,
    device_radix_sort_pairs,
    resolve_device_backend,
)
from volumential._runtime.native_c_backend import native_c_available
from volumential._runtime.schedule import nat_size_handle as nat_size_handle
from volumential._runtime.traversal import (
    CaseInteractionPairs,
    NativeTreeGeometry,
    _empty_pair_arrays,
    _i32,
    _pack_children,
    _segmented_offsets,
    list1_case_specs_for_dim,
)


_USE_TABLE_QUEUE: Any = object()


def _extract_tree_arrays(tree: DeviceTree | NativeTreeGeometry) -> tuple[Any, ...]:
    if isinstance(tree, DeviceTree):
        return (
            tree.dim, tree.n_boxes, tree.n_levels, tree.levels,
            tree.level_start_box_nrs, tree.parents, tree.children,
            tree.child_octant, tree.is_leaf_mask, tree.leaf_box_ids,
        )
    tree.ensure_hierarchy()
    assert tree.parent_box_ids is not None and tree.leaf_box_ids is not None
    coords = tree.box_coords
    coct = sum(((coords[:, a] & 1).astype(np.int32)) << a for a in range(tree.dim))
    coct[tree.box_levels == 0] = 0
    children = np.zeros((1 << tree.dim, tree.n_boxes), dtype=np.int32)
    if (nr := np.flatnonzero(tree.box_levels > 0)).size > 0:
        children[coct[nr], tree.parent_box_ids[nr]] = nr.astype(np.int32)
    return (
        tree.dim, tree.n_boxes, tree.n_levels, tree.box_levels,
        tree.level_start_box_nrs, tree.parent_box_ids, children,
        coct, tree.is_leaf_mask, tree.leaf_box_ids,
    )


def _lookup_child_table(
    colleagues: np.ndarray, parents: np.ndarray, children: np.ndarray,
    octs: np.ndarray, pcol_lut: np.ndarray, coct_lut: np.ndarray,
) -> np.ndarray:
    p_nbrs = colleagues[parents[:, None], pcol_lut[octs]]
    out = np.full(p_nbrs.shape, -1, dtype=np.int32)
    rr, cc = np.nonzero(p_nbrs >= 0)
    if rr.size > 0:
        ch = children[coct_lut[octs][rr, cc], p_nbrs[rr, cc]]
        out[rr, cc] = np.where(ch > 0, ch, -1)
    return out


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
        pcol_l2, coct_l2 = _colleague_list2_lut(self.dim)
        return {
            "colleagues": self.colleagues, "box_levels": self.box_levels,
            "parents": self.parents, "children": self.children,
            "child_octant": self.child_octant, "is_leaf": self.is_leaf_mask,
            "leaf_ids": self.leaf_box_ids, "pcol_l2": pcol_l2, "coct_l2": coct_l2,
        }

    def _device_bufs(self, queue: Any) -> dict[str, Any]:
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
        if queue is _USE_TABLE_QUEUE:
            aq, req = self.queue, self.backend if backend is None else backend
        elif queue is None:
            aq = None
            fb: DeviceBackend = "loopty-c" if native_c_available() else "numpy"
            req = backend if backend is not None else (
                fb if self.backend == "opencl" else self.backend
            )
        else:
            aq, req = queue, "opencl" if backend is None else backend
        return resolve_device_backend(req, queue=aq), aq

    def _is_uniform_leaves(self) -> bool:
        if self.leaf_box_ids.size == 0:
            return False
        ll = self.box_levels[self.leaf_box_ids]
        return int(ll.min()) == int(ll.max())

    def _all_or(self, box_ids: np.ndarray | None) -> np.ndarray:
        return (
            np.arange(self.n_boxes, dtype=np.int32) if box_ids is None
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
            return CaseInteractionPairs(case_id, dlev, offset, *_empty_pair_arrays())
        _, same_a, coarser_a, finer_a = _colleague_list1_case_lut(self.dim)
        same_slot, coarser_row = int(same_a[case_id]), _i32(coarser_a[case_id])
        fine_col, fine_oct = int(finer_a[case_id, 0]), int(finer_a[case_id, 1])
        eff_b, aq = self._resolve_query_backend(backend, queue)
        if eff_b in ("opencl", "loopty-c"):
            ex = _DeviceExec(eff_b, queue=aq, transform=self.transform)
            arrs = self._device_bufs(aq) if ex.is_opencl else self._host_arrays()
            out_d = ex.empty(n_l, np.int32)
            ex.run(
                "colleague_l1_case", n_items=n_l,
                leaf_ids=arrs["leaf_ids"] if leaf_ids is None else ex.to_dev(l_ids),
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
            return CaseInteractionPairs(case_id, dlev, offset, *_empty_pair_arrays())
        return CaseInteractionPairs(
            case_id, dlev, offset, _i32(l_ids[valid]), _i32(hits[valid])
        )

    def iter_list1_cases(
        self, *, skip_empty: bool = False, leaf_ids: np.ndarray | None = None,
        backend: DeviceBackend | None = None, queue: Any = _USE_TABLE_QUEUE,
    ) -> Iterator[CaseInteractionPairs]:
        """Yield zero-CSR List-1 ``CaseInteractionPairs`` from ``colleagues``."""
        uniform, empty = self._is_uniform_leaves(), _empty_pair_arrays()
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
            return _empty_pair_arrays()
        if self._is_uniform_leaves():
            ri, ci = np.nonzero((cols := self.colleagues[l_ids]) >= 0)
            return _i32(l_ids[ri]), _i32(cols[ri, ci])
        parts = list(self.iter_list1_cases(
            skip_empty=True, leaf_ids=l_ids, backend=backend, queue=queue
        ))
        return (
            (np.concatenate([p.target_boxes for p in parts]),
             np.concatenate([p.source_boxes for p in parts]))
            if parts else _empty_pair_arrays()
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
            ba = qb[ia]
            out[ia] = _lookup_child_table(
                self.colleagues, self.parents[ba], self.children,
                self.child_octant[ba], pcol_l2, coct_l2,
            )
        return out

    def query_list2_pairs(
        self, query_boxes: np.ndarray | None = None, *,
        backend: DeviceBackend | None = None, queue: Any = _USE_TABLE_QUEUE,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all same-level List-2 cousin pairs directly from ``colleagues``."""
        qb = self._all_or(query_boxes)
        tbl = self.query_list2_table(qb, backend=backend, queue=queue)
        qi, si = np.nonzero(tbl >= 0)
        return (
            _empty_pair_arrays() if qi.size == 0
            else (_i32(qb[qi]), _i32(tbl[qi, si]))
        )

    def query_list3_pairs(
        self, leaf_ids: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all 2:1 List-3 pairs (leaf target, finer well-separated source)."""
        l_ids = self.leaf_box_ids if leaf_ids is None else _i32(leaf_ids)
        if l_ids.size == 0:
            return _empty_pair_arrays()
        l3_cols, l3_octs, _ = _colleague_list34_luts(self.dim)
        nbrs = self.colleagues[l_ids[:, None], l3_cols[None, :]]
        ri, ci = np.nonzero(nbrs >= 0)
        if ri.size == 0:
            return _empty_pair_arrays()
        ch = self.children[l3_octs[ci], nbrs[ri, ci]]
        return (
            (_i32(l_ids[ri[v]]), _i32(ch[v])) if np.any(v := ch > 0)
            else _empty_pair_arrays()
        )

    def query_list4_pairs(
        self, query_boxes: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return all 2:1 List-4 pairs (finer target, coarser separated leaf)."""
        qb = self._all_or(query_boxes)
        if not np.any(active := self.box_levels[qb] >= 1):
            return _empty_pair_arrays()
        ba = qb[active]
        _, _, l4_mask = _colleague_list34_luts(self.dim)
        pnbr = self.colleagues[self.parents[ba]]
        ri, ci = np.nonzero((l4_mask[self.child_octant[ba]] == 1) & (pnbr >= 0))
        if ri.size == 0:
            return _empty_pair_arrays()
        src = pnbr[ri, ci]
        lf = self.is_leaf_mask[src] == 1
        return (
            (_i32(ba[ri[lf]]), _i32(src[lf])) if np.any(lf)
            else _empty_pair_arrays()
        )


def build_colleague_table(
    tree: DeviceTree | NativeTreeGeometry, *, backend: DeviceBackend = "auto",
    queue: Any | None = None, transform: str = "auto",
) -> ColleagueTable:
    """Build direct ``colleague[3^d]`` table in one top-down level-by-level pass."""
    (
        dim, n_boxes, n_levels, box_levels, level_starts,
        parents, children, child_octant, is_leaf_mask, leaf_box_ids,
    ) = _extract_tree_arrays(tree)
    n_col, (pcol_lut, coct_lut) = 3**dim, _colleague_lut(dim)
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
                colleagues[b0:b1] = _lookup_child_table(
                    colleagues, parents[bids], children,
                    child_octant[bids], pcol_lut, coct_lut,
                )
    return ColleagueTable(
        dim, n_boxes, n_levels, colleagues, box_levels, parents, children,
        child_octant, is_leaf_mask, leaf_box_ids, resolved, time.perf_counter() - t0,
        queue=queue, transform=transform,
    )


def _leaf_particle_map(
    tree: DeviceTree, leaves: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    l_st = tree.box_starts[leaves]
    cnts = (tree.box_ends[leaves] - l_st).astype(np.int64)
    if (offs := _segmented_offsets(cnts)).size == 0:
        return _empty_pair_arrays()
    return (
        _i32(np.repeat(l_st, cnts) + offs),
        _i32(np.repeat(np.arange(leaves.shape[0], dtype=np.int32), cnts)),
    )


def _box_half_widths(tree: DeviceTree) -> np.ndarray:
    scales = (np.int64(1) << tree.levels.astype(np.int64)).astype(np.float64)
    return np.ascontiguousarray(0.5 * tree.root_extent / scales, dtype=np.float64)


def _upward_m2m_pass(tree: DeviceTree, mp: np.ndarray, apply_oct: Any) -> None:
    for lev in range(tree.n_levels - 1, 0, -1):
        b0 = int(tree.level_start_box_nrs[lev])
        b1 = int(tree.level_start_box_nrs[lev + 1])
        if b1 <= b0:
            continue
        bids = np.arange(b0, b1, dtype=np.int32)
        octs, pids = tree.child_octant[bids], tree.parents[bids]
        for oid in range(1 << tree.dim):
            if np.any(mask := octs == oid):
                np.add.at(mp, pids[mask], apply_oct(oid, mp[bids[mask]]))


@lru_cache(maxsize=8)
def _precompute_3d_m2m_shift_harmonics(
    order_p: int,
) -> tuple[np.ndarray, np.ndarray]:
    nc = ((order_p + 1) * (order_p + 2)) // 2
    t_pos = np.zeros((8, nc, nc), np.complex128)
    t_conj = np.zeros((8, nc, nc), np.complex128)
    for oid in range(8):
        sx, sy, sz = (0.5 if (oid & b) else -0.5 for b in (1, 2, 4))
        r2 = sx * sx + sy * sy + sz * sz
        rd = np.zeros((order_p + 1, order_p + 1), np.complex128)
        rd[0, 0] = 1.0
        for m in range(1, order_p + 1):
            rd[m, m] = ((sx + 1j * sy) / (2.0 * m)) * rd[m - 1, m - 1]
        for m in range(order_p + 1):
            if m + 1 <= order_p:
                rd[m + 1, m] = sz * rd[m, m]
            for n in range(m + 2, order_p + 1):
                num = (2 * n - 1) * sz * rd[n - 1, m] - r2 * rd[n - 2, m]
                rd[n, m] = num / float((n + m) * (n - m))
        for n in range(order_p + 1):
            for m in range(n + 1):
                out_i = (n * (n + 1)) // 2 + m
                for j in range(n + 1):
                    j_off = (j * (j + 1)) // 2
                    for k in range(-j, j + 1):
                        if abs(mk := m - k) <= n - j:
                            c = rd[n - j, mk] if mk >= 0 else np.conj(
                                rd[n - j, -mk]
                            )
                            val = complex(c) * (1 if mk >= 0 else (-1) ** (-mk))
                            if k >= 0:
                                t_pos[oid, out_i, j_off + k] += val
                            else:
                                sgn = -1.0 if ((-k) & 1) else 1.0
                                t_conj[oid, out_i, j_off - k] += sgn * val
    return t_pos, t_conj


@lru_cache(maxsize=8)
def _precompute_2d_m2m_matrices(order_p: int) -> np.ndarray:
    mats = np.zeros((4, order_p + 1, order_p + 1), dtype=np.complex128)
    for oid in range(4):
        z0 = complex(0.5 if (oid & 1) else -0.5, 0.5 if (oid & 2) else -0.5)
        mats[oid, 0, 0] = 1.0
        for lo in range(1, order_p + 1):
            mats[oid, lo, 0] = -(z0**lo) / float(lo)
            for k in range(1, lo + 1):
                mats[oid, lo, k] = (
                    (0.5**k) * float(math.comb(lo - 1, k - 1)) * (z0 ** (lo - k))
                )
    return mats


def _build_multipoles(
    tree: DeviceTree, charges_sorted: np.ndarray, order_p: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_boxes, hw = tree.n_boxes, _box_half_widths(tree)
    pt_ids, leaf_slots = _leaf_particle_map(tree, tree.leaf_box_ids)
    if tree.dim == 2:
        mp = np.zeros((n_boxes, order_p + 1), dtype=np.complex128)
        if pt_ids.size > 0:
            b_pt = tree.leaf_box_ids[leaf_slots]
            ps, cs = tree.sorted_points[pt_ids], tree.centers[:, b_pt].T
            dz = ((ps[:, 0] - cs[:, 0]) + 1j * (ps[:, 1] - cs[:, 1])) / hw[b_pt]
            q = charges_sorted[pt_ids]
            mp[:, 0] = np.bincount(b_pt, weights=q, minlength=n_boxes)
            zk = np.ones_like(dz)
            for k in range(1, order_p + 1):
                zk, w = zk * dz, -q / float(k)
                mp[:, k] = (
                    np.bincount(b_pt, weights=w * zk.real, minlength=n_boxes)
                    + 1j * np.bincount(b_pt, weights=w * zk.imag, minlength=n_boxes)
                )
        m2m_2d = _precompute_2d_m2m_matrices(order_p)
        _upward_m2m_pass(tree, mp, lambda oid, mc: mc @ m2m_2d[oid].T)
        return np.ascontiguousarray(mp.real), np.ascontiguousarray(mp.imag), hw

    n_coeff = ((order_p + 1) * (order_p + 2)) // 2
    mp_c, mp_s = np.zeros((n_boxes, n_coeff)), np.zeros((n_boxes, n_coeff))
    if pt_ids.size > 0:
        b_pt = tree.leaf_box_ids[leaf_slots]
        dxyz = (
            tree.sorted_points[pt_ids] - tree.centers[:, b_pt].T
        ) / hw[b_pt, None]
        dx, dy, dz = dxyz[:, 0], dxyz[:, 1], dxyz[:, 2]
        r2, q = dx * dx + dy * dy + dz * dz, charges_sorted[pt_ids]
        rc_d, rs_d = np.ones(pt_ids.size), np.zeros(pt_ids.size)

        def _acc(idx: int, wm: float, rc: np.ndarray, rs: np.ndarray, m: int):
            mp_c[:, idx] = np.bincount(b_pt, weights=wm * q * rc, minlength=n_boxes)
            if m > 0:
                mp_s[:, idx] = np.bincount(
                    b_pt, weights=wm * q * rs, minlength=n_boxes
                )

        for m in range(order_p + 1):
            if m > 0:
                inv_2m = 0.5 / float(m)
                rc_d, rs_d = (
                    (dx * rc_d - dy * rs_d) * inv_2m,
                    (dy * rc_d + dx * rs_d) * inv_2m,
                )
            wm, r0c, r0s = (1.0 if m == 0 else 2.0), rc_d, rs_d
            _acc((m * (m + 1)) // 2 + m, wm, r0c, r0s, m)
            if m + 1 <= order_p:
                r1c, r1s = dz * r0c, dz * r0s
                _acc(((m + 1) * (m + 2)) // 2 + m, wm, r1c, r1s, m)
                for no in range(m + 2, order_p + 1):
                    inv_d = 1.0 / float((no + m) * (no - m))
                    an = float(2 * no - 1) * dz
                    r0c, r0s, r1c, r1s = (
                        r1c, r1s,
                        (an * r1c - r2 * r0c) * inv_d,
                        (an * r1s - r2 * r0s) * inv_d,
                    )
                    _acc((no * (no + 1)) // 2 + m, wm, r1c, r1s, m)
    idx_n = np.asarray(
        [n for n in range(order_p + 1) for _ in range(n + 1)], np.int32
    )
    idx_m = np.asarray(
        [m for n in range(order_p + 1) for m in range(n + 1)], np.int32
    )
    w_arr, sc_h = np.where(idx_m == 0, 1.0, 2.0), 0.5 ** idx_n.astype(np.float64)
    mp_raw = (mp_c + 1j * mp_s) / w_arr[None, :]
    t_pos, t_conj = _precompute_3d_m2m_shift_harmonics(order_p)
    _upward_m2m_pass(
        tree, mp_raw,
        lambda oid, mc: (
            (s := mc * sc_h[None, :]) @ t_pos[oid].T + np.conj(s) @ t_conj[oid].T
        ),
    )
    mp_sc = mp_raw * w_arr[None, :]
    return np.ascontiguousarray(mp_sc.real), np.ascontiguousarray(mp_sc.imag), hw


@dataclass
class CooperativeEvalResult:
    """Result and diagnostics from Stage-3 32-lane cooperative dual-tree walk."""

    potentials: np.ndarray
    n_waves: int
    total_far_interactions: int
    total_p2p_interactions: int
    peak_stack_depth: int
    stack_capacity: int
    stack_bytes_per_group: int
    order: int
    theta: float
    backend: ResolvedDeviceBackend
    stage_timings: dict[str, float] = field(default_factory=dict)


class DeviceCooperativeDualTree:
    """Stage-3 32-lane cooperative fused dual-tree evaluator (Bonsai++)."""

    def __init__(
        self, tree: DeviceTree, *, order: int | None = None,
        theta: float | None = None, backend: DeviceBackend = "auto",
        queue: Any | None = None, transform: str = "auto",
    ) -> None:
        self.tree, self.dim = tree, tree.dim
        self.order = int((22 if self.dim == 2 else 16) if order is None else order)
        self.theta = float(
            (0.24 if self.dim == 2 else 0.22) if theta is None else theta
        )
        if not (0.0 < self.theta < 1.0):
            raise ValueError(f"theta must be in (0, 1), got {self.theta!r}")
        self.backend, self.queue, self.transform = backend, queue, transform
        self.packed_children, self.child_counts = _pack_children(tree.children)
        self.box_half_widths = _box_half_widths(tree)
        self.box_radii = np.ascontiguousarray(
            math.sqrt(float(self.dim)) * self.box_half_widths
        )
        lcnt = tree.box_ends[tree.leaf_box_ids] - tree.box_starts[tree.leaf_box_ids]
        self.max_leaf_particles = int(lcnt.max()) if lcnt.size else 1

    def evaluate(
        self, charges: np.ndarray, *, target_box_ids: np.ndarray | None = None,
        max_waves: int = 2048,
    ) -> CooperativeEvalResult:
        """Evaluate exact-order Laplace potentials for all or brick-local targets."""
        q_in = np.ascontiguousarray(charges, dtype=np.float64).reshape(-1)
        if q_in.shape[0] != self.tree.n_particles:
            raise ValueError(f"charges len {q_in.shape[0]}!={self.tree.n_particles}")
        q_sorted = np.ascontiguousarray(q_in[self.tree.particle_perm], np.float64)
        t_leaves = (
            self.tree.leaf_box_ids if target_box_ids is None
            else _i32(target_box_ids)
        )
        resolved = resolve_device_backend(self.backend, queue=self.queue)
        timings: dict[str, float] = {}
        t0 = time.perf_counter()
        mp_a, mp_b, hw = _build_multipoles(self.tree, q_sorted, self.order)
        timings["upward_p2m_m2m"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        if resolved in ("opencl", "loopty-c"):
            ex = _DeviceExec(resolved, queue=self.queue, transform=self.transform)
            res = self._eval_device(
                ex, t_leaves, q_sorted, mp_a, mp_b, hw, max_waves
            )
        else:
            res = self._eval_numpy(t_leaves, q_sorted, mp_a, mp_b, hw, max_waves)
        pot_sorted, n_waves, tot_far, tot_p2p, peak_stk, used_cap = res
        timings["cooperative_fused_walk"] = time.perf_counter() - t0
        pot_orig = np.zeros(self.tree.n_particles, dtype=np.float64)
        pot_orig[self.tree.particle_perm] = pot_sorted
        return CooperativeEvalResult(
            pot_orig, n_waves, tot_far, tot_p2p, peak_stk, used_cap, used_cap * 4,
            self.order, self.theta, resolved, timings,
        )

    def _alloc_batch_work(
        self, ex: _DeviceExec, leaves: np.ndarray, st_cols: int
    ) -> tuple[Any, ...]:
        nb = int(leaves.shape[0])
        b_pts, b_slots = _leaf_particle_map(self.tree, leaves)
        return (
            ex.empty((nb, 32), np.int32), ex.empty(nb, np.int32),
            ex.empty((nb, 32), np.int32), ex.empty(nb, np.int32),
            ex.empty(nb, np.int32), b_pts, ex.to_dev(b_pts), ex.to_dev(b_slots),
            ex.zeros((max(1, b_pts.shape[0]), st_cols), np.float64),
        )

    def _eval_device(
        self, ex: _DeviceExec, t_leaves: np.ndarray, q_sorted: np.ndarray,
        mp_a: np.ndarray, mp_b: np.ndarray, hw: np.ndarray, max_waves: int,
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        tree = self.tree
        init_cap = max(_COOP_STACK_CAP, 7 * tree.n_levels + 64)
        if (n_tot := int(t_leaves.shape[0])) == 0:
            return np.zeros(tree.n_particles), 0, 0, 0, 0, init_cap
        centers_d, radii_d = ex.to_dev(tree.centers), ex.to_dev(self.box_radii)
        pchild_d = ex.to_dev(self.packed_children)
        ccnt_d = ex.to_dev(self.child_counts)
        starts_d, ends_d = ex.to_dev(tree.box_starts), ex.to_dev(tree.box_ends)
        pts_d, chg_d = ex.to_dev(tree.sorted_points, np.float64), ex.to_dev(q_sorted)
        hw_d, mp_a_d, mp_b_d = ex.to_dev(hw), ex.to_dev(mp_a), ex.to_dev(mp_b)
        pot_d = ex.zeros(tree.n_particles, np.float64)
        p2p_name, m2p_name = f"fused_p2p_{self.dim}d", f"fused_m2p_{self.dim}d"
        st_cols, inv_theta = (14 if self.dim == 3 else 6), 1.0 / self.theta
        batch_sz = n_tot if ex.is_opencl else _C_WALK_LEAF_BATCH
        max_w, tot_far, tot_p2p, peak_stk, used_cap = 0, 0, 0, 1, init_cap
        for b0 in range(0, n_tot, batch_sz):
            orig_leaves = _i32(t_leaves[b0 : b0 + batch_sz])
            orig_pts, _ = _leaf_particle_map(tree, orig_leaves)
            if orig_pts.size == 0:
                continue
            cur_cap = init_cap
            while True:
                if ex.is_opencl:
                    pot_d = ex.zeros(tree.n_particles, np.float64)
                batch_leaves, nb = orig_leaves, int(orig_leaves.shape[0])
                stk_h = np.full((nb, cur_cap), -1, dtype=np.int32)
                stk_h[:, 0] = 0
                stk_a, stk_b = ex.to_dev(stk_h), ex.empty((nb, cur_cap), np.int32)
                top_a = ex.to_dev(np.ones(nb, np.int32))
                top_b, tl_d = ex.empty(nb, np.int32), ex.to_dev(batch_leaves)
                (
                    out_far, out_n_far, out_p2p, out_n_p2p, out_ovf,
                    b_pts, b_pts_d, b_slots_d, work_st_d,
                ) = self._alloc_batch_work(ex, batch_leaves, st_cols)
                waves = b_far = b_p2p = 0
                b_peak, cur_peak, ovf = 1, 1, False
                while waves < max_waves:
                    if not ex.is_opencl:
                        if (act := np.flatnonzero(top_a > 0)).size == 0:
                            break
                        if act.size < nb:
                            batch_leaves = _i32(batch_leaves[act])
                            tl_d, nb = batch_leaves, int(act.size)
                            stk_a = np.ascontiguousarray(stk_a[act])
                            top_a = _i32(top_a[act])
                            stk_b, top_b = np.empty_like(stk_a), np.empty_like(top_a)
                            (
                                out_far, out_n_far, out_p2p, out_n_p2p, out_ovf,
                                b_pts, b_pts_d, b_slots_d, work_st_d,
                            ) = self._alloc_batch_work(ex, batch_leaves, st_cols)
                    ex.run_coop_step(
                        n_groups=nb, target_leaves=tl_d, box_centers=centers_d,
                        box_radii=radii_d, packed_children=pchild_d,
                        child_counts=ccnt_d, stk_in=stk_a, top_in=top_a,
                        stk_out=stk_b, top_out=top_b, out_far=out_far,
                        out_n_far=out_n_far, out_p2p=out_p2p, out_n_p2p=out_n_p2p,
                        out_overflow=out_ovf, inv_theta=inv_theta, lanes=_COOP_LANES,
                    )
                    if int(ex.to_host(out_ovf).max()) > 0:
                        ovf = True
                        break
                    nf_w = int(ex.to_host(out_n_far).sum())
                    np_w = int(ex.to_host(out_n_p2p).sum())
                    cur_peak = int(ex.to_host(top_b).max()) if nb > 0 else 0
                    b_far, b_p2p = b_far + nf_w, b_p2p + np_w
                    b_peak, n_tp = max(b_peak, cur_peak), int(b_pts.shape[0])
                    if np_w > 0 and n_tp > 0:
                        ex.run(
                            p2p_name, n_items=n_tp, target_pts=b_pts_d,
                            pt_leaf_slot=b_slots_d, p2p_boxes=out_p2p,
                            n_p2p=out_n_p2p, box_starts=starts_d, box_ends=ends_d,
                            pts=pts_d, charges=chg_d, pot=pot_d,
                            max_ppl=self.max_leaf_particles,
                        )
                    if nf_w > 0 and n_tp > 0:
                        ws = work_st_d if ex.is_opencl else work_st_d[:n_tp]
                        ex.run(
                            m2p_name, n_items=n_tp, target_pts=b_pts_d,
                            pt_leaf_slot=b_slots_d, far_boxes=out_far,
                            n_far=out_n_far, box_centers=centers_d,
                            box_half_widths=hw_d, mp_a=mp_a_d, mp_b=mp_b_d,
                            pts=pts_d, work_st=ws, pot=pot_d, order_p=self.order,
                        )
                    stk_a, stk_b, top_a, top_b = stk_b, stk_a, top_b, top_a
                    waves += 1
                    if cur_peak == 0:
                        break
                if ovf:
                    if not ex.is_opencl:
                        pot_d[orig_pts] = 0.0
                    cur_cap *= 2
                    continue
                if cur_peak > 0:
                    n_rem = int(np.count_nonzero(ex.to_host(top_a) > 0))
                    raise RuntimeError(
                        f"walk exceeded max_waves={max_waves} ({n_rem} pending)"
                    )
                tot_far, tot_p2p = tot_far + b_far, tot_p2p + b_p2p
                peak_stk, max_w = max(peak_stk, b_peak), max(max_w, waves)
                used_cap = max(used_cap, cur_cap)
                break
        ex.finish()
        pot_h = ex.to_host(pot_d, np.float64)
        return pot_h, max_w, tot_far, tot_p2p, peak_stk, used_cap

    def _eval_numpy(
        self, t_leaves: np.ndarray, q_sorted: np.ndarray, mp_a: np.ndarray,
        mp_b: np.ndarray, hw: np.ndarray, max_waves: int,
    ) -> tuple[np.ndarray, int, int, int, int, int]:
        tree, pts = self.tree, self.tree.sorted_points
        pot = np.zeros(tree.n_particles, dtype=np.float64)
        inv_theta, inv_2pi = 1.0 / self.theta, -0.5 / math.pi
        init_cap = max(_COOP_STACK_CAP, 7 * tree.n_levels + 64)
        tot_far = tot_p2p = max_w = 0
        peak_stk = 1
        for t in map(int, t_leaves.tolist()):
            t0, t1 = int(tree.box_starts[t]), int(tree.box_ends[t])
            if t1 <= t0:
                continue
            ct, rt, t_pts = tree.centers[:, t], float(self.box_radii[t]), pts[t0:t1]
            t_pot, stk, waves = np.zeros(t1 - t0), [0], 0
            while stk and waves < max_waves:
                peak_stk = max(peak_stk, len(stk))
                pop_cap = 1 if len(stk) > init_cap - 64 else min(4, len(stk))
                for ps in reversed([stk.pop() for _ in range(pop_cap)]):
                    nc = int(self.child_counts[ps])
                    cands = (
                        [ps] if nc == 0
                        else [int(self.packed_children[ps, k]) for k in range(nc)]
                    )
                    for sb in cands:
                        diff = ct - tree.centers[:, sb]
                        thresh = rt + float(self.box_radii[sb]) * inv_theta
                        if sb != t and float(np.dot(diff, diff)) >= thresh * thresh:
                            tot_far += 1
                            if self.dim == 3:
                                t_pot += _eval_3d_m2p_np(
                                    t_pts, tree.centers[:, sb], float(hw[sb]),
                                    mp_a[sb], mp_b[sb], self.order,
                                )
                            else:
                                cs = tree.centers[:, sb]
                                dz_r = (
                                    (t_pts[:, 0] - cs[0])
                                    + 1j * (t_pts[:, 1] - cs[1])
                                )
                                w = float(hw[sb]) / dz_r
                                acc = np.zeros(t1 - t0, np.complex128)
                                for k in range(self.order, 0, -1):
                                    acc = (acc + mp_a[sb, k] + 1j * mp_b[sb, k]) * w
                                t_pot += inv_2pi * (
                                    mp_a[sb, 0] * np.log(np.abs(dz_r)) + acc.real
                                )
                        elif int(self.child_counts[sb]) == 0:
                            tot_p2p += 1
                            s0, s1 = int(tree.box_starts[sb]), int(tree.box_ends[sb])
                            dd = t_pts[:, None, :] - pts[s0:s1][None, :, :]
                            r2 = np.sum(dd * dd, axis=2)
                            if sb == t:
                                np.fill_diagonal(r2, 1.0)
                                mask = ~np.eye(t1 - t0, dtype=bool)
                            else:
                                mask = np.ones((t1 - t0, s1 - s0), dtype=bool)
                            kv = (
                                1.0 / np.sqrt(r2) if self.dim == 3
                                else (-0.25 / math.pi) * np.log(r2)
                            )
                            t_pot += np.where(mask, kv, 0.0) @ q_sorted[s0:s1]
                        else:
                            stk.append(sb)
                waves += 1
            if stk:
                raise RuntimeError(f"walk exceeded max_waves={max_waves}")
            pot[t0:t1], max_w = t_pot, max(max_w, waves)
        return pot, max_w, tot_far, tot_p2p, peak_stk, max(init_cap, peak_stk)


def _eval_3d_m2p_np(
    t_pts: np.ndarray, center: np.ndarray, hw: float,
    mp_c: np.ndarray, mp_s: np.ndarray, order_p: int,
) -> np.ndarray:
    inv_hw = 1.0 / hw
    dx, dy, dz = ((t_pts[:, ax] - center[ax]) * inv_hw for ax in range(3))
    r2 = dx * dx + dy * dy + dz * dz
    inv_r, u = 1.0 / np.sqrt(r2), 1.0 / r2
    sm_c, sm_s, acc = inv_r.copy(), np.zeros_like(inv_r), np.zeros_like(inv_r)
    for m in range(order_p + 1):
        if m > 0:
            fm = float(2 * m - 1) * u
            sm_c, sm_s = fm * (dx * sm_c - dy * sm_s), fm * (dy * sm_c + dx * sm_s)
        s0c, s0s, i0 = sm_c, sm_s, (m * (m + 1)) // 2 + m
        acc += mp_c[i0] * s0c + mp_s[i0] * s0s
        if m + 1 <= order_p:
            fs = float(2 * m + 1) * u * dz
            s1c, s1s, i1 = fs * s0c, fs * s0s, ((m + 1) * (m + 2)) // 2 + m
            acc += mp_c[i1] * s1c + mp_s[i1] * s1s
            for no in range(m + 2, order_p + 1):
                an, bn = float(2 * no - 1) * dz, float((no - 1 + m) * (no - 1 - m))
                nc, ns = u * (an * s1c - bn * s0c), u * (an * s1s - bn * s0s)
                s0c, s0s, s1c, s1s = s1c, s1s, nc, ns
                inm = (no * (no + 1)) // 2 + m
                acc += mp_c[inm] * nc + mp_s[inm] * ns
    return acc * inv_hw


def cooperative_dual_tree_eval(
    points: np.ndarray, charges: np.ndarray, *, tree: DeviceTree | None = None,
    dim: int | None = None, max_particles_per_leaf: int = 16,
    order: int | None = None, theta: float | None = None,
    backend: DeviceBackend = "auto", queue: Any | None = None,
    transform: str = "auto", target_box_ids: np.ndarray | None = None,
) -> CooperativeEvalResult:
    """Evaluate 2D/3D Laplace potentials via Stage-3 32-lane cooperative walk."""
    active_tree = (
        build_device_tree(
            points, dim=dim, max_particles_per_leaf=max_particles_per_leaf,
            backend=backend, queue=queue, transform=transform,
        )
        if tree is None else tree
    )
    return DeviceCooperativeDualTree(
        active_tree, order=order, theta=theta,
        backend=backend, queue=queue, transform=transform,
    ).evaluate(charges, target_box_ids=target_box_ids)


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
            raise RuntimeError("BrickLocalTraversal needs DeviceCooperativeDualTree")
        return self.cooperative_evaluator.evaluate(
            charges, target_box_ids=self.owned_leaves
        )


def build_device_traversal_plan(
    points_or_tree: np.ndarray | DeviceTree | NativeTreeGeometry, *,
    dim: int | None = None, max_particles_per_leaf: int = 16,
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
    geom, e = plan.geometry, np.empty(0, dtype=np.int32)
    owned = np.unique(_i32(brick_box_ids))
    owned_leaves = _i32(owned[geom.is_leaf_mask[owned] == 1])
    omask = np.zeros(geom.n_boxes, dtype=bool)
    omask[owned] = True
    col_tbl = getattr(plan, "colleague_table", None)
    coop_ev = getattr(plan, "cooperative_evaluator", None)

    def _ext(arr: np.ndarray) -> np.ndarray:
        ext = arr[~omask[arr]] if arr.size else e
        return np.unique(ext).astype(np.int32, copy=False) if ext.size else e

    if col_tbl is not None:
        _, s1 = col_tbl.query_list1_pairs(leaf_ids=owned_leaves)
        _, s2 = col_tbl.query_list2_pairs(query_boxes=owned)
    else:
        l1_t, l1_s = plan.query_list1_pairs()
        l2_t, l2_s = plan.query_list2_pairs()
        s1 = l1_s[omask[l1_t]] if l1_t.size else e
        s2 = l2_s[omask[l2_t]] if l2_t.size else e
    return BrickLocalTraversal(
        int(brick_index), owned, owned_leaves, _ext(s1), _ext(s2),
        str(plan.resolved_mode), col_tbl, coop_ev,
    )


__all__ = [
    "BrickLocalTraversal", "ColleagueTable", "CooperativeEvalResult",
    "DeviceBackend", "DeviceCooperativeDualTree", "DeviceTraversalMode",
    "DeviceTree", "DeviceTreeBuilder", "ResolvedDeviceBackend",
    "blelloch_add_offsets_i32_kernel", "blelloch_scan_blocks_i32_kernel",
    "build_colleague_table", "build_device_traversal_plan", "build_device_tree",
    "colleague_build_level_kernel", "colleague_list1_case_kernel",
    "colleague_list2_query_kernel", "coop_ballot_mac_step_kernel",
    "cooperative_dual_tree_eval", "detect_device_primitives",
    "device_exclusive_scan", "device_morton_encode_2d_kernel",
    "device_morton_encode_3d_kernel", "device_morton_encode_kernel",
    "device_radix_sort_pairs", "extract_brick_local_traversal",
    "fused_m2p_laplace_2d_kernel", "fused_m2p_laplace_3d_kernel",
    "fused_m2p_laplace_kernel", "fused_p2p_laplace_2d_kernel",
    "fused_p2p_laplace_3d_kernel", "fused_p2p_laplace_kernel",
    "iota_i32_kernel", "karras_count_octree_boxes_kernel",
    "karras_emit_octree_boxes_kernel", "karras_radix_tree_kernel",
    "karras_resolve_oct_rep_kernel", "karras_scatter_parents_side_kernel",
    "octree_gather_and_geom_kernel", "octree_link_parents_kernel",
    "radix_apply_scatter_kernel", "radix_compute_pos_8bit_kernel",
    "radix_histogram_8bit_kernel", "reorder_points_kernel",
    "resolve_device_backend", "scatter_children_unique_kernel",
]

for _n in __all__:
    if (_o := globals().get(_n)) is not None and getattr(
        _o, "__module__", ""
    ).startswith(f"{__name__}."):
        with contextlib.suppress(AttributeError, TypeError):
            _o.__module__ = __name__
del _n, _o
