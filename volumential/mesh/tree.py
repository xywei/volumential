# SPDX-License-Identifier: MIT
"""Interactive 2:1-balanced box-tree construction for adaptive volume FMM meshes."""

from __future__ import annotations

import logging
import os
import warnings
from collections import deque
from collections.abc import Callable
from itertools import product
from typing import Any, NamedTuple

import numpy as np

from pytools.obj_array import new_1d as obj_array_1d

from volumential.mesh._tree_kernels import (
    _is_cl_array,
    _require_boxtree,
    _require_pyopencl_array,
    build_particle_tree_arrays_device,
)


logger = logging.getLogger(__name__)

def _leaf_boxes_numpy(tob) -> np.ndarray:
    return np.where(np.all(tob.box_child_ids == 0, axis=0))[0]

def _child_slot_bits(dim: int) -> np.ndarray:
    s = np.arange(1 << dim, dtype=np.int64)[:, None]
    return (s >> np.arange(dim - 1, -1, -1, dtype=np.int64)[None]) & 1

def _level_starts(levels: np.ndarray, dtype: Any) -> np.ndarray:
    lv = np.asarray(levels, np.int64)
    mx = int(np.max(lv)) if lv.size else 0
    out = np.zeros(mx + 2, dtype=dtype)
    out[1:] = np.cumsum(np.bincount(lv, minlength=mx + 1)).astype(dtype)
    return out

def _max_nboxes_limit() -> int | None:
    if not (raw := os.environ.get("VOLUMENTIAL_LEVEL_RESTRICTION_MAX_NBOXES", "").strip()):
        return None
    try:
        val = int(raw)
    except ValueError:
        logger.warning("Invalid VOLUMENTIAL_LEVEL_RESTRICTION_MAX_NBOXES=%r.", raw)
        return None
    return val if val > 0 else None

def _check_limit(nboxes: int, limit: int | None) -> None:
    if limit is not None and nboxes > limit:
        raise RuntimeError(f"level-restriction nboxes limit exceeded ({nboxes}>{limit})")

class _GeoGrid(NamedTuple):
    centers: np.ndarray
    levels: np.ndarray
    root_extent: float
    root_min: np.ndarray
    grid_indices: np.ndarray

def _geo_grid(tob) -> _GeoGrid:
    cens, lvs = np.asarray(tob.box_centers), np.asarray(tob.box_levels, np.int32)
    roots = np.where(lvs == 0)[0]
    if len(roots) != 1:
        raise ValueError("expected exactly one root box at level 0")
    rext = float(tob.root_extent)
    rmin = cens[:, int(roots[0])] - 0.5 * rext
    bsz = rext * np.exp2(-lvs.astype(np.float64))
    gi = np.rint((cens.T - rmin[None]) / bsz[:, None] - 0.5).astype(np.int64)
    return _GeoGrid(cens, lvs, rext, rmin, gi)

def _box_keys_from_geometry(tob) -> list[tuple[int, tuple[int, ...]]]:
    g = _geo_grid(tob)
    return [(int(g.levels[i]), tuple(map(int, g.grid_indices[i])))
            for i in range(tob.nboxes)]

def _compute_box_flags(box_child_ids):
    bf = _require_boxtree().box_flags_enum
    fl = np.full(box_child_ids.shape[1], bf.IS_SOURCE_BOX | bf.IS_TARGET_BOX,
                 dtype=bf.dtype)
    hk = np.any(box_child_ids != 0, axis=0)
    fl[hk] |= bf.HAS_SOURCE_CHILD_BOXES | bf.HAS_TARGET_CHILD_BOXES
    fl[~hk] |= bf.IS_LEAF_BOX
    return fl

def _make_tob(t, *, box_centers, box_parent_ids, box_child_ids,
              box_levels, level_start_box_nrs):
    bf_dt = _require_boxtree().box_flags_enum.dtype
    from boxtree.tree import TreeOfBoxes

    bf_arr: Any = np.asarray(_compute_box_flags(box_child_ids), dtype=bf_dt)
    return TreeOfBoxes(
        box_centers=box_centers, root_extent=t.root_extent,
        box_parent_ids=box_parent_ids, box_child_ids=box_child_ids,
        box_levels=box_levels, box_flags=bf_arr,
        level_start_box_nrs=level_start_box_nrs, box_id_dtype=t.box_id_dtype,
        box_level_dtype=t.box_level_dtype, coord_dtype=t.coord_dtype,
        sources_have_extent=t.sources_have_extent,
        targets_have_extent=t.targets_have_extent, extent_norm=t.extent_norm,
        stick_out_factor=t.stick_out_factor, _is_pruned=t._is_pruned,
    )

def _build_tob_from_keys(t, ordered_keys, rext: float, rmin: np.ndarray):
    dim, sbits = int(t.dimensions), _child_slot_bits(int(t.dimensions))
    nch, nb = int(sbits.shape[0]), len(ordered_keys)
    k2id = {k: i for i, k in enumerate(ordered_keys)}
    if len(k2id) != nb:
        raise ValueError("duplicate level/grid-index keys in tree-of-boxes")
    blv = np.asarray([lv for lv, _ in ordered_keys], dtype=t.box_level_dtype)
    bg = np.asarray([idx for _, idx in ordered_keys], np.int64)
    bcen = rmin.reshape(dim, 1) + (bg.T + 0.5) * (rext * np.exp2(-blv.astype(np.float64)))
    bpar, bcid = np.full(nb, -1, t.box_id_dtype), np.zeros((nch, nb), t.box_id_dtype)
    for ib, (lv, idx) in enumerate(ordered_keys):
        arr = np.asarray(idx, np.int64)
        if lv > 0:
            if (pid := k2id.get((lv - 1, tuple((arr // 2).tolist())))) is None:
                raise ValueError("missing parent while rebuilding tree-of-boxes")
            bpar[ib] = pid
        for sl, b in enumerate(sbits):
            if (cid := k2id.get((lv + 1, tuple((2 * arr + b).tolist())))) is not None:
                bcid[sl, ib] = cid
    return _make_tob(
        t, box_centers=np.asarray(bcen, dtype=t.coord_dtype),
        box_parent_ids=bpar, box_child_ids=bcid, box_levels=blv,
        level_start_box_nrs=_level_starts(blv, t.box_id_dtype),
    )

def _tree_of_boxes_from_leaf_keys(tmpl, leaf_keys):
    dim, geo = int(tmpl.dimensions), _geo_grid(tmpl)
    all_k = {(0, (0,) * dim)}
    for rlv, ridx in leaf_keys:
        lv, idx = int(rlv), tuple(map(int, ridx))
        while True:
            all_k.add((lv, idx))
            if lv == 0:
                break
            idx, lv = tuple(v // 2 for v in idx), lv - 1
    return _build_tob_from_keys(tmpl, sorted(all_k, key=lambda k: (k[0], *k[1])),
                                geo.root_extent, geo.root_min)

def _enforce_level_restriction(tob, *, _already_rebuilt: bool = False):
    if not _already_rebuilt:
        tob = _rebuild_tob_from_geometry(tob)
    lim = _max_nboxes_limit()
    _check_limit(tob.nboxes, lim)
    ks = _box_keys_from_geometry(tob)
    lks = {ks[int(i)] for i in _leaf_boxes_numpy(tob)}
    if not lks:
        return tob
    orig, dim = set(lks), int(tob.dimensions)
    nch, sbits = 1 << dim, _child_slot_bits(dim)
    noffs = tuple(product((-1, 0, 1), repeat=dim))
    splits, work, req = 0, deque(), {}

    def _enq(lv: int, idx: tuple[int, ...]) -> None:
        if lv <= 1:
            return
        up = 1 << lv
        for off in noffs:
            nb = tuple(idx[a] + off[a] for a in range(dim))
            if all(0 <= v < up for v in nb) and req.get((lv, nb), -1) < lv - 1:
                req[(lv, nb)] = lv - 1
                work.append((lv, nb))

    for lv, idx in lks:
        _enq(lv, idx)
    while work:
        clv, cidx = work.popleft()
        cov = next(((lv, tuple(v >> (clv - lv) for v in cidx))
                    for lv in range(clv, -1, -1)
                    if (lv, tuple(v >> (clv - lv) for v in cidx)) in lks), None)
        if cov is None or cov[0] >= req[(clv, cidx)]:
            continue
        lks.remove(cov)
        arr = np.asarray(cov[1], np.int64)
        kids = [(cov[0] + 1, tuple((2 * arr + b).tolist())) for b in sbits]
        lks.update(kids)
        splits += 1
        _check_limit(tob.nboxes + splits * nch, lim)
        work.append((clv, cidx))
        for nlv, nidx in kids:
            _enq(nlv, nidx)
    if lks == orig:
        return tob
    bal = _tree_of_boxes_from_leaf_keys(tob, lks)
    _check_limit(bal.nboxes, lim)
    return bal

def _resize_bool_flags(flags, new_size: int) -> np.ndarray:
    arr = np.asarray(flags, bool).ravel()
    if arr.size == new_size:
        return arr
    if arr.size > new_size:
        raise ValueError(
            "flag arrays longer than the current number of boxes must be remapped"
        )
    out = np.zeros(new_size, bool)
    out[: arr.size] = arr
    return out

def _find_root_id(tob) -> int:
    roots = np.where(np.asarray(tob.box_parent_ids, np.int64) < 0)[0]
    if len(roots) != 1 and len(lr := np.where(np.asarray(tob.box_levels, np.int64) == 0)[0]) == 1:
        roots = lr
    if len(roots) != 1:
        raise ValueError("expected exactly one root box")
    return int(roots[0])

def _box_paths_from_topology(tob, *, require_connected: bool = True):
    cids, nb = np.asarray(tob.box_child_ids, np.int64), int(tob.nboxes)
    rid = _find_root_id(tob)
    paths: list[tuple[int, ...] | None] = [None] * nb
    paths[rid], stack = (), [rid]
    while stack:
        pid = stack.pop()
        pp = paths[pid]
        assert pp is not None
        for sl, raw in enumerate(cids[:, pid]):
            if (cid := int(raw)) == 0:
                continue
            if not 0 <= cid < nb:
                raise ValueError("tree-of-boxes contains invalid child id")
            cp = (*pp, sl)
            if paths[cid] is None:
                paths[cid] = cp
                stack.append(cid)
            elif paths[cid] != cp:
                raise ValueError("child box has multiple parent paths")
    if require_connected and any(p is None for p in paths):
        raise ValueError("tree-of-boxes contains unreachable boxes")
    return paths

def _remap_bool_flags_by_box_key(
    flags, old_tob, new_tob, *, prefer_descendant_leaf: bool = False
) -> np.ndarray:
    flags = _resize_bool_flags(flags, old_tob.nboxes)
    out = np.zeros(new_tob.nboxes, bool)
    if not np.any(flags):
        return out
    op = _box_paths_from_topology(old_tob)
    p2n = {p: i for i, p in enumerate(_box_paths_from_topology(new_tob))}
    nc = np.asarray(new_tob.box_child_ids, np.int64)
    nlf = np.all(nc == 0, axis=0)
    for oid in np.flatnonzero(flags):
        if (nid := p2n.get(op[int(oid)])) is None:
            continue
        if prefer_descendant_leaf and not bool(nlf[nid]):
            st = [int(nid)]
            while st:
                cur = st.pop()
                if bool(nlf[cur]):
                    out[cur] = True
                else:
                    st.extend(reversed([int(c) for c in nc[:, cur] if int(c)]))
        else:
            out[nid] = True
    return out

def _coarsen_tree_of_boxes_compat(
    tob, coarsen_flags, *, error_on_ignored_flags: bool = True
):
    cf = np.asarray(coarsen_flags, bool)
    if cf.size != tob.nboxes:
        raise ValueError("coarsen_flags must match the number of boxes")
    islf = np.all(tob.box_child_ids == 0, axis=0)
    if np.any(cf[~islf]):
        raise ValueError("attempting to coarsen non-leaf")
    if (srcs := np.where(cf)[0]).size == 0:
        return tob
    sp = np.asarray(tob.box_parent_ids, np.int64)[srcs]
    val, ok = sp >= 0, np.zeros(srcs.size, bool)
    if np.any(val):
        prs = np.asarray(tob.box_child_ids, np.int64)[:, sp[val]]
        nz, lf = prs != 0, np.ones(prs.shape, bool)
        lf[nz] = islf[prs[nz]]
        ok[val] = np.all(nz, axis=0) & np.all(lf, axis=0)
    if ign := int(np.count_nonzero(~ok)):
        msg = f"{ign} out of {int(np.sum(cf))} coarsening flags ignored"
        if error_on_ignored_flags:
            raise RuntimeError(msg)
        warnings.warn(msg, stacklevel=3)
    if (ep := np.unique(sp[ok])).size == 0:
        return tob
    pids, cids = np.asarray(tob.box_parent_ids).copy(), np.asarray(tob.box_child_ids).copy()
    for pid in ep:
        prs = cids[:, pid]
        pids[prs[prs != 0]] = -1
        cids[:, pid] = 0
    return _prune_unreachable_boxes(_make_tob(
        tob, box_centers=tob.box_centers, box_parent_ids=pids,
        box_child_ids=cids, box_levels=tob.box_levels, level_start_box_nrs=None,
    ))

def _build_uniform_tob(root_vertex, root_extent, nlevels: int, *, coord_dtype):
    rv = np.asarray(root_vertex, dtype=coord_dtype)
    dim, nlev, nch = int(rv.size), max(1, int(nlevels)), 1 << int(rv.size)
    t = _require_boxtree().make_tree_of_boxes_root((rv, rv + coord_dtype(root_extent)))
    lcnts = np.array([1 << (dim * lv) for lv in range(nlev)], np.int64)
    ls = np.zeros(nlev + 1, np.int64)
    ls[1:] = np.cumsum(lcnts)
    nb = int(ls[-1])
    _check_limit(nb, _max_nboxes_limit())
    blv = np.repeat(np.arange(nlev, dtype=t.box_level_dtype), lcnts)
    bcen = np.empty((dim, nb), t.coord_dtype)
    bpar, bcid = np.full(nb, -1, t.box_id_dtype), np.zeros((nch, nb), t.box_id_dtype)
    sbits, rext = _child_slot_bits(dim), float(t.root_extent)
    rmin = np.asarray(t.box_centers[:, 0], np.float64) - 0.5 * rext
    for lv in range(nlev):
        s0, s1 = int(ls[lv]), int(ls[lv + 1])
        c = np.asarray(np.unravel_index(np.arange(s1 - s0), (1 << lv,) * dim))
        bcen[:, s0:s1] = (rmin[:, None] + (c + 0.5) * (rext * (0.5**lv))).astype(
            t.coord_dtype
        )
        if lv > 0:
            p = np.ravel_multi_index(tuple(c >> 1), (1 << (lv - 1),) * dim)
            bpar[s0:s1] = (int(ls[lv - 1]) + p).astype(t.box_id_dtype)
        if lv + 1 < nlev:
            cs = (1 << (lv + 1),) * dim
            bc = np.ravel_multi_index(tuple(c << 1), cs)
            so = np.ravel_multi_index(tuple(sbits.T), cs)
            bcid[:, s0:s1] = (int(ls[lv + 1]) + bc[None] + so[:, None]).astype(
                t.box_id_dtype
            )
    return _make_tob(t, box_centers=bcen, box_parent_ids=bpar, box_child_ids=bcid,
                     box_levels=blv, level_start_box_nrs=ls.astype(t.box_id_dtype))


class BoxTree:
    """Mutable 2:1-balanced box tree backed by ``boxtree.tree_of_boxes``."""

    def __init__(self) -> None:
        self.queue: Any = None
        self.root_vertex: Any = None
        self.root_extent: Any = None
        self.box_id_dtype: Any = np.int32
        self.box_level_dtype: Any = np.int32
        self.coord_dtype: Any = np.float64
        self._tree: Any = None

    def generate_uniform_boxtree(
        self, queue, root_vertex: Any = np.zeros(2), root_extent: Any = 1,  # noqa: B008
        nlevels: int = 1, box_id_dtype=np.int32, box_level_dtype=np.int32,
        coord_dtype=np.float64,
    ) -> None:
        """Build a uniformly refined box tree of *nlevels* levels."""
        self.queue = queue
        self.root_vertex = np.asarray(root_vertex, dtype=coord_dtype)
        self.root_extent = coord_dtype(root_extent)
        self.box_id_dtype, self.box_level_dtype = box_id_dtype, box_level_dtype
        self.coord_dtype = coord_dtype
        self._tree = _build_uniform_tob(
            self.root_vertex, self.root_extent, nlevels, coord_dtype=coord_dtype
        )
        self._upload_device_views()

    def refine_and_coarsen(
        self, refine_flags, coarsen_flags, error_on_ignored_flags: bool = False
    ) -> None:
        """Refine and coarsen the tree in place, then restore 2:1 balance."""
        rf = refine_flags.get() if _is_cl_array(refine_flags) else refine_flags
        cf = coarsen_flags.get() if _is_cl_array(coarsen_flags) else coarsen_flags
        tree = self._require_tree()
        rf = _resize_bool_flags(rf, tree.nboxes)
        cf = _resize_bool_flags(cf, tree.nboxes)
        if np.any(rf & cf):
            raise ValueError("boxes simultaneously marked to refine and coarsen")
        if np.any(rf):
            t_old, c_paths, ign_p = tree, set(), 0
            if not error_on_ignored_flags and np.any(cf):
                if np.any(cf[~np.all(t_old.box_child_ids == 0, axis=0)]):
                    raise ValueError("attempting to coarsen non-leaf")
                pids = np.asarray(t_old.box_parent_ids, np.int64)
                bp = _box_paths_from_topology(t_old)
                for lid in np.flatnonzero(cf):
                    if (pid := int(pids[int(lid)])) < 0:
                        ign_p += 1
                    elif bp[pid] is not None:
                        c_paths.add(bp[pid])
            tree = _require_boxtree().refine_and_coarsen_tree_of_boxes(
                tree, refine_flags=rf, coarsen_flags=None,
                error_on_ignored_flags=error_on_ignored_flags,
            )
            if error_on_ignored_flags:
                cf = _remap_bool_flags_by_box_key(
                    cf, t_old, tree, prefer_descendant_leaf=False
                )
                if np.any(bad := cf & ~np.all(tree.box_child_ids == 0, axis=0)):
                    raise RuntimeError(
                        f"{int(np.count_nonzero(bad))} coarsen flags hit non-leaf"
                    )
            else:
                if ign_p:
                    warnings.warn(f"{ign_p} coarsen flags ignored (no parent)",
                                  stacklevel=3)
                cf = np.zeros(tree.nboxes, bool)
                if c_paths:
                    p2b = {p: i for i, p in enumerate(_box_paths_from_topology(tree))}
                    cids = np.asarray(tree.box_child_ids, np.int64)
                    islf, ign_k = np.all(cids == 0, axis=0), 0
                    for pp in c_paths:
                        if ((pid := p2b.get(pp)) is None
                                or np.any(cids[:, pid] == 0)
                                or not np.all(islf[cids[:, pid]])):
                            ign_k += 1
                        else:
                            cf[int(cids[0, pid])] = True
                    if ign_k:
                        warnings.warn(f"{ign_k} coarsen intents ignored", stacklevel=3)
        if np.any(cf):
            tree = _coarsen_tree_of_boxes_compat(
                tree, cf, error_on_ignored_flags=error_on_ignored_flags
            )
        self._commit_tree(tree)

    def _build_device_views(self, tob):
        cla = _require_pyopencl_array()
        blv = np.asarray(tob.box_levels, dtype=self.box_level_dtype)
        nlv = int(blv.max()) + 1 if blv.size else 0
        return (
            cla.to_device(self.queue, blv),
            cla.to_device(self.queue, np.asarray(tob.box_centers, self.coord_dtype)),
            cla.to_device(self.queue, np.asarray(tob.leaf_boxes, self.box_id_dtype)),
            obj_array_1d([
                cla.to_device(self.queue,
                              np.where(blv == lv)[0].astype(self.box_id_dtype))
                for lv in range(nlv)
            ]),
        )

    def _upload_device_views(self) -> None:
        (self.box_levels, self.box_centers, self.active_boxes,
         self.level_boxes) = self._build_device_views(self._tree)

    def _commit_tree(self, tree) -> None:
        bal = _enforce_level_restriction(
            _rebuild_tob_from_geometry(tree), _already_rebuilt=True
        )
        views = self._build_device_views(bal)
        self._tree = bal
        self.box_levels, self.box_centers, self.active_boxes, self.level_boxes = views

    def _sync_device_views(self) -> None:
        self._commit_tree(self._tree)

    def _require_tree(self):
        if self._tree is None:
            raise RuntimeError("BoxTree not initialized")
        return self._tree

    dimensions = property(lambda s: s._require_tree().dimensions,
                          doc="Spatial dimension of the tree.")
    nboxes = property(lambda s: s._require_tree().nboxes,
                      doc="Total number of boxes, leaf and non-leaf.")
    nlevels = property(lambda s: int(np.max(s._require_tree().box_levels)) + 1,
                       doc="Number of levels present in the tree.")
    n_active_boxes = property(lambda s: len(s._require_tree().leaf_boxes),
                              doc="Number of leaf boxes.")
    leaf_boxes = property(
        lambda s: np.asarray(s._require_tree().leaf_boxes, np.intp).copy(),
        doc="1D integer array of leaf box IDs.",
    )
    leaf_levels = property(
        lambda s: np.asarray(
            (t := s._require_tree()).box_levels[t.leaf_boxes], np.intp
        ).copy(),
        doc="1D integer array of refinement levels for each leaf box.",
    )
    leaf_centers = property(
        lambda s: np.asarray(
            (t := s._require_tree()).box_centers[:, t.leaf_boxes], np.float64
        ).copy(),
        doc="``(dim, n_leaves)`` float64 array of leaf box centers.",
    )
    leaf_extents = property(
        lambda s: (float(s.root_extent)
                   * np.exp2(-s.leaf_levels.astype(np.float64))).astype(
                       np.float64, copy=False),
        doc="1D float64 array of side lengths for each leaf box.",
    )

    def copy(self) -> BoxTree:
        """Return an independent deep copy of this :class:`BoxTree`."""
        c = BoxTree()
        c.queue, c.root_extent = self.queue, self.root_extent
        c.root_vertex = None if self.root_vertex is None else self.root_vertex.copy()
        c.box_id_dtype, c.box_level_dtype, c.coord_dtype = (
            self.box_id_dtype, self.box_level_dtype, self.coord_dtype
        )
        if (t := self._tree) is not None:
            ls = getattr(t, "level_start_box_nrs", None)
            c._tree = _make_tob(
                t, box_centers=np.asarray(t.box_centers).copy(),
                box_parent_ids=np.asarray(t.box_parent_ids).copy(),
                box_child_ids=np.asarray(t.box_child_ids).copy(),
                box_levels=np.asarray(t.box_levels).copy(),
                level_start_box_nrs=None if ls is None else np.asarray(ls).copy(),
            )
            if self.queue is not None:
                c._upload_device_views()
        return c

    def refine_leaves(
        self, refine_mask: np.ndarray, *, coarsen_mask: np.ndarray | None = None,
        error_on_ignored_flags: bool = False,
    ) -> None:
        """Refine (and optionally coarsen) leaves marked by leaf boolean masks."""
        leaves = self.leaf_boxes

        def _exp(m, name: str) -> np.ndarray:
            fl = np.zeros(self.nboxes, bool)
            if m is None:
                return fl
            a = np.asarray(m.get() if _is_cl_array(m) else m, bool)
            if a.ndim != 1 or a.shape[0] != len(leaves):
                raise ValueError(f"{name} must be 1D len {len(leaves)}, got {a.shape}")
            fl[leaves[a]] = True
            return fl

        rf, cf = _exp(refine_mask, "refine_mask"), _exp(coarsen_mask, "coarsen_mask")
        if np.any(rf) or np.any(cf):
            self.refine_and_coarsen(
                rf, cf, error_on_ignored_flags=error_on_ignored_flags
            )

    def get_box_extent(self, ibox) -> tuple[np.ndarray, np.ndarray]:
        """Return the (low, high) corners of box *ibox*."""
        ibox = int(ibox.get()) if _is_cl_array(ibox) else ibox
        t = self._require_tree()
        half = 0.5 * (self.root_extent / (2 ** int(t.box_levels[ibox])))
        c = t.box_centers[:, ibox]
        return (c - half).astype(self.coord_dtype), (c + half).astype(self.coord_dtype)


def adapt_boxtree(
    boxtree: BoxTree, marker: Callable[[BoxTree], np.ndarray], *,
    max_leaves: int | None = None, max_level: int | None = None,
    max_passes: int = 32,
) -> tuple[BoxTree, int]:
    """Iteratively adapt a :class:`BoxTree` using a leaf-marking callback."""
    if (max_passes < 0 or (max_leaves is not None and max_leaves < 1)
            or (max_level is not None and max_level < 0)):
        raise ValueError("invalid max_passes/max_leaves/max_level")
    tree, n_p = boxtree.copy(), 0
    for _ in range(max_passes):
        m = np.asarray(marker(tree), bool)
        if m.ndim != 1 or m.shape[0] != tree.n_active_boxes:
            raise ValueError(f"marker mask shape {m.shape} != ({tree.n_active_boxes},)")
        if max_level is not None:
            m = m & (tree.leaf_levels < max_level)
        if not np.any(m) or (
            max_leaves is not None and tree.n_active_boxes
            + int(np.count_nonzero(m)) * ((1 << tree.dimensions) - 1) > max_leaves
        ):
            break
        prev = tree.copy() if max_leaves is not None else None
        tree.refine_leaves(m)
        if max_leaves is not None and tree.n_active_boxes > max_leaves:
            assert prev is not None
            tree = prev
            break
        n_p += 1
    return tree, n_p


class QuadratureOnBoxTree:
    """Tensor-product quadrature on the leaf boxes of a :class:`BoxTree`."""

    def __init__(self, boxtree: BoxTree, quadrature_formula=None) -> None:
        self.boxtree = boxtree
        if quadrature_formula is None:
            from modepy import LegendreGaussQuadrature

            quadrature_formula = LegendreGaussQuadrature(0, force_dim_axis=True)
        self.quadrature_formula = quadrature_formula

    def _leaf_geo(self):
        t = self.boxtree._tree
        lf = np.asarray(t.leaf_boxes)
        return (np.asarray(t.box_centers[:, lf]),
                self.boxtree.root_extent * np.exp2(-np.asarray(t.box_levels[lf],
                                                               np.float64)))

    def _axes_dev(self, queue, rows):
        cla = _require_pyopencl_array()
        return obj_array_1d([cla.to_device(queue, np.ascontiguousarray(c))
                             for c in rows])

    def get_q_points_host(self) -> np.ndarray:
        """Return quadrature nodes on the host with shape ``(nnodes, dim)``."""
        qn, d = np.asarray(self.quadrature_formula.nodes), self.boxtree.dimensions
        cen, sid = self._leaf_geo()
        gs = [qn[:, None]] if d == 1 else np.meshgrid(*([qn] * d), indexing="ij")
        ref = np.vstack([g.ravel() for g in gs]).T
        qp = cen.T[:, None, :] + 0.5 * sid[:, None, None] * ref[None, :, :]
        return np.ascontiguousarray(qp.reshape(-1, d), self.boxtree.coord_dtype)
    def get_q_points(self, queue):
        """Return the quadrature nodes as device arrays, one per axis."""
        return self._axes_dev(queue, self.get_q_points_host().T)
    def get_q_weights_host(self) -> np.ndarray:
        """Return leaf-scaled quadrature weights on the host."""
        d, w1 = self.boxtree.dimensions, np.asarray(self.quadrature_formula.weights)
        rw = np.prod(np.array(np.meshgrid(*([w1] * d), indexing="ij")), 0).ravel()
        return ((((0.5 * self._leaf_geo()[1]) ** d)[:, None] * rw[None])
                .ravel().astype(self.boxtree.coord_dtype))
    def get_q_weights(self, queue):
        """Return the quadrature weights, scaled by each leaf box measure."""
        return _require_pyopencl_array().to_device(queue, self.get_q_weights_host())
    def get_cell_centers_host(self) -> np.ndarray:
        """Return leaf box centers on the host with shape ``(ncells, dim)``."""
        return np.ascontiguousarray(self._leaf_geo()[0].T, self.boxtree.coord_dtype)
    def get_cell_centers(self, queue):
        """Return the leaf box centers as device arrays, one per axis."""
        return self._axes_dev(queue, self._leaf_geo()[0])
    def get_cell_measures_host(self) -> np.ndarray:
        """Return leaf box volumes on the host."""
        return (self._leaf_geo()[1] ** self.boxtree.dimensions).astype(
            self.boxtree.coord_dtype
        )
    def get_cell_measures(self, queue):
        """Return the leaf box measures (volumes) as a device array."""
        return _require_pyopencl_array().to_device(queue, self.get_cell_measures_host())

def _leaf_dfs_order(box_child_ids, ibox: int = 0) -> list[int]:
    kids = [int(ch) for ch in box_child_ids[:, ibox] if int(ch)]
    return [ibox] if not kids else [
        x for c in kids for x in _leaf_dfs_order(box_child_ids, c)
    ]

def _level_order_boxes_with_parents(box_child_ids, *, root_id: int = 0):
    cids = np.asarray(box_child_ids)
    nch, nb, rid = int(cids.shape[0]), int(cids.shape[1]), int(root_id)
    if not 0 <= rid < nb:
        raise ValueError("tree-of-boxes contains invalid box id")
    vis = np.zeros(nb, bool)
    vis[rid] = True
    front, och, ls, pch, cur = np.array([rid], np.int64), [], [0, 1], [], 0
    och.append(front)
    while front.size:
        nf, kf = int(front.size), cids[:, front].T.ravel()
        m = kf != 0
        if (vk := kf[m].astype(np.int64, copy=False)).size == 0:
            break
        if int(vk.min()) < 0 or int(vk.max()) >= nb:
            raise ValueError("tree-of-boxes contains invalid child id")
        prev = int(np.count_nonzero(vis))
        if np.any(vis[vk]):
            raise ValueError("tree-of-boxes contains cyclic or repeated child links")
        vis[vk] = True
        if int(np.count_nonzero(vis)) != prev + int(vk.size):
            raise ValueError("tree-of-boxes contains cyclic or repeated child links")
        pch.append(np.repeat(np.arange(cur, cur + nf, dtype=np.int64), nch)[m])
        och.append(vk)
        cur += nf
        ls.append(cur + int(vk.size))
        front = vk
    order = np.concatenate(och)
    ep = np.concatenate(pch) if pch else np.empty(0, np.int64)
    ec = np.arange(1, int(order.size), dtype=np.int64) if pch else np.empty(0, np.int64)
    return order, np.asarray(ls, np.int64), ec, ep

def _prune_unreachable_boxes(tob):
    reach, _, _, _ = _level_order_boxes_with_parents(
        tob.box_child_ids, root_id=_find_root_id(tob)
    )
    if len(reach) == tob.nboxes:
        return tob
    r = np.array(reach, np.int32)
    o2n = np.full(tob.nboxes, -1, np.int32)
    o2n[r] = np.arange(len(r), dtype=np.int32)
    op, oc = tob.box_parent_ids[r], tob.box_child_ids[:, r]
    return _make_tob(
        tob, box_centers=tob.box_centers[:, r],
        box_parent_ids=np.where(op < 0, -1, o2n[op]),
        box_child_ids=np.where(oc == 0, 0, o2n[oc]),
        box_levels=tob.box_levels[r], level_start_box_nrs=None,
    )

def _rebuild_tob_from_geometry(tob):
    bpaths, geo = _box_paths_from_topology(tob, require_connected=False), _geo_grid(tob)
    nb, dim = int(geo.centers.shape[1]), int(tob.dimensions)
    sbits = _child_slot_bits(dim)

    def _gaps(ks) -> bool:
        s = set(ks)
        return any(lv > 0 and (lv - 1, tuple(v // 2 for v in g)) not in s
                   for lv, g in ks)

    gkeys = [(int(geo.levels[i]), tuple(map(int, geo.grid_indices[i])))
             for i in range(nb)]
    if len(set(gkeys)) != nb or _gaps(gkeys):
        keys = []
        for ib, path in enumerate(bpaths):
            if path is None:
                keys.append(gkeys[ib])
            else:
                gi = np.zeros(dim, np.int64)
                for sl in path:
                    gi = 2 * gi + sbits[int(sl)]
                keys.append((len(path), tuple(map(int, gi))))
    else:
        keys = gkeys
    dups, gaps = len(set(keys)) != nb, _gaps(keys)
    if dups or gaps:
        if (pruned := _prune_unreachable_boxes(tob)).nboxes < tob.nboxes:
            return _rebuild_tob_from_geometry(pruned)
        raise ValueError("duplicate keys" if dups else "missing parent")
    if len(roots := [i for i, (lv, _) in enumerate(keys) if lv == 0]) != 1:
        raise ValueError("expected exactly one root box at level 0")
    rcen = np.asarray(geo.centers[:, roots[0]], np.float64)
    if not np.all(np.isfinite(rcen)):
        raise ValueError("non-finite root center")
    return _build_tob_from_keys(tob, sorted(keys, key=lambda k: (k[0], *k[1])),
                                geo.root_extent, rcen - 0.5 * geo.root_extent)

def build_particle_tree_from_box_tree(
    actx, box_tree, q_points_host, *, target_extent_factor: float = 0.0
):
    """Convert a :class:`BoxTree` and quadrature nodes into a :class:`boxtree.Tree`."""
    if not np.isfinite(target_extent_factor) or target_extent_factor < 0:
        raise ValueError("target_extent_factor must be finite and nonnegative")
    tob, blv_dt = box_tree._tree, np.dtype(np.uint8)
    dim = int(tob.dimensions)
    bid_dt, crd_dt = np.dtype(tob.box_id_dtype), np.dtype(box_tree.coord_dtype)
    if (n_pts := int(np.asarray(q_points_host).shape[0])) > (
        mp := int(np.iinfo(bid_dt).max)
    ):
        raise OverflowError(f"particle count {n_pts} exceeds {bid_dt} limit ({mp})")
    ord_old, bfs_ls, ec, ep = _level_order_boxes_with_parents(tob.box_child_ids)
    o2n = np.empty(tob.nboxes, dtype=bid_dt)
    o2n[ord_old] = np.arange(tob.nboxes, dtype=bid_dt)
    bt, cla = _require_boxtree(), _require_pyopencl_array()
    bf = bt.box_flags_enum
    dev = build_particle_tree_arrays_device(
        actx.queue, old_child_ids_host=np.asarray(tob.box_child_ids),
        old_centers_host=np.asarray(tob.box_centers),
        old_levels_host=np.asarray(tob.box_levels, dtype=blv_dt),
        box_order_old_host=ord_old, old_to_new_host=o2n,
        edge_children_host=ec, edge_parents_host=ep, bfs_level_starts_host=bfs_ls,
        old_leaf_boxes_host=np.asarray(tob.leaf_boxes, np.int64),
        q_points_host=np.asarray(q_points_host, crd_dt),
        root_extent=float(box_tree.root_extent), box_id_dtype=bid_dt,
        box_level_dtype=blv_dt, coord_dtype=crd_dt, flag_dtype=np.dtype(bf.dtype),
        leaf_flag=int(bf.IS_SOURCE_BOX | bf.IS_TARGET_BOX),
        parent_flag=int(bf.HAS_SOURCE_CHILD_BOXES | bf.HAS_TARGET_CHILD_BOXES),
        target_extent_factor=float(target_extent_factor),
    )
    zbb = obj_array_1d([cla.zeros(actx.queue, (int(dev["aligned_nboxes"]),), crd_dt)
                        for _ in range(dim)])
    srcs, tef = obj_array_1d(dev["sources"]), target_extent_factor
    st, nc, cm = dev["box_starts"], dev["box_nonchild"], dev["box_cumul"]
    return actx.freeze(bt.Tree(
        root_extent=box_tree.root_extent, box_centers=dev["box_centers"],
        box_parent_ids=dev["box_parent_ids"], box_child_ids=dev["box_child_ids"],
        box_levels=dev["box_levels"], box_flags=dev["box_flags"],
        level_start_box_nrs=actx.from_numpy(_level_starts(tob.box_levels, bid_dt)),
        box_id_dtype=bid_dt, box_level_dtype=blv_dt, coord_dtype=crd_dt,
        sources_have_extent=False, targets_have_extent=bool(tef),
        extent_norm="linf" if tef else None, stick_out_factor=2 * tef,
        sources_are_targets=True, particle_id_dtype=bid_dt, sources=srcs,
        source_radii=None, targets=srcs, target_radii=dev["target_radii"],
        bounding_box=(np.asarray(box_tree.root_vertex, crd_dt),
                      np.asarray(box_tree.root_vertex + box_tree.root_extent, crd_dt)),
        user_source_ids=dev["user_source_ids"],
        sorted_target_ids=dev["sorted_target_ids"], box_source_starts=st,
        box_source_counts_nonchild=nc, box_source_counts_cumul=cm,
        box_target_starts=st, box_target_counts_nonchild=nc,
        box_target_counts_cumul=cm, box_source_bounding_box_min=zbb,
        box_source_bounding_box_max=zbb,
        box_target_bounding_box_min=dev["target_min"] if tef else zbb,
        box_target_bounding_box_max=dev["target_max"] if tef else zbb,
        _is_pruned=tob._is_pruned,
    ))
