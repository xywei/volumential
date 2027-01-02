# SPDX-License-Identifier: MIT
"""Dimension-generic adaptive 2D quadtree / 3D octree and list builders."""

from __future__ import annotations

import time
from dataclasses import dataclass, make_dataclass
from typing import Any, Literal

import numpy as np

from volumential.tree.geometry import (
    _csr_ptr,
    _inv_perm,
    boxes_adjacent,
    canonical_list2_cone_tables_3d,
)


AdaptiveBackendMode = Literal["auto", "c", "numpy"]


@dataclass(frozen=True)
class AdaptiveTreeConfig:
    """Configuration for adaptive 2D quadtree / 3D octree construction."""

    max_leaf_size: int | None = None
    max_level: int = 20
    max_memory_bytes: int = 2 * 1024 * 1024 * 1024
    backend: AdaptiveBackendMode = "auto"

AdaptiveTree = make_dataclass(
    "AdaptiveTree",
    ["dim", "same_src_tgt", "n_src", "n_tgt", "n_boxes", "n_leaves", "max_depth",
     "root_center", "root_extent", "parent", "level", "children", "is_leaf",
     "coords_int", "centers", "level_box_starts", "leaf_boxes", "src_start",
     "src_end", "tgt_start", "tgt_end", "src_perm", "src_inv_perm", "tgt_perm",
     "tgt_inv_perm", "src_soa", "tgt_soa", "list1_offsets", "list1_boxes",
     "list2_offsets", "list2_boxes", "list3_offsets", "list3_boxes",
     "list4_offsets", "list4_boxes", "tree_build_s", "list_build_s",
     "arena_bytes", "backend"],
    module=__name__,
    namespace={"__doc__": "Pointerless flat-array adaptive 2D/3D tree."},
)

def _part_orth(pts, perm, i0: int, i1: int, cen, dim: int, nch: int):
    idx = perm[i0:i1]
    qb = sum(((pts[a, idx] >= cen[a]).astype(np.int32) << a) for a in range(dim))
    perm[i0:i1] = idx[np.argsort(qb, kind="stable")]
    cnt = np.bincount(qb, minlength=nch)
    off = _csr_ptr(qb, nch, np.int32) + i0
    return cnt, off

def _pack_csr(rows, nb: int):
    offs, flat = np.zeros(nb + 1, np.int32), []
    for i, r in enumerate(rows):
        flat.extend(r)
        offs[i + 1] = len(flat)
    return offs, np.asarray(flat, np.int32)

def build_adaptive_tree_numpy(
    dim: int, src: np.ndarray, tgt: np.ndarray | None,
    root_center: np.ndarray, root_extent: float,
    max_leaf_size: int, max_level: int,
) -> Any:
    """Pure-NumPy adaptive 2D quadtree / 3D octree and List-1/2/3/4 builder."""
    t0, same = time.perf_counter(), tgt is None
    tgt_u = src if same else tgt
    assert tgt_u is not None
    ns, nt, nch = int(src.shape[1]), int(tgt_u.shape[1]), 1 << dim
    sperm = np.arange(ns, dtype=np.int32)
    tperm = sperm if same else np.arange(nt, dtype=np.int32)
    par, lev, lf, ch = [-1], [0], [0], [[-1] * nch]
    crd, cen = [[0, 0, 0]], [[float(root_center[k]) for k in range(dim)]]
    ss, se, ts, te = [0], [ns], [0], [nt]
    cols_d = (par, lev, ch, lf, crd, cen, ss, se, ts, te)
    lstarts, max_d = [0, 1], 0
    for lv in range(max_level + 1):
        b0, b1 = lstarts[lv], lstarts[lv + 1]
        if b1 <= b0:
            break
        max_d = lv
        if lv == max_level:
            lf[b0:b1] = [1] * (b1 - b0)
            lstarts.append(b1)
            break
        hc, n0 = 0.5 * (root_extent / float(1 << (lv + 1))), len(par)
        for b in range(b0, b1):
            if (se[b] - ss[b]) <= max_leaf_size and (te[b] - ts[b]) <= max_leaf_size:
                lf[b] = 1
                continue
            sc, so = _part_orth(src, sperm, ss[b], se[b], cen[b], dim, nch)
            tc, to = ((sc, so) if same else _part_orth(
                tgt_u, tperm, ts[b], te[b], cen[b], dim, nch))
            for q in range(nch):
                if sc[q] or tc[q]:
                    ch[b][q] = len(par)
                    vals = (b, lv + 1, [-1] * nch, 0,
                            [(crd[b][a] << 1) | ((q >> a) & 1) if a < dim else 0
                             for a in range(3)],
                            [cen[b][a] + (hc if (q >> a) & 1 else -hc)
                             for a in range(dim)],
                            int(so[q]), int(so[q + 1]), int(to[q]), int(to[q + 1]))
                    for dst, v in zip(cols_d, vals, strict=True):
                        dst.append(v)
        lstarts.append(len(par))
        if len(par) == n0:
            break
    nb = len(par)
    is_leaf = np.asarray(lf, np.uint8)
    lboxes = np.flatnonzero(is_leaf != 0).astype(np.int32)
    sinv, ssoa = _inv_perm(sperm), np.ascontiguousarray(src[:, sperm], np.float64)
    tinv, tsoa = ((sinv, ssoa) if same else (
        _inv_perm(tperm), np.ascontiguousarray(tgt_u[:, tperm], np.float64)))
    t1 = time.perf_counter()
    adj = lambda a, b: boxes_adjacent(dim, lev[a], *crd[a], lev[b], *crd[b])  # noqa: E731
    dmax = lambda a, b: max(abs(crd[a][k] - crd[b][k]) for k in range(3))  # noqa: E731
    cols: list[list[int]] = [[] for _ in range(nb)]
    cols[0] = [0]
    for lv in range(1, max_d + 1):
        for b in range(lstarts[lv], lstarts[lv + 1]):
            cols[b] = [c for q in cols[par[b]] for c in ch[q]
                       if c >= 0 and dmax(c, b) <= 1]
    l1, l2, l3, l4 = ([[] for _ in range(nb)] for _ in range(4))
    for b in range(nb):
        if te[b] <= ts[b]:
            continue
        if lev[b] >= 2:
            l2[b] = [c for q in cols[par[b]] for c in ch[q]
                     if c >= 0 and se[c] > ss[c] and dmax(c, b) > 1]
        if lev[b] >= 1:
            anc = p0 = par[b]
            while anc >= 0:
                for u in cols[anc]:
                    if lf[u] and se[u] > ss[u] and adj(p0, u):
                        (l4[b] if not adj(b, u) else l1[b]).append(u) if (
                            not adj(b, u) or lf[b]) else None
                anc = par[anc]
        if lf[b]:
            for c in cols[b]:
                if se[c] <= ss[c]:
                    continue
                if lf[c]:
                    l1[b].append(c)
                else:
                    st = [d for d in ch[c] if d >= 0 and se[d] > ss[d]]
                    while st:
                        d = st.pop()
                        if not adj(b, d):
                            l3[b].append(d)
                        elif lf[d]:
                            l1[b].append(d)
                        else:
                            st.extend(g for g in ch[d] if g >= 0 and se[g] > ss[g])
    csrs = [x for r in (l1, l2, l3, l4) for x in _pack_csr(r, nb)]
    t2 = time.perf_counter()
    return AdaptiveTree(
        dim, same, ns, nt, nb, int(lboxes.size), max_d,
        np.ascontiguousarray(root_center, np.float64), float(root_extent),
        *(np.asarray(a, np.int32) for a in (par, lev, ch)), is_leaf,
        np.ascontiguousarray(np.asarray(crd, np.int32)[:, :dim]),
        np.asarray(cen, np.float64), np.asarray(lstarts, np.int32), lboxes,
        *(np.asarray(a, np.int32) for a in (ss, se, ts, te)),
        sperm, sinv, tperm, tinv, ssoa, tsoa, *csrs, t1 - t0, t2 - t1, 0, "numpy",
    )

def adaptive_tree_to_pair_dict(
    tree: Any, *, key_style: Literal["wh2d", "wh3d"] = "wh2d"
) -> dict[str, Any]:
    """Convert an :class:`AdaptiveTree` into a pair-list dictionary view."""
    sides = np.ascontiguousarray(
        tree.root_extent * np.exp2(-tree.level.astype(np.float64)), np.float64
    )
    out: dict[str, Any] = {
        **{k: getattr(tree, k) for k in ("parent", "level", "children", "src_start",
           "src_end", "tgt_start", "tgt_end", "src_perm")},
        "n_boxes": tree.n_boxes, "max_level": tree.max_depth,
        "is_leaf": tree.is_leaf.astype(np.int32),
        "tgt_perm": tree.src_perm.copy() if tree.same_src_tgt else tree.tgt_perm,
    }
    for k, ax in enumerate(("x", "y") if key_style == "wh2d" else ("x", "y", "z")):
        out[f"i{ax}"] = np.ascontiguousarray(tree.coords_int[:, k], np.int32)
        out[f"c{ax}"] = np.ascontiguousarray(tree.centers[:, k], np.float64)
    if key_style == "wh2d":
        nlv, ls = tree.max_depth + 1, tree.level_box_starts
        out.update(lvl_start=np.ascontiguousarray(ls[:nlv], np.int32),
                   lvl_end=np.ascontiguousarray(ls[1 : nlv + 1], np.int32),
                   side=sides)
        ts, ss = "t", "s"
    else:
        out.update(n_leaves=tree.n_leaves, size=sides)
        ts, ss = "tgt", "src"
    for i in (1, 2, 3, 4):
        o = getattr(tree, f"list{i}_offsets")
        out[f"l{i}_{ts}"] = np.repeat(np.arange(o.size - 1, dtype=np.int32),
                                      np.diff(o))
        out[f"l{i}_{ss}"] = np.ascontiguousarray(
            getattr(tree, f"list{i}_boxes"), np.int32)
    return out

Level3DConePlan = make_dataclass(
    "Level3DConePlan", ["level", "axes"], frozen=True, module=__name__,
    namespace={"__doc__": "Vectorized 6-cone List-2 CSR plan for one 3D level."},
)

def pack_cone_csr(
    mask: np.ndarray, act_t: np.ndarray, act_s: np.ndarray,
    tb_all: np.ndarray, sb_all: np.ndarray, cids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack masked List-2 pairs into target-major CSR ``(starts, sidx, cid)``."""
    nt = int(act_t.size)
    if not np.any(mask):
        z = np.zeros(0, np.int32)
        return np.zeros(nt + 1, np.int32), z, z.copy()
    ti = np.searchsorted(act_t, tb_all[mask]).astype(np.int32)
    si = np.searchsorted(act_s, sb_all[mask]).astype(np.int32)
    return (np.ascontiguousarray(_csr_ptr(ti, nt, np.int32), np.int32),
            np.ascontiguousarray(si, np.int32),
            np.ascontiguousarray(cids[mask], np.int32))

def build_3d_cone_plans(tree: Any) -> list[Any]:
    """Build per-level 6-cone List-2 CSR plans using purely vectorized NumPy."""
    _, cone_lut, cid_lut = canonical_list2_cone_tables_3d()
    plans: list[Any] = []
    for lv in range(2, tree.max_depth + 1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        olv = tree.list2_offsets[b0 : b1 + 1]
        if b1 <= b0 or int(olv[-1]) <= int(olv[0]):
            continue
        sb = tree.list2_boxes[int(olv[0]) : int(olv[-1])]
        tb = np.repeat(np.arange(b0, b1, dtype=np.int32), np.diff(olv))
        d = tree.coords_int[tb] - tree.coords_int[sb]
        keys = ((d[:, 0] + 3) * 7 + (d[:, 1] + 3)) * 7 + (d[:, 2] + 3)
        cones, cids, ax_e = cone_lut[keys], cid_lut[keys], []
        for ax in range(3):
            mp, mn = cones == (2 * ax), cones == (2 * ax + 1)
            ma = mp | mn
            if not np.any(ma):
                ax_e.append(None)
            else:
                as_ = np.ascontiguousarray(np.unique(sb[ma]), np.int32)
                at_ = np.ascontiguousarray(np.unique(tb[ma]), np.int32)
                ax_e.append((as_, at_, *pack_cone_csr(mp, at_, as_, tb, sb, cids),
                             *pack_cone_csr(mn, at_, as_, tb, sb, cids)))
        plans.append(Level3DConePlan(lv, tuple(ax_e)))
    return plans
