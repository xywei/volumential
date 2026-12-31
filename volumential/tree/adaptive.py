# SPDX-License-Identifier: MIT
"""Dimension-generic adaptive 2D quadtree / 3D octree and list builders."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential.tree.geometry import boxes_adjacent, canonical_list2_cone_tables_3d


AdaptiveBackendMode = Literal["auto", "c", "numpy"]


@dataclass(frozen=True)
class AdaptiveTreeConfig:
    """Configuration for adaptive 2D quadtree / 3D octree construction."""

    max_leaf_size: int | None = None
    max_level: int = 20
    max_memory_bytes: int = 2 * 1024 * 1024 * 1024
    backend: AdaptiveBackendMode = "auto"


@dataclass
class AdaptiveTree:
    """Pointerless flat-array adaptive 2D quadtree or 3D octree with Lists 1--4."""

    dim: int
    same_src_tgt: bool
    n_src: int
    n_tgt: int
    n_boxes: int
    n_leaves: int
    max_depth: int
    root_center: np.ndarray
    root_extent: float
    parent: np.ndarray
    level: np.ndarray
    children: np.ndarray
    is_leaf: np.ndarray
    coords_int: np.ndarray
    centers: np.ndarray
    level_box_starts: np.ndarray
    leaf_boxes: np.ndarray
    src_start: np.ndarray
    src_end: np.ndarray
    tgt_start: np.ndarray
    tgt_end: np.ndarray
    src_perm: np.ndarray
    src_inv_perm: np.ndarray
    tgt_perm: np.ndarray
    tgt_inv_perm: np.ndarray
    src_soa: np.ndarray
    tgt_soa: np.ndarray
    list1_offsets: np.ndarray
    list1_boxes: np.ndarray
    list2_offsets: np.ndarray
    list2_boxes: np.ndarray
    list3_offsets: np.ndarray
    list3_boxes: np.ndarray
    list4_offsets: np.ndarray
    list4_boxes: np.ndarray
    tree_build_s: float
    list_build_s: float
    arena_bytes: int
    backend: str


def _partition_orthants(
    pts: np.ndarray, perm: np.ndarray, i0: int, i1: int,
    center: list[float], dim: int, n_ch: int,
) -> tuple[np.ndarray, np.ndarray]:
    idx = perm[i0:i1]
    qb = (pts[0, idx] >= center[0]).astype(np.int32) | (
        (pts[1, idx] >= center[1]).astype(np.int32) << 1
    )
    if dim == 3:
        qb |= (pts[2, idx] >= center[2]).astype(np.int32) << 2
    perm[i0:i1] = idx[np.argsort(qb, kind="stable")]
    cnt = np.bincount(qb, minlength=n_ch)
    off = np.empty(n_ch + 1, dtype=np.int32)
    off[0] = i0
    np.cumsum(cnt, out=off[1:])
    off[1:] += i0
    return cnt, off


def _pack_csr(rows: list[list[int]], nb: int) -> tuple[np.ndarray, np.ndarray]:
    offs, flat = np.zeros(nb + 1, dtype=np.int32), []
    for i, row in enumerate(rows):
        flat.extend(row)
        offs[i + 1] = len(flat)
    return offs, np.asarray(flat, dtype=np.int32)


def _inv_and_soa(pts: np.ndarray, perm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    inv = np.empty(perm.size, dtype=np.int32)
    inv[perm] = np.arange(perm.size, dtype=np.int32)
    return inv, np.ascontiguousarray(pts[:, perm], dtype=np.float64)


def build_adaptive_tree_numpy(
    dim: int, src: np.ndarray, tgt: np.ndarray | None,
    root_center: np.ndarray, root_extent: float,
    max_leaf_size: int, max_level: int,
) -> AdaptiveTree:
    """Pure-NumPy adaptive 2D quadtree / 3D octree and List-1/2/3/4 builder."""
    t0, same = time.perf_counter(), tgt is None
    tgt_u = src if same else tgt
    assert tgt_u is not None
    n_src, n_tgt, n_ch = int(src.shape[1]), int(tgt_u.shape[1]), 1 << dim
    sperm = np.arange(n_src, dtype=np.int32)
    tperm = sperm if same else np.arange(n_tgt, dtype=np.int32)

    par_l, lev_l, lf_l = [-1], [0], [0]
    ch_l: list[list[int]] = [[-1] * n_ch]
    crd_l: list[list[int]] = [[0, 0, 0]]
    cen_l: list[list[float]] = [[float(root_center[k]) for k in range(dim)]]
    ss_l, se_l, ts_l, te_l = [0], [n_src], [0], [n_tgt]
    lstarts, max_depth = [0, 1], 0

    for lv in range(max_level + 1):
        b0, b1 = lstarts[lv], lstarts[lv + 1]
        if b1 <= b0:
            break
        max_depth = lv
        if lv == max_level:
            for b in range(b0, b1):
                lf_l[b] = 1
            lstarts.append(b1)
            break
        hc, n0 = 0.5 * (root_extent / float(1 << (lv + 1))), len(par_l)
        for b in range(b0, b1):
            s0, s1, t0b, t1b = ss_l[b], se_l[b], ts_l[b], te_l[b]
            if (s1 - s0) <= max_leaf_size and (t1b - t0b) <= max_leaf_size:
                lf_l[b] = 1
                continue
            cb = cen_l[b]
            sc, so = _partition_orthants(src, sperm, s0, s1, cb, dim, n_ch)
            tc, to = (sc, so) if same else _partition_orthants(
                tgt_u, tperm, t0b, t1b, cb, dim, n_ch
            )
            for q in range(n_ch):
                if sc[q] == 0 and tc[q] == 0:
                    continue
                ch_l[b][q] = len(par_l)
                par_l.append(b)
                lev_l.append(lv + 1)
                ch_l.append([-1] * n_ch)
                lf_l.append(0)
                cb_i = crd_l[b]
                crd_l.append([
                    (cb_i[a] << 1) | ((q >> a) & 1) if a < dim else 0
                    for a in range(3)
                ])
                cen_l.append([
                    cb[a] + (hc if (q >> a) & 1 else -hc) for a in range(dim)
                ])
                ss_l.append(int(so[q]))
                se_l.append(int(so[q + 1]))
                ts_l.append(int(to[q]))
                te_l.append(int(to[q + 1]))
        lstarts.append(len(par_l))
        if len(par_l) == n0:
            break

    nb = len(par_l)
    is_leaf = np.asarray(lf_l, dtype=np.uint8)
    lboxes = np.flatnonzero(is_leaf != 0).astype(np.int32)
    sinv, ssoa = _inv_and_soa(src, sperm)
    tinv, tsoa = (sinv, ssoa) if same else _inv_and_soa(tgt_u, tperm)
    t1 = time.perf_counter()

    def _adj(a: int, b: int) -> bool:
        ca, cb = crd_l[a], crd_l[b]
        return boxes_adjacent(
            dim, lev_l[a], ca[0], ca[1], ca[2], lev_l[b], cb[0], cb[1], cb[2]
        )

    cols: list[list[int]] = [[] for _ in range(nb)]
    cols[0] = [0]
    for lv in range(1, max_depth + 1):
        for b in range(lstarts[lv], lstarts[lv + 1]):
            bx, by, bz = crd_l[b]
            cols[b] = [
                c for q in cols[par_l[b]] for c in ch_l[q]
                if c >= 0 and abs(crd_l[c][0] - bx) <= 1
                and abs(crd_l[c][1] - by) <= 1 and abs(crd_l[c][2] - bz) <= 1
            ]

    l1_r, l2_r, l3_r, l4_r = ([[] for _ in range(nb)] for _ in range(4))
    for b in range(nb):
        if te_l[b] <= ts_l[b]:
            continue
        lv, (bx, by, bz) = lev_l[b], crd_l[b]
        if lv >= 2:
            for q in cols[par_l[b]]:
                for c in ch_l[q]:
                    if c < 0 or se_l[c] <= ss_l[c]:
                        continue
                    cx, cy, cz = crd_l[c]
                    if abs(cx - bx) > 1 or abs(cy - by) > 1 or abs(cz - bz) > 1:
                        l2_r[b].append(c)
        if lv >= 1:
            par = anc = par_l[b]
            while anc >= 0:
                for u in cols[anc]:
                    if not lf_l[u] or se_l[u] <= ss_l[u] or not _adj(par, u):
                        continue
                    if not _adj(b, u):
                        l4_r[b].append(u)
                    elif lf_l[b]:
                        l1_r[b].append(u)
                anc = par_l[anc]
        if lf_l[b]:
            for c in cols[b]:
                if se_l[c] <= ss_l[c]:
                    continue
                if lf_l[c]:
                    l1_r[b].append(c)
                else:
                    st = [d for d in ch_l[c] if d >= 0 and se_l[d] > ss_l[d]]
                    while st:
                        d = st.pop()
                        if not _adj(b, d):
                            l3_r[b].append(d)
                        elif lf_l[d]:
                            l1_r[b].append(d)
                        else:
                            st.extend(
                                g for g in ch_l[d] if g >= 0 and se_l[g] > ss_l[g]
                            )

    (l1o, l1b), (l2o, l2b), (l3o, l3b), (l4o, l4b) = (
        _pack_csr(r, nb) for r in (l1_r, l2_r, l3_r, l4_r)
    )
    t2 = time.perf_counter()
    return AdaptiveTree(
        dim=dim, same_src_tgt=same, n_src=n_src, n_tgt=n_tgt,
        n_boxes=nb, n_leaves=int(lboxes.size), max_depth=max_depth,
        root_center=np.ascontiguousarray(root_center, np.float64),
        root_extent=float(root_extent), parent=np.asarray(par_l, np.int32),
        level=np.asarray(lev_l, np.int32), children=np.asarray(ch_l, np.int32),
        is_leaf=is_leaf,
        coords_int=np.ascontiguousarray(np.asarray(crd_l, np.int32)[:, :dim]),
        centers=np.asarray(cen_l, np.float64),
        level_box_starts=np.asarray(lstarts, np.int32), leaf_boxes=lboxes,
        src_start=np.asarray(ss_l, np.int32), src_end=np.asarray(se_l, np.int32),
        tgt_start=np.asarray(ts_l, np.int32), tgt_end=np.asarray(te_l, np.int32),
        src_perm=sperm, src_inv_perm=sinv, tgt_perm=tperm, tgt_inv_perm=tinv,
        src_soa=ssoa, tgt_soa=tsoa, list1_offsets=l1o, list1_boxes=l1b,
        list2_offsets=l2o, list2_boxes=l2b, list3_offsets=l3o, list3_boxes=l3b,
        list4_offsets=l4o, list4_boxes=l4b, tree_build_s=t1 - t0,
        list_build_s=t2 - t1, arena_bytes=0, backend="numpy",
    )


def adaptive_tree_to_pair_dict(
    tree: AdaptiveTree, *, key_style: Literal["wh2d", "wh3d"] = "wh2d"
) -> dict[str, Any]:
    """Convert an :class:`AdaptiveTree` into a pair-list dictionary view."""
    sides = np.ascontiguousarray(
        tree.root_extent * np.exp2(-tree.level.astype(np.float64)), np.float64
    )
    out: dict[str, Any] = {
        "n_boxes": tree.n_boxes, "max_level": tree.max_depth,
        "parent": tree.parent, "level": tree.level, "children": tree.children,
        "is_leaf": tree.is_leaf.astype(np.int32),
        "ix": np.ascontiguousarray(tree.coords_int[:, 0], np.int32),
        "iy": np.ascontiguousarray(tree.coords_int[:, 1], np.int32),
        "cx": np.ascontiguousarray(tree.centers[:, 0], np.float64),
        "cy": np.ascontiguousarray(tree.centers[:, 1], np.float64),
        "src_start": tree.src_start, "src_end": tree.src_end,
        "tgt_start": tree.tgt_start, "tgt_end": tree.tgt_end,
        "src_perm": tree.src_perm,
        "tgt_perm": tree.src_perm.copy() if tree.same_src_tgt else tree.tgt_perm,
    }
    if key_style == "wh2d":
        nlv, ls = tree.max_depth + 1, tree.level_box_starts
        out.update(
            lvl_start=np.ascontiguousarray(ls[:nlv], np.int32),
            lvl_end=np.ascontiguousarray(ls[1 : nlv + 1], np.int32),
            side=sides,
        )
        ts, ss = "t", "s"
    else:
        out.update(
            n_leaves=tree.n_leaves,
            iz=np.ascontiguousarray(tree.coords_int[:, 2], np.int32),
            cz=np.ascontiguousarray(tree.centers[:, 2], np.float64),
            size=sides,
        )
        ts, ss = "tgt", "src"
    for i in (1, 2, 3, 4):
        offs = getattr(tree, f"list{i}_offsets")
        bxs = getattr(tree, f"list{i}_boxes")
        out[f"l{i}_{ts}"] = np.repeat(
            np.arange(int(offs.size) - 1, dtype=np.int32), np.diff(offs)
        )
        out[f"l{i}_{ss}"] = np.ascontiguousarray(bxs, np.int32)
    return out


@dataclass(frozen=True)
class Level3DConePlan:
    """Vectorized 6-cone List-2 CSR plan for one 3D octree level (zero box loops)."""

    level: int
    axes: tuple[tuple[np.ndarray, ...] | None, ...]


def pack_cone_csr(
    mask: np.ndarray, act_t: np.ndarray, act_s: np.ndarray,
    tb_all: np.ndarray, sb_all: np.ndarray, cids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack masked List-2 pairs into target-major CSR ``(starts, sidx, cid)``."""
    n_t = int(act_t.size)
    if not np.any(mask):
        return (
            np.zeros(n_t + 1, np.int32), np.zeros(0, np.int32), np.zeros(0, np.int32)
        )
    ti = np.searchsorted(act_t, tb_all[mask]).astype(np.int32)
    si = np.searchsorted(act_s, sb_all[mask]).astype(np.int32)
    st = np.zeros(n_t + 1, dtype=np.int32)
    np.cumsum(np.bincount(ti, minlength=n_t).astype(np.int32), out=st[1:])
    return (
        np.ascontiguousarray(st, np.int32), np.ascontiguousarray(si, np.int32),
        np.ascontiguousarray(cids[mask], np.int32),
    )


def build_3d_cone_plans(tree: AdaptiveTree) -> list[Level3DConePlan]:
    """Build per-level 6-cone List-2 CSR plans using purely vectorized NumPy."""
    _, cone_lut, cid_lut = canonical_list2_cone_tables_3d()
    plans: list[Level3DConePlan] = []
    for lv in range(2, tree.max_depth + 1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        olv = tree.list2_offsets[b0 : b1 + 1]
        p0, p1 = int(olv[0]), int(olv[-1])
        if p1 <= p0:
            continue
        sb = tree.list2_boxes[p0:p1]
        tb = np.repeat(np.arange(b0, b1, dtype=np.int32), np.diff(olv))
        dxyz = tree.coords_int[tb] - tree.coords_int[sb]
        keys = ((dxyz[:, 0] + 3) * 7 + (dxyz[:, 1] + 3)) * 7 + (dxyz[:, 2] + 3)
        cones, cids = cone_lut[keys], cid_lut[keys]
        ax_e: list[Any] = []
        for ax in range(3):
            mp, mn = cones == (2 * ax), cones == (2 * ax + 1)
            ma = mp | mn
            if not np.any(ma):
                ax_e.append(None)
                continue
            as_ = np.ascontiguousarray(np.unique(sb[ma]), np.int32)
            at_ = np.ascontiguousarray(np.unique(tb[ma]), np.int32)
            ax_e.append((
                as_, at_, *pack_cone_csr(mp, at_, as_, tb, sb, cids),
                *pack_cone_csr(mn, at_, as_, tb, sb, cids),
            ))
        plans.append(Level3DConePlan(level=lv, axes=tuple(ax_e)))
    return plans
