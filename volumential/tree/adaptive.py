# SPDX-License-Identifier: MIT
"""Dimension-generic adaptive 2D quadtree / 3D octree structures and list builders.

Consolidates the flat-array adaptive tree dataclasses, pure-NumPy dual-tree
List-1/2/3/4 construction, pair-list adapter, and 6-cone List-2 CSR planning
shared by adaptive FMM and wideband Helmholtz solvers.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from volumential.tree.geometry import (
    boxes_adjacent,
    canonical_list2_cone_tables_3d,
)


AdaptiveBackendMode = Literal["auto", "c", "numpy"]


@dataclass(frozen=True)
class AdaptiveTreeConfig:
    """Configuration for adaptive 2D quadtree / 3D octree construction.

    Parameters
    ----------
    max_leaf_size:
        Maximum source or target points per leaf box before subdivision.
        When ``None``, a tuned default is selected from ``(dim, tol, kernel)``.
    max_level:
        Maximum tree depth (``1 <= max_level <= 24``).
    max_memory_bytes:
        Explicit flat C arena memory budget in bytes for tree and interaction
        list allocation. Exceeding this budget raises :class:`MemoryError`.
    backend:
        Execution backend: ``'auto'`` (compiled C99+OpenMP when available,
        falling back to NumPy), ``'c'`` (require compiled C99+OpenMP), or
        ``'numpy'`` (pure-NumPy/SciPy reference path).
    """

    max_leaf_size: int | None = None
    max_level: int = 20
    max_memory_bytes: int = 2 * 1024 * 1024 * 1024
    backend: AdaptiveBackendMode = "auto"


@dataclass
class AdaptiveTree:
    """Pointerless flat-array adaptive 2D quadtree or 3D octree with Lists 1--4.

    All box arrays are stored in breadth-first (level-contiguous) order, with
    particle coordinates reordered into leaf-contiguous Structure-of-Arrays
    (SoA) buffers for unit-stride SIMD evaluation.
    """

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


def build_adaptive_tree_numpy(
    dim: int,
    src: np.ndarray,
    tgt: np.ndarray | None,
    root_center: np.ndarray,
    root_extent: float,
    max_leaf_size: int,
    max_level: int,
) -> AdaptiveTree:
    """Pure-NumPy adaptive 2D quadtree / 3D octree and List-1/2/3/4 builder."""
    t0 = time.perf_counter()
    same = tgt is None
    n_src = int(src.shape[1])
    tgt_use = src if same else tgt
    assert tgt_use is not None
    n_tgt = int(tgt_use.shape[1])
    n_ch = 4 if dim == 2 else 8

    src_perm = np.arange(n_src, dtype=np.int32)
    tgt_perm = src_perm if same else np.arange(n_tgt, dtype=np.int32)

    parent_l: list[int] = [-1]
    level_l: list[int] = [0]
    children_l: list[list[int]] = [[-1] * n_ch]
    is_leaf_l: list[int] = [0]
    coords_l: list[list[int]] = [[0] * dim]
    centers_l: list[list[float]] = [[float(root_center[k]) for k in range(dim)]]
    src_s_l: list[int] = [0]
    src_e_l: list[int] = [n_src]
    tgt_s_l: list[int] = [0]
    tgt_e_l: list[int] = [n_tgt]
    level_starts: list[int] = [0, 1]
    max_depth = 0

    for lv in range(max_level + 1):
        b0, b1 = level_starts[lv], level_starts[lv + 1]
        if b1 <= b0:
            break
        max_depth = lv
        if lv == max_level:
            for b in range(b0, b1):
                is_leaf_l[b] = 1
            level_starts.append(b1)
            break

        h_child = root_extent / float(1 << (lv + 1))
        half_c = 0.5 * h_child
        next_start = len(parent_l)

        for b in range(b0, b1):
            s0, s1 = src_s_l[b], src_e_l[b]
            t0_b, t1_b = tgt_s_l[b], tgt_e_l[b]
            if (s1 - s0) <= max_leaf_size and (t1_b - t0_b) <= max_leaf_size:
                is_leaf_l[b] = 1
                continue
            cb = centers_l[b]
            s_idx = src_perm[s0:s1]
            sq = (src[0, s_idx] >= cb[0]).astype(np.int32) | (
                (src[1, s_idx] >= cb[1]).astype(np.int32) << 1
            )
            if dim == 3:
                sq |= (src[2, s_idx] >= cb[2]).astype(np.int32) << 2
            s_ord = np.argsort(sq, kind="stable")
            src_perm[s0:s1] = s_idx[s_ord]
            s_cnt = np.bincount(sq, minlength=n_ch)
            s_off = np.empty(n_ch + 1, dtype=np.int32)
            s_off[0] = s0
            np.cumsum(s_cnt, out=s_off[1:])
            s_off[1:] += s0

            if same:
                t_cnt = s_cnt
                t_off = s_off
            else:
                t_idx = tgt_perm[t0_b:t1_b]
                tq = (tgt_use[0, t_idx] >= cb[0]).astype(np.int32) | (
                    (tgt_use[1, t_idx] >= cb[1]).astype(np.int32) << 1
                )
                if dim == 3:
                    tq |= (tgt_use[2, t_idx] >= cb[2]).astype(np.int32) << 2
                t_ord = np.argsort(tq, kind="stable")
                tgt_perm[t0_b:t1_b] = t_idx[t_ord]
                t_cnt = np.bincount(tq, minlength=n_ch)
                t_off = np.empty(n_ch + 1, dtype=np.int32)
                t_off[0] = t0_b
                np.cumsum(t_cnt, out=t_off[1:])
                t_off[1:] += t0_b

            for q in range(n_ch):
                if s_cnt[q] == 0 and t_cnt[q] == 0:
                    continue
                cid = len(parent_l)
                children_l[b][q] = cid
                parent_l.append(b)
                level_l.append(lv + 1)
                children_l.append([-1] * n_ch)
                is_leaf_l.append(0)
                qx, qy = q & 1, (q >> 1) & 1
                if dim == 2:
                    coords_l.append(
                        [(coords_l[b][0] << 1) | qx, (coords_l[b][1] << 1) | qy]
                    )
                    centers_l.append(
                        [
                            cb[0] + (half_c if qx else -half_c),
                            cb[1] + (half_c if qy else -half_c),
                        ]
                    )
                else:
                    qz = (q >> 2) & 1
                    coords_l.append(
                        [
                            (coords_l[b][0] << 1) | qx,
                            (coords_l[b][1] << 1) | qy,
                            (coords_l[b][2] << 1) | qz,
                        ]
                    )
                    centers_l.append(
                        [
                            cb[0] + (half_c if qx else -half_c),
                            cb[1] + (half_c if qy else -half_c),
                            cb[2] + (half_c if qz else -half_c),
                        ]
                    )
                src_s_l.append(int(s_off[q]))
                src_e_l.append(int(s_off[q + 1]))
                tgt_s_l.append(int(t_off[q]))
                tgt_e_l.append(int(t_off[q + 1]))

        if len(parent_l) == next_start:
            level_starts.append(next_start)
            break
        level_starts.append(len(parent_l))

    n_boxes = len(parent_l)
    is_leaf = np.asarray(is_leaf_l, dtype=np.uint8)
    leaf_boxes = np.flatnonzero(is_leaf != 0).astype(np.int32)
    src_inv = np.empty(n_src, dtype=np.int32)
    src_inv[src_perm] = np.arange(n_src, dtype=np.int32)
    src_soa = np.ascontiguousarray(src[:, src_perm], dtype=np.float64)
    if same:
        tgt_inv = src_inv
        tgt_soa = src_soa
    else:
        tgt_inv = np.empty(n_tgt, dtype=np.int32)
        tgt_inv[tgt_perm] = np.arange(n_tgt, dtype=np.int32)
        tgt_soa = np.ascontiguousarray(tgt_use[:, tgt_perm], dtype=np.float64)

    t1 = time.perf_counter()

    # Build colleagues & exact Lists 1..4
    cols: list[list[int]] = [[] for _ in range(n_boxes)]
    cols[0] = [0]
    for lv in range(1, max_depth + 1):
        for b in range(level_starts[lv], level_starts[lv + 1]):
            p = parent_l[b]
            cb = coords_l[b]
            out_c: list[int] = []
            for q in cols[p]:
                for c in children_l[q]:
                    if c < 0:
                        continue
                    cc = coords_l[c]
                    if (
                        abs(cc[0] - cb[0]) <= 1
                        and abs(cc[1] - cb[1]) <= 1
                        and (dim == 2 or abs(cc[2] - cb[2]) <= 1)
                    ):
                        out_c.append(c)
            cols[b] = out_c

    l1_rows: list[list[int]] = [[] for _ in range(n_boxes)]
    l2_rows: list[list[int]] = [[] for _ in range(n_boxes)]
    l3_rows: list[list[int]] = [[] for _ in range(n_boxes)]
    l4_rows: list[list[int]] = [[] for _ in range(n_boxes)]

    for b in range(n_boxes):
        if tgt_e_l[b] <= tgt_s_l[b]:
            continue
        lv = level_l[b]
        bix, biy = coords_l[b][0], coords_l[b][1]
        biz = coords_l[b][2] if dim == 3 else 0

        if lv >= 2:
            p = parent_l[b]
            for q in cols[p]:
                for c in children_l[q]:
                    if c < 0 or src_e_l[c] <= src_s_l[c]:
                        continue
                    cix, ciy = coords_l[c][0], coords_l[c][1]
                    ciz = coords_l[c][2] if dim == 3 else 0
                    if (
                        abs(cix - bix) <= 1
                        and abs(ciy - biy) <= 1
                        and abs(ciz - biz) <= 1
                    ):
                        continue
                    l2_rows[b].append(c)

        if lv >= 1:
            par = parent_l[b]
            plv = level_l[par]
            pix, piy = coords_l[par][0], coords_l[par][1]
            piz = coords_l[par][2] if dim == 3 else 0
            anc = par
            while anc >= 0:
                for u in cols[anc]:
                    if not is_leaf_l[u] or src_e_l[u] <= src_s_l[u]:
                        continue
                    uix, uiy = coords_l[u][0], coords_l[u][1]
                    uiz = coords_l[u][2] if dim == 3 else 0
                    if not boxes_adjacent(
                        dim, plv, pix, piy, piz, level_l[u], uix, uiy, uiz
                    ):
                        continue
                    if not boxes_adjacent(
                        dim, lv, bix, biy, biz, level_l[u], uix, uiy, uiz
                    ):
                        l4_rows[b].append(u)
                    elif is_leaf_l[b]:
                        l1_rows[b].append(u)
                anc = parent_l[anc]

        if is_leaf_l[b]:
            for c in cols[b]:
                if src_e_l[c] <= src_s_l[c]:
                    continue
                if is_leaf_l[c]:
                    l1_rows[b].append(c)
                else:
                    stack = [
                        d
                        for d in children_l[c]
                        if d >= 0 and src_e_l[d] > src_s_l[d]
                    ]
                    while stack:
                        d = stack.pop()
                        dix, diy = coords_l[d][0], coords_l[d][1]
                        diz = coords_l[d][2] if dim == 3 else 0
                        if not boxes_adjacent(
                            dim, lv, bix, biy, biz, level_l[d], dix, diy, diz
                        ):
                            l3_rows[b].append(d)
                        elif is_leaf_l[d]:
                            l1_rows[b].append(d)
                        else:
                            for g in children_l[d]:
                                if g >= 0 and src_e_l[g] > src_s_l[g]:
                                    stack.append(g)

    def _pack_csr(rows: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
        offs = np.zeros(n_boxes + 1, dtype=np.int32)
        flat: list[int] = []
        for i, row in enumerate(rows):
            flat.extend(row)
            offs[i + 1] = len(flat)
        return offs, np.asarray(flat, dtype=np.int32)

    l1_o, l1_b = _pack_csr(l1_rows)
    l2_o, l2_b = _pack_csr(l2_rows)
    l3_o, l3_b = _pack_csr(l3_rows)
    l4_o, l4_b = _pack_csr(l4_rows)
    t2 = time.perf_counter()

    return AdaptiveTree(
        dim=dim,
        same_src_tgt=same,
        n_src=n_src,
        n_tgt=n_tgt,
        n_boxes=n_boxes,
        n_leaves=int(leaf_boxes.size),
        max_depth=max_depth,
        root_center=np.ascontiguousarray(root_center, dtype=np.float64),
        root_extent=float(root_extent),
        parent=np.asarray(parent_l, dtype=np.int32),
        level=np.asarray(level_l, dtype=np.int32),
        children=np.asarray(children_l, dtype=np.int32),
        is_leaf=is_leaf,
        coords_int=np.asarray(coords_l, dtype=np.int32),
        centers=np.asarray(centers_l, dtype=np.float64),
        level_box_starts=np.asarray(level_starts, dtype=np.int32),
        leaf_boxes=leaf_boxes,
        src_start=np.asarray(src_s_l, dtype=np.int32),
        src_end=np.asarray(src_e_l, dtype=np.int32),
        tgt_start=np.asarray(tgt_s_l, dtype=np.int32),
        tgt_end=np.asarray(tgt_e_l, dtype=np.int32),
        src_perm=src_perm,
        src_inv_perm=src_inv,
        tgt_perm=tgt_perm,
        tgt_inv_perm=tgt_inv,
        src_soa=src_soa,
        tgt_soa=tgt_soa,
        list1_offsets=l1_o,
        list1_boxes=l1_b,
        list2_offsets=l2_o,
        list2_boxes=l2_b,
        list3_offsets=l3_o,
        list3_boxes=l3_b,
        list4_offsets=l4_o,
        list4_boxes=l4_b,
        tree_build_s=t1 - t0,
        list_build_s=t2 - t1,
        arena_bytes=0,
        backend="numpy",
    )


def _expand_csr_pairs(
    offsets: np.ndarray, boxes: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Expand CSR interaction lists into ``(tgt_ids, src_ids)`` pair arrays."""
    n_boxes = int(offsets.size) - 1
    counts = np.diff(offsets)
    tgt_ids = np.repeat(np.arange(n_boxes, dtype=np.int32), counts)
    return tgt_ids, np.ascontiguousarray(boxes, dtype=np.int32)


def adaptive_tree_to_pair_dict(
    tree: AdaptiveTree,
    *,
    key_style: Literal["wh2d", "wh3d"] = "wh2d",
) -> dict[str, Any]:
    """Convert an :class:`AdaptiveTree` into a pair-list dictionary view.

    Supports both the 2D wideband Helmholtz key schema (``key_style='wh2d'``)
    and the 3D wideband Helmholtz key schema (``key_style='wh3d'``).
    """
    l1_t, l1_s = _expand_csr_pairs(tree.list1_offsets, tree.list1_boxes)
    l2_t, l2_s = _expand_csr_pairs(tree.list2_offsets, tree.list2_boxes)
    l3_t, l3_s = _expand_csr_pairs(tree.list3_offsets, tree.list3_boxes)
    l4_t, l4_s = _expand_csr_pairs(tree.list4_offsets, tree.list4_boxes)
    sides = np.ascontiguousarray(
        tree.root_extent * np.exp2(-tree.level.astype(np.float64)),
        dtype=np.float64,
    )
    tgt_perm = tree.src_perm.copy() if tree.same_src_tgt else tree.tgt_perm

    if key_style == "wh2d":
        n_lv = tree.max_depth + 1
        lvl_start = np.ascontiguousarray(
            tree.level_box_starts[:n_lv], dtype=np.int32
        )
        lvl_end = np.ascontiguousarray(
            tree.level_box_starts[1 : n_lv + 1], dtype=np.int32
        )
        return {
            "n_boxes": tree.n_boxes,
            "max_level": tree.max_depth,
            "lvl_start": lvl_start,
            "lvl_end": lvl_end,
            "level": tree.level,
            "ix": np.ascontiguousarray(tree.coords_int[:, 0], dtype=np.int32),
            "iy": np.ascontiguousarray(tree.coords_int[:, 1], dtype=np.int32),
            "parent": tree.parent,
            "children": tree.children,
            "src_start": tree.src_start,
            "src_end": tree.src_end,
            "tgt_start": tree.tgt_start,
            "tgt_end": tree.tgt_end,
            "is_leaf": tree.is_leaf.astype(np.int32),
            "cx": np.ascontiguousarray(tree.centers[:, 0], dtype=np.float64),
            "cy": np.ascontiguousarray(tree.centers[:, 1], dtype=np.float64),
            "side": sides,
            "src_perm": tree.src_perm,
            "tgt_perm": tgt_perm,
            "l1_t": l1_t,
            "l1_s": l1_s,
            "l2_t": l2_t,
            "l2_s": l2_s,
            "l3_t": l3_t,
            "l3_s": l3_s,
            "l4_t": l4_t,
            "l4_s": l4_s,
        }

    return {
        "n_boxes": tree.n_boxes,
        "n_leaves": tree.n_leaves,
        "max_level": tree.max_depth,
        "parent": tree.parent,
        "level": tree.level,
        "ix": np.ascontiguousarray(tree.coords_int[:, 0], dtype=np.int32),
        "iy": np.ascontiguousarray(tree.coords_int[:, 1], dtype=np.int32),
        "iz": np.ascontiguousarray(tree.coords_int[:, 2], dtype=np.int32),
        "children": tree.children,
        "is_leaf": tree.is_leaf.astype(np.int32),
        "src_start": tree.src_start,
        "src_end": tree.src_end,
        "tgt_start": tree.tgt_start,
        "tgt_end": tree.tgt_end,
        "cx": np.ascontiguousarray(tree.centers[:, 0], dtype=np.float64),
        "cy": np.ascontiguousarray(tree.centers[:, 1], dtype=np.float64),
        "cz": np.ascontiguousarray(tree.centers[:, 2], dtype=np.float64),
        "size": sides,
        "src_perm": tree.src_perm,
        "tgt_perm": tgt_perm,
        "l1_tgt": l1_t,
        "l1_src": l1_s,
        "l2_tgt": l2_t,
        "l2_src": l2_s,
        "l3_tgt": l3_t,
        "l3_src": l3_s,
        "l4_tgt": l4_t,
        "l4_src": l4_s,
    }


@dataclass(frozen=True)
class Level3DConePlan:
    """Vectorized 6-cone List-2 CSR plan for one 3D octree level (zero box loops)."""

    level: int
    axes: tuple[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
        | None,
        ...,
    ]


def pack_cone_csr(
    mask: np.ndarray,
    act_t: np.ndarray,
    act_s: np.ndarray,
    tb_all: np.ndarray,
    sb_all: np.ndarray,
    cids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pack masked List-2 pairs into target-major CSR ``(starts, sidx, cid)``."""
    n_t = int(act_t.size)
    if not np.any(mask):
        return (
            np.zeros(n_t + 1, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
        )
    ti = np.searchsorted(act_t, tb_all[mask]).astype(np.int32)
    si = np.searchsorted(act_s, sb_all[mask]).astype(np.int32)
    ci = cids[mask].astype(np.int32)
    cnts = np.bincount(ti, minlength=n_t).astype(np.int32)
    starts = np.zeros(n_t + 1, dtype=np.int32)
    np.cumsum(cnts, out=starts[1:])
    return (
        np.ascontiguousarray(starts, dtype=np.int32),
        np.ascontiguousarray(si, dtype=np.int32),
        np.ascontiguousarray(ci, dtype=np.int32),
    )


def build_3d_cone_plans(tree: AdaptiveTree) -> list[Level3DConePlan]:
    """Build per-level 6-cone List-2 CSR plans using purely vectorized NumPy."""
    _, cone_lut, cid_lut = canonical_list2_cone_tables_3d()
    plans: list[Level3DConePlan] = []
    for lv in range(2, tree.max_depth + 1):
        b0 = int(tree.level_box_starts[lv])
        b1 = int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        offs_lv = tree.list2_offsets[b0 : b1 + 1]
        p0, p1 = int(offs_lv[0]), int(offs_lv[-1])
        if p1 <= p0:
            continue
        sb_all = tree.list2_boxes[p0:p1]
        tb_all = np.repeat(np.arange(b0, b1, dtype=np.int32), np.diff(offs_lv))
        dxyz = tree.coords_int[tb_all] - tree.coords_int[sb_all]
        keys = ((dxyz[:, 0] + 3) * 7 + (dxyz[:, 1] + 3)) * 7 + (dxyz[:, 2] + 3)
        cones = cone_lut[keys]
        cids = cid_lut[keys]

        ax_entries: list[Any] = []
        for ax in range(3):
            m_pos = cones == (2 * ax)
            m_neg = cones == (2 * ax + 1)
            m_ax = m_pos | m_neg
            if not np.any(m_ax):
                ax_entries.append(None)
                continue
            act_s = np.ascontiguousarray(np.unique(sb_all[m_ax]), dtype=np.int32)
            act_t = np.ascontiguousarray(np.unique(tb_all[m_ax]), dtype=np.int32)
            ps, psi, pci = pack_cone_csr(m_pos, act_t, act_s, tb_all, sb_all, cids)
            ns, nsi, nci = pack_cone_csr(m_neg, act_t, act_s, tb_all, sb_all, cids)
            ax_entries.append((act_s, act_t, ps, psi, pci, ns, nsi, nci))
        plans.append(Level3DConePlan(level=lv, axes=tuple(ax_entries)))
    return plans
