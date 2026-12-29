# SPDX-License-Identifier: MIT
"""Uniform 3D octree, MAC interaction lists, and direct evaluation."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.fmm.nonclassical_pde_fmm._specs import NonClassicalPDESpec


@dataclass(frozen=True)
class LevelInteractionList:
    """Grouped List-2 far-field box pairs at one octree level."""

    level: int
    box_extent: float
    offsets: np.ndarray
    pair_tgts: tuple[np.ndarray, ...]
    pair_srcs: tuple[np.ndarray, ...]

    @property
    def n_offsets(self) -> int:
        """Number of unique integer displacement offsets at this level."""
        return int(self.offsets.shape[0])

    @property
    def n_pairs(self) -> int:
        """Total number of List-2 ``(target_box, source_box)`` pairs."""
        return int(sum(int(arr.size) for arr in self.pair_tgts))

@dataclass(frozen=True)
class UniformOctree3D:
    """Shared deterministic 3D uniform octree used identically by all solvers.

    Stores sorted point permutations into leaf buckets, per-level box centers,
    parent-to-child octant mappings, leaf List-1 near-field neighbor lists,
    and per-level List-2 far-field interaction lists grouped by integer
    displacement offset.
    """

    nlevels: int
    root_center: np.ndarray
    root_extent: float
    points_orig: np.ndarray
    points_sorted: np.ndarray
    perm: np.ndarray
    inv_perm: np.ndarray
    leaf_starts: np.ndarray
    leaf_ends: np.ndarray
    level_extents: tuple[float, ...]
    level_centers: tuple[np.ndarray, ...]
    level_list2: tuple[LevelInteractionList, ...]
    leaf_list1_neighbors: tuple[np.ndarray, ...]

    @property
    def n_points(self) -> int:
        """Total number of 3D points stored in the octree."""
        return int(self.points_orig.shape[0])

    @property
    def n_leaves(self) -> int:
        """Number of leaf boxes (:math:`8^{\\text{nlevels}}`)."""
        return 1 << (3 * self.nlevels)

    @property
    def leaf_extent(self) -> float:
        """Side length of every leaf box."""
        return self.level_extents[-1]

def _encode_grid_index(ix: int, iy: int, iz: int, n_side: int) -> int:
    """Map 3D integer grid coordinates ``(ix, iy, iz)`` to a linear box ID."""
    return (ix * n_side + iy) * n_side + iz

def _build_near_offsets_for_pde(pde: NonClassicalPDESpec) -> np.ndarray:
    """Return all integer displacements ``(dx, dy, dz)`` in the PDE near-field."""
    if pde.metric_inv is None:
        return np.array(
            [
                (dx, dy, dz)
                for dx in (-1, 0, 1)
                for dy in (-1, 0, 1)
                for dz in (-1, 0, 1)
            ],
            dtype=np.int32,
        )
    r_a = pde.box_circumradius_metric()
    # Conservative search box guaranteed to cover every non-well-separated offset
    eig_min_inv = float(np.min(np.linalg.eigvalsh(pde.metric_inv)))
    max_k = max(2, math.ceil(pde.mac_ratio * r_a / math.sqrt(eig_min_inv)) + 1)
    near: list[tuple[int, int, int]] = []
    for dx in range(-max_k, max_k + 1):
        for dy in range(-max_k, max_k + 1):
            for dz in range(-max_k, max_k + 1):
                off_d = np.array([dx, dy, dz], dtype=np.float64)
                if not pde.is_well_separated(off_d):
                    near.append((dx, dy, dz))
    return np.asarray(near, dtype=np.int32)

def build_uniform_octree_3d(
    points: np.ndarray,
    pde: NonClassicalPDESpec,
    *,
    nlevels: int,
    root_center: Sequence[float] | None = None,
    root_extent: float | None = None,
) -> UniformOctree3D:
    """Build a uniform 3D octree of depth *nlevels* with exact PDE List-1/List-2.

    Every solver (Direct Summation, :class:`ProxySurfaceKIFMM3D`, and
    :class:`OrthonormalPDEFMM3D`) consumes this exact object so that near-field
    and far-field partitions are strictly identical.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"points must have shape (N, 3), got {pts.shape}")
    nlev = int(nlevels)
    if nlev < 2:
        raise ValueError(f"nlevels must be >= 2 for FMM List-2, got {nlevels!r}")

    if root_center is None:
        lo = np.min(pts, axis=0)
        hi = np.max(pts, axis=0)
        rc = 0.5 * (lo + hi)
    else:
        rc = np.asarray(root_center, dtype=np.float64)
        if rc.shape != (3,):
            raise ValueError(f"root_center must have shape (3,), got {rc.shape}")
    if root_extent is None:
        span = float(np.max(np.abs(pts - rc[None, :]))) * 2.0
        re = max(span * (1.0 + 1e-6), 1e-12)
    else:
        re = float(root_extent)

    n_side_leaf = 1 << nlev
    h_leaf = re / float(n_side_leaf)
    origin = rc - 0.5 * re
    rel = (pts - origin[None, :]) / h_leaf
    ijk = np.clip(np.floor(rel).astype(np.int64), 0, n_side_leaf - 1)
    leaf_ids = (ijk[:, 0] * n_side_leaf + ijk[:, 1]) * n_side_leaf + ijk[:, 2]

    perm = np.argsort(leaf_ids, kind="stable").astype(np.int64)
    inv_perm = np.empty_like(perm)
    inv_perm[perm] = np.arange(pts.shape[0], dtype=np.int64)
    pts_sorted = np.ascontiguousarray(pts[perm], dtype=np.float64)
    n_leaves = 1 << (3 * nlev)
    counts = np.bincount(leaf_ids, minlength=n_leaves)
    leaf_ends = np.cumsum(counts, dtype=np.int64)
    leaf_starts = leaf_ends - counts

    level_extents: list[float] = []
    level_centers: list[np.ndarray] = []
    for lev in range(nlev + 1):
        ns = 1 << lev
        h_l = re / float(ns)
        level_extents.append(h_l)
        c_1d = (
            origin[None, :]
            + (np.arange(ns, dtype=np.float64)[:, None] + 0.5) * h_l
        )
        gx, gy, gz = np.meshgrid(
            c_1d[:, 0], c_1d[:, 1], c_1d[:, 2], indexing="ij"
        )
        centers_l = np.ascontiguousarray(
            np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()]), dtype=np.float64
        )
        level_centers.append(centers_l)

    # Exact recursive near-field / List-2 definition:
    # Level 0: near(0) = {0}.
    # Level l >= 1: a pair (t, s) is in List-2(l) iff parent(s) is in
    # near(parent(t)) AND s is not in near(t) under the PDE admissibility check.
    near_offs = _build_near_offsets_for_pde(pde)
    near_set = {(int(d[0]), int(d[1]), int(d[2])) for d in near_offs}

    # Precompute level-by-level candidate List-2 offsets from parent's near-field:
    # parent_off in near_set => child_off = 2*parent_off + (c_t - c_s) with
    # c_t, c_s in {0, 1}^3. Generate exact per-level List-2 pairs directly.
    level_list2: list[LevelInteractionList] = []
    # Track exact near-neighbor coordinates per box at level l-1 (implicitly via
    # near_set clamped to grid bounds, which is exact for a uniform tree).
    for lev in range(nlev + 1):
        ns = 1 << lev
        h_l = level_extents[lev]
        if lev < 2:
            level_list2.append(
                LevelInteractionList(
                    level=lev,
                    box_extent=h_l,
                    offsets=np.zeros((0, 3), dtype=np.int32),
                    pair_tgts=(),
                    pair_srcs=(),
                )
            )
            continue

        # Collect (tgt, src) pairs grouped by integer offset (tx-sx, ty-sy, tz-sz)
        off_buckets: dict[tuple[int, int, int], tuple[list[int], list[int]]] = {}
        # A box t=(tx,ty,tz) has parent pt=(tx//2, ty//2, tz//2).
        # Source s=(sx,sy,sz) has parent ps=(sx//2, sy//2, sz//2).
        # (t, s) in List-2 <=> (pt - ps) in near_set AND (t - s) not in near_set.
        # Enumerate all candidate child offsets d = t - s.
        cand_offs: set[tuple[int, int, int]] = set()
        for pdx, pdy, pdz in near_set:
            for rx in (-1, 0, 1):
                for ry in (-1, 0, 1):
                    for rz in (-1, 0, 1):
                        d_cand = (2 * pdx + rx, 2 * pdy + ry, 2 * pdz + rz)
                        if d_cand not in near_set:
                            cand_offs.add(d_cand)

        # Build vectorized pairs for each candidate offset
        tx_all = np.arange(ns, dtype=np.int32)
        gx, gy, gz = np.meshgrid(tx_all, tx_all, tx_all, indexing="ij")
        tx_f = gx.ravel()
        ty_f = gy.ravel()
        tz_f = gz.ravel()
        t_ids_all = (tx_f * ns + ty_f) * ns + tz_f
        ptx_f = tx_f >> 1
        pty_f = ty_f >> 1
        ptz_f = tz_f >> 1

        for dx, dy, dz in sorted(cand_offs):
            sx = tx_f - dx
            sy = ty_f - dy
            sz = tz_f - dz
            valid = (
                (sx >= 0)
                & (sx < ns)
                & (sy >= 0)
                & (sy < ns)
                & (sz >= 0)
                & (sz < ns)
            )
            if not np.any(valid):
                continue
            v_idx = np.flatnonzero(valid)
            psx = sx[v_idx] >> 1
            psy = sy[v_idx] >> 1
            psz = sz[v_idx] >> 1
            pdx = ptx_f[v_idx] - psx
            pdy = pty_f[v_idx] - psy
            pdz = ptz_f[v_idx] - psz
            if pde.metric_inv is None:
                p_near = (
                    (np.abs(pdx) <= 1) & (np.abs(pdy) <= 1) & (np.abs(pdz) <= 1)
                )
            else:
                p_offs = np.column_stack([pdx, pdy, pdz]).astype(np.float64)
                p_linf = np.max(np.abs(p_offs), axis=1)
                p_da = np.sqrt(
                    np.einsum("ni,ij,nj->n", p_offs, pde.metric_inv, p_offs)
                )
                thresh = pde.mac_ratio * pde.box_circumradius_metric() - 1e-12
                p_near = (p_linf < 2.0) | (p_da < thresh)
            if not np.any(p_near):
                continue
            sel = v_idx[p_near]
            s_ids = (sx[sel] * ns + sy[sel]) * ns + sz[sel]
            off_buckets[(dx, dy, dz)] = (
                t_ids_all[sel].astype(np.int32).tolist(),
                s_ids.astype(np.int32).tolist(),
            )

        sorted_offs = sorted(off_buckets)
        offs_arr = (
            np.asarray(sorted_offs, dtype=np.int32)
            if sorted_offs
            else np.zeros((0, 3), dtype=np.int32)
        )
        p_tgts = tuple(
            np.asarray(off_buckets[k][0], dtype=np.int32) for k in sorted_offs
        )
        p_srcs = tuple(
            np.asarray(off_buckets[k][1], dtype=np.int32) for k in sorted_offs
        )
        level_list2.append(
            LevelInteractionList(
                level=lev,
                box_extent=h_l,
                offsets=offs_arr,
                pair_tgts=p_tgts,
                pair_srcs=p_srcs,
            )
        )

    # Exact leaf List-1 neighbor lists
    ns_leaf = 1 << nlev
    leaf_list1: list[np.ndarray] = []
    for tx in range(ns_leaf):
        for ty in range(ns_leaf):
            for tz in range(ns_leaf):
                nbrs: list[int] = []
                for dx, dy, dz in near_offs:
                    sx = tx - int(dx)
                    sy = ty - int(dy)
                    sz = tz - int(dz)
                    if 0 <= sx < ns_leaf and 0 <= sy < ns_leaf and 0 <= sz < ns_leaf:
                        nbrs.append(_encode_grid_index(sx, sy, sz, ns_leaf))
                leaf_list1.append(np.asarray(nbrs, dtype=np.int32))

    return UniformOctree3D(
        nlevels=nlev,
        root_center=rc,
        root_extent=re,
        points_orig=pts,
        points_sorted=pts_sorted,
        perm=perm,
        inv_perm=inv_perm,
        leaf_starts=leaf_starts,
        leaf_ends=leaf_ends,
        level_extents=tuple(level_extents),
        level_centers=tuple(level_centers),
        level_list2=tuple(level_list2),
        leaf_list1_neighbors=tuple(leaf_list1),
    )

def _evaluate_list1_near_field(
    tree: UniformOctree3D,
    pde: NonClassicalPDESpec,
    charges_sorted: np.ndarray,
    *,
    exclude_self: bool = True,
) -> np.ndarray:
    """Evaluate exact leaf List-1 near-field interactions on *tree*.

    Shared identically by :class:`ProxySurfaceKIFMM3D` and
    :class:`OrthonormalPDEFMM3D` so that near-field timing and accuracy are
    100% apples-to-apples.
    """
    n_pts = tree.n_points
    dc = pde.n_components
    pot_sorted = (
        np.zeros((n_pts, dc), dtype=np.float64)
        if dc > 1
        else np.zeros(n_pts, dtype=np.float64)
    )
    pts_s = tree.points_sorted
    starts = tree.leaf_starts
    ends = tree.leaf_ends

    for t_box in range(tree.n_leaves):
        ts = int(starts[t_box])
        te = int(ends[t_box])
        if ts == te:
            continue
        t_pts = pts_s[ts:te]
        nbrs = tree.leaf_list1_neighbors[t_box]
        # Gather all near-field source slices once per target leaf for fast BLAS
        src_idx_chunks: list[np.ndarray] = []
        for s_box in nbrs:
            ss = int(starts[int(s_box)])
            se = int(ends[int(s_box)])
            if ss < se:
                src_idx_chunks.append(np.arange(ss, se, dtype=np.int64))
        if not src_idx_chunks:
            continue
        src_idx = np.concatenate(src_idx_chunks)
        s_pts = pts_s[src_idx]
        s_chg = charges_sorted[src_idx]
        disp = t_pts[:, None, :] - s_pts[None, :, :]  # (nt, ns, 3)

        if exclude_self:
            # Zero out self-interaction (same sorted index) before kernel eval
            t_global = np.arange(ts, te, dtype=np.int64)[:, None]
            self_mask = t_global == src_idx[None, :]
            if np.any(self_mask):
                disp = disp.copy()
                disp[self_mask, :] = 1.0  # safe dummy nonzero displacement
            g_mat = pde.kernel_eval(disp)
            if np.any(self_mask):
                if dc == 1:
                    g_mat[self_mask] = 0.0
                else:
                    g_mat[self_mask, :, :] = 0.0
        else:
            g_mat = pde.kernel_eval(disp)

        if dc == 1:
            pot_sorted[ts:te] = g_mat @ s_chg
        else:
            # g_mat: (nt, ns, 3, 3), s_chg: (ns, 3) -> (nt, 3)
            nt = te - ts
            ns_loc = src_idx.size
            pot_sorted[ts:te] = (
                g_mat.transpose(0, 2, 1, 3).reshape(nt * dc, ns_loc * dc)
                @ s_chg.reshape(ns_loc * dc)
            ).reshape(nt, dc)

    return pot_sorted

@dataclass(frozen=True)
class DirectEvalResult:
    """Result and timing metadata for exact :math:`O(N^2)` direct summation."""

    potential: np.ndarray
    target_indices: np.ndarray
    elapsed_s: float
    estimated_full_n_s: float

def direct_evaluate_3d(
    points: np.ndarray,
    charges: np.ndarray,
    pde: NonClassicalPDESpec,
    *,
    target_indices: np.ndarray | None = None,
    exclude_self: bool = True,
    chunk_size: int = 256,
) -> DirectEvalResult:
    """Evaluate exact :math:`O(N^2)` free-space potential for *pde*.

    When *target_indices* is provided, evaluates the exact sum over all
    :math:`N` sources at the specified target subset and reports both the
    measured subset wall time and the scaled full-:math:`N` wall-time estimate.
    """
    pts = np.ascontiguousarray(points, dtype=np.float64)
    chg = np.ascontiguousarray(charges, dtype=np.float64)
    n_src = pts.shape[0]
    dc = pde.n_components
    if target_indices is None:
        t_idx = np.arange(n_src, dtype=np.int64)
    else:
        t_idx = np.ascontiguousarray(target_indices, dtype=np.int64).ravel()
    n_tgt = int(t_idx.size)
    out = (
        np.zeros((n_tgt, dc), dtype=np.float64)
        if dc > 1
        else np.zeros(n_tgt, dtype=np.float64)
    )

    t0 = time.perf_counter()
    for i0 in range(0, n_tgt, int(chunk_size)):
        i1 = min(n_tgt, i0 + int(chunk_size))
        t_sub = t_idx[i0:i1]
        t_pts = pts[t_sub]
        disp = t_pts[:, None, :] - pts[None, :, :]
        if exclude_self:
            self_mask = t_sub[:, None] == np.arange(n_src, dtype=np.int64)[None, :]
            if np.any(self_mask):
                disp[self_mask, :] = 1.0
            g_blk = pde.kernel_eval(disp)
            if np.any(self_mask):
                if dc == 1:
                    g_blk[self_mask] = 0.0
                else:
                    g_blk[self_mask, :, :] = 0.0
        else:
            g_blk = pde.kernel_eval(disp)

        if dc == 1:
            out[i0:i1] = g_blk @ chg
        else:
            nt = i1 - i0
            out[i0:i1] = (
                g_blk.transpose(0, 2, 1, 3).reshape(nt * dc, n_src * dc)
                @ chg.reshape(n_src * dc)
            ).reshape(nt, dc)

    elapsed = time.perf_counter() - t0
    est_full = elapsed * (float(n_src) / max(float(n_tgt), 1.0))
    return DirectEvalResult(
        potential=out,
        target_indices=t_idx,
        elapsed_s=elapsed,
        estimated_full_n_s=est_full,
    )

@dataclass(frozen=True)
class NonClassicalFMMResult:
    """End-to-end potential and full cost/accuracy breakdown for a 3D FMM solve."""

    method: str
    pde_name: str
    potential: np.ndarray
    setup_s: float
    near_s: float
    far_s: float
    total_s: float
    n_basis: int
    m2l_flops: int
    order: int
    n_points: int
    nlevels: int
    extra: dict[str, Any] | None = None
