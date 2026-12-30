# SPDX-License-Identifier: MIT
"""Uniform-grid geometry setup, lender reach, and connected-sample queries."""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg as sla
from scipy.ndimage import label as ndimage_label
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core.basis import (
    _DEG_OFFS,
    _NEIGHBOR_OFFSETS_26,
    _SUB_NODES_64_IDX,
    _eval_interpolated_basis_on_leaf,
    _leaf_interpolation_matrix,
    _rho_bernstein,
    eval_legendre_product_basis,
    roberts_r3_sequence,
)
from volumential.fmm.cutcell_local_fit._normal_hybrid import fast_inside_indicator
from volumential.fmm.cutcell_local_fit.local_fit import (
    CutCellFitRecord,
    CutPieceGeometry,
    _certify_simple_connectivity,
    filter_connected_samples,
)
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D
from volumential.mesh._uniform_boxes import (
    BOX_NODES as _BOX_NODES,
    NODES_PER_BOX as _NODES_PER_BOX,
    UNIT_NODES as _UNIT_NODES,
    Q as _Q,
    tensor_points as _tensor_points,
)


@dataclass(frozen=True)
class LenderReachData:
    """Geometry-only reach numbers ``r_l(K, j)`` and ``R_n(K, j)`` for tiny leaf
    ``K``."""

    leaf_index: int
    candidate_lenders: np.ndarray
    candidate_degrees: np.ndarray
    r_l: np.ndarray
    r_cum: np.ndarray


def _compute_lender_reach(
    leaf_idx: int, leaf_lower: np.ndarray, leaf_h: float, piece: CutPieceGeometry,
    outside_points: np.ndarray, outside_depths: np.ndarray,
    candidate_lenders: Sequence[int],
    fits: Sequence[CutCellFitRecord | None], *, n_inside_points: int = 16,
) -> LenderReachData:
    cands = [int(j) for j in candidate_lenders if fits[int(j)] is not None]
    n_cand = len(cands)
    r_l, r_cum = np.zeros((n_cand, 13)), np.zeros((n_cand, 13))
    c_degs = np.array(
        [f.degree for f in (fits[j] for j in cands) if f is not None], dtype=np.int64
    )
    y_in = piece.points[np.unique(np.linspace(
        0, len(piece.points) - 1, n_inside_points
    ).astype(np.int64))] if len(piece.points) else np.zeros((0, 3))
    y_out, d_out = np.asarray(
        outside_points, dtype=np.float64
    ).reshape(-1, 3), np.asarray(outside_depths, dtype=np.float64).reshape(-1)
    h2 = float(leaf_h) ** 2
    weights = np.concatenate([
        np.full(len(y_in), h2),
        h2 * (_rho_bernstein(np.abs(d_out) / float(leaf_h)) ** -16.0)
    ])
    if len(weights) == 0 or n_cand == 0:
        return LenderReachData(
            leaf_idx, np.asarray(cands, dtype=np.int64), c_degs, r_l, r_cum
        )

    for c_idx, j in enumerate(cands):
        fj = fits[j]
        assert fj is not None
        dj, rjt = fj.degree, fj.r_tri.T
        blocks = []
        if len(y_in):
            e_in = _eval_interpolated_basis_on_leaf(
                y_in, leaf_lower, leaf_h, fj.box_lower, fj.box_upper, dj
            )
            if j == leaf_idx and fj.node_correction_high is not None:
                e_in = e_in.copy()
                e_in[:, fj.high_axis_mask] += _leaf_interpolation_matrix(
                    leaf_lower, leaf_h, y_in
                ) @ fj.node_correction_high
            blocks.append(sla.solve_triangular(
                rjt, e_in.T, lower=True, check_finite=False
            ).T)
        if len(y_out):
            blocks.append(sla.solve_triangular(
                rjt,
                eval_legendre_product_basis(y_out, fj.box_lower, fj.box_upper, dj).T,
                lower=True, check_finite=False
            ).T)
        phi_all = np.concatenate(blocks, axis=0)
        r2 = np.add.reduceat(phi_all * phi_all, _DEG_OFFS[: dj + 1], axis=1)
        r_l[c_idx, : dj + 1] = np.max(weights[:, None] * np.sqrt(r2), axis=0)
        r_cum[c_idx, : dj + 1] = np.max(
            weights[:, None] * np.sqrt(np.cumsum(r2, axis=1)), axis=0
        )
    return LenderReachData(
        leaf_idx, np.asarray(cands, dtype=np.int64), c_degs, r_l, r_cum
    )


def select_lender_and_degree(
    reach: LenderReachData, a_by_leaf: Sequence[np.ndarray | None],
    sig_by_leaf: np.ndarray,
    sw_by_leaf: np.ndarray, *, min_degree: int = 3, tie_rel_tol: float = 1.0e-6,
) -> tuple[int, int, float]:
    """Choose ``(lender_leaf, degree, cost)`` for a tiny leaf AT the borrowing leaf.
    """
    best_cost, best_lender, best_deg = math.inf, reach.leaf_index, min_degree
    for c_idx, j_raw in enumerate(reach.candidate_lenders):
        j = int(j_raw)
        if (a_j := a_by_leaf[j]) is None:
            continue
        dj, sig_j, sw_j = int(
            reach.candidate_degrees[c_idx]
        ), float(sig_by_leaf[j]), float(sw_by_leaf[j])
        sig2 = sig_j * sig_j
        t_amp = np.where(
            a_j[: dj + 1] > 4.0 * sig2,
            np.sqrt(np.maximum(a_j[: dj + 1] - sig2, 0.0)), 0.0
        )
        rl_j, rn_j = reach.r_l[c_idx, : dj + 1], reach.r_cum[c_idx, : dj + 1]
        r_prev = float(rl_j[dj - 1]) if dj >= 1 else 0.0
        u_tail = math.sqrt(max(sig2 - sw_j * sw_j, 0.0)) * float(rl_j[dj]) * max(
            1.0, float(rl_j[dj]) / r_prev if r_prev > 0.0 else 1.0
        )
        terms = t_amp * rl_j
        dropped = np.cumsum(terms[::-1])[::-1] - terms
        for n in range(dj, min_degree - 1, -1):
            cost = float(dropped[n]) + sig_j * float(rn_j[n]) + u_tail
            if cost < best_cost * (1.0 - tie_rel_tol):
                best_cost, best_lender, best_deg = cost, j, n
    return best_lender, best_deg, best_cost


def _grid_flat_key(ijk: np.ndarray, margin: int, grid_n: int) -> np.ndarray:
    j = np.asarray(ijk, dtype=np.int64) + margin
    return (j[..., 0] * grid_n + j[..., 1]) * grid_n + j[..., 2]


def _classify_uniform_grid(
    surface: ParametricSurface3D, n_per_axis: int, margin: int, h: float,
    origin: np.ndarray,
    sample_spacing: float, sample_normals: np.ndarray,
) -> tuple[Any, ...]:
    grid_n = n_per_axis + 2 * margin
    coords = np.arange(-margin, n_per_axis + margin, dtype=np.int64)
    gi, gj, gk = np.meshgrid(coords, coords, coords, indexing="ij")
    all_ijk = np.stack([gi.ravel(), gj.ravel(), gk.ravel()], axis=1)
    all_lo = origin[None, :] + h * all_ijk
    if surface.kind == "star":
        c_depth = surface.eval_inside_indicator(
            all_lo + 0.5 * h, sample_spacing=sample_spacing
        )
        reach_r = (0.5 * math.sqrt(3.0) / max(
            float(sla.svdvals(surface.linear_map)[-1]), 0.1
        ) + 0.25) * h
    else:
        c_depth = fast_inside_indicator(
            surface, all_lo + 0.5 * h, sample_spacing=sample_spacing,
            sample_normals=sample_normals
        )
        reach_r = (0.5 * math.sqrt(3.0) + 1.0e-9) * h
    cls = np.where(c_depth > 0.0, 2, 0).astype(np.int8)
    assert surface._sample_points is not None
    has_wall = np.zeros(len(all_ijk), dtype=bool)
    has_wall[_grid_flat_key(
        np.floor((surface._sample_points - origin[None, :]) / h).astype(np.int64),
        margin, grid_n
    )] = True
    near = np.union1d(
        np.flatnonzero(np.abs(c_depth) < reach_r), np.flatnonzero(has_wall)
    )

    lat_9, inside_mask = _tensor_points(np.linspace(0.0, 1.0, 9)), np.repeat(
        (cls == 2)[:, None], _NODES_PER_BOX, axis=1
    )
    body_scale = max(float(np.max(c_depth)), 0.5 * h)
    for st in range(0, len(near), 256):
        b = near[st : st + 256]
        d_nod = fast_inside_indicator(
            surface,
            (all_lo[b][:, None, :] + h * _BOX_NODES[None, :, :]).reshape(-1, 3),
            sample_spacing=sample_spacing, sample_normals=sample_normals
        ).reshape(len(b), _NODES_PER_BOX)
        d_lat = fast_inside_indicator(
            surface, (all_lo[b][:, None, :] + h * lat_9[None, :, :]).reshape(-1, 3),
            sample_spacing=sample_spacing, sample_normals=sample_normals
        ).reshape(len(b), len(lat_9))
        inside_mask[b] = d_nod >= 0.0
        body_scale = max(body_scale, float(np.max(d_nod)))
        mn, mx = np.minimum(
            d_nod.min(axis=1), d_lat.min(axis=1)
        ), np.maximum(d_nod.max(axis=1), d_lat.max(axis=1))
        cls[b] = np.where(
            has_wall[b] | ((mn < 0.0) & (mx > 0.0)), 1, np.where(mx > 0.0, 2, 0)
        )

    inner_ids, cut_ids = np.flatnonzero(cls == 2), np.flatnonzero(cls == 1)
    g2a = np.full(len(all_ijk), -1, dtype=np.int64)
    g2a[inner_ids], g2a[cut_ids] = (
        np.arange(len(inner_ids)), len(inner_ids) + np.arange(len(cut_ids))
    )
    return (
        all_ijk, all_lo, cls, c_depth, body_scale, inner_ids, cut_ids, g2a,
        np.concatenate([all_ijk[inner_ids], all_ijk[cut_ids]]),
        np.concatenate([all_lo[inner_ids], all_lo[cut_ids]]),
        np.concatenate([inside_mask[inner_ids], inside_mask[cut_ids]]),
    )


def _collect_r3_neighborhood_impl(
    ext: Any, cut_indices: Sequence[int]
) -> set[int]:
    g2c = np.full(ext._grid_n**3, -1, dtype=np.int64)
    g2c[ext.cut_grid_ids] = np.arange(len(ext.cut_grid_ids), dtype=np.int64)
    min_c, max_c = -ext.margin, ext.n_per_axis + ext.margin - 1
    offs = np.array(
        [
            (dx, dy, dz)
            for dx in range(-2, 3)
            for dy in range(-2, 3)
            for dz in range(-2, 3)
        ],
        dtype=np.int64,
    )
    cut_ijk = ext._active_ijk[ext.n_inner :]
    needed: set[int] = set()
    for k in cut_indices:
        nbr = cut_ijk[int(k)][None, :] + offs
        in_b = np.all((nbr >= min_c) & (nbr <= max_c), axis=1)
        c_ids = g2c[_grid_flat_key(nbr[in_b], ext.margin, ext._grid_n)]
        needed.update(int(cid) for cid in c_ids[c_ids >= 0])
    return needed


def _build_cut_cell_r3_samples_impl(
    ext: Any, *, workers: int = 1, cut_subset: set[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    cut_lo = ext._active_lo[ext.n_inner :]
    n_cut, r3_u = len(cut_lo), roberts_r3_sequence(ext.cut_cell_samples)
    targets = range(n_cut) if cut_subset is None else sorted(cut_subset)
    chunks = [np.zeros((0, 3), dtype=np.float64) for _ in range(n_cut)]

    def _one(k: int) -> tuple[int, np.ndarray]:
        cand = cut_lo[k][None, :] + ext.h * r3_u
        ind = fast_inside_indicator(
            ext.surface, cand, sample_spacing=ext.sample_spacing,
            sample_normals=ext._sample_normals,
        )
        return k, cand[ind >= 0.0]

    if workers > 1 and len(targets) > 4:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for k, pk in pool.map(_one, targets):
                chunks[k] = pk
    else:
        for k in targets:
            _, chunks[k] = _one(k)
    offs = np.concatenate([[0], np.cumsum([len(c) for c in chunks])])
    return (np.concatenate(chunks, axis=0) if offs[-1] else np.zeros((0, 3))), offs


def _active_lattice_in_box(
    ext: Any, box_lo: np.ndarray, box_hi: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray] | None:
    x_axes, c_axes, l_axes = [], [], []
    origin, h, margin, grid_n = ext.origin, ext.h, ext.margin, ext._grid_n
    for a in range(3):
        c0 = max(math.floor((box_lo[a] - origin[a]) / h) - 1, -margin)
        c1 = min(
            math.floor((box_hi[a] - origin[a]) / h) + 1,
            ext.n_per_axis + margin - 1,
        )
        if c1 < c0:
            return None
        ca = np.arange(c0, c1 + 1, dtype=np.int64)
        z = origin[a] + h * (ca[:, None] + _UNIT_NODES[None, :])
        keep = (z >= box_lo[a]) & (z <= box_hi[a])
        if not keep.any():
            return None
        x_axes.append(z[keep])
        c_axes.append(np.repeat(ca, _Q).reshape(-1, _Q)[keep])
        l_axes.append(np.tile(np.arange(_Q, dtype=np.int64), (len(ca), 1))[keep])
    ci, cj, ck = np.meshgrid(*c_axes, indexing="ij")
    li, lj, lk = np.meshgrid(*l_axes, indexing="ij")
    flat_k = ((ci + margin) * grid_n + (cj + margin)) * grid_n + (ck + margin)
    act = ext._grid_to_active[flat_k]
    used = act >= 0
    flat_n = np.where(used, act * _NODES_PER_BOX + (li * _Q + lj) * _Q + lk, -1)
    used[used] = ext.active_inside.reshape(-1)[flat_n[used]]
    return (x_axes, act, used, flat_n) if used.any() else None


def _connected_oversampled_samples_impl(
    ext: Any, cut_idx: int, piece: CutPieceGeometry,
    box_lo: np.ndarray, box_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    origin, h, margin, grid_n = ext.origin, ext.h, ext.margin, ext._grid_n
    c_mins = np.array(
        [max(
            math.floor((box_lo[a] - origin[a]) / h) - 1, -margin
        ) for a in range(3)],
        dtype=np.int64,
    )
    c_maxs = np.array(
        [
            min(
                math.floor((box_hi[a] - origin[a]) / h) + 1,
                ext.n_per_axis + margin - 1,
            )
            for a in range(3)
        ],
        dtype=np.int64,
    )
    if (c_maxs < c_mins).any():
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3))
    gi, gj, gk = np.meshgrid(
        *(np.arange(c_mins[a], c_maxs[a] + 1) for a in range(3)), indexing="ij"
    )
    fk = ((gi.ravel() + margin) * grid_n + (gj.ravel() + margin)) * grid_n
    act_rows = ext._grid_to_active[fk + (gk.ravel() + margin)]
    act_rows = act_rows[act_rows >= 0]
    idx_p, xyz_p, cut_base = [], [], ext.n_inner * _NODES_PER_BOX
    for ar in act_rows:
        ai = int(ar)
        if ai < ext.n_inner:
            pts = ext._active_lo[ai][None, :] + h * _BOX_NODES
            base = ai * _NODES_PER_BOX
        else:
            s0 = int(ext._cut_sample_starts[ai - ext.n_inner])
            s1 = int(ext._cut_sample_ends[ai - ext.n_inner])
            if s1 <= s0:
                continue
            pts, base = ext._cut_sample_coords[s0:s1], cut_base + s0
        in_box = np.all((pts >= box_lo[None, :]) & (pts <= box_hi[None, :]), axis=1)
        if len(loc := np.flatnonzero(in_box)):
            idx_p.append(base + loc)
            xyz_p.append(pts[loc])
    if not idx_p:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3))
    indices, coords = np.concatenate(idx_p), np.concatenate(xyz_p, axis=0)
    if len(coords) < 2:
        return indices, coords

    def _fast_in(x: np.ndarray) -> np.ndarray:
        return (
            fast_inside_indicator(
                ext.surface, x, sample_spacing=ext.sample_spacing,
                sample_normals=ext._sample_normals,
            )
            >= 0.0
        )

    if _certify_simple_connectivity(
        piece, box_lo, box_hi, ext.surface, ext._sample_normals, _fast_in
    ):
        return indices, coords
    if ext.connected_sample_mode == "graph":
        keep, _ = filter_connected_samples(
            coords, piece, _fast_in, surface=ext.surface,
            sample_normals=ext._sample_normals, box_bounds=(box_lo, box_hi),
            fast_bypass=False,
        )
        return indices[keep], coords[keep]

    lat = _active_lattice_in_box(ext, box_lo, box_hi)
    if lat is None:
        return indices, coords
    x_axes, l_act, used, _ = lat
    lbl_res = ndimage_label(used, np.ones((3, 3, 3), dtype=np.int8))
    assert isinstance(lbl_res, tuple)
    parts, n_parts = np.asarray(lbl_res[0], dtype=np.int64), int(lbl_res[1])
    if n_parts <= 1:
        return indices, coords
    ii, jj, kk = np.nonzero(used)
    lat_xyz = np.stack([x_axes[0][ii], x_axes[1][jj], x_axes[2][kk]], axis=1)
    lat_lbl = parts[ii, jj, kk]
    own_c = np.bincount(
        parts[used & (l_act == ext.n_inner + cut_idx)], minlength=n_parts + 1
    )[1:]
    if own_c.any():
        keep_p = 1 + int(np.argmax(own_c))
    else:
        d2 = np.sum((lat_xyz - piece.centroid[None, :]) ** 2, axis=1)
        keep_p = int(lat_lbl[int(np.argmin(d2))])
    keep_m = lat_lbl[cKDTree(lat_xyz).query(coords)[1]] == keep_p
    return indices[keep_m], coords[keep_m]


def _connected_inside_nodes_impl(
    ext: Any, cut_idx: int, piece: CutPieceGeometry,
    box_lo: np.ndarray, box_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    lat = _active_lattice_in_box(ext, box_lo, box_hi)
    if lat is None:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3))
    x_axes, act_rows, used, flat_num = lat
    lbl_res = ndimage_label(used, np.ones((3, 3, 3), dtype=np.int8))
    assert isinstance(lbl_res, tuple)
    parts, n_parts = np.asarray(lbl_res[0], dtype=np.int64), int(lbl_res[1])
    if n_parts > 1:
        own_c = np.bincount(
            parts[used & (act_rows == ext.n_inner + cut_idx)],
            minlength=n_parts + 1,
        )[1:]
        if own_c.any():
            keep_p = 1 + int(np.argmax(own_c))
        else:
            gx, gy, gz = np.meshgrid(*x_axes, indexing="ij")
            d2 = (
                (gx - piece.centroid[0]) ** 2
                + (gy - piece.centroid[1]) ** 2
                + (gz - piece.centroid[2]) ** 2
            )
            keep_p = int(parts.ravel()[int(np.argmin(np.where(used, d2, math.inf)))])
        used &= parts == keep_p
    ii, jj, kk = np.nonzero(used)
    xyz = np.stack([x_axes[0][ii], x_axes[1][jj], x_axes[2][kk]], axis=1)
    return flat_num[ii, jj, kk].astype(np.int64), xyz


def _build_outside_layer_impl(
    ext: Any, all_ijk: np.ndarray, all_lo: np.ndarray,
    cls: np.ndarray, center_depth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    surf = ext.surface
    assert surf._sample_points is not None and surf._sample_tree is not None
    h, delta, sp = ext.h, ext.outside_layer_width, ext.sample_spacing
    rad_out = (0.5 * math.sqrt(3.0) + delta + 1.0) * h + sp
    out_cand = np.flatnonzero((cls == 0) & (np.abs(center_depth) < rad_out))
    g2c = np.full(len(all_ijk), -1, dtype=np.int64)
    g2c[ext.cut_grid_ids] = np.arange(len(ext.cut_grid_ids), dtype=np.int64)
    min_c, max_c = -ext.margin, ext.n_per_axis + ext.margin - 1
    cut_lo = ext._active_lo[ext.n_inner :]
    sel_grid, sel_donor = [], []
    q_rad = (0.5 * math.sqrt(3.0) + delta) * h + sp
    for gid in out_cand:
        lo_g, ijk_g = all_lo[gid], all_ijk[gid]
        ctr_g = lo_g + 0.5 * h
        near_s = surf._sample_tree.query_ball_point(ctr_g, q_rad)
        donor, within_d = -1, False
        if near_s:
            pts_s = surf._sample_points[near_s]
            box_d = np.maximum(np.maximum(lo_g - pts_s, pts_s - (lo_g + h)), 0.0)
            dist = np.linalg.norm(box_d, axis=1)
            if float(dist[km := int(np.argmin(dist))]) < delta * h:
                within_d = True
                c_ijk = np.floor((pts_s[km] - ext.origin) / h).astype(np.int64)
                if np.all((c_ijk >= min_c) & (c_ijk <= max_c)):
                    donor = int(g2c[int(_grid_flat_key(
                        c_ijk, ext.margin, ext._grid_n
                    ))])
        nbr_ijk = ijk_g[None, :] + _NEIGHBOR_OFFSETS_26
        in_b = np.all((nbr_ijk >= min_c) & (nbr_ijk <= max_c), axis=1)
        nbr_k = _grid_flat_key(nbr_ijk[in_b], ext.margin, ext._grid_n)
        if not (within_d or bool(np.any(cls[nbr_k] > 0))):
            continue
        if donor < 0:
            nc = g2c[nbr_k]
            nc = nc[nc >= 0]
            if len(nc):
                donor = int(nc[int(np.argmax(ext.volumes[nc]))])
            elif near_s:
                d2c = np.sum((cut_lo + 0.5 * h - ctr_g[None, :]) ** 2, axis=1)
                donor = int(np.argmin(d2c))
            else:
                continue
        sel_grid.append(int(gid))
        sel_donor.append(donor)
    return np.asarray(sel_grid, dtype=np.int64), np.asarray(
        sel_donor, dtype=np.int64
    )


def _build_cut_neighbors_impl(ext: Any) -> list[np.ndarray]:
    g2c = np.full(ext._grid_n**3, -1, dtype=np.int64)
    g2c[ext.cut_grid_ids] = np.arange(len(ext.cut_grid_ids), dtype=np.int64)
    min_c, max_c = -ext.margin, ext.n_per_axis + ext.margin - 1
    cut_ijk = ext._active_ijk[ext.n_inner :]
    out = []
    for k in range(len(ext.cut_grid_ids)):
        nbr = cut_ijk[k][None, :] + _NEIGHBOR_OFFSETS_26
        in_b = np.all((nbr >= min_c) & (nbr <= max_c), axis=1)
        c_ids = g2c[_grid_flat_key(nbr[in_b], ext.margin, ext._grid_n)]
        out.append(np.sort(c_ids[c_ids >= 0]))
    return out


def _precompute_tiny_reach_impl(ext: Any) -> dict[int, LenderReachData]:
    reach_map, sub_bn = {}, _BOX_NODES[_SUB_NODES_64_IDX]
    for k_raw in ext.tiny_indices:
        k = int(k_raw)
        crows = np.flatnonzero(ext.layer_donor_cut == k)
        if len(crows):
            z_out = (
                ext.filled_lo[ext.n_inner + crows][:, None, :]
                + ext.h * sub_bn[None, :, :]
            ).reshape(-1, 3)
            d_out = ext.surface.find_foot_points(
                z_out, sample_spacing=ext.sample_spacing
            ).depth
            keep = (d_out < 0.0) & (d_out > -0.3 * ext.h)
            z_out, d_out = z_out[keep], d_out[keep]
        else:
            z_out, d_out = np.zeros((0, 3)), np.zeros(0)
        cands = ([k] if ext.fits[k] is not None else []) + [
            int(j) for j in ext.neighbor_cuts[k] if ext.fits[int(j)] is not None
        ]
        reach_map[k] = _compute_lender_reach(
            k, ext._active_lo[ext.n_inner + k], ext.h,
            ext.pieces[k], z_out, d_out, cands, ext.fits,
        )
    return reach_map
