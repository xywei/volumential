# SPDX-License-Identifier: MIT
"""Uniform-grid geometry setup, lender reach, and connected-sample queries.

Implements tiny-leaf reach precomputation and lender selection, uniform-grid
leaf classification, interior Roberts ``R_3`` sample generation, connected
interior sample filtering, outside-layer donor assignment, and 26-neighbor
cut-leaf indexing for :class:`LocalCutCellExtension`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy import linalg as sla
from scipy.ndimage import label as ndimage_label
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.cutcell_local_fit._normal_hybrid import fast_inside_indicator
from volumential.fmm.cutcell_local_fit.basis import (
    _DEG_OFFS,
    _NEIGHBOR_OFFSETS_26,
    _SUB_NODES_64_IDX,
    _eval_interpolated_basis_on_leaf,
    _leaf_interpolation_matrix,
    _rho_bernstein,
    eval_legendre_product_basis,
    roberts_r3_sequence,
)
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
    ``K``.
    """

    leaf_index: int
    candidate_lenders: (
        np.ndarray
    )  # (n_cand,) cut-leaf indices, own fit first if available
    candidate_degrees: np.ndarray  # (n_cand,) N_j
    r_l: np.ndarray  # (n_cand, 13) reach per degree
    r_cum: np.ndarray  # (n_cand, 13) cumulative noise reach R_n


def _compute_lender_reach(
    leaf_idx: int,
    leaf_lower: np.ndarray,
    leaf_h: float,
    piece: CutPieceGeometry,
    outside_points: np.ndarray,
    outside_depths: np.ndarray,
    candidate_lenders: Sequence[int],
    fits: Sequence[CutCellFitRecord | None],
    *,
    n_inside_points: int = 16,
) -> LenderReachData:
    """Precompute geometry-only reach arrays ``r_l(K, j)`` and ``R_n(K, j)`` (Section
    4).
    """
    cands = [int(j) for j in candidate_lenders if fits[int(j)] is not None]
    n_cand = len(cands)
    r_l = np.zeros((n_cand, 13), dtype=np.float64)
    r_cum = np.zeros((n_cand, 13), dtype=np.float64)
    c_degs = np.array(
        [f.degree for f in (fits[j] for j in cands) if f is not None],
        dtype=np.int64,
    )

    if len(piece.points) > 0:
        in_idx = np.unique(
            np.linspace(0, len(piece.points) - 1, n_inside_points).astype(np.int64)
        )
        y_in = piece.points[in_idx]
    else:
        y_in = np.zeros((0, 3), dtype=np.float64)
    y_out = np.asarray(outside_points, dtype=np.float64).reshape(-1, 3)
    d_out = np.asarray(outside_depths, dtype=np.float64).reshape(-1)

    h2 = float(leaf_h) * float(leaf_h)
    w_in = np.full(len(y_in), h2, dtype=np.float64)
    w_out = h2 * (_rho_bernstein(np.abs(d_out) / float(leaf_h)) ** -16.0)
    weights = np.concatenate([w_in, w_out], axis=0)
    if len(weights) == 0 or n_cand == 0:
        return LenderReachData(
            leaf_index=leaf_idx,
            candidate_lenders=np.asarray(cands, dtype=np.int64),
            candidate_degrees=c_degs,
            r_l=r_l,
            r_cum=r_cum,
        )

    for c_idx, j in enumerate(cands):
        f_j = fits[j]
        assert f_j is not None
        deg_j = f_j.degree
        r_j_t = f_j.r_tri.T
        blocks: list[np.ndarray] = []
        if len(y_in) > 0:
            # Inside points MUST be read through K's 8^3 nodal interpolant
            e_in = _eval_interpolated_basis_on_leaf(
                y_in, leaf_lower, leaf_h, f_j.box_lower, f_j.box_upper, deg_j
            )
            if j == leaf_idx and f_j.node_correction_high is not None:
                a_in = _leaf_interpolation_matrix(leaf_lower, leaf_h, y_in)
                e_in = e_in.copy()
                e_in[:, f_j.high_axis_mask] += a_in @ f_j.node_correction_high
            blocks.append(
                sla.solve_triangular(r_j_t, e_in.T, lower=True, check_finite=False).T
            )
        if len(y_out) > 0:
            # Outside points read Phi directly
            e_out = eval_legendre_product_basis(
                y_out, f_j.box_lower, f_j.box_upper, deg_j
            )
            blocks.append(
                sla.solve_triangular(
                    r_j_t, e_out.T, lower=True, check_finite=False
                ).T
            )
        phi_all = np.concatenate(blocks, axis=0)
        offs = _DEG_OFFS[: deg_j + 1]
        r2 = np.add.reduceat(phi_all * phi_all, offs, axis=1)
        rl_pts = np.sqrt(r2)
        rn_pts = np.sqrt(np.cumsum(r2, axis=1))
        r_l[c_idx, : deg_j + 1] = np.max(weights[:, None] * rl_pts, axis=0)
        r_cum[c_idx, : deg_j + 1] = np.max(weights[:, None] * rn_pts, axis=0)

    return LenderReachData(
        leaf_index=leaf_idx,
        candidate_lenders=np.asarray(cands, dtype=np.int64),
        candidate_degrees=c_degs,
        r_l=r_l,
        r_cum=r_cum,
    )


def select_lender_and_degree(
    reach: LenderReachData,
    a_by_leaf: Sequence[np.ndarray | None],
    sig_by_leaf: np.ndarray,
    sw_by_leaf: np.ndarray,
    *,
    min_degree: int = 3,
    tie_rel_tol: float = 1.0e-6,
) -> tuple[int, int, float]:
    """Choose ``(lender_leaf, degree, cost)`` for a tiny leaf AT the borrowing leaf.

    Implements Section 4 Steps 4--5:

    .. math::

       c(K, j, n) = \\sum_{\\ell = n+1}^{N_j} t_\\ell r_\\ell(K, j)
                    + \\sigma_j R_n(K, j) + U_j,

    with :math:`t_\\ell = \\sqrt{a_\\ell - \\sigma_j^2}` for
    :math:`a_\\ell > 4\\sigma_j^2` else :math:`0`, and
    :math:`U_j = \\sqrt{\\max(\\sigma_j^2 - \\sigma_{w,j}^2, 0)}\\,
    r_{N_j}\\max(1, r_{N_j} / r_{N_j - 1})`.

    Crucially, the truncation degree :math:`n` is optimized *at the borrowing
    leaf* :math:`K` rather than taking the lender's own degree. Ties within
    relative ``1e-6`` prefer the leaf's own fit first, then candidate order,
    then the larger degree.
    """
    best_cost = math.inf
    best_lender = reach.leaf_index
    best_deg = min_degree

    for c_idx, j_raw in enumerate(reach.candidate_lenders):
        j = int(j_raw)
        a_j = a_by_leaf[j]
        if a_j is None:
            continue
        deg_j = int(reach.candidate_degrees[c_idx])
        sig_j = float(sig_by_leaf[j])
        sw_j = float(sw_by_leaf[j])
        sig2 = sig_j * sig_j

        t_amp = np.where(
            a_j[: deg_j + 1] > 4.0 * sig2,
            np.sqrt(np.maximum(a_j[: deg_j + 1] - sig2, 0.0)),
            0.0,
        )
        rl_j = reach.r_l[c_idx, : deg_j + 1]
        rn_j = reach.r_cum[c_idx, : deg_j + 1]
        r_prev = float(rl_j[deg_j - 1]) if deg_j >= 1 else 0.0
        ratio = float(rl_j[deg_j]) / r_prev if r_prev > 0.0 else 1.0
        u_tail = (
            math.sqrt(max(sig2 - sw_j * sw_j, 0.0))
            * float(rl_j[deg_j])
            * max(1.0, ratio)
        )
        terms = t_amp * rl_j
        dropped = np.cumsum(terms[::-1])[::-1] - terms

        for n in range(deg_j, min_degree - 1, -1):
            cost = float(dropped[n]) + sig_j * float(rn_j[n]) + u_tail
            if cost < best_cost * (1.0 - tie_rel_tol):
                best_cost = cost
                best_lender = j
                best_deg = n

    return best_lender, best_deg, best_cost


def _grid_flat_key(ijk: np.ndarray, margin: int, grid_n: int) -> np.ndarray:
    """Convert integer cell coordinates ``(..., 3)`` to flat grid index."""
    j = np.asarray(ijk, dtype=np.int64) + margin
    return (j[..., 0] * grid_n + j[..., 1]) * grid_n + j[..., 2]


def _classify_uniform_grid(
    surface: ParametricSurface3D,
    n_per_axis: int,
    margin: int,
    h: float,
    origin: np.ndarray,
    sample_spacing: float,
    sample_normals: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    float,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Classify uniform grid leaves into outside (0), cut (1), and inner (2)."""
    grid_n = n_per_axis + 2 * margin
    coords = np.arange(-margin, n_per_axis + margin, dtype=np.int64)
    gi, gj, gk = np.meshgrid(coords, coords, coords, indexing="ij")
    all_ijk = np.stack([gi.ravel(), gj.ravel(), gk.ravel()], axis=1)
    all_lo = origin[None, :] + h * all_ijk

    if surface.kind == "star":
        center_depth = surface.eval_inside_indicator(
            all_lo + 0.5 * h, sample_spacing=sample_spacing
        )
        # Conservative radius bound using linear_map singular values
        sv_min = float(sla.svdvals(surface.linear_map)[-1])
        reach_r = (0.5 * math.sqrt(3.0) / max(sv_min, 0.1) + 0.25) * h
        cls = np.where(center_depth > 0.0, 2, 0).astype(np.int8)
        near = np.flatnonzero(np.abs(center_depth) < reach_r)
    else:
        center_depth = fast_inside_indicator(
            surface,
            all_lo + 0.5 * h,
            sample_spacing=sample_spacing,
            sample_normals=sample_normals,
        )
        cls = np.where(center_depth > 0.0, 2, 0).astype(np.int8)
        reach_r = (0.5 * math.sqrt(3.0) + 1.0e-9) * h
        near = np.flatnonzero(np.abs(center_depth) < reach_r)

    assert surface._sample_points is not None
    s_ijk = np.floor((surface._sample_points - origin[None, :]) / h).astype(np.int64)
    has_wall = np.zeros(len(all_ijk), dtype=bool)
    has_wall[_grid_flat_key(s_ijk, margin, grid_n)] = True
    near = np.union1d(near, np.flatnonzero(has_wall))

    lat_9 = _tensor_points(np.linspace(0.0, 1.0, 9))
    inside_mask = np.repeat((cls == 2)[:, None], _NODES_PER_BOX, axis=1)
    body_scale = max(float(np.max(center_depth)), 0.5 * h)

    for start in range(0, len(near), 256):
        batch = near[start : start + 256]
        x_nod = (all_lo[batch][:, None, :] + h * _BOX_NODES[None, :, :]).reshape(
            -1, 3
        )
        d_nod = fast_inside_indicator(
            surface,
            x_nod,
            sample_spacing=sample_spacing,
            sample_normals=sample_normals,
        ).reshape(len(batch), _NODES_PER_BOX)
        x_lat = (all_lo[batch][:, None, :] + h * lat_9[None, :, :]).reshape(-1, 3)
        d_lat = fast_inside_indicator(
            surface,
            x_lat,
            sample_spacing=sample_spacing,
            sample_normals=sample_normals,
        ).reshape(len(batch), len(lat_9))
        inside_mask[batch] = d_nod >= 0.0
        body_scale = max(body_scale, float(np.max(d_nod)))
        mn = np.minimum(d_nod.min(axis=1), d_lat.min(axis=1))
        mx = np.maximum(d_nod.max(axis=1), d_lat.max(axis=1))
        cls[batch] = np.where(
            has_wall[batch] | ((mn < 0.0) & (mx > 0.0)),
            1,
            np.where(mx > 0.0, 2, 0),
        )

    inner_grid_ids = np.flatnonzero(cls == 2)
    cut_grid_ids = np.flatnonzero(cls == 1)
    n_inner = len(inner_grid_ids)
    n_cut = len(cut_grid_ids)

    # Build lookup from grid key to active row index (inner: 0..n_inner-1, cut:
    # n_inner..n_inner+n_cut-1)
    grid_to_active = np.full(len(all_ijk), -1, dtype=np.int64)
    grid_to_active[inner_grid_ids] = np.arange(n_inner, dtype=np.int64)
    grid_to_active[cut_grid_ids] = n_inner + np.arange(n_cut, dtype=np.int64)

    active_ijk = np.concatenate(
        [all_ijk[inner_grid_ids], all_ijk[cut_grid_ids]], axis=0
    )
    active_lo = np.concatenate(
        [all_lo[inner_grid_ids], all_lo[cut_grid_ids]], axis=0
    )
    active_inside = np.concatenate(
        [inside_mask[inner_grid_ids], inside_mask[cut_grid_ids]],
        axis=0,
    )
    return (
        all_ijk,
        all_lo,
        cls,
        center_depth,
        body_scale,
        inner_grid_ids,
        cut_grid_ids,
        grid_to_active,
        active_ijk,
        active_lo,
        active_inside,
    )


def _collect_r3_neighborhood_impl(
    cut_indices: Sequence[int],
    cut_grid_ids: np.ndarray,
    cut_ijk: np.ndarray,
    grid_n: int,
    margin: int,
    n_per_axis: int,
) -> set[int]:
    """Return cut-leaf indices within Chebyshev distance 2 of *cut_indices*."""
    n_cut = len(cut_grid_ids)
    grid_to_cut = np.full(grid_n**3, -1, dtype=np.int64)
    grid_to_cut[cut_grid_ids] = np.arange(n_cut, dtype=np.int64)
    min_c = -margin
    max_c = n_per_axis + margin - 1
    offs = np.array(
        [
            (dx, dy, dz)
            for dx in range(-2, 3)
            for dy in range(-2, 3)
            for dz in range(-2, 3)
        ],
        dtype=np.int64,
    )
    needed: set[int] = set()
    for k in cut_indices:
        nbr = cut_ijk[int(k)][None, :] + offs
        ok = np.all((nbr >= min_c) & (nbr <= max_c), axis=1)
        c_ids = grid_to_cut[_grid_flat_key(nbr[ok], margin, grid_n)]
        for cid in c_ids[c_ids >= 0]:
            needed.add(int(cid))
    return needed


def _build_cut_cell_r3_samples_impl(
    surface: ParametricSurface3D,
    cut_lo: np.ndarray,
    h: float,
    cut_cell_samples: int,
    sample_spacing: float,
    sample_normals: np.ndarray,
    *,
    workers: int = 1,
    cut_subset: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate interior Roberts ``R_3`` sample points for cut leaves."""
    n_cut = len(cut_lo)
    r3_unit = roberts_r3_sequence(cut_cell_samples)
    targets = range(n_cut) if cut_subset is None else sorted(cut_subset)
    chunks_by_k: list[np.ndarray] = [
        np.zeros((0, 3), dtype=np.float64) for _ in range(n_cut)
    ]

    def _sample_one_cut(k: int) -> tuple[int, np.ndarray]:
        cand = cut_lo[k][None, :] + h * r3_unit
        d_val = fast_inside_indicator(
            surface,
            cand,
            sample_spacing=sample_spacing,
            sample_normals=sample_normals,
        )
        return k, cand[d_val >= 0.0]

    if workers > 1 and len(targets) > 4:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for k, pts_k in pool.map(_sample_one_cut, targets):
                chunks_by_k[k] = pts_k
    else:
        for k in targets:
            _, chunks_by_k[k] = _sample_one_cut(k)

    offsets = np.zeros(n_cut + 1, dtype=np.int64)
    for k, pts_k in enumerate(chunks_by_k):
        offsets[k + 1] = offsets[k] + len(pts_k)
    if offsets[-1] == 0:
        return np.zeros((0, 3), dtype=np.float64), offsets
    return np.concatenate(chunks_by_k, axis=0), offsets


def _connected_oversampled_samples_impl(
    cut_idx: int,
    piece: CutPieceGeometry,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    *,
    origin: np.ndarray,
    h: float,
    margin: int,
    n_per_axis: int,
    grid_n: int,
    n_inner: int,
    grid_to_active: np.ndarray,
    active_lo: np.ndarray,
    active_inside: np.ndarray,
    cut_sample_coords: np.ndarray,
    cut_sample_starts: np.ndarray,
    cut_sample_ends: np.ndarray,
    surface: ParametricSurface3D,
    sample_spacing: float,
    sample_normals: np.ndarray,
    connected_sample_mode: Literal["lattice", "graph"],
) -> tuple[np.ndarray, np.ndarray]:
    """Collect connected interior samples (inner Gauss nodes + cut ``R_3``
    points) inside ``[box_lo, box_hi]``.
    """
    c_mins = np.empty(3, dtype=np.int64)
    c_maxs = np.empty(3, dtype=np.int64)
    for a in range(3):
        c_mins[a] = max(math.floor((box_lo[a] - origin[a]) / h) - 1, -margin)
        c_maxs[a] = min(
            math.floor((box_hi[a] - origin[a]) / h) + 1,
            n_per_axis + margin - 1,
        )
        if c_maxs[a] < c_mins[a]:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)

    r0 = np.arange(c_mins[0], c_maxs[0] + 1, dtype=np.int64)
    r1 = np.arange(c_mins[1], c_maxs[1] + 1, dtype=np.int64)
    r2 = np.arange(c_mins[2], c_maxs[2] + 1, dtype=np.int64)
    gi, gj, gk = np.meshgrid(r0, r1, r2, indexing="ij")
    g_keys = (
        (gi.ravel() + margin) * grid_n + (gj.ravel() + margin)
    ) * grid_n + (gk.ravel() + margin)
    act_rows = grid_to_active[g_keys]
    act_rows = act_rows[act_rows >= 0]
    if len(act_rows) == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)

    idx_parts: list[np.ndarray] = []
    xyz_parts: list[np.ndarray] = []
    cut_base = n_inner * _NODES_PER_BOX
    for act_row_raw in act_rows:
        act_row = int(act_row_raw)
        if act_row < n_inner:
            pts = active_lo[act_row][None, :] + h * _BOX_NODES
            in_box = np.all(
                (pts >= box_lo[None, :]) & (pts <= box_hi[None, :]), axis=1
            )
            loc = np.flatnonzero(in_box)
            if len(loc) > 0:
                idx_parts.append(act_row * _NODES_PER_BOX + loc)
                xyz_parts.append(pts[loc])
        else:
            c_id = act_row - n_inner
            s0 = int(cut_sample_starts[c_id])
            s1 = int(cut_sample_ends[c_id])
            if s1 <= s0:
                continue
            pts = cut_sample_coords[s0:s1]
            in_box = np.all(
                (pts >= box_lo[None, :]) & (pts <= box_hi[None, :]), axis=1
            )
            loc = np.flatnonzero(in_box)
            if len(loc) > 0:
                idx_parts.append(cut_base + s0 + loc)
                xyz_parts.append(pts[loc])

    if not idx_parts:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)

    indices = np.concatenate(idx_parts)
    coords = np.concatenate(xyz_parts, axis=0)
    if len(coords) < 2:
        return indices, coords

    def _fast_in(x: np.ndarray) -> np.ndarray:
        return (
            fast_inside_indicator(
                surface,
                x,
                sample_spacing=sample_spacing,
                sample_normals=sample_normals,
            )
            >= 0.0
        )

    # Fast O(1) transverse monotone-graph bypass on provably smooth windows
    if _certify_simple_connectivity(
        piece, box_lo, box_hi, surface, sample_normals, _fast_in
    ):
        return indices, coords

    if connected_sample_mode == "graph":
        keep, _ = filter_connected_samples(
            coords,
            piece,
            _fast_in,
            surface=surface,
            sample_normals=sample_normals,
            box_bounds=(box_lo, box_hi),
            fast_bypass=False,
        )
        return indices[keep], coords[keep]

    # Lattice-based connected-component filter (fast on smooth bodies)
    x_axes: list[np.ndarray] = []
    cell_axes: list[np.ndarray] = []
    loc_axes: list[np.ndarray] = []
    for a in range(3):
        c_arr = np.arange(c_mins[a], c_maxs[a] + 1, dtype=np.int64)
        z = origin[a] + h * (c_arr[:, None] + _UNIT_NODES[None, :])
        keep_a = (z >= box_lo[a]) & (z <= box_hi[a])
        if not keep_a.any():
            return indices, coords
        x_axes.append(z[keep_a])
        cell_axes.append(np.repeat(c_arr, _Q).reshape(-1, _Q)[keep_a])
        loc_axes.append(
            np.tile(np.arange(_Q, dtype=np.int64), (len(c_arr), 1))[keep_a]
        )

    ci, cj, ck = np.meshgrid(
        cell_axes[0], cell_axes[1], cell_axes[2], indexing="ij"
    )
    li, lj, lk = np.meshgrid(loc_axes[0], loc_axes[1], loc_axes[2], indexing="ij")
    l_keys = ((ci + margin) * grid_n + (cj + margin)) * grid_n + (ck + margin)
    l_act = grid_to_active[l_keys]
    l_loc = (li * _Q + lj) * _Q + lk
    used = l_act >= 0
    flat_num = np.where(used, l_act * _NODES_PER_BOX + l_loc, -1)
    used[used] = active_inside.reshape(-1)[flat_num[used]]
    if not used.any():
        return indices, coords

    lbl_res = ndimage_label(used, np.ones((3, 3, 3), dtype=np.int8))
    assert isinstance(lbl_res, tuple)
    parts = np.asarray(lbl_res[0], dtype=np.int64)
    n_parts = int(lbl_res[1])
    if n_parts <= 1:
        return indices, coords

    own_row = n_inner + cut_idx
    own_counts = np.bincount(
        parts[used & (l_act == own_row)], minlength=n_parts + 1
    )[1:]
    ii, jj, kk = np.nonzero(used)
    lat_xyz = np.stack([x_axes[0][ii], x_axes[1][jj], x_axes[2][kk]], axis=1)
    lat_lbl = parts[ii, jj, kk]
    if own_counts.any():
        keep_part = 1 + int(np.argmax(own_counts))
    else:
        d2 = np.sum((lat_xyz - piece.centroid[None, :]) ** 2, axis=1)
        keep_part = int(lat_lbl[int(np.argmin(d2))])
    _, nn_lat = cKDTree(lat_xyz).query(coords)
    keep_mask = lat_lbl[nn_lat] == keep_part
    return indices[keep_mask], coords[keep_mask]


def _connected_inside_nodes_impl(
    cut_idx: int,
    piece: CutPieceGeometry,
    box_lo: np.ndarray,
    box_hi: np.ndarray,
    *,
    origin: np.ndarray,
    h: float,
    margin: int,
    n_per_axis: int,
    grid_n: int,
    n_inner: int,
    grid_to_active: np.ndarray,
    active_inside: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Collect inside Gauss nodes in ``[box_lo, box_hi]`` linked to *piece*."""
    x_axes: list[np.ndarray] = []
    cell_axes: list[np.ndarray] = []
    loc_axes: list[np.ndarray] = []
    for a in range(3):
        c_min = max(math.floor((box_lo[a] - origin[a]) / h) - 1, -margin)
        c_max = min(
            math.floor((box_hi[a] - origin[a]) / h) + 1,
            n_per_axis + margin - 1,
        )
        if c_max < c_min:
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)
        c_arr = np.arange(c_min, c_max + 1, dtype=np.int64)
        z = origin[a] + h * (c_arr[:, None] + _UNIT_NODES[None, :])
        keep = (z >= box_lo[a]) & (z <= box_hi[a])
        if not keep.any():
            return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)
        x_axes.append(z[keep])
        cell_axes.append(np.repeat(c_arr, _Q).reshape(-1, _Q)[keep])
        loc_axes.append(
            np.tile(np.arange(_Q, dtype=np.int64), (len(c_arr), 1))[keep]
        )

    ci, cj, ck = np.meshgrid(
        cell_axes[0], cell_axes[1], cell_axes[2], indexing="ij"
    )
    li, lj, lk = np.meshgrid(loc_axes[0], loc_axes[1], loc_axes[2], indexing="ij")
    g_keys = ((ci + margin) * grid_n + (cj + margin)) * grid_n + (ck + margin)
    act_rows = grid_to_active[g_keys]
    loc_idx = (li * _Q + lj) * _Q + lk
    used = act_rows >= 0
    flat_num = np.where(used, act_rows * _NODES_PER_BOX + loc_idx, -1)
    used[used] = active_inside.reshape(-1)[flat_num[used]]
    if not used.any():
        return np.zeros(0, dtype=np.int64), np.zeros((0, 3), dtype=np.float64)

    lbl_res = ndimage_label(used, np.ones((3, 3, 3), dtype=np.int8))
    assert isinstance(lbl_res, tuple)
    parts = np.asarray(lbl_res[0], dtype=np.int64)
    n_parts = int(lbl_res[1])
    if n_parts > 1:
        own_row = n_inner + cut_idx
        own_counts = np.bincount(
            parts[used & (act_rows == own_row)], minlength=n_parts + 1
        )[1:]
        if own_counts.any():
            keep_part = 1 + int(np.argmax(own_counts))
        else:
            gx, gy, gz = np.meshgrid(x_axes[0], x_axes[1], x_axes[2], indexing="ij")
            d2 = (
                (gx - piece.centroid[0]) ** 2
                + (gy - piece.centroid[1]) ** 2
                + (gz - piece.centroid[2]) ** 2
            )
            d2_masked = np.where(used, d2, math.inf)
            keep_part = int(parts.ravel()[int(np.argmin(d2_masked))])
        used &= parts == keep_part

    ii, jj, kk = np.nonzero(used)
    coords = np.stack([x_axes[0][ii], x_axes[1][jj], x_axes[2][kk]], axis=1)
    indices = flat_num[ii, jj, kk].astype(np.int64)
    return indices, coords


def _build_outside_layer_impl(
    surface: ParametricSurface3D,
    all_ijk: np.ndarray,
    all_lo: np.ndarray,
    cls: np.ndarray,
    center_depth: np.ndarray,
    *,
    origin: np.ndarray,
    h: float,
    margin: int,
    n_per_axis: int,
    grid_n: int,
    outside_layer_width: float,
    sample_spacing: float,
    cut_grid_ids: np.ndarray,
    cut_lo: np.ndarray,
    volumes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Select outside-layer leaves and assign each to a donor cut leaf (Section
    5).
    """
    assert surface._sample_points is not None
    assert surface._sample_tree is not None

    delta = outside_layer_width
    out_cand = np.flatnonzero(
        (cls == 0)
        & (
            np.abs(center_depth)
            < (0.5 * math.sqrt(3.0) + delta + 1.0) * h + sample_spacing
        )
    )
    n_cut = len(cut_grid_ids)
    grid_to_cut = np.full(len(all_ijk), -1, dtype=np.int64)
    grid_to_cut[cut_grid_ids] = np.arange(n_cut, dtype=np.int64)

    selected_grid: list[int] = []
    selected_donor: list[int] = []

    # Map each outside candidate to 26-neighbors
    max_c = n_per_axis + margin - 1
    min_c = -margin

    for g_id in out_cand:
        lo_g = all_lo[g_id]
        ctr_g = lo_g + 0.5 * h
        ijk_g = all_ijk[g_id]

        # Distance to nearest boundary sample
        near_s = surface._sample_tree.query_ball_point(
            ctr_g, (0.5 * math.sqrt(3.0) + delta) * h + sample_spacing
        )
        donor = -1
        within_delta = False
        if near_s:
            pts_s = surface._sample_points[near_s]
            gap = np.maximum(np.maximum(lo_g - pts_s, pts_s - (lo_g + h)), 0.0)
            dist = np.linalg.norm(gap, axis=1)
            k_min = int(np.argmin(dist))
            if float(dist[k_min]) < delta * h:
                within_delta = True
                s_pt = pts_s[k_min]
                c_ijk = np.floor((s_pt - origin) / h).astype(np.int64)
                if np.all(c_ijk >= min_c) and np.all(c_ijk <= max_c):
                    c_key = int(_grid_flat_key(c_ijk, margin, grid_n))
                    donor = int(grid_to_cut[c_key])

        # Check whether it touches an inner or cut leaf
        nbr_ijk = ijk_g[None, :] + _NEIGHBOR_OFFSETS_26
        valid = np.all((nbr_ijk >= min_c) & (nbr_ijk <= max_c), axis=1)
        nbr_keys = _grid_flat_key(nbr_ijk[valid], margin, grid_n)
        touches_active = bool(np.any(cls[nbr_keys] > 0))

        if not (within_delta or touches_active):
            continue

        if donor < 0:
            nbr_cuts = grid_to_cut[nbr_keys]
            nbr_cuts = nbr_cuts[nbr_cuts >= 0]
            if len(nbr_cuts) > 0:
                # Largest-volume touching cut leaf, lowest index on ties
                vols = volumes[nbr_cuts]
                best_local = int(np.argmax(vols))
                donor = int(nbr_cuts[best_local])
            elif near_s:
                # Fallback to nearest cut leaf by centre
                cut_ctrs = cut_lo + 0.5 * h
                donor = int(
                    np.argmin(np.sum((cut_ctrs - ctr_g[None, :]) ** 2, axis=1))
                )
            else:
                continue

        selected_grid.append(int(g_id))
        selected_donor.append(donor)

    return (
        np.asarray(selected_grid, dtype=np.int64),
        np.asarray(selected_donor, dtype=np.int64),
    )


def _build_cut_neighbors_impl(
    cut_grid_ids: np.ndarray,
    cut_ijk: np.ndarray,
    *,
    grid_n: int,
    margin: int,
    n_per_axis: int,
) -> list[np.ndarray]:
    """Return sorted 26-neighbor cut-leaf indices for every cut leaf."""
    n_cut = len(cut_grid_ids)
    grid_to_cut = np.full(grid_n**3, -1, dtype=np.int64)
    grid_to_cut[cut_grid_ids] = np.arange(n_cut, dtype=np.int64)
    min_c = -margin
    max_c = n_per_axis + margin - 1
    out: list[np.ndarray] = []
    for k in range(n_cut):
        nbr = cut_ijk[k][None, :] + _NEIGHBOR_OFFSETS_26
        ok = np.all((nbr >= min_c) & (nbr <= max_c), axis=1)
        c_ids = grid_to_cut[_grid_flat_key(nbr[ok], margin, grid_n)]
        c_ids = np.sort(c_ids[c_ids >= 0])
        out.append(c_ids)
    return out


def _precompute_tiny_reach_impl(
    surface: ParametricSurface3D,
    tiny_indices: np.ndarray,
    layer_donor_cut: np.ndarray,
    filled_lo: np.ndarray,
    active_lo: np.ndarray,
    n_inner: int,
    h: float,
    sample_spacing: float,
    pieces: Sequence[CutPieceGeometry],
    fits: Sequence[CutCellFitRecord | None],
    neighbor_cuts: Sequence[np.ndarray],
) -> dict[int, LenderReachData]:
    """Precompute reach arrays for every tiny leaf (``share < L_s``)."""
    reach_map: dict[int, LenderReachData] = {}
    if len(tiny_indices) == 0:
        return reach_map

    # Collect outside sub-nodes (0, 2, 5, 7)^3 for each tiny leaf and its outside
    # children
    sub_box_nodes = _BOX_NODES[_SUB_NODES_64_IDX]
    for k_raw in tiny_indices:
        k = int(k_raw)
        child_rows = np.flatnonzero(
            layer_donor_cut == k
        )  # indices into [cut, outside]
        if len(child_rows) > 0:
            los = filled_lo[n_inner + child_rows]
            z_out = (los[:, None, :] + h * sub_box_nodes[None, :, :]).reshape(-1, 3)
            d_out = surface.find_foot_points(
                z_out, sample_spacing=sample_spacing
            ).depth
            keep = (d_out < 0.0) & (d_out > -0.3 * h)
            z_out, d_out = z_out[keep], d_out[keep]
        else:
            z_out = np.zeros((0, 3), dtype=np.float64)
            d_out = np.zeros(0, dtype=np.float64)

        cands: list[int] = []
        if fits[k] is not None:
            cands.append(k)
        for nb_j in neighbor_cuts[k]:
            if fits[int(nb_j)] is not None:
                cands.append(int(nb_j))

        reach_map[k] = _compute_lender_reach(
            leaf_idx=k,
            leaf_lower=active_lo[n_inner + k],
            leaf_h=h,
            piece=pieces[k],
            outside_points=z_out,
            outside_depths=d_out,
            candidate_lenders=cands,
            fits=fits,
        )
    return reach_map
