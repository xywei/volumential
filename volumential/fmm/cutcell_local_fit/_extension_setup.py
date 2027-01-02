# SPDX-License-Identifier: MIT
"""Uniform/adaptive extension setup, lender reach, and shared cut-solve helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import linalg as sla
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core.basis import (
    _DEG_OFFS,
    _NEIGHBOR_OFFSETS_26,
    _SUB_NODES_64_IDX,
    _classify_box_batch,
    _eval_interpolated_basis_on_leaf,
    _eval_poly_on_leaf_nodes,
    _leaf_interpolation_matrix,
    _map_parallel,
    _rho_bernstein,
    _select_connected_component_3d,
    eval_legendre_product_basis,
    roberts_r3_sequence,
)
from volumential.fmm.cutcell_local_fit._normal_hybrid import fast_inside_indicator
from volumential.fmm.cutcell_local_fit.benchmarks import add_nodal_noise
from volumential.fmm.cutcell_local_fit.local_fit import (
    CutCellFitRecord,
    CutPieceGeometry,
    _certify_simple_connectivity,
    filter_connected_samples,
    select_ordinary_leaf_degree,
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
    """Geometry-only reach numbers ``r_l(K, j)`` and ``R_n(K, j)`` for tiny leaf."""

    leaf_index: int
    candidate_lenders: np.ndarray
    candidate_degrees: np.ndarray
    r_l: np.ndarray
    r_cum: np.ndarray


def _sample_active_nodes(
    lo_act: np.ndarray, h_act: np.ndarray | float, inside_mask: np.ndarray,
    rhs_fn: Callable[[np.ndarray], np.ndarray],
    noise_eps: float = 0.0, noise_seed: int = 79,
) -> np.ndarray:
    f_act = np.zeros((len(lo_act), _NODES_PER_BOX), dtype=np.float64)
    hv = np.asarray(h_act, float)[:, None, None] if np.ndim(h_act) else float(h_act)
    coords = (lo_act[:, None, :] + hv * _BOX_NODES[None, :, :]).reshape(-1, 3)
    in_f = inside_mask.reshape(-1)
    f_in = np.asarray(rhs_fn(coords[in_f]), dtype=np.float64).reshape(-1)
    f_act.reshape(-1)[in_f] = (
        add_nodal_noise(f_in, noise_eps, noise_seed) if noise_eps > 0.0 else f_in
    )
    return f_act


def _classify_near_boxes(
    lo: np.ndarray, h: np.ndarray | float, near: np.ndarray, has_wall: np.ndarray,
    eval_ind: Callable[[np.ndarray], np.ndarray], cls: np.ndarray,
    inside_mask: np.ndarray, body_scale: float, chunk: int = 256,
) -> float:
    lat_9, is_arr = _tensor_points(np.linspace(0.0, 1.0, 9)), np.ndim(h) > 0
    for st in range(0, len(near), chunk):
        b = near[st : st + chunk]
        hb = np.asarray(h)[b] if is_arr else float(h)
        inside_mask[b], cls[b], bs_b = _classify_box_batch(
            lo[b], hb, has_wall[b], eval_ind, lat_9
        )
        body_scale = max(body_scale, bs_b)
    return body_scale


def _compute_lender_reach(
    leaf_idx: int, leaf_lower: np.ndarray, leaf_h: float, piece: CutPieceGeometry,
    outside_points: np.ndarray, outside_depths: np.ndarray,
    candidate_lenders: Sequence[int], fits: Sequence[CutCellFitRecord | None],
    *, n_inside_points: int = 16,
) -> LenderReachData:
    cands = [int(j) for j in candidate_lenders if fits[int(j)] is not None]
    n_c = len(cands)
    r_l, r_cum = np.zeros((n_c, 13)), np.zeros((n_c, 13))
    c_degs = np.array(
        [f.degree for f in (fits[j] for j in cands) if f is not None], np.int64
    )
    y_in = (
        piece.points[np.unique(
            np.linspace(0, len(piece.points) - 1, n_inside_points).astype(np.int64)
        )] if len(piece.points) else np.zeros((0, 3))
    )
    y_out = np.asarray(outside_points, float).reshape(-1, 3)
    d_out = np.asarray(outside_depths, float).reshape(-1)
    h2 = float(leaf_h) ** 2
    wts = np.concatenate([
        np.full(len(y_in), h2),
        h2 * (_rho_bernstein(np.abs(d_out) / float(leaf_h)) ** -16.0),
    ])
    if len(wts) == 0 or n_c == 0:
        return LenderReachData(
            leaf_idx, np.asarray(cands, np.int64), c_degs, r_l, r_cum
        )
    for ci, j in enumerate(cands):
        fj = fits[j]
        assert fj is not None
        dj, rjt, blks = fj.degree, fj.r_tri.T, []
        if len(y_in):
            e_in = _eval_interpolated_basis_on_leaf(
                y_in, leaf_lower, leaf_h, fj.box_lower, fj.box_upper, dj
            )
            if j == leaf_idx and fj.node_correction_high is not None:
                e_in = e_in.copy()
                e_in[:, fj.high_axis_mask] += (
                    _leaf_interpolation_matrix(leaf_lower, leaf_h, y_in)
                    @ fj.node_correction_high
                )
            blks.append(
                sla.solve_triangular(rjt, e_in.T, lower=True, check_finite=False).T
            )
        if len(y_out):
            ev_o = eval_legendre_product_basis(y_out, fj.box_lower, fj.box_upper, dj)
            blks.append(
                sla.solve_triangular(rjt, ev_o.T, lower=True, check_finite=False).T
            )
        phi_a = np.concatenate(blks, axis=0)
        r2 = np.add.reduceat(phi_a * phi_a, _DEG_OFFS[: dj + 1], axis=1)
        r_l[ci, : dj + 1] = np.max(wts[:, None] * np.sqrt(r2), axis=0)
        r_cum[ci, : dj + 1] = np.max(
            wts[:, None] * np.sqrt(np.cumsum(r2, axis=1)), axis=0
        )
    return LenderReachData(leaf_idx, np.asarray(cands, np.int64), c_degs, r_l, r_cum)


def select_lender_and_degree(
    reach: LenderReachData, a_by_leaf: Sequence[np.ndarray | None],
    sig_by_leaf: np.ndarray, sw_by_leaf: np.ndarray, *, min_degree: int = 3,
    tie_rel_tol: float = 1.0e-6,
) -> tuple[int, int, float]:
    """Choose ``(lender_leaf, degree, cost)`` for a tiny leaf."""
    best_cost, best_lender, best_deg = math.inf, reach.leaf_index, min_degree
    for ci, j_raw in enumerate(reach.candidate_lenders):
        j = int(j_raw)
        if (a_j := a_by_leaf[j]) is None:
            continue
        dj = int(reach.candidate_degrees[ci])
        sig_j, sw_j = float(sig_by_leaf[j]), float(sw_by_leaf[j])
        sig2 = sig_j * sig_j
        t_amp = np.where(
            a_j[: dj + 1] > 4.0 * sig2,
            np.sqrt(np.maximum(a_j[: dj + 1] - sig2, 0.0)), 0.0,
        )
        rl_j, rn_j = reach.r_l[ci, : dj + 1], reach.r_cum[ci, : dj + 1]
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


def _solve_cut_fits_common(
    fits: Sequence[CutCellFitRecord | None], f_flat: np.ndarray,
    fit_ids: Sequence[int], workers: int,
) -> tuple[
    list[np.ndarray | None], list[np.ndarray | None],
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    n_c = len(fits)
    d_l: list[np.ndarray | None] = [None] * n_c
    a_l: list[np.ndarray | None] = [None] * n_c
    sig_a, sw_a = np.zeros(n_c), np.zeros(n_c)
    own_deg = np.full(n_c, 3, np.int64)
    own_eta, own_drop = np.zeros(n_c), np.zeros(n_c)

    def _one(k: int):
        fk = fits[k]
        assert fk is not None
        ck, dk, sk, swk, ak, rmsk = fk.solve_source(f_flat)
        deg_k, _, drop_k = select_ordinary_leaf_degree(fk, dk, ak, sk, swk)
        return k, dk, sk, swk, ak, deg_k, fk.compute_eta(ck, dk, rmsk), drop_k

    for k, dk, sk, swk, ak, deg_k, ek, drop_k in _map_parallel(
        _one, fit_ids, workers
    ):
        d_l[k], a_l[k], sig_a[k], sw_a[k] = dk, ak, sk, swk
        own_deg[k], own_eta[k], own_drop[k] = deg_k, ek, drop_k
    return d_l, a_l, sig_a, sw_a, own_deg, own_eta, own_drop


def _fill_layer_density(
    density: np.ndarray, n_inner: int, n_cut: int, layer_donor: np.ndarray,
    fits: Sequence[CutCellFitRecord | None], d_list: Sequence[np.ndarray | None],
    chosen_lender: np.ndarray, chosen_degree: np.ndarray,
    filled_lo: np.ndarray, filled_h: np.ndarray, *,
    hyb_cut: dict[int, np.ndarray] | None = None,
    hyb_out: dict[int, np.ndarray] | None = None,
) -> int:
    trunc_c: list[np.ndarray | None] = [
        fj.truncated_coefficients(dj, int(chosen_degree[k]))
        if (fj := fits[j := int(chosen_lender[k])]) is not None
        and (dj := d_list[j]) is not None
        else None
        for k in range(n_cut)
    ]
    n_corr = 0
    for off, dk in enumerate(layer_donor):
        k = int(dk)
        if hyb_cut and off < n_cut and k in hyb_cut:
            density[n_inner + off] = hyb_cut[k]
            continue
        if hyb_out and off >= n_cut and (off - n_cut) in hyb_out:
            density[n_inner + off] = hyb_out[off - n_cut]
            continue
        j = int(chosen_lender[k])
        fj, ck = fits[j], trunc_c[k]
        if fj is None or ck is None:
            continue
        if off < n_cut and j == k and fj.node_correction_high is not None:
            density[n_inner + off] = fj.eval_stored_leaf_nodes(
                ck, apply_correction=True
            )
            n_corr += 1
        else:
            density[n_inner + off] = _eval_poly_on_leaf_nodes(
                ck, fj.degree, fj.box_lower, fj.box_upper,
                filled_lo[n_inner + off], float(filled_h[n_inner + off]),
            )
    return n_corr


def _max_sprime_used(
    fits: Sequence[CutCellFitRecord | None], chosen_lender: np.ndarray,
    chosen_degree: np.ndarray,
) -> float:
    return max(
        (
            float(fj.s_prime_by_deg[int(chosen_degree[k])])
            for k in range(len(chosen_lender))
            if (fj := fits[int(chosen_lender[k])]) is not None
        ),
        default=0.0,
    )


def _sample_outside_reach_pts(
    surface: ParametricSurface3D, lo_rows: np.ndarray, h_rows: np.ndarray | float,
    h_k: float, sample_spacing: float,
) -> tuple[np.ndarray, np.ndarray]:
    if len(lo_rows) == 0:
        return np.zeros((0, 3)), np.zeros(0)
    hv = (
        np.asarray(h_rows, float)[:, None, None]
        if np.ndim(h_rows) else float(h_rows)
    )
    sub = _BOX_NODES[_SUB_NODES_64_IDX][None, :, :]
    z_out = (lo_rows[:, None, :] + hv * sub).reshape(-1, 3)
    d_out = surface.find_foot_points(z_out, sample_spacing=sample_spacing).depth
    keep = (d_out < 0.0) & (d_out > -0.3 * h_k)
    return z_out[keep], d_out[keep]


def _grid_flat_key(ijk: np.ndarray, margin: int, grid_n: int) -> np.ndarray:
    j = np.asarray(ijk, dtype=np.int64) + margin
    return (j[..., 0] * grid_n + j[..., 1]) * grid_n + j[..., 2]


def _classify_uniform_grid(
    surface: ParametricSurface3D, n_per_axis: int, margin: int, h: float,
    origin: np.ndarray, sample_spacing: float, sample_normals: np.ndarray,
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
        smin = max(float(sla.svdvals(surface.linear_map)[-1]), 0.1)
        reach_r = (0.5 * math.sqrt(3.0) / smin + 0.25) * h
    else:
        c_depth = fast_inside_indicator(
            surface, all_lo + 0.5 * h, sample_spacing=sample_spacing,
            sample_normals=sample_normals,
        )
        reach_r = (0.5 * math.sqrt(3.0) + 1e-9) * h
    cls = np.where(c_depth > 0.0, 2, 0).astype(np.int8)
    assert surface._sample_points is not None
    has_wall = np.zeros(len(all_ijk), dtype=bool)
    w_ijk = np.floor((surface._sample_points - origin[None, :]) / h).astype(np.int64)
    has_wall[_grid_flat_key(w_ijk, margin, grid_n)] = True
    near = np.union1d(
        np.flatnonzero(np.abs(c_depth) < reach_r), np.flatnonzero(has_wall)
    )
    inside_mask = np.repeat((cls == 2)[:, None], _NODES_PER_BOX, axis=1)
    bs = _classify_near_boxes(
        all_lo, h, near, has_wall,
        lambda p: fast_inside_indicator(
            surface, p, sample_spacing=sample_spacing, sample_normals=sample_normals
        ),
        cls, inside_mask, max(float(np.max(c_depth)), 0.5 * h),
    )
    inner_ids, cut_ids = np.flatnonzero(cls == 2), np.flatnonzero(cls == 1)
    g2a = np.full(len(all_ijk), -1, dtype=np.int64)
    g2a[inner_ids] = np.arange(len(inner_ids))
    g2a[cut_ids] = len(inner_ids) + np.arange(len(cut_ids))
    return (
        all_ijk, all_lo, cls, c_depth, bs, inner_ids, cut_ids, g2a,
        np.concatenate([all_ijk[inner_ids], all_ijk[cut_ids]]),
        np.concatenate([all_lo[inner_ids], all_lo[cut_ids]]),
        np.concatenate([inside_mask[inner_ids], inside_mask[cut_ids]]),
    )


def _cut_neighbor_lookup(
    ext: Any, cut_indices: Sequence[int], offsets: np.ndarray
) -> list[np.ndarray]:
    g2c = np.full(ext._grid_n**3, -1, dtype=np.int64)
    g2c[ext.cut_grid_ids] = np.arange(len(ext.cut_grid_ids), dtype=np.int64)
    min_c, max_c = -ext.margin, ext.n_per_axis + ext.margin - 1
    cut_ijk, out = ext._active_ijk[ext.n_inner :], []
    for k in cut_indices:
        nbr = cut_ijk[int(k)][None, :] + offsets
        in_b = np.all((nbr >= min_c) & (nbr <= max_c), axis=1)
        c_ids = g2c[_grid_flat_key(nbr[in_b], ext.margin, ext._grid_n)]
        out.append(c_ids[c_ids >= 0])
    return out


def _collect_r3_neighborhood_impl(ext: Any, cut_indices: Sequence[int]) -> set[int]:
    offs = np.array(
        [(x, y, z) for x in range(-2, 3) for y in range(-2, 3)
         for z in range(-2, 3)],
        dtype=np.int64,
    )
    return {
        int(cid)
        for c_ids in _cut_neighbor_lookup(ext, cut_indices, offs)
        for cid in c_ids
    }


def _build_cut_neighbors_impl(ext: Any) -> list[np.ndarray]:
    return [
        np.sort(c) for c in _cut_neighbor_lookup(
            ext, range(len(ext.cut_grid_ids)), _NEIGHBOR_OFFSETS_26
        )
    ]


def _sample_r3_for_cuts(
    ext: Any, targets: Sequence[int], *, workers: int = 1
) -> list[tuple[int, np.ndarray]]:
    cut_lo = ext._active_lo[ext.n_inner :]
    r3_u = roberts_r3_sequence(ext.cut_cell_samples)

    def _one(k: int) -> tuple[int, np.ndarray]:
        cand = cut_lo[k][None, :] + ext.h * r3_u
        ind = fast_inside_indicator(
            ext.surface, cand, sample_spacing=ext.sample_spacing,
            sample_normals=ext._sample_normals,
        )
        return k, cand[ind >= 0.0]

    return _map_parallel(_one, targets, workers)


def _build_cut_cell_r3_samples_impl(
    ext: Any, *, workers: int = 1, cut_subset: set[int] | None = None
) -> tuple[np.ndarray, np.ndarray]:
    n_c = len(ext._active_lo) - ext.n_inner
    targets = list(range(n_c) if cut_subset is None else sorted(cut_subset))
    chunks = [np.zeros((0, 3), dtype=np.float64) for _ in range(n_c)]
    for k, pk in _sample_r3_for_cuts(ext, targets, workers=workers):
        chunks[k] = pk
    offs = np.concatenate([[0], np.cumsum([len(c) for c in chunks])])
    return (np.concatenate(chunks, axis=0) if offs[-1] else np.zeros((0, 3))), offs


def _box_cell_ranges(
    ext: Any, box_lo: np.ndarray, box_hi: np.ndarray
) -> list[tuple[int, int]] | None:
    origin, h, m = ext.origin, ext.h, ext.margin
    hi_lim = ext.n_per_axis + m - 1
    ranges = [
        (
            max(math.floor((box_lo[a] - origin[a]) / h) - 1, -m),
            min(math.floor((box_hi[a] - origin[a]) / h) + 1, hi_lim),
        )
        for a in range(3)
    ]
    return None if any(c1 < c0 for c0, c1 in ranges) else ranges


def _active_lattice_in_box(
    ext: Any, box_lo: np.ndarray, box_hi: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray] | None:
    if (ranges := _box_cell_ranges(ext, box_lo, box_hi)) is None:
        return None
    x_axes, c_axes, l_axes = [], [], []
    origin, h, margin, grid_n = ext.origin, ext.h, ext.margin, ext._grid_n
    for a, (c0, c1) in enumerate(ranges):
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
    if (ranges := _box_cell_ranges(ext, box_lo, box_hi)) is None:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    margin, grid_n, h = ext.margin, ext._grid_n, ext.h
    gi, gj, gk = np.meshgrid(
        *(np.arange(c0, c1 + 1) for c0, c1 in ranges), indexing="ij"
    )
    fk = ((gi.ravel() + margin) * grid_n + (gj.ravel() + margin)) * grid_n + (
        gk.ravel() + margin
    )
    act_rows = ext._grid_to_active[fk]
    idx_p, xyz_p, cut_base = [], [], ext.n_inner * _NODES_PER_BOX
    for ai in (int(r) for r in act_rows[act_rows >= 0]):
        if ai < ext.n_inner:
            pts = ext._active_lo[ai][None, :] + h * _BOX_NODES
            base = ai * _NODES_PER_BOX
        else:
            ci = ai - ext.n_inner
            s0, s1 = int(ext._cut_sample_starts[ci]), int(ext._cut_sample_ends[ci])
            if s1 <= s0:
                continue
            pts, base = ext._cut_sample_coords[s0:s1], cut_base + s0
        in_b = np.all((pts >= box_lo[None, :]) & (pts <= box_hi[None, :]), axis=1)
        if len(loc := np.flatnonzero(in_b)):
            idx_p.append(base + loc)
            xyz_p.append(pts[loc])
    if not idx_p:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    indices, coords = np.concatenate(idx_p), np.concatenate(xyz_p, axis=0)
    if len(coords) < 2:
        return indices, coords

    def _fast_in(x: np.ndarray) -> np.ndarray:
        return fast_inside_indicator(
            ext.surface, x, sample_spacing=ext.sample_spacing,
            sample_normals=ext._sample_normals,
        ) >= 0.0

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
    if (lat := _active_lattice_in_box(ext, box_lo, box_hi)) is None:
        return indices, coords
    x_axes, l_act, used, _ = lat
    parts, keep_p, n_parts = _select_connected_component_3d(
        used, l_act, ext.n_inner + cut_idx, x_axes, piece.centroid
    )
    if n_parts <= 1:
        return indices, coords
    ii, jj, kk = np.nonzero(used)
    lat_xyz = np.stack([x_axes[0][ii], x_axes[1][jj], x_axes[2][kk]], axis=1)
    km = parts[ii, jj, kk][cKDTree(lat_xyz).query(coords)[1]] == keep_p
    return indices[km], coords[km]


def _connected_inside_nodes_impl(
    ext: Any, cut_idx: int, piece: CutPieceGeometry,
    box_lo: np.ndarray, box_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if (lat := _active_lattice_in_box(ext, box_lo, box_hi)) is None:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    x_axes, act_rows, used, flat_num = lat
    parts, keep_p, n_parts = _select_connected_component_3d(
        used, act_rows, ext.n_inner + cut_idx, x_axes, piece.centroid
    )
    if n_parts > 1:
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
    cut_lo, sel_grid, sel_donor = ext._active_lo[ext.n_inner :], [], []
    q_rad = (0.5 * math.sqrt(3.0) + delta) * h + sp
    for gid in out_cand:
        lo_g, ijk_g = all_lo[gid], all_ijk[gid]
        ctr_g = lo_g + 0.5 * h
        near_s = surf._sample_tree.query_ball_point(ctr_g, q_rad)
        donor, within_d = -1, False
        if near_s:
            pts_s = surf._sample_points[near_s]
            gap_v = np.maximum(np.maximum(lo_g - pts_s, pts_s - (lo_g + h)), 0.0)
            dist = np.linalg.norm(gap_v, axis=1)
            if float(dist[km := int(np.argmin(dist))]) < delta * h:
                within_d = True
                c_ijk = np.floor((pts_s[km] - ext.origin) / h).astype(np.int64)
                if np.all((c_ijk >= min_c) & (c_ijk <= max_c)):
                    fk_g = int(_grid_flat_key(c_ijk, ext.margin, ext._grid_n))
                    donor = int(g2c[fk_g])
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
                d2_c = np.sum((cut_lo + 0.5 * h - ctr_g[None, :]) ** 2, axis=1)
                donor = int(np.argmin(d2_c))
            else:
                continue
        sel_grid.append(int(gid))
        sel_donor.append(donor)
    return np.asarray(sel_grid, np.int64), np.asarray(sel_donor, np.int64)


def _precompute_tiny_reach_impl(ext: Any) -> dict[int, LenderReachData]:
    reach_map = {}
    for k in (int(kr) for kr in ext.tiny_indices):
        crows = np.flatnonzero(ext.layer_donor_cut == k)
        z_out, d_out = _sample_outside_reach_pts(
            ext.surface, ext.filled_lo[ext.n_inner + crows], ext.h,
            ext.h, ext.sample_spacing,
        )
        cands = ([k] if ext.fits[k] is not None else []) + [
            int(j) for j in ext.neighbor_cuts[k] if ext.fits[int(j)] is not None
        ]
        reach_map[k] = _compute_lender_reach(
            k, ext._active_lo[ext.n_inner + k], ext.h, ext.pieces[k],
            z_out, d_out, cands, ext.fits,
        )
    return reach_map
