# SPDX-License-Identifier: MIT
"""Uniform and adaptive 2:1 balanced octree cut-cell local extensions."""

from __future__ import annotations

import math
import pathlib
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import linalg as sla
from scipy.spatial import KDTree as cKDTree

from . import basis as _cb
from .cut_sampling import (
    CutPieceGeometry,
    _certify_simple_connectivity,
    compute_cut_piece,
    filter_connected_samples,
)
from .geometry import FaceJumpIndex, ParametricSurface3D
from .local_fit import (
    CutCellFitRecord,
    _fit_single_cut_leaf,
    select_ordinary_leaf_degree,
)
from .normal_hybrid import (
    NormalCollarRecord,
    build_normal_collar_records,
    compute_sample_normals,
    evaluate_normal_hybrid_leaves,
    fast_inside_indicator,
    load_extension_geometry,
    save_extension_geometry,
)
from volumential.mesh._uniform_boxes import (
    BOX_NODES as _BOX_NODES,
    NODES_PER_BOX as _NODES_PER_BOX,
    UNIT_NODES as _UNIT_NODES,
    Q as _Q,
    tensor_points as _tensor_points,
)


_OCT_CHILD_OFFS = np.array(
    [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)], np.int64
)
_NEIGHBOR_OFFSETS_27 = np.vstack(
    [np.zeros((1, 3), np.int64), _cb._NEIGHBOR_OFFSETS_26]
)
_OFFS_R3_5 = np.array(
    [(x, y, z) for x in range(-2, 3) for y in range(-2, 3) for z in range(-2, 3)],
    np.int64,
)


def add_nodal_noise(f_inside: np.ndarray, eps: float, seed: int) -> np.ndarray:
    """Add i.i.d. Gaussian noise ``eps * max|f_inside| * N(0, 1)``."""
    v = np.asarray(f_inside, float)
    if eps <= 0.0 or len(v) == 0:
        return v.copy()
    sc = float(eps) * float(np.max(np.abs(v)))
    return v + sc * np.random.default_rng(1000 + int(seed)).standard_normal(v.shape)


@dataclass(frozen=True)
class LenderReachData:
    """Geometry-only reach numbers ``r_l(K, j)`` and ``R_n(K, j)`` for tiny leaf."""

    leaf_index: int
    candidate_lenders: np.ndarray
    candidate_degrees: np.ndarray
    r_l: np.ndarray
    r_cum: np.ndarray


def _hv(h: np.ndarray | float) -> Any:
    return np.asarray(h, float)[:, None, None] if np.ndim(h) else float(h)


def _sample_active_nodes(
    lo_act: np.ndarray, h_act: np.ndarray | float, inside_mask: np.ndarray,
    rhs_fn: Callable[[np.ndarray], np.ndarray],
    noise_eps: float = 0.0, noise_seed: int = 79,
) -> np.ndarray:
    f_act = np.zeros((len(lo_act), _NODES_PER_BOX), float)
    coords = (lo_act[:, None] + _hv(h_act) * _BOX_NODES[None]).reshape(-1, 3)
    in_f = inside_mask.reshape(-1)
    f_in = np.asarray(rhs_fn(coords[in_f]), float).reshape(-1)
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
        inside_mask[b], cls[b], bs_b = _cb._classify_box_batch(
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
        h2 * (_cb._rho_bernstein(np.abs(d_out) / float(leaf_h)) ** -16.0),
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
            e_in = _cb._eval_interpolated_basis_on_leaf(
                y_in, leaf_lower, leaf_h, fj.box_lower, fj.box_upper, dj
            )
            if j == leaf_idx and fj.node_correction_high is not None:
                e_in = e_in.copy()
                e_in[:, fj.high_axis_mask] += (
                    _cb._leaf_interpolation_matrix(leaf_lower, leaf_h, y_in)
                    @ fj.node_correction_high
                )
            blks.append(
                sla.solve_triangular(rjt, e_in.T, lower=True, check_finite=False).T
            )
        if len(y_out):
            ev_o = _cb.eval_legendre_product_basis(
                y_out, fj.box_lower, fj.box_upper, dj
            )
            blks.append(
                sla.solve_triangular(rjt, ev_o.T, lower=True, check_finite=False).T
            )
        r2 = np.add.reduceat(
            np.concatenate(blks, 0) ** 2, _cb._DEG_OFFS[: dj + 1], axis=1
        )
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
        if (a_j := a_by_leaf[j := int(j_raw)]) is None:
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
    sig_a, sw_a, own_eta, own_drop = (np.zeros(n_c) for _ in range(4))
    own_deg = np.full(n_c, 3, np.int64)

    def _one(k: int):
        fk = fits[k]
        assert fk is not None
        ck, dk, sk, swk, ak, rmsk = fk.solve_source(f_flat)
        deg_k, _, drop_k = select_ordinary_leaf_degree(fk, dk, ak, sk, swk)
        return k, dk, sk, swk, ak, deg_k, fk.compute_eta(ck, dk, rmsk), drop_k

    for k, dk, sk, swk, ak, deg_k, ek, drop_k in _cb._map_parallel(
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
        if (fj := fits[j]) is None or (ck := trunc_c[k]) is None:
            continue
        if off < n_cut and j == k and fj.node_correction_high is not None:
            density[n_inner + off] = fj.eval_stored_leaf_nodes(ck)
            n_corr += 1
        else:
            density[n_inner + off] = _cb._eval_poly_on_leaf_nodes(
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
    z_out = (
        lo_rows[:, None] + _hv(h_rows) * _BOX_NODES[_cb._SUB_NODES_64_IDX][None]
    ).reshape(-1, 3)
    d_out = surface.find_foot_points(z_out, sample_spacing=sample_spacing).depth
    keep = (d_out < 0.0) & (d_out > -0.3 * h_k)
    return z_out[keep], d_out[keep]


def _grid_flat_key(ijk: np.ndarray, margin: int, grid_n: int) -> np.ndarray:
    j = np.asarray(ijk, np.int64) + margin
    return (j[..., 0] * grid_n + j[..., 1]) * grid_n + j[..., 2]


def _classify_uniform_grid(
    surface: ParametricSurface3D, n_per_axis: int, margin: int, h: float,
    origin: np.ndarray, sample_spacing: float, sample_normals: np.ndarray,
) -> tuple[Any, ...]:
    grid_n = n_per_axis + 2 * margin
    c = np.arange(-margin, n_per_axis + margin, dtype=np.int64)
    all_ijk = np.stack([g.ravel() for g in np.meshgrid(c, c, c, indexing="ij")], 1)
    all_lo = origin[None] + h * all_ijk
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
    has_wall = np.zeros(len(all_ijk), bool)
    w_ijk = np.floor((surface._sample_points - origin[None]) / h).astype(np.int64)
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
    g2a = np.full(len(all_ijk), -1, np.int64)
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
    g2c = np.full(ext._grid_n**3, -1, np.int64)
    g2c[ext.cut_grid_ids] = np.arange(len(ext.cut_grid_ids), dtype=np.int64)
    lo_c, hi_c = -ext.margin, ext.n_per_axis + ext.margin - 1
    cut_ijk, out = ext._active_ijk[ext.n_inner :], []
    for k in cut_indices:
        nbr = cut_ijk[int(k)][None] + offsets
        in_b = np.all((nbr >= lo_c) & (nbr <= hi_c), axis=1)
        cid = g2c[_grid_flat_key(nbr[in_b], ext.margin, ext._grid_n)]
        out.append(cid[cid >= 0])
    return out


def _r3_neighborhood(ext: Any, cut_indices: Sequence[int]) -> set[int]:
    return {
        int(cid)
        for c_ids in _cut_neighbor_lookup(ext, cut_indices, _OFFS_R3_5)
        for cid in c_ids
    }


def _sample_r3_for_cuts(
    ext: Any, targets: Sequence[int], *, workers: int = 1
) -> list[tuple[int, np.ndarray]]:
    cut_lo, r3_u = ext._active_lo[ext.n_inner :], _cb.roberts_r3_sequence(
        ext.cut_cell_samples
    )

    def _one(k: int) -> tuple[int, np.ndarray]:
        cand = cut_lo[k][None] + ext.h * r3_u
        ind = fast_inside_indicator(
            ext.surface, cand, sample_spacing=ext.sample_spacing,
            sample_normals=ext._sample_normals,
        )
        return k, cand[ind >= 0.0]

    return _cb._map_parallel(_one, targets, workers)


def _box_cell_ranges(
    ext: Any, box_lo: np.ndarray, box_hi: np.ndarray
) -> list[tuple[int, int]] | None:
    o, h, m, hi_lim = ext.origin, ext.h, ext.margin, ext.n_per_axis + ext.margin - 1
    rng = [
        (
            max(math.floor((box_lo[a] - o[a]) / h) - 1, -m),
            min(math.floor((box_hi[a] - o[a]) / h) + 1, hi_lim),
        )
        for a in range(3)
    ]
    return None if any(c1 < c0 for c0, c1 in rng) else rng


def _active_lattice_in_box(
    ext: Any, box_lo: np.ndarray, box_hi: np.ndarray
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray] | None:
    if (ranges := _box_cell_ranges(ext, box_lo, box_hi)) is None:
        return None
    x_ax, c_ax, l_ax = [], [], []
    o, h, m, gn = ext.origin, ext.h, ext.margin, ext._grid_n
    for a, (c0, c1) in enumerate(ranges):
        ca = np.arange(c0, c1 + 1, dtype=np.int64)
        z = o[a] + h * (ca[:, None] + _UNIT_NODES[None])
        keep = (z >= box_lo[a]) & (z <= box_hi[a])
        if not keep.any():
            return None
        x_ax.append(z[keep])
        c_ax.append(np.repeat(ca, _Q).reshape(-1, _Q)[keep])
        l_ax.append(np.tile(np.arange(_Q, dtype=np.int64), (len(ca), 1))[keep])
    ci, cj, ck = np.meshgrid(*c_ax, indexing="ij")
    li, lj, lk = np.meshgrid(*l_ax, indexing="ij")
    act = ext._grid_to_active[((ci + m) * gn + (cj + m)) * gn + (ck + m)]
    used = act >= 0
    fn = np.where(used, act * _NODES_PER_BOX + (li * _Q + lj) * _Q + lk, -1)
    used[used] = ext.active_inside.reshape(-1)[fn[used]]
    return (x_ax, act, used, fn) if used.any() else None


def _connected_oversampled_samples(
    ext: Any, cut_idx: int, piece: CutPieceGeometry,
    box_lo: np.ndarray, box_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if (ranges := _box_cell_ranges(ext, box_lo, box_hi)) is None:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    gi, gj, gk = np.meshgrid(
        *(np.arange(c0, c1 + 1) for c0, c1 in ranges), indexing="ij"
    )
    fk = _grid_flat_key(
        np.stack([gi.ravel(), gj.ravel(), gk.ravel()], 1), ext.margin, ext._grid_n
    )
    act_rows = ext._grid_to_active[fk]
    idx_p, xyz_p, cut_base = [], [], ext.n_inner * _NODES_PER_BOX
    for ai in (int(r) for r in act_rows[act_rows >= 0]):
        if ai < ext.n_inner:
            pts, base = ext._active_lo[ai][None] + ext.h * _BOX_NODES, ai * 512
        else:
            ci = ai - ext.n_inner
            s0, s1 = int(ext._cut_sample_starts[ci]), int(ext._cut_sample_ends[ci])
            if s1 <= s0:
                continue
            pts, base = ext._cut_sample_coords[s0:s1], cut_base + s0
        in_b = np.all((pts >= box_lo[None]) & (pts <= box_hi[None]), axis=1)
        if len(loc := np.flatnonzero(in_b)):
            idx_p.append(base + loc)
            xyz_p.append(pts[loc])
    if not idx_p:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    indices, coords = np.concatenate(idx_p), np.concatenate(xyz_p, 0)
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
    x_ax, l_act, used, _ = lat
    parts, keep_p, n_p = _cb._select_connected_component_3d(
        used, l_act, ext.n_inner + cut_idx, x_ax, piece.centroid
    )
    if n_p <= 1:
        return indices, coords
    ii, jj, kk = np.nonzero(used)
    lat_xyz = np.stack([x_ax[0][ii], x_ax[1][jj], x_ax[2][kk]], 1)
    km = parts[ii, jj, kk][cKDTree(lat_xyz).query(coords)[1]] == keep_p
    return indices[km], coords[km]


def _connected_inside_nodes(
    ext: Any, cut_idx: int, piece: CutPieceGeometry,
    box_lo: np.ndarray, box_hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if (lat := _active_lattice_in_box(ext, box_lo, box_hi)) is None:
        return np.zeros(0, np.int64), np.zeros((0, 3))
    x_ax, act_r, used, fn = lat
    parts, keep_p, n_p = _cb._select_connected_component_3d(
        used, act_r, ext.n_inner + cut_idx, x_ax, piece.centroid
    )
    if n_p > 1:
        used &= parts == keep_p
    ii, jj, kk = np.nonzero(used)
    xyz = np.stack([x_ax[0][ii], x_ax[1][jj], x_ax[2][kk]], 1)
    return fn[ii, jj, kk].astype(np.int64), xyz


def _build_outside_layer(
    ext: Any, all_ijk: np.ndarray, all_lo: np.ndarray,
    cls: np.ndarray, center_depth: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    surf = ext.surface
    assert surf._sample_points is not None and surf._sample_tree is not None
    h, delta, sp = ext.h, ext.outside_layer_width, ext.sample_spacing
    rad_out = (0.5 * math.sqrt(3.0) + delta + 1.0) * h + sp
    out_cand = np.flatnonzero((cls == 0) & (np.abs(center_depth) < rad_out))
    g2c = np.full(len(all_ijk), -1, np.int64)
    g2c[ext.cut_grid_ids] = np.arange(len(ext.cut_grid_ids), dtype=np.int64)
    lo_c, hi_c = -ext.margin, ext.n_per_axis + ext.margin - 1
    cut_ctr, sel_g, sel_d = ext._active_lo[ext.n_inner :] + 0.5 * h, [], []
    q_rad = (0.5 * math.sqrt(3.0) + delta) * h + sp
    for gid in out_cand:
        lo_g, ijk_g = all_lo[gid], all_ijk[gid]
        ctr_g = lo_g + 0.5 * h
        near_s = surf._sample_tree.query_ball_point(ctr_g, q_rad)
        donor, within_d = -1, False
        if near_s:
            pts_s = surf._sample_points[near_s]
            dist = np.linalg.norm(
                np.maximum(np.maximum(lo_g - pts_s, pts_s - (lo_g + h)), 0.0),
                axis=1,
            )
            if float(dist[km := int(np.argmin(dist))]) < delta * h:
                within_d = True
                c_ijk = np.floor((pts_s[km] - ext.origin) / h).astype(np.int64)
                if np.all((c_ijk >= lo_c) & (c_ijk <= hi_c)):
                    fk_d = int(_grid_flat_key(c_ijk, ext.margin, ext._grid_n))
                    donor = int(g2c[fk_d])
        nbr = ijk_g[None] + _cb._NEIGHBOR_OFFSETS_26
        nk = _grid_flat_key(
            nbr[np.all((nbr >= lo_c) & (nbr <= hi_c), 1)], ext.margin, ext._grid_n
        )
        if not (within_d or bool(np.any(cls[nk] > 0))):
            continue
        if donor < 0:
            nc = g2c[nk]
            nc = nc[nc >= 0]
            if len(nc):
                donor = int(nc[int(np.argmax(ext.volumes[nc]))])
            elif near_s:
                donor = int(np.argmin(np.sum((cut_ctr - ctr_g[None]) ** 2, 1)))
            else:
                continue
        sel_g.append(int(gid))
        sel_d.append(donor)
    return np.asarray(sel_g, np.int64), np.asarray(sel_d, np.int64)


@dataclass(frozen=True)
class ExtensionDiagnostics:
    """Section 8.2 diagnostic flags and measured quantities for an extension."""

    leaf_eta_flag: bool
    borrow_flag: bool
    leaf_geo_flag: bool
    sprime_flag: bool
    noisy_flag: bool
    unresolved_flag: bool
    max_leaf_eta: float
    max_borrow_metric: float
    max_near_face_jump_h2: float
    max_sprime_used: float
    n_tiny_leaves: int
    n_borrowed_leaves: int
    n_corrected_leaves: int = 0
    n_normal_hybrid_leaves: int = 0

    @property
    def any_flagged(self) -> bool:
        """Whether any diagnostic flag was raised."""
        return any((
            self.leaf_eta_flag, self.borrow_flag, self.leaf_geo_flag,
            self.sprime_flag, self.noisy_flag, self.unresolved_flag,
        ))


@dataclass(frozen=True)
class LocalExtensionResult:
    """Output of :meth:`LocalCutCellExtension.extend`."""

    density_filled: np.ndarray
    leaf_lower: np.ndarray
    leaf_h: np.ndarray
    leaf_grid_ijk: np.ndarray
    nodes_filled: np.ndarray
    chosen_lender: np.ndarray
    chosen_degree: np.ndarray
    leaf_eta_total: np.ndarray
    eta_abs: float
    diagnostics: ExtensionDiagnostics


class LocalCutCellExtension:
    """Uniform-grid curved-cell local extension with local_fit / normal_hybrid."""

    def __init__(
        self, surface: ParametricSurface3D, n_per_axis: int = 16, *,
        outside_layer_width: float = 1.75,
        lender_search_limit: float = _cb._LENDER_SEARCH_LIMIT, margin: int = 2,
        piece_gauss_order: int = 6, enforce_sprime_on_select: bool = False,
        oversample_cut_cells: bool | None = None,
        cut_cell_samples: int | None = None,
        connected_sample_mode: Literal["lattice", "graph"] = "lattice",
        tol: float | None = None,
        mode: Literal["local_fit", "normal_hybrid"] = "local_fit",
        workers: int = 1,
    ) -> None:
        if mode not in ("local_fit", "normal_hybrid"):
            raise ValueError(f"unsupported extension mode {mode!r}")
        if connected_sample_mode not in ("lattice", "graph"):
            raise ValueError(
                f"unsupported connected_sample_mode {connected_sample_mode!r}"
            )
        self.mode, self.tol = mode, (None if tol is None else float(tol))
        self.max_degree, auto_m, self.allow_nodal_correction = (
            _cb.select_order_adaptive_params(self.tol) if self.tol is not None
            else (None, _cb._OVERSAMPLED_M_CALL, True)
        )
        self.oversample_cut_cells = (
            (self.tol is not None or mode == "normal_hybrid")
            if oversample_cut_cells is None else bool(oversample_cut_cells)
        )
        self.cut_cell_samples = (
            auto_m if cut_cell_samples is None else int(cut_cell_samples)
        )
        if self.cut_cell_samples <= 0:
            raise ValueError("cut_cell_samples must be positive")
        self.surface, self.n_per_axis, self.margin = (
            surface, int(n_per_axis), int(margin)
        )
        self.h = 2.0 / float(self.n_per_axis)
        self.origin = np.array([-1.0, -1.0, -1.0], float)
        self.outside_layer_width = float(outside_layer_width)
        self.lender_search_limit = float(lender_search_limit)
        self.connected_sample_mode = connected_sample_mode
        self._workers = max(1, int(workers))
        self._enforce_sprime_on_select = bool(enforce_sprime_on_select)
        self.sample_spacing = 0.15 * self.h
        self.surface.ensure_samples(self.sample_spacing)
        self._sample_normals = compute_sample_normals(
            self.surface, self.sample_spacing
        )
        self._grid_n = self.n_per_axis + 2 * self.margin
        (
            all_ijk, all_lo, cls, c_dep, self.body_scale,
            self.inner_grid_ids, self.cut_grid_ids, self._grid_to_active,
            self._active_ijk, self._active_lo, self.active_inside,
        ) = _classify_uniform_grid(
            self.surface, self.n_per_axis, self.margin, self.h, self.origin,
            self.sample_spacing, self._sample_normals,
        )
        self.n_inner, self.n_cut = len(self.inner_grid_ids), len(self.cut_grid_ids)
        self._cut_sample_coords = np.zeros((0, 3))
        self._cut_sample_offsets = np.zeros(self.n_cut + 1, np.int64)
        self._cut_sample_starts = np.zeros(self.n_cut, np.int64)
        self._cut_sample_ends = np.zeros(self.n_cut, np.int64)
        self._hybrid_sample_coords = np.zeros((0, 3))
        self.normal_collars: list[NormalCollarRecord | None] = [None] * self.n_cut
        min_pts = (
            _cb._OVERSAMPLED_MIN_PIECE_POINTS
            if (self.oversample_cut_cells and self.allow_nodal_correction) else None
        )
        base_ord = (
            max(int(piece_gauss_order), 6)
            if (self.oversample_cut_cells and self.mode == "local_fit")
            else int(piece_gauss_order)
        )
        self._setup_cut_fits(base_ord, min_pts)
        self.n_source_samples = (
            self.n_inner * _NODES_PER_BOX + len(self._cut_sample_coords)
            if self.oversample_cut_cells
            else (self.n_inner + self.n_cut) * _NODES_PER_BOX
        )
        self.shares = np.array([p.share for p in self.pieces])
        self.volumes = np.array([p.volume for p in self.pieces])
        self.outside_grid_ids, self.outside_donors = _build_outside_layer(
            self, all_ijk, all_lo, cls, c_dep
        )
        self.n_outside = len(self.outside_grid_ids)
        self.n_filled = self.n_inner + self.n_cut + self.n_outside
        self.filled_ijk = np.concatenate(
            [self._active_ijk, all_ijk[self.outside_grid_ids]]
        )
        self.filled_lo = np.concatenate(
            [self._active_lo, all_lo[self.outside_grid_ids]]
        )
        self.filled_h = np.full(self.n_filled, self.h)
        self.layer_donor_cut = np.concatenate(
            [np.arange(self.n_cut, dtype=np.int64), self.outside_donors]
        )
        no_fit = np.array([
            self.fits[k] is None and self.normal_collars[k] is None
            for k in range(self.n_cut)
        ], bool)
        self.tiny_indices = np.flatnonzero(
            (self.shares < self.lender_search_limit) | no_fit
        )
        self.neighbor_cuts = [
            np.sort(c) for c in _cut_neighbor_lookup(
                self, range(self.n_cut), _cb._NEIGHBOR_OFFSETS_26
            )
        ]
        self.reach_by_tiny: dict[int, LenderReachData] = {}
        for k in (int(kr) for kr in self.tiny_indices):
            crows = np.flatnonzero(self.layer_donor_cut == k)
            z_o, d_o = _sample_outside_reach_pts(
                self.surface, self.filled_lo[self.n_inner + crows], self.h,
                self.h, self.sample_spacing,
            )
            cands = ([k] if self.fits[k] is not None else []) + [
                int(j) for j in self.neighbor_cuts[k]
                if self.fits[int(j)] is not None
            ]
            self.reach_by_tiny[k] = _compute_lender_reach(
                k, self._active_lo[self.n_inner + k], self.h, self.pieces[k],
                z_o, d_o, cands, self.fits,
            )

    def _set_r3_samples(self, cut_subset: set[int] | None = None) -> None:
        targets = (
            list(range(self.n_cut)) if cut_subset is None else sorted(cut_subset)
        )
        chunks = [np.zeros((0, 3)) for _ in range(self.n_cut)]
        for k, pk in _sample_r3_for_cuts(self, targets, workers=self._workers):
            chunks[k] = pk
        offs = np.concatenate([[0], np.cumsum([len(c) for c in chunks])])
        self._cut_sample_coords = (
            np.concatenate(chunks, 0) if offs[-1] else np.zeros((0, 3))
        )
        self._cut_sample_offsets = offs
        self._cut_sample_starts = offs[:-1].copy()
        self._cut_sample_ends = offs[1:].copy()

    def _piece_for_cut(
        self, k: int, n_gauss: int, min_points: int | None = None
    ) -> CutPieceGeometry:
        return compute_cut_piece(
            self.surface, self._active_lo[self.n_inner + k], self.h,
            n_gauss=n_gauss, sample_spacing=self.sample_spacing,
            min_points=min_points, sample_normals=self._sample_normals,
        )

    def _setup_cut_fits(self, base_order: int, min_pts_over: int | None) -> None:
        if self.mode == "normal_hybrid":
            g_low = min(base_order, 3)
            self.pieces = _cb._map_parallel(
                lambda k: self._piece_for_cut(k, g_low), range(self.n_cut),
                self._workers,
            )
            self.normal_collars, self._hybrid_sample_coords = (
                build_normal_collar_records(
                    self.surface, self.pieces, self._active_lo[self.n_inner :],
                    self.active_inside[self.n_inner :], self.h,
                    sample_spacing=self.sample_spacing,
                    sample_normals=self._sample_normals,
                    lender_search_limit=self.lender_search_limit, tol=self.tol,
                )
            )
            fb = [k for k in range(self.n_cut) if self.normal_collars[k] is None]
            if self.oversample_cut_cells and fb:
                self._set_r3_samples(_r3_neighborhood(self, fb))
            self.fits: list[CutCellFitRecord | None] = [None] * self.n_cut
            if fb:
                def _fb_one(k: int):
                    pk = self.pieces[k]
                    if (
                        self.oversample_cut_cells and pk.volume > 0.0
                        and min_pts_over is not None
                        and len(pk.points) < min_pts_over
                    ):
                        pk = self._piece_for_cut(k, max(base_order, 6), min_pts_over)
                    return k, pk, self._fit_one_cut_from_piece(k, pk)
                for kf, pf, ff in _cb._map_parallel(_fb_one, fb, self._workers):
                    self.pieces[kf], self.fits[kf] = pf, ff
            return
        if self.oversample_cut_cells and self.n_cut > 0:
            self._set_r3_samples()
        built = _cb._map_parallel(
            lambda k: (
                p := self._piece_for_cut(k, base_order, min_pts_over),
                self._fit_one_cut_from_piece(k, p),
            ),
            range(self.n_cut), self._workers,
        )
        self.pieces = [it[0] for it in built]
        self.fits = [it[1] for it in built]

    def _fit_one_cut_from_piece(
        self, k: int, piece: CutPieceGeometry
    ) -> CutCellFitRecord | None:
        om = ~self.active_inside[self.n_inner + k]
        out_n = self._active_lo[self.n_inner + k][None] + self.h * _BOX_NODES[om]
        q_impl = (
            _connected_oversampled_samples if self.oversample_cut_cells
            else _connected_inside_nodes
        )
        return _fit_single_cut_leaf(
            k, piece, lambda bl, bh: q_impl(self, k, piece, bl, bh),
            out_n, self.body_scale,
            enforce_sprime_on_select=self._enforce_sprime_on_select,
            oversampled=self.oversample_cut_cells, max_degree=self.max_degree,
            allow_nodal_correction=self.allow_nodal_correction, target_tol=self.tol,
        )

    def save_geometry(
        self, path: str | pathlib.Path, *, compressed: bool = False
    ) -> pathlib.Path:
        """Save all geometry-only precomputation to *path* (``.npz``)."""
        return save_extension_geometry(self, path, compressed=compressed)

    @classmethod
    def load_geometry(
        cls, path: str | pathlib.Path, surface: ParametricSurface3D, *,
        workers: int = 1,
    ) -> LocalCutCellExtension:
        """Reload a geometry-only extension saved by :meth:`save_geometry`."""
        return load_extension_geometry(path, surface, workers=workers)

    @property
    def source_sample_coords(self) -> np.ndarray:
        """Return 3D coordinates of all source samples used by :meth:`extend`."""
        if self.oversample_cut_cells:
            in_pts = (
                self._active_lo[: self.n_inner, None] + self.h * _BOX_NODES[None]
            ).reshape(-1, 3)
            return (
                np.concatenate([in_pts, self._cut_sample_coords])
                if len(self._cut_sample_coords) else in_pts
            )
        return (self._active_lo[:, None] + self.h * _BOX_NODES[None]).reshape(-1, 3)

    def sample_source_samples(
        self, rhs_fn: Callable[[np.ndarray], np.ndarray], *,
        noise_eps: float = 0.0, noise_seed: int = 79,
    ) -> np.ndarray:
        """Evaluate *rhs_fn* on all oversampled source points."""
        v = np.asarray(rhs_fn(self.source_sample_coords), float).reshape(-1)
        return add_nodal_noise(v, noise_eps, noise_seed) if noise_eps > 0.0 else v

    def sample_source_nodes(
        self, rhs_fn: Callable[[np.ndarray], np.ndarray], *,
        noise_eps: float = 0.0, noise_seed: int = 79,
    ) -> np.ndarray:
        """Evaluate *rhs_fn* on all interior nodes (inner then cut)."""
        return _sample_active_nodes(
            self._active_lo, self.h, self.active_inside, rhs_fn,
            noise_eps, noise_seed,
        )

    def extend(
        self, rhs_fn_or_values: Callable[[np.ndarray], np.ndarray] | np.ndarray, *,
        lender_mode: Literal[
            "lender", "none", "largest_neighbor_fixed_degree"
        ] = "lender",
        noise_eps: float = 0.0, noise_seed: int = 79, exact_on_tiny: bool = False,
        legacy_limit: float = _cb._LENDER_SEARCH_LIMIT,
        potential_scale_m: float = 1.0,
    ) -> LocalExtensionResult:
        """Extend a source to all filled leaves using local fit and lender rule."""
        rhs_cb = rhs_fn_or_values if callable(rhs_fn_or_values) else None
        if (
            self.mode == "normal_hybrid"
            and len(self._hybrid_sample_coords) > 0 and rhs_cb is None
        ):
            raise ValueError('mode="normal_hybrid" requires a callable rhs_fn')
        if self.oversample_cut_cells:
            f_flat = (
                self.sample_source_samples(
                    rhs_cb, noise_eps=noise_eps, noise_seed=noise_seed
                )
                if rhs_cb is not None
                else np.asarray(rhs_fn_or_values, float).reshape(-1)
            )
            if len(f_flat) != self.n_source_samples:
                raise ValueError(
                    f"oversample_cut_cells=True requires length "
                    f"{self.n_source_samples}, got {len(f_flat)}"
                )
            f_inner = f_flat[: self.n_inner * _NODES_PER_BOX].reshape(
                self.n_inner, _NODES_PER_BOX
            )
        else:
            f_act = (
                self.sample_source_nodes(
                    rhs_cb, noise_eps=noise_eps, noise_seed=noise_seed
                )
                if rhs_cb is not None
                else np.asarray(rhs_fn_or_values, float).reshape(
                    self.n_inner + self.n_cut, _NODES_PER_BOX
                )
            )
            f_flat, f_inner = f_act.reshape(-1), f_act[: self.n_inner]

        hyb_cut: dict[int, np.ndarray] = {}
        hyb_out: dict[int, np.ndarray] = {}
        h_degs: dict[int, int] = {}
        h_etas: dict[int, float] = {}
        if self.mode == "normal_hybrid" and len(self._hybrid_sample_coords) > 0:
            assert rhs_cb is not None
            f_col = np.asarray(rhs_cb(self._hybrid_sample_coords), float).reshape(-1)
            if noise_eps > 0.0:
                f_col = add_nodal_noise(f_col, noise_eps, noise_seed)
            cut_lo, cut_in = (
                self._active_lo[self.n_inner :], self.active_inside[self.n_inner :]
            )
            hyb_m = np.zeros((self.n_cut, _NODES_PER_BOX), bool)
            h_ids = [k for k, r in enumerate(self.normal_collars) if r is not None]
            hyb_m[h_ids] = cut_in[h_ids]
            f_ci = _sample_active_nodes(
                cut_lo, self.h, hyb_m, rhs_cb, noise_eps, noise_seed
            )
            hyb_cut, hyb_out, h_degs, h_etas, failed = evaluate_normal_hybrid_leaves(
                self.normal_collars, f_col, cut_lo, cut_in, f_ci,
                self.filled_lo[self.n_inner + self.n_cut :], self.outside_donors,
                self.h, outside_layer_width=self.outside_layer_width, tol=self.tol,
            )
            if failed:
                self._ensure_fallback_3d_fits(failed)
                if self.oversample_cut_cells:
                    f_flat = self.sample_source_samples(
                        rhs_cb, noise_eps=noise_eps, noise_seed=noise_seed
                    )

        fit_ids = [
            k for k in range(self.n_cut)
            if k not in hyb_cut and self.fits[k] is not None
        ]
        d_l, a_l, sig_a, sw_a, own_deg, own_eta, own_drop = _solve_cut_fits_common(
            self.fits, f_flat, fit_ids, self._workers
        )
        for kh, dh in h_degs.items():
            own_deg[kh], own_eta[kh] = dh, h_etas[kh]

        chosen_l = np.arange(self.n_cut, dtype=np.int64)
        chosen_d, l_cost = own_deg.copy(), np.full(self.n_cut, math.inf)
        if lender_mode == "lender":
            for k in (int(kr) for kr in self.tiny_indices):
                reach = self.reach_by_tiny[k]
                if len(reach.candidate_lenders):
                    chosen_l[k], chosen_d[k], l_cost[k] = select_lender_and_degree(
                        reach, a_l, sig_a, sw_a
                    )
        elif lender_mode == "largest_neighbor_fixed_degree":
            cut_ijk = self._active_ijk[self.n_inner :]
            for k in range(self.n_cut):
                if self.shares[k] < legacy_limit or self.fits[k] is None:
                    nbrs = [
                        int(j) for j in self.neighbor_cuts[k]
                        if self.fits[int(j)] is not None
                    ]
                    if nbrs:
                        fn = [
                            j for j in nbrs
                            if int(np.sum(np.abs(cut_ijk[j] - cut_ijk[k]))) == 1
                        ]
                        bj = max(fn or nbrs, key=lambda j: (self.volumes[j], -j))
                        chosen_l[k], chosen_d[k] = bj, own_deg[bj]
        elif lender_mode != "none":
            raise ValueError(f"unsupported lender_mode {lender_mode!r}")

        density = np.zeros((self.n_filled, _NODES_PER_BOX), float)
        density[: self.n_inner] = f_inner
        n_corr = _fill_layer_density(
            density, self.n_inner, self.n_cut, self.layer_donor_cut, self.fits,
            d_l, chosen_l, chosen_d, self.filled_lo, self.filled_h,
            hyb_cut=hyb_cut, hyb_out=hyb_out,
        )
        if exact_on_tiny:
            if rhs_cb is None:
                raise ValueError("exact_on_tiny=True requires a callable rhs_fn")
            tiny_m = self.shares < self.lender_search_limit
            for off, dk in enumerate(self.layer_donor_cut):
                if tiny_m[int(dk)]:
                    p_off = (
                        self.filled_lo[self.n_inner + off][None]
                        + self.h * _BOX_NODES
                    )
                    density[self.n_inner + off] = np.asarray(
                        rhs_cb(p_off), float
                    ).reshape(_NODES_PER_BOX)

        leaf_eta = own_eta + own_drop
        eta_abs = max(
            float(np.max(leaf_eta)) if len(leaf_eta) else 0.0,
            _cb._estimate_inner_leaf_eta(density[: self.n_inner], self.h),
        )
        diag = self._build_diagnostics(
            density, chosen_l, chosen_d, d_l, a_l, sig_a, own_deg, own_eta,
            l_cost, leaf_eta, f_flat, lender_mode, potential_scale_m,
            n_corr, len(hyb_cut),
        )
        if (nodes_f := getattr(self, "_filled_nodes_cache", None)) is None:
            nodes_f = (
                self.filled_lo[:, None] + self.h * _BOX_NODES[None]
            ).reshape(-1, 3)
            self._filled_nodes_cache = nodes_f
        return LocalExtensionResult(
            density, self.filled_lo.copy(), self.filled_h.copy(),
            self.filled_ijk.copy(), nodes_f, chosen_l, chosen_d,
            leaf_eta, eta_abs, diag,
        )

    def _build_diagnostics(
        self, density: np.ndarray, chosen_l: np.ndarray, chosen_d: np.ndarray,
        d_l: list[np.ndarray | None], a_l: list[np.ndarray | None],
        sig_a: np.ndarray, own_deg: np.ndarray, own_eta: np.ndarray,
        l_cost: np.ndarray, leaf_eta: np.ndarray, f_flat: np.ndarray,
        lender_mode: str, potential_scale_m: float, n_corr: int, n_hyb: int,
    ) -> ExtensionDiagnostics:
        m_ref = max(float(potential_scale_m), 1e-30)
        b_mask = chosen_l != np.arange(self.n_cut)
        n_b = int(np.sum(b_mask))
        max_b = max_jh2 = b_met = 0.0
        if lender_mode != "none" and n_b > 0:
            for k in (int(kr) for kr in np.flatnonzero(b_mask)):
                fk, dk, own_b = self.fits[k], d_l[k], math.inf
                if fk is not None and dk is not None:
                    f_own = fk.eval_stored_leaf_nodes(
                        fk.truncated_coefficients(dk, int(own_deg[k]))
                    )
                    l2_d = 0.0
                    if len(fk.piece.points):
                        dn = _cb._interp_leaf_nodes_to_points(
                            density[self.n_inner + k] - f_own,
                            self._active_lo[self.n_inner + k], self.h,
                            fk.piece.points,
                        )
                        l2_d = fk.w_k * float(
                            np.linalg.norm(np.sqrt(fk.piece.weights) * dn)
                        )
                    own_b = float(own_eta[k]) + l2_d
                if math.isfinite(est_k := min(own_b, float(l_cost[k]))):
                    max_b = max(max_b, est_k)
            if (fidx := getattr(self, "_face_jump_index_cache", None)) is None:
                fidx = FaceJumpIndex(self.filled_ijk, self.filled_lo, self.h)
                self._face_jump_index_cache = fidx
            bf = np.zeros(self.n_filled, bool)
            bf[self.n_inner :] = b_mask[self.layer_donor_cut]
            bf_ids = np.flatnonzero((fidx.left >= 0) & (fidx.right >= 0))
            if len(bf_ids) and len(
                cf := bf_ids[bf[fidx.left[bf_ids]] | bf[fidx.right[bf_ids]]]
            ):
                d_c: dict[int, tuple[bool, np.ndarray | None]] | None = getattr(
                    self, "_diag_face_wt_cache", None
                )
                if d_c is None:
                    d_c = {}
                    self._diag_face_wt_cache = d_c
                miss = np.array([int(f) for f in cf if int(f) not in d_c], np.int64)
                if len(miss):
                    c_dep = self.surface.find_foot_points(
                        fidx.centers[miss], sample_spacing=self.sample_spacing
                    ).depth
                    nm = np.abs(c_dep) <= 1.5 * self.h
                    for fi in miss[~nm]:
                        d_c[int(fi)] = (False, None)
                    if len(nf_m := miss[nm]):
                        pd = self.surface.find_foot_points(
                            fidx.face_points(nf_m).reshape(-1, 3),
                            sample_spacing=self.sample_spacing,
                        ).depth.reshape(len(nf_m), 64)
                        wt_m = _cb._rho_bernstein(np.abs(pd) / self.h) ** -16.0
                        for idx_f, fi in enumerate(nf_m):
                            d_c[int(fi)] = (True, wt_m[idx_f])
                nf = np.array([int(f) for f in cf if d_c[int(f)][0]], np.int64)
                if len(nf):
                    wts_nf = [w for f in nf if (w := d_c[int(f)][1]) is not None]
                    wt = np.stack(wts_nf, 0)
                    max_jh2 = float(np.max(fidx.jumps(density, nf) * wt)) * (
                        self.h * self.h
                    )
            b_met = max_b + 1e-4 * max_jh2
        max_sp = _max_sprime_used(self.fits, chosen_l, chosen_d)
        f_sc = max(float(np.max(np.abs(f_flat))) if len(f_flat) else 0.0, 1e-30)
        unres = any(
            max(float(ak[fk.degree]), float(ak[fk.degree - 1]))
            > max(
                1e-6 * max(float(ak[0]), float(ak[1]), 1e-300),
                16.0 * sig_a[k] ** 2,
            )
            for k in range(self.n_cut)
            if (ak := a_l[k]) is not None
            and (fk := self.fits[k]) is not None and fk.degree >= 3
        )
        geo_flag = any(
            ((fk := self.fits[k]) is None or fk.leaf_geo)
            and self.normal_collars[k] is None
            for k in range(self.n_cut)
        )
        return ExtensionDiagnostics(
            bool(np.any(leaf_eta > 1e-8 * m_ref)),
            lender_mode != "none" and n_b > 0 and b_met > 1e-8 * m_ref,
            geo_flag, max_sp > _cb._MAX_NOISE_GAIN,
            bool(np.any(sig_a > 1e-4 * f_sc)),
            unres, float(np.max(leaf_eta)) if len(leaf_eta) else 0.0,
            b_met, max_jh2, max_sp, len(self.tiny_indices), n_b, n_corr, n_hyb,
        )

    def _ensure_fallback_3d_fits(self, cut_indices: Sequence[int]) -> None:
        missing = [int(k) for k in cut_indices if self.fits[int(k)] is None]
        if not missing:
            return
        if self.oversample_cut_cells:
            unbuilt = [
                k for k in sorted(_r3_neighborhood(self, missing))
                if self._cut_sample_ends[k] <= self._cut_sample_starts[k]
            ]
            if unbuilt:
                chunks, cur = [], len(self._cut_sample_coords)
                for ku, pu in _sample_r3_for_cuts(self, unbuilt, workers=1):
                    self._cut_sample_starts[ku], cur = cur, cur + len(pu)
                    self._cut_sample_ends[ku] = cur
                    if len(pu):
                        chunks.append(pu)
                if chunks:
                    self._cut_sample_coords = (
                        np.concatenate([self._cut_sample_coords, *chunks])
                        if len(self._cut_sample_coords) else np.concatenate(chunks)
                    )
                self.n_source_samples = (
                    self.n_inner * _NODES_PER_BOX + len(self._cut_sample_coords)
                )
        min_p = (
            _cb._OVERSAMPLED_MIN_PIECE_POINTS
            if (self.oversample_cut_cells and self.allow_nodal_correction) else None
        )
        for k in missing:
            pk = self.pieces[k]
            if min_p is not None and pk.volume > 0.0 and len(pk.points) < min_p:
                pk = self.pieces[k] = self._piece_for_cut(k, 6, min_p)
            self.fits[k] = self._fit_one_cut_from_piece(k, pk)
