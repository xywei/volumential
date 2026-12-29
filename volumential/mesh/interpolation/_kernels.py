# SPDX-License-Identifier: MIT
"""Loopty ``@kernel`` definitions and checked OpenCL schedules for interpolation."""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Int,
    Ragged,
    Real,
    Schedule,
    kernel,
    reduce_min,
    reduce_sum,
    scratch,
)
from loopty.math import abs as labs, exp2, ipow, where

from volumential._runtime.schedule import parallel_1d


T_int = DType("T_int", default=Int, kind="integer")
T_val = DType("T_val", default=Real, kind="inexact")
T_coord = DType("T_coord", default=Real, kind="inexact")
T_work = DType("T_work", default=Real, kind="inexact")
T_out = DType("T_out", default=Real, kind="inexact")


# {{{ Pure tracing helpers for Loopty @kernel bodies


def _det2_expr(ux, uy, vx, vy, wx, wy):
    """2D oriented simplex twice-area determinant for vertices ``(u, v, w)``."""
    return (vx - ux) * (wy - uy) - (wx - ux) * (vy - uy)


def _det3_expr(ux, uy, uz, vx, vy, vz, wx, wy, wz, zx, zy, zz):
    """3D oriented simplex six-volume determinant for ``(u, v, w, z)``."""
    return (
        (vx - ux) * ((wy - uy) * (zz - uz) - (wz - uz) * (zy - uy))
        - (wx - ux) * ((vy - uy) * (zz - uz) - (vz - uz) * (zy - uy))
        + (zx - ux) * ((vy - uy) * (wz - uz) - (vz - uz) * (wy - uy))
    )


def _in_simplex_2d(px, py, mv, mvi, iel):
    """Test whether ``(px, py)`` lies in triangle *iel* (tol ``-1e-12``)."""
    ax, ay = mv[0, mvi[iel, 0]], mv[1, mvi[iel, 0]]
    bx, by = mv[0, mvi[iel, 1]], mv[1, mvi[iel, 1]]
    cx, cy = mv[0, mvi[iel, 2]], mv[1, mvi[iel, 2]]
    s0 = _det2_expr(px, py, bx, by, cx, cy)
    s1 = _det2_expr(ax, ay, px, py, cx, cy)
    s2 = _det2_expr(ax, ay, bx, by, px, py)
    return (s0 * s1 >= -1e-12) & (s0 * s2 >= -1e-12) & (s1 * s2 >= -1e-12)


def _in_simplex_3d(px, py, pz, mv, mvi, iel):
    """Predicate testing whether ``(px, py, pz)`` lies in tetrahedron *iel*."""
    ax, ay, az = mv[0, mvi[iel, 0]], mv[1, mvi[iel, 0]], mv[2, mvi[iel, 0]]
    bx, by, bz = mv[0, mvi[iel, 1]], mv[1, mvi[iel, 1]], mv[2, mvi[iel, 1]]
    cx, cy, cz = mv[0, mvi[iel, 2]], mv[1, mvi[iel, 2]], mv[2, mvi[iel, 2]]
    dx, dy, dz = mv[0, mvi[iel, 3]], mv[1, mvi[iel, 3]], mv[2, mvi[iel, 3]]
    s0 = _det3_expr(px, py, pz, bx, by, bz, cx, cy, cz, dx, dy, dz)
    s1 = _det3_expr(ax, ay, az, px, py, pz, cx, cy, cz, dx, dy, dz)
    s2 = _det3_expr(ax, ay, az, bx, by, bz, px, py, pz, dx, dy, dz)
    s3 = _det3_expr(ax, ay, az, bx, by, bz, cx, cy, cz, px, py, pz)
    return (
        (s0 * s1 >= -1e-12)
        & (s0 * s2 >= -1e-12)
        & (s0 * s3 >= -1e-12)
        & (s1 * s2 >= -1e-12)
        & (s1 * s3 >= -1e-12)
        & (s2 * s3 >= -1e-12)
    )


def _in_simplex_nd(dim, source_points, sid, mv, mvi, iel):
    """Test whether point *sid* lies in simplex *iel* for ``dim`` in (2, 3)."""
    if dim == 2:
        return _in_simplex_2d(
            source_points[0, sid], source_points[1, sid], mv, mvi, iel
        )
    return _in_simplex_3d(
        source_points[0, sid],
        source_points[1, sid],
        source_points[2, sid],
        mv,
        mvi,
        iel,
    )


def _bary_basis_1d(t_val, blpoints, blweights, idx, has_ex, denom_val):
    """Evaluate 1D barycentric Lagrange basis ``idx`` at coordinate *t_val*."""
    pt = blpoints[idx]
    return where(
        has_ex > 0.0,
        where(t_val == pt, 1.0, 0.0),
        (blweights[idx] / where(t_val == pt, 1.0, t_val - pt)) / denom_val,
    )


def _bary_basis_nd(
    dim, ipair, mid, tplt, blpoints, blweights, mode_axis, has_exact, denom
):
    """Tensor product of 1D barycentric Lagrange bases over ``0..dim-1``."""
    prod = _bary_basis_1d(
        tplt[ipair, 0],
        blpoints,
        blweights,
        mode_axis[0, mid],
        has_exact[ipair, 0],
        denom[ipair, 0],
    )
    for ax in range(1, dim):
        prod = prod * _bary_basis_1d(
            tplt[ipair, ax],
            blpoints,
            blweights,
            mode_axis[ax, mid],
            has_exact[ipair, ax],
            denom[ipair, ax],
        )
    return prod


def _bernstein_monomial_nd(dim, islot, ib, barycentric, bernstein_alpha):
    """Product ``prod_{k=0}^{dim} barycentric[k, islot]**alpha[k, ib]``."""
    prod = ipow(barycentric[0, islot], bernstein_alpha[0, ib])
    for k in range(1, dim + 1):
        prod = prod * ipow(barycentric[k, islot], bernstein_alpha[k, ib])
    return prod


def _mode_id_nd(dim, ib, m, q_order, best_r_buf):
    """Lexicographic mode ID from ``best_r_buf[ib, m, 0..dim-1]``."""
    idx = best_r_buf[ib, m, 0]
    for ax in range(1, dim):
        idx = idx * q_order + best_r_buf[ib, m, ax]
    return idx


def _all_axes_within_tol(dim, ib, m, tol, min_d_buf):
    """Conjunction ``min_d_buf[ib, m, ax] <= tol`` across ``0..dim-1``."""
    ok = min_d_buf[ib, m, 0] <= tol
    for ax in range(1, dim):
        ok = ok & (min_d_buf[ib, m, ax] <= tol)
    return ok


# }}}


# {{{ Top-level loopty 0.8 @kernel definitions


@kernel
def from_meshmode_resampling(
    rsplm: Arr[Fin[n_source_slots], Fin[nunit_dofs], T_val],  # noqa: F821
    dof_by_el: Arr[Fin[nelements], Fin[nunit_dofs], T_val],  # noqa: F821
    source_element_indices: Arr[Fin[n_source_slots], Fin[nelements]],  # noqa: F821
    sources_in_element_lists: Arr[
        Fin[n_source_slots], Distinct[Fin[nsources]]  # noqa: F821
    ],
    source_vec: Arr[Fin[nsources], T_val],  # noqa: F821
):
    """Apply per-slot resampling matrix ``rsplm`` into ``source_vec``."""
    for islot in rsplm.dom:
        source_vec[sources_in_element_lists[islot]] = reduce_sum(
            rsplm[islot, idof] * dof_by_el[source_element_indices[islot], idof]
            for idof in rsplm.dom[islot]
        )


@kernel
def from_meshmode_map(
    source_element_indices: Arr[Fin[n_source_slots], Fin[nelements]],  # noqa: F821
    sources_in_element_lists: Arr[Fin[n_source_slots], Fin[nsources]],  # noqa: F821
    mesh_vertex_indices: Arr[
        Fin[nelements], Fin[dim + 1], Fin[n_mesh_vertices]  # noqa: F821
    ],
    mesh_vertices: Arr[Fin[dim], Fin[n_mesh_vertices], T_coord],  # noqa: F821
    source_points: Arr[Fin[dim], Fin[nsources], T_coord],  # noqa: F821
    barycentric: Arr[Fin[dim + 1], Fin[n_source_slots], T_coord],  # noqa: F821
    *,
    dim: Const[int] = 2,
):
    """Map source points to barycentric coords in their enclosing simplex."""
    for islot in source_element_indices.dom:
        sid = sources_in_element_lists[islot]
        iel = source_element_indices[islot]
        if dim == 2:
            ax = mesh_vertices[0, mesh_vertex_indices[iel, 0]]
            ay = mesh_vertices[1, mesh_vertex_indices[iel, 0]]
            bx = mesh_vertices[0, mesh_vertex_indices[iel, 1]]
            by = mesh_vertices[1, mesh_vertex_indices[iel, 1]]
            cx = mesh_vertices[0, mesh_vertex_indices[iel, 2]]
            cy = mesh_vertices[1, mesh_vertex_indices[iel, 2]]
            px = source_points[0, sid]
            py = source_points[1, sid]
            det = (bx - ax) * (cy - ay) - (cx - ax) * (by - ay)
            lam1 = ((px - ax) * (cy - ay) - (cx - ax) * (py - ay)) / det
            lam2 = ((bx - ax) * (py - ay) - (px - ax) * (by - ay)) / det
            barycentric[0, islot] = 1.0 - lam1 - lam2
            barycentric[1, islot] = lam1
            barycentric[2, islot] = lam2
        else:
            mv, mvi = mesh_vertices, mesh_vertex_indices
            ax, ay, az = mv[0, mvi[iel, 0]], mv[1, mvi[iel, 0]], mv[2, mvi[iel, 0]]
            bx, by, bz = mv[0, mvi[iel, 1]], mv[1, mvi[iel, 1]], mv[2, mvi[iel, 1]]
            cx, cy, cz = mv[0, mvi[iel, 2]], mv[1, mvi[iel, 2]], mv[2, mvi[iel, 2]]
            dx, dy, dz = mv[0, mvi[iel, 3]], mv[1, mvi[iel, 3]], mv[2, mvi[iel, 3]]
            px = source_points[0, sid]
            py = source_points[1, sid]
            pz = source_points[2, sid]
            det = _det3_expr(ax, ay, az, bx, by, bz, cx, cy, cz, dx, dy, dz)
            lam1 = _det3_expr(ax, ay, az, px, py, pz, cx, cy, cz, dx, dy, dz) / det
            lam2 = _det3_expr(ax, ay, az, bx, by, bz, px, py, pz, dx, dy, dz) / det
            lam3 = _det3_expr(ax, ay, az, bx, by, bz, cx, cy, cz, px, py, pz) / det
            barycentric[0, islot] = 1.0 - lam1 - lam2 - lam3
            barycentric[1, islot] = lam1
            barycentric[2, islot] = lam2
            barycentric[3, islot] = lam3


@kernel
def from_meshmode_basis(
    barycentric: Arr[Fin[dim + 1], Fin[n_source_slots], T_coord],  # noqa: F821
    bernstein_alpha: Arr[Fin[dim + 1], Fin[n_basis], np.int32],  # noqa: F821
    bernstein_coeffs: Arr[Fin[n_basis], T_out],  # noqa: F821
    basis_old_inverse: Arr[Fin[n_basis], Fin[nunit_dofs], T_out],  # noqa: F821
    rsplm: Arr[Fin[n_source_slots], Fin[nunit_dofs], T_out],  # noqa: F821
    *,
    dim: Const[int] = 2,
):
    """Tabulate nodal simplex resampling weights from barycentric coords."""
    for islot in rsplm.dom:
        for idof in rsplm.dom[islot]:
            rsplm[islot, idof] = reduce_sum(
                basis_old_inverse[ib, idof]
                * (
                    bernstein_coeffs[ib]
                    * _bernstein_monomial_nd(
                        dim, islot, ib, barycentric, bernstein_alpha
                    )
                )
                for ib in bernstein_coeffs.dom
            )


@kernel
def simplex_lookup(
    mesh_vertices: Arr[Fin[dim], Fin[n_mesh_vertices], T_coord],  # noqa: F821
    mesh_vertex_indices: Arr[
        Fin[nelements], Fin[dim + 1], Fin[n_mesh_vertices]  # noqa: F821
    ],
    source_points: Arr[Fin[dim], Fin[nsources], T_coord],  # noqa: F821
    leaf_sources: Arr[
        Fin[n_leaves], Ragged["lsrc"], Distinct[Fin[nsources]]  # noqa: F821, UP037
    ],
    leaf_cands: Arr[Fin[n_leaves], Fin[max_cands], Fin[nelements]],  # noqa: F821
    leaf_cand_counts: Arr[Fin[n_leaves], np.int32],  # noqa: F821
    not_found: np.int64,
    result: Arr[Fin[nsources], np.int64],  # noqa: F821
    *,
    dim: Const[int] = 2,
):
    """Assign each leaf source point to the minimum-index enclosing simplex."""
    for ileaf in leaf_sources.dom:
        for j in leaf_sources.dom[ileaf]:
            sid = leaf_sources[ileaf, j]
            if leaf_cands.dom[ileaf].size > 0:
                result[sid] = reduce_min(
                    where(
                        (k < leaf_cand_counts[ileaf])
                        & _in_simplex_nd(
                            dim,
                            source_points,
                            sid,
                            mesh_vertices,
                            mesh_vertex_indices,
                            leaf_cands[ileaf, k],
                        ),
                        leaf_cands[ileaf, k],
                        not_found,
                    )
                    for k in leaf_cands.dom[ileaf]
                )


@kernel
def volume_interp_pair(
    target_coords: Arr[Fin[dim], Fin[n_points], T_coord],  # noqa: F821
    box_centers: Arr[Fin[dim], Fin[n_boxes], T_coord],  # noqa: F821
    box_extents: Arr[Fin[n_boxes], np.float64],  # noqa: F821
    box_valid: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    box_pot_idx: Arr[Fin[n_boxes], Fin[n_box_modes], Fin[n_pot]],  # noqa: F821
    mode_axis: Arr[Fin[dim], Fin[n_box_modes], Fin[q_order]],  # noqa: F821
    blpoints: Arr[Fin[q_order], np.float64],  # noqa: F821
    blweights: Arr[Fin[q_order], np.float64],  # noqa: F821
    potential: Arr[Fin[n_pot], T_val],  # noqa: F821
    pair_tpid: Arr[Fin[n_pairs], Fin[n_points]],  # noqa: F821
    pair_box: Arr[Fin[n_pairs], Fin[n_boxes]],  # noqa: F821
    pair_val: Arr[Fin[n_pairs], T_out],  # noqa: F821
    pair_valid: Arr[Fin[n_pairs], np.int32],  # noqa: F821
    *,
    dim: Const[int] = 2,
):
    """Evaluate tensor-product barycentric Lagrange interp per (target, box)."""
    tplt = scratch((pair_val.dom, dim), np.float64)
    denom = scratch((pair_val.dom, dim), np.float64)
    has_exact = scratch((pair_val.dom, dim), np.float64)
    for ipair in pair_val.dom:
        tpid = pair_tpid[ipair]
        bid = pair_box[ipair]
        valid = box_valid[bid]
        pair_valid[ipair] = valid
        box_extent = box_extents[bid]
        for ax in tplt.dom[ipair]:
            tplt[ipair, ax] = (
                target_coords[ax, tpid] - box_centers[ax, bid]
            ) / box_extent + 0.5
        for ax in tplt.dom[ipair]:
            has_exact[ipair, ax] = reduce_sum(
                where(tplt[ipair, ax] == blpoints[r], 1.0, 0.0)
                for r in blpoints.dom
            )
            denom[ipair, ax] = reduce_sum(
                blweights[r]
                / where(
                    tplt[ipair, ax] == blpoints[r],
                    1.0,
                    tplt[ipair, ax] - blpoints[r],
                )
                for r in blpoints.dom
            )
        val = reduce_sum(
            _bary_basis_nd(
                dim,
                ipair,
                mid,
                tplt,
                blpoints,
                blweights,
                mode_axis,
                has_exact,
                denom,
            )
            * potential[box_pot_idx[bid, mid]]
            for mid in box_pot_idx.dom[bid]
        )
        pair_val[ipair] = where(valid != 0, val, 0.0)


@kernel
def volume_interp_reduce(
    pair_val: Arr[Fin[n_points], Ragged["near"], T_work],  # noqa: F821, UP037
    pair_valid: Arr[Fin[n_points], Ragged["near"], np.int32],  # noqa: F821, UP037
    p_out: Arr[Fin[n_points], T_out],  # noqa: F821
    multiplicity: Arr[Fin[n_points], np.int32],  # noqa: F821
):
    """Average valid pair contributions per target point into ``T_out``."""
    for tpid in p_out.dom:
        cnt = reduce_sum(pair_valid[tpid, k] for k in pair_valid.dom[tpid])
        tot = reduce_sum(pair_val[tpid, k] for k in pair_val.dom[tpid])
        multiplicity[tpid] = cnt
        p_out[tpid] = where(cnt > 0, tot / where(cnt > 0, cnt, 1), 0.0)


@kernel
def build_box_slot_idx(
    box_starts: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    box_counts: Arr[Fin[n_boxes], T_int],  # noqa: F821
    n_sources: np.int32,
    mode_offsets: Arr[Fin[n_modes], np.int32],  # noqa: F821
    box_valid: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    box_slot_idx: Arr[Fin[n_boxes], Fin[n_modes], np.int32],  # noqa: F821
):
    """Build per-box validity mask and tree-order source slot indices."""
    n_modes = box_slot_idx.dom[0].size
    for b in box_valid.dom:
        valid = (
            (box_counts[b] == n_modes)
            & (box_starts[b] >= 0)
            & (box_starts[b] + n_modes <= n_sources)
        )
        box_valid[b] = where(valid, np.int32(1), np.int32(0))
        for m in box_slot_idx.dom[b]:
            box_slot_idx[b, m] = where(
                valid, box_starts[b] + mode_offsets[m], np.int32(0)
            )


@kernel
def remap_box_pot_idx(
    box_valid: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    in_idx: Arr[Fin[n_boxes], Fin[n_modes], Fin[n_table]],  # noqa: F821
    table: Arr[Fin[n_table], np.int32],  # noqa: F821
    out_idx: Arr[Fin[n_boxes], Fin[n_modes], np.int32],  # noqa: F821
):
    """Remap per-box source slot indices through a 1D permutation table."""
    for b in box_valid.dom:
        valid = box_valid[b] != 0
        for m in out_idx.dom[b]:
            out_idx[b, m] = where(valid, table[in_idx[b, m]], np.int32(0))


@kernel
def box_extents_from_levels(
    box_levels: Arr[Fin[n_boxes], T_int],  # noqa: F821
    root_extent: np.float64,
    out: Arr[Fin[n_boxes], np.float64],  # noqa: F821
):
    """Compute per-box side lengths ``root_extent * 2**(-box_levels[b])``."""
    for b in out.dom:
        out[b] = root_extent * exp2(-1.0 * box_levels[b])


@kernel
def build_tbox_slot_idx(
    target_boxes: Arr[Fin[n_tboxes], Fin[n_boxes]],  # noqa: F821
    box_starts: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    box_counts: Arr[Fin[n_boxes], T_int],  # noqa: F821
    n_sources: np.int32,
    mode_offsets: Arr[Fin[n_modes], np.int32],  # noqa: F821
    tbox_valid: Arr[Fin[n_tboxes], np.int32],  # noqa: F821
    tbox_slot_idx: Arr[Fin[n_tboxes], Fin[n_modes], np.int32],  # noqa: F821
):
    """Build validity mask and source slot table for each target box."""
    n_modes = tbox_slot_idx.dom[0].size
    for ib in tbox_valid.dom:
        bid = target_boxes[ib]
        valid = (
            (box_counts[bid] == n_modes)
            & (box_starts[bid] >= 0)
            & (box_starts[bid] + n_modes <= n_sources)
        )
        tbox_valid[ib] = where(valid, np.int32(1), np.int32(0))
        for m in tbox_slot_idx.dom[ib]:
            tbox_slot_idx[ib, m] = where(
                valid, box_starts[bid] + mode_offsets[m], np.int32(0)
            )


@kernel
def box_mode_match(
    target_boxes: Arr[Fin[n_tboxes], Fin[n_boxes]],  # noqa: F821
    box_centers: Arr[Fin[dim], Fin[n_boxes], T_coord],  # noqa: F821
    box_levels: Arr[Fin[n_boxes], T_int],  # noqa: F821
    src_coords: Arr[Fin[dim], Fin[n_sources], T_coord],  # noqa: F821
    tbox_valid: Arr[Fin[n_tboxes], np.int32],  # noqa: F821
    tbox_slot_idx: Arr[Fin[n_tboxes], Fin[n_modes], Fin[n_sources]],  # noqa: F821
    interp_points_1d: Arr[Fin[q_order], np.float64],  # noqa: F821
    root_extent: np.float64,
    tol: np.float64,
    box_mode_ids: Arr[Fin[n_tboxes], Fin[n_modes], np.int64],  # noqa: F821
    box_unmatched: Arr[Fin[n_tboxes], Fin[n_modes], np.int64],  # noqa: F821
    *,
    dim: Const[int] = 2,
):
    """Match each box particle to its nearest tensor-product mode on device."""
    q_order = interp_points_1d.dom.size
    tplt_buf = scratch((tbox_valid.dom, box_mode_ids.dom[0], dim), np.float64)
    min_d_buf = scratch((tbox_valid.dom, box_mode_ids.dom[0], dim), np.float64)
    best_r_buf = scratch((tbox_valid.dom, box_mode_ids.dom[0], dim), np.int64)
    for ib in tbox_valid.dom:
        bid = target_boxes[ib]
        valid = tbox_valid[ib] != 0
        extent = root_extent * exp2(-1.0 * box_levels[bid])
        for m in box_mode_ids.dom[ib]:
            if interp_points_1d.dom.size > 0:
                sid = tbox_slot_idx[ib, m]
                for ax in tplt_buf.dom[ib, m]:
                    tplt_buf[ib, m, ax] = (
                        src_coords[ax, sid] - box_centers[ax, bid]
                    ) / extent + 0.5
                    min_d_buf[ib, m, ax] = reduce_min(
                        labs(tplt_buf[ib, m, ax] - interp_points_1d[r])
                        for r in interp_points_1d.dom
                    )
                    best_r_buf[ib, m, ax] = reduce_min(
                        where(
                            labs(tplt_buf[ib, m, ax] - interp_points_1d[r])
                            <= min_d_buf[ib, m, ax],
                            r,
                            q_order,
                        )
                        for r in interp_points_1d.dom
                    )
                box_mode_ids[ib, m] = where(
                    valid, _mode_id_nd(dim, ib, m, q_order, best_r_buf), m
                )
                box_unmatched[ib, m] = where(
                    valid & _all_axes_within_tol(dim, ib, m, tol, min_d_buf),
                    0,
                    where(valid, 1, 0),
                )


@kernel
def box_mode_invert(
    tbox_valid: Arr[Fin[n_tboxes], np.int32],  # noqa: F821
    box_mode_ids: Arr[Fin[n_tboxes], Fin[n_modes], Fin[n_modes]],  # noqa: F821
    tbox_slot_idx: Arr[Fin[n_tboxes], Fin[n_modes], np.int32],  # noqa: F821
    box_mode_counts: Arr[Fin[n_tboxes], Fin[n_modes], np.int64],  # noqa: F821
    inv_src_slot: Arr[Fin[n_tboxes], Fin[n_modes], np.int64],  # noqa: F821
):
    """Count mode hits and invert ``mode_id -> source_slot`` per box."""
    for ib in tbox_valid.dom:
        valid = tbox_valid[ib] != 0
        for mid in box_mode_counts.dom[ib]:
            box_mode_counts[ib, mid] = where(valid, 0, 1)
            inv_src_slot[ib, mid] = 0
        if valid:
            for m in box_mode_ids.dom[ib]:
                mid = box_mode_ids[ib, m]
                box_mode_counts[ib, mid] += 1
                inv_src_slot[ib, mid] += tbox_slot_idx[ib, m]


# }}}


# {{{ Checked OpenCL schedules


def _simplex_1d_schedule(
    kern, dim: int, loop_name: str, transform_kind: str, wg_size: int
) -> Schedule:
    if dim not in (2, 3):
        raise NotImplementedError(f"unsupported simplex dimension {dim}")
    k = kern.specialize(dim=int(dim))
    return parallel_1d(
        k, getattr(k, loop_name), transform_kind, wg_size, allow_auto=False
    )


@lru_cache(maxsize=16)
def from_meshmode_resampling_schedule(
    transform_kind: str = "cpu", wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``from_meshmode_resampling``."""
    return parallel_1d(
        from_meshmode_resampling,
        from_meshmode_resampling.islot,
        transform_kind,
        wg_size,
        allow_auto=False,
    )


@lru_cache(maxsize=16)
def from_meshmode_map_schedule(
    dim: int, transform_kind: str = "cpu", wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``from_meshmode_map``."""
    return _simplex_1d_schedule(
        from_meshmode_map, dim, "islot", transform_kind, wg_size
    )


@lru_cache(maxsize=16)
def from_meshmode_basis_schedule(
    dim: int, transform_kind: str = "cpu", wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``from_meshmode_basis``."""
    return _simplex_1d_schedule(
        from_meshmode_basis, dim, "islot", transform_kind, wg_size
    )


@lru_cache(maxsize=16)
def simplex_lookup_schedule(
    dim: int, transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``simplex_lookup``."""
    return _simplex_1d_schedule(
        simplex_lookup, dim, "ileaf", transform_kind, wg_size
    )


@lru_cache(maxsize=16)
def volume_interp_pair_schedule(
    dim: int, transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``volume_interp_pair``."""
    if dim not in (1, 2, 3):
        raise NotImplementedError(f"unsupported dimension {dim}")
    k = volume_interp_pair.specialize(dim=int(dim))
    sched = (
        Schedule(k, target="opencl")
        .contract(k.tplt, lambda ipair, ax: ax, memory="private")
        .contract(k.denom, lambda ipair, ax: ax, memory="private")
        .contract(k.has_exact, lambda ipair, ax: ax, memory="private")
    )
    return parallel_1d(
        k, k.ipair, transform_kind, wg_size, base=sched, allow_auto=False
    )


@lru_cache(maxsize=16)
def volume_interp_reduce_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``volume_interp_reduce``."""
    return parallel_1d(
        volume_interp_reduce,
        volume_interp_reduce.tpid,
        transform_kind,
        wg_size,
        allow_auto=False,
    )


@lru_cache(maxsize=16)
def build_box_slot_idx_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``build_box_slot_idx``."""
    return parallel_1d(
        build_box_slot_idx,
        build_box_slot_idx.b,
        transform_kind,
        wg_size,
        allow_auto=False,
    )


@lru_cache(maxsize=16)
def remap_box_pot_idx_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``remap_box_pot_idx``."""
    return parallel_1d(
        remap_box_pot_idx,
        remap_box_pot_idx.b,
        transform_kind,
        wg_size,
        allow_auto=False,
    )


@lru_cache(maxsize=16)
def box_extents_from_levels_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_extents_from_levels``."""
    return parallel_1d(
        box_extents_from_levels,
        box_extents_from_levels.b,
        transform_kind,
        wg_size,
        allow_auto=False,
    )


@lru_cache(maxsize=16)
def build_tbox_slot_idx_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``build_tbox_slot_idx``."""
    return parallel_1d(
        build_tbox_slot_idx,
        build_tbox_slot_idx.ib,
        transform_kind,
        wg_size,
        allow_auto=False,
    )


@lru_cache(maxsize=16)
def box_mode_match_schedule(
    dim: int, transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_mode_match``."""
    if dim not in (1, 2, 3):
        raise NotImplementedError(f"unsupported dimension {dim}")
    k = box_mode_match.specialize(dim=int(dim))
    sched = (
        Schedule(k, target="opencl")
        .contract(k.tplt_buf, lambda ib, m, ax: ax, memory="private")
        .contract(k.min_d_buf, lambda ib, m, ax: ax, memory="private")
        .contract(k.best_r_buf, lambda ib, m, ax: ax, memory="private")
    )
    return parallel_1d(
        k, k.ib, transform_kind, wg_size, base=sched, allow_auto=False
    )


@lru_cache(maxsize=16)
def box_mode_invert_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_mode_invert``."""
    return parallel_1d(
        box_mode_invert,
        box_mode_invert.ib,
        transform_kind,
        wg_size,
        allow_auto=False,
    )


# }}}
