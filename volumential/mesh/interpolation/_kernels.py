# SPDX-License-Identifier: MIT
"""Loopty ``@kernel`` definitions and checked OpenCL schedules for interpolation."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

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
from loopty.ir.dim_generic import (
    unroll_axes,
    unroll_dim,
    unroll_prod,
    unroll_reduce,
    unroll_sum,
)
from loopty.math import abs as labs, exp2, ipow, where

from volumential._runtime.schedule import parallel_1d


T_int = DType("T_int", default=Int, kind="integer")
T_val = DType("T_val", default=Real, kind="inexact")
T_coord = DType("T_coord", default=Real, kind="inexact")
T_work = DType("T_work", default=Real, kind="inexact")
T_out = DType("T_out", default=Real, kind="inexact")

def _det2(u, v, w):
    return (v[0] - u[0]) * (w[1] - u[1]) - (w[0] - u[0]) * (v[1] - u[1])

def _det3(u, v, w, z):
    vx, vy, vz = v[0] - u[0], v[1] - u[1], v[2] - u[2]
    wx, wy, wz = w[0] - u[0], w[1] - u[1], w[2] - u[2]
    zx, zy, zz = z[0] - u[0], z[1] - u[1], z[2] - u[2]
    return (vx * (wy * zz - wz * zy) - wx * (vy * zz - vz * zy)
            + zx * (vy * wz - vz * wy))

def _svert_k(dim: int, mv, mvi, iel, k: int):
    return unroll_axes(dim, lambda ax: mv[ax, mvi[iel, k]])

def _sverts(dim: int, mv, mvi, iel):
    return tuple(_svert_k(dim, mv, mvi, iel, k) for k in range(dim + 1))

def _src_pt(dim: int, sp, sid):
    return unroll_axes(dim, lambda ax: sp[ax, sid])

def _sum_list(dim: int, vals):
    return unroll_sum(dim, lambda k: vals[k])

def _reduce_mode_id(dim: int, best_r_buf, ib, m, qo):
    return unroll_reduce(
        dim, lambda acc, v: acc * qo + v, lambda ax: best_r_buf[ib, m, ax]
    )

def _reduce_mode_ok(dim: int, min_d_buf, ib, m, tol):
    return unroll_reduce(
        dim, lambda acc, v: acc & v, lambda ax: min_d_buf[ib, m, ax] <= tol
    )

def _in_simplex(dim, sp, sid, mv, mvi, iel):
    p = _src_pt(dim, sp, sid)
    vs, dfn = _sverts(dim, mv, mvi, iel), (_det2 if dim == 2 else _det3)
    s = [dfn(*(p if j == k else vs[j] for j in range(dim + 1)))
         for k in range(dim + 1)]
    c = s[0] * s[1] >= -1e-12
    for i in range(dim + 1):
        for j in range(i + 1, dim + 1):
            if (i, j) != (0, 1):
                c = c & (s[i] * s[j] >= -1e-12)
    return c

def _bary1(t, blp, blw, idx, he, den):
    pt = blp[idx]
    return where(he > 0.0, where(t == pt, 1.0, 0.0),
                 (blw[idx] / where(t == pt, 1.0, t - pt)) / den)

def _bary_nd(dim, ip, mid, tplt, blp, blw, ma, he, den):
    return unroll_prod(
        dim,
        lambda ax: _bary1(
            tplt[ip, ax], blp, blw, ma[ax, mid], he[ip, ax], den[ip, ax]
        ),
    )

def _bernstein_nd(dim, islot, ib, bary, alpha):
    return unroll_prod(dim + 1, lambda k: ipow(bary[k, islot], alpha[k, ib]))

def _slot_valid(bs, bc, bid, nm, nsrcs):
    return (bc[bid] == nm) & (bs[bid] >= 0) & (bs[bid] + nm <= nsrcs)

@kernel
def from_meshmode_resampling(
    rsplm: Arr[Fin[n_source_slots], Fin[nunit_dofs], T_val],  # noqa: F821
    dof_by_el: Arr[Fin[nelements], Fin[nunit_dofs], T_val],  # noqa: F821
    source_element_indices: Arr[Fin[n_source_slots], Fin[nelements]],  # noqa: F821
    sources_in_element_lists: Arr[Fin[n_source_slots], Distinct[Fin[nsources]]],  # noqa: F821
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
    mesh_vertex_indices: Arr[Fin[nelements], Fin[dim + 1], Fin[n_mesh_vertices]],  # noqa: F821
    mesh_vertices: Arr[Fin[dim], Fin[n_mesh_vertices], T_coord],  # noqa: F821
    source_points: Arr[Fin[dim], Fin[nsources], T_coord],  # noqa: F821
    barycentric: Arr[Fin[dim + 1], Fin[n_source_slots], T_coord],  # noqa: F821
    *, dim: Const[int] = 2,
):
    """Map source points to barycentric coords in their enclosing simplex."""
    for islot in source_element_indices.dom:
        sid, iel = sources_in_element_lists[islot], source_element_indices[islot]
        p = _src_pt(dim, source_points, sid)
        vs = _sverts(dim, mesh_vertices, mesh_vertex_indices, iel)
        dfn = _det2 if dim == 2 else _det3
        det = dfn(*vs)
        lams = [dfn(*(p if j == k else vs[j] for j in range(dim + 1))) / det
                for k in range(1, dim + 1)]
        barycentric[0, islot] = 1.0 - _sum_list(dim, lams)
        for k in unroll_dim(dim):
            barycentric[k + 1, islot] = lams[k]

@kernel
def from_meshmode_basis(
    barycentric: Arr[Fin[dim + 1], Fin[n_source_slots], T_coord],  # noqa: F821
    bernstein_alpha: Arr[Fin[dim + 1], Fin[n_basis], np.int32],  # noqa: F821
    bernstein_coeffs: Arr[Fin[n_basis], T_out],  # noqa: F821
    basis_old_inverse: Arr[Fin[n_basis], Fin[nunit_dofs], T_out],  # noqa: F821
    rsplm: Arr[Fin[n_source_slots], Fin[nunit_dofs], T_out],  # noqa: F821
    *, dim: Const[int] = 2,
):
    """Tabulate nodal simplex resampling weights from barycentric coords."""
    for islot in rsplm.dom:
        for idof in rsplm.dom[islot]:
            rsplm[islot, idof] = reduce_sum(
                basis_old_inverse[ib, idof] * (
                    bernstein_coeffs[ib]
                    * _bernstein_nd(dim, islot, ib, barycentric, bernstein_alpha)
                ) for ib in bernstein_coeffs.dom
            )

@kernel
def simplex_lookup(
    mesh_vertices: Arr[Fin[dim], Fin[n_mesh_vertices], T_coord],  # noqa: F821
    mesh_vertex_indices: Arr[Fin[nelements], Fin[dim + 1], Fin[n_mesh_vertices]],  # noqa: F821
    source_points: Arr[Fin[dim], Fin[nsources], T_coord],  # noqa: F821
    leaf_sources: Arr[Fin[n_leaves], Ragged["lsrc"], Distinct[Fin[nsources]]],  # noqa: F821, UP037
    leaf_cands: Arr[Fin[n_leaves], Fin[max_cands], Fin[nelements]],  # noqa: F821
    leaf_cand_counts: Arr[Fin[n_leaves], np.int32],  # noqa: F821
    not_found: np.int64,
    result: Arr[Fin[nsources], np.int64],  # noqa: F821
    *, dim: Const[int] = 2,
):
    """Assign each leaf source point to the minimum-index enclosing simplex."""
    for ileaf in leaf_sources.dom:
        for j in leaf_sources.dom[ileaf]:
            sid = leaf_sources[ileaf, j]
            if leaf_cands.dom[ileaf].size > 0:
                result[sid] = reduce_min(
                    where((k < leaf_cand_counts[ileaf]) & _in_simplex(
                        dim, source_points, sid, mesh_vertices,
                        mesh_vertex_indices, leaf_cands[ileaf, k]),
                        leaf_cands[ileaf, k], not_found)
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
    *, dim: Const[int] = 2,
):
    """Evaluate tensor-product barycentric Lagrange interp per (target, box)."""
    tplt = scratch((pair_val.dom, dim), np.float64)
    denom = scratch((pair_val.dom, dim), np.float64)
    has_exact = scratch((pair_val.dom, dim), np.float64)
    for ipair in pair_val.dom:
        tpid, bid = pair_tpid[ipair], pair_box[ipair]
        valid, ext = box_valid[bid], box_extents[bid]
        pair_valid[ipair] = valid
        for ax in tplt.dom[ipair]:
            tplt[ipair, ax] = (
                target_coords[ax, tpid] - box_centers[ax, bid]) / ext + 0.5
        for ax in tplt.dom[ipair]:
            has_exact[ipair, ax] = reduce_sum(
                where(tplt[ipair, ax] == blpoints[r], 1.0, 0.0) for r in blpoints.dom
            )
            denom[ipair, ax] = reduce_sum(
                blweights[r] / where(tplt[ipair, ax] == blpoints[r], 1.0,
                                     tplt[ipair, ax] - blpoints[r])
                for r in blpoints.dom
            )
        val = reduce_sum(
            _bary_nd(dim, ipair, mid, tplt, blpoints, blweights,
                     mode_axis, has_exact, denom) * potential[box_pot_idx[bid, mid]]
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
    nm = box_slot_idx.dom[0].size
    for b in box_valid.dom:
        v = _slot_valid(box_starts, box_counts, b, nm, n_sources)
        box_valid[b] = where(v, np.int32(1), np.int32(0))
        for m in box_slot_idx.dom[b]:
            box_slot_idx[b, m] = where(
                v, box_starts[b] + mode_offsets[m], np.int32(0)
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
        v = box_valid[b] != 0
        for m in out_idx.dom[b]:
            out_idx[b, m] = where(v, table[in_idx[b, m]], np.int32(0))

@kernel
def box_extents_from_levels(
    box_levels: Arr[Fin[n_boxes], T_int], root_extent: np.float64,  # noqa: F821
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
    nm = tbox_slot_idx.dom[0].size
    for ib in tbox_valid.dom:
        bid = target_boxes[ib]
        v = _slot_valid(box_starts, box_counts, bid, nm, n_sources)
        tbox_valid[ib] = where(v, np.int32(1), np.int32(0))
        for m in tbox_slot_idx.dom[ib]:
            tbox_slot_idx[ib, m] = where(v, box_starts[bid] + mode_offsets[m],
                                         np.int32(0))

@kernel
def box_mode_match(
    target_boxes: Arr[Fin[n_tboxes], Fin[n_boxes]],  # noqa: F821
    box_centers: Arr[Fin[dim], Fin[n_boxes], T_coord],  # noqa: F821
    box_levels: Arr[Fin[n_boxes], T_int],  # noqa: F821
    src_coords: Arr[Fin[dim], Fin[n_sources], T_coord],  # noqa: F821
    tbox_valid: Arr[Fin[n_tboxes], np.int32],  # noqa: F821
    tbox_slot_idx: Arr[Fin[n_tboxes], Fin[n_modes], Fin[n_sources]],  # noqa: F821
    interp_points_1d: Arr[Fin[q_order], np.float64],  # noqa: F821
    root_extent: np.float64, tol: np.float64,
    box_mode_ids: Arr[Fin[n_tboxes], Fin[n_modes], np.int64],  # noqa: F821
    box_unmatched: Arr[Fin[n_tboxes], Fin[n_modes], np.int64],  # noqa: F821
    *, dim: Const[int] = 2,
):
    """Match each box particle to its nearest tensor-product mode on device."""
    qo = interp_points_1d.dom.size
    tplt_buf = scratch((tbox_valid.dom, box_mode_ids.dom[0], dim), np.float64)
    min_d_buf = scratch((tbox_valid.dom, box_mode_ids.dom[0], dim), np.float64)
    best_r_buf = scratch((tbox_valid.dom, box_mode_ids.dom[0], dim), np.int64)
    for ib in tbox_valid.dom:
        bid, v = target_boxes[ib], tbox_valid[ib] != 0
        ext = root_extent * exp2(-1.0 * box_levels[bid])
        for m in box_mode_ids.dom[ib]:
            if interp_points_1d.dom.size > 0:
                sid = tbox_slot_idx[ib, m]
                for ax in tplt_buf.dom[ib, m]:
                    tplt_buf[ib, m, ax] = (
                        src_coords[ax, sid] - box_centers[ax, bid]) / ext + 0.5
                    min_d_buf[ib, m, ax] = reduce_min(
                        labs(tplt_buf[ib, m, ax] - interp_points_1d[r])
                        for r in interp_points_1d.dom
                    )
                    best_r_buf[ib, m, ax] = reduce_min(
                        where(labs(tplt_buf[ib, m, ax] - interp_points_1d[r])
                              <= min_d_buf[ib, m, ax], r, qo)
                        for r in interp_points_1d.dom
                    )
                mid = _reduce_mode_id(dim, best_r_buf, ib, m, qo)
                ok = _reduce_mode_ok(dim, min_d_buf, ib, m, tol)
                box_mode_ids[ib, m] = where(v, mid, m)
                box_unmatched[ib, m] = where(v & ok, 0, where(v, 1, 0))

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
        v = tbox_valid[ib] != 0
        for mid in box_mode_counts.dom[ib]:
            box_mode_counts[ib, mid], inv_src_slot[ib, mid] = where(v, 0, 1), 0
        if v:
            for m in box_mode_ids.dom[ib]:
                mid = box_mode_ids[ib, m]
                box_mode_counts[ib, mid] += 1
                inv_src_slot[ib, mid] += tbox_slot_idx[ib, m]

def _s1d(kern: Any, loop_name: str, default_wg: int = 64):
    @lru_cache(maxsize=16)
    def _sc(transform_kind: str = "cpu", wg_size: int = default_wg) -> Schedule:
        return parallel_1d(kern, getattr(kern, loop_name), transform_kind,
                           wg_size, allow_auto=False)
    _sc.__doc__ = f"Build a checked OpenCL schedule for ``{kern.term.name}``."
    return _sc

def _sdim(kern: Any, loop_name: str, valid_dims: tuple[int, ...],
          default_wg: int = 64, contracts: tuple[tuple[str, Any], ...] = ()):
    @lru_cache(maxsize=16)
    def _sc(dim: int, transform_kind: str = "cpu",
            wg_size: int = default_wg) -> Schedule:
        if dim not in valid_dims:
            raise NotImplementedError(f"unsupported dimension {dim}")
        k = kern.specialize(dim=int(dim))
        base = Schedule(k, target="opencl") if contracts else None
        if base is not None:
            for attr, fn in contracts:
                base = base.contract(getattr(k, attr), fn, memory="private")
        return parallel_1d(k, getattr(k, loop_name), transform_kind, wg_size,
                           base=base, allow_auto=False)
    _sc.__doc__ = f"Build a checked OpenCL schedule for ``{kern.term.name}``."
    return _sc

from_meshmode_resampling_schedule = _s1d(from_meshmode_resampling, "islot", 128)
from_meshmode_map_schedule = _sdim(from_meshmode_map, "islot", (2, 3), 128)
from_meshmode_basis_schedule = _sdim(from_meshmode_basis, "islot", (2, 3), 128)
simplex_lookup_schedule = _sdim(simplex_lookup, "ileaf", (2, 3), 64)
volume_interp_pair_schedule = _sdim(
    volume_interp_pair, "ipair", (1, 2, 3), 64,
    contracts=tuple((n, lambda i, ax: ax) for n in ("tplt", "denom", "has_exact")),
)
volume_interp_reduce_schedule = _s1d(volume_interp_reduce, "tpid", 64)
build_box_slot_idx_schedule = _s1d(build_box_slot_idx, "b", 64)
remap_box_pot_idx_schedule = _s1d(remap_box_pot_idx, "b", 64)
box_extents_from_levels_schedule = _s1d(box_extents_from_levels, "b", 64)
build_tbox_slot_idx_schedule = _s1d(build_tbox_slot_idx, "ib", 64)
box_mode_match_schedule = _sdim(
    box_mode_match, "ib", (1, 2, 3), 64,
    contracts=tuple((n, lambda ib, m, ax: ax)
                    for n in ("tplt_buf", "min_d_buf", "best_r_buf")),
)
box_mode_invert_schedule = _s1d(box_mode_invert, "ib", 64)
