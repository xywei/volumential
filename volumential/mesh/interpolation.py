# SPDX-License-Identifier: MIT
"""Box-mesh volume potential interpolation and :mod:`meshmode` transfer kernels.

All OpenCL kernels in this module are defined as top-level polymorphic
``loopty 0.8`` ``loopty.kernel`` definitions with checked OpenCL
schedules:

- ``from_meshmode_resampling``
- ``from_meshmode_map``
- ``from_meshmode_basis``
- ``simplex_lookup``
- ``volume_interp_pair``
- ``volume_interp_reduce``
- ``build_box_slot_idx``
- ``remap_box_pot_idx``
- ``box_extents_from_levels``
- ``build_tbox_slot_idx``
- ``box_mode_match``
- ``box_mode_invert``
"""

from __future__ import annotations

import logging
import math
from functools import lru_cache
from warnings import warn

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from arraycontext import flatten
from boxtree.array_context import PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext
from boxtree.tools import DeviceDataRecord
from lanky.prelude import Int, Real
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Rows,
    Schedule,
    Scratch,
    kernel,
    reduce_min,
    reduce_sum,
)
from loopty.math import abs as labs, exp2, ipow, where
from meshmode.array_context import (
    PyOpenCLArrayContext as MeshmodePyOpenCLArrayContext,
)
from meshmode.dof_array import DOFArray
from pytools import ProcessLogger
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import (
    attach_event,
    resolve_transform_kind,
    to_device,
    to_host,
)
from volumential._runtime.tensor_ops import (
    copy_2d_contiguous,
    count_out_of_range,
    expand_csr_row_ids,
    scatter_boxes,
)
from volumential.mesh.lagrange import barycentric_lagrange_weights

logger = logging.getLogger(__name__)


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
    """3D oriented simplex six-volume determinant for vertices ``(u, v, w, z)``."""
    return (
        (vx - ux) * ((wy - uy) * (zz - uz) - (wz - uz) * (zy - uy))
        - (wx - ux) * ((vy - uy) * (zz - uz) - (vz - uz) * (zy - uy))
        + (zx - ux) * ((vy - uy) * (wz - uz) - (vz - uz) * (wy - uy))
    )


def _in_simplex_2d(px, py, mv, mvi, iel):
    """Predicate testing whether ``(px, py)`` lies in triangle *iel* (tol ``-1e-12``)."""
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


def _bary_basis_1d(t_val, blpoints, blweights, idx, has_ex, denom_val):
    """Evaluate 1D barycentric Lagrange basis ``idx`` at template coordinate *t_val*."""
    pt = blpoints[idx]
    return where(
        has_ex > 0.0,
        where(t_val == pt, 1.0, 0.0),
        (blweights[idx] / where(t_val == pt, 1.0, t_val - pt)) / denom_val,
    )


# }}}


# {{{ Top-level loopty 0.8 @kernel definitions


@kernel
def from_meshmode_resampling(
    rsplm: Arr[Fin[n_source_slots], Fin[nunit_dofs], T_val],  # noqa: F821
    dof_by_el: Arr[Fin[nelements], Fin[nunit_dofs], T_val],  # noqa: F821
    source_element_indices: Arr[Fin[n_source_slots], Fin[nelements]],  # noqa: F821
    sources_in_element_lists: Arr[Fin[n_source_slots], Distinct[Fin[nsources]]],  # noqa: F821
    source_vec: Arr[Fin[nsources], T_val],  # noqa: F821
):
    """Apply per-slot resampling matrix ``rsplm`` to element DoFs into ``source_vec``."""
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
    *,
    dim: Const[int] = 2,
):
    """Map source points to barycentric coordinates in their enclosing affine simplex."""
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
            ax = mesh_vertices[0, mesh_vertex_indices[iel, 0]]
            ay = mesh_vertices[1, mesh_vertex_indices[iel, 0]]
            az = mesh_vertices[2, mesh_vertex_indices[iel, 0]]
            v0x = mesh_vertices[0, mesh_vertex_indices[iel, 1]] - ax
            v0y = mesh_vertices[1, mesh_vertex_indices[iel, 1]] - ay
            v0z = mesh_vertices[2, mesh_vertex_indices[iel, 1]] - az
            v1x = mesh_vertices[0, mesh_vertex_indices[iel, 2]] - ax
            v1y = mesh_vertices[1, mesh_vertex_indices[iel, 2]] - ay
            v1z = mesh_vertices[2, mesh_vertex_indices[iel, 2]] - az
            v2x = mesh_vertices[0, mesh_vertex_indices[iel, 3]] - ax
            v2y = mesh_vertices[1, mesh_vertex_indices[iel, 3]] - ay
            v2z = mesh_vertices[2, mesh_vertex_indices[iel, 3]] - az
            vpx = source_points[0, sid] - ax
            vpy = source_points[1, sid] - ay
            vpz = source_points[2, sid] - az
            det = (
                v0x * (v1y * v2z - v1z * v2y)
                - v1x * (v0y * v2z - v0z * v2y)
                + v2x * (v0y * v1z - v0z * v1y)
            )
            lam1 = (
                vpx * (v1y * v2z - v1z * v2y)
                - v1x * (vpy * v2z - vpz * v2y)
                + v2x * (vpy * v1z - vpz * v1y)
            ) / det
            lam2 = (
                v0x * (vpy * v2z - vpz * v2y)
                - vpx * (v0y * v2z - v0z * v2y)
                + v2x * (v0y * vpz - v0z * vpy)
            ) / det
            lam3 = (
                v0x * (v1y * vpz - v1z * vpy)
                - v1x * (v0y * vpz - v0z * vpy)
                + vpx * (v0y * v1z - v0z * v1y)
            ) / det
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
    """Tabulate nodal simplex resampling weights from barycentric coordinates."""
    for islot in rsplm.dom:
        for idof in rsplm.dom[islot]:
            if dim == 2:
                rsplm[islot, idof] = reduce_sum(
                    basis_old_inverse[ib, idof]
                    * (
                        bernstein_coeffs[ib]
                        * ipow(barycentric[0, islot], bernstein_alpha[0, ib])
                        * ipow(barycentric[1, islot], bernstein_alpha[1, ib])
                        * ipow(barycentric[2, islot], bernstein_alpha[2, ib])
                    )
                    for ib in bernstein_coeffs.dom
                )
            else:
                rsplm[islot, idof] = reduce_sum(
                    basis_old_inverse[ib, idof]
                    * (
                        bernstein_coeffs[ib]
                        * ipow(barycentric[0, islot], bernstein_alpha[0, ib])
                        * ipow(barycentric[1, islot], bernstein_alpha[1, ib])
                        * ipow(barycentric[2, islot], bernstein_alpha[2, ib])
                        * ipow(barycentric[3, islot], bernstein_alpha[3, ib])
                    )
                    for ib in bernstein_coeffs.dom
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
    *,
    dim: Const[int] = 2,
):
    """Assign each leaf source point to the minimum-index enclosing simplex."""
    for ileaf in leaf_sources.dom:
        for j in leaf_sources.dom[ileaf]:
            sid = leaf_sources[ileaf, j]
            if leaf_cands.dom[ileaf].size > 0:
                if dim == 2:
                    px = source_points[0, sid]
                    py = source_points[1, sid]
                    result[sid] = reduce_min(
                        where(
                            (k < leaf_cand_counts[ileaf])
                            & _in_simplex_2d(
                                px, py, mesh_vertices, mesh_vertex_indices, leaf_cands[ileaf, k]
                            ),
                            leaf_cands[ileaf, k],
                            not_found,
                        )
                        for k in leaf_cands.dom[ileaf]
                    )
                else:
                    px = source_points[0, sid]
                    py = source_points[1, sid]
                    pz = source_points[2, sid]
                    result[sid] = reduce_min(
                        where(
                            (k < leaf_cand_counts[ileaf])
                            & _in_simplex_3d(
                                px, py, pz, mesh_vertices, mesh_vertex_indices, leaf_cands[ileaf, k]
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
    tplt: Scratch[Fin[n_pairs], Fin[dim], np.float64],  # noqa: F821
    denom: Scratch[Fin[n_pairs], Fin[dim], np.float64],  # noqa: F821
    has_exact: Scratch[Fin[n_pairs], Fin[dim], np.float64],  # noqa: F821
    *,
    dim: Const[int] = 2,
):
    """Evaluate tensor-product barycentric Lagrange interpolation per ``(target, box)`` pair."""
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
                where(tplt[ipair, ax] == blpoints[r], 1.0, 0.0) for r in blpoints.dom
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
        if dim == 1:
            val = reduce_sum(
                _bary_basis_1d(
                    tplt[ipair, 0],
                    blpoints,
                    blweights,
                    mode_axis[0, mid],
                    has_exact[ipair, 0],
                    denom[ipair, 0],
                )
                * potential[box_pot_idx[bid, mid]]
                for mid in box_pot_idx.dom[bid]
            )
            pair_val[ipair] = where(valid != 0, val, 0.0)
        elif dim == 2:
            val = reduce_sum(
                _bary_basis_1d(
                    tplt[ipair, 0],
                    blpoints,
                    blweights,
                    mode_axis[0, mid],
                    has_exact[ipair, 0],
                    denom[ipair, 0],
                )
                * _bary_basis_1d(
                    tplt[ipair, 1],
                    blpoints,
                    blweights,
                    mode_axis[1, mid],
                    has_exact[ipair, 1],
                    denom[ipair, 1],
                )
                * potential[box_pot_idx[bid, mid]]
                for mid in box_pot_idx.dom[bid]
            )
            pair_val[ipair] = where(valid != 0, val, 0.0)
        else:
            val = reduce_sum(
                _bary_basis_1d(
                    tplt[ipair, 0],
                    blpoints,
                    blweights,
                    mode_axis[0, mid],
                    has_exact[ipair, 0],
                    denom[ipair, 0],
                )
                * _bary_basis_1d(
                    tplt[ipair, 1],
                    blpoints,
                    blweights,
                    mode_axis[1, mid],
                    has_exact[ipair, 1],
                    denom[ipair, 1],
                )
                * _bary_basis_1d(
                    tplt[ipair, 2],
                    blpoints,
                    blweights,
                    mode_axis[2, mid],
                    has_exact[ipair, 2],
                    denom[ipair, 2],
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
    """Average valid pair contributions per target point and cast directly to ``T_out``."""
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
    """Build per-box validity mask and tree-order source slot indices on device."""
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
    """Remap per-box source slot indices through a 1D permutation table on device."""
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
    """Compute per-box side lengths ``root_extent * 2**(-box_levels[b])`` on device."""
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
    """Build validity mask and source slot table for each target box on device."""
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
    tplt_buf: Scratch[Fin[n_tboxes], Fin[n_modes], Fin[dim], np.float64],  # noqa: F821
    min_d_buf: Scratch[Fin[n_tboxes], Fin[n_modes], Fin[dim], np.float64],  # noqa: F821
    best_r_buf: Scratch[Fin[n_tboxes], Fin[n_modes], Fin[dim], np.int64],  # noqa: F821
    *,
    dim: Const[int] = 2,
):
    """Match each box particle to its nearest tensor-product interpolation mode on device."""
    q_order = interp_points_1d.dom.size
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
                if dim == 1:
                    box_mode_ids[ib, m] = where(valid, best_r_buf[ib, m, 0], m)
                    box_unmatched[ib, m] = where(
                        valid & (min_d_buf[ib, m, 0] <= tol),
                        0,
                        where(valid, 1, 0),
                    )
                elif dim == 2:
                    box_mode_ids[ib, m] = where(
                        valid,
                        best_r_buf[ib, m, 0] * q_order + best_r_buf[ib, m, 1],
                        m,
                    )
                    box_unmatched[ib, m] = where(
                        valid
                        & (min_d_buf[ib, m, 0] <= tol)
                        & (min_d_buf[ib, m, 1] <= tol),
                        0,
                        where(valid, 1, 0),
                    )
                else:
                    box_mode_ids[ib, m] = where(
                        valid,
                        (best_r_buf[ib, m, 0] * q_order + best_r_buf[ib, m, 1])
                        * q_order
                        + best_r_buf[ib, m, 2],
                        m,
                    )
                    box_unmatched[ib, m] = where(
                        valid
                        & (min_d_buf[ib, m, 0] <= tol)
                        & (min_d_buf[ib, m, 1] <= tol)
                        & (min_d_buf[ib, m, 2] <= tol),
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
    """Count mode hits and invert ``mode_id -> source_slot`` in O(n_modes) per box."""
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


@lru_cache(maxsize=16)
def from_meshmode_resampling_schedule(
    transform_kind: str = "cpu", wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``from_meshmode_resampling``."""
    k = from_meshmode_resampling
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.islot, int(wg_size))
            .on_groups(k.islot.outer, axis=0)
            .on_items(k.islot.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.islot)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


@lru_cache(maxsize=16)
def from_meshmode_map_schedule(
    dim: int, transform_kind: str = "cpu", wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``from_meshmode_map``."""
    if dim not in (2, 3):
        raise NotImplementedError(f"unsupported simplex dimension {dim}")
    k = from_meshmode_map.specialize(dim=int(dim))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.islot, int(wg_size))
            .on_groups(k.islot.outer, axis=0)
            .on_items(k.islot.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.islot)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


@lru_cache(maxsize=16)
def from_meshmode_basis_schedule(
    dim: int, transform_kind: str = "cpu", wg_size: int = 128
) -> Schedule:
    """Build a checked OpenCL schedule for ``from_meshmode_basis``."""
    if dim not in (2, 3):
        raise NotImplementedError(f"unsupported simplex dimension {dim}")
    k = from_meshmode_basis.specialize(dim=int(dim))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.islot, int(wg_size))
            .on_groups(k.islot.outer, axis=0)
            .on_items(k.islot.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.islot)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


@lru_cache(maxsize=16)
def simplex_lookup_schedule(
    dim: int, transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``simplex_lookup``."""
    if dim not in (2, 3):
        raise NotImplementedError(f"unsupported simplex dimension {dim}")
    k = simplex_lookup.specialize(dim=int(dim))
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.ileaf, int(wg_size))
            .on_groups(k.ileaf.outer, axis=0)
            .on_items(k.ileaf.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.ileaf)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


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
    if transform_kind == "gpu":
        return (
            sched.split(k.ipair, int(wg_size))
            .on_groups(k.ipair.outer, axis=0)
            .on_items(k.ipair.inner, axis=0)
        )
    if transform_kind == "cpu":
        return sched.on_groups(k.ipair)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


@lru_cache(maxsize=16)
def volume_interp_reduce_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``volume_interp_reduce``."""
    k = volume_interp_reduce
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.tpid, int(wg_size))
            .on_groups(k.tpid.outer, axis=0)
            .on_items(k.tpid.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.tpid)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


@lru_cache(maxsize=16)
def build_box_slot_idx_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``build_box_slot_idx``."""
    k = build_box_slot_idx
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.b, int(wg_size))
            .on_groups(k.b.outer, axis=0)
            .on_items(k.b.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.b)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


@lru_cache(maxsize=16)
def remap_box_pot_idx_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``remap_box_pot_idx``."""
    k = remap_box_pot_idx
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.b, int(wg_size))
            .on_groups(k.b.outer, axis=0)
            .on_items(k.b.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.b)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


@lru_cache(maxsize=16)
def box_extents_from_levels_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_extents_from_levels``."""
    k = box_extents_from_levels
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.b, int(wg_size))
            .on_groups(k.b.outer, axis=0)
            .on_items(k.b.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.b)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


@lru_cache(maxsize=16)
def build_tbox_slot_idx_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``build_tbox_slot_idx``."""
    k = build_tbox_slot_idx
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.ib, int(wg_size))
            .on_groups(k.ib.outer, axis=0)
            .on_items(k.ib.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.ib)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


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
    if transform_kind == "gpu":
        return (
            sched.split(k.ib, int(wg_size))
            .on_groups(k.ib.outer, axis=0)
            .on_items(k.ib.inner, axis=0)
        )
    if transform_kind == "cpu":
        return sched.on_groups(k.ib)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


@lru_cache(maxsize=16)
def box_mode_invert_schedule(
    transform_kind: str = "cpu", wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_mode_invert``."""
    k = box_mode_invert
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.ib, int(wg_size))
            .on_groups(k.ib.outer, axis=0)
            .on_items(k.ib.inner, axis=0)
        )
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").on_groups(k.ib)
    raise ValueError(f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'")


# }}}


# {{{ Array-context, coordinate, and lookup helpers


def _as_meshmode_actx(actx):
    if isinstance(actx, MeshmodePyOpenCLArrayContext):
        return actx
    if isinstance(actx, cl.CommandQueue):
        warn(
            "Command queue passed to the interpolator. "
            "Supply an array context to enable proper caching.",
            stacklevel=3,
        )
        return MeshmodePyOpenCLArrayContext(actx)
    raise ValueError


def _get_boxtree_actx(context):
    if isinstance(context, cl.CommandQueue):
        return BoxtreePyOpenCLArrayContext(context)
    if isinstance(context, cl.Context):
        return BoxtreePyOpenCLArrayContext(cl.CommandQueue(context))
    if isinstance(context, BoxtreePyOpenCLArrayContext):
        return context
    if hasattr(context, "queue"):
        return BoxtreePyOpenCLArrayContext(context.queue)
    raise TypeError(f"unsupported context type: {type(context).__name__}")


def _to_host_array(ary, queue):
    if ary is None:
        return None
    if hasattr(ary, "with_queue"):
        return ary.with_queue(queue).get()
    if hasattr(ary, "get"):
        try:
            return ary.get(queue)
        except TypeError:
            return ary.get()
    return np.asarray(ary)


def _stack_axis_arrays_device(queue, axes_arrays, dtype):
    """Stack *dim* 1D coordinate arrays into a contiguous ``(dim, n)`` device array."""
    dim = len(axes_arrays)
    n = int(len(axes_arrays[0]))
    out = cla.empty(queue, (dim, n), dtype=dtype)
    if n == 0:
        return out
    for ax in range(dim):
        arr = to_device(queue, axes_arrays[ax], dtype=dtype, contiguous=True)
        out[ax] = arr
    return out


def _prepare_box_centers_device(queue, box_centers, dim: int, n_boxes: int, coord_dtype):
    """Return a C-contiguous ``(dim, n_boxes)`` device view of *box_centers* without host round-trips."""
    target_dtype = np.dtype(coord_dtype)
    if isinstance(box_centers, cla.Array) and box_centers.context == queue.context:
        if box_centers.shape == (dim, n_boxes):
            return to_device(queue, box_centers, dtype=target_dtype, contiguous=True)
        sliced = box_centers[:dim, :n_boxes]
        packed, _ = copy_2d_contiguous(queue, sliced)
        if np.dtype(packed.dtype) != target_dtype:
            packed = packed.astype(target_dtype, queue=queue)
        return packed
    centers_h = to_host(queue, box_centers)[:dim, :n_boxes]
    return to_device(queue, np.ascontiguousarray(centers_h, dtype=target_dtype))


def _compute_leaves_to_nodes_lookup_tol(tree, tol):
    coord_dtype = np.dtype(tree.coord_dtype)
    root_scale = max(1.0, float(abs(tree.root_extent)))
    rel_tol = 64.0 * np.finfo(coord_dtype).eps * root_scale
    nlevels = max(1, int(getattr(tree, "nlevels", 1)))
    leaf_cap = 0.25 * float(abs(tree.root_extent)) / (1 << (nlevels - 1))
    if leaf_cap > 0:
        rel_tol = min(rel_tol, leaf_cap)
    return max(float(tol), rel_tol)


def _count_missing_nodes_from_leaf_starts(leaf_starts, queue):
    if hasattr(leaf_starts, "with_queue"):
        leaf_starts = leaf_starts.with_queue(queue)
    if len(leaf_starts) <= 1:
        return 0
    missing = ((leaf_starts[1:] - leaf_starts[:-1]) == 0).astype(np.int32)
    return int(cl.array.sum(missing).get(queue))


def _make_constant_array(queue, template, value):
    ary = cl.array.empty(queue, template.shape, dtype=template.dtype)
    ary.fill(np.asarray(value, dtype=template.dtype))
    return ary


@lru_cache(maxsize=16)
def _get_from_meshmode_simplex_bernstein_indices(dim, degree):
    dim, degree = int(dim), int(degree)
    if dim == 2:
        indices = [
            (a0, a1, degree - a0 - a1)
            for a0 in range(degree + 1)
            for a1 in range(degree + 1 - a0)
        ]
    elif dim == 3:
        indices = [
            (a0, a1, a2, degree - a0 - a1 - a2)
            for a0 in range(degree + 1)
            for a1 in range(degree + 1 - a0)
            for a2 in range(degree + 1 - a0 - a1)
        ]
    else:
        raise NotImplementedError
    return np.asarray(indices, dtype=np.int32)


def _get_from_meshmode_simplex_bernstein_coefficients(bernstein_indices, dtype):
    if len(bernstein_indices) == 0:
        return np.empty(0, dtype=dtype)
    deg_fact = math.factorial(int(np.sum(bernstein_indices[0])))
    return np.asarray(
        [
            deg_fact / math.prod(math.factorial(int(e)) for e in alpha)
            for alpha in bernstein_indices
        ],
        dtype=dtype,
    )


def _map_to_simplex_barycentric(points, simplex_vertices):
    points, simplex_vertices = np.asarray(points), np.asarray(simplex_vertices)
    v0 = simplex_vertices[:, 0:1]
    bary_rest = np.linalg.solve(simplex_vertices[:, 1:] - v0, points - v0)
    return np.ascontiguousarray(
        np.vstack([1.0 - np.sum(bary_rest, axis=0, keepdims=True), bary_rest])
    )


# }}}


# {{{ Meshmode <-> BoxTree lookup builders


class ElementsToSourcesLookup(DeviceDataRecord):
    """CSR lookup mapping :mod:`meshmode` simplex elements to :mod:`boxtree` source indices."""


class LeavesToNodesLookup(DeviceDataRecord):
    """CSR lookup mapping :mod:`boxtree` leaf boxes to :mod:`meshmode` discretization nodes."""


class ElementsToSourcesLookupBuilder:
    """Build an :class:`ElementsToSourcesLookup` between a simplex mesh and a box tree."""

    def __init__(self, context, tree, discr):
        assert tree.dimensions == discr.dim
        self.dim = discr.dim
        self.context = context
        self.boxtree_actx = _get_boxtree_actx(context)
        self.tree = tree
        self.discr = discr

        from boxtree.area_query import AreaQueryBuilder
        from pyopencl.algorithm import KeyValueSorter

        self.key_value_sorter = KeyValueSorter(context)
        self.area_query_builder = AreaQueryBuilder(self.boxtree_actx)

    def compute_short_lists(self, actx, wait_for=None):
        """Find candidate overlapping boxtree leaves for each simplex bounding ball."""
        actx = _as_meshmode_actx(actx)
        if len(self.discr.mesh.groups) > 1:
            raise NotImplementedError("Mixed elements not supported")
        nodes = self.discr.mesh.groups[0].nodes
        lo, hi = np.min(nodes, axis=2), np.max(nodes, axis=2)
        centers = obj_array_1d(
            [cl.array.to_device(actx.queue, 0.5 * (hi[i] + lo[i])) for i in range(self.dim)]
        )
        radii = cl.array.to_device(actx.queue, 0.5 * np.max(hi - lo, axis=0))
        return self.area_query_builder(
            self.boxtree_actx, self.tree, centers, radii, peer_lists=None, wait_for=wait_for
        )

    def __call__(self, actx, balls_to_leaves_lookup=None, wait_for=None):
        """Build the :class:`ElementsToSourcesLookup` on *actx*."""
        actx = _as_meshmode_actx(actx)
        queue = actx.queue
        plog = ProcessLogger(logger, "element-to-source lookup: run area query")
        if balls_to_leaves_lookup is None:
            balls_to_leaves_lookup, evt = self.compute_short_lists(actx, wait_for=wait_for)
            wait_for = [evt]
        elif wait_for:
            cl.wait_for_events(list(wait_for))

        nelements = int(self.discr.mesh.nelements)
        nsources = int(self.tree.nsources)
        if wait_for:
            cl.wait_for_events(list(wait_for))

        source_to_element = cla.empty(queue, nsources, dtype=np.int64)
        source_to_element.fill(np.int64(nelements))

        if nsources > 0:
            el_starts_h = to_host(queue, balls_to_leaves_lookup.leaves_near_ball_starts).astype(
                np.int64
            )
            el_leaves_h = to_host(queue, balls_to_leaves_lookup.leaves_near_ball_lists).astype(
                np.int32
            )
            box_src_starts_h = to_host(queue, self.tree.box_source_starts).astype(np.int64)
            box_src_counts_h = to_host(queue, self.tree.box_source_counts_cumul).astype(np.int64)

            if el_leaves_h.size > 0:
                pair_els = np.repeat(
                    np.arange(nelements, dtype=np.int32), np.diff(el_starts_h)
                )
                order = np.argsort(el_leaves_h, kind="stable")
                sorted_leaves = el_leaves_h[order]
                sorted_els = pair_els[order]
                unique_leaves, first_idx, cand_counts = np.unique(
                    sorted_leaves, return_index=True, return_counts=True
                )

                active_mask = box_src_counts_h[unique_leaves] > 0
                active_leaves = unique_leaves[active_mask]
                active_first = first_idx[active_mask]
                active_cand_counts = cand_counts[active_mask].astype(np.int32)

                if active_leaves.size > 0:
                    n_active_leaves = int(active_leaves.size)
                    max_cands = int(np.max(active_cand_counts))
                    leaf_cands_h = np.zeros((n_active_leaves, max_cands), dtype=np.int32)
                    leaf_src_offsets_h = np.zeros(n_active_leaves + 1, dtype=np.int32)
                    src_slices = []
                    for i, ileaf in enumerate(active_leaves.tolist()):
                        c = int(active_cand_counts[i])
                        f = int(active_first[i])
                        leaf_cands_h[i, :c] = sorted_els[f : f + c]
                        beg = int(box_src_starts_h[ileaf])
                        cnt = int(box_src_counts_h[ileaf])
                        leaf_src_offsets_h[i + 1] = leaf_src_offsets_h[i] + cnt
                        src_slices.append(np.arange(beg, beg + cnt, dtype=np.int32))
                    leaf_src_ids_h = (
                        np.concatenate(src_slices)
                        if src_slices
                        else np.empty(0, dtype=np.int32)
                    )

                    coord_dtype = np.dtype(
                        np.result_type(self.discr.mesh.vertices.dtype, self.tree.sources[0].dtype)
                    )
                    verts_dev = to_device(
                        queue,
                        np.ascontiguousarray(self.discr.mesh.vertices, dtype=coord_dtype),
                    )
                    vidx_dev = to_device(
                        queue,
                        np.ascontiguousarray(
                            self.discr.mesh.groups[0].vertex_indices, dtype=np.int32
                        ),
                    )
                    src_pts_dev = _stack_axis_arrays_device(
                        queue, self.tree.sources, coord_dtype
                    )

                    tf, wg_size = resolve_transform_kind(queue)
                    compiled = simplex_lookup_schedule(self.dim, tf, wg_size).compiled(
                        queue.context
                    )
                    compiled(
                        queue=queue,
                        mesh_vertices=verts_dev,
                        mesh_vertex_indices=vidx_dev,
                        source_points=src_pts_dev,
                        leaf_sources=Rows(
                            to_device(queue, leaf_src_ids_h),
                            offsets=to_device(queue, leaf_src_offsets_h),
                        ),
                        leaf_cands=to_device(queue, leaf_cands_h),
                        leaf_cand_counts=to_device(queue, active_cand_counts),
                        not_found=np.int64(nelements),
                        result=source_to_element,
                    )

            max_elem = int(cl.array.max(source_to_element, queue=queue).get(queue))
            if max_elem >= nelements:
                raise ValueError(
                    "Found source point(s) not covered by any mesh element."
                )

        starts, lists, evt = self.key_value_sorter(
            queue,
            keys=source_to_element.astype(np.int32, queue=queue),
            values=cl.array.arange(queue, nsources, dtype=self.tree.box_id_dtype),
            nkeys=nelements,
            starts_dtype=self.tree.box_id_dtype,
        )
        plog.done()
        return (
            ElementsToSourcesLookup(
                tree=self.tree,
                discr=self.discr,
                sources_in_element_starts=starts,
                sources_in_element_lists=lists,
            ),
            evt,
        )


class LeavesToNodesLookupBuilder:
    """Build a :class:`LeavesToNodesLookup` from boxtree leaves to meshmode nodes."""

    def __init__(self, context, trav, discr):
        assert trav.tree.dimensions == discr.dim
        self.dim = discr.dim
        self.context = context
        self.boxtree_actx = _get_boxtree_actx(context)
        self.trav = trav
        self.discr = discr
        from boxtree.area_query import LeavesToBallsLookupBuilder

        self.leaves_to_balls_lookup_builder = LeavesToBallsLookupBuilder(self.boxtree_actx)

    def __call__(self, actx, tol=1e-12, wait_for=None):
        """Build the :class:`LeavesToNodesLookup` on *actx*."""
        actx = _as_meshmode_actx(actx)
        nodes = obj_array_1d(
            [
                c.with_queue(actx.queue)
                for c in flatten(actx.thaw(self.discr.nodes()), actx, leaf_class=DOFArray)
            ]
        )
        lookup_tol = _compute_leaves_to_nodes_lookup_tol(self.trav.tree, tol)
        radii = _make_constant_array(actx.queue, nodes[0], lookup_tol)
        aq, _ = self.leaves_to_balls_lookup_builder.area_query_builder(
            self.boxtree_actx, self.trav.tree, nodes, radii, wait_for=wait_for
        )
        missing = _count_missing_nodes_from_leaf_starts(
            aq.leaves_near_ball_starts, actx.queue
        )
        if missing:
            raise RuntimeError(
                f"leaves-to-nodes lookup failed to cover all nodes; missing {missing} nodes "
                f"(lookup_tol={lookup_tol:.3e})."
            )

        expander = self.leaves_to_balls_lookup_builder.get_starts_expander_kernel(
            self.trav.tree.box_id_dtype
        )
        expanded = self.boxtree_actx.np.zeros(
            len(aq.leaves_near_ball_lists), self.trav.tree.box_id_dtype
        )
        evt = expander(
            expanded, aq.leaves_near_ball_starts, len(aq.leaves_near_ball_starts)
        )
        starts, lists, evt = self.leaves_to_balls_lookup_builder.key_value_sorter(
            self.boxtree_actx.queue,
            aq.leaves_near_ball_lists,
            expanded,
            self.trav.tree.nboxes,
            starts_dtype=self.trav.tree.box_id_dtype,
            wait_for=[evt],
        )
        return (
            LeavesToNodesLookup(
                trav=self.trav,
                discr=self.discr,
                nodes_in_leaf_starts=starts,
                nodes_in_leaf_lists=lists,
                leaves_near_ball_starts=aq.leaves_near_ball_starts,
                leaves_near_ball_lists=aq.leaves_near_ball_lists,
            ),
            evt,
        )


# }}}


# {{{ Meshmode <-> BoxTree transfer functions


def _from_meshmode_source_barycentric_coords(
    actx,
    *,
    dim,
    coord_dtype,
    mesh,
    megroup,
    tree,
    n_source_slots,
    source_element_indices_dev,
    sources_in_element_lists_dev,
):
    queue = actx.queue
    bary_dev = cla.empty(queue, (dim + 1, n_source_slots), dtype=coord_dtype)
    if n_source_slots == 0:
        return bary_dev
    verts_dev = to_device(
        queue, np.ascontiguousarray(mesh.vertices, dtype=coord_dtype)
    )
    vidx_dev = to_device(
        queue, np.ascontiguousarray(megroup.vertex_indices, dtype=np.int32)
    )
    src_pts_dev = _stack_axis_arrays_device(queue, tree.sources, coord_dtype)

    tf, wg_size = resolve_transform_kind(queue)
    compiled = from_meshmode_map_schedule(dim, tf, wg_size).compiled(queue.context)
    compiled(
        queue=queue,
        source_element_indices=source_element_indices_dev,
        sources_in_element_lists=sources_in_element_lists_dev,
        mesh_vertex_indices=vidx_dev,
        mesh_vertices=verts_dev,
        source_points=src_pts_dev,
        barycentric=bary_dev,
    )
    attach_event(bary_dev, compiled.last_event)
    return bary_dev


def _from_meshmode_resampling_matrix(
    actx,
    *,
    dim,
    degree,
    coord_dtype,
    value_dtype,
    degroup,
    template_simplex,
    barycentric_dev,
    n_source_slots,
    nunit_dofs,
):
    queue = actx.queue
    rsplm = cla.empty(queue, (n_source_slots, nunit_dofs), dtype=value_dtype)
    if n_source_slots == 0:
        return rsplm

    b_idx = _get_from_meshmode_simplex_bernstein_indices(dim, degree)
    if len(b_idx) != nunit_dofs:
        raise ValueError(
            f"unexpected simplex polynomial space size: got {len(b_idx)}, expected {nunit_dofs}"
        )
    unit_bary = _map_to_simplex_barycentric(
        np.ascontiguousarray(degroup.unit_nodes, dtype=coord_dtype), template_simplex
    )
    b_coeffs_real = _get_from_meshmode_simplex_bernstein_coefficients(b_idx, np.float64)
    basis_old = b_coeffs_real[:, None] * np.prod(
        [unit_bary[i][None, :] ** b_idx[:, i][:, None] for i in range(dim + 1)], axis=0
    )
    basis_inv_dev = to_device(
        queue, np.ascontiguousarray(np.linalg.inv(basis_old.T), dtype=value_dtype)
    )
    b_coeffs_dev = to_device(
        queue, np.ascontiguousarray(b_coeffs_real, dtype=value_dtype)
    )
    alpha_dev = to_device(queue, np.ascontiguousarray(b_idx.T, dtype=np.int32))

    tf, wg_size = resolve_transform_kind(queue)
    compiled = from_meshmode_basis_schedule(dim, tf, wg_size).compiled(queue.context)
    compiled(
        queue=queue,
        barycentric=barycentric_dev,
        bernstein_alpha=alpha_dev,
        bernstein_coeffs=b_coeffs_dev,
        basis_old_inverse=basis_inv_dev,
        rsplm=rsplm,
    )
    attach_event(rsplm, compiled.last_event)
    return rsplm


def interpolate_from_meshmode(actx, dof_vec, elements_to_sources_lookup, order="tree"):
    """Interpolate a DoF vector from :mod:`meshmode` onto boxtree source nodes."""
    if not isinstance(dof_vec, cl.array.Array):
        raise TypeError("non-array passed to interpolator")
    actx = _as_meshmode_actx(actx)
    queue = actx.queue
    assert len(elements_to_sources_lookup.discr.groups) == 1
    assert len(elements_to_sources_lookup.discr.mesh.groups) == 1
    degroup = elements_to_sources_lookup.discr.groups[0]
    megroup = elements_to_sources_lookup.discr.mesh.groups[0]
    if not degroup.is_affine:
        raise ValueError("interpolation requires affinely mapped elements")

    mesh = elements_to_sources_lookup.discr.mesh
    dim = elements_to_sources_lookup.discr.dim
    template_simplex = np.ascontiguousarray(megroup.vertex_unit_coordinates().T)
    starts_dev = to_device(
        queue,
        elements_to_sources_lookup.sources_in_element_starts,
        dtype=np.int32,
        contiguous=True,
    )
    lists_dev = to_device(
        queue,
        elements_to_sources_lookup.sources_in_element_lists,
        dtype=np.int32,
        contiguous=True,
    )
    tree = elements_to_sources_lookup.tree
    nsources, nunit_dofs = int(tree.nsources), int(degroup.unit_nodes.shape[1])
    value_dtype = np.dtype(np.result_type(dof_vec.dtype, np.float64))
    coord_dtype = np.dtype(np.result_type(tree.coord_dtype, mesh.vertices.dtype))

    n_slots = int(lists_dev.size)
    src_el_dev, _ = expand_csr_row_ids(queue, starts_dev, n_slots)

    bary_dev = _from_meshmode_source_barycentric_coords(
        actx,
        dim=dim,
        coord_dtype=coord_dtype,
        mesh=mesh,
        megroup=megroup,
        tree=tree,
        n_source_slots=n_slots,
        source_element_indices_dev=src_el_dev,
        sources_in_element_lists_dev=lists_dev,
    )
    rsplm = _from_meshmode_resampling_matrix(
        actx,
        dim=dim,
        degree=int(degroup.order),
        coord_dtype=coord_dtype,
        value_dtype=value_dtype,
        degroup=degroup,
        template_simplex=template_simplex,
        barycentric_dev=bary_dev,
        n_source_slots=n_slots,
        nunit_dofs=nunit_dofs,
    )

    from arraycontext.impl.pyopencl.taggable_cl_array import to_tagged_cl_array

    work = (
        dof_vec.astype(value_dtype) if np.dtype(dof_vec.dtype) != value_dtype else dof_vec
    )
    flat = to_tagged_cl_array(work)
    sym_shape = flat.shape[:-1]
    nvecs = 1 if not sym_shape else int(np.prod(sym_shape, dtype=np.int64))
    dof_by_el = to_device(
        queue, flat.reshape((nvecs, degroup.nelements, nunit_dofs)), contiguous=True
    )
    source_vec = cla.zeros(queue, (nvecs, nsources), dtype=value_dtype)

    if n_slots > 0:
        tf, wg_size = resolve_transform_kind(queue)
        compiled = from_meshmode_resampling_schedule(tf, wg_size).compiled(
            queue.context
        )
        for iv in range(nvecs):
            compiled(
                queue=queue,
                rsplm=rsplm,
                dof_by_el=dof_by_el[iv],
                source_element_indices=src_el_dev,
                sources_in_element_lists=lists_dev,
                source_vec=source_vec[iv],
            )
            attach_event(source_vec, compiled.last_event)

    source_vec = (
        source_vec[0] if not sym_shape else source_vec.reshape((*sym_shape, nsources))
    )
    if order == "tree":
        return source_vec
    if order == "user":
        if not sym_shape:
            return source_vec[tree.sorted_target_ids]
        flat_out = source_vec.reshape((nvecs, nsources))
        user_out = cla.empty(queue, (nvecs, nsources), dtype=value_dtype)
        for iv in range(nvecs):
            user_out[iv] = flat_out[iv][tree.sorted_target_ids]
        return user_out.reshape((*sym_shape, nsources))
    raise ValueError(f"order must be 'tree' or 'user' (got {order}).")


def interpolate_to_meshmode(actx, potential, leaves_to_nodes_lookup, order="tree"):
    """Interpolate a box-mesh volume potential onto :mod:`meshmode` discretization nodes."""
    if order == "tree":
        potential_in_tree_order = True
    elif order == "user":
        potential_in_tree_order = False
    else:
        raise ValueError(f"order must be 'tree' or 'user' (got {order}).")

    actx = _as_meshmode_actx(actx)
    target_points = flatten(
        actx.thaw(leaves_to_nodes_lookup.discr.nodes()), actx, leaf_class=DOFArray
    )
    trav = leaves_to_nodes_lookup.trav
    tree = trav.tree
    dim = tree.dimensions
    pts_per_box = tree.ntargets // trav.ntarget_boxes
    q_order = int(pts_per_box ** (1 / dim) + 0.25)
    assert pts_per_box * trav.ntarget_boxes == tree.ntargets and q_order**dim == pts_per_box

    extra = {}
    starts = getattr(leaves_to_nodes_lookup, "leaves_near_ball_starts", None)
    lists = getattr(leaves_to_nodes_lookup, "leaves_near_ball_lists", None)
    if starts is not None and lists is not None:
        extra["leaves_near_ball_starts"] = starts
        extra["leaves_near_ball_lists"] = lists

    return interpolate_volume_potential(
        target_points=target_points,
        traversal=trav,
        wrangler=None,
        potential=potential,
        potential_in_tree_order=potential_in_tree_order,
        dim=dim,
        tree=tree,
        queue=actx.queue,
        q_order=q_order,
        dtype=potential.dtype,
        **extra,
    )


# }}}


# {{{ Free-form box-to-point volume potential interpolation


def _ensure_interpolation_target_coverage(multiplicity, queue):
    """Raise ``ValueError`` if any interpolation target has non-positive multiplicity."""
    if queue is not None and isinstance(multiplicity, cla.Array):
        if int(multiplicity.size) == 0:
            return
        hi = (
            (1 << 31)
            if np.dtype(multiplicity.dtype) == np.int32
            else ((1 << 63) - 1)
        )
        n_missing = count_out_of_range(queue, multiplicity, 1, hi)
        if n_missing > 0:
            raise ValueError(
                "interpolation did not cover all targets "
                f"({n_missing} targets missed by interpolation lookup)"
            )
        return
    if hasattr(multiplicity, "with_queue"):
        dev = multiplicity.with_queue(queue)
        if int(dev.size) == 0:
            return
        host = dev.get(queue)
    else:
        host = _to_host_array(multiplicity, queue)
    if host is None or host.size == 0:
        return
    missing = host <= 0
    if np.any(missing):
        raise ValueError(
            "interpolation did not cover all targets "
            f"({int(np.count_nonzero(missing))} targets missed by interpolation lookup)"
        )


def _compute_interpolation_lookup_tol(tree, tol=1e-12):
    coord_dtype = np.dtype(tree.coord_dtype)
    root_extent = float(abs(getattr(tree, "root_extent", 1.0)))
    if not np.isfinite(root_extent) or root_extent == 0.0:
        root_extent = 1.0
    tol = max(float(tol), 64.0 * np.finfo(coord_dtype).eps * root_extent)
    leaf_diam_cap = (
        0.25 * root_extent / (1 << max(int(getattr(tree, "nlevels", 1)) - 1, 0))
    )
    return min(tol, leaf_diam_cap) if leaf_diam_cap > 0 else tol


def compute_barycentric_lagrange_params(q_order):
    """1D Gauss-Legendre nodes on ``[0, 1]`` and their barycentric Lagrange weights."""
    pts = np.asarray(
        (np.polynomial.legendre.leggauss(q_order)[0] + 1.0) * 0.5, dtype=np.float64
    )
    if q_order == 1:
        return pts, np.ones(1, dtype=np.float64)
    return pts, barycentric_lagrange_weights(pts)


def _infer_tree_local_interp_points_1d(tree, traversal, q_order, queue):
    """Infer 1D reference nodes inside a leaf box from tree geometry."""
    if not hasattr(traversal, "target_boxes"):
        return None
    tboxes = traversal.target_boxes
    if tboxes is None:
        return None

    if queue is not None and isinstance(tboxes, cla.Array):
        if int(tboxes.size) == 0:
            return None
        box_id = int(tboxes[0:1].get(queue)[0])
        start = int(tree.box_target_starts[box_id : box_id + 1].get(queue)[0])
        count = int(tree.box_target_counts_cumul[box_id : box_id + 1].get(queue)[0])
        if count < q_order**tree.dimensions:
            return None
        level = int(tree.box_levels[box_id : box_id + 1].get(queue)[0])
        extent = float(tree.root_extent) * (0.5**level)
        box_centers = tree.box_centers
        if isinstance(box_centers, cla.Array):
            if box_centers.flags.f_contiguous:
                center_x = float(box_centers[:, box_id].get(queue)[0])
            else:
                center_x = float(box_centers[0, box_id : box_id + 1].get(queue)[0])
        else:
            center_x = float(np.asarray(box_centers)[0, box_id])
        targets_x = tree.targets[0]
        x_box = (
            targets_x[start : start + count].get(queue)
            if isinstance(targets_x, cla.Array)
            else _to_host_array(targets_x, queue)[start : start + count]
        )
        pts = np.sort(
            np.unique(np.round((x_box - center_x) / extent + 0.5, decimals=14))
        )
        return pts if len(pts) == q_order else None

    target_boxes = _to_host_array(tboxes, queue)
    if target_boxes is None or len(target_boxes) == 0:
        return None

    box_id = int(target_boxes[0])
    start = int(_to_host_array(tree.box_target_starts, queue)[box_id])
    count = int(_to_host_array(tree.box_target_counts_cumul, queue)[box_id])
    if count < q_order**tree.dimensions:
        return None

    level = int(_to_host_array(tree.box_levels, queue)[box_id])
    extent = float(tree.root_extent) * (0.5**level)
    center_x = float(_to_host_array(tree.box_centers, queue)[0, box_id])
    x_box = _to_host_array(tree.targets[0], queue)[start : start + count]
    pts = np.sort(np.unique(np.round((x_box - center_x) / extent + 0.5, decimals=14)))
    return pts if len(pts) == q_order else None


def _build_box_mode_to_source_ids_host(
    tree, traversal, q_order, interp_points_1d, queue, match_tol=None
):
    """Host reference path (and error-diagnostic fallback) for mode-to-source mapping."""
    target_boxes = _to_host_array(traversal.target_boxes, queue)
    if target_boxes is None or len(target_boxes) == 0:
        return None

    starts = _to_host_array(tree.box_target_starts, queue)
    counts = _to_host_array(tree.box_target_counts_cumul, queue)
    levels = _to_host_array(tree.box_levels, queue)
    centers = _to_host_array(tree.box_centers, queue)
    src_coords = [_to_host_array(tree.sources[ax], queue) for ax in range(tree.dimensions)]

    expected_modes = q_order**tree.dimensions
    mode_to_source = np.arange(len(src_coords[0]), dtype=np.int32)
    if match_tol is None:
        common = np.result_type(interp_points_1d.dtype, *[c.dtype for c in src_coords])
        tol = (
            max(1e-12, 32 * float(np.finfo(common).eps))
            if np.issubdtype(common, np.floating)
            else 1e-12
        )
    else:
        tol = float(match_tol)

    for box_id in map(int, target_boxes):
        start, count = int(starts[box_id]), int(counts[box_id])
        if count != expected_modes:
            continue
        extent = float(tree.root_extent) * (0.5 ** int(levels[box_id]))
        axis_ids = []
        for ax in range(tree.dimensions):
            tplt = (
                src_coords[ax][start : start + count] - float(centers[ax, box_id])
            ) / extent + 0.5
            dist = np.abs(tplt[:, None] - interp_points_1d[None, :])
            ids = np.argmin(dist, axis=1)
            max_dist = float(np.max(np.min(dist, axis=1)))
            if max_dist > tol:
                raise ValueError(
                    f"could not build mode-to-source ids for box {box_id}: "
                    f"unmatched_interp_node (max_dist={max_dist:.3e}, tol={tol:.3e})"
                )
            axis_ids.append(ids)

        mode_ids = axis_ids[0].astype(np.int32)
        for ax in range(1, tree.dimensions):
            mode_ids = mode_ids * q_order + axis_ids[ax]
        if len(np.unique(mode_ids)) != expected_modes:
            raise ValueError(
                f"could not build mode-to-source ids for box {box_id}: duplicate_mode_ids"
            )
        mode_to_source[start + mode_ids] = np.arange(start, start + count, dtype=np.int32)

    return cl.array.to_device(queue, mode_to_source)


def _build_box_mode_to_source_ids(
    tree, traversal, q_order, interp_points_1d, queue, match_tol=None
):
    """Map per-box lexicographic mode ids to source indices in tree order."""
    if not hasattr(traversal, "target_boxes"):
        return None
    tboxes_raw = traversal.target_boxes
    if tboxes_raw is None:
        return None

    dim = int(tree.dimensions)
    if (
        queue is None
        or dim not in (1, 2, 3)
        or not isinstance(tree.sources[0], cla.Array)
        or not isinstance(tboxes_raw, cla.Array)
    ):
        return _build_box_mode_to_source_ids_host(
            tree, traversal, q_order, interp_points_1d, queue, match_tol=match_tol
        )
    if int(tboxes_raw.size) == 0:
        return None

    n_sources = int(len(tree.sources[0]))
    q_order = int(q_order)
    expected_modes = int(q_order**dim)
    interp_pts_arr = np.ascontiguousarray(interp_points_1d, dtype=np.float64)
    if match_tol is None:
        common = np.result_type(
            interp_pts_arr.dtype, *[c.dtype for c in tree.sources[:dim]]
        )
        tol = (
            max(1e-12, 32 * float(np.finfo(common).eps))
            if np.issubdtype(common, np.floating)
            else 1e-12
        )
    else:
        tol = float(match_tol)

    n_tboxes = int(tboxes_raw.size)
    target_boxes_dev = to_device(queue, tboxes_raw, dtype=np.int32, contiguous=True)
    box_starts_dev = to_device(
        queue, tree.box_target_starts, dtype=np.int32, contiguous=True
    )
    box_counts_dev = to_device(queue, tree.box_target_counts_cumul, contiguous=True)
    box_levels_dev = to_device(queue, tree.box_levels, contiguous=True)
    coord_dtype = np.dtype(
        np.result_type(tree.sources[0].dtype, tree.box_centers.dtype)
    )
    n_boxes = int(box_levels_dev.size)
    box_centers_dev = _prepare_box_centers_device(
        queue, tree.box_centers, dim, n_boxes, coord_dtype
    )
    src_coords_dev = _stack_axis_arrays_device(queue, tree.sources[:dim], coord_dtype)
    interp_pts_dev = to_device(queue, interp_pts_arr, dtype=np.float64)
    mode_offsets_dev = cla.arange(queue, expected_modes, dtype=np.int32)

    tbox_valid_dev = cla.empty(queue, (n_tboxes,), dtype=np.int32)
    tbox_slot_idx_dev = cla.empty(queue, (n_tboxes, expected_modes), dtype=np.int32)
    tf, wg_size = resolve_transform_kind(queue)
    slot_compiled = build_tbox_slot_idx_schedule(tf, wg_size).compiled(queue.context)
    slot_compiled(
        queue=queue,
        target_boxes=target_boxes_dev,
        box_starts=box_starts_dev,
        box_counts=box_counts_dev,
        n_sources=np.int32(n_sources),
        mode_offsets=mode_offsets_dev,
        tbox_valid=tbox_valid_dev,
        tbox_slot_idx=tbox_slot_idx_dev,
    )
    attach_event(tbox_valid_dev, slot_compiled.last_event)
    attach_event(tbox_slot_idx_dev, slot_compiled.last_event)

    box_mode_ids_dev = cla.empty(queue, (n_tboxes, expected_modes), dtype=np.int64)
    box_unmatched_dev = cla.empty(queue, (n_tboxes, expected_modes), dtype=np.int64)
    match_compiled = box_mode_match_schedule(dim, tf, wg_size).compiled(queue.context)
    match_compiled(
        queue=queue,
        target_boxes=target_boxes_dev,
        box_centers=box_centers_dev,
        box_levels=box_levels_dev,
        src_coords=src_coords_dev,
        tbox_valid=tbox_valid_dev,
        tbox_slot_idx=tbox_slot_idx_dev,
        interp_points_1d=interp_pts_dev,
        root_extent=np.float64(tree.root_extent),
        tol=np.float64(tol),
        box_mode_ids=box_mode_ids_dev,
        box_unmatched=box_unmatched_dev,
    )
    attach_event(box_mode_ids_dev, match_compiled.last_event)
    attach_event(box_unmatched_dev, match_compiled.last_event)

    if count_out_of_range(queue, box_unmatched_dev.ravel(), 0, 1) > 0:
        return _build_box_mode_to_source_ids_host(
            tree, traversal, q_order, interp_points_1d, queue, match_tol=match_tol
        )

    box_mode_ids_i32 = box_mode_ids_dev.astype(np.int32, queue=queue)
    box_mode_counts_dev = cla.empty(queue, (n_tboxes, expected_modes), dtype=np.int64)
    inv_src_slot_dev = cla.empty(queue, (n_tboxes, expected_modes), dtype=np.int64)
    inv_compiled = box_mode_invert_schedule(tf, wg_size).compiled(queue.context)
    inv_compiled(
        queue=queue,
        tbox_valid=tbox_valid_dev,
        box_mode_ids=box_mode_ids_i32,
        tbox_slot_idx=tbox_slot_idx_dev,
        box_mode_counts=box_mode_counts_dev,
        inv_src_slot=inv_src_slot_dev,
    )
    attach_event(box_mode_counts_dev, inv_compiled.last_event)
    attach_event(inv_src_slot_dev, inv_compiled.last_event)

    if count_out_of_range(queue, box_mode_counts_dev.ravel(), 1, 2) > 0:
        return _build_box_mode_to_source_ids_host(
            tree, traversal, q_order, interp_points_1d, queue, match_tol=match_tol
        )

    mode_to_source_dev = cla.arange(queue, n_sources, dtype=np.int32)
    n_invalid = count_out_of_range(queue, tbox_valid_dev, 1, 2)
    inv_src_i32 = inv_src_slot_dev.astype(np.int32, queue=queue)
    if n_invalid == 0:
        scatter_boxes(
            queue,
            inv_src_i32.ravel(),
            tbox_slot_idx_dev.ravel(),
            mode_to_source_dev,
            accumulate=False,
        )
    elif n_invalid < n_tboxes:
        valid_rows = np.flatnonzero(tbox_valid_dev.get(queue) != 0).astype(np.int32)
        valid_rows_dev = cla.to_device(queue, valid_rows)
        from volumential._runtime.tensor_ops import gather_boxes

        valid_slots, evt_s = gather_boxes(queue, tbox_slot_idx_dev, valid_rows_dev)
        valid_vals, evt_v = gather_boxes(queue, inv_src_i32, valid_rows_dev)
        scatter_boxes(
            queue,
            valid_vals.ravel(),
            valid_slots.ravel(),
            mode_to_source_dev,
            accumulate=False,
            wait_for=[evt_s, evt_v],
        )
    return mode_to_source_dev


@lru_cache(maxsize=32)
def _mode_axis_table(dim: int, q_order: int) -> np.ndarray:
    """Return ``(dim, q_order**dim)`` int32 per-axis 1D indices in lexicographic order."""
    n_modes = int(q_order) ** int(dim)
    mids = np.arange(n_modes, dtype=np.int32)
    axes = np.empty((int(dim), n_modes), dtype=np.int32)
    rem = mids
    for ax in range(int(dim) - 1, -1, -1):
        axes[ax] = rem % int(q_order)
        rem = rem // int(q_order)
    return np.ascontiguousarray(axes)


def interpolate_volume_potential(
    target_points,
    traversal,
    wrangler,
    potential,
    potential_in_tree_order=False,
    target_radii=None,
    **kwargs,
):
    """Interpolate a box-mesh volume potential onto arbitrary *target_points*."""
    if wrangler is not None:
        dim = next(iter(wrangler.near_field_table.values()))[0].dim
        tree = wrangler.tree
        queue = getattr(potential, "queue", None) or wrangler.queue
        q_order = wrangler.quad_order
        dtype = wrangler.dtype
    else:
        dim, tree, queue = kwargs["dim"], kwargs["tree"], kwargs["queue"]
        q_order, dtype = kwargs["q_order"], kwargs["dtype"]

    dim = int(dim)
    q_order = int(q_order)
    if dim not in (1, 2, 3):
        raise NotImplementedError(f"unsupported dimension {dim}")

    n_points = int(len(target_points[0]))
    if hasattr(tree, "to_device") and not isinstance(tree.box_centers, cl.array.Array):
        tree = tree.to_device(queue)
    if hasattr(traversal, "to_device") and hasattr(traversal, "target_boxes") and not isinstance(
        traversal.target_boxes, cl.array.Array
    ):
        traversal = traversal.to_device(queue)
    assert dim == len(target_points)

    deprecated = [
        k
        for k in (
            "lbl_lookup",
            "balls_near_box_starts",
            "balls_near_box_lists",
            "use_numpy_interpolation",
        )
        if k in kwargs
    ]
    if deprecated:
        raise TypeError(
            "interpolate_volume_potential no longer accepts legacy interpolation arguments: "
            f"{', '.join(sorted(deprecated))}"
        )

    starts = kwargs.get("leaves_near_ball_starts")
    lists = kwargs.get("leaves_near_ball_lists")
    if (starts is None) != (lists is None):
        raise ValueError(
            "leaves_near_ball_starts and leaves_near_ball_lists must be provided together"
        )

    output_dtype = np.dtype(dtype)
    if n_points == 0:
        return cla.zeros(queue, 0, dtype=output_dtype)

    evt = None
    if starts is None:
        from boxtree.area_query import AreaQueryBuilder

        actx = BoxtreePyOpenCLArrayContext(queue)
        if target_radii is None:
            tol = _compute_interpolation_lookup_tol(tree)
            target_radii = cl.array.to_device(
                queue, np.full(n_points, tol, dtype=np.dtype(tree.coord_dtype))
            )
        area_query, evt = AreaQueryBuilder(actx)(actx, tree, target_points, target_radii)
        starts, lists = area_query.leaves_near_ball_starts, area_query.leaves_near_ball_lists

    if evt is not None:
        evt.wait()

    starts_i32_dev = to_device(queue, starts, dtype=np.int32, contiguous=True)
    lists_i32_dev = to_device(queue, lists, dtype=np.int32, contiguous=True)
    n_pairs = int(lists_i32_dev.size)

    interp_1d = _infer_tree_local_interp_points_1d(tree, traversal, q_order, queue)
    if interp_1d is None:
        blpoints_host, blweights_host = compute_barycentric_lagrange_params(q_order)
    else:
        blpoints_host = np.asarray(interp_1d, dtype=np.float64)
        blweights_host = (
            np.ones(1, dtype=np.float64)
            if len(blpoints_host) == 1
            else barycentric_lagrange_weights(blpoints_host)
        )

    mode_to_source_ids = None
    if kwargs.pop("use_mode_to_source_ids", False):
        mode_to_source_ids = _build_box_mode_to_source_ids(
            tree,
            traversal,
            q_order,
            blpoints_host,
            queue,
            match_tol=kwargs.pop("mode_to_source_match_tol", None),
        )

    n_box_modes_expected = int(q_order**dim)
    box_levels_dev = to_device(queue, tree.box_levels, contiguous=True)
    n_boxes = int(box_levels_dev.size)
    box_starts_dev = to_device(
        queue, tree.box_target_starts, dtype=np.int32, contiguous=True
    )
    box_counts_dev = to_device(queue, tree.box_target_counts_cumul, contiguous=True)
    n_sources = int(len(tree.sources[0]))

    tf, wg_size = resolve_transform_kind(queue)
    box_valid_dev = cla.empty(queue, (n_boxes,), dtype=np.int32)
    box_slot_idx_dev = cla.empty(queue, (n_boxes, n_box_modes_expected), dtype=np.int32)
    mode_offsets_dev = cla.arange(queue, n_box_modes_expected, dtype=np.int32)
    slot_compiled = build_box_slot_idx_schedule(tf, wg_size).compiled(queue.context)
    slot_compiled(
        queue=queue,
        box_starts=box_starts_dev,
        box_counts=box_counts_dev,
        n_sources=np.int32(n_sources),
        mode_offsets=mode_offsets_dev,
        box_valid=box_valid_dev,
        box_slot_idx=box_slot_idx_dev,
    )
    attach_event(box_valid_dev, slot_compiled.last_event)
    attach_event(box_slot_idx_dev, slot_compiled.last_event)

    n_invalid_boxes = count_out_of_range(queue, box_valid_dev, 1, 2)
    if n_pairs == 0 or n_invalid_boxes == n_boxes:
        _ensure_interpolation_target_coverage(np.zeros(n_points, dtype=np.int32), queue)
        return cla.zeros(queue, n_points, dtype=output_dtype)

    cur_idx_dev = box_slot_idx_dev
    if mode_to_source_ids is not None:
        m2s_dev = to_device(queue, mode_to_source_ids, dtype=np.int32, contiguous=True)
        remapped_dev = cla.empty(
            queue, (n_boxes, n_box_modes_expected), dtype=np.int32
        )
        remap_compiled = remap_box_pot_idx_schedule(tf, wg_size).compiled(queue.context)
        remap_compiled(
            queue=queue,
            box_valid=box_valid_dev,
            in_idx=cur_idx_dev,
            table=m2s_dev,
            out_idx=remapped_dev,
        )
        attach_event(remapped_dev, remap_compiled.last_event)
        cur_idx_dev = remapped_dev

    if not potential_in_tree_order:
        user_ids_dev = to_device(
            queue, tree.user_source_ids, dtype=np.int32, contiguous=True
        )
        box_pot_idx_dev = cla.empty(
            queue, (n_boxes, n_box_modes_expected), dtype=np.int32
        )
        remap_compiled = remap_box_pot_idx_schedule(tf, wg_size).compiled(queue.context)
        remap_compiled(
            queue=queue,
            box_valid=box_valid_dev,
            in_idx=cur_idx_dev,
            table=user_ids_dev,
            out_idx=box_pot_idx_dev,
        )
        attach_event(box_pot_idx_dev, remap_compiled.last_event)
    else:
        box_pot_idx_dev = cur_idx_dev

    coord_dtype = np.dtype(
        np.result_type(target_points[0].dtype, tree.box_centers.dtype)
    )
    potential_dev = to_device(queue, potential, contiguous=True)
    val_dtype = np.dtype(potential_dev.dtype)
    work_dtype = np.dtype(np.result_type(val_dtype, np.float64))

    target_coords_dev = _stack_axis_arrays_device(queue, target_points, coord_dtype)
    box_centers_dev = _prepare_box_centers_device(
        queue, tree.box_centers, dim, n_boxes, coord_dtype
    )
    pair_tpid_dev, _ = expand_csr_row_ids(queue, starts_i32_dev, n_pairs)

    pair_val_dev = cla.empty(queue, n_pairs, dtype=work_dtype)
    pair_valid_dev = cla.empty(queue, n_pairs, dtype=np.int32)

    box_extents_dev = cla.empty(queue, (n_boxes,), dtype=np.float64)
    ext_compiled = box_extents_from_levels_schedule(tf, wg_size).compiled(queue.context)
    ext_compiled(
        queue=queue,
        box_levels=box_levels_dev,
        root_extent=np.float64(tree.root_extent),
        out=box_extents_dev,
    )
    attach_event(box_extents_dev, ext_compiled.last_event)

    pair_compiled = volume_interp_pair_schedule(dim, tf, wg_size).compiled(
        queue.context
    )
    pair_compiled(
        queue=queue,
        target_coords=target_coords_dev,
        box_centers=box_centers_dev,
        box_extents=box_extents_dev,
        box_valid=box_valid_dev,
        box_pot_idx=box_pot_idx_dev,
        mode_axis=to_device(queue, _mode_axis_table(dim, q_order)),
        blpoints=to_device(queue, blpoints_host),
        blweights=to_device(queue, blweights_host),
        potential=potential_dev,
        pair_tpid=pair_tpid_dev,
        pair_box=lists_i32_dev,
        pair_val=pair_val_dev,
        pair_valid=pair_valid_dev,
    )
    attach_event(pair_val_dev, pair_compiled.last_event)
    attach_event(pair_valid_dev, pair_compiled.last_event)

    p_out = cla.empty(queue, n_points, dtype=output_dtype)
    multiplicity = cla.empty(queue, n_points, dtype=np.int32)

    reduce_compiled = volume_interp_reduce_schedule(tf, wg_size).compiled(
        queue.context
    )
    reduce_compiled(
        queue=queue,
        pair_val=Rows(pair_val_dev, offsets=starts_i32_dev),
        pair_valid=Rows(pair_valid_dev, offsets=starts_i32_dev),
        p_out=p_out,
        multiplicity=multiplicity,
    )
    attach_event(p_out, reduce_compiled.last_event)
    attach_event(multiplicity, reduce_compiled.last_event)

    _ensure_interpolation_target_coverage(multiplicity, queue)
    return p_out


# }}}
