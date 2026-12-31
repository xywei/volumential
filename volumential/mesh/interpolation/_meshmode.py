# SPDX-License-Identifier: MIT
"""Meshmode <-> BoxTree lookup builders and transfer routines."""

from __future__ import annotations

import sys
from typing import Any

import numpy as np
from loopty import Rows

from pytools import ProcessLogger
from pytools.obj_array import new_1d as obj_array_1d

from volumential._runtime.device import (
    attach_event,
    resolve_transform_kind,
    to_device,
    to_host,
)
from volumential._runtime.tensor_ops import expand_csr_row_ids
from volumential.mesh.interpolation._helpers import (
    _as_meshmode_actx,
    _compute_leaves_to_nodes_lookup_tol,
    _count_missing_nodes_from_leaf_starts,
    _get_boxtree_actx,
    _get_from_meshmode_simplex_bernstein_coefficients,
    _get_from_meshmode_simplex_bernstein_indices,
    _is_cl_array,
    _make_constant_array,
    _map_to_simplex_barycentric,
    _require_pyopencl,
    _stack_axis_arrays_device,
    logger,
)
from volumential.mesh.interpolation._kernels import (
    from_meshmode_basis_schedule,
    from_meshmode_map_schedule,
    from_meshmode_resampling_schedule,
    simplex_lookup_schedule,
)
from volumential.mesh.interpolation._volume import interpolate_volume_potential


_DeviceDataRecordBase: type[Any]
try:
    from boxtree.tools import DeviceDataRecord as _DeviceDataRecordBase
except ImportError:

    class _FallbackDeviceDataRecord:
        """Fallback base when optional ``boxtree`` is not installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                f"{type(self).__name__} requires optional GPU/BIE dependencies "
                "('boxtree', 'meshmode', 'pyopencl'). "
                "Install volumential[inducer] (or volumential[gpu,bie])."
            )

    _DeviceDataRecordBase = _FallbackDeviceDataRecord

def _require_meshmode_flatten():
    try:
        from arraycontext import flatten

        from meshmode.dof_array import DOFArray
    except ImportError as exc:
        raise ImportError(
            "Meshmode interpolation requires optional BIE dependencies "
            "('arraycontext', 'meshmode'). "
            "Install volumential[bie] (or volumential[inducer])."
        ) from exc
    return flatten, DOFArray

class ElementsToSourcesLookup(_DeviceDataRecordBase):
    """CSR lookup mapping :mod:`meshmode` simplices to :mod:`boxtree` sources."""

class LeavesToNodesLookup(_DeviceDataRecordBase):
    """CSR lookup mapping :mod:`boxtree` leaves to :mod:`meshmode` nodes."""


class ElementsToSourcesLookupBuilder:
    """Build an :class:`ElementsToSourcesLookup` between mesh and box tree."""

    def __init__(self, context, tree, discr):
        assert tree.dimensions == discr.dim
        self.dim, self.context = discr.dim, context
        self.tree, self.discr = tree, discr
        self.boxtree_actx = _get_boxtree_actx(context)
        from boxtree.area_query import AreaQueryBuilder
        from pyopencl.algorithm import KeyValueSorter

        self.key_value_sorter = KeyValueSorter(context)
        self.area_query_builder = AreaQueryBuilder(self.boxtree_actx)

    def compute_short_lists(self, actx, wait_for=None):
        """Find candidate overlapping boxtree leaves for each simplex ball."""
        _, cla = _require_pyopencl()
        actx = _as_meshmode_actx(actx)
        if len(self.discr.mesh.groups) > 1:
            raise NotImplementedError("Mixed elements not supported")
        nodes = self.discr.mesh.groups[0].nodes
        lo, hi = np.min(nodes, axis=2), np.max(nodes, axis=2)
        cens = obj_array_1d([
            cla.to_device(actx.queue, 0.5 * (hi[i] + lo[i]))
            for i in range(self.dim)
        ])
        rads = cla.to_device(actx.queue, 0.5 * np.max(hi - lo, axis=0))
        return self.area_query_builder(
            self.boxtree_actx, self.tree, cens, rads,
            peer_lists=None, wait_for=wait_for,
        )

    def __call__(self, actx, balls_to_leaves_lookup=None, wait_for=None):
        """Build the :class:`ElementsToSourcesLookup` on *actx*."""
        cl, cla = _require_pyopencl()
        actx = _as_meshmode_actx(actx)
        q = actx.queue
        plog = ProcessLogger(logger, "element-to-source lookup: run area query")
        if balls_to_leaves_lookup is None:
            balls_to_leaves_lookup, evt = self.compute_short_lists(
                actx, wait_for=wait_for
            )
            wait_for = [evt]
        if wait_for:
            cl.wait_for_events(list(wait_for))
        nels, nsrcs = int(self.discr.mesh.nelements), int(self.tree.nsources)
        s2el = cla.empty(q, nsrcs, dtype=np.int64)
        s2el.fill(np.int64(nels))
        if nsrcs > 0:
            el_st = to_host(
                q, balls_to_leaves_lookup.leaves_near_ball_starts
            ).astype(np.int64)
            el_lv = to_host(
                q, balls_to_leaves_lookup.leaves_near_ball_lists
            ).astype(np.int32)
            bs_st = to_host(q, self.tree.box_source_starts).astype(np.int64)
            bs_cnt = to_host(q, self.tree.box_source_counts_cumul).astype(np.int64)
            if el_lv.size > 0:
                pels = np.repeat(np.arange(nels, dtype=np.int32), np.diff(el_st))
                oi = np.argsort(el_lv, kind="stable")
                slv, sels = el_lv[oi], pels[oi]
                ulv, fi, cc = np.unique(slv, return_index=True, return_counts=True)
                act = bs_cnt[ulv] > 0
                alv, af, acc = ulv[act], fi[act], cc[act].astype(np.int32)
                if alv.size > 0:
                    na = int(alv.size)
                    lcands = np.zeros((na, int(np.max(acc))), dtype=np.int32)
                    loff = np.zeros(na + 1, dtype=np.int32)
                    slices = []
                    for i, il in enumerate(alv.tolist()):
                        c, f = int(acc[i]), int(af[i])
                        lcands[i, :c] = sels[f : f + c]
                        beg, cnt = int(bs_st[il]), int(bs_cnt[il])
                        loff[i + 1] = loff[i] + cnt
                        slices.append(np.arange(beg, beg + cnt, dtype=np.int32))
                    lsrcs = (
                        np.concatenate(slices) if slices
                        else np.empty(0, np.int32)
                    )
                    cdt = np.dtype(np.result_type(
                        self.discr.mesh.vertices.dtype, self.tree.sources[0].dtype
                    ))
                    tf, wg = resolve_transform_kind(q)
                    mvi = np.ascontiguousarray(
                        self.discr.mesh.groups[0].vertex_indices, np.int32
                    )
                    mv = np.ascontiguousarray(self.discr.mesh.vertices, cdt)
                    simplex_lookup_schedule(self.dim, tf, wg).launch(
                        q, auto_events=True,
                        checking_once=(
                            "mesh_vertex_indices", "leaf_sources", "leaf_cands"
                        ),
                        mesh_vertices=to_device(q, mv),
                        mesh_vertex_indices=to_device(q, mvi),
                        source_points=_stack_axis_arrays_device(
                            q, self.tree.sources, cdt
                        ),
                        leaf_sources=Rows(
                            to_device(q, lsrcs), offsets=to_device(q, loff)
                        ),
                        leaf_cands=to_device(q, lcands),
                        leaf_cand_counts=to_device(q, acc),
                        not_found=np.int64(nels), result=s2el,
                    )
            if int(cla.max(s2el, queue=q).get(q)) >= nels:
                raise ValueError(
                    "Found source point(s) not covered by any mesh element."
                )
        st, ls, evt = self.key_value_sorter(
            q, keys=s2el.astype(np.int32, queue=q),
            values=cla.arange(q, nsrcs, dtype=self.tree.box_id_dtype),
            nkeys=nels, starts_dtype=self.tree.box_id_dtype,
        )
        plog.done()
        return ElementsToSourcesLookup(
            tree=self.tree, discr=self.discr,
            sources_in_element_starts=st, sources_in_element_lists=ls,
        ), evt


class LeavesToNodesLookupBuilder:
    """Build a :class:`LeavesToNodesLookup` from leaves to meshmode nodes."""

    def __init__(self, context, trav, discr):
        assert trav.tree.dimensions == discr.dim
        self.dim, self.context = discr.dim, context
        self.trav, self.discr = trav, discr
        self.boxtree_actx = _get_boxtree_actx(context)
        from boxtree.area_query import LeavesToBallsLookupBuilder

        self.leaves_to_balls_lookup_builder = LeavesToBallsLookupBuilder(
            self.boxtree_actx
        )

    def __call__(self, actx, tol=1e-12, wait_for=None):
        """Build the :class:`LeavesToNodesLookup` on *actx*."""
        flatten, dof_cls = _require_meshmode_flatten()
        actx = _as_meshmode_actx(actx)
        nodes = obj_array_1d([
            c.with_queue(actx.queue)
            for c in flatten(actx.thaw(self.discr.nodes()), actx, leaf_class=dof_cls)
        ])
        ltol = _compute_leaves_to_nodes_lookup_tol(self.trav.tree, tol)
        l2b = self.leaves_to_balls_lookup_builder
        aq: Any
        aq, _ = l2b.area_query_builder(
            self.boxtree_actx, self.trav.tree, nodes,
            _make_constant_array(actx.queue, nodes[0], ltol), wait_for=wait_for,
        )
        if miss := _count_missing_nodes_from_leaf_starts(
            aq.leaves_near_ball_starts, actx.queue
        ):
            raise RuntimeError(
                f"leaves-to-nodes lookup failed to cover all nodes; "
                f"missing {miss} nodes (lookup_tol={ltol:.3e})."
            )
        bdt = self.trav.tree.box_id_dtype
        exp = self.boxtree_actx.np.zeros(len(aq.leaves_near_ball_lists), bdt)
        evt = l2b.get_starts_expander_kernel(bdt)(
            exp, aq.leaves_near_ball_starts, len(aq.leaves_near_ball_starts)
        )
        st, ls, evt = l2b.key_value_sorter(
            self.boxtree_actx.queue, aq.leaves_near_ball_lists, exp,
            self.trav.tree.nboxes, starts_dtype=bdt, wait_for=[evt],
        )
        return LeavesToNodesLookup(
            trav=self.trav, discr=self.discr, nodes_in_leaf_starts=st,
            nodes_in_leaf_lists=ls,
            leaves_near_ball_starts=aq.leaves_near_ball_starts,
            leaves_near_ball_lists=aq.leaves_near_ball_lists,
        ), evt


def interpolate_from_meshmode(
    actx, dof_vec, elements_to_sources_lookup, order="tree"
):
    """Interpolate a DoF vector from :mod:`meshmode` onto boxtree source nodes."""
    _, cla = _require_pyopencl()
    if not _is_cl_array(dof_vec):
        raise TypeError("non-array passed to interpolator")
    actx = _as_meshmode_actx(actx)
    q, lkp = actx.queue, elements_to_sources_lookup
    assert len(lkp.discr.groups) == 1 and len(lkp.discr.mesh.groups) == 1
    deg, meg = lkp.discr.groups[0], lkp.discr.mesh.groups[0]
    if not deg.is_affine:
        raise ValueError("interpolation requires affinely mapped elements")
    mesh, dim, tree = lkp.discr.mesh, lkp.discr.dim, lkp.tree
    st_d = to_device(
        q, lkp.sources_in_element_starts, dtype=np.int32, contiguous=True
    )
    ls_d = to_device(
        q, lkp.sources_in_element_lists, dtype=np.int32, contiguous=True
    )
    nsrcs, nud = int(tree.nsources), int(deg.unit_nodes.shape[1])
    nsl = int(ls_d.size)
    vdt = np.dtype(np.result_type(dof_vec.dtype, np.float64))
    cdt = np.dtype(np.result_type(tree.coord_dtype, mesh.vertices.dtype))
    sel_d, _ = expand_csr_row_ids(q, st_d, nsl)
    tf, wg = resolve_transform_kind(q)

    bary = cla.empty(q, (dim + 1, nsl), dtype=cdt)
    rsplm = cla.empty(q, (nsl, nud), dtype=vdt)
    if nsl > 0:
        from_meshmode_map_schedule(dim, tf, wg).launch(
            q, auto_events=True,
            checking_once=(
                "source_element_indices", "sources_in_element_lists",
                "mesh_vertex_indices",
            ),
            source_element_indices=sel_d, sources_in_element_lists=ls_d,
            mesh_vertex_indices=to_device(
                q, np.ascontiguousarray(meg.vertex_indices, np.int32)
            ),
            mesh_vertices=to_device(q, np.ascontiguousarray(mesh.vertices, cdt)),
            source_points=_stack_axis_arrays_device(q, tree.sources, cdt),
            barycentric=bary,
        )
        bi = _get_from_meshmode_simplex_bernstein_indices(dim, int(deg.order))
        if len(bi) != nud:
            raise ValueError(
                f"unexpected simplex polynomial space size: "
                f"got {len(bi)}, expected {nud}"
            )
        ub = _map_to_simplex_barycentric(
            np.ascontiguousarray(deg.unit_nodes, cdt),
            np.ascontiguousarray(meg.vertex_unit_coordinates().T),
        )
        bc = _get_from_meshmode_simplex_bernstein_coefficients(bi, np.float64)
        bo = bc[:, None] * np.prod(
            [ub[i][None, :] ** bi[:, i][:, None] for i in range(dim + 1)], axis=0
        )
        from_meshmode_basis_schedule(dim, tf, wg).launch(
            q, auto_events=True, barycentric=bary,
            bernstein_alpha=to_device(q, np.ascontiguousarray(bi.T, np.int32)),
            bernstein_coeffs=to_device(q, np.ascontiguousarray(bc, vdt)),
            basis_old_inverse=to_device(
                q, np.ascontiguousarray(np.linalg.inv(bo.T), vdt)
            ),
            rsplm=rsplm,
        )

    from arraycontext.impl.pyopencl.taggable_cl_array import to_tagged_cl_array

    flat = to_tagged_cl_array(
        dof_vec.astype(vdt) if np.dtype(dof_vec.dtype) != vdt else dof_vec
    )
    ssh = flat.shape[:-1]
    nv = 1 if not ssh else int(np.prod(ssh, dtype=np.int64))
    dbe = to_device(q, flat.reshape((nv, deg.nelements, nud)), contiguous=True)
    svec = cla.zeros(q, (nv, nsrcs), dtype=vdt)
    if nsl > 0:
        sched = from_meshmode_resampling_schedule(tf, wg)
        for iv in range(nv):
            evt = sched.launch(
                q, auto_events=True,
                checking_once=("source_element_indices", "sources_in_element_lists"),
                rsplm=rsplm, dof_by_el=dbe[iv], source_element_indices=sel_d,
                sources_in_element_lists=ls_d, source_vec=svec[iv],
            )
            attach_event(svec, evt)
    svec = svec[0] if not ssh else svec.reshape((*ssh, nsrcs))
    if order == "tree":
        return svec
    if order == "user":
        if not ssh:
            return svec[tree.sorted_target_ids]
        fo, uo = svec.reshape((nv, nsrcs)), cla.empty(q, (nv, nsrcs), dtype=vdt)
        for iv in range(nv):
            uo[iv] = fo[iv][tree.sorted_target_ids]
        return uo.reshape((*ssh, nsrcs))
    raise ValueError(f"order must be 'tree' or 'user' (got {order}).")


def interpolate_to_meshmode(actx, potential, leaves_to_nodes_lookup, order="tree"):
    """Interpolate a box-mesh volume potential onto :mod:`meshmode` nodes."""
    flatten, dof_cls = _require_meshmode_flatten()
    if order not in ("tree", "user"):
        raise ValueError(f"order must be 'tree' or 'user' (got {order}).")
    actx, lkp = _as_meshmode_actx(actx), leaves_to_nodes_lookup
    tpts = flatten(actx.thaw(lkp.discr.nodes()), actx, leaf_class=dof_cls)
    trav, tree = lkp.trav, lkp.trav.tree
    dim, ppb = tree.dimensions, tree.ntargets // trav.ntarget_boxes
    qo = int(ppb ** (1 / dim) + 0.25)
    assert ppb * trav.ntarget_boxes == tree.ntargets and qo**dim == ppb
    st = getattr(lkp, "leaves_near_ball_starts", None)
    ls = getattr(lkp, "leaves_near_ball_lists", None)
    extra = (
        {"leaves_near_ball_starts": st, "leaves_near_ball_lists": ls}
        if st is not None and ls is not None else {}
    )
    pkg = sys.modules.get("volumential.mesh.interpolation")
    fn = getattr(pkg, "interpolate_volume_potential", interpolate_volume_potential)
    return fn(
        target_points=tpts, traversal=trav, wrangler=None, potential=potential,
        potential_in_tree_order=(order == "tree"), dim=dim, tree=tree,
        queue=actx.queue, q_order=qo, dtype=potential.dtype, **extra,
    )
