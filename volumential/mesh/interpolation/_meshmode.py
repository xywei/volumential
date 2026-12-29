# SPDX-License-Identifier: MIT
"""Meshmode <-> BoxTree lookup builders and transfer routines."""

from __future__ import annotations

import sys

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


try:
    from boxtree.tools import DeviceDataRecord as _DeviceDataRecordBase
except ImportError:

    class _DeviceDataRecordBase:  # type: ignore[no-redef]
        """Fallback base when optional ``boxtree`` is not installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError(
                f"{type(self).__name__} requires optional GPU/BIE dependencies "
                "('boxtree', 'meshmode', 'pyopencl'). "
                "Install volumential[inducer] (or volumential[gpu,bie])."
            )


def _require_meshmode_flatten():
    """Lazily import ``arraycontext.flatten`` and ``meshmode.dof_array.DOFArray``."""
    try:
        from arraycontext import flatten

        from meshmode.dof_array import DOFArray
    except ImportError as exc:
        raise ImportError(
            "Meshmode interpolation requires optional BIE dependencies "
            "('arraycontext', 'meshmode'). Install volumential[bie] "
            "(or volumential[inducer])."
        ) from exc
    return flatten, DOFArray


def _current_interpolate_volume_potential():
    pkg = sys.modules.get("volumential.mesh.interpolation")
    if pkg is not None:
        fn = getattr(pkg, "interpolate_volume_potential", None)
        if fn is not None:
            return fn
    return interpolate_volume_potential


class ElementsToSourcesLookup(_DeviceDataRecordBase):
    """CSR lookup mapping :mod:`meshmode` simplices to :mod:`boxtree` sources."""


class LeavesToNodesLookup(_DeviceDataRecordBase):
    """CSR lookup mapping :mod:`boxtree` leaves to :mod:`meshmode` nodes."""


class ElementsToSourcesLookupBuilder:
    """Build an :class:`ElementsToSourcesLookup` between mesh and box tree."""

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
        """Find candidate overlapping boxtree leaves for each simplex ball."""
        _, cla = _require_pyopencl()
        actx = _as_meshmode_actx(actx)
        if len(self.discr.mesh.groups) > 1:
            raise NotImplementedError("Mixed elements not supported")
        nodes = self.discr.mesh.groups[0].nodes
        lo, hi = np.min(nodes, axis=2), np.max(nodes, axis=2)
        centers = obj_array_1d(
            [
                cla.to_device(actx.queue, 0.5 * (hi[i] + lo[i]))
                for i in range(self.dim)
            ]
        )
        radii = cla.to_device(actx.queue, 0.5 * np.max(hi - lo, axis=0))
        return self.area_query_builder(
            self.boxtree_actx,
            self.tree,
            centers,
            radii,
            peer_lists=None,
            wait_for=wait_for,
        )

    def __call__(self, actx, balls_to_leaves_lookup=None, wait_for=None):
        """Build the :class:`ElementsToSourcesLookup` on *actx*."""
        cl, cla = _require_pyopencl()
        actx = _as_meshmode_actx(actx)
        queue = actx.queue
        plog = ProcessLogger(logger, "element-to-source lookup: run area query")
        if balls_to_leaves_lookup is None:
            balls_to_leaves_lookup, evt = self.compute_short_lists(
                actx, wait_for=wait_for
            )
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
            el_starts_h = to_host(
                queue, balls_to_leaves_lookup.leaves_near_ball_starts
            ).astype(np.int64)
            el_leaves_h = to_host(
                queue, balls_to_leaves_lookup.leaves_near_ball_lists
            ).astype(np.int32)
            box_src_starts_h = to_host(queue, self.tree.box_source_starts).astype(
                np.int64
            )
            box_src_counts_h = to_host(
                queue, self.tree.box_source_counts_cumul
            ).astype(np.int64)

            if el_leaves_h.size > 0:
                pair_els = np.repeat(
                    np.arange(nelements, dtype=np.int32), np.diff(el_starts_h)
                )
                order = np.argsort(el_leaves_h, kind="stable")
                sorted_leaves, sorted_els = el_leaves_h[order], pair_els[order]
                unique_leaves, first_idx, cand_counts = np.unique(
                    sorted_leaves, return_index=True, return_counts=True
                )
                active_mask = box_src_counts_h[unique_leaves] > 0
                active_leaves = unique_leaves[active_mask]
                active_first = first_idx[active_mask]
                active_cand_counts = cand_counts[active_mask].astype(np.int32)

                if active_leaves.size > 0:
                    n_active = int(active_leaves.size)
                    leaf_cands_h = np.zeros(
                        (n_active, int(np.max(active_cand_counts))),
                        dtype=np.int32,
                    )
                    leaf_src_offsets_h = np.zeros(n_active + 1, dtype=np.int32)
                    src_slices = []
                    for i, ileaf in enumerate(active_leaves.tolist()):
                        c = int(active_cand_counts[i])
                        f = int(active_first[i])
                        leaf_cands_h[i, :c] = sorted_els[f : f + c]
                        beg = int(box_src_starts_h[ileaf])
                        cnt = int(box_src_counts_h[ileaf])
                        leaf_src_offsets_h[i + 1] = leaf_src_offsets_h[i] + cnt
                        src_slices.append(
                            np.arange(beg, beg + cnt, dtype=np.int32)
                        )
                    leaf_src_ids_h = (
                        np.concatenate(src_slices)
                        if src_slices
                        else np.empty(0, dtype=np.int32)
                    )
                    coord_dtype = np.dtype(
                        np.result_type(
                            self.discr.mesh.vertices.dtype,
                            self.tree.sources[0].dtype,
                        )
                    )
                    tf, wg_size = resolve_transform_kind(queue)
                    simplex_lookup_schedule(self.dim, tf, wg_size).launch(
                        queue,
                        auto_events=True,
                        checking_once=(
                            "mesh_vertex_indices",
                            "leaf_sources",
                            "leaf_cands",
                        ),
                        mesh_vertices=to_device(
                            queue,
                            np.ascontiguousarray(
                                self.discr.mesh.vertices, dtype=coord_dtype
                            ),
                        ),
                        mesh_vertex_indices=to_device(
                            queue,
                            np.ascontiguousarray(
                                self.discr.mesh.groups[0].vertex_indices,
                                dtype=np.int32,
                            ),
                        ),
                        source_points=_stack_axis_arrays_device(
                            queue, self.tree.sources, coord_dtype
                        ),
                        leaf_sources=Rows(
                            to_device(queue, leaf_src_ids_h),
                            offsets=to_device(queue, leaf_src_offsets_h),
                        ),
                        leaf_cands=to_device(queue, leaf_cands_h),
                        leaf_cand_counts=to_device(queue, active_cand_counts),
                        not_found=np.int64(nelements),
                        result=source_to_element,
                    )

            max_el = int(cla.max(source_to_element, queue=queue).get(queue))
            if max_el >= nelements:
                raise ValueError(
                    "Found source point(s) not covered by any mesh element."
                )

        starts, lists, evt = self.key_value_sorter(
            queue,
            keys=source_to_element.astype(np.int32, queue=queue),
            values=cla.arange(queue, nsources, dtype=self.tree.box_id_dtype),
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
    """Build a :class:`LeavesToNodesLookup` from leaves to meshmode nodes."""

    def __init__(self, context, trav, discr):
        assert trav.tree.dimensions == discr.dim
        self.dim = discr.dim
        self.context = context
        self.boxtree_actx = _get_boxtree_actx(context)
        self.trav = trav
        self.discr = discr
        from boxtree.area_query import LeavesToBallsLookupBuilder

        self.leaves_to_balls_lookup_builder = LeavesToBallsLookupBuilder(
            self.boxtree_actx
        )

    def __call__(self, actx, tol=1e-12, wait_for=None):
        """Build the :class:`LeavesToNodesLookup` on *actx*."""
        flatten, dof_array_cls = _require_meshmode_flatten()
        actx = _as_meshmode_actx(actx)
        nodes = obj_array_1d(
            [
                c.with_queue(actx.queue)
                for c in flatten(
                    actx.thaw(self.discr.nodes()), actx, leaf_class=dof_array_cls
                )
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
                "leaves-to-nodes lookup failed to cover all nodes; "
                f"missing {missing} nodes (lookup_tol={lookup_tol:.3e})."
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
    _, cla = _require_pyopencl()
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
    from_meshmode_map_schedule(dim, tf, wg_size).launch(
        queue,
        auto_events=True,
        checking_once=(
            "source_element_indices",
            "sources_in_element_lists",
            "mesh_vertex_indices",
        ),
        source_element_indices=source_element_indices_dev,
        sources_in_element_lists=sources_in_element_lists_dev,
        mesh_vertex_indices=vidx_dev,
        mesh_vertices=verts_dev,
        source_points=src_pts_dev,
        barycentric=bary_dev,
    )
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
    _, cla = _require_pyopencl()
    queue = actx.queue
    rsplm = cla.empty(queue, (n_source_slots, nunit_dofs), dtype=value_dtype)
    if n_source_slots == 0:
        return rsplm

    b_idx = _get_from_meshmode_simplex_bernstein_indices(dim, degree)
    if len(b_idx) != nunit_dofs:
        raise ValueError(
            f"unexpected simplex polynomial space size: got {len(b_idx)}, "
            f"expected {nunit_dofs}"
        )
    unit_bary = _map_to_simplex_barycentric(
        np.ascontiguousarray(degroup.unit_nodes, dtype=coord_dtype),
        template_simplex,
    )
    b_coeffs_real = _get_from_meshmode_simplex_bernstein_coefficients(
        b_idx, np.float64
    )
    basis_old = b_coeffs_real[:, None] * np.prod(
        [unit_bary[i][None, :] ** b_idx[:, i][:, None] for i in range(dim + 1)],
        axis=0,
    )
    basis_inv_dev = to_device(
        queue, np.ascontiguousarray(np.linalg.inv(basis_old.T), dtype=value_dtype)
    )
    b_coeffs_dev = to_device(
        queue, np.ascontiguousarray(b_coeffs_real, dtype=value_dtype)
    )
    alpha_dev = to_device(queue, np.ascontiguousarray(b_idx.T, dtype=np.int32))

    tf, wg_size = resolve_transform_kind(queue)
    from_meshmode_basis_schedule(dim, tf, wg_size).launch(
        queue,
        auto_events=True,
        barycentric=barycentric_dev,
        bernstein_alpha=alpha_dev,
        bernstein_coeffs=b_coeffs_dev,
        basis_old_inverse=basis_inv_dev,
        rsplm=rsplm,
    )
    return rsplm


def interpolate_from_meshmode(
    actx, dof_vec, elements_to_sources_lookup, order="tree"
):
    """Interpolate a DoF vector from :mod:`meshmode` onto boxtree source nodes."""
    _, cla = _require_pyopencl()
    if not _is_cl_array(dof_vec):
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
        dof_vec.astype(value_dtype)
        if np.dtype(dof_vec.dtype) != value_dtype
        else dof_vec
    )
    flat = to_tagged_cl_array(work)
    sym_shape = flat.shape[:-1]
    nvecs = 1 if not sym_shape else int(np.prod(sym_shape, dtype=np.int64))
    dof_by_el = to_device(
        queue,
        flat.reshape((nvecs, degroup.nelements, nunit_dofs)),
        contiguous=True,
    )
    source_vec = cla.zeros(queue, (nvecs, nsources), dtype=value_dtype)

    if n_slots > 0:
        tf, wg_size = resolve_transform_kind(queue)
        resamp_sched = from_meshmode_resampling_schedule(tf, wg_size)
        for iv in range(nvecs):
            evt = resamp_sched.launch(
                queue,
                auto_events=True,
                checking_once=(
                    "source_element_indices",
                    "sources_in_element_lists",
                ),
                rsplm=rsplm,
                dof_by_el=dof_by_el[iv],
                source_element_indices=src_el_dev,
                sources_in_element_lists=lists_dev,
                source_vec=source_vec[iv],
            )
            attach_event(source_vec, evt)

    source_vec = (
        source_vec[0]
        if not sym_shape
        else source_vec.reshape((*sym_shape, nsources))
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


def interpolate_to_meshmode(
    actx, potential, leaves_to_nodes_lookup, order="tree"
):
    """Interpolate a box-mesh volume potential onto :mod:`meshmode` nodes."""
    flatten, dof_array_cls = _require_meshmode_flatten()
    if order == "tree":
        potential_in_tree_order = True
    elif order == "user":
        potential_in_tree_order = False
    else:
        raise ValueError(f"order must be 'tree' or 'user' (got {order}).")

    actx = _as_meshmode_actx(actx)
    target_points = flatten(
        actx.thaw(leaves_to_nodes_lookup.discr.nodes()),
        actx,
        leaf_class=dof_array_cls,
    )
    trav = leaves_to_nodes_lookup.trav
    tree = trav.tree
    dim = tree.dimensions
    pts_per_box = tree.ntargets // trav.ntarget_boxes
    q_order = int(pts_per_box ** (1 / dim) + 0.25)
    assert (
        pts_per_box * trav.ntarget_boxes == tree.ntargets
        and q_order**dim == pts_per_box
    )

    extra = {}
    starts = getattr(leaves_to_nodes_lookup, "leaves_near_ball_starts", None)
    lists = getattr(leaves_to_nodes_lookup, "leaves_near_ball_lists", None)
    if starts is not None and lists is not None:
        extra["leaves_near_ball_starts"] = starts
        extra["leaves_near_ball_lists"] = lists

    interp_fn = _current_interpolate_volume_potential()
    return interp_fn(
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
