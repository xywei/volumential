# SPDX-License-Identifier: MIT
"""Interpolation between box meshes and :mod:`meshmode` discretizations."""

import itertools
import logging
import math
from functools import lru_cache
from warnings import warn

import loopy as lp
from loopy.types import AtomicNumpyType
import numpy as np
import pyopencl as cl
from arraycontext import flatten
from boxtree.array_context import PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext
from boxtree.tools import DeviceDataRecord
from meshmode.array_context import (
    PyOpenCLArrayContext as MeshmodePyOpenCLArrayContext,
)
from meshmode.dof_array import DOFArray
from pyopencl.tools import context_dependent_memoize
from pytools import ProcessLogger, memoize_method
from pytools.obj_array import new_1d as obj_array_1d

logger = logging.getLogger(__name__)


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
def _build_from_meshmode_resampling_kernel(dtype_descr):
    dtype = np.dtype(dtype_descr)
    knl = lp.make_kernel(
        ["{ [ isym, islot, idof ] : 0 <= isym < nvecs and 0 <= islot < n_source_slots and 0 <= idof < nunit_dofs }"],
        """
        for isym, islot
            <> source_id = sources_in_element_lists[islot]
            <> iel = source_element_indices[islot]
            source_vec[isym, source_id] = sum(idof, rsplm[islot, idof] * dof_by_el[isym, iel, idof]) {id=write_res}
        end
        """,
        [
            lp.GlobalArg("rsplm", dtype, "n_source_slots, nunit_dofs"),
            lp.GlobalArg("dof_by_el", dtype, "nvecs, nelements, nunit_dofs"),
            lp.GlobalArg("source_element_indices", np.int32, "n_source_slots"),
            lp.GlobalArg("sources_in_element_lists", np.int32, "n_source_slots"),
            lp.GlobalArg("source_vec", dtype, "nvecs, nsources"),
            lp.ValueArg("nvecs, nelements, n_source_slots, nunit_dofs, nsources", np.int32),
        ],
        name="apply_from_meshmode_resampling",
        silenced_warnings=["write_race(write_res)"],
        lang_version=(2018, 2),
    )
    knl = lp.split_iname(knl, "islot", 128, outer_tag="g.0", inner_tag="l.0")
    return lp.set_options(knl, return_dict=True)


@context_dependent_memoize
def _get_from_meshmode_resampling_executor(context, dtype_descr):
    return _build_from_meshmode_resampling_kernel(dtype_descr).executor(context)


@lru_cache(maxsize=16)
def _build_from_meshmode_map_to_template_kernel(dim, coord_dtype_descr):
    coord_dtype = np.dtype(coord_dtype_descr)
    if dim == 2:
        body = """
        <> Ax = mesh_vertices_0[mesh_vertex_indices[iel, 0]]
        <> Ay = mesh_vertices_1[mesh_vertex_indices[iel, 0]]
        <> Bx = mesh_vertices_0[mesh_vertex_indices[iel, 1]]
        <> By = mesh_vertices_1[mesh_vertex_indices[iel, 1]]
        <> Cx = mesh_vertices_0[mesh_vertex_indices[iel, 2]]
        <> Cy = mesh_vertices_1[mesh_vertex_indices[iel, 2]]
        <> Px = source_points_0[source_id]
        <> Py = source_points_1[source_id]
        <> detM = (Bx - Ax) * (Cy - Ay) - (Cx - Ax) * (By - Ay)
        <> lam1 = ((Px - Ax) * (Cy - Ay) - (Cx - Ax) * (Py - Ay)) / detM
        <> lam2 = ((Bx - Ax) * (Py - Ay) - (Px - Ax) * (By - Ay)) / detM
        barycentric_0[islot] = 1 - lam1 - lam2
        barycentric_1[islot] = lam1
        barycentric_2[islot] = lam2
        """
    elif dim == 3:
        body = """
        <> Ax = mesh_vertices_0[mesh_vertex_indices[iel, 0]]
        <> Ay = mesh_vertices_1[mesh_vertex_indices[iel, 0]]
        <> Az = mesh_vertices_2[mesh_vertex_indices[iel, 0]]
        <> v0x = mesh_vertices_0[mesh_vertex_indices[iel, 1]] - Ax
        <> v0y = mesh_vertices_1[mesh_vertex_indices[iel, 1]] - Ay
        <> v0z = mesh_vertices_2[mesh_vertex_indices[iel, 1]] - Az
        <> v1x = mesh_vertices_0[mesh_vertex_indices[iel, 2]] - Ax
        <> v1y = mesh_vertices_1[mesh_vertex_indices[iel, 2]] - Ay
        <> v1z = mesh_vertices_2[mesh_vertex_indices[iel, 2]] - Az
        <> v2x = mesh_vertices_0[mesh_vertex_indices[iel, 3]] - Ax
        <> v2y = mesh_vertices_1[mesh_vertex_indices[iel, 3]] - Ay
        <> v2z = mesh_vertices_2[mesh_vertex_indices[iel, 3]] - Az
        <> vpx = source_points_0[source_id] - Ax
        <> vpy = source_points_1[source_id] - Ay
        <> vpz = source_points_2[source_id] - Az
        <> detM = v0x * (v1y * v2z - v1z * v2y) - v1x * (v0y * v2z - v0z * v2y) + v2x * (v0y * v1z - v0z * v1y)
        <> lam1 = (vpx * (v1y * v2z - v1z * v2y) - v1x * (vpy * v2z - vpz * v2y) + v2x * (vpy * v1z - vpz * v1y)) / detM
        <> lam2 = (v0x * (vpy * v2z - vpz * v2y) - vpx * (v0y * v2z - v0z * v2y) + v2x * (v0y * vpz - v0z * vpy)) / detM
        <> lam3 = (v0x * (v1y * vpz - v1z * vpy) - v1x * (v0y * vpz - v0z * vpy) + vpx * (v0y * v1z - v0z * v1y)) / detM
        barycentric_0[islot] = 1 - lam1 - lam2 - lam3
        barycentric_1[islot] = lam1
        barycentric_2[islot] = lam2
        barycentric_3[islot] = lam3
        """
    else:
        raise NotImplementedError

    args = [
        lp.GlobalArg("source_element_indices", np.int32, "n_source_slots"),
        lp.GlobalArg("sources_in_element_lists", np.int32, "n_source_slots"),
        lp.GlobalArg("mesh_vertex_indices", np.int32, f"nelements, {dim + 1}"),
        *[lp.GlobalArg(f"mesh_vertices_{i}", coord_dtype, "n_mesh_vertices") for i in range(dim)],
        *[lp.GlobalArg(f"source_points_{i}", coord_dtype, "nsources") for i in range(dim)],
        *[lp.GlobalArg(f"barycentric_{i}", coord_dtype, "n_source_slots") for i in range(dim + 1)],
        lp.ValueArg("n_source_slots, nelements, nsources, n_mesh_vertices", np.int32),
    ]
    knl = lp.make_kernel(
        ["{ [ islot ] : 0 <= islot < n_source_slots }"],
        f"for islot\n <> source_id = sources_in_element_lists[islot]\n <> iel = source_element_indices[islot]\n{body}\nend",
        args,
        name="map_sources_to_template_simplex",
        lang_version=(2018, 2),
    )
    knl = lp.split_iname(knl, "islot", 128, outer_tag="g.0", inner_tag="l.0")
    return lp.set_options(knl, return_dict=True)


@context_dependent_memoize
def _get_from_meshmode_map_executor(context, dim, coord_dtype_descr):
    return _build_from_meshmode_map_to_template_kernel(dim, coord_dtype_descr).executor(context)


@lru_cache(maxsize=16)
def _build_from_meshmode_basis_tabulation_kernel(dim, coord_dtype_descr, value_dtype_descr):
    if dim not in (2, 3):
        raise NotImplementedError
    coord_dtype, value_dtype = np.dtype(coord_dtype_descr), np.dtype(value_dtype_descr)
    powers = " * ".join(
        f"(barycentric_{i}[islot] ** bernstein_alpha_{i}[ibasis])" for i in range(dim + 1)
    )
    args = [
        *[lp.GlobalArg(f"barycentric_{i}", coord_dtype, "n_source_slots") for i in range(dim + 1)],
        *[lp.GlobalArg(f"bernstein_alpha_{i}", np.int32, "n_basis") for i in range(dim + 1)],
        lp.GlobalArg("bernstein_coeffs", value_dtype, "n_basis"),
        lp.GlobalArg("basis_old_inverse", value_dtype, "n_basis, nunit_dofs"),
        lp.GlobalArg("rsplm", value_dtype, "n_source_slots, nunit_dofs"),
        lp.ValueArg("n_source_slots, n_basis, nunit_dofs", np.int32),
    ]
    knl = lp.make_kernel(
        ["{ [ islot, idof, ibasis ] : 0 <= islot < n_source_slots and 0 <= idof < nunit_dofs and 0 <= ibasis < n_basis }"],
        f"""
        for islot, idof
            rsplm[islot, idof] = sum(ibasis, basis_old_inverse[ibasis, idof] * (bernstein_coeffs[ibasis] * {powers}))
        end
        """,
        args,
        name="tabulate_from_meshmode_resampling",
        lang_version=(2018, 2),
    )
    knl = lp.split_iname(knl, "islot", 128, outer_tag="g.0", inner_tag="l.0")
    return lp.set_options(knl, return_dict=True)


@context_dependent_memoize
def _get_from_meshmode_basis_executor(context, dim, coord_dtype_descr, value_dtype_descr):
    return _build_from_meshmode_basis_tabulation_kernel(
        dim, coord_dtype_descr, value_dtype_descr
    ).executor(context)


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
        [deg_fact / math.prod(math.factorial(int(e)) for e in alpha) for alpha in bernstein_indices],
        dtype=dtype,
    )


def _map_to_simplex_barycentric(points, simplex_vertices):
    points, simplex_vertices = np.asarray(points), np.asarray(simplex_vertices)
    dim = simplex_vertices.shape[0]
    v0 = simplex_vertices[:, 0:1]
    bary_rest = np.linalg.solve(simplex_vertices[:, 1:] - v0, points - v0)
    return np.ascontiguousarray(np.vstack([1.0 - np.sum(bary_rest, axis=0, keepdims=True), bary_rest]))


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

    @memoize_method
    def codegen_get_dimension_specific_snippets(self):
        """Generate 2D or 3D point-in-simplex determinant snippets."""
        tol = -1e-12
        vnames = ("A", "B", "C", "D")[: self.dim + 1]
        axes = ("x", "y", "z")[: self.dim]
        code_get_simplex = "\n".join(
            f"<> {v}{ax} = mesh_vertices_{i}[mesh_vertex_indices[iel, {iv}]]"
            for iv, v in enumerate(vnames)
            for i, ax in enumerate(axes)
        )
        code_get_point = "\n".join(
            f"<> P{ax} = source_points_{i}[source_id]" for i, ax in enumerate(axes)
        )
        if self.dim == 2:
            def det2(u, v, w):
                return f"({v}x - {u}x)*({w}y - {u}y) - ({w}x - {u}x)*({v}y - {u}y)"
            code_measures = (
                f"<> s0 = {det2('P', 'B', 'C')}\n"
                f"<> s1 = {det2('A', 'P', 'C')}\n"
                f"<> s2 = {det2('A', 'B', 'P')}"
            )
            pairs = itertools.combinations(("0", "1", "2"), 2)
        elif self.dim == 3:
            def det3(u, v, w, z):
                return (
                    f"({v}x-{u}x)*(({w}y-{u}y)*({z}z-{u}z)-({w}z-{u}z)*({z}y-{u}y))"
                    f"-({w}x-{u}x)*(({v}y-{u}y)*({z}z-{u}z)-({v}z-{u}z)*({z}y-{u}y))"
                    f"+({z}x-{u}x)*(({v}y-{u}y)*({w}z-{u}z)-({v}z-{u}z)*({w}y-{u}y))"
                )
            code_measures = (
                f"<> s0 = {det3('P', 'B', 'C', 'D')}\n"
                f"<> s1 = {det3('A', 'P', 'C', 'D')}\n"
                f"<> s2 = {det3('A', 'B', 'P', 'D')}\n"
                f"<> s3 = {det3('A', 'B', 'C', 'P')}"
            )
            pairs = itertools.combinations(("0", "1", "2", "3"), 2)
        else:
            raise NotImplementedError
        return {
            "code_get_simplex": code_get_simplex,
            "code_get_point": code_get_point,
            "code_compute_simplex_measures": code_measures,
            "code_measures_have_common_sign": " and ".join(
                f"s{a} * s{b} >= {tol}" for a, b in pairs
            ),
        }

    @memoize_method
    def get_simplex_lookup_kernel(self):
        """Build the parallel Loopy kernel assigning each source point to its simplex."""
        snippets = self.codegen_get_dimension_specific_snippets()
        knl = lp.make_kernel(
            [
                "{ [ iel ]: 0 <= iel < nelements }",
                "{ [ ineighbor ]: nearby_leaves_beg <= ineighbor < nearby_leaves_end }",
                "{ [ isrc ]: 0 <= isrc < n_box_sources }",
            ],
            [
                """
                for iel
                    <> nearby_leaves_beg = leaves_near_ball_starts[iel]
                    <> nearby_leaves_end = leaves_near_ball_starts[iel + 1]
                    {code_get_simplex}
                    for ineighbor
                        <> ileaf = leaves_near_ball_lists[ineighbor]
                        <> box_source_beg = box_source_starts[ileaf]
                        <> n_box_sources = box_source_counts_cumul[ileaf]
                        for isrc
                            <> source_id = box_source_beg + isrc
                            {code_get_point}
                            {code_compute_simplex_measures}
                            if {code_measures_have_common_sign}
                                result[source_id] = minimum(result[source_id], iel) {{id=write_elem, atomic}}
                            end
                        end
                    end
                end
                """.format(**snippets)
            ],
            [
                lp.ValueArg("nelements, dim, nboxes, nsources", np.int32),
                lp.GlobalArg("mesh_vertex_indices", np.int32, f"nelements, {self.dim + 1}"),
                lp.GlobalArg("box_source_starts", np.int32, "nboxes"),
                lp.GlobalArg("box_source_counts_cumul", np.int32, "nboxes"),
                lp.GlobalArg("leaves_near_ball_lists", np.int32, None),
                lp.GlobalArg("result", AtomicNumpyType(np.int32), "nsources"),
                "...",
            ],
            name="build_sources_in_simplex_lookup",
            silenced_warnings=["write_race(write_elem)"],
            lang_version=(2018, 2),
        )
        return lp.split_iname(knl, "iel", 64, outer_tag="g.0", inner_tag="l.0")

    @memoize_method
    def _get_simplex_lookup_executor(self, context):
        return self.get_simplex_lookup_kernel().executor(context)

    def compute_short_lists(self, actx, wait_for=None):
        """Find candidate overlapping boxtree leaves for each simplex bounding ball."""
        actx = _as_meshmode_actx(actx)
        if len(self.discr.mesh.groups) > 1:
            raise NotImplementedError("Mixed elements not supported")
        nodes = self.discr.mesh.groups[0].nodes
        lo, hi = np.min(nodes, axis=2), np.max(nodes, axis=2)
        centers = obj_array_1d([cl.array.to_device(actx.queue, 0.5 * (hi[i] + lo[i])) for i in range(self.dim)])
        radii = cl.array.to_device(actx.queue, 0.5 * np.max(hi - lo, axis=0))
        return self.area_query_builder(
            self.boxtree_actx, self.tree, centers, radii, peer_lists=None, wait_for=wait_for
        )

    def __call__(self, actx, balls_to_leaves_lookup=None, wait_for=None):
        """Build the :class:`ElementsToSourcesLookup` on *actx*."""
        actx = _as_meshmode_actx(actx)
        plog = ProcessLogger(logger, "element-to-source lookup: run area query")
        if balls_to_leaves_lookup is None:
            balls_to_leaves_lookup, evt = self.compute_short_lists(actx, wait_for=wait_for)
            wait_for = [evt]

        exec_knl = self._get_simplex_lookup_executor(actx.queue.context)
        verts_dev = [cl.array.to_device(actx.queue, v) for v in self.discr.mesh.vertices]
        nelements = self.discr.mesh.nelements
        evt, (source_to_element,) = exec_knl(
            actx.queue,
            dim=self.dim,
            nboxes=self.tree.nboxes,
            nelements=nelements,
            nsources=self.tree.nsources,
            result=cl.array.zeros(actx.queue, self.tree.nsources, dtype=np.int32) + nelements,
            mesh_vertex_indices=self.discr.mesh.groups[0].vertex_indices,
            box_source_starts=self.tree.box_source_starts,
            box_source_counts_cumul=self.tree.box_source_counts_cumul,
            leaves_near_ball_starts=balls_to_leaves_lookup.leaves_near_ball_starts,
            leaves_near_ball_lists=balls_to_leaves_lookup.leaves_near_ball_lists,
            wait_for=wait_for,
            **{f"mesh_vertices_{i}": verts_dev[i] for i in range(self.dim)},
            **{f"source_points_{i}": self.tree.sources[i] for i in range(self.dim)},
        )

        if self.tree.nsources > 0:
            evt.wait()
            max_elem = int(cl.array.max(source_to_element, queue=actx.queue).get())
            if max_elem >= nelements:
                raise ValueError(
                    "Found source point(s) not covered by any mesh element."
                )

        starts, lists, evt = self.key_value_sorter(
            actx.queue,
            keys=source_to_element,
            values=cl.array.arange(actx.queue, self.tree.nsources, dtype=self.tree.box_id_dtype),
            nkeys=nelements,
            starts_dtype=self.tree.box_id_dtype,
            wait_for=[evt],
        )
        plog.done()
        return (
            ElementsToSourcesLookup(
                tree=self.tree, discr=self.discr,
                sources_in_element_starts=starts, sources_in_element_lists=lists,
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
            [c.with_queue(actx.queue) for c in flatten(actx.thaw(self.discr.nodes()), actx, leaf_class=DOFArray)]
        )
        lookup_tol = _compute_leaves_to_nodes_lookup_tol(self.trav.tree, tol)
        radii = _make_constant_array(actx.queue, nodes[0], lookup_tol)
        aq, _ = self.leaves_to_balls_lookup_builder.area_query_builder(
            self.boxtree_actx, self.trav.tree, nodes, radii, wait_for=wait_for
        )
        missing = _count_missing_nodes_from_leaf_starts(aq.leaves_near_ball_starts, actx.queue)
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
        evt = expander(expanded, aq.leaves_near_ball_starts, len(aq.leaves_near_ball_starts))
        starts, lists, evt = self.leaves_to_balls_lookup_builder.key_value_sorter(
            self.boxtree_actx.queue, aq.leaves_near_ball_lists, expanded,
            self.trav.tree.nboxes, starts_dtype=self.trav.tree.box_id_dtype, wait_for=[evt],
        )
        return (
            LeavesToNodesLookup(
                trav=self.trav, discr=self.discr,
                nodes_in_leaf_starts=starts, nodes_in_leaf_lists=lists,
                leaves_near_ball_starts=aq.leaves_near_ball_starts,
                leaves_near_ball_lists=aq.leaves_near_ball_lists,
            ),
            evt,
        )


def _from_meshmode_source_barycentric_coords(
    actx, *, dim, coord_dtype, mesh, megroup, tree, nelements, nsources,
    n_source_slots, source_element_indices_dev, sources_in_element_lists_dev,
):
    bary_dev = obj_array_1d([cl.array.empty(actx.queue, n_source_slots, dtype=coord_dtype) for _ in range(dim + 1)])
    if n_source_slots == 0:
        return bary_dev
    verts_dev = [
        cl.array.to_device(actx.queue, np.ascontiguousarray(mesh.vertices[i], dtype=coord_dtype))
        for i in range(dim)
    ]
    map_exec = _get_from_meshmode_map_executor(actx.queue.context, dim, coord_dtype.str)
    evt, res = map_exec(
        actx.queue,
        source_element_indices=source_element_indices_dev,
        sources_in_element_lists=sources_in_element_lists_dev,
        mesh_vertex_indices=np.ascontiguousarray(megroup.vertex_indices, dtype=np.int32),
        n_source_slots=np.int32(n_source_slots),
        nelements=np.int32(nelements),
        nsources=np.int32(nsources),
        n_mesh_vertices=np.int32(mesh.vertices.shape[1]),
        **{f"mesh_vertices_{i}": verts_dev[i] for i in range(dim)},
        **{f"source_points_{i}": tree.sources[i] for i in range(dim)},
        **{f"barycentric_{i}": bary_dev[i] for i in range(dim + 1)},
    )
    out = obj_array_1d([res[f"barycentric_{i}"] for i in range(dim + 1)])
    for i in range(dim + 1):
        out[i].add_event(evt)
    return out


def _from_meshmode_resampling_matrix(
    actx, *, dim, degree, coord_dtype, value_dtype, degroup, template_simplex,
    barycentric_dev, n_source_slots, nunit_dofs,
):
    rsplm = cl.array.empty(actx.queue, (n_source_slots, nunit_dofs), dtype=value_dtype)
    if n_source_slots == 0:
        return rsplm

    b_idx = _get_from_meshmode_simplex_bernstein_indices(dim, degree)
    if len(b_idx) != nunit_dofs:
        raise ValueError(f"unexpected simplex polynomial space size: got {len(b_idx)}, expected {nunit_dofs}")
    unit_bary = _map_to_simplex_barycentric(
        np.ascontiguousarray(degroup.unit_nodes, dtype=coord_dtype), template_simplex
    )
    b_coeffs_real = _get_from_meshmode_simplex_bernstein_coefficients(b_idx, np.float64)
    basis_old = b_coeffs_real[:, None] * np.prod(
        [unit_bary[i][None, :] ** b_idx[:, i][:, None] for i in range(dim + 1)], axis=0
    )
    basis_inv_dev = cl.array.to_device(actx.queue, np.ascontiguousarray(np.linalg.inv(basis_old.T), dtype=value_dtype))
    b_coeffs_dev = cl.array.to_device(actx.queue, np.ascontiguousarray(b_coeffs_real, dtype=value_dtype))
    alpha_dev = [
        cl.array.to_device(actx.queue, np.ascontiguousarray(b_idx[:, i], dtype=np.int32))
        for i in range(dim + 1)
    ]

    exec_knl = _get_from_meshmode_basis_executor(actx.queue.context, dim, coord_dtype.str, value_dtype.str)
    evt, res = exec_knl(
        actx.queue,
        bernstein_coeffs=b_coeffs_dev,
        basis_old_inverse=basis_inv_dev,
        rsplm=rsplm,
        n_source_slots=np.int32(n_source_slots),
        n_basis=np.int32(len(b_idx)),
        nunit_dofs=np.int32(nunit_dofs),
        **{f"barycentric_{i}": barycentric_dev[i] for i in range(dim + 1)},
        **{f"bernstein_alpha_{i}": alpha_dev[i] for i in range(dim + 1)},
    )
    rsplm = res["rsplm"]
    rsplm.add_event(evt)
    return rsplm


def interpolate_from_meshmode(actx, dof_vec, elements_to_sources_lookup, order="tree"):
    """Interpolate a DoF vector from :mod:`meshmode` onto boxtree source nodes."""
    if not isinstance(dof_vec, cl.array.Array):
        raise TypeError("non-array passed to interpolator")
    actx = _as_meshmode_actx(actx)
    assert len(elements_to_sources_lookup.discr.groups) == 1
    assert len(elements_to_sources_lookup.discr.mesh.groups) == 1
    degroup = elements_to_sources_lookup.discr.groups[0]
    megroup = elements_to_sources_lookup.discr.mesh.groups[0]
    if not degroup.is_affine:
        raise ValueError("interpolation requires affinely mapped elements")

    mesh = elements_to_sources_lookup.discr.mesh
    dim = elements_to_sources_lookup.discr.dim
    template_simplex = np.ascontiguousarray(megroup.vertex_unit_coordinates().T)
    starts = elements_to_sources_lookup.sources_in_element_starts.get(actx.queue)
    lists = np.ascontiguousarray(
        elements_to_sources_lookup.sources_in_element_lists.get(actx.queue), dtype=np.int32
    )
    tree = elements_to_sources_lookup.tree
    nsources, nunit_dofs = int(tree.nsources), int(degroup.unit_nodes.shape[1])
    value_dtype = np.dtype(np.result_type(dof_vec.dtype, np.float64))
    coord_dtype = np.dtype(tree.coord_dtype)

    src_el_idx = np.repeat(np.arange(degroup.nelements, dtype=np.int32), np.diff(starts))
    src_el_dev = cl.array.to_device(actx.queue, src_el_idx)
    lists_dev = cl.array.to_device(actx.queue, lists)
    n_slots = len(lists)

    bary_dev = _from_meshmode_source_barycentric_coords(
        actx, dim=dim, coord_dtype=coord_dtype, mesh=mesh, megroup=megroup, tree=tree,
        nelements=degroup.nelements, nsources=nsources, n_source_slots=n_slots,
        source_element_indices_dev=src_el_dev, sources_in_element_lists_dev=lists_dev,
    )
    rsplm = _from_meshmode_resampling_matrix(
        actx, dim=dim, degree=int(degroup.order), coord_dtype=coord_dtype, value_dtype=value_dtype,
        degroup=degroup, template_simplex=template_simplex, barycentric_dev=bary_dev,
        n_source_slots=n_slots, nunit_dofs=nunit_dofs,
    )

    from arraycontext.impl.pyopencl.taggable_cl_array import to_tagged_cl_array

    work = dof_vec.astype(value_dtype) if np.dtype(dof_vec.dtype) != value_dtype else dof_vec
    flat = to_tagged_cl_array(work)
    sym_shape = flat.shape[:-1]
    nvecs = 1 if not sym_shape else int(np.prod(sym_shape, dtype=np.int64))
    dof_by_el = flat.reshape((nvecs, degroup.nelements, nunit_dofs))
    source_vec = cl.array.zeros(actx.queue, (nvecs, nsources), dtype=value_dtype)

    if n_slots > 0:
        apply_exec = _get_from_meshmode_resampling_executor(actx.queue.context, value_dtype.str)
        evt, res = apply_exec(
            actx.queue, rsplm=rsplm, dof_by_el=dof_by_el,
            source_element_indices=src_el_dev, sources_in_element_lists=lists_dev,
            source_vec=source_vec, nvecs=np.int32(nvecs), nelements=np.int32(degroup.nelements),
            n_source_slots=np.int32(n_slots), nunit_dofs=np.int32(nunit_dofs), nsources=np.int32(nsources),
        )
        source_vec = res["source_vec"]
        source_vec.add_event(evt)

    source_vec = source_vec[0] if not sym_shape else source_vec.reshape((*sym_shape, nsources))
    if order == "tree":
        return source_vec
    if order == "user":
        if not sym_shape:
            return source_vec[tree.sorted_target_ids]
        flat_out = source_vec.reshape((nvecs, nsources))
        user_out = cl.array.empty(actx.queue, (nvecs, nsources), dtype=value_dtype)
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
    target_points = flatten(actx.thaw(leaves_to_nodes_lookup.discr.nodes()), actx, leaf_class=DOFArray)
    trav = leaves_to_nodes_lookup.trav
    tree = trav.tree
    dim = tree.dimensions
    pts_per_box = tree.ntargets // trav.ntarget_boxes
    q_order = int(pts_per_box ** (1 / dim) + 0.25)
    assert pts_per_box * trav.ntarget_boxes == tree.ntargets and q_order**dim == pts_per_box

    from volumential.volume_fmm import interpolate_volume_potential

    extra = {}
    starts = getattr(leaves_to_nodes_lookup, "leaves_near_ball_starts", None)
    lists = getattr(leaves_to_nodes_lookup, "leaves_near_ball_lists", None)
    if starts is not None and lists is not None:
        extra["leaves_near_ball_starts"] = starts
        extra["leaves_near_ball_lists"] = lists

    return interpolate_volume_potential(
        target_points=target_points, traversal=trav, wrangler=None, potential=potential,
        potential_in_tree_order=potential_in_tree_order, dim=dim, tree=tree,
        queue=actx.queue, q_order=q_order, dtype=potential.dtype, **extra,
    )
