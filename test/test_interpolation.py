# SPDX-License-Identifier: MIT
"""Tests for interpolation between meshmode discretizations and the box tree."""

from types import SimpleNamespace

import numpy as np
import pyopencl as cl
import pytest
from arraycontext import flatten
from boxtree.array_context import PyOpenCLArrayContext as BoxtreePyOpenCLArrayContext
from meshmode.array_context import PyOpenCLArrayContext
from meshmode.discretization import Discretization
from meshmode.discretization.poly_element import (
    PolynomialWarpAndBlend2DRestrictingGroupFactory,
    PolynomialWarpAndBlend3DRestrictingGroupFactory,
)
from meshmode.dof_array import DOFArray
from meshmode.mesh.generation import generate_regular_rect_mesh

from volumential.mesh.interpolation import (
    ElementsToSourcesLookupBuilder,
    LeavesToNodesLookupBuilder,
    _compute_leaves_to_nodes_lookup_tol,
    _count_missing_nodes_from_leaf_starts,
    _make_constant_array,
    interpolate_from_meshmode,
    interpolate_to_meshmode,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info


def random_polynomial_func(dim, degree, seed=None):
    rng = np.random.default_rng(seed=seed)
    coefs = rng.random((degree + 1,) * dim)

    def poly_func(pts):
        if dim == 1 and pts.ndim == 1:
            pts = pts.reshape(1, -1)
        res = np.zeros(pts.shape[1])
        for deg in np.ndindex(coefs.shape):
            if sum(deg) > degree:
                continue
            mono = np.ones(pts.shape[1])
            for ax in range(dim):
                mono *= pts[ax, :] ** deg[ax]
            res += coefs[deg] * mono
        return res

    return poly_func


def _smooth_func(dim):
    if dim == 2:
        return lambda pts: np.sin(pts[0] + pts[1]) * pts[0]
    return lambda pts: np.sin(pts[0] + pts[1] * pts[2]) * pts[0]


def _eval_on_discr_nodes(queue, discr, func):
    arr_ctx = PyOpenCLArrayContext(queue)
    nodes = np.vstack([c.get() for c in flatten(arr_ctx.thaw(discr.nodes()), arr_ctx, leaf_class=DOFArray)])
    return cl.array.to_device(queue, func(nodes))


def _make_mesh_and_boxgeo(cl_ctx, queue, dim, degree, nel_1d, n_levels, q_order, a=-0.5, b=0.5):
    mesh = generate_regular_rect_mesh(a=(a,) * dim, b=(b,) * dim, nelements_per_axis=(nel_1d,) * dim)
    arr_ctx = PyOpenCLArrayContext(queue)
    gfac = (
        PolynomialWarpAndBlend2DRestrictingGroupFactory(order=degree)
        if dim == 2
        else PolynomialWarpAndBlend3DRestrictingGroupFactory(order=degree)
    )
    discr = Discretization(arr_ctx, mesh, gfac)
    meshgen_cls = MeshGen2D if dim == 2 else MeshGen3D
    box_mesh = meshgen_cls(q_order, n_levels, a=a, b=b, queue=queue)
    _, _, tree, trav = build_geometry_info(
        cl_ctx, queue, dim, q_order, box_mesh, a=a, b=b
    )
    boxgeo = SimpleNamespace(tree=tree, trav=trav)
    return arr_ctx, discr, boxgeo


def _drive_interpolation(cl_ctx, queue, direction, dim, degree, nel_1d, n_levels, q_order, test_case="exact", seed=0):
    arr_ctx, discr, boxgeo = _make_mesh_and_boxgeo(cl_ctx, queue, dim, degree, nel_1d, n_levels, q_order)
    func = random_polynomial_func(dim, degree, seed) if test_case == "exact" else _smooth_func(dim)
    tree = BoxtreePyOpenCLArrayContext(queue).to_numpy(boxgeo.tree)

    if direction == "from":
        lookup, _ = ElementsToSourcesLookupBuilder(cl_ctx, tree=boxgeo.tree, discr=discr)(arr_ctx)
        res = interpolate_from_meshmode(arr_ctx, _eval_on_discr_nodes(queue, discr, func), lookup).get(queue)
        ref = func(np.vstack(tree.sources))
    else:
        lookup, _ = LeavesToNodesLookupBuilder(cl_ctx, trav=boxgeo.trav, discr=discr)(arr_ctx)
        res = interpolate_to_meshmode(arr_ctx, func(np.vstack(tree.sources)), lookup).get(queue)
        ref = _eval_on_discr_nodes(queue, discr, func).get(queue)

    return np.allclose(ref, res) if test_case == "exact" else float(np.linalg.norm(ref - res, ord=np.inf))


def test_from_meshmode_user_order_and_int_payload(ctx_factory):
    cl_ctx = ctx_factory()
    queue = cl.CommandQueue(cl_ctx)
    arr_ctx, discr, boxgeo = _make_mesh_and_boxgeo(cl_ctx, queue, 2, 2, 8, 4, 3)
    lookup, _ = ElementsToSourcesLookupBuilder(cl_ctx, tree=boxgeo.tree, discr=discr)(arr_ctx)
    scalar_dof = _eval_on_discr_nodes(queue, discr, random_polynomial_func(2, 2, seed=17)).get(queue)

    # Multi-axis user-order permutation check
    dof_host = np.array([[(1 + i + 2 * j) * scalar_dof + (i - j) for j in range(3)] for i in range(2)])
    dof_vec = cl.array.to_device(queue, dof_host)
    tree_order = interpolate_from_meshmode(arr_ctx, dof_vec, lookup, order="tree").get(queue)
    user_order = interpolate_from_meshmode(arr_ctx, dof_vec, lookup, order="user").get(queue)
    tree = BoxtreePyOpenCLArrayContext(queue).to_numpy(boxgeo.tree)
    assert np.allclose(user_order, tree_order[..., tree.sorted_target_ids])

    # Integer payload promotes to float
    dof_int = np.rint(16 * scalar_dof).astype(np.int32)
    interp_int = interpolate_from_meshmode(arr_ctx, cl.array.to_device(queue, dof_int), lookup, order="tree").get(queue)
    interp_ref = interpolate_from_meshmode(arr_ctx, cl.array.to_device(queue, dof_int.astype(np.float64)), lookup, order="tree").get(queue)
    assert np.issubdtype(interp_int.dtype, np.floating)
    assert np.allclose(interp_int, interp_ref)


def test_lookup_helpers_and_prebuilt_forwarding(ctx_factory, monkeypatch):
    from volumential.mesh import interpolation

    tree64 = SimpleNamespace(coord_dtype=np.float64, root_extent=1.0, nlevels=1)
    assert _compute_leaves_to_nodes_lookup_tol(tree64, 1.0e-12) == pytest.approx(1.0e-12)
    tree32 = SimpleNamespace(coord_dtype=np.float32, root_extent=1.0e8, nlevels=20)
    assert _compute_leaves_to_nodes_lookup_tol(tree32, 1.0e-12) == pytest.approx(
        min(64.0 * np.finfo(np.float32).eps * 1.0e8, 0.25 * (1.0e8 / (1 << 19)))
    )

    cl_ctx = ctx_factory()
    queue = cl.CommandQueue(cl_ctx)
    assert _count_missing_nodes_from_leaf_starts(cl.array.to_device(queue, np.array([0, 2, 2, 5], dtype=np.int32)), queue) == 1
    assert _count_missing_nodes_from_leaf_starts(cl.array.to_device(queue, np.array([0, 1, 2, 5], dtype=np.int32)), queue) == 0
    assert _count_missing_nodes_from_leaf_starts(cl.array.to_device(queue, np.array([0, 1, 1, 4], dtype=np.int32)).with_queue(None), queue) == 1

    ref = cl.array.arange(queue, 7, dtype=np.float64).with_queue(None)
    assert np.allclose(_make_constant_array(queue, ref, 1.25).get(queue), np.full(ref.shape, 1.25))

    arr_ctx, discr, boxgeo = _make_mesh_and_boxgeo(cl_ctx, queue, 2, 1, 4, 2, 3)
    lookup, _ = LeavesToNodesLookupBuilder(cl_ctx, trav=boxgeo.trav, discr=discr)(arr_ctx)
    captured = {}

    def _fake_interp(target_points, traversal, wrangler, potential, **kwargs):
        captured["starts"] = kwargs.get("leaves_near_ball_starts")
        captured["lists"] = kwargs.get("leaves_near_ball_lists")
        return cl.array.zeros(queue, len(target_points[0]), dtype=np.float64)

    monkeypatch.setattr(interpolation, "interpolate_volume_potential", _fake_interp)
    interpolate_to_meshmode(arr_ctx, np.zeros(boxgeo.tree.nsources, dtype=np.float64), lookup)
    assert captured["starts"] is lookup.leaves_near_ball_starts
    assert captured["lists"] is lookup.leaves_near_ball_lists


@pytest.mark.parametrize(
    ("direction", "dim", "params"),
    [
        ("from", 2, (1, 8, 3, 1)), ("from", 2, (1, 8, 7, 3)), ("from", 2, (2, 32, 5, 2)),
        ("to", 2, (1, 8, 3, 2)), ("to", 2, (2, 16, 3, 3)), ("to", 2, (4, 64, 7, 5)),
        ("from", 3, (1, 3, 3, 1)), ("from", 3, (3, 3, 4, 3)), ("from", 3, (5, 2, 2, 2)),
        ("to", 3, (1, 5, 3, 2)), ("to", 3, (2, 7, 3, 3)), ("to", 3, (4, 8, 3, 5)),
    ],
)
def test_meshmode_interpolation_exact(ctx_factory, direction, dim, params):
    cl_ctx = ctx_factory()
    assert _drive_interpolation(cl_ctx, cl.CommandQueue(cl_ctx), direction, dim, *params, test_case="exact")


@pytest.mark.parametrize(
    ("direction", "dim", "params"),
    [
        ("from", 2, (1, 128, 5, 1)), ("from", 2, (3, 64, 5, 4)),
        ("to", 2, (1, 32, 7, 2)), ("to", 2, (3, 64, 6, 4)),
        ("from", 3, (6, 4, 5, 1)), ("from", 3, (8, 2, 3, 4)),
        ("to", 3, (2, 5, 4, 4)), ("to", 3, (4, 7, 3, 5)),
    ],
)
def test_meshmode_interpolation_nonexact(ctx_factory, direction, dim, params):
    cl_ctx = ctx_factory()
    assert _drive_interpolation(cl_ctx, cl.CommandQueue(cl_ctx), direction, dim, *params, test_case="non-exact") < 1e-3
