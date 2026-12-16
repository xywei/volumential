# SPDX-License-Identifier: MIT
"""Accuracy and smoke tests for constant, harmonic, and biharmonic QBX extensions."""

from functools import partial

import modepy as mp
import numpy as np
import pyopencl as cl
import pytest
from arraycontext import flatten, unflatten
from meshmode.discretization import Discretization
from meshmode.discretization.poly_element import (
    InterpolatoryQuadratureSimplexGroupFactory,
)
from meshmode.dof_array import DOFArray
from meshmode.mesh import SimplexElementGroup, make_mesh
from meshmode.mesh.generation import ellipse
from pytential.array_context import PyOpenCLArrayContext
from pytential.qbx import QBXLayerPotentialSource
from pytential.target import PointsTarget

import volumential.mesh.meshgen as mg
from volumential.extensions.function_extension import (
    compute_biharmonic_extension,
    compute_constant_extension,
    compute_harmonic_extension,
)


def _make_closed_curve_mesh(curve_f, element_boundaries, order):
    nelements = len(element_boundaries) - 1
    unit_nodes = mp.warp_and_blend_nodes(1, order)
    vertices = curve_f(element_boundaries)[:, :nelements]
    vertex_indices = np.vstack([
        np.arange(0, nelements, dtype=np.int32),
        np.arange(1, nelements + 1, dtype=np.int32) % nelements,
    ]).T
    t = element_boundaries[:-1, None] + np.diff(element_boundaries)[:, None] * (0.5 * (unit_nodes + 1))
    nodes = curve_f(t.ravel()).reshape(vertices.shape[0], nelements, -1)
    egroup = SimplexElementGroup.make_group(
        order, vertex_indices=vertex_indices, nodes=nodes, unit_nodes=unit_nodes,
    )
    return make_mesh(
        vertices=vertices, groups=[egroup], is_conforming=True, skip_element_orientation_test=True,
    )


@pytest.fixture(scope="module")
def qbx_setup(fp64_queue):
    """Shared 2D unit-circle QBX source and discretization reused across extension tests."""
    platform_names = {dev.platform.name for dev in fp64_queue.context.devices}
    if "Intel(R) OpenCL" in platform_names:
        pytest.skip("QBX function-extension tests are unstable on Intel(R) OpenCL")
    actx = PyOpenCLArrayContext(fp64_queue)
    mesh = _make_closed_curve_mesh(partial(ellipse, 1.0), np.linspace(0, 1, 41), order=4)
    discr = Discretization(actx, mesh, InterpolatoryQuadratureSimplexGroupFactory(4))
    qbx = QBXLayerPotentialSource(discr, fine_order=16, qbx_order=3, fmm_order=False)
    return fp64_queue, actx, qbx, discr


def test_constant_extension(qbx_setup):
    queue, actx, qbx, discr = qbx_setup
    targets = np.array([[1.5, -1.25, 0.0], [0.0, 0.5, -1.75]], dtype=np.float64)
    ext_f, _ = compute_constant_extension(
        queue, PointsTarget(actx.freeze(actx.from_numpy(targets))), qbx, discr, constant_val=2.5, actx=actx,
    )
    np.testing.assert_allclose(actx.to_numpy(ext_f), 2.5)


@pytest.mark.parametrize("use_volume_mesh", [False, True])
def test_harmonic_extension_interior_linear_accuracy(qbx_setup, use_volume_mesh):
    queue, actx, qbx, discr = qbx_setup
    if use_volume_mesh:
        mesh = mg.MeshGen2D(degree=2, nlevels=2, a=-0.4, b=0.4, queue=queue)
        pts = np.ascontiguousarray(np.asarray(mesh.get_q_points()[:16], dtype=np.float64).T)
    else:
        pts = np.array([[0.2, -0.15, 0.35, -0.3], [0.1, 0.25, -0.2, -0.1]], dtype=np.float64)

    f = actx.thaw(discr.nodes())[0]
    ext_f, debug = compute_harmonic_extension(
        queue, PointsTarget(actx.freeze(actx.from_numpy(pts))), qbx, discr, f,
        loc_sign=-1, target_association_tolerance=0.05, gmres_tolerance=1e-10, actx=actx,
    )
    result = actx.to_numpy(ext_f)
    assert debug["gmres_result"].state == "success"
    assert debug["representation_mode"] == "d_only"
    np.testing.assert_allclose(result, pts[0], atol=2.0e-2, rtol=0.0)


@pytest.mark.parametrize(
    ("u_fn", "ux_fn", "uy_fn", "u_tol", "g_tol"),
    [
        (lambda x, y: x, lambda x, y: np.ones_like(x), lambda x, y: np.zeros_like(y), 5e-2, 8e-2),
        (lambda x, y: x**3 + y**3, lambda x, y: 3.0 * x**2, lambda x, y: 3.0 * y**2, 5e-3, 1e-2),
    ],
    ids=["linear", "cubic"],
)
def test_biharmonic_extension_accuracy(qbx_setup, u_fn, ux_fn, uy_fn, u_tol, g_tol):
    queue, actx, qbx, discr = qbx_setup
    bdry_nodes = actx.thaw(discr.nodes())
    xb = actx.to_numpy(flatten(bdry_nodes[0], actx, leaf_class=DOFArray))
    yb = actx.to_numpy(flatten(bdry_nodes[1], actx, leaf_class=DOFArray))

    def _to_dof(arr):
        return unflatten(bdry_nodes[0], actx.from_numpy(np.ascontiguousarray(arr)), actx)

    pts = np.array([[0.2, -0.15, 0.35, -0.3], [0.1, 0.25, -0.2, -0.1]], dtype=np.float64)
    ext_f, ext_fx, ext_fy, debug = compute_biharmonic_extension(
        queue, PointsTarget(actx.freeze(actx.from_numpy(pts))), qbx, discr,
        _to_dof(u_fn(xb, yb)), _to_dof(ux_fn(xb, yb)), _to_dof(uy_fn(xb, yb)),
        loc_sign=-1, target_association_tolerance=0.05, enforce_affine_match=True, actx=actx,
    )
    assert debug["gmres_result_mu"].state == "success"
    assert debug["gmres_result_sigma"].state == "success"
    np.testing.assert_allclose(actx.to_numpy(ext_f), u_fn(pts[0], pts[1]), atol=u_tol, rtol=0.0)
    np.testing.assert_allclose(actx.to_numpy(ext_fx), ux_fn(pts[0], pts[1]), atol=g_tol, rtol=0.0)
    np.testing.assert_allclose(actx.to_numpy(ext_fy), uy_fn(pts[0], pts[1]), atol=g_tol, rtol=0.0)
