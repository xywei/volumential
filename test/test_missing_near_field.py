"""A 3D solver without a near-field table must not drop List 1 silently."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import pyopencl as cl
from sumpy.array_context import PyOpenCLArrayContext

from volumential._runtime.device import to_host
from volumential.fmm import (
    build_native_fmm_plan,
    make_exp_m2l_solver,
    make_taylor_m2l_solver,
)
from volumential.fmm._base import MissingNearFieldWarning
from volumential.mesh.meshgen import MeshGen3D
from volumential.mesh.tree import build_particle_tree_from_box_tree


@pytest.fixture(scope="module")
def small_case():
    """Queue, plan of 4^3 leaves of order 2, density and weighted density."""
    queue = cl.CommandQueue(cl.create_some_context(interactive=False))
    mesh = MeshGen3D(2, 3, a=-1.0, b=1.0, queue=queue)
    points = np.asarray(mesh.get_q_points())
    density = np.exp(-3.0 * np.sum(points**2, axis=1))
    tree = build_particle_tree_from_box_tree(
        PyOpenCLArrayContext(queue), mesh.boxtree, points
    )
    plan = build_native_fmm_plan(tree, queue=queue)
    return queue, plan, density, density * np.asarray(mesh.get_q_weights())


def _values(queue, potential) -> np.ndarray:
    if isinstance(potential, np.ndarray) and potential.dtype == object:
        potential = potential[0]
    return np.asarray(to_host(queue, potential))


@pytest.mark.parametrize(
    "make_solver", [make_exp_m2l_solver, make_taylor_m2l_solver]
)
def test_solve_without_table_warns(small_case, make_solver) -> None:
    """The default ``pde_conforming="auto"`` does not stand in for the table."""
    queue, plan, density, weighted = small_case
    solver = make_solver(
        queue, plan, quad_order=2, tol=1e-3, order=4, precision="fp64"
    )
    with pytest.warns(MissingNearFieldWarning, match="near_field_table=None"):
        incomplete = _values(queue, solver.solve(weighted, density))

    # Asking for the far field by name is silent and gives the same numbers.
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingNearFieldWarning)
        far = _values(queue, solver.solve(weighted, density, exclude_list1=True))
    np.testing.assert_allclose(incomplete, far, rtol=1e-13)


def test_native_batch_without_table_warns(small_case) -> None:
    """The batched native path has its own List 1 stage and warns as well."""
    from volumential._runtime.native_c_backend import native_c_available

    if not native_c_available():
        pytest.skip("needs a C compiler")
    queue, plan, density, weighted = small_case
    solver = make_taylor_m2l_solver(
        queue,
        plan,
        quad_order=2,
        tol=1e-3,
        order=4,
        precision="fp64",
        backend="loopty-c",
    )
    sources, weights = np.stack([density] * 4), np.stack([weighted] * 4)
    with pytest.warns(MissingNearFieldWarning):
        solver.solve_batch(weights, sources)
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingNearFieldWarning)
        solver.solve_batch(weights, sources, exclude_list1=True)
