# SPDX-License-Identifier: MIT
"""The 3D Laplace volume potential at arbitrary points."""

from __future__ import annotations

import math

import numpy as np
import pytest
from _brute_force_potential import brute_force_potential, gauss

from sumpy.kernel import HelmholtzKernel, LaplaceKernel

from volumential.fmm.point_potential import potential_at_points
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all


UNIT = gauss(8)[0].astype(np.float64)
BOX_NODES = np.stack(np.meshgrid(UNIT, UNIT, UNIT, indexing="ij"), -1).reshape(-1, 3)
needs_extended_precision = pytest.mark.skipif(
    np.finfo(np.longdouble).eps > 1e-18, reason="needs a long double of 80 bits"
)


def grid(shape: tuple[int, int, int], h: float, origin: np.ndarray):
    cells = np.stack(np.meshgrid(*map(np.arange, shape), indexing="ij"), -1)
    cells = cells.reshape(-1, 3)
    nodes = origin + h * (cells[:, None] + BOX_NODES)
    return cells, nodes.reshape(-1, 3)


def interpolate(cells, values, unit_points: np.ndarray, box: np.ndarray):
    """Values of the box polynomials at points in grid coordinates."""
    t = unit_points - cells[box]
    basis = [evaluate_lagrange_basis_1d_all(UNIT, t[:, a]) for a in range(3)]
    return np.einsum("in,jn,kn,nijk->n", *basis, values.reshape(-1, 8, 8, 8)[box])


@pytest.fixture(scope="module")
def patchwork():
    """A new cubic polynomial in every box and one empty box: jumps of size one."""
    origin, h = np.array([-0.4, 0.2, 0.1]), 0.25
    cells, nodes = grid((7, 3, 4), h, origin)
    c = np.random.default_rng(1).normal(size=(len(cells), 4, 4, 4))
    v = np.vander(2 * UNIT - 1, 4, increasing=True)
    density = np.einsum("nabc,ia,jb,kc->nijk", c, v, v, v)
    density[5] = 0
    return cells, nodes, h, origin, density


#: Points in grid coordinates, and one box whose closure holds them (-1: outside).
POINTS = np.array(
    [
        [1.0, 1.0, 1.0],  # corner of eight boxes
        [2.0, 1.0, 1.3],  # edge
        [2.0, 0.2, 0.7],  # face
        [1.5, 1.5, 2.0],  # middle of a face
        [1.0, 1.0, 1.0 + 1e-13],  # next to a corner
        [3.999999, 1.2, 2.2],  # next to a face
        [2.31, 1.77, 2.93],  # inside of a box
        [0.0, 0.0, 0.0],  # corner of the mesh
        [7.0, 3.0, 4.0],
        [7.5, 1.0, 1.0],  # outside of the mesh
        [20.0, 1.0, 1.0],
    ]
)


@needs_extended_precision
def test_points_of_every_kind_against_brute_force(patchwork):
    cells, nodes, h, origin, density = patchwork
    x = np.concatenate([origin + h * POINTS, nodes[5000:5002]])
    u = potential_at_points(nodes, density.ravel(), x, kernel=LaplaceKernel(3))
    reference = [brute_force_potential(cells, density, h, origin, y) for y in x]
    scale = np.abs(reference).max()
    assert np.abs(u - reference).max() < 1e-13 * scale

    # the box polynomial of u is not good at these points, also with exact nodes
    some = [0, 6]
    lattice = np.floor(POINTS[some]).astype(int)
    box = np.array([np.flatnonzero((cells == c).all(1))[0] for c in lattice])
    at_nodes = nodes.reshape(-1, 512, 3)[box].reshape(-1, 3)
    values = np.zeros_like(density)
    values[box] = potential_at_points(nodes, density.ravel(), at_nodes).reshape(
        -1, 8, 8, 8
    )
    plain = interpolate(cells, values, POINTS[some], box)
    assert np.abs(plain - np.array(reference)[some]).min() > 1e-6 * scale


@needs_extended_precision
def test_boxes_beyond_the_neighbours_are_integrated_accurately(patchwork):
    # random nodal values hold all degrees that a box polynomial can have
    cells, nodes, h, origin, _ = patchwork
    density = np.random.default_rng(2).normal(size=(len(cells), 8, 8, 8))
    x = origin + h * np.array([[1.0, 1.0, 1.0], [3.0, 1.5, 0.99], [5.2, 2.0, 3.0]])
    u = potential_at_points(nodes, density.ravel(), x)
    reference = [brute_force_potential(cells, density, h, origin, y) for y in x]
    assert np.abs(u - reference).max() < 2e-11 * np.abs(reference).max()


def test_order_of_nodes_and_threads_do_not_matter(patchwork):
    _, nodes, h, origin, density = patchwork
    x = origin + h * POINTS
    expected = potential_at_points(nodes, density.ravel(), x)
    order = np.random.default_rng(3).permutation(512)
    got = potential_at_points(
        nodes.reshape(-1, 512, 3)[:, order].reshape(-1, 3),
        density.reshape(-1, 512)[:, order].ravel(),
        x[::-1],
        workers=2,
    )
    np.testing.assert_allclose(got[::-1], expected, rtol=0, atol=1e-15)
    assert potential_at_points(nodes, density.ravel(), x[:0]).shape == (0,)
    assert (potential_at_points(nodes, 0 * density.ravel(), x) == 0).all()


def test_one_box_and_boxes_far_apart():
    # the constant density one on a unit cube has a closed form at the centre
    centre = np.array([[0.5, 0.5, 0.5]])
    s = math.sqrt(3)
    exact = (3 * math.log((s + 1) / (s - 1)) - math.pi / 2) / (4 * math.pi)
    u = potential_at_points(BOX_NODES, np.ones(512), centre)
    np.testing.assert_allclose(u, exact, rtol=1e-13)

    # a second box so far away that a map of the whole grid would not fit
    shift = np.array([1e6, 1e6, 1e6])
    nodes = np.concatenate([BOX_NODES, BOX_NODES + shift])
    u = potential_at_points(nodes, np.ones(1024), centre)
    far = 1 / (4 * math.pi * np.linalg.norm(shift))
    np.testing.assert_allclose(u, exact + far, rtol=1e-12)


def test_a_box_far_away_does_not_spoil_the_sum_over_another():
    # both boxes are beyond the rings of the point and use their nodes
    distance = 1e6
    x = np.array([[-4.0, 0.5, 0.5]])
    alone = potential_at_points(BOX_NODES, np.ones(512), x)
    np.testing.assert_allclose(alone, 1 / (4 * math.pi * 4.5), rtol=1e-3)
    nodes = np.concatenate([BOX_NODES, BOX_NODES + distance])
    both = potential_at_points(nodes, np.ones(1024), x)
    far = 1 / (4 * math.pi * np.linalg.norm(distance + 0.5 - x))
    np.testing.assert_allclose(both, alone + far, rtol=1e-12)


@pytest.mark.parametrize("place", [[1e20, 1e20, 1e20], [0.5, -1e25, 0.5]])
def test_a_point_whose_cell_does_not_fit_an_integer(place):
    x = np.array([[0.5, 0.5, 0.5], place])
    u = potential_at_points(BOX_NODES, np.ones(512), x)
    np.testing.assert_allclose(
        u[1], 1 / (4 * math.pi * np.linalg.norm(place)), rtol=1e-12
    )
    alone = potential_at_points(BOX_NODES, np.ones(512), x[:1])
    np.testing.assert_allclose(u[:1], alone, rtol=1e-13)


def test_a_far_point_does_not_change_the_others(patchwork):
    _, nodes, h, origin, density = patchwork
    near = origin + h * np.array([[0.2, 0.2, 0.2]])
    far = np.array([[0.2, h * 4294967293.0, h * 4294967293.0]])
    alone = potential_at_points(nodes, density.ravel(), near)
    both = potential_at_points(nodes, density.ravel(), np.concatenate([near, far]))
    np.testing.assert_allclose(both[:1], alone, rtol=1e-12)


def test_what_is_refused(patchwork):
    _, nodes, _, _, density = patchwork
    f, x = density.ravel(), np.zeros((2, 3))
    for kernel in (LaplaceKernel(2), HelmholtzKernel(3), "Laplace"):
        with pytest.raises(NotImplementedError, match="3D Laplace"):
            potential_at_points(nodes, f, x, kernel=kernel)
    with pytest.raises(ValueError, match="order 8"):
        potential_at_points(nodes[:, :2], f, x)
    two_sizes = nodes.copy()
    two_sizes[:512] = nodes[0] + 0.5 * (nodes[:512] - nodes[0])
    with pytest.raises(NotImplementedError, match="adaptive"):
        potential_at_points(two_sizes, f, x)
    with pytest.raises(ValueError, match="density must have shape"):
        potential_at_points(nodes, f[1:], x)
    with pytest.raises(TypeError, match="real"):
        potential_at_points(nodes, f + 0j, x)
    with pytest.raises(ValueError, match="points must have shape"):
        potential_at_points(nodes, f, x[:, :2])
    with pytest.raises(ValueError, match="finite"):
        potential_at_points(nodes, f, x + np.nan)


@pytest.mark.slow
def test_order_with_a_gaussian(longrun):
    """A density with a known potential, at two mesh sizes."""
    width, centre = 0.14, np.array([0.03, -0.02, 0.01])
    rng = np.random.default_rng(4)
    points = rng.uniform(-0.4, 0.4, (60, 3))
    for i in range(45):  # faces, edges and corners of the coarse mesh
        axes = rng.permutation(3)[: i // 15 + 1]
        points[i, axes] = np.round(4 * points[i, axes]) / 4
    r = np.linalg.norm(points - centre, axis=1)
    exact = [math.erf(a / (math.sqrt(2) * width)) / (4 * math.pi * a) for a in r]

    errors = []
    for n in (8, 16):
        _, nodes = grid((n, n, n), 2 / n, np.full(3, -1.0))
        r2 = ((nodes - centre) ** 2).sum(1)
        density = np.exp(-r2 / (2 * width**2)) / (2 * math.pi * width**2) ** 1.5
        density[r2 > 0.98] = 0.0
        u = potential_at_points(nodes, density, points)
        errors.append(np.abs(u - exact).max() / np.max(exact))
    print("gaussian:", errors)
    assert errors[1] < 1e-8
    assert math.log2(errors[0] / errors[1]) > 7
