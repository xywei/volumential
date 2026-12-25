# SPDX-License-Identifier: MIT
"""Extension of a source from a curved 3D body to a uniform box mesh."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from volumential.extensions import (
    BoxFlag,
    CurvedBody,
    SourceExtension3D,
    SourceExtensionError,
    SourceExtensionWarning,
    source_extension_3d as module,
)
from volumential.mesh.lagrange import evaluate_lagrange_basis_1d_all
from volumential.tables.identity import identity_cardinal_rows


UNIT = (leggauss(8)[0] + 1) / 2
BOX_NODES = np.stack(np.meshgrid(UNIT, UNIT, UNIT, indexing="ij"), -1).reshape(-1, 3)
SHIFT = np.array([0.013, -0.021, 0.034])
#: Two small regions. They make a set-up cheap, and some boxes are then flagged.
FEW_REGIONS = [((1.5, 1.5, 1.5), 9), ((2.0, 2.0, 2.0), 9)]


class Grid:
    """``n**3`` boxes on ``[-1, 1]^3``."""

    def __init__(self, n: int) -> None:
        self.n, self.h = n, 2 / n
        self.cell = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing="ij"), -1)
        self.cell = self.cell.reshape(-1, 3)
        self.lower = -1 + self.h * self.cell
        self.nodes = (self.lower[:, None] + self.h * BOX_NODES).reshape(-1, 3)

    def box_of(self, x: np.ndarray) -> np.ndarray:
        i = np.floor((x + 1) / self.h).astype(int)
        return (i[:, 0] * self.n + i[:, 1]) * self.n + i[:, 2]

    def interpolate(self, values: np.ndarray, x: np.ndarray) -> np.ndarray:
        box = self.box_of(x)
        t = (x - self.lower[box]) / self.h
        basis = [evaluate_lagrange_basis_1d_all(UNIT, t[:, a]) for a in range(3)]
        by_box = values.reshape(-1, 8, 8, 8)[box]
        return np.einsum("in,jn,kn,nijk->n", *basis, by_box)

    def potential(self, density: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Volume potential at free points: exact near boxes, point sum beyond."""
        by_box = density.reshape(-1, 512)
        used = np.flatnonzero(np.abs(by_box).max(1) > 0)
        w = leggauss(8)[1] * self.h / 2
        weight = np.einsum("i,j,k->ijk", w, w, w).ravel()
        cell = self.cell[used]
        points = self.nodes.reshape(-1, 512, 3)[used]
        out = np.zeros(len(x))
        for i, target in enumerate(x):
            at = np.floor((target + 1) / self.h)
            near = np.abs(cell - at).max(1) <= 1
            r = np.linalg.norm(points[~near] - target, axis=2)
            out[i] = (by_box[used[~near]] * weight / r).sum() / (4 * np.pi)
        cells = np.floor((x + 1) / self.h).astype(int)
        for offset in np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), -1).reshape(-1, 3):
            source = cells + offset
            xi = (x + 1) / self.h - source
            box = (source[:, 0] * self.n + source[:, 1]) * self.n + source[:, 2]
            rows = identity_cardinal_rows(xi, 8)
            out += self.h**2 * np.einsum("ij,ij->i", rows, by_box[box])
        return out


def ball(radius: float):
    return lambda x: np.linalg.norm(x - SHIFT, axis=1) - radius


def torus(ring: float, tube: float):
    def distance(x: np.ndarray) -> np.ndarray:
        y = x - SHIFT
        return np.hypot(np.hypot(y[:, 0], y[:, 1]) - ring, y[:, 2]) - tube

    return distance


def ball_samples(radius: float, n: int) -> tuple[np.ndarray, np.ndarray]:
    i = np.arange(n) + 0.5
    z, angle = 1 - 2 * i / n, np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z * z)
    normal = np.stack([r * np.cos(angle), r * np.sin(angle), z], 1)
    return SHIFT + radius * normal, normal


def inside_only(distance, nodes: np.ndarray, f) -> np.ndarray:
    """Values inside the body and NaN everywhere else."""
    values = np.full(len(nodes), np.nan)
    inside = distance(nodes) < 0
    values[inside] = f(nodes[inside])
    return values


def quiet_extend(extension: SourceExtension3D, f: np.ndarray):
    """Extend without the warning that the short list of regions causes."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SourceExtensionWarning)
        return extension.extend(f, potential_scale=1.0)


def points_inside(distance, n: int = 60000) -> np.ndarray:
    x = np.random.default_rng(7).uniform(-1, 1, (n, 3))
    return x[distance(x) < 0]


def sphere_mean_defect(grid: Grid, density: np.ndarray, exact, centre, radius):
    """How far ``u - exact`` is from the mean value property."""
    z, w = leggauss(10)
    angle = np.pi * (np.arange(20) + 0.5) / 10
    r = np.sqrt(1 - z * z)[:, None]
    x = np.stack([r * np.cos(angle), r * np.sin(angle), z[:, None] + 0 * angle], -1)
    x = np.concatenate([[centre], centre + radius * x.reshape(-1, 3)])
    difference = grid.potential(density, x) - exact(x)
    return abs(np.repeat(w / 40, 20) @ difference[1:] - difference[0])


@pytest.fixture
def few_regions(monkeypatch):
    monkeypatch.setattr(module, "_REGIONS", FEW_REGIONS)


@pytest.fixture(scope="module")
def small_ball():
    """A ball on 10^3 boxes, with the short list of regions."""
    grid, distance = Grid(10), ball(0.5)
    with pytest.MonkeyPatch.context() as patch, warnings.catch_warnings():
        warnings.simplefilter("ignore", SourceExtensionWarning)
        patch.setattr(module, "_REGIONS", FEW_REGIONS)
        extension = SourceExtension3D(
            grid.nodes, CurvedBody.from_signed_distance(distance)
        )
    return grid, distance, extension


def test_polynomials_are_reproduced_and_outside_values_are_not_read(small_ball):
    grid, distance, extension = small_ball
    nodes = grid.nodes

    def f(x: np.ndarray) -> np.ndarray:
        return (x @ [1.0, 0.3, -0.5] + 0.2) ** 7 + x[:, 0] ** 2 * x[:, 1] ** 5

    values = inside_only(distance, nodes, f)
    assert np.isnan(values).any()
    np.testing.assert_array_equal(extension.needed, distance(nodes) < 0)
    result = quiet_extend(extension, values)

    assert np.isfinite(result.density).all()
    assert not (result.flags & BoxFlag.UNRESOLVED_SOURCE).any()
    by_box = result.density.reshape(-1, 512)
    exact = f(nodes).reshape(-1, 512)
    boxes = np.concatenate([extension.inner_boxes, extension.cut_boxes])
    assert np.abs(by_box - exact)[boxes].max() < 1e-11
    # the layer continues the same polynomial, and everything else is zero
    assert np.abs(by_box - exact)[extension.layer_boxes].max() < 1e-7
    rest = np.setdiff1d(
        np.arange(len(by_box)), np.concatenate([boxes, extension.layer_boxes])
    )
    assert len(rest)
    assert (by_box[rest] == 0).all()

    # other numbers outside give the same bits
    other = values.copy()
    other[~extension.needed] = 1e300
    again = quiet_extend(extension, other)
    np.testing.assert_array_equal(again.density, result.density)


def test_potential_solves_the_poisson_equation_in_the_body(small_ball):
    grid, distance, extension = small_ball
    wave = np.array([1.0, -1.5, 0.8])
    values = inside_only(distance, grid.nodes, lambda x: np.cos(x @ wave))
    density = quiet_extend(extension, values).density

    def exact(x: np.ndarray) -> np.ndarray:
        return np.cos(x @ wave) / (wave @ wave)

    defect = sphere_mean_defect(grid, density, exact, SHIFT, 0.35)
    assert defect < 1e-10
    # the same with the source cut off at the wall is far from a solution
    cut_off = np.where(extension.needed, values, 0.0)
    assert sphere_mean_defect(grid, cut_off, exact, SHIFT, 0.35) > 1e4 * defect


def test_all_neighbours_of_cut_boxes_are_filled(small_ball):
    grid, _, extension = small_ball
    filled = np.zeros((grid.n,) * 3, bool)
    for boxes in (extension.inner_boxes, extension.cut_boxes, extension.layer_boxes):
        filled[tuple(grid.cell[boxes].T)] = True
    offsets = np.stack(np.meshgrid(*[[-1, 0, 1]] * 3), -1).reshape(-1, 1, 3)
    assert filled[tuple((grid.cell[extension.cut_boxes] + offsets).T)].all()


def test_unresolved_source_is_flagged_and_estimate_covers_the_error(small_ball):
    grid, distance, extension = small_ball
    x = points_inside(distance)
    box = grid.box_of(x)
    for wave, flagged in ((3.0, False), (12.0, True)):

        def f(y: np.ndarray, wave: float = wave) -> np.ndarray:
            return np.cos(wave * (y @ [0.6, -0.48, 0.64]) + 0.3)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = extension.extend(inside_only(distance, grid.nodes, f))
        fired = bool((result.flags & BoxFlag.UNRESOLVED_SOURCE).any())
        assert fired == flagged
        assert any("UNRESOLVED_SOURCE" in str(w.message) for w in caught) == flagged
        # potential of a box with this density error, at most
        error = np.abs(grid.interpolate(result.density, x) - f(x))
        worst = np.zeros(grid.n**3)
        np.maximum.at(worst, box, 0.19 * grid.h**2 * error)
        cut = extension.cut_boxes
        assert (worst[cut] <= 3 * result.error_estimate[cut] + 1e-14).all()


def test_order_of_nodes_in_a_box_does_not_matter(small_ball, few_regions):
    grid, distance, extension = small_ball
    f = inside_only(distance, grid.nodes, lambda x: np.sin(3 * x[:, 0] - x[:, 2]))
    expected = quiet_extend(extension, f).density
    order = np.random.default_rng(3).permutation(512)
    nodes = grid.nodes.reshape(-1, 512, 3)[:, order].reshape(-1, 3)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SourceExtensionWarning)
        other = SourceExtension3D(
            nodes, CurvedBody.from_signed_distance(distance), workers=2
        )
    got = quiet_extend(other, f.reshape(-1, 512)[:, order].ravel()).density
    np.testing.assert_allclose(
        got, expected.reshape(-1, 512)[:, order].ravel(), atol=1e-11
    )


def test_samples_give_the_same_body(small_ball, few_regions):
    grid, distance, extension = small_ball
    points, normals = ball_samples(0.5, 12000)

    def f(x: np.ndarray) -> np.ndarray:
        return np.cos(x @ [2.0, 1.0, -1.0])

    body = CurvedBody.from_samples(points, 3 * normals)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SourceExtensionWarning)
        other = SourceExtension3D(
            grid.nodes, body, node_inside=distance(grid.nodes) < 0, workers=2
        )
    np.testing.assert_array_equal(other.needed, extension.needed)
    result = quiet_extend(other, inside_only(distance, grid.nodes, f))
    x = points_inside(distance)
    assert np.abs(grid.interpolate(result.density, x) - f(x)).max() < 1e-9

    # with an inside test the nodes need no help
    body = CurvedBody.from_samples(points, normals, lambda y: distance(y) < 0)
    geometry = module._Geometry(grid.nodes, body, None)
    np.testing.assert_array_equal(geometry.inside.ravel(), extension.needed)
    np.testing.assert_array_equal(geometry.cut, extension.cut_boxes)


def _accuracy(distance, n: int, spheres):
    """Largest density error in the body, worst mean value defect, and trust."""
    grid, wave = Grid(n), np.array([2.0, -2.5, 3.0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SourceExtensionWarning)
        extension = SourceExtension3D(
            grid.nodes, CurvedBody.from_signed_distance(distance), workers=4
        )

    def f(x: np.ndarray) -> np.ndarray:
        return np.cos(x @ wave + 0.3)

    def exact(x: np.ndarray) -> np.ndarray:
        return f(x) / (wave @ wave)

    result = quiet_extend(extension, inside_only(distance, grid.nodes, f))
    x = points_inside(distance)
    error = np.abs(grid.interpolate(result.density, x) - f(x)).max()
    defect = max(
        sphere_mean_defect(grid, result.density, exact, SHIFT + np.array(c), r)
        for c, r in spheres
    )
    return error, defect, result.ok


@pytest.mark.slow
@pytest.mark.parametrize(
    ("distance", "coarse_n", "spheres"),
    [
        (ball(0.7), 10, [((0.0, 0.0, 0.0), 0.5), ((0.25, 0.1, -0.2), 0.3)]),
        (
            torus(0.55, 0.25),
            14,
            [((0.55, 0.0, 0.0), 0.18), ((0.0, -0.55, 0.0), 0.18)],
        ),
    ],
    ids=["ball", "torus"],
)
def test_order_at_two_sizes(longrun, distance, coarse_n, spheres):
    coarse = _accuracy(distance, coarse_n, spheres)
    fine = _accuracy(distance, 2 * coarse_n, spheres)
    print("two sizes:", coarse, fine)
    assert fine[2]
    assert fine[0] < 1e-9
    assert np.log2(coarse[0] / fine[0]) > 7
    assert fine[1] < 1e-10


# {{{ no silent failures


def _flags(grid: Grid, distance):
    """The set-up must warn. Returns it with all flags joined."""
    with pytest.warns(SourceExtensionWarning, match="not trusted"):
        extension = SourceExtension3D(
            grid.nodes, CurvedBody.from_signed_distance(distance)
        )
    return extension, int(np.bitwise_or.reduce(extension.flags))


def test_thin_body_has_no_fit(few_regions):
    grid = Grid(8)
    distance = ball(0.12)  # about half a box
    extension, flags = _flags(grid, distance)
    assert flags & BoxFlag.NO_FIT
    f = inside_only(distance, grid.nodes, lambda x: 1 + 0 * x[:, 0])
    with pytest.raises(SourceExtensionError, match="too thin"):
        extension.extend(f)
    with pytest.warns(SourceExtensionWarning, match="NO_FIT"):
        result = extension.extend(f, strict=False)
    lost = (extension.flags & BoxFlag.NO_FIT) != 0
    assert np.isinf(result.error_estimate[lost]).all()
    assert (result.density.reshape(-1, 512)[lost] == 0).all()
    assert not result.ok


def test_narrow_gap_is_flagged(few_regions):
    grid = Grid(8)
    # the hole of the torus is 0.4 boxes wide
    _, flags = _flags(grid, torus(0.35, 0.30))
    assert flags & BoxFlag.FOLDED_WALL


def test_edge_is_flagged(few_regions):
    grid = Grid(8)

    def lens(x: np.ndarray) -> np.ndarray:
        """Two balls: the wall has an edge where they meet."""
        y, offset = x - SHIFT, np.array([0, 0, 0.35])
        a = np.linalg.norm(y - offset, axis=1) - 0.6
        b = np.linalg.norm(y + offset, axis=1) - 0.6
        return np.maximum(a, b)

    _, flags = _flags(grid, lens)
    assert flags & BoxFlag.FOLDED_WALL


def test_coarse_wall_and_noisy_fit_are_flagged(monkeypatch):
    grid, distance = Grid(8), ball(0.5)
    monkeypatch.setattr(module, "_REGIONS", [((1.5, 1.5, 1.5), 9)])
    _, flags = _flags(grid, distance)
    assert flags & BoxFlag.COARSE_WALL
    assert flags & BoxFlag.NOISY_FIT


# }}}


# {{{ input errors


def test_input_errors(small_ball):
    grid, distance, extension = small_ball
    nodes = grid.nodes
    body = CurvedBody.from_signed_distance(distance)
    with pytest.raises(ValueError, match="order 8"):
        SourceExtension3D(nodes[:-1], body)
    with pytest.raises(ValueError, match="layer_width"):
        SourceExtension3D(nodes, body, layer_width=9.0)
    two_sizes = nodes.copy()
    two_sizes[:512] = -1 + 0.5 * (nodes[:512] + 1)
    with pytest.raises(NotImplementedError, match="adaptive"):
        SourceExtension3D(two_sizes, body)
    with pytest.raises(ValueError, match="out of the mesh"):
        SourceExtension3D(nodes, CurvedBody.from_signed_distance(ball(1.1)))
    with pytest.raises(ValueError, match="does not meet"):
        SourceExtension3D(nodes, CurvedBody.from_signed_distance(ball(-0.5)))
    with pytest.raises(ValueError, match="not a signed distance"):
        SourceExtension3D(
            nodes, CurvedBody.from_signed_distance(lambda x: 2 * distance(x))
        )
    with pytest.raises(ValueError, match="gaps"):
        SourceExtension3D(nodes, CurvedBody.from_samples(*ball_samples(0.5, 60)))
    with pytest.raises(ValueError, match="nonzero normals"):
        CurvedBody.from_samples(np.eye(4, 3), np.zeros((4, 3)))

    good = inside_only(distance, nodes, lambda x: x[:, 0])
    bad = good.copy()
    bad[np.flatnonzero(extension.needed)[5]] = np.nan
    with pytest.raises(ValueError, match="1 nodes inside"):
        extension.extend(bad)
    with pytest.raises(ValueError, match="shape"):
        extension.extend(good[:-1])
    with pytest.raises(TypeError, match="real"):
        extension.extend(good + 0j)


def test_order_other_than_eight_is_refused(small_ball):
    x = (leggauss(4)[0] + 1) / 2
    nodes = np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)
    cells = np.stack(np.meshgrid(*[[0, 1]] * 3, indexing="ij"), -1).reshape(-1, 1, 3)
    body = CurvedBody.from_signed_distance(ball(0.5))
    with pytest.raises(ValueError, match="8\\^3"):
        SourceExtension3D((cells + nodes).reshape(-1, 3) - 1, body)


# }}}
