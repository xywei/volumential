# SPDX-License-Identifier: MIT
"""High-order extension of a source from a smooth curved 3D body to a box mesh.

A volume potential on a box mesh needs a density that is smooth on every box.
A source ``f`` that is known only inside a curved body does not give one: the
wall cuts through boxes. This module fills the cut boxes, and a layer of boxes
around the body, with polynomials that are fitted to the values of ``f`` inside
the body only. The result is an ordinary nodal density on the box mesh. It can
be given to any volume solver of this package.

**The method.** For every cut box, one polynomial of total degree 9 is fitted by
least squares to the nodes inside the body that lie in a region of 1.5 to 3
box widths around the piece of the body in that box. The region is chosen from
the geometry alone, from two numbers:

- the largest error of the fit over a family of test sources (plane waves, real
  exponentials, and waves that belong to a potential with a double zero at the
  wall), and
- the growth of noise in the nodal values, relative to a full box.

The first region that keeps both small is taken. Where degree 9 cannot do it,
regions with degree 11 or 12 follow. The wall is never replaced by a plane.

Extending the source is a known way to use fast box solvers on curved bodies:
M. H. Langston, *An adaptive fast multipole method-based PDE solver in three
dimensions*, thesis, New York University, 2012;
C. L. Epstein, F. Fryklund and S. Jiang, *An accurate and efficient scheme for
function extensions on smooth domains*, arXiv:2206.11318, 2022;
F. Fryklund and L. Greengard, *An FMM accelerated Poisson solver for complicated
geometries in the plane using function extension*, SIAM Journal on
Scientific Computing 45(6), A3001-A3019, 2023. Choosing the
region of a least squares fit by an error bound plus noise follows Y. Lipman,
D. Cohen-Or and D. Levin, *Error bounds and optimal neighborhoods for MLS
approximation*, Symposium on Geometry Processing, 2006.
"""

from __future__ import annotations

import enum
import math
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss, legval, legvander
from scipy import linalg as sla
from scipy.linalg.blas import dtpsv
from scipy.linalg.lapack import dorgqr, dormqr
from scipy.ndimage import label
from scipy.spatial import KDTree


__all__ = [
    "BoxFlag",
    "CurvedBody",
    "ExtendedSource",
    "SourceExtension3D",
    "SourceExtensionError",
    "SourceExtensionWarning",
]


# {{{ constants of the fit rule

#: Nodes per axis of a box. The rule below is calibrated for this order only.
_Q = 8
_NODES_PER_BOX = _Q**3
_X, _W = leggauss(_Q)
_UNIT_NODES = (_X + 1) / 2

#: A region is good enough if no test source has a larger relative error.
_FIT_TOLERANCE = 1e-8
#: Largest growth of noise of an accepted region, in units of a full box.
_MAX_NOISE = 10.0
#: Fewest nodes, and smallest singular value ratio, of a region.
_MIN_NODES = 240
_MIN_SINGULAR_RATIO = 1e-10
#: Refinement passes of the normal-equation form of the fit.
_PASSES = 3
#: Wave number times box width of the family that selects a region ...
_SELECT_KH = 1.0
#: ... and of the two families that a box must pass at the end (waves and
#: exponentials; waves times the square of a function that vanishes at the wall).
_LIMIT_KH = (1.0, 0.8)
#: Smallest cosine between two wall normals of one box.
_MIN_NORMAL_COSINE = 0.3

#: Lattice cells per axis that sample a box, and a box that the wall cuts.
_COARSE, _FINE = 8, 16

#: Potential of the noise of a full box of width one.
_FULL_BOX_NOISE = (
    math.sqrt((3 / (4 * math.pi)) ** (1 / 3) / (4 * math.pi)) * (_W.max() / 2) ** 1.5
)


def _regions() -> list[tuple[tuple[float, float, float], int]]:
    """Side lengths (in box widths, longest along the wall normal) and degrees."""
    low = [(1.5, 1.5, 1.5)]
    low += [(s, 1.5, 1.5) for s in (1.625, 1.75, 2.0, 2.5)]
    low += [(s, s, 1.5) for s in (1.75, 2.0)]
    low += [(s, s, s) for s in (1.75, 2.0, 2.5, 3.0)]
    high = [((2.5, 1.5, 1.5), 11), ((3.0, 1.5, 1.5), 11), ((3.0, 2.0, 2.0), 11)]
    high += [((3.0, 2.5, 2.5), 11), ((2.5, 2.5, 2.5), 11), ((3.0, 3.0, 3.0), 11)]
    high += [((3.5, 2.5, 2.5), 12)]
    return [
        *((sides, 9) for sides in sorted(low, key=lambda s: round(math.prod(s), 9))),
        *sorted(high, key=lambda c: math.prod(c[0]) * math.comb(c[1] + 3, 3)),
    ]


_REGIONS = _regions()
#: Leaves of margin around the mesh, so that no index of a region leaves the map.
_PAD = 4


def _directions(n: int) -> np.ndarray:
    """Fibonacci points on the upper half sphere, shape ``(n, 3)``."""
    i = np.arange(n) + 0.5
    z, angle = i / n, np.pi * (1 + 5**0.5) * i
    r = np.sqrt(1 - z * z)
    return np.stack([r * np.cos(angle), r * np.sin(angle), z], 1)


_DIRECTIONS = _directions(48)


@lru_cache(maxsize=8)
def _modes(degree: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exponents, norms and total degrees of the Legendre products up to *degree*."""
    ijk = np.array(
        [
            (i, j, d - i - j)
            for d in range(degree + 1)
            for i in range(d, -1, -1)
            for j in range(d - i, -1, -1)
        ]
    )
    return ijk, np.sqrt(np.prod(2 * ijk + 1, axis=1)), ijk.sum(1)


def _tensor(x: np.ndarray) -> np.ndarray:
    """Points of the tensor grid ``x * x * x``, last axis fastest."""
    return np.stack(np.meshgrid(x, x, x, indexing="ij"), -1).reshape(-1, 3)


_BOX_NODES = _tensor(_UNIT_NODES)

# }}}


# {{{ public types


class SourceExtensionError(RuntimeError):
    """The source cannot be extended to a usable density."""


class SourceExtensionWarning(RuntimeWarning):
    """The extension was made, but it is not trusted on some boxes."""


class BoxFlag(enum.IntFlag):
    """Why a box is not trusted. A box without a flag has the value 0."""

    #: No region holds enough nodes for a fit, because the body is too thin.
    NO_FIT = 1
    #: Every usable region amplifies noise in the nodal values too much.
    NOISY_FIT = 2
    #: The fit misses its tolerance on test sources that the mesh can resolve.
    COARSE_WALL = 4
    #: The wall turns by more than about 70 degrees in one box (an edge or a
    #: corner), or a second sheet of the wall is closer than half a box (a thin
    #: part of the body or a narrow gap).
    FOLDED_WALL = 8
    #: The given source is not resolved by the nodes of the box or of its fit.
    UNRESOLVED_SOURCE = 16


class CurvedBody:
    """A smooth solid body, given by functions or by samples.

    Use :meth:`from_signed_distance` or :meth:`from_samples`. All points are
    arrays of shape ``(n, 3)``.
    """

    def __init__(
        self,
        *,
        signed_distance: Callable[[np.ndarray], np.ndarray] | None = None,
        inside: Callable[[np.ndarray], np.ndarray] | None = None,
        wall_points: np.ndarray | None = None,
        wall_normals: np.ndarray | None = None,
    ) -> None:
        self._distance = signed_distance
        self._inside = inside
        self._points = wall_points
        self._normals = wall_normals

    @classmethod
    def from_signed_distance(
        cls, function: Callable[[np.ndarray], np.ndarray]
    ) -> CurvedBody:
        """Make a body from its signed distance, negative inside.

        *function* must be the distance to the wall near the wall. Farther away
        its absolute value may be smaller than the distance but not larger.
        """
        return cls(signed_distance=function)

    @classmethod
    def from_samples(
        cls,
        wall_points: np.ndarray,
        wall_normals: np.ndarray,
        inside: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> CurvedBody:
        """Make a body from wall points and outward normals.

        The points must cover the wall with gaps of at most a quarter of a box
        width; a tenth is a good choice. *inside* tells for given points whether
        they lie in the body. Without it, the side is read from the nearest
        wall point and its normal.
        """
        points = np.array(wall_points, dtype=np.float64)
        normals = np.array(wall_normals, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or points.shape != normals.shape:
            raise ValueError("wall_points and wall_normals must have shape (n, 3)")
        length = np.linalg.norm(normals, axis=1)
        if not (np.isfinite(points).all() and np.isfinite(length).all()):
            raise ValueError("wall_points and wall_normals must be finite")
        if len(points) < 4 or (length == 0).any():
            raise ValueError("a body needs wall points with nonzero normals")
        return cls(
            inside=inside, wall_points=points, wall_normals=normals / length[:, None]
        )


@dataclass(frozen=True)
class ExtendedSource:
    """What :meth:`SourceExtension3D.extend` returns."""

    #: Density at every node of the mesh, in the order of the given nodes. It is
    #: ``f`` on boxes inside the body, the fitted polynomials on cut boxes and
    #: on the layer, and zero elsewhere.
    density: np.ndarray
    #: One :class:`BoxFlag` value per box.
    flags: np.ndarray
    #: Per box, an estimate of the largest change of the potential
    #: :math:`\int F(y) / (4 \pi |x - y|) dy` caused by the error of the density
    #: in that box. It is an estimate from the given values and no bound.
    error_estimate: np.ndarray

    @property
    def ok(self) -> bool:
        """Whether no box has a flag."""
        return not self.flags.any()


# }}}


# {{{ the wall


@dataclass(frozen=True)
class _Wall:
    """A cloud of wall points with normals, and the signed depth inside the body."""

    points: np.ndarray
    normals: np.ndarray
    tree: KDTree
    distance: Callable[[np.ndarray], np.ndarray] | None

    def depth(self, x: np.ndarray) -> np.ndarray:
        """Distance to the wall, positive inside.

        For samples it is measured along the normal of the nearest wall point.
        With gaps ``s`` and a wall of curvature ``c`` the error next to the wall
        is of size ``c s**2``.
        """
        if self.distance is not None:
            return -np.asarray(self.distance(x), dtype=np.float64)
        _, i = self.tree.query(x)
        return np.einsum("ij,ij->i", self.points[i] - x, self.normals[i])


def _sample_signed_distance(
    distance: Callable[[np.ndarray], np.ndarray], start: np.ndarray, h: float
) -> tuple[np.ndarray, np.ndarray]:
    """Move the points *start* to the wall. Returns wall points and normals."""

    def gradient(x: np.ndarray) -> np.ndarray:
        step = 1e-3 * h * np.eye(3)
        return np.stack(
            [
                (np.asarray(distance(x + e)) - np.asarray(distance(x - e)))
                / (2e-3 * h)
                for e in step
            ],
            1,
        )

    x = start.copy()
    for _ in range(4):
        g = gradient(x)
        size = np.maximum((g**2).sum(1), 0.25)
        x -= (np.asarray(distance(x)) / size)[:, None] * g
    g = gradient(x)
    length = np.linalg.norm(g, axis=1)
    if len(x) and abs(np.median(length) - 1) > 0.01:
        raise ValueError(
            "the given function is not a signed distance: the length of its "
            f"gradient on the wall is {np.median(length):.3g} instead of 1"
        )
    good = (np.abs(np.asarray(distance(x))) < 1e-6 * h) & (length > 0.5)
    return x[good], g[good] / length[good, None]


# }}}


# {{{ one cut box


@dataclass
class _Piece:
    """The part of the body in one cut box, as far as the fit rule needs it."""

    lower: np.ndarray
    extent: np.ndarray  # (3, 2), ends of the piece per axis
    reaches: np.ndarray  # (3, 2), whether an end is a face of the box
    points: np.ndarray
    weights: np.ndarray
    volume: float
    centroid: np.ndarray
    foot: np.ndarray
    normal: np.ndarray
    shape: np.ndarray  # derivative of the normal along the wall
    folded: bool

    @property
    def l2_factor(self) -> float:
        """Largest potential of a density of L2 norm one on the piece."""
        return math.sqrt(
            (3 * self.volume / (4 * math.pi)) ** (1 / 3) / (4 * math.pi)
        )

    @property
    def sup_factor(self) -> float:
        """Largest potential of a density of maximum one on the piece."""
        return 0.5 * (3 * self.volume / (4 * math.pi)) ** (2 / 3)


@dataclass
class _Fit:
    """A least squares fit, ready to be applied to nodal values."""

    degree: int
    lower: np.ndarray
    upper: np.ndarray
    index: np.ndarray  # tensor grid of node numbers, -1 where a node is not used
    axis_values: list[np.ndarray]  # Legendre values at the node planes of each axis
    triangle: np.ndarray  # packed upper triangle R of the design matrix
    check_points: np.ndarray
    lebesgue: float
    l2_factor: float
    sup_factor: float
    volume: float
    own: np.ndarray  # entries of the grid that lie in the box itself

    def legendre(self, x: np.ndarray, axis: int) -> np.ndarray:
        """Legendre values at the coordinates *x* of one axis."""
        lo, hi = self.lower[axis], self.upper[axis]
        return legvander((2 * x - lo - hi) / (hi - lo), self.degree)

    def basis(self, x: np.ndarray) -> np.ndarray:
        """Orthonormal products at the points *x*, shape ``(n, modes)``."""
        ijk, norm, _ = _modes(self.degree)
        v = [self.legendre(x[:, a], a)[:, ijk[:, a]] for a in range(3)]
        return v[0] * v[1] * v[2] * norm

    def _expand(self, c: np.ndarray, axes: list[np.ndarray]) -> np.ndarray:
        """Values of the polynomial *c* on a tensor grid."""
        ijk, norm, _ = _modes(self.degree)
        t = np.zeros((self.degree + 1,) * 3)
        t[tuple(ijk.T)] = c * norm
        t = np.matmul(axes[1], t @ axes[2].T)
        return (axes[0] @ t.reshape(len(t), -1)).reshape(
            len(axes[0]), len(axes[1]), len(axes[2])
        )

    def _project(self, r: np.ndarray) -> np.ndarray:
        """Transposed design matrix times the grid function *r*."""
        ijk, norm, _ = _modes(self.degree)
        a, b, c = self.axis_values
        t = (a.T @ r.reshape(len(r), -1)).reshape(self.degree + 1, *r.shape[1:])
        t = np.matmul(b.T, t) @ c
        return t[tuple(ijk.T)] * norm

    def solve(self, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit nodal values. Returns coefficients, orthonormal ones, residual."""
        used = self.index >= 0
        data = np.zeros(self.index.shape)
        data[used] = f[self.index[used]]
        n = len(_modes(self.degree)[0])
        c, d, r = np.zeros(n), np.zeros(n), data
        for _ in range(_PASSES):
            y = dtpsv(n, self.triangle, self._project(r), trans=1)
            d += y
            c += dtpsv(n, self.triangle, y)
            r = np.where(used, data - self._expand(c, self.axis_values), 0.0)
        return c, d, r

    def on_box(self, c: np.ndarray, lower: np.ndarray, h: float) -> np.ndarray:
        """Values of the polynomial *c* at the nodes of a box."""
        axes = [self.legendre(lower[a] + h * _UNIT_NODES, a) for a in range(3)]
        return self._expand(c, axes).ravel()


def _box_interpolation(x: np.ndarray) -> list[np.ndarray]:
    """Lagrange values of the box nodes at unit coordinates *x*, per axis."""
    to_modes = np.linalg.inv(legvander(_X, _Q - 1))
    return [legvander(2 * x[:, a] - 1, _Q - 1) @ to_modes for a in range(3)]


class _Geometry:
    """Boxes, their classes, and the nodes inside the body."""

    def __init__(
        self, nodes: np.ndarray, body: CurvedBody, node_inside: np.ndarray | None
    ) -> None:
        nodes = np.asarray(nodes, dtype=np.float64)
        if nodes.ndim != 2 or nodes.shape[1] != 3 or len(nodes) % _NODES_PER_BOX:
            raise ValueError(
                "nodes must have shape (n, 3) with 512 consecutive nodes per box; "
                "only boxes of order 8 are supported"
            )
        by_box = nodes.reshape(-1, _NODES_PER_BOX, 3)
        self.n_boxes = len(by_box)
        if self.n_boxes == 0:
            raise ValueError("the mesh has no boxes")
        lo, hi = by_box.min(1), by_box.max(1)
        sizes = (hi - lo) / _X[-1]
        self.h = h = float(sizes[0, 0])
        if not np.isfinite(sizes).all() or h <= 0:
            raise ValueError("nodes must be finite and boxes must have a size")
        if np.abs(sizes - h).max() > 1e-9 * h:
            raise NotImplementedError(
                "all boxes must be cubes of one size; adaptive meshes are not "
                "supported yet"
            )
        self.lower = 0.5 * (lo + hi) - 0.5 * h
        # position of every node in the tensor order, the same for all boxes
        local = np.abs(
            (by_box[0] - self.lower[0])[:, :, None] / h - _UNIT_NODES
        ).argmin(2)
        rank = (local[:, 0] * _Q + local[:, 1]) * _Q + local[:, 2]
        self.order = np.argsort(rank)
        want = self.lower[:, None] + h * _BOX_NODES
        if (
            len(np.unique(rank)) != _NODES_PER_BOX
            or np.abs(by_box[:, self.order] - want).max() > 1e-9 * h
        ):
            raise ValueError(
                "the nodes of a box must be the 8^3 Gauss-Legendre nodes"
            )

        self.origin = self.lower.min(0)
        self.cell = np.rint((self.lower - self.origin) / h).astype(np.int64)
        if np.abs(self.lower - self.origin - h * self.cell).max() > 1e-8 * h:
            raise ValueError("the boxes do not lie on one uniform grid")
        self.box_at = np.full(self.cell.max(0) + 1 + 2 * _PAD, -1, np.int64)
        self.box_at[tuple((self.cell + _PAD).T)] = np.arange(self.n_boxes)

        self._classify(body, node_inside)

    def boxes_of(self, x: np.ndarray) -> np.ndarray:
        """Number of the box that holds each point, or -1."""
        i = np.floor((x - self.origin) / self.h).astype(np.int64) + _PAD
        ok = ((i >= 0) & (i < self.box_at.shape)).all(1)
        return np.where(ok, self.box_at[tuple(np.where(ok[:, None], i, 0).T)], -1)

    def neighbours(self, boxes: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """Numbers of the boxes at *offsets* from *boxes*, or -1."""
        i = self.cell[boxes][:, None] + offsets[None] + _PAD
        return self.box_at[tuple(np.moveaxis(i, 2, 0))]

    def _classify(self, body: CurvedBody, node_inside: np.ndarray | None) -> None:
        h, reach = self.h, 0.5 * math.sqrt(3) * self.h * (1 + 1e-9)
        centre = self.lower + h / 2
        lattice = _tensor(np.linspace(0, 1, _COARSE + 1))
        if body._distance is not None:
            depth = -np.asarray(body._distance(centre), dtype=np.float64)
            if depth.shape != (self.n_boxes,):
                raise ValueError(
                    "the signed distance must return one value per point"
                )
            start = []
            close = 0.11 * h
            for part in _chunks(np.flatnonzero(np.abs(depth) <= reach)):
                x = (self.lower[part][:, None] + h * lattice).reshape(-1, 3)
                x = x[np.abs(np.asarray(body._distance(x))) <= close]
                start.append(x)
            x = np.concatenate(start) if start else np.zeros((0, 3))
            # neighbouring boxes share the lattice points of their faces
            key = np.rint((x - self.origin) / h * _COARSE).astype(np.int64)
            span = int(key.max(initial=0)) + 1
            key = (key[:, 0] * span + key[:, 1]) * span + key[:, 2]
            x = x[np.unique(key, return_index=True)[1]]
            points, normals = _sample_signed_distance(body._distance, x, h)
        else:
            assert body._points is not None and body._normals is not None
            points, normals = body._points, body._normals
        if len(points) == 0:
            raise ValueError("the wall of the body does not meet the mesh")
        self.wall = wall = _Wall(points, normals, KDTree(points), body._distance)
        gap = 0.0
        if body._distance is None:
            gap = float(wall.tree.query(points, k=2)[0][:, 1].max())
            if gap > 0.25 * h:
                raise ValueError(
                    f"the wall points have gaps of {gap / h:.2g} box widths; "
                    "at most 0.25 are allowed"
                )
            depth = wall.depth(centre)
        if body._distance is None and body._inside is not None:
            self._inside_test = body._inside
        else:
            self._inside_test = lambda x: wall.depth(x) >= 0

        # points of the wall outside of the mesh, up to rounding on its faces
        home = self.boxes_of(points)
        if (home < 0).any():
            raise ValueError("the body reaches out of the mesh")
        has_wall = np.zeros(self.n_boxes, bool)
        has_wall[home] = True

        self.inside = np.repeat(self.contains(centre)[:, None], _NODES_PER_BOX, 1)
        centre_in = self.inside[:, 0].copy()
        cut = has_wall.copy()
        for part in _chunks(np.flatnonzero(np.abs(depth) <= reach + 2 * gap)):
            x = self.lower[part][:, None]
            at_nodes = self.contains(x + h * _BOX_NODES)
            on_lattice = self.contains(x + h * lattice)
            some = at_nodes.any(1) | on_lattice.any(1)
            every = at_nodes.all(1) & on_lattice.all(1)
            self.inside[part] = at_nodes
            cut[part] |= some & ~every
        if node_inside is not None:
            given = np.asarray(node_inside)
            if given.dtype != bool or given.shape != (
                self.n_boxes * _NODES_PER_BOX,
            ):
                raise ValueError("node_inside must be one bool per node")
            given = given.reshape(-1, _NODES_PER_BOX)[:, self.order]
            if (given[~cut] != self.inside[~cut]).any():
                raise ValueError(
                    "node_inside contradicts the body away from its wall"
                )
            self.inside = given.copy()
        self.cut = np.flatnonzero(cut)
        self.inner = np.flatnonzero(~cut & centre_in)
        whole = self.inside[self.inner].all() and not (
            self.inside[~cut & ~centre_in].any()
        )
        if not whole:
            raise SourceExtensionError(
                "the wall points and the inside test of the body disagree"
            )
        faces = np.concatenate([np.eye(3, dtype=int), -np.eye(3, dtype=int)])
        if len(self.inner) and (self.neighbours(self.inner, faces) < 0).any():
            raise ValueError("the body reaches out of the mesh")
        for side, missing in zip(
            faces, self.neighbours(self.cut, faces).T, strict=True
        ):
            on_face = lattice[(lattice @ side) == max(side.sum(), 0)]
            x = self.lower[self.cut[missing < 0]][:, None] + h * on_face
            if self.contains(x).any():
                raise ValueError("the body reaches out of the mesh")
        #: Depth of the deepest box centre, the length scale of the body.
        self.radius = max(float(np.abs(depth[centre_in]).max(initial=0.0)), 0.5 * h)

    def contains(self, x: np.ndarray) -> np.ndarray:
        """Whether points of shape ``(..., 3)`` lie in the body."""
        flat = np.asarray(self._inside_test(x.reshape(-1, 3)))
        if flat.shape != (x.size // 3,):
            raise ValueError("the inside test must return one value per point")
        return flat.astype(bool).reshape(x.shape[:-1])

    # one cut box

    def piece(self, box: int) -> _Piece:
        """Sample the part of the body in *box*."""
        h, lower, wall = self.h, self.lower[box], self.wall
        near = np.array(wall.tree.query_ball_point(lower + h / 2, 1.75 * h), int)
        at = wall.points[near]
        own = ((at >= lower - 1e-12 * h) & (at <= lower + h * (1 + 1e-12))).all(1)

        def sample(lo: np.ndarray, size: np.ndarray, n: int):
            t = np.linspace(0, 1, n + 1)
            w = np.full(n + 1, 1.0 / n)
            w[[0, -1]] /= 2
            x = lo + size * _tensor(t)
            weight = np.einsum("i,j,k->ijk", w, w, w).ravel() * np.prod(size)
            keep = self.contains(x)
            return x[keep], weight[keep]

        x, w = sample(lower, np.full(3, h), _FINE)
        hull = np.concatenate([x, at[own]])
        if len(hull) == 0:
            hull = lower[None] + h / 2
        ends = np.stack([hull.min(0), hull.max(0)], 1)
        reaches = np.stack(
            [ends[:, 0] <= lower + 1e-9 * h, ends[:, 1] >= lower + h * (1 - 1e-9)], 1
        )
        if len(x) < 200:  # a small piece: sample its own hull
            size = np.maximum(ends[:, 1] - ends[:, 0], 1e-6 * h)
            x, w = sample(ends[:, 0], size, _FINE)
        volume = float(w.sum())
        if len(x) < 8:  # a sliver: the wall points stand in for it
            x = hull
            volume = max(volume, 1e-6 * h**3)
            w = np.full(len(x), volume / len(x))
        if len(x) > 800:
            step = -(-len(x) // 800)
            x, w = x[::step], w[::step]
            w = w * (volume / w.sum())
        centroid = w @ x / w.sum()

        _, i = wall.tree.query(centroid[None])
        foot, normal = wall.points[i[0]], wall.normals[i[0]]
        close = np.array(wall.tree.query_ball_point(foot, 0.75 * h), int)
        shape = np.zeros((3, 3))
        same = wall.normals[close] @ normal > 0.5
        if same.sum() > 6:
            offset = wall.points[close[same]] - foot
            turn = wall.normals[close[same]] - normal
            s = np.linalg.lstsq(offset, turn, rcond=1e-2)[0]
            across = np.eye(3) - np.outer(normal, normal)
            shape = across @ (0.5 * (s + s.T)) @ across
        n, y = wall.normals[near[own]], at[own]
        folded = len(n) > 1 and bool(
            (n @ n[:: max(1, len(n) // 50)].T).min() < _MIN_NORMAL_COSINE
        )
        for t in (0.125 * h, 0.25 * h, 0.5 * h):
            folded |= bool(self.contains(y + t * n).any())
            folded |= not self.contains(y - t * n).all()
        return _Piece(
            lower=lower,
            extent=ends,
            reaches=reaches,
            points=x,
            weights=w,
            volume=volume,
            centroid=centroid,
            foot=foot,
            normal=normal,
            shape=shape,
            folded=folded,
        )

    def region(
        self, piece: _Piece, sides: tuple[float, float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        """Ends of a fit region. It starts at the outer end of the piece."""
        length = np.empty(3)
        length[np.argsort(-np.abs(piece.normal), kind="stable")] = sides
        length *= self.h
        lo, hi = np.empty(3), np.empty(3)
        for a in range(3):
            left, right = piece.reaches[a]
            if left == right:
                mid = (
                    piece.lower[a] + self.h / 2
                    if left
                    else 0.5 * piece.extent[a].sum()
                )
                lo[a], hi[a] = mid - length[a] / 2, mid + length[a] / 2
            elif left:
                lo[a], hi[a] = piece.extent[a, 1] - length[a], piece.extent[a, 1]
            else:
                lo[a], hi[a] = piece.extent[a, 0], piece.extent[a, 0] + length[a]
        return lo, hi

    def region_nodes(
        self, box: int, piece: _Piece, lo: np.ndarray, hi: np.ndarray
    ) -> tuple[list[np.ndarray], np.ndarray]:
        """Coordinates per axis, and node numbers (or -1) on their tensor grid.

        Only the connected part of the nodes that touches the piece is used: on
        two sides of a gap a smooth source need not be one polynomial.
        """
        x, cell, local = [], [], []
        for a in range(3):
            first = math.floor((lo[a] - self.origin[a]) / self.h) - 1
            last = math.floor((hi[a] - self.origin[a]) / self.h) + 1
            k = np.arange(
                max(first, -_PAD), min(last, self.box_at.shape[a] - _PAD - 1) + 1
            )
            z = self.origin[a] + self.h * (k[:, None] + _UNIT_NODES)
            use = (z >= lo[a]) & (z <= hi[a])
            x.append(z[use])
            cell.append(np.repeat(k, _Q).reshape(-1, _Q)[use])
            local.append(np.tile(np.arange(_Q), (len(k), 1))[use])
        boxes = self.box_at[np.ix_(*[c + _PAD for c in cell])]
        i, j, k = np.ix_(*local)
        number = boxes * _NODES_PER_BOX + (i * _Q + j) * _Q + k
        used = boxes >= 0
        used[used] = self.inside.reshape(-1)[number[used]]
        parts, n_parts = label(used, np.ones((3, 3, 3)))
        if n_parts > 1:
            count = np.bincount(parts[used & (boxes == box)], minlength=n_parts + 1)[
                1:
            ]
            if count.any():
                keep = 1 + int(count.argmax())
            else:
                grid = np.stack(np.meshgrid(*x, indexing="ij"), -1)
                away = np.where(used, ((grid - piece.centroid) ** 2).sum(-1), np.inf)
                keep = int(parts.ravel()[away.argmin()])
            used &= parts == keep
        number = np.where(used, number, -1)
        for a in range(3):  # drop empty planes
            other = tuple(b for b in range(3) if b != a)
            full = np.flatnonzero(used.any(other))
            if len(full) == 0:
                return x, number[:0]
            keep = slice(full[0], full[-1] + 1)
            x[a] = x[a][keep]
            cut = (slice(None),) * a + (keep,)
            number, used = number[cut], used[cut]
        return x, number


def _chunks(index: np.ndarray, size: int = 1024) -> Iterable[np.ndarray]:
    return (index[i : i + size] for i in range(0, len(index), size))


# }}}


# {{{ the choice of the region


@lru_cache(maxsize=32)
def _double_zero_scale(kl: float) -> float:
    """Smallest maximum over the phase of ``(1 - x^2)^2 cos(kl x + phase)``."""
    x = np.linspace(-1, 1, 801)
    wave = np.cos(kl * x[:, None] + np.arange(16) * np.pi / 16)
    return float(np.abs((1 - x * x)[:, None] ** 2 * wave).max(0).min())


def _test_sources(
    piece: _Piece, x: np.ndarray, k: float, radius: float, directions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Test sources at *x*, each over the largest value of its potential.

    First cosines, sines, growing and decaying exponentials in the directions.
    Then real and imaginary parts of minus the Laplacian of ``p**2 * wave``,
    where ``p`` is a quadratic function that vanishes on the wall near the piece.
    """
    t = k * ((x - piece.centroid) @ directions.T)
    grow = np.exp(t)
    first = k * k * np.concatenate([np.cos(t), np.sin(t), grow, 1 / grow], 1)

    v, n = x - piece.foot, piece.normal
    across, bend = v @ n, v @ piece.shape
    p = -2 / radius * across - np.einsum("ij,ij->i", v, bend) / radius
    p -= across**2 / radius**2
    grad = -2 / radius * (n + bend) - 2 / radius**2 * across[:, None] * n
    lap = -2 / radius * np.trace(piece.shape) - 2 / radius**2
    even = (2 * (grad**2).sum(1) + 2 * p * lap - k * k * p**2)[:, None]
    odd = (4 * k * p)[:, None] * (grad @ directions.T)
    t = k * (v @ directions.T)
    c, s = np.cos(t), np.sin(t)
    second = np.concatenate([s * odd - c * even, -s * even - c * odd], 1)
    return first, second / _double_zero_scale(round(k * radius, 10))


class _Candidate:
    """One region with its orthogonal factorization and its noise."""

    def __init__(
        self,
        geo: _Geometry,
        box: int,
        piece: _Piece,
        sides: tuple[float, float, float],
        degree: int,
        seen: dict[tuple[int, int], np.ndarray],
    ) -> None:
        self.geo, self.piece, self.degree = geo, piece, degree
        self.usable = False
        self._q: np.ndarray | None = None
        self.noise = np.inf
        axes, index = geo.region_nodes(box, piece, *geo.region(piece, sides))
        self.nodes = index[index >= 0]
        used = index >= 0
        n_modes = math.comb(degree + 3, 3)
        if len(self.nodes) < max(_MIN_NODES, n_modes + 20) or min(index.shape) < 2:
            return
        # larger regions often hold the nodes of a smaller one, and no more
        before = seen.get((degree, len(self.nodes)))
        if before is not None and np.array_equal(before, self.nodes):
            return
        seen[degree, len(self.nodes)] = self.nodes
        self.fit = _Fit(
            degree=degree,
            lower=np.array([a[0] for a in axes]),
            upper=np.array([a[-1] for a in axes]),
            index=index,
            axis_values=[],
            triangle=np.zeros(0),
            check_points=piece.points[:: max(1, len(piece.points) // 200)],
            lebesgue=0.0,
            l2_factor=piece.l2_factor,
            sup_factor=piece.sup_factor,
            volume=piece.volume,
            own=index // _NODES_PER_BOX == box,
        )
        self.fit.axis_values = [self.fit.legendre(x, a) for a, x in enumerate(axes)]
        self.x = np.stack(
            [x[i] for x, i in zip(axes, np.nonzero(used), strict=True)], 1
        )
        self.design = self.fit.basis(self.x)
        self._raw, r = sla.qr(self.design, mode="raw", check_finite=False)
        self.r = r[:n_modes]
        s = sla.svdvals(self.r, check_finite=False)
        if not s[-1] > _MIN_SINGULAR_RATIO * s[0]:
            return
        self.usable = True
        self.values = self._orthonormal(piece.points)
        gram = (self.values * piece.weights[:, None]).T @ self.values
        size = math.sqrt(max(float(np.linalg.eigvalsh(gram)[-1]), 0.0))
        self.noise = piece.l2_factor * size / (_FULL_BOX_NOISE * geo.h**2)

    def _orthonormal(self, x: np.ndarray) -> np.ndarray:
        """Values at *x* of the polynomials that are orthonormal on the nodes."""
        return sla.solve_triangular(
            self.r, self.fit.basis(x).T, trans="T", check_finite=False
        ).T

    def errors(
        self, kh: float, directions: np.ndarray = _DIRECTIONS
    ) -> tuple[float, float]:
        """Largest error of the potential for the two groups of test sources."""
        piece, n = self.piece, len(self.x)
        reflectors, tau = self._raw
        few = len(directions) < len(_DIRECTIONS)
        if self._q is None and not few:
            self._q = dorgqr(reflectors, tau, lwork=64 * len(tau))[0]
        out = []
        both = np.concatenate([self.x, piece.points])
        k, m = kh / self.geo.h, len(directions)
        for f in _test_sources(piece, both, k, self.geo.radius, directions):
            if self._q is None:
                g = np.asfortranarray(f[:n])
                g = dormqr("L", "T", reflectors, tau, g, lwork=64 * g.shape[1])[0]
                g = g[: len(tau)]
            else:
                g = self._q.T @ f[:n]
            e = self.values @ g - f[n:]
            out.append(piece.weights @ e**2)
        first = max((out[0][:m] + out[0][m : 2 * m]).max(), out[0][2 * m :].max())
        second = (out[1][:m] + out[1][m:]).max()
        return (
            piece.l2_factor * math.sqrt(first),
            piece.l2_factor * math.sqrt(second),
        )

    def finish(self) -> _Fit:
        """The fit in the form that is kept."""
        fit = self.fit
        n = len(self.r)
        fit.triangle = self.r.T[np.tril_indices(n)]
        row = self._orthonormal(fit.check_points) @ sla.solve_triangular(
            self.r, self.design.T, trans="T", check_finite=False
        )
        fit.lebesgue = float(np.abs(row).sum(1).max())
        return fit


def _choose_fit(
    geo: _Geometry, box: int
) -> tuple[_Fit | None, BoxFlag, float, float]:
    """The first good region of a cut box, its flags, its noise and its error."""
    piece = geo.piece(box)
    flags = BoxFlag.FOLDED_WALL if piece.folded else BoxFlag(0)
    best, best_key = None, (3, 0.0)
    quiet = False
    seen: dict[tuple[int, int], np.ndarray] = {}
    for sides, degree in _REGIONS:
        c = _Candidate(geo, box, piece, sides, degree, seen)
        if not c.usable:
            continue
        accepted = c.noise <= _MAX_NOISE
        if quiet and not accepted:
            continue
        quiet |= accepted
        # a few directions are enough to see that a region is not accepted
        error = max(c.errors(_SELECT_KH, _DIRECTIONS[::6]))
        if accepted and error <= _FIT_TOLERANCE:
            error = max(c.errors(_SELECT_KH))
        if accepted and error <= _FIT_TOLERANCE:
            best, best_key = c, (0, error)
            break
        key = (
            (1, error)
            if accepted
            else (2, max(error / _FIT_TOLERANCE, c.noise / _MAX_NOISE))
        )
        if key < best_key:
            best, best_key = c, key
    if best is None:
        return None, flags | BoxFlag.NO_FIT, np.inf, np.inf
    if best_key[0] == 2:
        flags |= BoxFlag.NOISY_FIT
    error = max(best.errors(_LIMIT_KH[0])[0], best.errors(_LIMIT_KH[1])[1])
    if error > _FIT_TOLERANCE:
        flags |= BoxFlag.COARSE_WALL
    return best.finish(), flags, best.noise, error


# }}}


# {{{ public driver


def _warn(flags: np.ndarray, stacklevel: int) -> None:
    """Tell how many boxes have which flag, if any."""
    counts = {f.name: int(((flags & f.value) != 0).sum()) for f in BoxFlag}
    text = ", ".join(f"{name} on {n}" for name, n in counts.items() if n)
    if text:
        warnings.warn(
            "the extended source is not trusted on "
            f"{int((flags != 0).sum())} boxes ({text})",
            SourceExtensionWarning,
            stacklevel=stacklevel + 1,
        )


class SourceExtension3D:
    """Extend sources from one body to one box mesh.

    The set-up depends on the geometry only. It is the slow part. Afterwards
    :meth:`extend` can be called for many sources.

    Parameters
    ----------
    nodes:
        All nodes of the box mesh, shape ``(n, 3)``, box by box: the
        ``8 * 8 * 8`` Gauss--Legendre nodes of every box, in any order that is the
        same for all boxes. This is what
        :meth:`~volumential.mesh.meshgen.MeshGenBase.get_q_points` returns for a
        :class:`~volumential.mesh.meshgen.MeshGen3D` of order 8. All boxes must
        have one size. The mesh must hold the body, and two more boxes on
        every side are recommended.
    body:
        The :class:`CurvedBody`.
    layer_width:
        Boxes outside of the body that are closer to it than this many box
        widths are filled too. Boxes that touch a cut box are always filled.
        The error of the far field and of the compressed near field of a volume
        solver grows if a neighbour of a cut box is empty.
    node_inside:
        Optional bool per node, for a body that is known only by samples. It
        replaces the inside test at the nodes. It must agree with the body on
        boxes that the wall does not meet.
    workers:
        Threads for the boxes. Limit the threads of the linear algebra library
        to one if this is larger than one.

    Attributes
    ----------
    flags:
        One :class:`BoxFlag` value per box, from the geometry alone.
    needed:
        Bool per node: whether :meth:`extend` reads the source there. Values at
        other nodes are never read and may be NaN.
    inner_boxes, cut_boxes, layer_boxes:
        Numbers of the boxes of each kind.
    noise, wall_error:
        For every entry of ``cut_boxes``, the growth of noise of the fit (1 for a
        full box) and its largest relative error over the test sources. The noise
        is that of the fitted polynomial. The stored density is interpolated from
        its nodal values, which can amplify noise more on tiny pieces.

    A :class:`SourceExtensionWarning` is given if a box is not trusted.
    """

    def __init__(
        self,
        nodes: np.ndarray,
        body: CurvedBody,
        *,
        layer_width: float = 1.75,
        node_inside: np.ndarray | None = None,
        workers: int = 1,
    ) -> None:
        if not 0 <= layer_width <= 3:
            raise ValueError("layer_width must lie between 0 and 3 box widths")
        self._geo = geo = _Geometry(nodes, body, node_inside)
        self._workers = max(1, int(workers))
        self.inner_boxes, self.cut_boxes = geo.inner, geo.cut
        self.box_size = geo.h

        chosen = self._map(lambda box: _choose_fit(geo, int(box)), geo.cut)
        self._fits = [c[0] for c in chosen]
        self.flags = np.zeros(geo.n_boxes, np.int64)
        self.flags[geo.cut] = [int(c[1]) for c in chosen]
        self.noise = np.array([c[2] for c in chosen])
        self.wall_error = np.array([c[3] for c in chosen])

        self._make_layer(layer_width)
        needed = np.zeros((geo.n_boxes, _NODES_PER_BOX), bool)
        active = np.concatenate([geo.inner, geo.cut])
        needed[active[:, None], geo.order] = geo.inside[active]
        self.needed = needed.reshape(-1)
        _warn(self.flags, stacklevel=2)

    def _map(self, work: Callable, items: Iterable) -> list:
        if self._workers == 1:
            return [work(i) for i in items]
        with ThreadPoolExecutor(self._workers) as pool:
            return list(pool.map(work, items))

    def _make_layer(self, width: float) -> None:
        """Outside boxes near the body, and for each the cut box that fills it."""
        geo, h = self._geo, self._geo.h
        has_fit = np.zeros(geo.n_boxes, bool)
        has_fit[geo.cut] = [f is not None for f in self._fits]
        home = geo.boxes_of(geo.wall.points)
        donors = np.flatnonzero(has_fit[home])
        outside = np.ones(geo.n_boxes, bool)
        outside[geo.cut] = outside[geo.inner] = False
        touching = np.zeros(geo.n_boxes, bool)
        around = geo.neighbours(geo.cut, _tensor(np.arange(-1, 2))).ravel()
        touching[around[around >= 0]] = True
        touching &= outside
        if len(donors) == 0:
            self.layer_boxes, self._donor = np.zeros(0, int), np.zeros(0, int)
            return
        points = geo.wall.points[donors]
        tree = KDTree(points)
        reach = 0.5 * math.sqrt(3) * h
        far, _ = tree.query(geo.lower + h / 2)
        candidates = np.flatnonzero(outside & (far <= reach + max(width, 1) * h))
        layer, donor = [], []
        slot = np.full(geo.n_boxes, -1)
        slot[geo.cut] = np.arange(len(geo.cut))
        for box in np.union1d(candidates, np.flatnonzero(touching)):
            lo = geo.lower[box]
            near = tree.query_ball_point(lo + h / 2, far[box] + 2 * reach)
            p = points[near]
            d = np.linalg.norm(np.maximum(np.maximum(lo - p, p - lo - h), 0), axis=1)
            i = int(d.argmin())
            if d[i] < width * h or touching[box]:
                layer.append(box)
                donor.append(slot[home[donors[near[i]]]])
        self.layer_boxes = np.array(layer, dtype=np.int64)
        self._donor = np.array(donor, dtype=np.int64)

    def extend(
        self,
        f: np.ndarray,
        *,
        potential_scale: float | None = None,
        tolerance: float = 1e-8,
        strict: bool = True,
    ) -> ExtendedSource:
        """Extend the nodal values *f* of a source to the boxes around the wall.

        Parameters
        ----------
        f:
            Real values at the nodes, shape ``(n,)``, in the order of ``nodes``.
            Only the entries marked by ``needed`` are read.
        potential_scale:
            Size of the potential that the error is compared with, for example
            the largest value of a solution. By default ``max |f|`` times the
            square of the box width. This is the size for the shortest wave that
            the mesh resolves, so the default is strict for a smooth source.
        tolerance:
            A box gets :attr:`BoxFlag.UNRESOLVED_SOURCE` if its error estimate is
            larger than this times *potential_scale*.
        strict:
            Raise :class:`SourceExtensionError` if a cut box has no fit. With
            ``strict=False`` such a box is filled with zeros, which gives a large
            error, and only a warning is given.
        """
        geo = self._geo
        f = np.asarray(f)
        if f.shape != (geo.n_boxes * _NODES_PER_BOX,):
            raise ValueError(f"f must have shape ({geo.n_boxes * _NODES_PER_BOX},)")
        if np.iscomplexobj(f):
            raise TypeError(
                "f must be real; extend real and imaginary part one by one"
            )
        by_box = f.reshape(-1, _NODES_PER_BOX)
        active = np.concatenate([geo.inner, geo.cut])
        # the values that may be read, and zeros elsewhere
        data = np.zeros((geo.n_boxes, _NODES_PER_BOX))
        rows, cols = np.nonzero(geo.inside[active])
        read = by_box[active[rows], geo.order[cols]].astype(np.float64)
        if not np.isfinite(read).all():
            raise ValueError(
                f"f is not finite at {int((~np.isfinite(read)).sum())} nodes inside "
                "the body"
            )
        data[active[rows], cols] = read
        lost = sum(fit is None for fit in self._fits)
        if lost and strict:
            raise SourceExtensionError(
                f"{lost} cut boxes have no fit because the body is too thin there; "
                "refine the mesh, or pass strict=False to fill them with zeros"
            )
        if potential_scale is None:
            potential_scale = float(np.abs(read).max(initial=0.0)) * geo.h**2
        if not (np.isfinite(potential_scale) and potential_scale >= 0):
            raise ValueError("potential_scale must be finite and not negative")

        flat = data.reshape(-1)
        out = np.zeros_like(data)
        estimate = np.zeros(geo.n_boxes)
        out[geo.inner] = data[geo.inner]
        estimate[geo.inner] = _interpolation_tail(data[geo.inner], geo.h)

        def fill(i: int) -> np.ndarray | None:
            fit, box = self._fits[i], geo.cut[i]
            if fit is None:
                estimate[box] = np.inf
                return None
            c, d, r = fit.solve(flat)
            out[box] = fit.on_box(c, geo.lower[box], geo.h)
            estimate[box] = _fit_estimate(
                fit, c, d, r, out[box], geo.lower[box], geo.h
            )
            return c

        coefficients = self._map(fill, range(len(geo.cut)))
        for box, i in zip(self.layer_boxes, self._donor, strict=True):
            out[box] = self._fits[i].on_box(coefficients[i], geo.lower[box], geo.h)

        flags = self.flags.copy()
        flags[estimate > tolerance * potential_scale] |= int(
            BoxFlag.UNRESOLVED_SOURCE
        )
        density = np.empty_like(out)
        density[:, geo.order] = out
        _warn(flags, stacklevel=2)
        return ExtendedSource(density.reshape(-1), flags, estimate)


def _interpolation_tail(f: np.ndarray, h: float) -> np.ndarray:
    """Error estimate of full boxes: the part of the highest mode of each axis."""
    n = np.arange(_Q)
    to_modes = (np.stack([legval(_X, np.eye(_Q)[i]) for i in n]) * _W).T * (n + 0.5)
    c = f.reshape(-1, _Q, _Q, _Q)
    for axis in (1, 2, 3):
        c = np.moveaxis(np.tensordot(c, to_modes, (axis, 0)), -1, axis)
    i, j, k = np.ix_(n, n, n)
    last = np.maximum(np.maximum(i, j), k) == _Q - 1
    size = h**3 / ((2 * i + 1) * (2 * j + 1) * (2 * k + 1))
    factor = math.sqrt((3 * h**3 / (4 * math.pi)) ** (1 / 3) / (4 * math.pi))
    return factor * np.sqrt((c**2 * size * last).sum((1, 2, 3)))


def _fit_estimate(
    fit: _Fit,
    c: np.ndarray,
    d: np.ndarray,
    residual: np.ndarray,
    on_nodes: np.ndarray,
    lower: np.ndarray,
    h: float,
) -> float:
    """Error estimate of a cut box from the fitted values alone.

    It adds the size of the highest degrees of the fit, its residual, and the
    error of the interpolation of the polynomial at the nodes of the box.
    """
    x = fit.check_points
    _, _, total = _modes(fit.degree)
    basis = fit.basis(x)
    n = len(c)

    def part(degree: int) -> float:
        """Largest value of the part of one degree in the orthonormal basis."""
        y = np.where(total == degree, d, 0.0)
        return float(np.abs(basis @ dtpsv(n, fit.triangle, y)).max())

    largest = float(np.abs(residual).max())
    tail = fit.sup_factor * max(
        part(fit.degree),
        part(fit.degree - 1) / 10,
        math.sqrt(fit.lebesgue) * largest,
    )
    lagrange = _box_interpolation((x - lower) / h)
    interpolated = np.einsum(
        "qi,qj,qk,ijk->q",
        *lagrange,
        on_nodes.reshape(_Q, _Q, _Q),
        optimize=True,
    )
    alias = interpolated - basis @ c
    scale = fit.l2_factor * math.sqrt(fit.volume)
    own = fit.own & (fit.index >= 0)
    near = math.sqrt(float((residual[own] ** 2).mean())) if own.any() else 0.0
    return max(tail + scale * math.sqrt(float((alias**2).mean())), scale * near)


# }}}
