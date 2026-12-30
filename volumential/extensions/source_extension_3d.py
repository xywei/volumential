# SPDX-License-Identifier: MIT
"""High-order extension of a source from a smooth curved 3D body to a box mesh."""

from __future__ import annotations

import enum
import math
import warnings
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import legval, legvander
from scipy import linalg as sla
from scipy.linalg.blas import dtpsv
from scipy.linalg.lapack import dorgqr, dormqr
from scipy.ndimage import label
from scipy.spatial import KDTree

from volumential.fmm._cutcell_core.basis import (
    _FIT_TOLERANCE,
    _FULL_LEAF_NOISE_UNIT as _FULL_BOX_NOISE,
    _MAX_NOISE_GAIN as _MAX_NOISE,
    _MIN_FIT_NODES as _MIN_NODES,
    _MIN_SINGULAR_RATIO,
    _TEST_DIRECTIONS as _DIRECTIONS,
    _basis_exponents as _modes,
    _candidate_box_bounds_core,
    _eval_poly_on_leaf_nodes,
    _eval_test_family,
    _leaf_lagrange_1d,
    _pack_upper_tri,
    candidate_box_schedule as _regions,
    eval_legendre_product_basis,
)
from volumential.mesh._uniform_boxes import (
    BOX_NODES as _BOX_NODES,
    NODES_PER_BOX as _NODES_PER_BOX,
    PAD as _PAD,
    UNIT_NODES as _UNIT_NODES,
    Q as _Q,
    UniformBoxes,
    W as _W,
    X as _X,
    tensor_points as _tensor,
)


__all__ = [
    "BoxFlag",
    "CurvedBody",
    "ExtendedSource",
    "SourceExtension3D",
    "SourceExtensionError",
    "SourceExtensionWarning",
]

_PASSES = 3
_SELECT_KH = 1.0
_LIMIT_KH = (1.0, 0.8)
_MIN_NORMAL_COSINE = 0.3
_COARSE, _FINE = 8, 16
_REGIONS = _regions()


class SourceExtensionError(RuntimeError):
    """The source cannot be extended to a usable density."""


class SourceExtensionWarning(RuntimeWarning):
    """The extension was made, but it is not trusted on some boxes."""


class BoxFlag(enum.IntFlag):
    """Why a box is not trusted. A box without a flag has the value 0."""

    NO_FIT = 1
    NOISY_FIT = 2
    COARSE_BOUNDARY = 4
    FOLDED_BOUNDARY = 8
    UNRESOLVED_SOURCE = 16


class CurvedBody:
    """A smooth solid body given by signed distance or boundary samples."""

    def __init__(
        self, *, signed_distance: Callable[[np.ndarray], np.ndarray] | None = None,
        inside: Callable[[np.ndarray], np.ndarray] | None = None,
        boundary_points: np.ndarray | None = None,
        boundary_normals: np.ndarray | None = None,
    ) -> None:
        self._distance, self._inside = signed_distance, inside
        self._points, self._normals = boundary_points, boundary_normals

    @classmethod
    def from_signed_distance(
        cls, function: Callable[[np.ndarray], np.ndarray]
    ) -> CurvedBody:
        """Make a body from its signed distance, negative inside."""
        return cls(signed_distance=function)

    @classmethod
    def from_samples(
        cls, boundary_points: np.ndarray, boundary_normals: np.ndarray,
        inside: Callable[[np.ndarray], np.ndarray] | None = None,
    ) -> CurvedBody:
        """Make a body from boundary points and outward normals."""
        pts = np.array(boundary_points, dtype=np.float64)
        nrm = np.array(boundary_normals, dtype=np.float64)
        if pts.ndim != 2 or pts.shape[1] != 3 or pts.shape != nrm.shape:
            raise ValueError(
                "boundary_points and boundary_normals "
                "must have shape (n, 3)"
            )
        ln = np.linalg.norm(nrm, axis=1)
        if not (np.isfinite(pts).all() and np.isfinite(ln).all()):
            raise ValueError("boundary_points and boundary_normals must be finite")
        if len(pts) < 4 or (ln == 0).any():
            raise ValueError("a body needs boundary points with nonzero normals")
        return cls(
            inside=inside, boundary_points=pts, boundary_normals=nrm / ln[:, None]
        )


@dataclass(frozen=True)
class ExtendedSource:
    """Result returned by :meth:`SourceExtension3D.extend`."""

    density: np.ndarray
    flags: np.ndarray
    error_estimate: np.ndarray

    @property
    def ok(self) -> bool:
        """Whether no box has a flag."""
        return not self.flags.any()


@dataclass(frozen=True)
class _Boundary:
    points: np.ndarray
    normals: np.ndarray
    tree: KDTree
    distance: Callable[[np.ndarray], np.ndarray] | None

    def depth(self, x: np.ndarray) -> np.ndarray:
        if self.distance is not None:
            return -np.asarray(self.distance(x), dtype=np.float64)
        _, i = self.tree.query(x)
        return np.einsum("ij,ij->i", self.points[i] - x, self.normals[i])


def _sample_signed_distance(
    distance: Callable[[np.ndarray], np.ndarray], start: np.ndarray, h: float
) -> tuple[np.ndarray, np.ndarray]:
    step = 1e-3 * h * np.eye(3)

    def _grad(x: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                (np.asarray(distance(x + e)) - np.asarray(distance(x - e)))
                / (2e-3 * h) for e in step
            ],
            1
        )

    x = start.copy()
    for _ in range(4):
        g = _grad(x)
        x -= (np.asarray(distance(x)) / np.maximum((g**2).sum(1), 0.25))[:, None] * g
    g = _grad(x)
    ln = np.linalg.norm(g, axis=1)
    if len(x) and abs(np.median(ln) - 1) > 0.01:
        raise ValueError(
            f"the given function is not a signed "
            f"distance: gradient length is {np.median(ln):.3g} "
            f"instead of 1"
        )
    good = (np.abs(np.asarray(distance(x))) < 1e-6 * h) & (ln > 0.5)
    return x[good], g[good] / ln[good, None]


@dataclass
class _Piece:
    lower: np.ndarray
    extent: np.ndarray
    reaches: np.ndarray
    points: np.ndarray
    weights: np.ndarray
    volume: float
    centroid: np.ndarray
    foot: np.ndarray
    normal: np.ndarray
    shape: np.ndarray
    folded: bool

    @property
    def l2_factor(self) -> float:
        return math.sqrt(
            (3 * self.volume / (4 * math.pi)) ** (1 / 3) / (4 * math.pi)
        )

    @property
    def sup_factor(self) -> float:
        return 0.5 * (3 * self.volume / (4 * math.pi)) ** (2 / 3)


@dataclass
class _Fit:
    degree: int
    lower: np.ndarray
    upper: np.ndarray
    index: np.ndarray
    axis_values: list[np.ndarray]
    triangle: np.ndarray
    check_points: np.ndarray
    lebesgue: float
    l2_factor: float
    sup_factor: float
    volume: float
    own: np.ndarray

    def legendre(self, x: np.ndarray, axis: int) -> np.ndarray:
        lo, hi = self.lower[axis], self.upper[axis]
        return legvander((2 * x - lo - hi) / (hi - lo), self.degree)

    def basis(self, x: np.ndarray) -> np.ndarray:
        return eval_legendre_product_basis(x, self.lower, self.upper, self.degree)

    def _expand(self, c: np.ndarray, axes: list[np.ndarray]) -> np.ndarray:
        ijk, norm, _ = _modes(self.degree)
        t = np.zeros((self.degree + 1,) * 3)
        t[tuple(ijk.T)] = c * norm
        t = np.matmul(axes[1], t @ axes[2].T)
        return (axes[0] @ t.reshape(len(t), -1)).reshape(
            len(axes[0]), len(axes[1]), len(axes[2])
        )

    def _project(self, r: np.ndarray) -> np.ndarray:
        ijk, norm, _ = _modes(self.degree)
        a, b, c = self.axis_values
        t = (a.T @ r.reshape(len(r), -1)).reshape(self.degree + 1, *r.shape[1:])
        return (np.matmul(b.T, t) @ c)[tuple(ijk.T)] * norm

    def solve(self, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        return _eval_poly_on_leaf_nodes(
            c, self.degree, self.lower, self.upper, lower, h
        )


def _chunks(index: np.ndarray, size: int = 1024) -> Iterable[np.ndarray]:
    return (index[i : i + size] for i in range(0, len(index), size))


class _Geometry(UniformBoxes):
    def __init__(
        self, nodes: np.ndarray, body: CurvedBody, node_inside: np.ndarray | None
    ) -> None:
        super().__init__(nodes)
        self._classify(body, node_inside)

    def _classify(self, body: CurvedBody, node_inside: np.ndarray | None) -> None:
        h, reach = self.h, 0.5 * math.sqrt(3) * self.h * (1 + 1e-9)
        centre, lattice = self.lower + h / 2, _tensor(np.linspace(0, 1, _COARSE + 1))
        if body._distance is not None:
            depth = -np.asarray(body._distance(centre), dtype=np.float64)
            if depth.shape != (self.n_boxes,):
                raise ValueError(
                    "the signed distance must return one "
                    "value per point"
                )
            start = [
                x[np.abs(np.asarray(body._distance(x))) <= 0.11 * h]
                for part in _chunks(np.flatnonzero(np.abs(depth) <= reach))
                for x in ((self.lower[part][:, None] + h * lattice).reshape(-1, 3),)
            ]
            x = np.concatenate(start) if start else np.zeros((0, 3))
            key = np.rint((x - self.origin) / h * _COARSE).astype(np.int64)
            span = int(key.max(initial=0)) + 1
            x = x[np.unique(
                (key[:, 0] * span + key[:, 1]) * span + key[:, 2], return_index=True
            )[1]]
            points, normals = _sample_signed_distance(body._distance, x, h)
        else:
            assert body._points is not None and body._normals is not None
            points, normals = body._points, body._normals
        if len(points) == 0:
            raise ValueError("the boundary of the body does not meet the mesh")
        self.boundary = bdy = _Boundary(
            points, normals, KDTree(points), body._distance
        )
        gap = 0.0
        if body._distance is None:
            gap = float(bdy.tree.query(points, k=2)[0][:, 1].max())
            if gap > 0.25 * h:
                raise ValueError(
                    f"the boundary points have gaps of {gap / h:.2g} "
                    f"box widths; at most 0.25 are allowed"
                )
            depth = bdy.depth(centre)
        self._inside_test = (
            body._inside if (
                body._distance is None and body._inside is not None
            ) else (lambda x: bdy.depth(x) >= 0)
        )
        home = self.boxes_of(points)
        if (home < 0).any():
            raise ValueError("the body reaches out of the mesh")
        has_b = np.zeros(self.n_boxes, bool)
        has_b[home] = True
        self.inside = np.repeat(self.contains(centre)[:, None], _NODES_PER_BOX, 1)
        centre_in, cut = self.inside[:, 0].copy(), has_b.copy()
        for part in _chunks(np.flatnonzero(np.abs(depth) <= reach + 2 * gap)):
            x = self.lower[part][:, None]
            an, ol = (
                self.contains(x + h * _BOX_NODES), self.contains(x + h * lattice)
            )
            self.inside[part] = an
            cut[part] |= (an.any(1) | ol.any(1)) & ~(an.all(1) & ol.all(1))
        if node_inside is not None:
            gv = np.asarray(node_inside)
            if gv.dtype != bool or gv.shape != (self.n_boxes * _NODES_PER_BOX,):
                raise ValueError("node_inside must be one bool per node")
            gv = gv.reshape(-1, _NODES_PER_BOX)[:, self.order]
            if (gv[~cut] != self.inside[~cut]).any():
                raise ValueError(
                    "node_inside contradicts the body away "
                    "from its boundary"
                )
            self.inside = gv.copy()
        self.cut, self.inner = np.flatnonzero(cut), np.flatnonzero(~cut & centre_in)
        if not (
            self.inside[self.inner].all()
            and not self.inside[~cut & ~centre_in].any()
        ):
            raise SourceExtensionError(
                "the boundary points and the inside "
                "test of the body disagree"
            )
        faces = np.concatenate([np.eye(3, dtype=int), -np.eye(3, dtype=int)])
        if len(self.inner) and (self.neighbours(self.inner, faces) < 0).any():
            raise ValueError("the body reaches out of the mesh")
        for side, missing in zip(
            faces, self.neighbours(self.cut, faces).T, strict=True
        ):
            if self.contains(
                self.lower[self.cut[missing < 0]][:, None] + h
                * lattice[(lattice @ side) == max(side.sum(), 0)]
            ).any():
                raise ValueError("the body reaches out of the mesh")
        self.radius = max(float(np.abs(depth[centre_in]).max(initial=0.0)), 0.5 * h)

    def contains(self, x: np.ndarray) -> np.ndarray:
        flat = np.asarray(self._inside_test(x.reshape(-1, 3)))
        if flat.shape != (x.size // 3,):
            raise ValueError("the inside test must return one value per point")
        return flat.astype(bool).reshape(x.shape[:-1])

    def piece(self, box: int) -> _Piece:
        h, lo, bdy = self.h, self.lower[box], self.boundary
        near = np.array(bdy.tree.query_ball_point(lo + h / 2, 1.75 * h), int)
        at = bdy.points[near]
        own = ((at >= lo - 1e-12 * h) & (at <= lo + h * (1 + 1e-12))).all(1)

        def _samp(
            lo_s: np.ndarray, sz: np.ndarray, n: int
        ) -> tuple[np.ndarray, np.ndarray]:
            w = np.full(n + 1, 1.0 / n)
            w[[0, -1]] /= 2
            x = lo_s + sz * _tensor(np.linspace(0, 1, n + 1))
            wt = np.einsum("i,j,k->ijk", w, w, w).ravel() * np.prod(sz)
            keep = self.contains(x)
            return x[keep], wt[keep]

        x, w = _samp(lo, np.full(3, h), _FINE)
        hull = np.concatenate([x, at[own]])
        if len(hull) == 0:
            hull = lo[None] + h / 2
        ends = np.stack([hull.min(0), hull.max(0)], 1)
        reaches = np.stack(
            [ends[:, 0] <= lo + 1e-9 * h, ends[:, 1] >= lo + h * (1 - 1e-9)], 1
        )
        if len(x) < 200:
            x, w = _samp(
                ends[:, 0], np.maximum(ends[:, 1] - ends[:, 0], 1e-6 * h), _FINE
            )
        vol = float(w.sum())
        if len(x) < 8:
            x, vol = hull, max(vol, 1e-6 * h**3)
            w = np.full(len(x), vol / len(x))
        if len(x) > 800:
            st = -(-len(x) // 800)
            x, w = x[::st], w[::st]
            w = w * (vol / w.sum())
        ctr = w @ x / w.sum()
        _, i = bdy.tree.query(ctr[None])
        foot, normal = bdy.points[i[0]], bdy.normals[i[0]]
        close = np.array(bdy.tree.query_ball_point(foot, 0.75 * h), int)
        shape = np.zeros((3, 3))
        if (same := bdy.normals[close] @ normal > 0.5).sum() > 6:
            s = np.linalg.lstsq(
                bdy.points[close[same]] - foot, bdy.normals[close[same]] - normal,
                rcond=1e-2
            )[0]
            ac = np.eye(3) - np.outer(normal, normal)
            shape = ac @ (0.5 * (s + s.T)) @ ac
        n, y = bdy.normals[near[own]], at[own]
        folded = len(n) > 1 and bool((n @ n[:: max(
            1, len(n) // 50
        )].T).min() < _MIN_NORMAL_COSINE)
        for t in (0.125 * h, 0.25 * h, 0.5 * h):
            folded |= bool(
                self.contains(y + t * n).any()
            ) or not self.contains(y - t * n).all()
        return _Piece(lo, ends, reaches, x, w, vol, ctr, foot, normal, shape, folded)

    def region(
        self, piece: _Piece, sides: tuple[float, float, float]
    ) -> tuple[np.ndarray, np.ndarray]:
        return _candidate_box_bounds_core(
            piece.normal, piece.reaches, piece.extent, piece.lower, self.h, sides
        )

    def region_nodes(
        self, box: int, piece: _Piece, lo: np.ndarray, hi: np.ndarray
    ) -> tuple[list[np.ndarray], np.ndarray]:
        x, cell, local = [], [], []
        for a in range(3):
            c0 = max(math.floor((lo[a] - self.origin[a]) / self.h) - 1, -_PAD)
            c1 = min(
                math.floor((hi[a] - self.origin[a]) / self.h) + 1,
                self.box_at.shape[a] - _PAD - 1
            )
            k = np.arange(c0, c1 + 1)
            z = self.origin[a] + self.h * (k[:, None] + _UNIT_NODES)
            use = (z >= lo[a]) & (z <= hi[a])
            x.append(z[use])
            cell.append(np.repeat(k, _Q).reshape(-1, _Q)[use])
            local.append(np.tile(np.arange(_Q), (len(k), 1))[use])
        boxes = self.box_at[np.ix_(*[c + _PAD for c in cell])]
        i, j, k = np.ix_(*local)
        num = boxes * _NODES_PER_BOX + (i * _Q + j) * _Q + k
        used = boxes >= 0
        used[used] = self.inside.reshape(-1)[num[used]]
        parts, n_parts = label(used, np.ones((3, 3, 3)))
        if n_parts > 1:
            cnt = np.bincount(
                parts[used & (boxes == box)], minlength=n_parts + 1
            )[1:]
            keep = (1 + int(cnt.argmax())) if cnt.any() else int(
                parts.ravel()[np.where(
                    used,
                    ((np.stack(
                        np.meshgrid(*x, indexing="ij"), -1
                    ) - piece.centroid) ** 2).sum(-1),
                    np.inf
                ).argmin()]
            )
            used &= parts == keep
        num = np.where(used, num, -1)
        for a in range(3):
            full = np.flatnonzero(used.any(tuple(b for b in range(3) if b != a)))
            if len(full) == 0:
                return x, num[:0]
            sl = slice(full[0], full[-1] + 1)
            x[a] = x[a][sl]
            cut = (*(slice(None),) * a, sl)
            num, used = num[cut], used[cut]
        return x, num


def _test_sources(
    piece: _Piece, x: np.ndarray, k: float, radius: float, dirs: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    return _eval_test_family(piece, x, k, radius, dirs, center=piece.centroid)


class _Candidate:
    def __init__(
        self, geo: _Geometry, box: int, piece: _Piece,
        sides: tuple[float, float, float], degree: int,
        seen: dict[tuple[int, int], np.ndarray]
    ) -> None:
        self.geo, self.piece, self.degree, self.usable, self._q, self.noise = (
            geo, piece, degree, False, None, np.inf
        )
        axes, idx = geo.region_nodes(box, piece, *geo.region(piece, sides))
        self.nodes, used, nm = idx[idx >= 0], idx >= 0, math.comb(degree + 3, 3)
        if len(self.nodes) < max(_MIN_NODES, nm + 20) or min(idx.shape) < 2:
            return
        if (bef := seen.get((
            degree, len(self.nodes)
        ))) is not None and np.array_equal(bef, self.nodes):
            return
        seen[degree, len(self.nodes)] = self.nodes
        self.fit = _Fit(
            degree, np.array([a[0] for a in axes]), np.array(
                [a[-1] for a in axes]
            ), idx, [],
            np.zeros(0), piece.points[:: max(1, len(piece.points) // 200)], 0.0,
            piece.l2_factor, piece.sup_factor, piece.volume,
            idx // _NODES_PER_BOX == box,
        )
        self.fit.axis_values = [self.fit.legendre(x, a) for a, x in enumerate(axes)]
        self.x = np.stack(
            [x[i] for x, i in zip(axes, np.nonzero(used), strict=True)], 1
        )
        self.design = self.fit.basis(self.x)
        self._raw, r = sla.qr(self.design, mode="raw", check_finite=False)
        self.r = r[:nm]
        s = sla.svdvals(self.r, check_finite=False)
        if not s[-1] > _MIN_SINGULAR_RATIO * s[0]:
            return
        self.usable, self.values = True, self._orthonormal(piece.points)
        gram = (self.values * piece.weights[:, None]).T @ self.values
        self.noise = piece.l2_factor * math.sqrt(max(
            float(np.linalg.eigvalsh(gram)[-1]), 0.0
        )) / (_FULL_BOX_NOISE * geo.h**2)

    def _orthonormal(self, x: np.ndarray) -> np.ndarray:
        return sla.solve_triangular(
            self.r, self.fit.basis(x).T, trans="T", check_finite=False
        ).T

    def errors(
        self, kh: float, dirs: np.ndarray = _DIRECTIONS
    ) -> tuple[float, float]:
        piece, n, (refl, tau) = self.piece, len(self.x), self._raw
        if self._q is None and len(dirs) >= len(_DIRECTIONS):
            self._q = dorgqr(refl, tau, lwork=64 * len(tau))[0]
        out, both, k, m = [], np.concatenate([
            self.x, piece.points
        ]), kh / self.geo.h, len(dirs)
        for f in _test_sources(piece, both, k, self.geo.radius, dirs):
            g = (dormqr(
                "L", "T", refl, tau, np.asfortranarray(f[:n]), lwork=64 * f.shape[1]
            )[0][: len(tau)] if self._q is None else self._q.T @ f[:n])
            out.append(piece.weights @ (self.values @ g - f[n:]) ** 2)
        return (
            piece.l2_factor * math.sqrt(max(
                (out[0][:m] + out[0][m : 2 * m]).max(), out[0][2 * m :].max()
            )),
            piece.l2_factor * math.sqrt((out[1][:m] + out[1][m:]).max()),
        )

    def finish(self) -> _Fit:
        fit = self.fit
        fit.triangle = _pack_upper_tri(self.r)
        row = self._orthonormal(fit.check_points) @ sla.solve_triangular(
            self.r, self.design.T, trans="T", check_finite=False
        )
        fit.lebesgue = float(np.abs(row).sum(1).max())
        return fit


def _choose_fit(geo: _Geometry, box: int) -> tuple[
    _Fit | None, BoxFlag, float, float
]:
    piece = geo.piece(box)
    flags, best, bkey, quiet = (
        BoxFlag.FOLDED_BOUNDARY if piece.folded else BoxFlag(0), None, (3, 0.0),
        False
    )
    seen: dict[tuple[int, int], np.ndarray] = {}
    for sides, degree in _REGIONS:
        c = _Candidate(geo, box, piece, sides, degree, seen)
        if not c.usable or (quiet and c.noise > _MAX_NOISE):
            continue
        acc = c.noise <= _MAX_NOISE
        quiet |= acc
        err = max(c.errors(_SELECT_KH, _DIRECTIONS[::6]))
        if acc and err <= _FIT_TOLERANCE:
            err = max(c.errors(_SELECT_KH))
        if acc and err <= _FIT_TOLERANCE:
            best, bkey = c, (0, err)
            break
        key = (1, err) if acc else (
            2, max(err / _FIT_TOLERANCE, c.noise / _MAX_NOISE)
        )
        if key < bkey:
            best, bkey = c, key
    if best is None:
        return None, flags | BoxFlag.NO_FIT, np.inf, np.inf
    if bkey[0] == 2:
        flags |= BoxFlag.NOISY_FIT
    err = max(best.errors(_LIMIT_KH[0])[0], best.errors(_LIMIT_KH[1])[1])
    if err > _FIT_TOLERANCE:
        flags |= BoxFlag.COARSE_BOUNDARY
    return best.finish(), flags, best.noise, err


def _warn(flags: np.ndarray, stacklevel: int) -> None:
    counts = {f.name: int(((flags & f.value) != 0).sum()) for f in BoxFlag}
    if text := ", ".join(f"{nm} on {n}" for nm, n in counts.items() if n):
        warnings.warn(
            f"the extended source is not trusted on {
                int((flags != 0).sum())
            } boxes ({text})",
            SourceExtensionWarning, stacklevel=stacklevel + 1
        )


class SourceExtension3D:
    """Extend sources from one smooth 3D curved body to one uniform box mesh."""

    def __init__(
        self, nodes: np.ndarray, body: CurvedBody, *, layer_width: float = 1.75,
        node_inside: np.ndarray | None = None, workers: int = 1,
    ) -> None:
        if not 0 <= layer_width <= 3:
            raise ValueError("layer_width must lie between 0 and 3 box widths")
        self._geo = geo = _Geometry(nodes, body, node_inside)
        self._workers = max(1, int(workers))
        self.inner_boxes, self.cut_boxes, self.box_size = geo.inner, geo.cut, geo.h

        chosen = self._map(lambda b: _choose_fit(geo, int(b)), geo.cut)
        self._fits = [c[0] for c in chosen]
        self.flags = np.zeros(geo.n_boxes, np.int64)
        self.flags[geo.cut] = [int(c[1]) for c in chosen]
        self.noise = np.array([c[2] for c in chosen])
        self.boundary_error = np.array([c[3] for c in chosen])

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
        geo, h = self._geo, self._geo.h
        has_fit = np.zeros(geo.n_boxes, bool)
        has_fit[geo.cut] = [f is not None for f in self._fits]
        home = geo.boxes_of(geo.boundary.points)
        donors = np.flatnonzero(has_fit[home])
        outside = np.ones(geo.n_boxes, bool)
        outside[geo.cut] = outside[geo.inner] = False
        touch = np.zeros(geo.n_boxes, bool)
        around = geo.neighbours(geo.cut, _tensor(np.arange(-1, 2))).ravel()
        touch[around[around >= 0]] = True
        touch &= outside
        if len(donors) == 0:
            self.layer_boxes, self._donor = np.zeros(0, int), np.zeros(0, int)
            return
        pts = geo.boundary.points[donors]
        tree, reach = KDTree(pts), 0.5 * math.sqrt(3) * h
        far, _ = tree.query(geo.lower + h / 2)
        cands = np.flatnonzero(outside & (far <= reach + max(width, 1) * h))
        layer, donor, slot = [], [], np.full(geo.n_boxes, -1)
        slot[geo.cut] = np.arange(len(geo.cut))
        for box in np.union1d(cands, np.flatnonzero(touch)):
            lo = geo.lower[box]
            near = tree.query_ball_point(lo + h / 2, far[box] + 2 * reach)
            p = pts[near]
            d = np.linalg.norm(np.maximum(np.maximum(lo - p, p - lo - h), 0), axis=1)
            i = int(d.argmin())
            if d[i] < width * h or touch[box]:
                layer.append(box)
                donor.append(slot[home[donors[near[i]]]])
        self.layer_boxes, self._donor = np.array(
            layer, dtype=np.int64
        ), np.array(donor, dtype=np.int64)

    def extend(
        self, f: np.ndarray, *, potential_scale: float | None = None,
        tolerance: float = 1e-8, strict: bool = True,
    ) -> ExtendedSource:
        """Extend real nodal values *f* to the cut and layer boxes."""
        geo, f = self._geo, np.asarray(f)
        if f.shape != (geo.n_boxes * _NODES_PER_BOX,):
            raise ValueError(f"f must have shape ({geo.n_boxes * _NODES_PER_BOX},)")
        if np.iscomplexobj(f):
            raise TypeError(
                "f must be real; extend real and imaginary "
                "part one by one"
            )
        by_box, active = f.reshape(
            -1, _NODES_PER_BOX
        ), np.concatenate([geo.inner, geo.cut])
        data = np.zeros((geo.n_boxes, _NODES_PER_BOX))
        rows, cols = np.nonzero(geo.inside[active])
        read = by_box[active[rows], geo.order[cols]].astype(np.float64)
        if not np.isfinite(read).all():
            raise ValueError(
                f"f is not finite at {int((~np.isfinite(read)).sum())} "
                f"nodes inside the body"
            )
        data[active[rows], cols] = read
        if (lost := sum(fit is None for fit in self._fits)) and strict:
            raise SourceExtensionError(
                f"{lost} cut boxes have no fit (body may be too thin for the "
                f"mesh); refine the mesh or pass strict=False"
            )
        if potential_scale is None:
            potential_scale = float(np.abs(read).max(initial=0.0)) * geo.h**2
        if not (np.isfinite(potential_scale) and potential_scale >= 0):
            raise ValueError("potential_scale must be finite and not negative")

        flat, out, est = data.reshape(-1), np.zeros_like(data), np.zeros(geo.n_boxes)
        out[geo.inner], est[geo.inner] = data[geo.inner], _interpolation_tail(
            data[geo.inner], geo.h
        )

        def _fill(i: int) -> np.ndarray | None:
            fit, box = self._fits[i], geo.cut[i]
            if fit is None:
                est[box] = np.inf
                return None
            c, d, r = fit.solve(flat)
            out[box] = fit.on_box(c, geo.lower[box], geo.h)
            est[box] = _fit_estimate(fit, c, d, r, out[box], geo.lower[box], geo.h)
            return c

        coeffs = self._map(_fill, range(len(geo.cut)))
        for box, i in zip(self.layer_boxes, self._donor, strict=True):
            out[box] = self._fits[i].on_box(coeffs[i], geo.lower[box], geo.h)
        flags = self.flags.copy()
        flags[est > tolerance * potential_scale] |= int(BoxFlag.UNRESOLVED_SOURCE)
        density = np.empty_like(out)
        density[:, geo.order] = out
        _warn(flags, stacklevel=2)
        return ExtendedSource(density.reshape(-1), flags, est)


def _interpolation_tail(f: np.ndarray, h: float) -> np.ndarray:
    n = np.arange(_Q)
    to_m = (np.stack([legval(_X, np.eye(_Q)[i]) for i in n]) * _W).T * (n + 0.5)
    c = f.reshape(-1, _Q, _Q, _Q)
    for ax in (1, 2, 3):
        c = np.moveaxis(np.tensordot(c, to_m, (ax, 0)), -1, ax)
    i, j, k = np.ix_(n, n, n)
    sz = h**3 / ((2 * i + 1) * (2 * j + 1) * (2 * k + 1))
    fac = math.sqrt((3 * h**3 / (4 * math.pi)) ** (1 / 3) / (4 * math.pi))
    return fac * np.sqrt((c**2 * sz * (np.maximum(
        np.maximum(i, j), k
    ) == _Q - 1)).sum((1, 2, 3)))


def _fit_estimate(
    fit: _Fit, c: np.ndarray, d: np.ndarray, residual: np.ndarray,
    on_nodes: np.ndarray, lower: np.ndarray, h: float,
) -> float:
    x, (_, _, tot) = fit.check_points, _modes(fit.degree)
    basis, n = fit.basis(x), len(c)

    def _part(deg: int) -> float:
        return float(np.abs(basis @ dtpsv(
            n, fit.triangle, np.where(tot == deg, d, 0.0)
        )).max())

    tail = fit.sup_factor * max(
        _part(fit.degree), _part(fit.degree - 1) / 10,
        math.sqrt(fit.lebesgue) * float(np.abs(residual).max())
    )
    interp = np.einsum(
        "qi,qj,qk,ijk->q", *_leaf_lagrange_1d(lower, h, x),
        on_nodes.reshape(_Q, _Q, _Q), optimize=True
    )
    sc = fit.l2_factor * math.sqrt(fit.volume)
    own = fit.own & (fit.index >= 0)
    near = math.sqrt(float((residual[own] ** 2).mean())) if own.any() else 0.0
    return max(
        tail + sc * math.sqrt(float(((interp - basis @ c) ** 2).mean())), sc * near
    )
