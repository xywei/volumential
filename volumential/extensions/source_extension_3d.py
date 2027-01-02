# SPDX-License-Identifier: MIT
"""High-order extension of a source from a smooth curved 3D body to a box mesh."""

from __future__ import annotations

import enum
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy import linalg as sla
from scipy.spatial import KDTree

from volumential.fmm._cutcell_core import basis as _cb
from volumential.mesh import _uniform_boxes as _ub


__all__ = [
    "BoxFlag", "CurvedBody", "ExtendedSource", "SourceExtension3D",
    "SourceExtensionError", "SourceExtensionWarning",
]
_PASSES, _SELECT_KH, _LIMIT_KH, _MIN_NCOS = 3, 1.0, (1.0, 0.8), 0.3
_COARSE, _FINE, _REGIONS = 8, 16, _cb.candidate_box_schedule()
_W1 = np.full(_FINE + 1, 1.0 / _FINE)
_W1[[0, -1]] /= 2
_W3 = np.einsum("i,j,k->ijk", _W1, _W1, _W1).ravel()
_G3 = _ub.tensor_points(np.linspace(0, 1, _FINE + 1))
_LAT = _ub.tensor_points(np.linspace(0, 1, _COARSE + 1))
_FACES = np.concatenate([np.eye(3, dtype=int), -np.eye(3, dtype=int)])
_NBR27 = _ub.tensor_points(np.arange(-1, 2))
_QPROJ = legvander(_ub.X, _ub.Q - 1) * _ub.W[:, None] * (np.arange(_ub.Q) + 0.5)

def _req(cond: bool, msg: str, exc: type[Exception] = ValueError) -> None:
    if not cond:
        raise exc(msg)

class SourceExtensionError(RuntimeError):
    """The source cannot be extended to a usable density."""

class SourceExtensionWarning(RuntimeWarning):
    """The extension was made, but it is not trusted on some boxes."""

class BoxFlag(enum.IntFlag):
    """Why a box is not trusted. A box without a flag has the value 0."""

    NO_FIT, NOISY_FIT, COARSE_BOUNDARY, FOLDED_BOUNDARY, UNRESOLVED_SOURCE = (
        1, 2, 4, 8, 16
    )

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
        pts = np.array(boundary_points, float)
        nrm = np.array(boundary_normals, float)
        _req(pts.ndim == 2 and pts.shape[1] == 3 and pts.shape == nrm.shape,
             "boundary_points/normals must have shape (n, 3)")
        ln = np.linalg.norm(nrm, axis=1)
        _req(bool(np.isfinite(pts).all() and np.isfinite(ln).all()),
             "boundary points and normals must be finite")
        _req(len(pts) >= 4 and not bool((ln == 0).any()),
             "need >= 4 boundary points with nonzero normals")
        return cls(inside=inside, boundary_points=pts,
                   boundary_normals=nrm / ln[:, None])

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

def _sample_sd(dist, start: np.ndarray, h: float):
    step, x = 1e-3 * h * np.eye(3), start.copy()
    def _g(p):
        return np.stack([
            (np.asarray(dist(p + e)) - np.asarray(dist(p - e))) / (2e-3 * h)
            for e in step
        ], 1)
    for _ in range(4):
        g = _g(x)
        x -= (np.asarray(dist(x)) / np.maximum((g**2).sum(1), 0.25))[:, None] * g
    g = _g(x)
    ln = np.linalg.norm(g, axis=1)
    _req(
        not len(x) or abs(float(np.median(ln)) - 1) <= 0.01,
        "not a signed distance",
    )
    ok = (np.abs(np.asarray(dist(x))) < 1e-6 * h) & (ln > 0.5)
    return x[ok], g[ok] / ln[ok, None]

class _Fit:
    def __init__(self, deg, lo, hi, idx, axv, chk, pc, own, tri, leb) -> None:
        self.degree, self.lower, self.upper = deg, lo, hi
        self.index, self.axis_values, self.check_points = idx, axv, chk
        self.l2_factor, self.sup_factor = pc.l2_factor, pc.sup_factor
        self.volume, self.own = pc.volume, own
        self.triangle, self.lebesgue = tri, leb
    def basis(self, x: np.ndarray) -> np.ndarray:
        return _cb.eval_legendre_product_basis(
            x, self.lower, self.upper, self.degree
        )
    def solve(self, f: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        used, data = self.index >= 0, np.zeros(self.index.shape)
        data[used] = f[self.index[used]]
        ijk, norm, _ = _cb._basis_exponents(self.degree)
        n, (a, b, avc), ijkt = len(ijk), self.axis_values, tuple(ijk.T)
        c, d, r = np.zeros(n), np.zeros(n), data
        for _ in range(_PASSES):
            t = np.einsum("ia,jb,kc,ijk->abc", a, b, avc, r, optimize=True)
            y = _cb._DTPSV(n, self.triangle, t[ijkt] * norm, trans=1)
            d += y
            c += _cb._DTPSV(n, self.triangle, y)
            ten = np.zeros((self.degree + 1,) * 3)
            ten[ijkt] = c * norm
            ex = np.einsum("ia,jb,kc,abc->ijk", a, b, avc, ten, optimize=True)
            r = np.where(used, data - ex, 0.0)
        return c, d, r
    def on_box(self, c: np.ndarray, lower: np.ndarray, h: float) -> np.ndarray:
        return _cb._eval_poly_on_leaf_nodes(
            c, self.degree, self.lower, self.upper, lower, h
        )

class _Geometry(_ub.UniformBoxes):
    def _chunk_boxes(self, indices: np.ndarray, size: int = 1024):
        for i in range(0, len(indices), size):
            yield indices[i : i + size]

    def __init__(self, nodes: np.ndarray, body: CurvedBody, node_inside) -> None:
        super().__init__(nodes)
        h, ctr = self.h, self.lower + self.h / 2
        reach = 0.5 * math.sqrt(3) * h * (1 + 1e-9)
        if body._distance is not None:
            depth = -np.asarray(body._distance(ctr), float)
            _req(depth.shape == (self.n_boxes,), "signed distance: 1 per point")
            near = np.flatnonzero(np.abs(depth) <= reach)
            st = [
                x[np.abs(np.asarray(body._distance(x))) <= 0.11 * h]
                for chunk in self._chunk_boxes(near)
                for x in ((self.lower[chunk][:, None] + h * _LAT).reshape(-1, 3),)
            ]
            x = np.concatenate(st) if st else np.zeros((0, 3))
            key = np.rint((x - self.origin) / h * _COARSE).astype(np.int64)
            sp = int(key.max(initial=0)) + 1
            _, ui = np.unique(
                (key[:, 0] * sp + key[:, 1]) * sp + key[:, 2], return_index=True
            )
            pts, nrms = _sample_sd(body._distance, x[ui], h)
        else:
            assert body._points is not None and body._normals is not None
            pts, nrms = body._points, body._normals
        _req(len(pts) > 0, "the boundary of the body does not meet the mesh")
        self.bpts, self.bnrms, self.btree = pts, nrms, KDTree(pts)
        def _depth(p: np.ndarray) -> np.ndarray:
            if body._distance is not None:
                return -np.asarray(body._distance(p), float)
            _, i = self.btree.query(p)
            return np.einsum("ij,ij->i", pts[i] - p, nrms[i])
        gap = 0.0
        if body._distance is None:
            gap = float(self.btree.query(pts, k=2)[0][:, 1].max())
            _req(gap <= 0.25 * h, f"boundary gaps {gap / h:.2g}h exceed 0.25h")
            depth = _depth(ctr)
        self._inside_test = (
            body._inside if (body._distance is None and body._inside is not None)
            else (lambda p: _depth(p) >= 0)
        )
        home = self.boxes_of(pts)
        _req(not bool((home < 0).any()), "the body reaches out of the mesh")
        cut = np.zeros(self.n_boxes, bool)
        cut[home] = True
        self.inside = np.repeat(self.contains(ctr)[:, None], _ub.NODES_PER_BOX, 1)
        cin = self.inside[:, 0].copy()
        cand = np.flatnonzero(np.abs(depth) <= reach + 2 * gap)
        for p in self._chunk_boxes(cand):
            x = self.lower[p][:, None]
            an = self.contains(x + h * _ub.BOX_NODES)
            ol = self.contains(x + h * _LAT)
            self.inside[p] = an
            cut[p] |= (an.any(1) | ol.any(1)) & ~(an.all(1) & ol.all(1))
        if node_inside is not None:
            gv = np.asarray(node_inside)
            _req(
                gv.dtype == bool and gv.shape == (self.n_boxes * _ub.NODES_PER_BOX,),
                "node_inside must be one bool per node",
            )
            gv = gv.reshape(-1, _ub.NODES_PER_BOX)[:, self.order]
            _req(not bool((gv[~cut] != self.inside[~cut]).any()),
                 "node_inside contradicts body away from boundary")
            self.inside = gv.copy()
        self.cut, self.inner = np.flatnonzero(cut), np.flatnonzero(~cut & cin)
        ok_in = self.inside[self.inner].all() and not self.inside[~cut & ~cin].any()
        _req(bool(ok_in), "boundary/inside disagree", SourceExtensionError)
        in_nb = len(self.inner) and (self.neighbours(self.inner, _FACES) < 0).any()
        _req(not in_nb, "the body reaches out of the mesh")
        for s, miss in zip(_FACES, self.neighbours(self.cut, _FACES).T, strict=True):
            sel = self.lower[self.cut[miss < 0]][:, None]
            fl = _LAT[(_LAT @ s) == max(s.sum(), 0)]
            _req(not bool(self.contains(sel + h * fl).any()),
                 "the body reaches out of the mesh")
        self.radius = max(float(np.abs(depth[cin]).max(initial=0.0)), 0.5 * h)
    def contains(self, x: np.ndarray) -> np.ndarray:
        flat = np.asarray(self._inside_test(x.reshape(-1, 3)))
        _req(flat.shape == (x.size // 3,), "inside test: 1 value per point")
        return flat.astype(bool).reshape(x.shape[:-1])
    def piece(self, box: int) -> SimpleNamespace:
        h, lo = self.h, self.lower[box]
        near = np.array(self.btree.query_ball_point(lo + h / 2, 1.75 * h), int)
        at = self.bpts[near]
        own = ((at >= lo - 1e-12 * h) & (at <= lo + h * (1 + 1e-12))).all(1)
        def _samp(ls, sz):
            k = self.contains(xs := ls + sz * _G3)
            return xs[k], (_W3 * np.prod(sz))[k]
        x, w = _samp(lo, np.full(3, h))
        hull = h0 if len(h0 := np.concatenate([x, at[own]])) else (lo[None] + h / 2)
        ends = np.stack([hull.min(0), hull.max(0)], 1)
        reach = np.stack(
            [ends[:, 0] <= lo + 1e-9 * h, ends[:, 1] >= lo + h * (1 - 1e-9)], 1
        )
        if len(x) < 200:
            x, w = _samp(ends[:, 0], np.maximum(ends[:, 1] - ends[:, 0], 1e-6 * h))
        vol = float(w.sum())
        if len(x) < 8:
            x, vol = hull, max(vol, 1e-6 * h**3)
            w = np.full(len(x), vol / len(x))
        if len(x) > 800:
            st = -(-len(x) // 800)
            x, w = x[::st], w[::st] * (vol / w[::st].sum())
        ctr = w @ x / w.sum()
        i = int(self.btree.query(ctr)[1])
        foot, nrm = self.bpts[i], self.bnrms[i]
        cl = np.array(self.btree.query_ball_point(foot, 0.75 * h), int)
        shp = np.zeros((3, 3))
        if (same := self.bnrms[cl] @ nrm > 0.5).sum() > 6:
            s = np.linalg.lstsq(
                self.bpts[cl[same]] - foot, self.bnrms[cl[same]] - nrm, rcond=1e-2
            )[0]
            ac = np.eye(3) - np.outer(nrm, nrm)
            shp = ac @ (0.5 * (s + s.T)) @ ac
        n, y = self.bnrms[near[own]], at[own]
        fld = len(n) > 1 and bool(
            (n @ n[:: max(1, len(n) // 50)].T).min() < _MIN_NCOS
        )
        for t in (0.125 * h, 0.25 * h, 0.5 * h):
            fld |= bool(self.contains(y + t * n).any()) or not self.contains(
                y - t * n
            ).all()
        rq = (3 * vol / (4 * math.pi)) ** (1 / 3)
        return SimpleNamespace(
            lower=lo, extent=ends, reaches=reach, points=x, weights=w, volume=vol,
            centroid=ctr, foot=foot, normal=nrm, shape=shp, folded=fld,
            l2_factor=math.sqrt(rq / (4 * math.pi)), sup_factor=0.5 * rq * rq,
        )
    def region_nodes(self, box: int, piece: SimpleNamespace, lo, hi):
        x, cell, loc = [], [], []
        for a in range(3):
            c0 = max(math.floor((lo[a] - self.origin[a]) / self.h) - 1, -_ub.PAD)
            c1 = min(
                math.floor((hi[a] - self.origin[a]) / self.h) + 1,
                self.box_at.shape[a] - _ub.PAD - 1,
            )
            k = np.arange(c0, c1 + 1)
            z = self.origin[a] + self.h * (k[:, None] + _ub.UNIT_NODES)
            use = (z >= lo[a]) & (z <= hi[a])
            x.append(z[use])
            cell.append(np.repeat(k, _ub.Q).reshape(-1, _ub.Q)[use])
            loc.append(np.tile(np.arange(_ub.Q), (len(k), 1))[use])
        boxes = self.box_at[np.ix_(*[c + _ub.PAD for c in cell])]
        i, j, k = np.ix_(*loc)
        num = boxes * _ub.NODES_PER_BOX + (i * _ub.Q + j) * _ub.Q + k
        used = boxes >= 0
        used[used] = self.inside.reshape(-1)[num[used]]
        parts, keep, np_ = _cb._select_connected_component_3d(
            used, boxes, box, x, piece.centroid
        )
        if np_ > 1:
            used &= parts == keep
        num = np.where(used, num, -1)
        for a in range(3):
            full = np.flatnonzero(used.any(tuple(b for b in range(3) if b != a)))
            if len(full) == 0:
                return x, num[:0]
            sl = slice(full[0], full[-1] + 1)
            x[a], cut = x[a][sl], (*(slice(None),) * a, sl)
            num, used = num[cut], used[cut]
        return x, num

def _choose_fit(geo: _Geometry, box: int):
    pc = geo.piece(box)
    flags = BoxFlag.FOLDED_BOUNDARY if pc.folded else BoxFlag(0)
    best, bkey, quiet, seen = None, (3, 0.0), False, {}
    def _errs(x, vals, q, kh: float, dirs=_cb._TEST_DIRECTIONS):
        n = len(x)
        f1, f2 = _cb._eval_test_family(
            pc, np.concatenate([x, pc.points]), kh / geo.h,
            geo.radius, dirs, center=pc.centroid,
        )
        sq1 = pc.weights @ (vals @ (q.T @ f1[:n]) - f1[n:]) ** 2
        sq2 = pc.weights @ (vals @ (q.T @ f2[:n]) - f2[n:]) ** 2
        e1, e2 = _cb._family_error_from_sq(sq1, sq2, len(dirs))
        return pc.l2_factor * math.sqrt(float(e1.max())), (
            pc.l2_factor * math.sqrt(float(e2.max()))
        )
    for sides, deg in _REGIONS:
        lr, hr = _cb._candidate_box_bounds_core(
            pc.normal, pc.reaches, pc.extent, pc.lower, geo.h, sides
        )
        axes, idx = geo.region_nodes(box, pc, lr, hr)
        nds, used = idx[idx >= 0], idx >= 0
        if len(nds) < max(_cb._MIN_FIT_NODES, math.comb(deg + 3, 3) + 20) or (
            min(idx.shape) < 2
        ):
            continue
        if (b := seen.get((deg, len(nds)))) is not None and np.array_equal(b, nds):
            continue
        seen[deg, len(nds)] = nds
        lo, hi = np.array([a[0] for a in axes]), np.array([a[-1] for a in axes])
        x = np.stack(
            [ax[ii] for ax, ii in zip(axes, np.nonzero(used), strict=True)], 1
        )
        if (fac := _cb._qr_factor_design(
            _cb.eval_legendre_product_basis(x, lo, hi, deg)
        )) is None:
            continue
        q, r, _ = fac
        pbas = _cb.eval_legendre_product_basis(pc.points, lo, hi, deg)
        vals = sla.solve_triangular(r, pbas.T, trans=1, check_finite=False).T
        gram = (vals * pc.weights[:, None]).T @ vals
        noise = pc.l2_factor * math.sqrt(_cb._sym_largest_eig(gram)) / (
            _cb._FULL_LEAF_NOISE_UNIT * geo.h**2
        )
        if quiet and noise > _cb._MAX_NOISE_GAIN:
            continue
        acc = noise <= _cb._MAX_NOISE_GAIN
        quiet |= acc
        err = max(_errs(x, vals, q, _SELECT_KH, _cb._TEST_DIRECTIONS[::6]))
        if acc and err <= _cb._FIT_TOLERANCE:
            err = max(_errs(x, vals, q, _SELECT_KH))
        cand = (deg, lo, hi, idx, axes, x, vals, q, r, noise)
        if acc and err <= _cb._FIT_TOLERANCE:
            best, bkey = cand, (0, err)
            break
        key = (1, err) if acc else (
            2, max(err / _cb._FIT_TOLERANCE, noise / _cb._MAX_NOISE_GAIN)
        )
        if key < bkey:
            best, bkey = cand, key
    if best is None:
        return None, flags | BoxFlag.NO_FIT, np.inf, np.inf
    deg, lo, hi, idx, axes, x, vals, q, r, noise = best
    if bkey[0] == 2:
        flags |= BoxFlag.NOISY_FIT
    err = max(
        _errs(x, vals, q, _LIMIT_KH[0])[0], _errs(x, vals, q, _LIMIT_KH[1])[1]
    )
    if err > _cb._FIT_TOLERANCE:
        flags |= BoxFlag.COARSE_BOUNDARY
    axv = [
        legvander((2 * ax - lo[a] - hi[a]) / (hi[a] - lo[a]), deg)
        for a, ax in enumerate(axes)
    ]
    chk = pc.points[:: max(1, len(pc.points) // 200)]
    cbas = _cb.eval_legendre_product_basis(chk, lo, hi, deg)
    corth = sla.solve_triangular(r, cbas.T, trans=1, check_finite=False).T
    leb = float(np.abs(corth @ q.T).sum(1).max())
    return _Fit(
        deg, lo, hi, idx, axv, chk, pc, idx // _ub.NODES_PER_BOX == box,
        _cb._pack_upper_tri(r), leb,
    ), flags, noise, err

def _warn(flags: np.ndarray, stacklevel: int) -> None:
    counts = {f.name: int(((flags & f.value) != 0).sum()) for f in BoxFlag}
    if txt := ", ".join(f"{nm} on {n}" for nm, n in counts.items() if n):
        warnings.warn(
            f"extended source is not trusted on {int((flags != 0).sum())} boxes "
            f"({txt})", SourceExtensionWarning, stacklevel=stacklevel + 1,
        )

class SourceExtension3D:
    """Extend sources from one smooth 3D curved body to one uniform box mesh."""

    def __init__(
        self, nodes: np.ndarray, body: CurvedBody, *, layer_width: float = 1.75,
        node_inside: np.ndarray | None = None, workers: int = 1,
    ) -> None:
        _req(0 <= layer_width <= 3, "layer_width must lie in [0, 3]")
        self._geo = geo = _Geometry(nodes, body, node_inside)
        self._workers = max(1, int(workers))
        self.inner_boxes, self.cut_boxes, self.box_size = geo.inner, geo.cut, geo.h
        chosen = _cb._map_parallel(
            lambda b: _choose_fit(geo, int(b)), geo.cut, self._workers, min_items=2
        )
        self._fits = [c[0] for c in chosen]
        self.flags = np.zeros(geo.n_boxes, np.int64)
        self.flags[geo.cut] = [int(c[1]) for c in chosen]
        self.noise = np.array([c[2] for c in chosen])
        self.boundary_error = np.array([c[3] for c in chosen])
        self._make_layer(layer_width)
        needed = np.zeros((geo.n_boxes, _ub.NODES_PER_BOX), bool)
        act = np.concatenate([geo.inner, geo.cut])
        needed[act[:, None], geo.order] = geo.inside[act]
        self.needed = needed.reshape(-1)
        _warn(self.flags, stacklevel=2)
    def _make_layer(self, width: float) -> None:
        geo, h = self._geo, self._geo.h
        hf = np.zeros(geo.n_boxes, bool)
        hf[geo.cut] = [f is not None for f in self._fits]
        home = geo.boxes_of(geo.bpts)
        donors = np.flatnonzero(hf[home])
        out = np.ones(geo.n_boxes, bool)
        out[geo.cut] = out[geo.inner] = False
        touch = np.zeros(geo.n_boxes, bool)
        ar = geo.neighbours(geo.cut, _NBR27).ravel()
        touch[ar[ar >= 0]] = True
        touch &= out
        if len(donors) == 0:
            self.layer_boxes = self._donor = np.zeros(0, int)
            return
        pts, reach = geo.bpts[donors], 0.5 * math.sqrt(3) * h
        tree = KDTree(pts)
        far, _ = tree.query(geo.lower + h / 2)
        cands = np.flatnonzero(out & (far <= reach + max(width, 1) * h))
        layer, donor, slot = [], [], np.full(geo.n_boxes, -1)
        slot[geo.cut] = np.arange(len(geo.cut))
        for box in np.union1d(cands, np.flatnonzero(touch)):
            lo = geo.lower[box]
            near = tree.query_ball_point(lo + h / 2, far[box] + 2 * reach)
            d = _cb._box_dist(pts[near], lo, lo + h)
            if d[i := int(d.argmin())] < width * h or touch[box]:
                layer.append(box)
                donor.append(slot[home[donors[near[i]]]])
        self.layer_boxes = np.array(layer, np.int64)
        self._donor = np.array(donor, np.int64)
    def extend(
        self, f: np.ndarray, *, potential_scale: float | None = None,
        tolerance: float = 1e-8, strict: bool = True,
    ) -> ExtendedSource:
        """Extend real nodal values *f* to the cut and layer boxes."""
        geo, f = self._geo, np.asarray(f)
        ntot = geo.n_boxes * _ub.NODES_PER_BOX
        _req(f.shape == (ntot,), f"f must have shape ({ntot},)")
        _req(not np.iscomplexobj(f), "f must be real", TypeError)
        by_box, act = (
            f.reshape(-1, _ub.NODES_PER_BOX), np.concatenate([geo.inner, geo.cut])
        )
        data = np.zeros((geo.n_boxes, _ub.NODES_PER_BOX))
        rows, cols = np.nonzero(geo.inside[act])
        read = by_box[act[rows], geo.order[cols]].astype(float)
        bad = int((~np.isfinite(read)).sum())
        _req(bad == 0, f"{bad} nodes inside the body are not finite")
        data[act[rows], cols] = read
        lost = sum(fit is None for fit in self._fits)
        _req(
            not (lost and strict),
            f"{lost} cut boxes have no fit (body too thin)",
            SourceExtensionError,
        )
        if potential_scale is None:
            potential_scale = float(np.abs(read).max(initial=0.0)) * geo.h**2
        _req(math.isfinite(potential_scale) and potential_scale >= 0,
             "potential_scale must be finite and non-negative")
        flat, out, est = data.reshape(-1), np.zeros_like(data), np.zeros(geo.n_boxes)
        out[geo.inner] = data[geo.inner]
        est[geo.inner] = _interpolation_tail(data[geo.inner], geo.h)
        def _fill(i: int) -> np.ndarray | None:
            fit, box = self._fits[i], geo.cut[i]
            if fit is None:
                est[box] = np.inf
                return None
            c, d, r = fit.solve(flat)
            out[box] = fit.on_box(c, geo.lower[box], geo.h)
            est[box] = _fit_estimate(fit, c, d, r, out[box], geo.lower[box], geo.h)
            return c
        coeffs = _cb._map_parallel(_fill, range(len(geo.cut)), self._workers, 2)
        for box, i in zip(self.layer_boxes, self._donor, strict=True):
            fi, ci = self._fits[i], coeffs[i]
            assert fi is not None and ci is not None
            out[box] = fi.on_box(ci, geo.lower[box], geo.h)
        flags = self.flags.copy()
        flags[est > tolerance * potential_scale] |= int(BoxFlag.UNRESOLVED_SOURCE)
        density = np.empty_like(out)
        density[:, geo.order] = out
        _warn(flags, stacklevel=2)
        return ExtendedSource(density.reshape(-1), flags, est)

def _interpolation_tail(f: np.ndarray, h: float) -> np.ndarray:
    c = np.einsum(
        "lijk,ia,jb,kc->labc", f.reshape(-1, _ub.Q, _ub.Q, _ub.Q),
        _QPROJ, _QPROJ, _QPROJ, optimize=True,
    )
    i, j, k = np.ix_(np.arange(_ub.Q), np.arange(_ub.Q), np.arange(_ub.Q))
    sz = h**3 / ((2 * i + 1) * (2 * j + 1) * (2 * k + 1))
    fac = math.sqrt((3 * h**3 / (4 * math.pi)) ** (1 / 3) / (4 * math.pi))
    hi = np.maximum(np.maximum(i, j), k) == _ub.Q - 1
    return fac * np.sqrt((c**2 * sz * hi).sum((1, 2, 3)))

def _fit_estimate(
    fit: _Fit, c: np.ndarray, d: np.ndarray, res: np.ndarray,
    on_nodes: np.ndarray, lower: np.ndarray, h: float,
) -> float:
    x, (_, _, tot) = fit.check_points, _cb._basis_exponents(fit.degree)
    basis, n = fit.basis(x), len(c)
    def _part(deg: int) -> float:
        v = _cb._DTPSV(n, fit.triangle, np.where(tot == deg, d, 0.0))
        return float(np.abs(basis @ v).max())
    tail = fit.sup_factor * max(
        _part(fit.degree), _part(fit.degree - 1) / 10,
        math.sqrt(fit.lebesgue) * float(np.abs(res).max()),
    )
    interp = _cb._interp_leaf_nodes_to_points(on_nodes, lower, h, x)
    sc = fit.l2_factor * math.sqrt(fit.volume)
    own = fit.own & (fit.index >= 0)
    near = math.sqrt(float((res[own] ** 2).mean())) if own.any() else 0.0
    m2 = math.sqrt(float(((interp - basis @ c) ** 2).mean()))
    return max(tail + sc * m2, sc * near)
