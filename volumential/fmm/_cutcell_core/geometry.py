# SPDX-License-Identifier: MIT
"""Parametric 3D surfaces, rounding-aware foot search, panels, and face jumps."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy import int64 as _i64, ndarray as _a
from scipy.spatial import KDTree as cKDTree

from volumential._runtime._weak_cache import WeakIdentityMap
from volumential.fmm._cutcell_core import (
    basis as _cb,
    closest_point as _cp,
    geom_kernels as _gk,
)
from volumential.fmm._cutcell_core.closest_point import position_rounding_slack
from volumential.mesh._uniform_boxes import UNIT_NODES as _UNIT_NODES, Q as _Q


_PANEL_FACE_ADJ_CACHE: WeakIdentityMap[Any, dict[tuple[str, str, bool], Any]] = (
    WeakIdentityMap()
)

def _dot(a: _a, b: _a) -> _a:
    return np.sum(a * b, axis=1)

@dataclass(frozen=True)
class FootSearchResult:
    """Result of nearest-boundary foot-point projection for a batch of points."""

    depth: _a
    foot: _a
    normal: _a
    chart: _a
    params: _a
    sideways_miss: _a
    status: _a
    max_miss: float
    n_flagged: int

def _eval_star_poly(
    w: _a, coeffs: _a, exps: _a, *, derivs: bool = False,
) -> tuple[_a, _a, _a]:
    n = len(w)
    gr = np.zeros((n, 3)) if derivs else np.zeros((0, 3))
    hr = np.zeros((n, 3, 3)) if derivs else np.zeros((0, 3, 3))
    if len(coeffs) == 1 and int(exps[0].sum()) == 0:
        return np.full(n, float(coeffs[0])), gr, hr
    me = int(exps.max())
    pows = np.ones((n, 3, max(me + 1, 3)))
    for pw in range(1, me + 1):
        pows[:, :, pw] = pows[:, :, pw - 1] * w
    f0 = np.stack([pows[:, a, exps[:, a]] for a in range(3)], 1)
    r = (f0[:, 0] * f0[:, 1] * f0[:, 2]) @ coeffs
    if derivs:
        em1, em2 = np.maximum(exps - 1, 0), np.maximum(exps - 2, 0)
        f1 = np.stack([exps[:, a] * pows[:, a, em1[:, a]] for a in range(3)], 1)
        f2 = np.stack([
            exps[:, a] * (exps[:, a] - 1) * pows[:, a, em2[:, a]] for a in range(3)
        ], 1)
        for a in range(3):
            o1, o2 = (a + 1) % 3, (a + 2) % 3
            gr[:, a] = (f1[:, a] * f0[:, o1] * f0[:, o2]) @ coeffs
            hr[:, a, a] = (f2[:, a] * f0[:, o1] * f0[:, o2]) @ coeffs
            hr[:, o1, o2] = hr[:, o2, o1] = (
                f1[:, o1] * f1[:, o2] * f0[:, a]
            ) @ coeffs
    return r, gr, hr

class ParametricSurface3D:
    """Closed smooth 3D surface defined by star, Fourier, or callable charts."""

    def __init__(
        self, *, kind: Literal["star", "fourier", "callable"], name: str = "",
        center: Sequence[float] | _a = (0.0, 0.0, 0.0),
        linear_map: _a | None = None, exponents: _a | None = None,
        coefficients: _a | None = None, fourier_coeffs: _a | None = None,
        eval_jet_fn: Callable[[_a, _a, _a], _a] | None = None,
        inside_fn: Callable[[_a], _a] | None = None, n_charts: int | None = None,
        param_domain: tuple[float, float] | None = None,
        param_periods: tuple[float | None, float | None] | None = None,
        fingerprint_bytes: bytes = b"",
    ) -> None:
        self.kind: Literal["star", "fourier", "callable"] = kind
        self.name = name
        self.center = np.asarray(center, float).reshape(3)
        self.linear_map = (
            np.eye(3) if linear_map is None
            else np.asarray(linear_map, float).reshape(3, 3)
        )
        self._linear_map_inv = np.linalg.inv(self.linear_map)
        self._eval_jet_fn, self._inside_fn = eval_jet_fn, inside_fn
        self._fingerprint_bytes = bytes(fingerprint_bytes)
        self.exponents, self.coefficients = np.zeros((1, 3), _i64), np.ones(1)
        self.fourier_coeffs = np.zeros((1, 1, 4, 3))
        self._fm_m = self._fm_n = np.zeros(0, _i64)
        self._fm_c = np.zeros((0, 4, 3))
        if kind == "star":
            if exponents is None or coefficients is None:
                raise ValueError("star surface requires exponents and coefficients")
            self.exponents = np.asarray(exponents, _i64).reshape(-1, 3)
            self.coefficients = np.asarray(coefficients, float).reshape(-1)
            self.n_charts, self.param_domain = 6, (-0.25 * math.pi, 0.25 * math.pi)
            self.param_periods: tuple[float | None, float | None] = (None, None)
        elif kind == "fourier":
            if fourier_coeffs is None:
                raise ValueError("fourier surface requires fourier_coeffs")
            fc = self.fourier_coeffs = np.asarray(fourier_coeffs, float)
            mi, ni = np.nonzero(np.any(fc != 0.0, axis=(2, 3)))
            self._fm_m, self._fm_n, self._fm_c = mi, ni, fc[mi, ni]
            self.n_charts, self.param_domain = 1, (0.0, 2.0 * math.pi)
            self.param_periods = (2.0 * math.pi, 2.0 * math.pi)
        elif kind == "callable":
            if eval_jet_fn is None:
                raise ValueError("callable surface requires eval_jet_fn")
            self.n_charts = int(1 if n_charts is None else n_charts)
            self.param_domain = (
                (0.0, 2.0 * math.pi) if param_domain is None else param_domain
            )
            self.param_periods = (
                (None, None) if param_periods is None else param_periods
            )
        else:
            raise ValueError(f"unsupported surface kind {kind!r}")
        self.orientation_sign, self._chart_lengths = 1.0, None
        self._sample_points = self._sample_charts = self._sample_params = None
        self._sample_tree: cKDTree | None = None
        self._sample_spacing: float = math.inf
        im = self.build_base_panels(panel_side=0.18, order=6)
        sv = float(np.sum(np.sum(im.nodes * im.normals, 2) * im.weights) / 3.0)
        self.orientation_sign = -1.0 if sv < 0.0 else 1.0
        self.volume, self.area = abs(sv), float(np.sum(im.weights))
        self.max_abs_coord = float(np.max(np.abs(im.nodes)))

    @classmethod
    def from_star(
        cls, exponents: Sequence[Sequence[int]], coefficients: Sequence[float],
        center: Sequence[float] | _a = (0.0, 0.0, 0.0),
        linear_map: _a | None = None, *, name: str = "",
    ) -> ParametricSurface3D:
        """Construct a star-shaped parametric surface."""
        return cls(
            kind="star", name=name, center=center, linear_map=linear_map,
            exponents=np.asarray(exponents, _i64),
            coefficients=np.asarray(coefficients, float),
        )

    @classmethod
    def from_fourier_modes(
        cls, modes: Sequence[tuple[int, int, Sequence[float], Sequence[float]]],
        center: Sequence[float] | _a = (0.0, 0.0, 0.0), scale: float = 1.0,
        rotation: _a | None = None, *, name: str = "",
    ) -> ParametricSurface3D:
        """Build a doubly periodic Fourier surface from ``(m, n, C, S)`` modes."""
        norm = [
            (-int(m), -int(n), np.asarray(c, float), -np.asarray(s, float))
            if int(m) < 0
            else (int(m), int(n), np.asarray(c, float), np.asarray(s, float))
            for m, n, c, s in modes
        ]
        co = np.zeros(
            (max(x[0] for x in norm) + 1, max(abs(x[1]) for x in norm) + 1, 4, 3)
        )
        for m, n, ca, sa in norm:
            sg = 1.0 if n >= 0 else -1.0
            co[m, abs(n)] += np.stack([ca, sg * sa, sa, -sg * ca], 0)
        co[0, :, 2:] = co[:, 0, 1] = co[:, 0, 3] = 0.0
        rot = np.eye(3) if rotation is None else np.asarray(rotation, float)
        return cls(
            kind="fourier", name=name, center=center,
            fourier_coeffs=np.ascontiguousarray(float(scale) * (co @ rot.T)),
        )

    @classmethod
    def from_torus_shape_modes(
        cls, shape_modes: dict[tuple[int, int], float],
        center: Sequence[float] | _a = (0.0, 0.0, 0.0), scale: float = 1.0,
        rotation: _a | None = None, *, name: str = "",
    ) -> ParametricSurface3D:
        """Construct a wavy torus / stellarator surface."""
        modes = [
            md for (i, j), v in shape_modes.items() for md in (
                (1 - i, j + 1, (v / 2, 0.0, 0.0), (0.0, v / 2, 0.0)),
                (1 - i, j - 1, (v / 2, 0.0, 0.0), (0.0, -v / 2, 0.0)),
                (1 - i, j, (0.0, 0.0, 0.0), (0.0, 0.0, v)),
            )
        ]
        return cls.from_fourier_modes(
            modes, center=center, scale=scale, rotation=rotation, name=name
        )

    @classmethod
    def from_callable(
        cls, eval_jet_fn: Callable[[_a, _a, _a], _a], *, n_charts: int = 1,
        param_domain: tuple[float, float] = (0.0, 2.0 * math.pi),
        param_periods: tuple[float | None, float | None] = (None, None),
        inside_fn: Callable[[_a], _a] | None = None,
        center: Sequence[float] | _a = (0.0, 0.0, 0.0), name: str = "callable",
        fingerprint_bytes: bytes = b"",
    ) -> ParametricSurface3D:
        """Construct a general smooth surface from a chart jet evaluator."""
        return cls(
            kind="callable", name=name, center=center, eval_jet_fn=eval_jet_fn,
            inside_fn=inside_fn, n_charts=n_charts, param_domain=param_domain,
            param_periods=param_periods, fingerprint_bytes=fingerprint_bytes,
        )

    def position_rounding_bound(self, u_max: float) -> float:
        """Return float64 rounding bound :math:`\\eta_x` for ``eval_jet``."""
        ur = _cb._UNIT_ROUNDING
        if self.kind == "callable":
            return 16.0 * ur * max(self.max_abs_coord, 1.0)
        if self.kind == "fourier":
            p = self.fourier_coeffs
            act = np.any(p != 0.0, axis=(2, 3))
            mn = np.arange(p.shape[0])[:, None] + np.arange(p.shape[1])[None]
            wt = (int(act.sum()) + 7.0 + u_max * mn)[:, :, None]
            z = np.where(act[:, :, None], np.sum(np.abs(p), 2), 0.0)
            v = np.sum(z * wt, (0, 1)) + np.abs(self.center)
            return 1.001 * ur * float(np.linalg.norm(v))
        c, ex = self.coefficients, self.exponents
        r_s = float(np.sum(np.abs(c)))
        q_s = (
            0.0 if (len(c) == 1 and int(ex[0].sum()) == 0)
            else float(np.sum(np.abs(c) * (9.5 * ex.sum(1) + 3.0 + len(c))))
        )
        am = np.abs(self.linear_map)
        mb = math.sqrt(float(am.sum(1).max()) * float(am.sum(0).max()))
        cn = float(np.linalg.norm(self.center))
        return 1.001 * ur * (mb * (q_s + 16.2 * r_s) + cn)

    def eval_jet(self, charts: _a, u: _a, v: _a) -> _a:
        """Evaluate surface position and first/second derivatives ``(m, 6, 3)``."""
        ch = np.asarray(charts, _i64).reshape(-1)
        ua, va = np.asarray(u, float).reshape(-1), np.asarray(v, float).reshape(-1)
        if (n_pts := len(ua)) == 0:
            return np.zeros((0, 6, 3))
        if self.kind == "callable":
            assert self._eval_jet_fn is not None
            return np.asarray(self._eval_jet_fn(ch, ua, va), float)
        if n_pts >= 16 and (
            cj := _gk.eval_jet_compiled(self, ch, ua, va)
        ) is not None:
            return cj
        if self.kind == "fourier":
            jet = np.zeros((n_pts, 6, 3))
            if len(self._fm_m):
                mu, nv = ua[:, None] * self._fm_m, va[:, None] * self._fm_n
                cm, sm = np.cos(mu)[:, :, None], np.sin(mu)[:, :, None]
                cn, sn = np.cos(nv)[:, :, None], np.sin(nv)[:, :, None]
                a, b, g, d = (self._fm_c[None, :, k] for k in range(4))
                mf, nf = self._fm_m[None, :, None], self._fm_n[None, :, None]
                pv, qv = a * cm + g * sm, b * cm + d * sm
                pu, qu = mf * (g * cm - a * sm), mf * (d * cm - b * sm)
                pos = pv * cn + qv * sn
                jet[:, 0], jet[:, 1] = pos.sum(1), (pu * cn + qu * sn).sum(1)
                jet[:, 2] = (nf * (qv * cn - pv * sn)).sum(1)
                jet[:, 3] = (-(mf * mf) * pos).sum(1)
                jet[:, 4] = (nf * (qu * cn - pu * sn)).sum(1)
                jet[:, 5] = (-(nf * nf) * pos).sum(1)
            jet[:, 0] += self.center
            return jet
        a, b = np.tan(ua), np.tan(va)
        a1, b1, qi = 1.0 + a * a, 1.0 + b * b, 1.0 / np.sqrt(1.0 + a * a + b * b)
        q3, q5, fr = qi**3, qi**5, _cb._CUBE_FACE_FRAMES[ch]
        e1, e2, e3 = fr[:, :, 0], fr[:, :, 1], fr[:, :, 2]
        pv = a[:, None] * e1 + b[:, None] * e2 + e3
        wa, wb = (
            e * qi[:, None] - (t * q3)[:, None] * pv for t, e in ((a, e1), (b, e2))
        )
        waa, wbb = (
            (-2 * t * q3)[:, None] * e + (-q3 + 3 * t * t * q5)[:, None] * pv
            for t, e in ((a, e1), (b, e2))
        )
        wab = (
            (-b * q3)[:, None] * e1 - (a * q3)[:, None] * e2
            + (3 * a * b * q5)[:, None] * pv
        )
        w0, wu, wv = pv * qi[:, None], wa * a1[:, None], wb * b1[:, None]
        wuu = waa * (a1 * a1)[:, None] + wa * (2 * a * a1)[:, None]
        wuv = wab * (a1 * b1)[:, None]
        wvv = wbb * (b1 * b1)[:, None] + wb * (2 * b * b1)[:, None]
        r, gr, hr = _eval_star_poly(
            w0, self.coefficients, self.exponents, derivs=True
        )
        ru, rv = _dot(gr, wu), _dot(gr, wv)
        ruu = _dot(gr, wuu) + np.einsum("ni,nij,nj->n", wu, hr, wu)
        ruv = _dot(gr, wuv) + np.einsum("ni,nij,nj->n", wu, hr, wv)
        rvv = _dot(gr, wvv) + np.einsum("ni,nij,nj->n", wv, hr, wv)
        r1, ru1, rv1 = r[:, None], ru[:, None], rv[:, None]
        yj = np.stack([
            r1 * w0, ru1 * w0 + r1 * wu, rv1 * w0 + r1 * wv,
            ruu[:, None] * w0 + 2 * ru1 * wu + r1 * wuu,
            ruv[:, None] * w0 + ru1 * wv + rv1 * wu + r1 * wuv,
            rvv[:, None] * w0 + 2 * rv1 * wv + r1 * wvv,
        ], 1)
        jet = yj @ self.linear_map.T
        jet[:, 0] += self.center
        return jet

    def eval_normals_and_area(self, jet: _a) -> tuple[_a, _a]:
        """Compute outward unit normals and surface area elements from *jet*."""
        cr = self.orientation_sign * np.cross(jet[:, 1], jet[:, 2])
        ar = np.linalg.norm(cr, axis=1)
        return cr / np.maximum(ar[:, None], 1e-300), ar

    def shape_operator(self, chart: int, u: float, v: float) -> tuple[_a, _a]:
        """Return the 3x3 shape operator (positive for a sphere) and unit normal."""
        j = self.eval_jet(np.array([chart], _i64), np.array([u]), np.array([v]))[0]
        nrm = self.eval_normals_and_area(j[None])[0][0]
        g1 = np.array([[float(j[1] @ j[1]), float(j[1] @ j[2])],
                       [float(j[1] @ j[2]), float(j[2] @ j[2])]])
        g2 = -np.array([[float(j[3] @ nrm), float(j[4] @ nrm)],
                        [float(j[4] @ nrm), float(j[5] @ nrm)]])
        tg = np.stack([j[1], j[2]], 1) @ np.linalg.inv(g1)
        return tg @ g2 @ tg.T, nrm

    def _rechart_star(self, charts: _a, u: _a, v: _a) -> tuple[_a, _a, _a]:
        fr = _cb._CUBE_FACE_FRAMES[charts]
        qv = (
            np.tan(u)[:, None] * fr[:, :, 0]
            + np.tan(v)[:, None] * fr[:, :, 1] + fr[:, :, 2]
        )
        dots = qv @ _cb._CUBE_FACE_FRAMES[:, :, 2].T
        nch = np.argmax(dots, axis=1).astype(_i64)
        z, nf = dots[np.arange(len(charts)), nch], _cb._CUBE_FACE_FRAMES[nch]
        return (
            nch,
            np.arctan(_dot(qv, nf[:, :, 0]) / z),
            np.arctan(_dot(qv, nf[:, :, 1]) / z),
        )

    def canonicalize_params(self, u: _a, v: _a) -> tuple[_a, _a]:
        """Wrap periodic chart parameters ``(u, v)`` into canonical domain."""
        a, out = float(self.param_domain[0]), []
        for arr, per in ((u, self.param_periods[0]), (v, self.param_periods[1])):
            val = np.asarray(arr, float).copy()
            if per is not None:
                w = a + np.mod(val - a, per)
                val = np.where(w >= a + per, a, w)
            out.append(val)
        return out[0], out[1]

    def canonicalize_chart_params(
        self, charts: _a, u: _a, v: _a,
    ) -> tuple[_a, _a, _a]:
        """Map ``(charts, u, v)`` into canonical chart indices and domains."""
        ch_o = np.asarray(charts, _i64).copy()
        uo, vo = self.canonicalize_params(u, v)
        if self.kind == "star":
            a, b = self.param_domain
            if (oc := (uo < a) | (uo > b) | (vo < a) | (vo > b)).any():
                ch_o[oc], uo[oc], vo[oc] = self._rechart_star(
                    ch_o[oc], uo[oc], vo[oc]
                )
        return ch_o, uo, vo

    def clip_params_to_box(self, u: float, v: float, box: _a) -> tuple[float, float]:
        """Map ``(u, v)`` into panel box ``[u0, u1] x [v0, v1]``."""
        res = []
        for val, lo, hi, per in (
            (u, float(box[0]), float(box[1]), self.param_periods[0]),
            (v, float(box[2]), float(box[3]), self.param_periods[1]),
        ):
            mid = 0.5 * (lo + hi)
            w = (
                mid + ((float(val) - mid + 0.5 * per) % per - 0.5 * per)
                if per else float(val)
            )
            res.append(float(np.clip(w, lo, hi)))
        return res[0], res[1]

    def _chart_tangent_norms(self, n_s: int, fn: Callable[[_a], float]) -> _a:
        a, b = self.param_domain
        g = a + (b - a) * (np.arange(n_s, dtype=float) + 0.5) / float(n_s)
        guf, gvf = (x.ravel() for x in np.meshgrid(g, g, indexing="ij"))
        out = np.zeros((self.n_charts, 2))
        for ch in range(self.n_charts):
            jet = self.eval_jet(np.full(len(guf), ch, _i64), guf, gvf)
            for ax in (0, 1):
                out[ch, ax] = fn(np.linalg.norm(jet[:, ax + 1], axis=1)) * (b - a)
        return out

    def ensure_samples(self, spacing: float) -> None:
        """Build a surface sample cloud with maximum spacing at most *spacing*."""
        if self._sample_tree is not None and self._sample_spacing <= spacing * 1.001:
            return
        a, b = self.param_domain
        pu, pv = self.param_periods
        lens = self._chart_tangent_norms(32, lambda x: float(np.max(x)))
        all_u, all_c = [], []
        for ch in range(self.n_charts):
            nu = max(4, math.ceil(float(lens[ch, 0]) / spacing) + int(pu is None))
            nv = max(4, math.ceil(float(lens[ch, 1]) / spacing) + int(pv is None))
            uu = a + (b - a) * np.arange(nu) / nu if pu else np.linspace(a, b, nu)
            vv = a + (b - a) * np.arange(nv) / nv if pv else np.linspace(a, b, nv)
            gu, gv = np.meshgrid(uu, vv, indexing="ij")
            all_u.append(np.stack([gu.ravel(), gv.ravel()], 1))
            all_c.append(np.full(nu * nv, ch, _i64))
        self._sample_params = np.concatenate(all_u)
        self._sample_charts = np.concatenate(all_c)
        self._sample_points = self.eval_jet(
            self._sample_charts, self._sample_params[:, 0], self._sample_params[:, 1]
        )[:, 0].copy()
        self._sample_tree = cKDTree(self._sample_points)
        self._sample_spacing = float(spacing)

    def _newton_batch(
        self, points: _a, charts: _a, u_init: _a, v_init: _a, *, max_iter: int = 60,
        use_rounding_slack: bool = True, abs_eigenvalue_step: bool = False,
    ) -> tuple[_a, _a, _a]:
        x, ch = np.asarray(points, float), np.asarray(charts, _i64).copy()
        u, v = np.asarray(u_init, float).copy(), np.asarray(v_init, float).copy()
        if (m := len(x)) == 0:
            return u, v, np.zeros((0, 6, 3))
        if self.kind != "callable" and (cr := _gk.newton_batch_compiled(
            self, x, ch, u, v, max_iter=max_iter,
            use_rounding_slack=use_rounding_slack,
            abs_eigenvalue_step=abs_eigenvalue_step,
        )) is not None:
            return cr
        jet = self.eval_jet(ch, u, v)
        d2, active = np.sum((x - jet[:, 0]) ** 2, 1), np.ones(m, bool)
        cn = float(np.linalg.norm(self.center))
        for _ in range(max_iter):
            if len(idx := np.flatnonzero(active)) == 0:
                break
            r, xu, xv = x[idx] - jet[idx, 0], jet[idx, 1], jet[idx, 2]
            g1, g2 = _dot(r, xu), _dot(r, xv)
            e11, e12, e22 = _dot(xu, xu), _dot(xu, xv), _dot(xv, xv)
            a11, a12, a22 = (
                e11 - _dot(r, jet[idx, 3]), e12 - _dot(r, jet[idx, 4]),
                e22 - _dot(r, jet[idx, 5]),
            )
            if not abs_eigenvalue_step:
                det = a11 * a22 - a12 * a12
                de = np.maximum(e11 * e22 - e12 * e12, 1e-300)
                gd = (a11 > 0.0) & (det > 1e-3 * de)
                h11, h12 = np.where(gd, a11, e11), np.where(gd, a12, e12)
                h22, hd = np.where(gd, a22, e22), np.where(gd, det, de)
                du, dv = (h22 * g1 - h12 * g2) / hd, (h11 * g2 - h12 * g1) / hd
            else:
                du, dv = _cp._solve_2x2_metric_abs_eig_step(
                    a11, a12, a22, e11, e12, e22, g1, g2
                )
            ss = np.sqrt(du * du * e11 + dv * dv * e22)
            if (sm := ss < 1e-15).any():
                active[idx[sm]] = False
                idx, du, dv, ss = idx[~sm], du[~sm], dv[~sm], ss[~sm]
                if len(idx) == 0:
                    break
            dm = np.maximum(np.maximum(np.abs(du), np.abs(dv)), 1e-300)
            ts = (
                np.minimum(1.0, 0.4 / dm)
                if abs_eigenvalue_step else np.ones(len(idx))
            )
            acc, ec = np.zeros(len(idx), bool), np.full(len(idx), -1.0)
            cu, cv = u[idx].copy(), v[idx].copy()
            cj, cd2 = jet[idx].copy(), d2[idx].copy()
            for _ in range(30):
                if len(rem := np.flatnonzero(~acc)) == 0:
                    break
                gi = idx[rem]
                tu, tv = u[gi] + ts[rem] * du[rem], v[gi] + ts[rem] * dv[rem]
                if self.kind == "callable":
                    ad, bd = self.param_domain
                    pu, pv = self.param_periods
                    tu = ad + np.mod(tu - ad, pu) if pu else np.clip(tu, ad, bd)
                    tv = ad + np.mod(tv - ad, pv) if pv else np.clip(tv, ad, bd)
                tj = self.eval_jet(ch[gi], tu, tv)
                q2, d2o = np.sum((x[gi] - tj[:, 0]) ** 2, 1), d2[gi]
                if use_rounding_slack:
                    ok = q2 <= d2o
                    if len(ns := np.flatnonzero(~ok)):
                        nr = rem[ns]
                        if (ec[nr] < 0.0).any():
                            umx = float(np.max(
                                np.maximum(np.abs(u[gi[ns]]), np.abs(v[gi[ns]]))
                                + np.maximum(np.abs(du[nr]), np.abs(dv[nr]))
                            ))
                            le = _cb._UNIT_ROUNDING * (
                                8.0 * np.linalg.norm(tj[ns, 0], axis=1) - 7.0 * cn
                            )
                            ls = position_rounding_slack(
                                d2o[ns], float(np.max(np.maximum(le, 0.0)))
                            )
                            ec[nr] = position_rounding_slack(
                                d2o[ns], self.position_rounding_bound(umx)
                            )
                            ok[ns] = ((le > 0) & (q2[ns] <= d2o[ns] + ls)) | (
                                q2[ns] <= d2o[ns] + ec[nr]
                            )
                        else:
                            ok[ns] = q2[ns] <= d2o[ns] + ec[nr]
                else:
                    ok = q2 <= d2o * (1.0 + 1e-13) + 1e-31
                if ok.any():
                    okr = rem[ok]
                    acc[okr], cu[okr], cv[okr] = True, tu[ok], tv[ok]
                    cj[okr], cd2[okr] = tj[ok], q2[ok]
                ts[rem[~ok]] *= 0.5
            active[idx[~acc]] = False
            if acc.any():
                ai = idx[acc]
                u[ai], v[ai], jet[ai], d2[ai] = cu[acc], cv[acc], cj[acc], cd2[acc]
                active[ai[(ts[acc] * ss[acc]) < 3e-15]] = False
        return u, v, jet

    def _depth_miss(self, pts: _a, jet: _a) -> tuple[_a, _a, _a]:
        nrms = self.eval_normals_and_area(jet)[0]
        rv = pts - jet[:, 0]
        so = _dot(rv, nrms)
        return nrms, -so, np.linalg.norm(rv - so[:, None] * nrms, axis=1)

    def find_foot_points(
        self, points: _a, *, sample_spacing: float = 0.05,
        tol_miss: float = _cb._DEFAULT_SIDEWAYS_MISS_LIMIT,
        use_rounding_slack: bool = True, enable_saddle_recovery: bool = True,
    ) -> FootSearchResult:
        """Project *points* onto nearest boundary foot point with miss audit."""
        pts = np.atleast_2d(np.asarray(points, float))
        if (m := len(pts)) == 0:
            return FootSearchResult(
                np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0, _i64),
                np.zeros((0, 2)), np.zeros(0), np.zeros(0, np.int8), 0.0, 0,
            )
        self.ensure_samples(sample_spacing)
        assert self._sample_tree is not None and self._sample_charts is not None
        assert self._sample_params is not None
        _, nn = self._sample_tree.query(
            pts, workers=_gk.effective_cpu_threads() if m >= 4096 else 1
        )
        ch = self._sample_charts[nn].copy()
        u0, v0 = self._sample_params[nn, 0].copy(), self._sample_params[nn, 1].copy()
        u, v, jet = self._newton_batch(
            pts, ch, u0, v0, max_iter=60, use_rounding_slack=use_rounding_slack
        )
        nrms, depth, miss = self._depth_miss(pts, jet)
        status = np.zeros(m, np.int8)
        if len(bad := np.flatnonzero(miss > tol_miss)) and enable_saddle_recovery:
            bc, bu, bv = ch[bad].copy(), u0[bad].copy(), v0[bad].copy()
            bp, still = pts[bad], np.arange(len(bad))
            for _ in range(8):
                if len(still) == 0:
                    break
                uu, vv, bj = self._newton_batch(
                    bp[still], bc[still], bu[still], bv[still], max_iter=25,
                    use_rounding_slack=use_rounding_slack, abs_eigenvalue_step=True,
                )
                bn, bd, bm = self._depth_miss(bp[still], bj)
                if (fx := bm <= tol_miss).any():
                    gf = bad[still[fx]]
                    ch[gf], u[gf], v[gf] = bc[still[fx]], uu[fx], vv[fx]
                    jet[gf], nrms[gf] = bj[fx], bn[fx]
                    depth[gf], miss[gf], status[gf] = bd[fx], bm[fx], 1
                bu[still[~fx]], bv[still[~fx]] = uu[~fx], vv[~fx]
                still = still[~fx]
                if len(still) and self.kind == "star":
                    oc = np.maximum(np.abs(bu[still]), np.abs(bv[still])) > 0.8
                    if oc.any():
                        rc = still[oc]
                        bc[rc], bu[rc], bv[rc] = self._rechart_star(
                            bc[rc], bu[rc], bv[rc]
                        )
            if len(still):
                status[bad[still]] = 2
        elif len(bad):
            status[bad] = 2
        ch, u, v = self.canonicalize_chart_params(ch, u, v)
        return FootSearchResult(
            depth, jet[:, 0].copy(), nrms, ch, np.stack([u, v], 1),
            miss, status, float(np.max(miss)), int(np.sum(status == 2)),
        )

    def eval_inside_indicator(
        self, points: _a, *, sample_spacing: float = 0.05,
    ) -> _a:
        """Return fast signed inside indicator (``>= 0`` inside, ``< 0`` outside)."""
        pts = np.atleast_2d(np.asarray(points, float))
        if len(pts) == 0:
            return np.zeros(0)
        if self._inside_fn is not None:
            return np.asarray(self._inside_fn(pts), float).reshape(-1)
        if self.kind == "star":
            y = (pts - self.center[None]) @ self._linear_map_inv.T
            rho = np.linalg.norm(y, axis=1)
            rv = _eval_star_poly(
                y / np.where(rho > 1e-300, rho, 1.0)[:, None],
                self.coefficients, self.exponents,
            )[0]
            return np.where(rho > 1e-300, rv - rho, rv)
        return self.find_foot_points(
            pts, sample_spacing=sample_spacing, enable_saddle_recovery=False
        ).depth

    def signed_depth(self, points: _a, *, sample_spacing: float = 0.05) -> _a:
        """Return signed depth (positive inside, negative outside) at *points*."""
        return self.find_foot_points(points, sample_spacing=sample_spacing).depth

    def chart_mean_lengths(self, n_sample: int = 40) -> _a:
        """Return mean parameter-line arc lengths per chart ``(n_charts, 2)``."""
        if self._chart_lengths is None:
            self._chart_lengths = self._chart_tangent_norms(
                n_sample, lambda x: float(np.mean(x))
            )
        return self._chart_lengths

    def _eval_box_grid_jet(
        self, charts: _a, boxes: _a, u_ref: _a, v_ref: _a,
    ) -> tuple[_a, _a, _a]:
        hu, hv = 0.5 * (boxes[:, 1] - boxes[:, 0]), 0.5 * (boxes[:, 3] - boxes[:, 2])
        u0, v0 = 0.5 * (boxes[:, 0] + boxes[:, 1]), 0.5 * (boxes[:, 2] + boxes[:, 3])
        return self.eval_jet(
            np.repeat(charts, len(u_ref)),
            (u0[:, None] + hu[:, None] * u_ref[None]).ravel(),
            (v0[:, None] + hv[:, None] * v_ref[None]).ravel(),
        ), hu, hv

    def panel_side_lengths(self, charts: _a, boxes: _a) -> _a:
        """Return panel side estimates ``L`` over ``7 x 7`` points per panel."""
        if (n_pan := len(charts)) == 0:
            return np.zeros(0)
        g7 = np.linspace(-1.0, 1.0, 7)
        gu, gv = np.meshgrid(g7, g7, indexing="ij")
        jet, hu, hv = self._eval_box_grid_jet(charts, boxes, gu.ravel(), gv.ravel())
        lu = np.linalg.norm(jet[:, 1], axis=1).reshape(n_pan, 49).max(1)
        lv = np.linalg.norm(jet[:, 2], axis=1).reshape(n_pan, 49).max(1)
        return np.maximum(lu * (2.0 * hu), lv * (2.0 * hv))

    def build_panel_mesh(
        self, charts: _a, boxes: _a, order: int = 16, levels: _a | None = None,
    ) -> SurfacePanelMesh:
        """Assemble tensor-product Gauss--Legendre nodes, normals, weights."""
        ch = np.asarray(charts, _i64).reshape(-1)
        box = np.asarray(boxes, float).reshape(-1, 4)
        n_pan, p = len(ch), int(order)
        g1, w1 = _cb._cached_leggauss(p)
        gu, gv = np.meshgrid(g1, g1, indexing="ij")
        jet, hu, hv = self._eval_box_grid_jet(ch, box, gu.ravel(), gv.ravel())
        nrms, area = self.eval_normals_and_area(jet)
        lvl = (
            np.zeros(n_pan, _i64) if levels is None
            else np.asarray(levels, _i64).reshape(n_pan)
        )
        w2 = np.outer(w1, w1).ravel()
        wp = area.reshape(n_pan, p * p) * (hu * hv)[:, None] * w2
        return SurfacePanelMesh(
            self, ch, box, p, jet[:, 0].reshape(n_pan, p * p, 3),
            nrms.reshape(n_pan, p * p, 3), wp, self.panel_side_lengths(ch, box), lvl,
        )

    def build_base_panels(
        self, panel_side: float, order: int = 16,
    ) -> SurfacePanelMesh:
        """Build base surface panels of mean side at most *panel_side*."""
        lengths, (a, b) = self.chart_mean_lengths(), self.param_domain
        ch_l, box_l = [], []
        for ch in range(self.n_charts):
            mu = max(2, math.ceil(float(lengths[ch, 0]) / panel_side - 1e-9))
            mv = max(2, math.ceil(float(lengths[ch, 1]) / panel_side - 1e-9))
            ue, ve = np.linspace(a, b, mu + 1), np.linspace(a, b, mv + 1)
            u0, v0 = np.meshgrid(ue[:-1], ve[:-1], indexing="ij")
            u1, v1 = np.meshgrid(ue[1:], ve[1:], indexing="ij")
            ch_l.append(np.full(mu * mv, ch, _i64))
            box_l.append(
                np.stack([u0.ravel(), u1.ravel(), v0.ravel(), v1.ravel()], 1)
            )
        return self.build_panel_mesh(
            np.concatenate(ch_l), np.concatenate(box_l), order=order
        )

    def geometry_fingerprint(self) -> str:
        """Return a SHA-256 content fingerprint of this surface's geometry."""
        h = hashlib.sha256(self.kind.encode("utf-8"))
        for arr in (
            self.center, self.linear_map, self.exponents,
            self.coefficients, self.fourier_coeffs,
        ):
            ca = np.ascontiguousarray(arr)
            h.update(str(ca.shape).encode("ascii") + b":" + ca.tobytes())
        h.update(np.float64(self.orientation_sign).tobytes())
        if self._fingerprint_bytes:
            h.update(b":cb:" + self._fingerprint_bytes)
        elif self.kind == "callable":
            a, b = self.param_domain
            s7 = 0.5 * (b - a) * _cb._cached_leggauss(7)[0] + 0.5 * (a + b)
            gu, gv = np.meshgrid(s7, s7, indexing="ij")
            for ch in range(self.n_charts):
                j7 = self.eval_jet(np.full(49, ch, _i64), gu.ravel(), gv.ravel())
                h.update(np.ascontiguousarray(j7[:, :3]).tobytes())
        return h.hexdigest()

@dataclass(frozen=True)
class SurfacePanelMesh:
    """Tensor-product Gauss--Legendre panel discretization of a smooth surface."""

    surface: ParametricSurface3D
    charts: _a
    boxes: _a
    order: int
    nodes: _a
    normals: _a
    weights: _a
    side_lengths: _a
    levels: _a

    @property
    def n_panels(self) -> int:
        """Number of surface panels."""
        return len(self.charts)

    @property
    def n_nodes(self) -> int:
        """Total number of quadrature nodes across all panels."""
        return self.n_panels * self.order * self.order

    def panel_fingerprint(self) -> str:
        """Return a deterministic SHA-256 content key for this panel mesh."""
        h = hashlib.sha256(self.surface.geometry_fingerprint().encode("ascii"))
        h.update(f":p{int(self.order)}:n{self.n_panels}:".encode("ascii"))
        for arr, dt in (
            (self.charts, _i64), (self.boxes, float), (self.levels, _i64)
        ):
            h.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
        return h.hexdigest()

class FaceJumpIndex:
    """Faces of filled uniform or adaptive octree leaves and ``8 x 8`` jumps."""

    def _init_empty(self, leaf_lo: _a, leaf_h: _a, h: float, adaptive: bool) -> None:
        un, z, o = _UNIT_NODES, np.zeros(_Q), np.ones(_Q)
        gu, gv = np.meshgrid(un, un, indexing="ij")
        self.h, self._leaf_lo, self._leaf_h = float(h), leaf_lo, leaf_h
        self._adaptive = adaptive
        self._face_uv = np.stack([gu.ravel(), gv.ravel()], 1)
        self._edge_uv = np.concatenate(
            [np.stack(p, 1) for p in ((un, z), (un, o), (z, un), (o, un))]
        )
        self.left = self.right = self.axis = np.zeros(0, _i64)
        self.face_lo = self.centers = np.zeros((0, 3))
        self.face_h, self.tree, self._fp = np.zeros(0), None, None

    def _finalize_centers(self) -> None:
        c_off = np.repeat(0.5 * self.face_h[:, None], 3, 1)
        c_off[np.arange(len(self.axis)), self.axis] = 0.0
        self.centers = self.face_lo + c_off
        self.tree = cKDTree(self.centers) if len(self.centers) else None

    def geometry_fingerprint(self) -> str:
        """Return a content SHA-256 fingerprint for this face index."""
        if self._fp is None:
            h = hashlib.sha256(f"{len(self.axis)}:{self.h:.17g}".encode("ascii"))
            for arr in (self.axis, self.face_lo, self.face_h):
                h.update(np.ascontiguousarray(arr).tobytes())
            self._fp = h.hexdigest()
        return self._fp

    def __init__(self, leaf_ijk: _a, leaf_lower: _a, h: float) -> None:
        ijk, lo_l = np.asarray(leaf_ijk, _i64), np.asarray(leaf_lower, float)
        self._init_empty(lo_l, np.full(len(ijk), float(h)), h, False)
        if (n_l := len(ijk)) == 0:
            return
        lo_c, span = int(ijk.min()) - 1, int(ijk.max()) - int(ijk.min()) + 4
        kg = np.full((span, span, span), -1, _i64)
        ids = np.arange(n_l, dtype=_i64)
        kg[tuple((ijk - lo_c).T)] = ids
        ll, rl, al = [], [], []
        for a in range(3):
            nb = ijk.copy()
            nb[:, a] += 1
            ll.append(ids)
            rl.append(kg[tuple((nb - lo_c).T)])
            al.append(np.full(n_l, a, _i64))
            nb[:, a] -= 2
            no_lo = np.flatnonzero(kg[tuple((nb - lo_c).T)] < 0).astype(_i64)
            ll.append(np.full(len(no_lo), -1, _i64))
            rl.append(no_lo)
            al.append(np.full(len(no_lo), a, _i64))
        self.left, self.right, self.axis = (np.concatenate(v) for v in (ll, rl, al))
        has_l = self.left >= 0
        self.face_lo = lo_l[np.where(has_l, self.left, self.right)].copy()
        self.face_h = np.full(len(has_l), self.h)
        self.face_lo[np.flatnonzero(has_l), self.axis[has_l]] += self.h
        self._finalize_centers()

    @classmethod
    def from_adaptive_leaves(cls, leaf_lower: _a, leaf_h: _a) -> FaceJumpIndex:
        """Build a :class:`FaceJumpIndex` for a 2:1 balanced adaptive octree."""
        lo = np.asarray(leaf_lower, float).reshape(-1, 3)
        hs = np.asarray(leaf_h, float).reshape(-1)
        obj = cls.__new__(cls)
        obj._init_empty(lo, hs, float(np.max(hs)) if len(lo) else 0.0, True)
        if len(lo) == 0:
            return obj
        ctrs = lo + 0.5 * hs[:, None]
        tree, rows, seen = cKDTree(ctrs), [], set()
        for i in range(len(lo)):
            hi, li = float(hs[i]), lo[i]
            eps = 1e-9 * hi
            nbrs = tree.query_ball_point(
                ctrs[i], 0.8661 * (hi + min(obj.h, 2.0 * hi)) + eps
            )
            for a in range(3):
                b0, b1 = (a + 1) % 3, (a + 2) % 3
                for side in (0, 1):
                    plane = li[a] + (hi if side else 0.0)
                    matched, f_area = False, 0.0
                    fl = li.copy()
                    fl[a] = plane
                    for j in nbrs:
                        if j == i:
                            continue
                        hj, lj = float(hs[j]), lo[j]
                        if abs((lj[a] + (0.0 if side else hj)) - plane) > eps:
                            continue
                        o0 = min(li[b0] + hi, lj[b0] + hj) - max(li[b0], lj[b0])
                        o1 = min(li[b1] + hi, lj[b1] + hj) - max(li[b1], lj[b1])
                        if o0 <= eps or o1 <= eps:
                            continue
                        if hj < hi - eps:
                            f_area += o0 * o1
                            continue
                        matched, (l_id, r_id) = True, ((i, j) if side else (j, i))
                        if abs(hj - hi) <= eps:
                            if (key := (a, l_id, r_id)) in seen:
                                continue
                            seen.add(key)
                        rows.append((l_id, r_id, a, fl, hi))
                    if not matched and f_area < (1.0 - 1e-9) * hi * hi:
                        rows.append(
                            (i if side else -1, -1 if side else i, a, fl, hi)
                        )
        obj.left = np.asarray([r[0] for r in rows], _i64)
        obj.right = np.asarray([r[1] for r in rows], _i64)
        obj.axis = np.asarray([r[2] for r in rows], _i64)
        obj.face_lo = np.asarray([r[3] for r in rows], float).reshape(-1, 3)
        obj.face_h = np.asarray([r[4] for r in rows], float)
        obj._finalize_centers()
        return obj

    def _assemble_face_pts(self, face_ids: _a, uv: _a) -> _a:
        fids = np.asarray(face_ids, _i64)
        pts = np.empty((len(fids), len(uv), 3))
        for a in range(3):
            if (m := self.axis[fids] == a).any():
                b0, b1 = (b for b in range(3) if b != a)
                pts[m, :, a], pts[m, :, b0], pts[m, :, b1] = 0.0, uv[:, 0], uv[:, 1]
        return self.face_lo[fids][:, None] + self.face_h[fids][:, None, None] * pts

    def face_points(self, face_ids: _a) -> _a:
        """Return the ``64`` Gauss points ``(n_faces, 64, 3)`` on *face_ids*."""
        return self._assemble_face_pts(face_ids, self._face_uv)

    def face_edge_points(self, face_ids: _a) -> _a:
        """Return the ``32`` perimeter edge points on *face_ids*."""
        return self._assemble_face_pts(face_ids, self._edge_uv)

    def _side_trace(self, density: _a, face_ids: _a, right: bool) -> _a:
        fids = np.asarray(face_ids, _i64)
        rows = (self.right if right else self.left)[fids]
        out = np.zeros((len(fids), 64))
        end_w = _cb._FACE_END_LAGRANGE_8[0 if right else 1]
        g_8 = _cb._cached_leggauss(_Q)[0]
        for a in range(3):
            if len(k := np.flatnonzero((self.axis[fids] == a) & (rows >= 0))) == 0:
                continue
            rk = rows[k]
            slab = np.moveaxis(density[rk].reshape(-1, _Q, _Q, _Q), a + 1, 1)
            tr = np.einsum("i,lijk->ljk", end_w, slab)
            if self._adaptive:
                b0, b1 = (b for b in range(3) if b != a)
                coarse = self._leaf_h[rk] > self.face_h[fids[k]] * 1.01
                for li in np.flatnonzero(coarse):
                    fid, rid = int(fids[k[li]]), int(rk[li])
                    fhv, lhv = float(self.face_h[fid]), float(self._leaf_h[rid])
                    t0, t1 = (
                        2.0 * (
                            self.face_lo[fid, b] + fhv * _UNIT_NODES
                            - self._leaf_lo[rid, b]
                        ) / lhv - 1.0
                        for b in (b0, b1)
                    )
                    m0 = _cb._lagrange_matrix_1d(g_8, t0)
                    m1 = _cb._lagrange_matrix_1d(g_8, t1)
                    tr[li] = m0 @ tr[li] @ m1.T
            out[k] = tr.reshape(-1, 64)
        return out

    def jumps(self, density: _a, face_ids: _a) -> _a:
        """Return face density jumps ``J(y) = |F_left(y) - F_right(y)|``."""
        return np.abs(
            self._side_trace(density, face_ids, False)
            - self._side_trace(density, face_ids, True)
        )

def _get_panel_face_adj(
    mesh: SurfacePanelMesh, faces: FaceJumpIndex, weight_mode: str,
    edge_only_uncrossed: bool,
) -> tuple[Any, ...]:
    """Return cached geometry-only ``(mesh, faces)`` bounds + lazy face cache."""
    per_mesh = _PANEL_FACE_ADJ_CACHE.get(mesh)
    key = (faces.geometry_fingerprint(), str(weight_mode), bool(edge_only_uncrossed))
    if per_mesh is not None and key in per_mesh:
        return per_mesh[key]
    g_p, _ = _cb._cached_leggauss(mesh.order)
    hgap = float(np.diff(g_p).max() / 4.0) if mesh.order >= 2 else 0.0475
    ctrs, sl = mesh.nodes.mean(1), mesh.side_lengths
    rads = np.sqrt(np.sum((mesh.nodes - ctrs[:, None]) ** 2, 2).max(1))
    assert faces.tree is not None
    nlists = faces.tree.query_ball_point(ctrs, rads + sl + 0.7072 * faces.h)
    nonempty = [np.asarray(nb, _i64) for nb in nlists if nb]
    if not nonempty:
        entry: tuple[Any, ...] = (None,)
    else:
        all_n = np.unique(np.concatenate(nonempty))
        pos = np.full(len(faces.axis), -1, _i64)
        pos[all_n] = np.arange(len(all_n), dtype=_i64)
        y_all, ax_all = faces.face_points(all_n), faces.axis[all_n]
        cen_all, fh_all = faces.centers[all_n], faces.face_h[all_n]
        crossed = np.ones(len(all_n), bool)
        if edge_only_uncrossed:
            df = mesh.surface.find_foot_points(
                y_all.reshape(-1, 3), sample_spacing=0.2 * float(fh_all.min())
            ).depth.reshape(len(all_n), 64)
            crossed = (df.min(1) <= 0.0) & (df.max(1) >= 0.0)
        per = np.zeros((_Q, _Q), bool)
        per[0, :] = per[-1, :] = per[:, 0] = per[:, -1] = True
        perf = per.ravel()
        w_mult = 2.0 if weight_mode == "two_sin2" else 1.0
        cand: list[Any] = []
        for e in range(mesh.n_panels):
            if len(cf := np.asarray(nlists[e], _i64)) == 0:
                cand.append(None)
                continue
            pi, le, px = pos[cf], float(sl[e]), mesh.nodes[e]
            dmc = np.sqrt(
                np.min(np.sum((cen_all[pi][:, None] - px[None]) ** 2, 2), 1)
            )
            d_lb = dmc - 0.7072 * fh_all[pi] - hgap * le
            if not (kc := d_lb <= le).any():
                cand.append(None)
                continue
            r2 = 2.0 / max(le, 1e-30)
            ub_g = w_mult * (
                _cb._rho_bernstein(np.maximum(d_lb[kc], 0.0) * r2) ** -16.0
            )
            cand.append((cf[kc], pi[kc], ub_g, {}))
        entry = (all_n, y_all, ax_all, crossed, perf, hgap, cand)
    if per_mesh is None:
        per_mesh = {}
        _PANEL_FACE_ADJ_CACHE[mesh] = per_mesh
    if len(per_mesh) >= 4:
        per_mesh.clear()
    per_mesh[key] = entry
    return entry

def compute_panel_jump_indicator(
    mesh: SurfacePanelMesh, faces: FaceJumpIndex, density: _a, *,
    kappa: float = _cb._DEFAULT_PANEL_KAPPA,
    weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False,
) -> tuple[_a, _a, _a]:
    """Compute the Section 6 panel jump indicator ``theta(e)`` for every panel."""
    np_ = mesh.n_panels
    th, wf, wd = np.zeros(np_), np.full(np_, -1, _i64), np.zeros(np_)
    if np_ == 0 or faces.tree is None or len(faces.axis) == 0:
        return th, wf, wd
    adj = _get_panel_face_adj(mesh, faces, weight_mode, edge_only_uncrossed)
    if adj[0] is None:
        return th, wf, wd
    all_n, y_all, ax_all, crossed, perf, hgap, cand = adj
    j_all, sl = faces.jumps(density, all_n), mesh.side_lengths
    j_max_all = j_all.max(1)
    for e in range(np_):
        if (cd := cand[e]) is None:
            continue
        cf, pi, ub_g, fcache = cd
        le, px, pn = float(sl[e]), mesh.nodes[e], mesh.normals[e]
        r2 = 2.0 / max(le, 1e-30)
        ub = j_max_all[pi] * ub_g
        best, bf, bd = 0.0, -1, 0.0
        for idx_o in np.argsort(-ub):
            if float(ub[idx_o]) <= best:
                break
            lf = int(pi[idx_o])
            if (wd_f := fcache.get(lf)) is None:
                d2 = np.sum((y_all[lf][:, None] - px[None]) ** 2, 2)
                jm = np.argmin(d2, 1)
                dist = np.maximum(np.sqrt(d2[np.arange(64), jm]) - hgap * le, 0.0)
                inr = dist <= le
                if edge_only_uncrossed and not crossed[lf]:
                    inr &= perf
                if inr.any():
                    dr = dist[inr]
                    val = _cb._rho_bernstein(dr * r2) ** -16.0
                    if weight_mode != "unit":
                        s2 = np.maximum(1.0 - pn[jm[inr], ax_all[lf]] ** 2, 0.0)
                        val *= np.sqrt(s2) if weight_mode == "sin" else 2.0 * s2
                    wd_f = (np.flatnonzero(inr), val, dr)
                else:
                    wd_f = False
                fcache[lf] = wd_f
            if wd_f is False:
                continue
            ii, w_f, d_f = wd_f
            vals = j_all[lf, ii] * w_f
            jb = int(np.argmax(vals))
            if (cand_v := float(vals[jb])) > best:
                best, bf, bd = cand_v, int(cf[idx_o]), float(d_f[jb])
        if best > 0.0:
            th[e] = kappa * ((0.5 * le) ** 2) * best
            wf[e], wd[e] = bf, bd
    return th, wf, wd

@dataclass(frozen=True)
class PanelRefinementResult:
    """Result of adaptive jump-driven or direct-misfit surface panel refinement."""

    mesh: SurfacePanelMesh
    theta: _a
    limit: float
    n_base_panels: int
    n_final_panels: int
    max_level_reached: int
    panel_flag: bool

def _run_panel_refinement_loop(
    base_mesh: SurfacePanelMesh, score_fn: Callable[[SurfacePanelMesh], _a], *,
    b_max: float, eta_abs: float, eps: float, c_eta: float, max_level: int,
    respect_existing_levels: bool = True,
) -> PanelRefinementResult:
    n_base = base_mesh.n_panels
    lim = max(float(eps) * float(b_max), float(c_eta) * float(eta_abs))
    blim = 1e-8 * max(float(b_max), 1e-30)
    dch, dbx, dlv, dsc, todo = [], [], [], [], base_mesh
    for lvl in range(max_level + 1):
        if todo.n_panels == 0:
            break
        sc = score_fn(todo)
        if lvl >= max_level:
            sp = np.zeros(todo.n_panels, bool)
        elif respect_existing_levels:
            sp = (sc > lim) & (todo.levels < max_level)
        else:
            sp = sc > lim
        if (kp := ~sp).any():
            dch.append(todo.charts[kp])
            dbx.append(todo.boxes[kp])
            dlv.append(
                todo.levels[kp] if respect_existing_levels
                else np.full(int(kp.sum()), lvl, _i64)
            )
            dsc.append(sc[kp])
        if not sp.any():
            if lvl == 0 and respect_existing_levels:
                return PanelRefinementResult(
                    base_mesh, sc, lim, n_base, base_mesh.n_panels,
                    int(base_mesh.levels.max()) if len(base_mesh.levels) else 0,
                    bool(float(sc.max()) > blim) if len(sc) else False,
                )
            break
        sb = todo.boxes[sp]
        um, vm = 0.5 * (sb[:, 0] + sb[:, 1]), 0.5 * (sb[:, 2] + sb[:, 3])
        quads = (
            (sb[:, 0], um, sb[:, 2], vm), (um, sb[:, 1], sb[:, 2], vm),
            (sb[:, 0], um, vm, sb[:, 3]), (um, sb[:, 1], vm, sb[:, 3]),
        )
        slv = (
            todo.levels[sp] + 1 if respect_existing_levels
            else np.full(int(sp.sum()), lvl + 1, _i64)
        )
        todo = base_mesh.surface.build_panel_mesh(
            np.tile(todo.charts[sp], 4),
            np.concatenate([np.stack(q, 1) for q in quads]),
            order=base_mesh.order, levels=np.tile(slv, 4),
        )
    flvl, fsc = np.concatenate(dlv), np.concatenate(dsc)
    fmesh = base_mesh.surface.build_panel_mesh(
        np.concatenate(dch), np.concatenate(dbx), order=base_mesh.order, levels=flvl
    )
    return PanelRefinementResult(
        fmesh, fsc, lim, n_base, fmesh.n_panels,
        int(flvl.max()) if len(flvl) else 0,
        bool(float(fsc.max()) > blim) if len(fsc) else False,
    )

def adapt_panels_by_face_jumps(
    base_mesh: SurfacePanelMesh, faces: FaceJumpIndex, density: _a, *,
    b_max: float, eta_abs: float, eps: float = _cb._DEFAULT_PANEL_EPS,
    c_eta: float = _cb._DEFAULT_PANEL_C, kappa: float = _cb._DEFAULT_PANEL_KAPPA,
    max_level: int = 3, weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False,
) -> PanelRefinementResult:
    """Refine surface panels where nearby face jumps exceed *limit*."""
    return _run_panel_refinement_loop(
        base_mesh, lambda m: compute_panel_jump_indicator(
            m, faces, density, kappa=kappa, weight_mode=weight_mode,
            edge_only_uncrossed=edge_only_uncrossed,
        )[0],
        b_max=b_max, eta_abs=eta_abs, eps=eps, c_eta=c_eta,
        max_level=max_level, respect_existing_levels=True,
    )

def direct_panel_misfit(
    mesh: SurfacePanelMesh, trace_fn: Callable[[_a], _a],
) -> _a:
    """Evaluate ``max |g - I g|`` on ``8 x 8`` extra points per panel."""
    p, (g_p, _) = mesh.order, _cb._cached_leggauss(mesh.order)
    if p == 16:
        ext1 = _cb._DIRECT_EXTRA_1D
    else:
        mids = 0.5 * (g_p[1:] + g_p[:-1])
        pick = np.unique(np.linspace(0, len(mids) - 1, 6).astype(_i64))
        ext1 = np.concatenate([[-1.0], mids[pick], [1.0]])
    lx = _cb._lagrange_matrix_1d(g_p, ext1)
    eu, ev = np.meshgrid(ext1, ext1, indexing="ij")
    nx = len(eu.ravel())
    epts = mesh.surface._eval_box_grid_jet(
        mesh.charts, mesh.boxes, eu.ravel(), ev.ravel()
    )[0][:, 0]
    gall = np.asarray(
        trace_fn(np.concatenate([mesh.nodes.reshape(-1, 3), epts])), float
    ).reshape(-1)
    gp = gall[: mesh.n_nodes].reshape(mesh.n_panels, p, p)
    interp = np.einsum("ai,eij,bj->eab", lx, gp, lx).reshape(mesh.n_panels, nx)
    rem = gall[mesh.n_nodes :].reshape(mesh.n_panels, nx)
    return np.max(np.abs(rem - interp), 1)

def adapt_panels_by_direct_misfit(
    base_mesh: SurfacePanelMesh, trace_fn: Callable[[_a], _a], *,
    b_max: float, eta_abs: float, eps: float = _cb._DEFAULT_PANEL_EPS,
    c_eta: float = _cb._DEFAULT_PANEL_C, max_level: int = 3,
) -> PanelRefinementResult:
    """Refine surface panels using the direct ``8 x 8`` extra-point misfit test."""
    return _run_panel_refinement_loop(
        base_mesh, lambda m: direct_panel_misfit(m, trace_fn), b_max=b_max,
        eta_abs=eta_abs, eps=eps, c_eta=c_eta, max_level=max_level,
        respect_existing_levels=False,
    )
