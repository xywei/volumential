# SPDX-License-Identifier: MIT
"""Parametric 3D surfaces, rounding-aware foot search, and panel meshes."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import KDTree as cKDTree

from volumential.fmm._cutcell_core.basis import (
    _CUBE_FACE_FRAMES,
    _DEFAULT_SIDEWAYS_MISS_LIMIT,
    _UNIT_ROUNDING,
    _cached_leggauss,
)
from volumential.fmm._cutcell_core.closest_point import (
    _solve_2x2_metric_abs_eig_step,
    position_rounding_slack,
)
from volumential.fmm.cutcell_local_fit._geom_kernels import (
    effective_cpu_threads,
    eval_jet_compiled,
    newton_batch_compiled,
)


@dataclass(frozen=True)
class FootSearchResult:
    """Result of nearest-boundary foot-point projection for a batch of points."""

    depth: np.ndarray
    foot: np.ndarray
    normal: np.ndarray
    chart: np.ndarray
    params: np.ndarray
    sideways_miss: np.ndarray
    status: np.ndarray
    max_miss: float
    n_flagged: int


def _eval_star_poly(
    w: np.ndarray, coeffs: np.ndarray, exps: np.ndarray, *, derivs: bool = False
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(w)
    r = np.zeros(n)
    gr = np.zeros((n, 3)) if derivs else np.zeros((0, 3))
    hr = np.zeros((n, 3, 3)) if derivs else np.zeros((0, 3, 3))
    if len(coeffs) == 1 and int(exps[0].sum()) == 0:
        r[:] = coeffs[0]
        return r, gr, hr
    me = int(exps.max())
    pows = np.ones((n, 3, max(me + 1, 3)))
    for pw in range(1, me + 1):
        pows[:, :, pw] = pows[:, :, pw - 1] * w
    z0 = np.zeros(n)
    for c, ex in zip(coeffs, exps, strict=True):
        e0, e1, e2 = int(ex[0]), int(ex[1]), int(ex[2])
        f0 = (pows[:, 0, e0], pows[:, 1, e1], pows[:, 2, e2])
        r += c * f0[0] * f0[1] * f0[2]
        if not derivs:
            continue
        ei = (e0, e1, e2)
        f1 = [ei[a] * pows[:, a, ei[a] - 1] if ei[a] > 0 else z0 for a in range(3)]
        f2 = [
            ei[a] * (ei[a] - 1) * pows[:, a, ei[a] - 2] if ei[a] > 1 else z0
            for a in range(3)
        ]
        for a, (o1, o2) in enumerate(((1, 2), (0, 2), (0, 1))):
            gr[:, a] += c * f1[a] * f0[o1] * f0[o2]
            hr[:, a, a] += c * f2[a] * f0[o1] * f0[o2]
        for ia, ja, ka in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
            hij = c * f1[ia] * f1[ja] * f0[ka]
            hr[:, ia, ja] += hij
            hr[:, ja, ia] += hij
    return r, gr, hr


class ParametricSurface3D:
    """Closed smooth 3D surface defined by star, Fourier, or callable charts."""

    def __init__(
        self, *, kind: Literal["star", "fourier", "callable"], name: str = "",
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        linear_map: np.ndarray | None = None, exponents: np.ndarray | None = None,
        coefficients: np.ndarray | None = None,
        fourier_coeffs: np.ndarray | None = None,
        eval_jet_fn: Callable[
            [np.ndarray, np.ndarray, np.ndarray], np.ndarray
        ] | None = None,
        inside_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        n_charts: int | None = None,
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
        self._active_fourier_modes: list[
            tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        self.exponents = np.zeros((1, 3), np.int64)
        self.coefficients = np.ones(1, float)
        self.fourier_coeffs = np.zeros((1, 1, 4, 3), float)
        if kind == "star":
            if exponents is None or coefficients is None:
                raise ValueError("star surface requires exponents and coefficients")
            self.exponents = np.asarray(exponents, np.int64).reshape(-1, 3)
            self.coefficients = np.asarray(coefficients, float).reshape(-1)
            self.n_charts, self.param_domain = 6, (-0.25 * math.pi, 0.25 * math.pi)
            self.param_periods: tuple[float | None, float | None] = (None, None)
        elif kind == "fourier":
            if fourier_coeffs is None:
                raise ValueError("fourier surface requires fourier_coeffs")
            fc = self.fourier_coeffs = np.asarray(fourier_coeffs, float)
            for m in range(fc.shape[0]):
                for n in range(fc.shape[1]):
                    if np.any(b := fc[m, n]):
                        self._active_fourier_modes.append(
                            (m, n, *(b[k].copy() for k in range(4)))
                        )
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

        self.orientation_sign = 1.0
        self._chart_lengths: np.ndarray | None = None
        self._sample_points = self._sample_charts = self._sample_params = None
        self._sample_tree: cKDTree | None = None
        self._sample_spacing: float = math.inf
        im = self.build_base_panels(panel_side=0.18, order=6)
        sv = float(np.sum(np.sum(im.nodes * im.normals, 2) * im.weights) / 3.0)
        if sv < 0.0:
            self.orientation_sign = -1.0
        self.volume, self.area = abs(sv), float(np.sum(im.weights))
        self.max_abs_coord = float(np.max(np.abs(im.nodes)))

    @classmethod
    def from_star(
        cls, exponents: Sequence[Sequence[int]], coefficients: Sequence[float],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        linear_map: np.ndarray | None = None, *, name: str = "",
    ) -> ParametricSurface3D:
        """Construct a star-shaped parametric surface."""
        return cls(
            kind="star", name=name, center=center, linear_map=linear_map,
            exponents=np.asarray(exponents, np.int64),
            coefficients=np.asarray(coefficients, float),
        )

    @classmethod
    def from_fourier_modes(
        cls, modes: Sequence[tuple[int, int, Sequence[float], Sequence[float]]],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        scale: float = 1.0, rotation: np.ndarray | None = None, *, name: str = "",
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
            sg, na = (1.0 if n >= 0 else -1.0), abs(n)
            co[m, na, 0] += ca
            co[m, na, 3] -= sg * ca
            co[m, na, 2] += sa
            co[m, na, 1] += sg * sa
        co[0, :, 2:] = co[:, 0, 1] = co[:, 0, 3] = 0.0
        rot = np.eye(3) if rotation is None else np.asarray(rotation, float)
        fc = np.ascontiguousarray(float(scale) * (co @ rot.T))
        return cls(kind="fourier", name=name, center=center, fourier_coeffs=fc)

    @classmethod
    def from_torus_shape_modes(
        cls, shape_modes: dict[tuple[int, int], float],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        scale: float = 1.0, rotation: np.ndarray | None = None, *, name: str = "",
    ) -> ParametricSurface3D:
        """Construct a wavy torus / stellarator surface."""
        modes = [
            md for (i, j), v in shape_modes.items()
            for md in (
                (1 - i, j + 1, (v / 2.0, 0.0, 0.0), (0.0, v / 2.0, 0.0)),
                (1 - i, j - 1, (v / 2.0, 0.0, 0.0), (0.0, -v / 2.0, 0.0)),
                (1 - i, j, (0.0, 0.0, 0.0), (0.0, 0.0, v)),
            )
        ]
        return cls.from_fourier_modes(
            modes, center=center, scale=scale, rotation=rotation, name=name
        )

    @classmethod
    def from_callable(
        cls, eval_jet_fn: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray],
        *, n_charts: int = 1,
        param_domain: tuple[float, float] = (0.0, 2.0 * math.pi),
        param_periods: tuple[float | None, float | None] = (None, None),
        inside_fn: Callable[[np.ndarray], np.ndarray] | None = None,
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        name: str = "callable", fingerprint_bytes: bytes = b"",
    ) -> ParametricSurface3D:
        """Construct a general smooth surface from a chart jet evaluator."""
        return cls(
            kind="callable", name=name, center=center, eval_jet_fn=eval_jet_fn,
            inside_fn=inside_fn, n_charts=n_charts, param_domain=param_domain,
            param_periods=param_periods, fingerprint_bytes=fingerprint_bytes,
        )

    def position_rounding_bound(self, u_max: float) -> float:
        """Return float64 rounding bound :math:`\\eta_x` for ``eval_jet``."""
        if self.kind == "callable":
            return 16.0 * _UNIT_ROUNDING * max(self.max_abs_coord, 1.0)
        if self.kind == "fourier":
            p = self.fourier_coeffs
            act = np.any(p != 0.0, axis=(2, 3))
            mn = np.arange(p.shape[0])[:, None] + np.arange(p.shape[1])[None, :]
            wt, z, m3 = 6.0 + u_max * mn, np.sum(np.abs(p), 2), act[:, :, None]
            v = (
                np.sum(np.where(m3, z * wt[:, :, None], 0.0), (0, 1))
                + (int(np.sum(act)) + 1) * np.sum(np.where(m3, z, 0.0), (0, 1))
                + np.abs(self.center)
            )
            return 1.001 * _UNIT_ROUNDING * float(np.linalg.norm(v))
        c, ex = self.coefficients, self.exponents
        r_s = float(np.sum(np.abs(c)))
        q_s = (
            0.0 if (len(c) == 1 and int(ex[0].sum()) == 0)
            else float(np.sum(np.abs(c) * (9.5 * ex.sum(1) + 3.0 + len(c))))
        )
        am = np.abs(self.linear_map)
        mb = math.sqrt(float(np.max(am.sum(1))) * float(np.max(am.sum(0))))
        cn = float(np.linalg.norm(self.center))
        return 1.001 * _UNIT_ROUNDING * (mb * (q_s + 16.2 * r_s) + cn)

    def eval_jet(
        self, charts: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> np.ndarray:
        """Evaluate surface position and first/second derivatives ``(m, 6, 3)``."""
        ch = np.asarray(charts, np.int64).reshape(-1)
        ua, va = np.asarray(u, float).reshape(-1), np.asarray(v, float).reshape(-1)
        if (n_pts := len(ua)) == 0:
            return np.zeros((0, 6, 3))
        if self.kind == "callable":
            assert self._eval_jet_fn is not None
            return np.asarray(self._eval_jet_fn(ch, ua, va), float)
        if n_pts >= 16 and (cj := eval_jet_compiled(self, ch, ua, va)) is not None:
            return cj
        jet = np.zeros((n_pts, 6, 3))
        if self.kind == "fourier":
            mu = ua[:, None] * np.arange(self.fourier_coeffs.shape[0])
            nv = va[:, None] * np.arange(self.fourier_coeffs.shape[1])
            cm, sm, cn, sn = np.cos(mu), np.sin(mu), np.cos(nv), np.sin(nv)
            for m, n, a, b, g, d in self._active_fourier_modes:
                c_m, s_m = cm[:, m : m + 1], sm[:, m : m + 1]
                c_n, s_n = cn[:, n : n + 1], sn[:, n : n + 1]
                pv, qv = a * c_m + g * s_m, b * c_m + d * s_m
                pu, qu = m * (g * c_m - a * s_m), m * (d * c_m - b * s_m)
                pos = pv * c_n + qv * s_n
                jet[:, 0, :] += pos
                jet[:, 1, :] += pu * c_n + qu * s_n
                jet[:, 2, :] += n * (qv * c_n - pv * s_n)
                jet[:, 3, :] -= (m * m) * pos
                jet[:, 4, :] += n * (qu * c_n - pu * s_n)
                jet[:, 5, :] -= (n * n) * pos
            jet[:, 0, :] += self.center[None, :]
            return jet
        a, b = np.tan(ua), np.tan(va)
        a1, b1, qi = 1.0 + a * a, 1.0 + b * b, 1.0 / np.sqrt(1.0 + a * a + b * b)
        q3, q5, fr = qi**3, qi**5, _CUBE_FACE_FRAMES[ch]
        e1, e2, e3 = fr[:, :, 0], fr[:, :, 1], fr[:, :, 2]
        pv = a[:, None] * e1 + b[:, None] * e2 + e3
        wa = e1 * qi[:, None] - (a * q3)[:, None] * pv
        wb = e2 * qi[:, None] - (b * q3)[:, None] * pv
        waa = (-2.0 * a * q3)[:, None] * e1 + (-q3 + 3.0 * a * a * q5)[:, None] * pv
        wbb = (-2.0 * b * q3)[:, None] * e2 + (-q3 + 3.0 * b * b * q5)[:, None] * pv
        wab = (
            (-b * q3)[:, None] * e1 - (a * q3)[:, None] * e2
            + (3.0 * a * b * q5)[:, None] * pv
        )
        w0, wu, wv = pv * qi[:, None], wa * a1[:, None], wb * b1[:, None]
        wuu = waa * (a1 * a1)[:, None] + wa * (2.0 * a * a1)[:, None]
        wuv = wab * (a1 * b1)[:, None]
        wvv = wbb * (b1 * b1)[:, None] + wb * (2.0 * b * b1)[:, None]
        r, gr, hr = _eval_star_poly(
            w0, self.coefficients, self.exponents, derivs=True
        )
        ru, rv = np.sum(gr * wu, 1), np.sum(gr * wv, 1)
        ruu = np.sum(gr * wuu, 1) + np.einsum("ni,nij,nj->n", wu, hr, wu)
        ruv = np.sum(gr * wuv, 1) + np.einsum("ni,nij,nj->n", wu, hr, wv)
        rvv = np.sum(gr * wvv, 1) + np.einsum("ni,nij,nj->n", wv, hr, wv)
        r1, ru1, rv1 = r[:, None], ru[:, None], rv[:, None]
        yj = np.stack([
            r1 * w0, ru1 * w0 + r1 * wu, rv1 * w0 + r1 * wv,
            ruu[:, None] * w0 + 2.0 * ru1 * wu + r1 * wuu,
            ruv[:, None] * w0 + ru1 * wv + rv1 * wu + r1 * wuv,
            rvv[:, None] * w0 + 2.0 * rv1 * wv + r1 * wvv,
        ], axis=1)
        jet = yj @ self.linear_map.T
        jet[:, 0, :] += self.center[None, :]
        return jet

    def eval_normals_and_area(
        self, jet: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute outward unit normals and surface area elements from *jet*."""
        cr = self.orientation_sign * np.cross(jet[:, 1, :], jet[:, 2, :])
        ar = np.linalg.norm(cr, axis=1)
        return cr / np.maximum(ar[:, None], 1e-300), ar

    def shape_operator(
        self, chart: int, u: float, v: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the 3x3 shape operator (positive for a sphere) and unit normal."""
        j = self.eval_jet(
            np.array([chart], np.int64), np.array([u]), np.array([v])
        )[0]
        nrm = self.eval_normals_and_area(j[None, :, :])[0][0]
        g1 = np.array([[float(j[1] @ j[1]), float(j[1] @ j[2])],
                       [float(j[1] @ j[2]), float(j[2] @ j[2])]])
        g2 = -np.array([[float(j[3] @ nrm), float(j[4] @ nrm)],
                        [float(j[4] @ nrm), float(j[5] @ nrm)]])
        tg = np.stack([j[1], j[2]], axis=1) @ np.linalg.inv(g1)
        return tg @ g2 @ tg.T, nrm

    def _rechart_star(
        self, charts: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        fr = _CUBE_FACE_FRAMES[charts]
        qv = (
            np.tan(u)[:, None] * fr[:, :, 0]
            + np.tan(v)[:, None] * fr[:, :, 1] + fr[:, :, 2]
        )
        dots = qv @ _CUBE_FACE_FRAMES[:, :, 2].T
        nch = np.argmax(dots, axis=1).astype(np.int64)
        z, nf = dots[np.arange(len(charts)), nch], _CUBE_FACE_FRAMES[nch]
        return (
            nch, np.arctan(np.sum(qv * nf[:, :, 0], 1) / z),
            np.arctan(np.sum(qv * nf[:, :, 1], 1) / z),
        )

    def canonicalize_params(
        self, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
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
        self, charts: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map ``(charts, u, v)`` into canonical chart indices and domains."""
        ch_o = np.asarray(charts, np.int64).copy()
        uo, vo = self.canonicalize_params(u, v)
        if self.kind == "star":
            a, b = self.param_domain
            oc = (uo < a) | (uo > b) | (vo < a) | (vo > b)
            if oc.any():
                ch_o[oc], uo[oc], vo[oc] = self._rechart_star(
                    ch_o[oc], uo[oc], vo[oc]
                )
        return ch_o, uo, vo

    def clip_params_to_box(
        self, u: float, v: float, box: np.ndarray
    ) -> tuple[float, float]:
        """Map ``(u, v)`` into panel box ``[u0, u1] x [v0, v1]``."""
        res = []
        for val, lo, hi, per in (
            (u, float(box[0]), float(box[1]), self.param_periods[0]),
            (v, float(box[2]), float(box[3]), self.param_periods[1]),
        ):
            mid = 0.5 * (lo + hi)
            w = (
                mid + ((float(val) - mid + 0.5 * per) % per - 0.5 * per)
                if per is not None else float(val)
            )
            res.append(float(np.clip(w, lo, hi)))
        return res[0], res[1]

    def _chart_tangent_norms(self, n_s: int, fn: Callable[[np.ndarray], float]):
        a, b = self.param_domain
        g = a + (b - a) * (np.arange(n_s, dtype=float) + 0.5) / float(n_s)
        gu, gv = np.meshgrid(g, g, indexing="ij")
        guf, gvf = gu.ravel(), gv.ravel()
        out = np.zeros((self.n_charts, 2))
        for ch in range(self.n_charts):
            jet = self.eval_jet(np.full(len(guf), ch, np.int64), guf, gvf)
            for ax in (0, 1):
                out[ch, ax] = fn(np.linalg.norm(jet[:, ax + 1, :], axis=1)) * (b - a)
        return out

    def ensure_samples(self, spacing: float) -> None:
        """Build a surface sample cloud with maximum spacing at most *spacing*."""
        if self._sample_tree is not None and self._sample_spacing <= spacing * 1.001:
            return
        a, b = self.param_domain
        per_u, per_v = self.param_periods
        lens = self._chart_tangent_norms(32, lambda x: float(np.max(x)))
        all_u, all_c = [], []
        for ch in range(self.n_charts):
            nu = max(4, math.ceil(float(lens[ch, 0]) / spacing) + int(per_u is None))
            nv = max(4, math.ceil(float(lens[ch, 1]) / spacing) + int(per_v is None))
            uu = (
                a + (b - a) * np.arange(nu) / float(nu)
                if per_u is not None else np.linspace(a, b, nu)
            )
            vv = (
                a + (b - a) * np.arange(nv) / float(nv)
                if per_v is not None else np.linspace(a, b, nv)
            )
            gu, gv = np.meshgrid(uu, vv, indexing="ij")
            all_u.append(np.stack([gu.ravel(), gv.ravel()], 1))
            all_c.append(np.full(nu * nv, ch, np.int64))
        self._sample_params = np.concatenate(all_u)
        self._sample_charts = np.concatenate(all_c)
        self._sample_points = self.eval_jet(
            self._sample_charts, self._sample_params[:, 0], self._sample_params[:, 1]
        )[:, 0, :].copy()
        self._sample_tree = cKDTree(self._sample_points)
        self._sample_spacing = float(spacing)

    def _newton_batch(
        self, points: np.ndarray, charts: np.ndarray, u_init: np.ndarray,
        v_init: np.ndarray, *, max_iter: int = 60,
        use_rounding_slack: bool = True, abs_eigenvalue_step: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(points, float)
        ch = np.asarray(charts, np.int64).copy()
        u, v = np.asarray(u_init, float).copy(), np.asarray(v_init, float).copy()
        if (m := len(x)) == 0:
            return u, v, np.zeros((0, 6, 3))
        if self.kind != "callable" and (cr := newton_batch_compiled(
            self, x, ch, u, v, max_iter=max_iter,
            use_rounding_slack=use_rounding_slack,
            abs_eigenvalue_step=abs_eigenvalue_step,
        )) is not None:
            return cr
        jet = self.eval_jet(ch, u, v)
        d2, active = np.sum((x - jet[:, 0, :]) ** 2, 1), np.ones(m, bool)
        cn = float(np.linalg.norm(self.center))
        for _ in range(max_iter):
            if len(idx := np.flatnonzero(active)) == 0:
                break
            r, xu, xv = x[idx] - jet[idx, 0, :], jet[idx, 1, :], jet[idx, 2, :]
            g1, g2 = np.sum(r * xu, 1), np.sum(r * xv, 1)
            e11, e12 = np.sum(xu * xu, 1), np.sum(xu * xv, 1)
            e22 = np.sum(xv * xv, 1)
            a11 = e11 - np.sum(r * jet[idx, 3, :], 1)
            a12 = e12 - np.sum(r * jet[idx, 4, :], 1)
            a22 = e22 - np.sum(r * jet[idx, 5, :], 1)
            if not abs_eigenvalue_step:
                det = a11 * a22 - a12 * a12
                de = np.maximum(e11 * e22 - e12 * e12, 1e-300)
                gd = (a11 > 0.0) & (det > 1e-3 * de)
                h11, h12 = np.where(gd, a11, e11), np.where(gd, a12, e12)
                h22, hd = np.where(gd, a22, e22), np.where(gd, det, de)
                du, dv = (h22 * g1 - h12 * g2) / hd, (h11 * g2 - h12 * g1) / hd
            else:
                du, dv = _solve_2x2_metric_abs_eig_step(
                    a11, a12, a22, e11, e12, e22, g1, g2
                )
            ss = np.sqrt(du * du * e11 + dv * dv * e22)
            if (sm := ss < 1e-15).any():
                active[idx[sm]] = False
                kp = ~sm
                idx, du, dv, ss = idx[kp], du[kp], dv[kp], ss[kp]
                if len(idx) == 0:
                    break
            dm = np.maximum(np.maximum(np.abs(du), np.abs(dv)), 1e-300)
            ts = (
                np.minimum(1.0, 0.4 / dm)
                if abs_eigenvalue_step else np.ones(len(idx))
            )
            acc = np.zeros(len(idx), bool)
            cu, cv, cj = u[idx].copy(), v[idx].copy(), jet[idx].copy()
            cd2, ec = d2[idx].copy(), np.full(len(idx), -1.0)
            for _ in range(30):
                if len(rem := np.flatnonzero(~acc)) == 0:
                    break
                gi = idx[rem]
                tu, tv = u[gi] + ts[rem] * du[rem], v[gi] + ts[rem] * dv[rem]
                if self.kind == "callable":
                    a_d, b_d = self.param_domain
                    pu, pv = self.param_periods
                    tu = a_d + np.mod(tu - a_d, pu) if pu else np.clip(tu, a_d, b_d)
                    tv = a_d + np.mod(tv - a_d, pv) if pv else np.clip(tv, a_d, b_d)
                tj = self.eval_jet(ch[gi], tu, tv)
                q2, d2o = np.sum((x[gi] - tj[:, 0, :]) ** 2, 1), d2[gi]
                if use_rounding_slack:
                    ok = q2 <= d2o
                    if len(ns := np.flatnonzero(~ok)):
                        nr = rem[ns]
                        if (ec[nr] < 0.0).any():
                            umx = float(np.max(
                                np.maximum(np.abs(u[gi[ns]]), np.abs(v[gi[ns]]))
                                + np.maximum(np.abs(du[nr]), np.abs(dv[nr]))
                            ))
                            le = _UNIT_ROUNDING * (
                                8.0 * np.linalg.norm(tj[ns, 0, :], axis=1) - 7.0 * cn
                            )
                            ls = position_rounding_slack(
                                d2o[ns], float(np.max(np.maximum(le, 0.0)))
                            )
                            ec[nr] = position_rounding_slack(
                                d2o[ns], self.position_rounding_bound(umx)
                            )
                            ok[ns] = ((le > 0.0) & (q2[ns] <= d2o[ns] + ls)) | (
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

    def _depth_miss(
        self, pts: np.ndarray, jet: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        nrms = self.eval_normals_and_area(jet)[0]
        rv = pts - jet[:, 0, :]
        so = np.sum(rv * nrms, axis=1)
        return nrms, -so, np.linalg.norm(rv - so[:, None] * nrms, axis=1)

    def find_foot_points(
        self, points: np.ndarray, *, sample_spacing: float = 0.05,
        tol_miss: float = _DEFAULT_SIDEWAYS_MISS_LIMIT,
        use_rounding_slack: bool = True, enable_saddle_recovery: bool = True,
    ) -> FootSearchResult:
        """Project *points* onto nearest boundary foot point with miss audit."""
        pts = np.atleast_2d(np.asarray(points, float))
        if (m := len(pts)) == 0:
            return FootSearchResult(
                np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)),
                np.zeros(0, np.int64), np.zeros((0, 2)), np.zeros(0),
                np.zeros(0, np.int8), 0.0, 0,
            )
        self.ensure_samples(sample_spacing)
        assert self._sample_tree is not None
        assert self._sample_charts is not None and self._sample_params is not None
        _, nn = self._sample_tree.query(
            pts, workers=effective_cpu_threads() if m >= 4096 else 1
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
                rem = ~fx
                bu[still[rem]], bv[still[rem]] = uu[rem], vv[rem]
                still = still[rem]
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
            depth, jet[:, 0, :].copy(), nrms, ch, np.stack([u, v], 1),
            miss, status, float(np.max(miss)), int(np.sum(status == 2)),
        )

    def eval_inside_indicator(
        self, points: np.ndarray, *, sample_spacing: float = 0.05
    ) -> np.ndarray:
        """Return fast signed inside indicator (``>= 0`` inside, ``< 0`` outside)."""
        pts = np.atleast_2d(np.asarray(points, float))
        if len(pts) == 0:
            return np.zeros(0, float)
        if self._inside_fn is not None:
            return np.asarray(self._inside_fn(pts), float).reshape(-1)
        if self.kind == "star":
            y = (pts - self.center[None, :]) @ self._linear_map_inv.T
            rho = np.linalg.norm(y, axis=1)
            w = y / np.where(rho > 1e-300, rho, 1.0)[:, None]
            rv = _eval_star_poly(w, self.coefficients, self.exponents)[0]
            return np.where(rho > 1e-300, rv - rho, rv)
        return self.find_foot_points(
            pts, sample_spacing=sample_spacing, enable_saddle_recovery=False
        ).depth

    def signed_depth(
        self, points: np.ndarray, *, sample_spacing: float = 0.05
    ) -> np.ndarray:
        """Return signed depth (positive inside, negative outside) at *points*."""
        return self.find_foot_points(points, sample_spacing=sample_spacing).depth

    def chart_mean_lengths(self, n_sample: int = 40) -> np.ndarray:
        """Return mean parameter-line arc lengths per chart ``(n_charts, 2)``."""
        if self._chart_lengths is None:
            self._chart_lengths = self._chart_tangent_norms(
                n_sample, lambda x: float(np.mean(x))
            )
        return self._chart_lengths

    def _eval_box_grid_jet(
        self, charts: np.ndarray, boxes: np.ndarray,
        u_ref: np.ndarray, v_ref: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        hu, hv = 0.5 * (boxes[:, 1] - boxes[:, 0]), 0.5 * (boxes[:, 3] - boxes[:, 2])
        u0, v0 = 0.5 * (boxes[:, 0] + boxes[:, 1]), 0.5 * (boxes[:, 2] + boxes[:, 3])
        jet = self.eval_jet(
            np.repeat(charts, len(u_ref)),
            (u0[:, None] + hu[:, None] * u_ref[None, :]).ravel(),
            (v0[:, None] + hv[:, None] * v_ref[None, :]).ravel(),
        )
        return jet, hu, hv

    def panel_side_lengths(
        self, charts: np.ndarray, boxes: np.ndarray
    ) -> np.ndarray:
        """Return panel side estimates ``L`` over ``7 x 7`` points per panel."""
        if (n_pan := len(charts)) == 0:
            return np.zeros(0, float)
        g7 = np.linspace(-1.0, 1.0, 7)
        gu, gv = np.meshgrid(g7, g7, indexing="ij")
        jet, hu, hv = self._eval_box_grid_jet(charts, boxes, gu.ravel(), gv.ravel())
        lu = np.linalg.norm(jet[:, 1, :], axis=1).reshape(n_pan, 49).max(1)
        lv = np.linalg.norm(jet[:, 2, :], axis=1).reshape(n_pan, 49).max(1)
        return np.maximum(lu * (2.0 * hu), lv * (2.0 * hv))

    def build_panel_mesh(
        self, charts: np.ndarray, boxes: np.ndarray, order: int = 16,
        levels: np.ndarray | None = None,
    ) -> SurfacePanelMesh:
        """Assemble tensor-product Gauss--Legendre nodes, normals, weights."""
        ch = np.asarray(charts, np.int64).reshape(-1)
        box = np.asarray(boxes, float).reshape(-1, 4)
        n_pan, p = len(ch), int(order)
        g1, w1 = _cached_leggauss(p)
        gu, gv = np.meshgrid(g1, g1, indexing="ij")
        jet, hu, hv = self._eval_box_grid_jet(ch, box, gu.ravel(), gv.ravel())
        nrms, area = self.eval_normals_and_area(jet)
        lvl = (
            np.zeros(n_pan, np.int64) if levels is None
            else np.asarray(levels, np.int64).reshape(n_pan)
        )
        w2 = np.outer(w1, w1).ravel()[None, :]
        wp = area.reshape(n_pan, p * p) * (hu * hv)[:, None] * w2
        return SurfacePanelMesh(
            self, ch, box, p, jet[:, 0, :].reshape(n_pan, p * p, 3),
            nrms.reshape(n_pan, p * p, 3), wp, self.panel_side_lengths(ch, box), lvl,
        )

    def build_base_panels(
        self, panel_side: float, order: int = 16
    ) -> SurfacePanelMesh:
        """Build base surface panels of mean side at most *panel_side*."""
        lengths, (a, b) = self.chart_mean_lengths(), self.param_domain
        ch_l, box_l = [], []
        for ch in range(self.n_charts):
            mu = max(2, math.ceil(float(lengths[ch, 0]) / panel_side - 1e-9))
            mv = max(2, math.ceil(float(lengths[ch, 1]) / panel_side - 1e-9))
            ue, ve = np.linspace(a, b, mu + 1), np.linspace(a, b, mv + 1)
            for i in range(mu):
                for j in range(mv):
                    ch_l.append(ch)
                    box_l.append((
                        float(ue[i]), float(ue[i + 1]),
                        float(ve[j]), float(ve[j + 1]),
                    ))
        return self.build_panel_mesh(
            np.asarray(ch_l, np.int64), np.asarray(box_l, float), order=order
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
            gl7, _ = _cached_leggauss(7)
            s7 = 0.5 * (b - a) * gl7 + 0.5 * (a + b)
            gu, gv = np.meshgrid(s7, s7, indexing="ij")
            for ch in range(self.n_charts):
                j7 = self.eval_jet(
                    np.full(49, ch, np.int64), gu.ravel(), gv.ravel()
                )
                h.update(np.ascontiguousarray(j7[:, :3, :]).tobytes())
        return h.hexdigest()


@dataclass(frozen=True)
class SurfacePanelMesh:
    """Tensor-product Gauss--Legendre panel discretization of a smooth surface."""

    surface: ParametricSurface3D
    charts: np.ndarray
    boxes: np.ndarray
    order: int
    nodes: np.ndarray
    normals: np.ndarray
    weights: np.ndarray
    side_lengths: np.ndarray
    levels: np.ndarray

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
            (self.charts, np.int64), (self.boxes, np.float64),
            (self.levels, np.int64),
        ):
            h.update(np.ascontiguousarray(arr, dtype=dt).tobytes())
        return h.hexdigest()
