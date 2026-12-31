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


class ParametricSurface3D:
    """Closed smooth 3D surface defined by star, Fourier, or callable parametric
    charts."""

    def __init__(
        self,
        *,
        kind: Literal["star", "fourier", "callable"],
        name: str = "",
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        linear_map: np.ndarray | None = None,
        exponents: np.ndarray | None = None,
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
        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.linear_map = (
            np.eye(3, dtype=np.float64)
            if linear_map is None
            else np.asarray(linear_map, dtype=np.float64).reshape(3, 3)
        )
        self._linear_map_inv = np.linalg.inv(self.linear_map)
        self._eval_jet_fn, self._inside_fn = eval_jet_fn, inside_fn
        self._fingerprint_bytes = bytes(fingerprint_bytes)
        self._active_fourier_modes: list[tuple[
            int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray
        ]] = []
        self.exponents = np.zeros((1, 3), dtype=np.int64)
        self.coefficients = np.ones(1, dtype=np.float64)
        self.fourier_coeffs = np.zeros((1, 1, 4, 3), dtype=np.float64)

        if kind == "star":
            if exponents is None or coefficients is None:
                raise ValueError("star surface requires exponents and coefficients")
            self.exponents = np.asarray(exponents, dtype=np.int64).reshape(-1, 3)
            self.coefficients = np.asarray(
                coefficients, dtype=np.float64
            ).reshape(-1)
            self.n_charts, self.param_domain = 6, (-0.25 * math.pi, 0.25 * math.pi)
            self.param_periods: tuple[float | None, float | None] = (None, None)
        elif kind == "fourier":
            if fourier_coeffs is None:
                raise ValueError("fourier surface requires fourier_coeffs")
            self.fourier_coeffs = np.asarray(fourier_coeffs, dtype=np.float64)
            for m in range(self.fourier_coeffs.shape[0]):
                for n in range(self.fourier_coeffs.shape[1]):
                    blk = self.fourier_coeffs[m, n]
                    if np.any(blk):
                        self._active_fourier_modes.append(
                            (
                                m, n, blk[0].copy(), blk[1].copy(), blk[2].copy(),
                                blk[3].copy()
                            )
                        )
            self.n_charts, self.param_domain = 1, (0.0, 2.0 * math.pi)
            self.param_periods = (2.0 * math.pi, 2.0 * math.pi)
        elif kind == "callable":
            if eval_jet_fn is None:
                raise ValueError("callable surface requires eval_jet_fn")
            self.n_charts = int(1 if n_charts is None else n_charts)
            self.param_domain = (
                0.0, 2.0 * math.pi
            ) if param_domain is None else param_domain
            self.param_periods = (
                None, None
            ) if param_periods is None else param_periods
        else:
            raise ValueError(f"unsupported surface kind {kind!r}")

        self.orientation_sign = 1.0
        self._chart_lengths: np.ndarray | None = None
        self._sample_points: np.ndarray | None = None
        self._sample_charts: np.ndarray | None = None
        self._sample_params: np.ndarray | None = None
        self._sample_tree: cKDTree | None = None
        self._sample_spacing: float = math.inf

        init_mesh = self.build_base_panels(panel_side=0.18, order=6)
        signed_vol = float(np.sum(np.sum(
            init_mesh.nodes * init_mesh.normals, axis=2
        ) * init_mesh.weights) / 3.0)
        if signed_vol < 0.0:
            self.orientation_sign = -1.0
        self.volume = abs(signed_vol)
        self.area = float(np.sum(init_mesh.weights))
        self.max_abs_coord = float(np.max(np.abs(init_mesh.nodes)))

    @classmethod
    def from_star(
        cls, exponents: Sequence[Sequence[int]], coefficients: Sequence[float],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        linear_map: np.ndarray | None = None, *, name: str = "",
    ) -> ParametricSurface3D:
        """Construct a star-shaped parametric surface."""
        return cls(
            kind="star", name=name, center=center, linear_map=linear_map,
            exponents=np.asarray(exponents, dtype=np.int64),
            coefficients=np.asarray(coefficients, dtype=np.float64),
        )

    @classmethod
    def from_fourier_modes(
        cls, modes: Sequence[tuple[int, int, Sequence[float], Sequence[float]]],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        scale: float = 1.0, rotation: np.ndarray | None = None, *, name: str = "",
    ) -> ParametricSurface3D:
        """Build a doubly periodic Fourier surface from ``(m, n, C, S)`` modes."""
        norm = []
        for m_in, n_in, c_v, s_v in modes:
            c_a, s_a = np.asarray(
                c_v, dtype=np.float64
            ), np.asarray(s_v, dtype=np.float64)
            m_v, n_v = int(m_in), int(n_in)
            if m_v < 0:
                m_v, n_v, s_a = -m_v, -n_v, -s_a
            norm.append((m_v, n_v, c_a, s_a))
        coeffs = np.zeros(
            (max(x[0] for x in norm) + 1, max(abs(x[1]) for x in norm) + 1, 4, 3),
            dtype=np.float64
        )
        for m, n, c_a, s_a in norm:
            sgn, na = (1.0 if n >= 0 else -1.0), abs(n)
            coeffs[m, na, 0] += c_a
            coeffs[m, na, 3] -= sgn * c_a
            coeffs[m, na, 2] += s_a
            coeffs[m, na, 1] += sgn * s_a
        coeffs[0, :, 2:] = coeffs[:, 0, 1] = coeffs[:, 0, 3] = 0.0
        rot = np.eye(3, dtype=np.float64) if rotation is None else np.asarray(
            rotation, dtype=np.float64
        )
        return cls(
            kind="fourier", name=name, center=center,
            fourier_coeffs=np.ascontiguousarray(float(scale) * (coeffs @ rot.T))
        )

    @classmethod
    def from_torus_shape_modes(
        cls, shape_modes: dict[tuple[int, int], float],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        scale: float = 1.0, rotation: np.ndarray | None = None, *, name: str = "",
    ) -> ParametricSurface3D:
        """Construct a wavy torus / stellarator surface."""
        modes = [
            mode
            for (i_idx, j_idx), val in shape_modes.items()
            for mode in (
                (1 - i_idx, j_idx + 1, (val / 2.0, 0.0, 0.0), (0.0, val / 2.0, 0.0)),
                (
                    1 - i_idx, j_idx - 1, (val / 2.0, 0.0, 0.0),
                    (0.0, -val / 2.0, 0.0)
                ),
                (1 - i_idx, j_idx, (0.0, 0.0, 0.0), (0.0, 0.0, val)),
            )
        ]
        return cls.from_fourier_modes(
            modes, center=center, scale=scale, rotation=rotation, name=name
        )

    @classmethod
    def from_callable(
        cls, eval_jet_fn: Callable[
            [np.ndarray, np.ndarray, np.ndarray], np.ndarray
        ], *,
        n_charts: int = 1, param_domain: tuple[float, float] = (0.0, 2.0 * math.pi),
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
            p_arr = self.fourier_coeffs
            active = np.any(p_arr != 0.0, axis=(2, 3))
            nt = int(np.sum(active))
            wt = 6.0 + u_max * (
                np.arange(p_arr.shape[0])[:, None]
                + np.arange(p_arr.shape[1])[None, :]
            )
            sq = 0.0
            for k in range(3):
                z = np.sum(np.abs(p_arr[:, :, :, k]), axis=2)
                sq += (
                    float(np.sum(np.where(active, z * wt, 0.0))) + (nt + 1)
                    * float(np.sum(np.where(active, z, 0.0)))
                    + abs(float(self.center[k]))
                ) ** 2
            return 1.001 * _UNIT_ROUNDING * math.sqrt(sq)
        r_sum = float(np.sum(np.abs(self.coefficients)))
        q_sum = (
            0.0
            if (len(self.coefficients) == 1 and int(self.exponents[0].sum()) == 0)
            else float(
                np.sum(
                    np.abs(self.coefficients)
                    * (
                        9.5 * self.exponents.sum(axis=1) + 3.0
                        + len(self.coefficients)
                    )
                )
            )
        )
        abs_m = np.abs(self.linear_map)
        m_b = math.sqrt(
            float(np.max(abs_m.sum(axis=1))) * float(np.max(abs_m.sum(axis=0)))
        )
        return 1.001 * _UNIT_ROUNDING * (
            m_b * (q_sum + 16.2 * r_sum) + float(np.linalg.norm(self.center))
        )

    def eval_jet(
        self, charts: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> np.ndarray:
        """Evaluate surface position and first/second derivatives ``(m, 6, 3)``."""
        ch = np.asarray(charts, dtype=np.int64).reshape(-1)
        u_arr, v_arr = np.asarray(
            u, dtype=np.float64
        ).reshape(-1), np.asarray(v, dtype=np.float64).reshape(-1)
        n_pts = len(u_arr)
        if n_pts == 0:
            return np.zeros((0, 6, 3), dtype=np.float64)
        if self.kind == "callable":
            assert self._eval_jet_fn is not None
            return np.asarray(self._eval_jet_fn(ch, u_arr, v_arr), dtype=np.float64)
        if n_pts >= 16:
            cj = eval_jet_compiled(self, ch, u_arr, v_arr)
            if cj is not None:
                return cj

        jet = np.zeros((n_pts, 6, 3), dtype=np.float64)
        if self.kind == "fourier":
            mu = u_arr[:, None] * np.arange(
                self.fourier_coeffs.shape[0], dtype=np.float64
            )[None, :]
            nv = v_arr[:, None] * np.arange(
                self.fourier_coeffs.shape[1], dtype=np.float64
            )[None, :]
            cm, sm, cn, sn = np.cos(mu), np.sin(mu), np.cos(nv), np.sin(nv)
            for m, n, a_c, b_c, g_c, d_c in self._active_fourier_modes:
                c_m, s_m, c_n, s_n = cm[
                    :, m : m + 1
                ], sm[:, m : m + 1], cn[:, n : n + 1], sn[:, n : n + 1]
                p_v, q_v = a_c * c_m + g_c * s_m, b_c * c_m + d_c * s_m
                pu, qu = m * (g_c * c_m - a_c * s_m), m * (d_c * c_m - b_c * s_m)
                pos = p_v * c_n + q_v * s_n
                jet[:, 0, :] += pos
                jet[:, 1, :] += pu * c_n + qu * s_n
                jet[:, 2, :] += n * (q_v * c_n - p_v * s_n)
                jet[:, 3, :] -= (m * m) * pos
                jet[:, 4, :] += n * (qu * c_n - pu * s_n)
                jet[:, 5, :] -= (n * n) * pos
            jet[:, 0, :] += self.center[None, :]
            return jet

        a, b = np.tan(u_arr), np.tan(v_arr)
        a1, b1 = 1.0 + a * a, 1.0 + b * b
        qi = 1.0 / np.sqrt(1.0 + a * a + b * b)
        q3, q5 = qi**3, qi**5
        frames = _CUBE_FACE_FRAMES[ch]
        e1, e2, e3 = frames[:, :, 0], frames[:, :, 1], frames[:, :, 2]
        p_vec = a[:, None] * e1 + b[:, None] * e2 + e3
        wa, wb = (
            e1 * qi[:, None] - (a * q3)[:, None] * p_vec,
            e2 * qi[:, None] - (b * q3)[:, None] * p_vec
        )
        waa = (-2.0 * a * q3)[:, None] * e1 + (
            -q3 + 3.0 * a * a * q5
        )[:, None] * p_vec
        wbb = (-2.0 * b * q3)[:, None] * e2 + (
            -q3 + 3.0 * b * b * q5
        )[:, None] * p_vec
        wab = (
            (-b * q3)[:, None] * e1 - (a * q3)[:, None] * e2
            + (3.0 * a * b * q5)[:, None] * p_vec
        )
        w0, w_u, w_v = p_vec * qi[:, None], wa * a1[:, None], wb * b1[:, None]
        w_uu, w_uv, w_vv = (
            waa * (a1 * a1)[:, None] + wa * (2.0 * a * a1)[:, None],
            wab * (a1 * b1)[:, None],
            wbb * (b1 * b1)[:, None] + wb * (2.0 * b * b1)[:, None]
        )

        r, grad_r, hess_r = np.zeros(n_pts), np.zeros((n_pts, 3)), np.zeros((
            n_pts, 3, 3
        ))
        if len(self.coefficients) == 1 and int(self.exponents[0].sum()) == 0:
            r[:] = self.coefficients[0]
        else:
            max_exp = int(self.exponents.max())
            pows = np.ones((n_pts, 3, max(max_exp + 1, 3)), dtype=np.float64)
            for pw in range(1, max_exp + 1):
                pows[:, :, pw] = pows[:, :, pw - 1] * w0
            for coeff, ex in zip(self.coefficients, self.exponents, strict=True):
                e0, e1_i, e2_i = int(ex[0]), int(ex[1]), int(ex[2])
                f0 = [pows[:, 0, e0], pows[:, 1, e1_i], pows[:, 2, e2_i]]
                f1 = [
                    e_i * pows[
                        :, ax, e_i - 1
                    ] if e_i > 0 else np.zeros(n_pts) for ax,
                    e_i in enumerate((e0, e1_i, e2_i))
                ]
                f2 = [
                    e_i * (e_i - 1) * pows[
                        :, ax, e_i - 2
                    ] if e_i > 1 else np.zeros(n_pts) for ax,
                    e_i in enumerate((e0, e1_i, e2_i))
                ]
                r += coeff * f0[0] * f0[1] * f0[2]
                for ax, (o1, o2) in enumerate(((1, 2), (0, 2), (0, 1))):
                    grad_r[:, ax] += coeff * f1[ax] * f0[o1] * f0[o2]
                    hess_r[:, ax, ax] += coeff * f2[ax] * f0[o1] * f0[o2]
                for ia, ja, ka in ((0, 1, 2), (0, 2, 1), (1, 2, 0)):
                    hij = coeff * f1[ia] * f1[ja] * f0[ka]
                    hess_r[:, ia, ja] += hij
                    hess_r[:, ja, ia] += hij

        ru, rv = np.sum(grad_r * w_u, axis=1), np.sum(grad_r * w_v, axis=1)
        ruu = np.sum(grad_r * w_uu, axis=1) + np.einsum(
            "ni,nij,nj->n", w_u, hess_r, w_u
        )
        ruv = np.sum(grad_r * w_uv, axis=1) + np.einsum(
            "ni,nij,nj->n", w_u, hess_r, w_v
        )
        rvv = np.sum(grad_r * w_vv, axis=1) + np.einsum(
            "ni,nij,nj->n", w_v, hess_r, w_v
        )
        y_jet = np.stack([
            r[:, None] * w0,
            ru[:, None] * w0 + r[:, None] * w_u,
            rv[:, None] * w0 + r[:, None] * w_v,
            ruu[:, None] * w0 + 2.0 * ru[:, None] * w_u + r[:, None] * w_uu,
            ruv[:, None] * w0 + ru[:, None] * w_v + rv[:, None] * w_u + r[:, None]
            * w_uv,
            rvv[:, None] * w0 + 2.0 * rv[:, None] * w_v + r[:, None] * w_vv,
        ], axis=1)
        jet = y_jet @ self.linear_map.T
        jet[:, 0, :] += self.center[None, :]
        return jet

    def eval_normals_and_area(self, jet: np.ndarray) -> tuple[
        np.ndarray, np.ndarray
    ]:
        """Compute outward unit normals and surface area elements from *jet*."""
        cross = self.orientation_sign * np.cross(jet[:, 1, :], jet[:, 2, :])
        area = np.linalg.norm(cross, axis=1)
        return cross / np.maximum(area[:, None], 1.0e-300), area

    def shape_operator(
        self, chart: int, u: float, v: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the 3x3 shape operator (positive for a sphere) and unit normal."""
        jet = self.eval_jet(
            np.array([chart], dtype=np.int64), np.array([u]), np.array([v])
        )[0]
        normal = self.eval_normals_and_area(jet[None, :, :])[0][0]
        first = np.array([
            [float(jet[1] @ jet[1]), float(jet[1] @ jet[2])],
            [float(jet[1] @ jet[2]), float(jet[2] @ jet[2])]
        ])
        second = -np.array([
            [float(jet[3] @ normal), float(jet[4] @ normal)],
            [float(jet[4] @ normal), float(jet[5] @ normal)]
        ])
        tang = np.stack([jet[1], jet[2]], axis=1) @ np.linalg.inv(first)
        return tang @ second @ tang.T, normal

    def _rechart_star(
        self, charts: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        frames = _CUBE_FACE_FRAMES[charts]
        q_vec = (
            np.tan(u)[:, None] * frames[:, :, 0] + np.tan(v)[:, None]
            * frames[:, :, 1] + frames[:, :, 2]
        )
        dots = q_vec @ _CUBE_FACE_FRAMES[:, :, 2].T
        new_ch = np.argmax(dots, axis=1).astype(np.int64)
        z = dots[np.arange(len(charts)), new_ch]
        nf = _CUBE_FACE_FRAMES[new_ch]
        return new_ch, np.arctan(np.sum(
            q_vec * nf[:, :, 0], axis=1
        ) / z), np.arctan(np.sum(q_vec * nf[:, :, 1], axis=1) / z)

    def canonicalize_params(
        self, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Wrap periodic chart parameters ``(u, v)`` into the canonical chart domain.
        """
        a_d = float(self.param_domain[0])
        out = []
        for arr, per in ((u, self.param_periods[0]), (v, self.param_periods[1])):
            val = np.asarray(arr, dtype=np.float64).copy()
            if per is not None:
                val = a_d + np.mod(val - a_d, per)
                val = np.where(val >= a_d + per, a_d, val)
            out.append(val)
        return out[0], out[1]

    def canonicalize_chart_params(
        self, charts: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map ``(charts, u, v)`` into canonical chart indices and domains."""
        ch_o = np.asarray(charts, dtype=np.int64).copy()
        u_o, v_o = self.canonicalize_params(u, v)
        if self.kind == "star":
            a_d, b_d = self.param_domain
            out_c = (u_o < a_d) | (u_o > b_d) | (v_o < a_d) | (v_o > b_d)
            if out_c.any():
                ch_o[out_c], u_o[out_c], v_o[out_c] = self._rechart_star(
                    ch_o[out_c], u_o[out_c], v_o[out_c]
                )
        return ch_o, u_o, v_o

    def clip_params_to_box(
        self, u: float, v: float, box: np.ndarray
    ) -> tuple[float, float]:
        """Map ``(u, v)`` into panel box ``[u0, u1] x [v0, v1]`` respecting
        periodicity."""
        res = []
        for val, lo, hi, per in (
            (u, float(box[0]), float(box[1]), self.param_periods[0]),
            (v, float(box[2]), float(box[3]), self.param_periods[1])
        ):
            w = 0.5 * (lo + hi) + (
                (float(val) - 0.5 * (lo + hi) + 0.5 * per) % per - 0.5 * per
            ) if per is not None else float(val)
            res.append(float(np.clip(w, lo, hi)))
        return res[0], res[1]

    def ensure_samples(self, spacing: float) -> None:
        """Build a surface sample cloud with maximum spacing at most *spacing*."""
        if self._sample_tree is not None and self._sample_spacing <= spacing * 1.001:
            return
        a, b = self.param_domain
        probe = a + (b - a) * (np.arange(32, dtype=np.float64) + 0.5) / 32.0
        pu, pv = np.meshgrid(probe, probe, indexing="ij")
        pu_f, pv_f = pu.ravel(), pv.ravel()
        per_u, per_v = self.param_periods
        all_u, all_c = [], []
        for ch in range(self.n_charts):
            jet = self.eval_jet(np.full(len(pu_f), ch, dtype=np.int64), pu_f, pv_f)
            nu = max(
                4,
                math.ceil((b - a) * float(np.max(np.linalg.norm(
                    jet[:, 1, :], axis=1
                ))) / spacing) + int(per_u is None)
            )
            nv = max(
                4,
                math.ceil((b - a) * float(np.max(np.linalg.norm(
                    jet[:, 2, :], axis=1
                ))) / spacing) + int(per_v is None)
            )
            uu = (
                a + (b - a) * np.arange(nu) / float(nu) if per_u is not None
                else np.linspace(a, b, nu)
            )
            vv = (
                a + (b - a) * np.arange(nv) / float(nv) if per_v is not None
                else np.linspace(a, b, nv)
            )
            gu, gv = np.meshgrid(uu, vv, indexing="ij")
            all_u.append(np.stack([gu.ravel(), gv.ravel()], axis=1))
            all_c.append(np.full(nu * nv, ch, dtype=np.int64))
        self._sample_params = np.concatenate(all_u, axis=0)
        self._sample_charts = np.concatenate(all_c, axis=0)
        self._sample_points = self.eval_jet(
            self._sample_charts, self._sample_params[:, 0], self._sample_params[:, 1]
        )[:, 0, :].copy()
        self._sample_tree = cKDTree(self._sample_points)
        self._sample_spacing = float(spacing)

    def _newton_batch(
        self, points: np.ndarray, charts: np.ndarray, u_init: np.ndarray,
        v_init: np.ndarray, *,
        max_iter: int = 60, use_rounding_slack: bool = True,
        abs_eigenvalue_step: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(points, dtype=np.float64)
        ch, u, v = np.asarray(charts, dtype=np.int64).copy(), np.asarray(
            u_init, dtype=np.float64
        ).copy(), np.asarray(v_init, dtype=np.float64).copy()
        m = len(x)
        if m == 0:
            return u, v, np.zeros((0, 6, 3), dtype=np.float64)
        if self.kind != "callable":
            cr = newton_batch_compiled(
                self, x, ch, u, v, max_iter=max_iter,
                use_rounding_slack=use_rounding_slack,
                abs_eigenvalue_step=abs_eigenvalue_step,
            )
            if cr is not None:
                return cr

        jet = self.eval_jet(ch, u, v)
        d2, active, c_norm = np.sum(
            (x - jet[:, 0, :]) ** 2, axis=1
        ), np.ones(m, dtype=bool), float(np.linalg.norm(self.center))
        for _ in range(max_iter):
            idx = np.flatnonzero(active)
            if len(idx) == 0:
                break
            r, xu, xv = x[idx] - jet[idx, 0, :], jet[idx, 1, :], jet[idx, 2, :]
            g1, g2 = np.sum(r * xu, axis=1), np.sum(r * xv, axis=1)
            e11, e12, e22 = np.sum(
                xu * xu, axis=1
            ), np.sum(xu * xv, axis=1), np.sum(xv * xv, axis=1)
            a11, a12, a22 = e11 - np.sum(r * jet[idx, 3, :], axis=1), e12 - np.sum(
                r * jet[idx, 4, :], axis=1
            ), e22 - np.sum(r * jet[idx, 5, :], axis=1)
            if not abs_eigenvalue_step:
                det, det_e = a11 * a22 - a12 * a12, np.maximum(
                    e11 * e22 - e12 * e12, 1.0e-300
                )
                good = (a11 > 0.0) & (det > 1.0e-3 * det_e)
                h11, h12, h22, hdet = np.where(good, a11, e11), np.where(
                    good, a12, e12
                ), np.where(good, a22, e22), np.where(good, det, det_e)
                du, dv = (h22 * g1 - h12 * g2) / hdet, (h11 * g2 - h12 * g1) / hdet
            else:
                du, dv = _solve_2x2_metric_abs_eig_step(
                    a11, a12, a22, e11, e12, e22, g1, g2
                )
            step_sz = np.sqrt(du * du * e11 + dv * dv * e22)
            small = step_sz < 1.0e-15
            if small.any():
                active[idx[small]] = False
                keep = ~small
                idx, du, dv, step_sz = idx[keep], du[keep], dv[keep], step_sz[keep]
                if len(idx) == 0:
                    break
            t_step = np.minimum(
                1.0, 0.4 / np.maximum(np.maximum(np.abs(du), np.abs(dv)), 1.0e-300)
            ) if abs_eigenvalue_step else np.ones(len(idx))
            accepted = np.zeros(len(idx), dtype=bool)
            cand_u, cand_v, cand_jet, cand_d2 = (
                u[idx].copy(), v[idx].copy(), jet[idx].copy(), d2[idx].copy()
            )
            eps_c = np.full(len(idx), -1.0)
            for _ls in range(30):
                rem = np.flatnonzero(~accepted)
                if len(rem) == 0:
                    break
                gi = idx[rem]
                tu, tv = u[gi] + t_step[rem] * du[rem], v[gi] + t_step[rem] * dv[rem]
                if self.kind == "callable":
                    a_d, b_d = self.param_domain
                    pu, pv = self.param_periods
                    tu = (
                        a_d + np.mod(tu - a_d, pu) if pu is not None
                        else np.clip(tu, a_d, b_d)
                    )
                    tv = (
                        a_d + np.mod(tv - a_d, pv) if pv is not None
                        else np.clip(tv, a_d, b_d)
                    )
                t_jet = self.eval_jet(ch[gi], tu, tv)
                q2, d2_old = np.sum((x[gi] - t_jet[:, 0, :]) ** 2, axis=1), d2[gi]
                if use_rounding_slack:
                    ok = q2 <= d2_old
                    ns = np.flatnonzero(~ok)
                    if len(ns) > 0:
                        ns_r = rem[ns]
                        if (eps_c[ns_r] < 0.0).any():
                            u_mx = float(np.max(np.maximum(
                                np.abs(u[gi[ns]]), np.abs(v[gi[ns]])
                            ) + np.maximum(np.abs(du[ns_r]), np.abs(dv[ns_r]))))
                            lo_eta = _UNIT_ROUNDING * (8.0 * np.linalg.norm(
                                t_jet[ns, 0, :], axis=1
                            ) - 7.0 * c_norm)
                            fast_ok = (lo_eta > 0.0) & (
                                q2[ns] <= d2_old[ns]
                                + position_rounding_slack(
                                    d2_old[ns],
                                    float(np.max(np.maximum(lo_eta, 0.0)))
                                )
                            )
                            eps_c[ns_r] = position_rounding_slack(
                                d2_old[ns], self.position_rounding_bound(u_mx)
                            )
                            ok[ns] = fast_ok | (q2[ns] <= d2_old[ns] + eps_c[ns_r])
                        else:
                            ok[ns] = q2[ns] <= d2_old[ns] + eps_c[ns_r]
                else:
                    ok = q2 <= d2_old * (1.0 + 1.0e-13) + 1.0e-31
                if ok.any():
                    ok_r = rem[ok]
                    accepted[ok_r] = True
                    cand_u[ok_r], cand_v[ok_r] = tu[ok], tv[ok]
                    cand_jet[ok_r], cand_d2[ok_r] = t_jet[ok], q2[ok]
                t_step[rem[~ok]] *= 0.5
            active[idx[~accepted]] = False
            if accepted.any():
                ai = idx[accepted]
                u[ai], v[ai], jet[ai], d2[ai] = (
                    cand_u[accepted], cand_v[accepted], cand_jet[accepted],
                    cand_d2[accepted]
                )
                active[ai[(t_step[accepted] * step_sz[accepted]) < 3.0e-15]] = False
        return u, v, jet

    def find_foot_points(
        self, points: np.ndarray, *, sample_spacing: float = 0.05,
        tol_miss: float = _DEFAULT_SIDEWAYS_MISS_LIMIT,
        use_rounding_slack: bool = True, enable_saddle_recovery: bool = True,
    ) -> FootSearchResult:
        """Project *points* onto the nearest boundary foot point with sideways-miss
        audit."""
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        m = len(pts)
        if m == 0:
            return FootSearchResult(
                np.zeros(0), np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(
                    0, dtype=np.int64
                ),
                np.zeros((0, 2)), np.zeros(0), np.zeros(0, dtype=np.int8), 0.0, 0,
            )
        self.ensure_samples(sample_spacing)
        assert (
            self._sample_tree is not None and self._sample_charts is not None
            and self._sample_params is not None
        )
        _, nearest = self._sample_tree.query(
            pts, workers=effective_cpu_threads() if m >= 4096 else 1
        )
        ch, u0, v0 = self._sample_charts[nearest].copy(), self._sample_params[
            nearest, 0
        ].copy(), self._sample_params[nearest, 1].copy()
        u, v, jet = self._newton_batch(
            pts, ch, u0, v0, max_iter=60, use_rounding_slack=use_rounding_slack
        )
        normals, _ = self.eval_normals_and_area(jet)
        r_vec = pts - jet[:, 0, :]
        signed_out = np.sum(r_vec * normals, axis=1)
        depth, miss = -signed_out, np.linalg.norm(
            r_vec - signed_out[:, None] * normals, axis=1
        )
        status = np.zeros(m, dtype=np.int8)

        bad = np.flatnonzero(miss > tol_miss)
        if len(bad) > 0 and enable_saddle_recovery:
            b_ch, b_u, b_v, b_pts, still = (
                ch[bad].copy(), u0[bad].copy(), v0[bad].copy(), pts[bad],
                np.arange(len(bad))
            )
            for _ in range(8):
                if len(still) == 0:
                    break
                bu, bv, bjet = self._newton_batch(
                    b_pts[still], b_ch[still], b_u[still], b_v[still], max_iter=25,
                    use_rounding_slack=use_rounding_slack, abs_eigenvalue_step=True
                )
                bn, _ = self.eval_normals_and_area(bjet)
                br = b_pts[still] - bjet[:, 0, :]
                bs = np.sum(br * bn, axis=1)
                bm = np.linalg.norm(br - bs[:, None] * bn, axis=1)
                fixed = bm <= tol_miss
                if fixed.any():
                    gf = bad[still[fixed]]
                    ch[gf] = b_ch[still[fixed]]
                    u[gf], v[gf], jet[gf] = bu[fixed], bv[fixed], bjet[fixed]
                    normals[gf], depth[gf] = bn[fixed], -bs[fixed]
                    miss[gf], status[gf] = bm[fixed], 1
                rem = ~fixed
                b_u[still[rem]], b_v[still[rem]] = bu[rem], bv[rem]
                still = still[rem]
                if len(still) > 0 and self.kind == "star":
                    oc = np.maximum(np.abs(b_u[still]), np.abs(b_v[still])) > 0.8
                    if oc.any():
                        rc = still[oc]
                        b_ch[rc], b_u[rc], b_v[rc] = self._rechart_star(
                            b_ch[rc], b_u[rc], b_v[rc]
                        )
            if len(still) > 0:
                status[bad[still]] = 2
        elif len(bad) > 0:
            status[bad] = 2

        ch, u, v = self.canonicalize_chart_params(ch, u, v)
        return FootSearchResult(
            depth, jet[:, 0, :].copy(), normals, ch, np.stack([u, v], axis=1), miss,
            status, float(np.max(miss)), int(np.sum(status == 2))
        )

    def eval_inside_indicator(
        self, points: np.ndarray, *, sample_spacing: float = 0.05
    ) -> np.ndarray:
        """Return a fast signed inside indicator (``>= 0`` inside, ``< 0`` outside).
        """
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if len(pts) == 0:
            return np.zeros(0, dtype=np.float64)
        if self._inside_fn is not None:
            return np.asarray(self._inside_fn(pts), dtype=np.float64).reshape(-1)
        if self.kind == "star":
            y = (pts - self.center[None, :]) @ self._linear_map_inv.T
            rho = np.linalg.norm(y, axis=1)
            w = y / np.where(rho > 1.0e-300, rho, 1.0)[:, None]
            if len(self.coefficients) == 1 and int(self.exponents[0].sum()) == 0:
                r_val = np.full(len(pts), float(self.coefficients[0]))
            else:
                r_val = np.zeros(len(pts))
                for coeff, ex in zip(self.coefficients, self.exponents, strict=True):
                    term = np.full(len(pts), float(coeff))
                    for ax in range(3):
                        if int(ex[ax]) > 0:
                            term = term * (w[:, ax] ** int(ex[ax]))
                    r_val += term
            return np.where(rho > 1.0e-300, r_val - rho, r_val)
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
        if self._chart_lengths is not None:
            return self._chart_lengths
        a, b = self.param_domain
        g = a + (b - a) * (np.arange(
            n_sample, dtype=np.float64
        ) + 0.5) / float(n_sample)
        gu, gv = np.meshgrid(g, g, indexing="ij")
        gu_f, gv_f = gu.ravel(), gv.ravel()
        lengths = np.zeros((self.n_charts, 2), dtype=np.float64)
        for ch in range(self.n_charts):
            jet = self.eval_jet(np.full(len(gu_f), ch, dtype=np.int64), gu_f, gv_f)
            lengths[ch, 0] = float(np.mean(np.linalg.norm(
                jet[:, 1, :], axis=1
            ))) * (b - a)
            lengths[ch, 1] = float(np.mean(np.linalg.norm(
                jet[:, 2, :], axis=1
            ))) * (b - a)
        self._chart_lengths = lengths
        return lengths

    def panel_side_lengths(
        self, charts: np.ndarray, boxes: np.ndarray
    ) -> np.ndarray:
        """Return panel side estimates ``L`` over ``7 x 7`` points per panel."""
        n_pan = len(charts)
        if n_pan == 0:
            return np.zeros(0, dtype=np.float64)
        g7 = np.linspace(0.0, 1.0, 7)
        gu, gv = np.meshgrid(g7, g7, indexing="ij")
        du, dv = boxes[:, 1] - boxes[:, 0], boxes[:, 3] - boxes[:, 2]
        jet = self.eval_jet(
            np.repeat(charts, 49),
            (boxes[:, 0:1] + du[:, None] * gu.ravel()[None, :]).ravel(),
            (boxes[:, 2:3] + dv[:, None] * gv.ravel()[None, :]).ravel()
        )
        return np.maximum(
            np.linalg.norm(jet[:, 1, :], axis=1).reshape(n_pan, 49).max(axis=1) * du,
            np.linalg.norm(jet[:, 2, :], axis=1).reshape(n_pan, 49).max(axis=1) * dv
        )

    def build_panel_mesh(
        self, charts: np.ndarray, boxes: np.ndarray, order: int = 16,
        levels: np.ndarray | None = None
    ) -> SurfacePanelMesh:
        """Assemble tensor-product Gauss--Legendre nodes, normals, and weights on
        panels."""
        ch, box = np.asarray(charts, dtype=np.int64).reshape(-1), np.asarray(
            boxes, dtype=np.float64
        ).reshape(-1, 4)
        n_pan, p = len(ch), int(order)
        g_1d, w_1d = _cached_leggauss(p)
        gu, gv = np.meshgrid(g_1d, g_1d, indexing="ij")
        hu, hv = 0.5 * (box[:, 1] - box[:, 0]), 0.5 * (box[:, 3] - box[:, 2])
        u0, v0 = 0.5 * (box[:, 0] + box[:, 1]), 0.5 * (box[:, 2] + box[:, 3])
        jet = self.eval_jet(
            np.repeat(ch, p * p),
            (u0[:, None] + hu[:, None] * gu.ravel()[None, :]).ravel(),
            (v0[:, None] + hv[:, None] * gv.ravel()[None, :]).ravel()
        )
        normals, area = self.eval_normals_and_area(jet)
        lvl = np.zeros(n_pan, dtype=np.int64) if levels is None else np.asarray(
            levels, dtype=np.int64
        ).reshape(n_pan)
        return SurfacePanelMesh(
            self, ch, box, p, jet[:, 0, :].reshape(
                n_pan, p * p, 3
            ), normals.reshape(n_pan, p * p, 3),
            area.reshape(
                n_pan, p * p
            ) * (hu * hv)[:, None] * np.outer(w_1d, w_1d).ravel()[None, :],
            self.panel_side_lengths(ch, box), lvl,
        )

    def build_base_panels(
        self, panel_side: float, order: int = 16
    ) -> SurfacePanelMesh:
        """Build base surface panels of mean side at most *panel_side*."""
        lengths, (a, b) = self.chart_mean_lengths(), self.param_domain
        ch_l, box_l = [], []
        for ch in range(self.n_charts):
            mu = max(2, math.ceil(float(lengths[ch, 0]) / panel_side - 1.0e-9))
            mv = max(2, math.ceil(float(lengths[ch, 1]) / panel_side - 1.0e-9))
            ue, ve = np.linspace(a, b, mu + 1), np.linspace(a, b, mv + 1)
            for i in range(mu):
                for j in range(mv):
                    ch_l.append(ch)
                    box_l.append((
                        float(ue[i]), float(ue[i + 1]), float(ve[j]),
                        float(ve[j + 1])
                    ))
        return self.build_panel_mesh(
            np.asarray(ch_l, dtype=np.int64), np.asarray(box_l, dtype=np.float64),
            order=order
        )

    def geometry_fingerprint(self) -> str:
        """Return a SHA-256 content fingerprint of this surface's geometry."""
        h = hashlib.sha256()
        h.update(self.kind.encode("utf-8"))
        for arr in (
            self.center, self.linear_map, self.exponents, self.coefficients,
            self.fourier_coeffs
        ):
            c_a = np.ascontiguousarray(arr)
            h.update(str(c_a.shape).encode("ascii") + b":" + c_a.tobytes())
        h.update(np.float64(self.orientation_sign).tobytes())
        if self._fingerprint_bytes:
            h.update(b":cb:" + self._fingerprint_bytes)
        elif self.kind == "callable":
            a, b = self.param_domain
            gl7, _ = np.polynomial.legendre.leggauss(7)
            s7 = 0.5 * (b - a) * gl7 + 0.5 * (a + b)
            gu, gv = np.meshgrid(s7, s7, indexing="ij")
            for ch in range(self.n_charts):
                h.update(np.ascontiguousarray(self.eval_jet(
                    np.full(49, ch, dtype=np.int64), gu.ravel(), gv.ravel()
                )[:, :3, :]).tobytes())
        return h.hexdigest()


@dataclass(frozen=True)
class SurfacePanelMesh:
    """Tensor-product Gauss--Legendre panel discretization of a smooth 3D surface."""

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
        return int(self.nodes.shape[0] * self.nodes.shape[1])

    def subdivide(self, split_mask: np.ndarray) -> SurfacePanelMesh:
        """Return a panel mesh with panels where *split_mask* is True quartered."""
        mask = np.asarray(split_mask, dtype=bool).reshape(self.n_panels)
        if not mask.any():
            return self
        keep = ~mask
        s_ch, s_box, s_lvl = (
            self.charts[mask], self.boxes[mask], self.levels[mask] + 1
        )
        um, vm = 0.5 * (s_box[:, 0] + s_box[:, 1]), 0.5 * (s_box[:, 2] + s_box[:, 3])
        quarters = (
            (s_box[:, 0], um, s_box[:, 2], vm), (um, s_box[:, 1], s_box[:, 2], vm),
            (s_box[:, 0], um, vm, s_box[:, 3]), (um, s_box[:, 1], vm, s_box[:, 3])
        )
        return self.surface.build_panel_mesh(
            np.concatenate([self.charts[keep], np.tile(s_ch, 4)]),
            np.concatenate([
                self.boxes[keep], *[np.stack(q, axis=1) for q in quarters]
            ]),
            order=self.order, levels=np.concatenate([
                self.levels[keep], np.tile(s_lvl, 4)
            ]),
        )

    def panel_fingerprint(self) -> str:
        """Return a SHA-256 content fingerprint of this panel mesh and surface."""
        h = hashlib.sha256()
        h.update(
            f"{
                self.surface.geometry_fingerprint()
            }:{int(self.order)}:{int(self.n_panels)}:".encode("ascii")
        )
        for arr in (self.charts, self.boxes, self.nodes, self.normals):
            c_a = np.ascontiguousarray(arr)
            h.update(str(c_a.shape).encode("ascii") + b":" + c_a.tobytes())
        return h.hexdigest()
