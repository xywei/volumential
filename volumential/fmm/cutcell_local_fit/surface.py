# SPDX-License-Identifier: MIT
"""Parametric 3D surfaces, rounding-aware foot search, and panel meshes.

Implements 6-chart gnomonic star-shaped surfaces and doubly periodic
Fourier surfaces with analytical jets, float64 position rounding bounds,
rounding-aware Newton nearest-foot search with absolute-eigenvalue Hessian
recovery, and tensor-product Gauss--Legendre surface panel meshes.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.cutcell_local_fit._geom_kernels import (
    effective_cpu_threads,
    eval_jet_compiled,
    newton_batch_compiled,
)
from volumential.fmm.cutcell_local_fit.basis import (
    _CUBE_FACE_FRAMES,
    _DEFAULT_SIDEWAYS_MISS_LIMIT,
    _UNIT_ROUNDING,
    _cached_leggauss,
)


def position_rounding_slack(d2: np.ndarray | float, eta_x: float) -> np.ndarray:
    """Return twice the float64 rounding bound on a squared distance ``d2``.

    Implements the rounding-aware Newton acceptance slack

    .. math::

       \\varepsilon = 2.02 \\left[2 \\eta_x s + \\eta_x^2 + 6 u (s +
       \\eta_x)^2\\right],
       \\qquad
       s = \\sqrt{d^2} (1 + 4u) + \\eta_x,
       \\qquad
       u = 2^{-53}.

    Parameters
    ----------
    d2:
        Non-negative squared distance(s).
    eta_x:
        Upper bound on the floating-point rounding error of the computed
        surface point.

    Returns
    -------
    numpy.ndarray
        Acceptance slack array matching ``np.asarray(d2)``.
    """
    d2_arr = np.maximum(np.asarray(d2, dtype=np.float64), 0.0)
    s = np.sqrt(d2_arr) * (1.0 + 4.0 * _UNIT_ROUNDING) + float(eta_x)
    return 2.02 * (
        2.0 * eta_x * s + eta_x * eta_x + 6.0 * _UNIT_ROUNDING * (s + eta_x) ** 2
    )


@dataclass(frozen=True)
class FootSearchResult:
    """Result of nearest-boundary foot-point projection for a batch of points."""

    #: Signed depth (positive inside the body, negative outside), shape ``(m,)``.
    depth: np.ndarray
    #: Nearest boundary foot points, shape ``(m, 3)``.
    foot: np.ndarray
    #: Outward unit surface normals at the foot points, shape ``(m, 3)``.
    normal: np.ndarray
    #: Chart index for each foot point, shape ``(m,)``.
    chart: np.ndarray
    #: Chart parameters ``(u, v)`` for each foot point, shape ``(m, 2)``.
    params: np.ndarray
    #: Tangential sideways miss ``||(x - foot) - ((x - foot).n) n||_2``, shape
    #: ``(m,)``.
    sideways_miss: np.ndarray
    #: Solver status (0 primary Newton converged, 1 recovered, 2 flagged).
    status: np.ndarray
    #: Maximum sideways miss over the batch.
    max_miss: float
    #: Count of points with status == 2 (miss above threshold).
    n_flagged: int


class ParametricSurface3D:
    """Closed smooth 3D surface defined by explicit parametric charts.

    Supports two smooth chart families:

    - ``kind="star"``: star-shaped surface
      :math:`x = c + M r(\\omega) \\omega` for :math:`\\omega \\in S^2` on six
      gnomonic cube-face charts :math:`(u, v) \\in [-\\pi/4, \\pi/4]^2`, with
      polynomial radial profile :math:`r(\\omega) = \\sum_i c_i \\omega_x^{e_1}
      \\omega_y^{e_2} \\omega_z^{e_3}`.
    - ``kind="fourier"``: doubly periodic torus-like surface on one chart
      :math:`(u, v) \\in [0, 2\\pi)^2` given by a finite 2D trigonometric sum.
    """

    def __init__(
        self,
        *,
        kind: Literal["star", "fourier"],
        name: str = "",
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        linear_map: np.ndarray | None = None,
        exponents: np.ndarray | None = None,
        coefficients: np.ndarray | None = None,
        fourier_coeffs: np.ndarray | None = None,
    ) -> None:
        self.kind: Literal["star", "fourier"] = kind
        self.name = name
        self.center = np.asarray(center, dtype=np.float64).reshape(3)
        self.linear_map = (
            np.eye(3, dtype=np.float64)
            if linear_map is None
            else np.asarray(linear_map, dtype=np.float64).reshape(3, 3)
        )
        self._linear_map_inv = np.linalg.inv(self.linear_map)
        self._active_fourier_modes: list[
            tuple[int, int, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
        ] = []
        if kind == "star":
            if exponents is None or coefficients is None:
                raise ValueError("star surface requires exponents and coefficients")
            self.exponents = np.asarray(exponents, dtype=np.int64).reshape(-1, 3)
            self.coefficients = np.asarray(coefficients, dtype=np.float64).reshape(
                -1
            )
            self.fourier_coeffs = np.zeros((1, 1, 4, 3), dtype=np.float64)
            self.n_charts = 6
            self.param_domain = (-0.25 * math.pi, 0.25 * math.pi)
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
                                m,
                                n,
                                blk[0].copy(),
                                blk[1].copy(),
                                blk[2].copy(),
                                blk[3].copy(),
                            )
                        )
            self.exponents = np.zeros((1, 3), dtype=np.int64)
            self.coefficients = np.ones(1, dtype=np.float64)
            self.n_charts = 1
            self.param_domain = (0.0, 2.0 * math.pi)
            self.param_periods = (2.0 * math.pi, 2.0 * math.pi)
        else:
            raise ValueError(f"unsupported surface kind {kind!r}")

        self.orientation_sign = 1.0
        self._chart_lengths: np.ndarray | None = None
        self._sample_points: np.ndarray | None = None
        self._sample_charts: np.ndarray | None = None
        self._sample_params: np.ndarray | None = None
        self._sample_tree: cKDTree | None = None
        self._sample_spacing: float = math.inf

        # Calibrate outward normal orientation and compute volume/area
        init_mesh = self.build_base_panels(panel_side=0.18, order=6)
        signed_vol = float(
            np.sum(
                np.sum(init_mesh.nodes * init_mesh.normals, axis=2)
                * init_mesh.weights
            )
            / 3.0
        )
        if signed_vol < 0.0:
            self.orientation_sign = -1.0
        self.volume = abs(signed_vol)
        self.area = float(np.sum(init_mesh.weights))
        self.max_abs_coord = float(np.max(np.abs(init_mesh.nodes)))

    @classmethod
    def from_star(
        cls,
        exponents: Sequence[Sequence[int]],
        coefficients: Sequence[float],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        linear_map: np.ndarray | None = None,
        *,
        name: str = "",
    ) -> ParametricSurface3D:
        """Construct a star-shaped parametric surface."""
        return cls(
            kind="star",
            name=name,
            center=center,
            linear_map=linear_map,
            exponents=np.asarray(exponents, dtype=np.int64),
            coefficients=np.asarray(coefficients, dtype=np.float64),
        )

    @classmethod
    def from_fourier_modes(
        cls,
        modes: Sequence[tuple[int, int, Sequence[float], Sequence[float]]],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        scale: float = 1.0,
        rotation: np.ndarray | None = None,
        *,
        name: str = "",
    ) -> ParametricSurface3D:
        """Build a doubly periodic Fourier surface from ``(m, n, C, S)`` modes."""
        norm_modes: list[tuple[int, int, np.ndarray, np.ndarray]] = []
        for m_in, n_in, c_vec, s_vec in modes:
            c_arr = np.asarray(c_vec, dtype=np.float64)
            s_arr = np.asarray(s_vec, dtype=np.float64)
            m_val, n_val = int(m_in), int(n_in)
            if m_val < 0:
                m_val, n_val, s_arr = -m_val, -n_val, -s_arr
            norm_modes.append((m_val, n_val, c_arr, s_arr))
        max_m = max(item[0] for item in norm_modes)
        max_n = max(abs(item[1]) for item in norm_modes)
        coeffs = np.zeros((max_m + 1, max_n + 1, 4, 3), dtype=np.float64)
        for m, n, c_arr, s_arr in norm_modes:
            sgn = 1.0 if n >= 0 else -1.0
            n_abs = abs(n)
            coeffs[m, n_abs, 0] += c_arr
            coeffs[m, n_abs, 3] -= sgn * c_arr
            coeffs[m, n_abs, 2] += s_arr
            coeffs[m, n_abs, 1] += sgn * s_arr
        coeffs[0, :, 2:] = 0.0
        coeffs[:, 0, 1] = 0.0
        coeffs[:, 0, 3] = 0.0
        rot = (
            np.eye(3, dtype=np.float64)
            if rotation is None
            else np.asarray(rotation, dtype=np.float64)
        )
        coeffs = np.ascontiguousarray(float(scale) * (coeffs @ rot.T))
        return cls(
            kind="fourier",
            name=name,
            center=center,
            fourier_coeffs=coeffs,
        )

    @classmethod
    def from_torus_shape_modes(
        cls,
        shape_modes: dict[tuple[int, int], float],
        center: Sequence[float] | np.ndarray = (0.0, 0.0, 0.0),
        scale: float = 1.0,
        rotation: np.ndarray | None = None,
        *,
        name: str = "",
    ) -> ParametricSurface3D:
        """Construct a wavy torus / stellarator surface (Epstein--Fryklund--Jiang eq.
        4.12).
        """
        modes: list[
            tuple[int, int, tuple[float, float, float], tuple[float, float, float]]
        ] = []
        for (i_idx, j_idx), val in shape_modes.items():
            modes.append(
                (1 - i_idx, j_idx + 1, (val / 2.0, 0.0, 0.0), (0.0, val / 2.0, 0.0))
            )
            modes.append(
                (1 - i_idx, j_idx - 1, (val / 2.0, 0.0, 0.0), (0.0, -val / 2.0, 0.0))
            )
            modes.append((1 - i_idx, j_idx, (0.0, 0.0, 0.0), (0.0, 0.0, val)))
        return cls.from_fourier_modes(
            modes, center=center, scale=scale, rotation=rotation, name=name
        )

    def position_rounding_bound(self, u_max: float) -> float:
        """Return float64 rounding bound :math:`\\eta_x` for ``eval_jet``."""
        if self.kind == "fourier":
            p_arr = self.fourier_coeffs
            nm, nn = p_arr.shape[0], p_arr.shape[1]
            sq_sum = 0.0
            for k in range(3):
                active = np.any(p_arr != 0.0, axis=(2, 3))
                z = np.sum(np.abs(p_arr[:, :, :, k]), axis=2)
                m_grid = np.arange(nm, dtype=np.float64)[:, None]
                n_grid = np.arange(nn, dtype=np.float64)[None, :]
                nt = int(np.sum(active))
                a_sum = float(np.sum(np.where(active, z, 0.0)))
                b_sum = float(
                    np.sum(
                        np.where(active, z * (6.0 + u_max * (m_grid + n_grid)), 0.0)
                    )
                )
                sq_sum += (
                    b_sum + nt * a_sum + a_sum + abs(float(self.center[k]))
                ) ** 2
            return 1.001 * _UNIT_ROUNDING * math.sqrt(sq_sum)

        r_sum = float(np.sum(np.abs(self.coefficients)))
        if len(self.coefficients) == 1 and int(self.exponents[0].sum()) == 0:
            q_sum = 0.0
        else:
            deg_sum = self.exponents.sum(axis=1).astype(np.float64)
            q_sum = float(
                np.sum(
                    np.abs(self.coefficients)
                    * (9.5 * deg_sum + 3.0 + float(len(self.coefficients)))
                )
            )
        abs_m = np.abs(self.linear_map)
        m_bound = math.sqrt(
            float(np.max(abs_m.sum(axis=1))) * float(np.max(abs_m.sum(axis=0)))
        )
        c_norm = float(np.linalg.norm(self.center))
        return (
            1.001
            * _UNIT_ROUNDING
            * (m_bound * (q_sum + 15.2 * r_sum) + m_bound * r_sum + c_norm)
        )

    def eval_jet(
        self,
        charts: np.ndarray,
        u: np.ndarray,
        v: np.ndarray,
    ) -> np.ndarray:
        """Evaluate surface position and first/second derivatives ``(m, 6, 3)``.

        Returns ``J[:, 0..5, :] = [X, X_u, X_v, X_uu, X_uv, X_vv]``.
        """
        ch = np.asarray(charts, dtype=np.int64).reshape(-1)
        u_arr = np.asarray(u, dtype=np.float64).reshape(-1)
        v_arr = np.asarray(v, dtype=np.float64).reshape(-1)
        n_pts = len(u_arr)
        if n_pts == 0:
            return np.zeros((0, 6, 3), dtype=np.float64)

        if n_pts >= 16:
            compiled_jet = eval_jet_compiled(self, ch, u_arr, v_arr)
            if compiled_jet is not None:
                return compiled_jet

        jet = np.zeros((n_pts, 6, 3), dtype=np.float64)

        if self.kind == "fourier":
            p_arr = self.fourier_coeffs
            nm, nn = p_arr.shape[0], p_arr.shape[1]
            m_idx = np.arange(nm, dtype=np.float64)
            n_idx = np.arange(nn, dtype=np.float64)
            mu = u_arr[:, None] * m_idx[None, :]
            nv = v_arr[:, None] * n_idx[None, :]
            cm, sm = np.cos(mu), np.sin(mu)
            cn, sn = np.cos(nv), np.sin(nv)
            for m, n, a_c, b_c, g_c, d_c in self._active_fourier_modes:
                c_m, s_m = cm[:, m : m + 1], sm[:, m : m + 1]
                c_n, s_n = cn[:, n : n + 1], sn[:, n : n + 1]
                p_val = a_c * c_m + g_c * s_m
                q_val = b_c * c_m + d_c * s_m
                pu = m * (g_c * c_m - a_c * s_m)
                qu = m * (d_c * c_m - b_c * s_m)
                jet[:, 0, :] += p_val * c_n + q_val * s_n
                jet[:, 1, :] += pu * c_n + qu * s_n
                jet[:, 2, :] += n * (q_val * c_n - p_val * s_n)
                jet[:, 3, :] -= (m * m) * (p_val * c_n + q_val * s_n)
                jet[:, 4, :] += n * (qu * c_n - pu * s_n)
                jet[:, 5, :] -= (n * n) * (p_val * c_n + q_val * s_n)
            jet[:, 0, :] += self.center[None, :]
            return jet

        # Star-shaped surface on 6 gnomonic cube-face charts
        a = np.tan(u_arr)
        b = np.tan(v_arr)
        a1 = 1.0 + a * a
        b1 = 1.0 + b * b
        a2 = 2.0 * a * a1
        b2 = 2.0 * b * b1
        qi = 1.0 / np.sqrt(1.0 + a * a + b * b)
        q3 = qi * qi * qi
        q5 = q3 * qi * qi

        frames = _CUBE_FACE_FRAMES[ch]  # (n_pts, 3, 3)
        e1 = frames[:, :, 0]
        e2 = frames[:, :, 1]
        e3 = frames[:, :, 2]
        p_vec = a[:, None] * e1 + b[:, None] * e2 + e3
        wa = e1 * qi[:, None] - (a * q3)[:, None] * p_vec
        wb = e2 * qi[:, None] - (b * q3)[:, None] * p_vec
        waa = (
            (-2.0 * a * q3)[:, None] * e1
            - q3[:, None] * p_vec
            + (3.0 * a * a * q5)[:, None] * p_vec
        )
        wbb = (
            (-2.0 * b * q3)[:, None] * e2
            - q3[:, None] * p_vec
            + (3.0 * b * b * q5)[:, None] * p_vec
        )
        wab = (
            (-b * q3)[:, None] * e1
            - (a * q3)[:, None] * e2
            + (3.0 * a * b * q5)[:, None] * p_vec
        )
        w0 = p_vec * qi[:, None]
        w_u = wa * a1[:, None]
        w_v = wb * b1[:, None]
        w_uu = waa * (a1 * a1)[:, None] + wa * a2[:, None]
        w_uv = wab * (a1 * b1)[:, None]
        w_vv = wbb * (b1 * b1)[:, None] + wb * b2[:, None]

        r = np.zeros(n_pts, dtype=np.float64)
        grad_r = np.zeros((n_pts, 3), dtype=np.float64)
        hess_r = np.zeros((n_pts, 3, 3), dtype=np.float64)
        if len(self.coefficients) == 1 and int(self.exponents[0].sum()) == 0:
            r[:] = self.coefficients[0]
        else:
            max_exp = int(self.exponents.max())
            pows = np.ones((n_pts, 3, max(max_exp + 1, 3)), dtype=np.float64)
            for pw in range(1, max_exp + 1):
                pows[:, :, pw] = pows[:, :, pw - 1] * w0
            for term_idx, coeff in enumerate(self.coefficients):
                ex = self.exponents[term_idx]
                f0 = np.empty((n_pts, 3), dtype=np.float64)
                f1 = np.zeros((n_pts, 3), dtype=np.float64)
                f2 = np.zeros((n_pts, 3), dtype=np.float64)
                for ax in range(3):
                    e = int(ex[ax])
                    f0[:, ax] = pows[:, ax, e]
                    if e > 0:
                        f1[:, ax] = e * pows[:, ax, e - 1]
                    if e > 1:
                        f2[:, ax] = e * (e - 1) * pows[:, ax, e - 2]
                r += coeff * f0[:, 0] * f0[:, 1] * f0[:, 2]
                grad_r[:, 0] += coeff * f1[:, 0] * f0[:, 1] * f0[:, 2]
                grad_r[:, 1] += coeff * f0[:, 0] * f1[:, 1] * f0[:, 2]
                grad_r[:, 2] += coeff * f0[:, 0] * f0[:, 1] * f1[:, 2]
                hess_r[:, 0, 0] += coeff * f2[:, 0] * f0[:, 1] * f0[:, 2]
                hess_r[:, 1, 1] += coeff * f0[:, 0] * f2[:, 1] * f0[:, 2]
                hess_r[:, 2, 2] += coeff * f0[:, 0] * f0[:, 1] * f2[:, 2]
                h01 = coeff * f1[:, 0] * f1[:, 1] * f0[:, 2]
                h02 = coeff * f1[:, 0] * f0[:, 1] * f1[:, 2]
                h12 = coeff * f0[:, 0] * f1[:, 1] * f1[:, 2]
                hess_r[:, 0, 1] += h01
                hess_r[:, 1, 0] += h01
                hess_r[:, 0, 2] += h02
                hess_r[:, 2, 0] += h02
                hess_r[:, 1, 2] += h12
                hess_r[:, 2, 1] += h12

        ru = np.sum(grad_r * w_u, axis=1)
        rv = np.sum(grad_r * w_v, axis=1)
        ruu = np.sum(grad_r * w_uu, axis=1) + np.einsum(
            "ni,nij,nj->n", w_u, hess_r, w_u
        )
        ruv = np.sum(grad_r * w_uv, axis=1) + np.einsum(
            "ni,nij,nj->n", w_u, hess_r, w_v
        )
        rvv = np.sum(grad_r * w_vv, axis=1) + np.einsum(
            "ni,nij,nj->n", w_v, hess_r, w_v
        )

        y_jet = np.empty((n_pts, 6, 3), dtype=np.float64)
        y_jet[:, 0, :] = r[:, None] * w0
        y_jet[:, 1, :] = ru[:, None] * w0 + r[:, None] * w_u
        y_jet[:, 2, :] = rv[:, None] * w0 + r[:, None] * w_v
        y_jet[:, 3, :] = (
            ruu[:, None] * w0 + 2.0 * ru[:, None] * w_u + r[:, None] * w_uu
        )
        y_jet[:, 4, :] = (
            ruv[:, None] * w0
            + ru[:, None] * w_v
            + rv[:, None] * w_u
            + r[:, None] * w_uv
        )
        y_jet[:, 5, :] = (
            rvv[:, None] * w0 + 2.0 * rv[:, None] * w_v + r[:, None] * w_vv
        )

        jet = y_jet @ self.linear_map.T
        jet[:, 0, :] += self.center[None, :]
        return jet

    def eval_normals_and_area(
        self, jet: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Compute outward unit normals and surface area elements from *jet*."""
        cross = self.orientation_sign * np.cross(jet[:, 1, :], jet[:, 2, :])
        area = np.linalg.norm(cross, axis=1)
        return cross / np.maximum(area[:, None], 1.0e-300), area

    def shape_operator(
        self, chart: int, u: float, v: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return the 3x3 shape operator (positive for a sphere) and unit normal."""
        jet = self.eval_jet(
            np.array([chart], dtype=np.int64),
            np.array([u], dtype=np.float64),
            np.array([v], dtype=np.float64),
        )[0]
        n_vec, _ = self.eval_normals_and_area(jet[None, :, :])
        normal = n_vec[0]
        first = np.array(
            [
                [float(jet[1] @ jet[1]), float(jet[1] @ jet[2])],
                [float(jet[1] @ jet[2]), float(jet[2] @ jet[2])],
            ],
            dtype=np.float64,
        )
        second = -np.array(
            [
                [float(jet[3] @ normal), float(jet[4] @ normal)],
                [float(jet[4] @ normal), float(jet[5] @ normal)],
            ],
            dtype=np.float64,
        )
        tang = np.stack([jet[1], jet[2]], axis=1) @ np.linalg.inv(first)
        return tang @ second @ tang.T, normal

    def _rechart_star(
        self, charts: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Re-express star-surface parameters on the cube face holding each
        direction.
        """
        a = np.tan(u)
        b = np.tan(v)
        frames = _CUBE_FACE_FRAMES[charts]
        q_vec = (
            a[:, None] * frames[:, :, 0]
            + b[:, None] * frames[:, :, 1]
            + frames[:, :, 2]
        )
        dots = q_vec @ _CUBE_FACE_FRAMES[:, :, 2].T  # (m, 6)
        new_ch = np.argmax(dots, axis=1).astype(np.int64)
        z = dots[np.arange(len(charts)), new_ch]
        new_frames = _CUBE_FACE_FRAMES[new_ch]
        new_u = np.arctan(np.sum(q_vec * new_frames[:, :, 0], axis=1) / z)
        new_v = np.arctan(np.sum(q_vec * new_frames[:, :, 1], axis=1) / z)
        return new_ch, new_u, new_v

    def canonicalize_params(
        self, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Wrap periodic chart parameters ``(u, v)`` into the canonical chart domain.

        Uses ``param_periods`` and ``param_domain`` so callers do not need to
        branch on ``kind``. Non-periodic coordinates are returned unchanged.
        """
        u_out = np.asarray(u, dtype=np.float64).copy()
        v_out = np.asarray(v, dtype=np.float64).copy()
        a_dom = float(self.param_domain[0])
        per_u, per_v = self.param_periods
        if per_u is not None:
            u_out = a_dom + np.mod(u_out - a_dom, per_u)
            u_out = np.where(u_out >= a_dom + per_u, a_dom, u_out)
        if per_v is not None:
            v_out = a_dom + np.mod(v_out - a_dom, per_v)
            v_out = np.where(v_out >= a_dom + per_v, a_dom, v_out)
        return u_out, v_out

    def canonicalize_chart_params(
        self, charts: np.ndarray, u: np.ndarray, v: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map ``(charts, u, v)`` into canonical chart indices and domains.

        Wraps periodic coordinates via :meth:`canonicalize_params` and, on
        multi-chart star-shaped surfaces, recharts parameters that walked
        outside ``[-pi/4, pi/4]^2`` onto their containing cube face.
        """
        ch_out = np.asarray(charts, dtype=np.int64).copy()
        u_out, v_out = self.canonicalize_params(u, v)
        if self.n_charts > 1 and self.param_periods == (None, None):
            a_dom, b_dom = self.param_domain
            out_chart = (
                (u_out < a_dom)
                | (u_out > b_dom)
                | (v_out < a_dom)
                | (v_out > b_dom)
            )
            if out_chart.any():
                rc_ch, rc_u, rc_v = self._rechart_star(
                    ch_out[out_chart], u_out[out_chart], v_out[out_chart]
                )
                ch_out[out_chart] = rc_ch
                u_out[out_chart] = rc_u
                v_out[out_chart] = rc_v
        return ch_out, u_out, v_out

    def clip_params_to_box(
        self, u: float, v: float, box: np.ndarray
    ) -> tuple[float, float]:
        """Map ``(u, v)`` into panel box ``[u0, u1] x [v0, v1]`` respecting
        periodicity.

        For periodic axes (where ``param_periods`` is not ``None``), shifts
        the parameter by the integer multiple of its period nearest to the
        panel midpoint before clipping to ``[lo, hi]``, preserving exact signed
        offsets across periodic seams.
        """
        u0, u1, v0, v1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        per_u, per_v = self.param_periods
        if per_u is not None:
            mid_u = 0.5 * (u0 + u1)
            u_val = mid_u + ((float(u) - mid_u + 0.5 * per_u) % per_u - 0.5 * per_u)
        else:
            u_val = float(u)
        if per_v is not None:
            mid_v = 0.5 * (v0 + v1)
            v_val = mid_v + ((float(v) - mid_v + 0.5 * per_v) % per_v - 0.5 * per_v)
        else:
            v_val = float(v)
        return float(np.clip(u_val, u0, u1)), float(np.clip(v_val, v0, v1))

    def ensure_samples(self, spacing: float) -> None:
        """Build a surface sample cloud with maximum spacing at most *spacing*."""
        if self._sample_tree is not None and self._sample_spacing <= spacing * 1.001:
            return
        a, b = self.param_domain
        probe = a + (b - a) * (np.arange(32, dtype=np.float64) + 0.5) / 32.0
        pu, pv = np.meshgrid(probe, probe, indexing="ij")
        pu_f, pv_f = pu.ravel(), pv.ravel()
        all_u: list[np.ndarray] = []
        all_c: list[np.ndarray] = []
        for ch in range(self.n_charts):
            jet = self.eval_jet(np.full(len(pu_f), ch, dtype=np.int64), pu_f, pv_f)
            max_lu = float(np.max(np.linalg.norm(jet[:, 1, :], axis=1)))
            max_lv = float(np.max(np.linalg.norm(jet[:, 2, :], axis=1)))
            nu = max(
                4,
                math.ceil((b - a) * max_lu / spacing) + int(self.kind == "star"),
            )
            nv = max(
                4,
                math.ceil((b - a) * max_lv / spacing) + int(self.kind == "star"),
            )
            if self.kind == "fourier":
                uu = a + (b - a) * np.arange(nu, dtype=np.float64) / float(nu)
                vv = a + (b - a) * np.arange(nv, dtype=np.float64) / float(nv)
            else:
                uu = np.linspace(a, b, nu)
                vv = np.linspace(a, b, nv)
            gu, gv = np.meshgrid(uu, vv, indexing="ij")
            all_u.append(np.stack([gu.ravel(), gv.ravel()], axis=1))
            all_c.append(np.full(nu * nv, ch, dtype=np.int64))
        sample_params = np.concatenate(all_u, axis=0)
        sample_charts = np.concatenate(all_c, axis=0)
        self._sample_params = sample_params
        self._sample_charts = sample_charts
        jet_s = self.eval_jet(
            sample_charts,
            sample_params[:, 0],
            sample_params[:, 1],
        )
        self._sample_points = jet_s[:, 0, :].copy()
        self._sample_tree = cKDTree(self._sample_points)
        self._sample_spacing = float(spacing)

    def _newton_batch(
        self,
        points: np.ndarray,
        charts: np.ndarray,
        u_init: np.ndarray,
        v_init: np.ndarray,
        *,
        max_iter: int = 60,
        use_rounding_slack: bool = True,
        abs_eigenvalue_step: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Run vectorized Newton / absolute-eigenvalue foot search on a batch."""
        x = np.asarray(points, dtype=np.float64)
        ch = np.asarray(charts, dtype=np.int64).copy()
        u = np.asarray(u_init, dtype=np.float64).copy()
        v = np.asarray(v_init, dtype=np.float64).copy()
        m = len(x)
        if m == 0:
            return u, v, np.zeros((0, 6, 3), dtype=np.float64)

        compiled_res = newton_batch_compiled(
            self,
            x,
            ch,
            u,
            v,
            max_iter=max_iter,
            use_rounding_slack=use_rounding_slack,
            abs_eigenvalue_step=abs_eigenvalue_step,
        )
        if compiled_res is not None:
            return compiled_res

        jet = self.eval_jet(ch, u, v)
        diff = x - jet[:, 0, :]
        d2 = np.sum(diff * diff, axis=1)
        active = np.ones(m, dtype=bool)
        c_norm = float(np.linalg.norm(self.center))

        for _ in range(max_iter):
            idx = np.flatnonzero(active)
            if len(idx) == 0:
                break
            r = x[idx] - jet[idx, 0, :]
            xu = jet[idx, 1, :]
            xv = jet[idx, 2, :]
            xuu = jet[idx, 3, :]
            xuv = jet[idx, 4, :]
            xvv = jet[idx, 5, :]

            g1 = np.sum(r * xu, axis=1)
            g2 = np.sum(r * xv, axis=1)
            e11 = np.sum(xu * xu, axis=1)
            e12 = np.sum(xu * xv, axis=1)
            e22 = np.sum(xv * xv, axis=1)
            a11 = e11 - np.sum(r * xuu, axis=1)
            a12 = e12 - np.sum(r * xuv, axis=1)
            a22 = e22 - np.sum(r * xvv, axis=1)
            det = a11 * a22 - a12 * a12
            det_e = np.maximum(e11 * e22 - e12 * e12, 1.0e-300)

            if not abs_eigenvalue_step:
                good = (a11 > 0.0) & (det > 1.0e-3 * det_e)
                h11 = np.where(good, a11, e11)
                h12 = np.where(good, a12, e12)
                h22 = np.where(good, a22, e22)
                hdet = np.where(good, det, det_e)
                du = (h22 * g1 - h12 * g2) / hdet
                dv = (h11 * g2 - h12 * g1) / hdet
            else:
                l1 = np.sqrt(np.maximum(e11, 1.0e-300))
                l2 = e12 / l1
                l3 = np.sqrt(np.maximum(e22 - l2 * l2, 1.0e-300))
                b11 = a11 / e11
                b12 = (a12 / l1 - b11 * l2) / l3
                b22 = (a22 - 2.0 * l2 * a12 / l1 + l2 * l2 * b11) / (l3 * l3)
                th = 0.5 * np.arctan2(2.0 * b12, b11 - b22)
                cq, sq = np.cos(th), np.sin(th)
                la = b11 * cq * cq + 2.0 * b12 * cq * sq + b22 * sq * sq
                lb = b11 * sq * sq - 2.0 * b12 * cq * sq + b22 * cq * cq
                y1 = g1 / l1
                y2 = (g2 - l2 * y1) / l3
                z1 = (cq * y1 + sq * y2) / np.maximum(np.abs(la), 1.0e-9)
                z2 = (cq * y2 - sq * y1) / np.maximum(np.abs(lb), 1.0e-9)
                w1 = cq * z1 - sq * z2
                w2 = sq * z1 + cq * z2
                dv = w2 / l3
                du = (w1 - l2 * dv) / l1

            step_sz = np.sqrt(du * du * e11 + dv * dv * e22)
            small = step_sz < 1.0e-15
            if small.any():
                active[idx[small]] = False
                keep = ~small
                idx = idx[keep]
                if len(idx) == 0:
                    break
                du, dv, step_sz = du[keep], dv[keep], step_sz[keep]

            if abs_eigenvalue_step:
                t_step = np.minimum(
                    1.0,
                    0.4 / np.maximum(np.maximum(np.abs(du), np.abs(dv)), 1.0e-300),
                )
            else:
                t_step = np.ones(len(idx), dtype=np.float64)

            accepted = np.zeros(len(idx), dtype=bool)
            cand_u = u[idx].copy()
            cand_v = v[idx].copy()
            cand_jet = jet[idx].copy()
            cand_d2 = d2[idx].copy()
            eps_cached = np.full(len(idx), -1.0, dtype=np.float64)

            for _ls in range(30):
                rem = np.flatnonzero(~accepted)
                if len(rem) == 0:
                    break
                g_idx = idx[rem]
                tu = u[g_idx] + t_step[rem] * du[rem]
                tv = v[g_idx] + t_step[rem] * dv[rem]
                t_jet = self.eval_jet(ch[g_idx], tu, tv)
                t_diff = x[g_idx] - t_jet[:, 0, :]
                q2 = np.sum(t_diff * t_diff, axis=1)
                d2_old = d2[g_idx]

                if use_rounding_slack:
                    ok = q2 <= d2_old
                    need_slack = ~ok
                    if need_slack.any():
                        ns_local = np.flatnonzero(need_slack)
                        ns_rem = rem[ns_local]
                        uncomp = eps_cached[ns_rem] < 0.0
                        if uncomp.any():
                            u_max_val = float(
                                np.max(
                                    np.maximum(
                                        np.abs(u[g_idx[ns_local]]),
                                        np.abs(v[g_idx[ns_local]]),
                                    )
                                    + np.maximum(
                                        np.abs(du[ns_rem]), np.abs(dv[ns_rem])
                                    )
                                )
                            )
                            # Fast lower bound before full eta_x bound
                            x_norm = np.linalg.norm(t_jet[ns_local, 0, :], axis=1)
                            lo_eta = _UNIT_ROUNDING * (8.0 * x_norm - 7.0 * c_norm)
                            fast_ok = (lo_eta > 0.0) & (
                                q2[ns_local]
                                <= d2_old[ns_local]
                                + position_rounding_slack(
                                    d2_old[ns_local],
                                    float(np.max(np.maximum(lo_eta, 0.0))),
                                )
                            )
                            eta_full = self.position_rounding_bound(u_max_val)
                            eps_vals = position_rounding_slack(
                                d2_old[ns_local], eta_full
                            )
                            eps_cached[ns_rem] = eps_vals
                            ok[ns_local] = fast_ok | (
                                q2[ns_local] <= d2_old[ns_local] + eps_vals
                            )
                        else:
                            ok[ns_local] = (
                                q2[ns_local] <= d2_old[ns_local] + eps_cached[ns_rem]
                            )
                else:
                    # Legacy fragile test (Section 7.1 fault) for direct fault/cure
                    # tests
                    ok = q2 <= d2_old * (1.0 + 1.0e-13) + 1.0e-31

                if ok.any():
                    ok_rem = rem[ok]
                    accepted[ok_rem] = True
                    cand_u[ok_rem] = tu[ok]
                    cand_v[ok_rem] = tv[ok]
                    cand_jet[ok_rem] = t_jet[ok]
                    cand_d2[ok_rem] = q2[ok]
                t_step[rem[~ok]] *= 0.5

            if (~accepted).any():
                active[idx[~accepted]] = False
            if accepted.any():
                acc_idx = idx[accepted]
                u[acc_idx] = cand_u[accepted]
                v[acc_idx] = cand_v[accepted]
                jet[acc_idx] = cand_jet[accepted]
                d2[acc_idx] = cand_d2[accepted]
                done = (t_step[accepted] * step_sz[accepted]) < 3.0e-15
                if done.any():
                    active[acc_idx[done]] = False

        return u, v, jet

    def find_foot_points(
        self,
        points: np.ndarray,
        *,
        sample_spacing: float = 0.05,
        tol_miss: float = _DEFAULT_SIDEWAYS_MISS_LIMIT,
        use_rounding_slack: bool = True,
        enable_saddle_recovery: bool = True,
    ) -> FootSearchResult:
        """Project *points* onto the nearest boundary foot point with sideways-miss
        audit.

        Parameters
        ----------
        points:
            Query coordinates of shape ``(m, 3)``.
        sample_spacing:
            Maximum spacing of the seed sample cloud used to initialize Newton.
        tol_miss:
            Tangential sideways-miss threshold (default ``1e-13``).
        use_rounding_slack:
            If ``True`` (default), use the rounding-aware acceptance test of
            :func:`position_rounding_slack`; if ``False``, use the legacy
            ``q_new <= q_old * (1 + 1e-13) + 1e-31`` test (for fault tests).
        enable_saddle_recovery:
            If ``True`` (default), run second-stage absolute-eigenvalue Newton
            iterations on any point whose sideways miss exceeds *tol_miss*.

        Returns
        -------
        FootSearchResult
            Signed depths (positive inside), foot coordinates, outward normals,
            chart parameters, sideways misses, and convergence status flags.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        m = len(pts)
        if m == 0:
            return FootSearchResult(
                depth=np.zeros(0, dtype=np.float64),
                foot=np.zeros((0, 3), dtype=np.float64),
                normal=np.zeros((0, 3), dtype=np.float64),
                chart=np.zeros(0, dtype=np.int64),
                params=np.zeros((0, 2), dtype=np.float64),
                sideways_miss=np.zeros(0, dtype=np.float64),
                status=np.zeros(0, dtype=np.int8),
                max_miss=0.0,
                n_flagged=0,
            )

        self.ensure_samples(sample_spacing)
        assert self._sample_tree is not None
        assert self._sample_charts is not None
        assert self._sample_params is not None

        kd_workers = effective_cpu_threads() if m >= 4096 else 1
        _, nearest = self._sample_tree.query(pts, workers=kd_workers)
        ch = self._sample_charts[nearest].copy()
        u0 = self._sample_params[nearest, 0].copy()
        v0 = self._sample_params[nearest, 1].copy()

        u, v, jet = self._newton_batch(
            pts,
            ch,
            u0,
            v0,
            max_iter=60,
            use_rounding_slack=use_rounding_slack,
            abs_eigenvalue_step=False,
        )
        normals, _ = self.eval_normals_and_area(jet)
        r_vec = pts - jet[:, 0, :]
        signed_out = np.sum(r_vec * normals, axis=1)
        depth = -signed_out
        miss = np.linalg.norm(r_vec - signed_out[:, None] * normals, axis=1)
        status = np.zeros(m, dtype=np.int8)

        bad = np.flatnonzero(miss > tol_miss)
        if len(bad) > 0 and enable_saddle_recovery:
            b_ch = ch[bad].copy()
            b_u = u0[bad].copy()
            b_v = v0[bad].copy()
            b_pts = pts[bad]
            still = np.arange(len(bad))
            for _round in range(8):
                if len(still) == 0:
                    break
                bu, bv, bjet = self._newton_batch(
                    b_pts[still],
                    b_ch[still],
                    b_u[still],
                    b_v[still],
                    max_iter=25,
                    use_rounding_slack=use_rounding_slack,
                    abs_eigenvalue_step=True,
                )
                bn, _ = self.eval_normals_and_area(bjet)
                br = b_pts[still] - bjet[:, 0, :]
                bs = np.sum(br * bn, axis=1)
                bm = np.linalg.norm(br - bs[:, None] * bn, axis=1)

                fixed = bm <= tol_miss
                if fixed.any():
                    g_fix = bad[still[fixed]]
                    ch[g_fix] = b_ch[still[fixed]]
                    u[g_fix] = bu[fixed]
                    v[g_fix] = bv[fixed]
                    jet[g_fix] = bjet[fixed]
                    normals[g_fix] = bn[fixed]
                    depth[g_fix] = -bs[fixed]
                    miss[g_fix] = bm[fixed]
                    status[g_fix] = 1

                rem_local = ~fixed
                b_u[still[rem_local]] = bu[rem_local]
                b_v[still[rem_local]] = bv[rem_local]
                still = still[rem_local]
                if len(still) > 0 and self.kind == "star":
                    out_chart = (
                        np.maximum(np.abs(b_u[still]), np.abs(b_v[still])) > 0.8
                    )
                    if out_chart.any():
                        rc_idx = still[out_chart]
                        rc_ch, rc_u, rc_v = self._rechart_star(
                            b_ch[rc_idx], b_u[rc_idx], b_v[rc_idx]
                        )
                        b_ch[rc_idx] = rc_ch
                        b_u[rc_idx] = rc_u
                        b_v[rc_idx] = rc_v

            if len(still) > 0:
                g_rem = bad[still]
                status[g_rem] = 2
        elif len(bad) > 0:
            status[bad] = 2

        ch, u, v = self.canonicalize_chart_params(ch, u, v)

        return FootSearchResult(
            depth=depth,
            foot=jet[:, 0, :].copy(),
            normal=normals,
            chart=ch,
            params=np.stack([u, v], axis=1),
            sideways_miss=miss,
            status=status,
            max_miss=float(np.max(miss)),
            n_flagged=int(np.sum(status == 2)),
        )

    def eval_inside_indicator(
        self, points: np.ndarray, *, sample_spacing: float = 0.05
    ) -> np.ndarray:
        """Return a fast signed inside indicator (``>= 0`` inside, ``< 0`` outside).

        For star-shaped surfaces this uses the exact closed-form radial
        criterion :math:`r(\\omega) - \\|M^{-1}(x - c)\\|_2`; for Fourier
        surfaces it falls back to signed boundary depth.
        """
        pts = np.atleast_2d(np.asarray(points, dtype=np.float64))
        if len(pts) == 0:
            return np.zeros(0, dtype=np.float64)
        if self.kind == "star":
            y = (pts - self.center[None, :]) @ self._linear_map_inv.T
            rho = np.linalg.norm(y, axis=1)
            safe_rho = np.where(rho > 1.0e-300, rho, 1.0)
            w = y / safe_rho[:, None]
            if len(self.coefficients) == 1 and int(self.exponents[0].sum()) == 0:
                r_val = np.full(
                    len(pts), float(self.coefficients[0]), dtype=np.float64
                )
            else:
                r_val = np.zeros(len(pts), dtype=np.float64)
                for coeff, ex in zip(self.coefficients, self.exponents, strict=True):
                    term = np.full(len(pts), float(coeff), dtype=np.float64)
                    for ax in range(3):
                        e = int(ex[ax])
                        if e > 0:
                            term = term * (w[:, ax] ** e)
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
        grid = a + (b - a) * (np.arange(n_sample, dtype=np.float64) + 0.5) / float(
            n_sample
        )
        gu, gv = np.meshgrid(grid, grid, indexing="ij")
        gu_f, gv_f = gu.ravel(), gv.ravel()
        lengths = np.zeros((self.n_charts, 2), dtype=np.float64)
        for ch in range(self.n_charts):
            jet = self.eval_jet(np.full(len(gu_f), ch, dtype=np.int64), gu_f, gv_f)
            lengths[ch, 0] = float(np.mean(np.linalg.norm(jet[:, 1, :], axis=1))) * (
                b - a
            )
            lengths[ch, 1] = float(np.mean(np.linalg.norm(jet[:, 2, :], axis=1))) * (
                b - a
            )
        self._chart_lengths = lengths
        return lengths

    def panel_side_lengths(
        self, charts: np.ndarray, boxes: np.ndarray
    ) -> np.ndarray:
        """Return panel side estimates ``L`` over ``7 x 7`` points per panel."""
        g7 = np.linspace(0.0, 1.0, 7)
        gu, gv = np.meshgrid(g7, g7, indexing="ij")
        gu_f, gv_f = gu.ravel(), gv.ravel()
        n_pan = len(charts)
        if n_pan == 0:
            return np.zeros(0, dtype=np.float64)
        du = boxes[:, 1] - boxes[:, 0]
        dv = boxes[:, 3] - boxes[:, 2]
        u_all = (boxes[:, 0:1] + du[:, None] * gu_f[None, :]).ravel()
        v_all = (boxes[:, 2:3] + dv[:, None] * gv_f[None, :]).ravel()
        ch_all = np.repeat(charts, 49)
        jet = self.eval_jet(ch_all, u_all, v_all)
        lu = np.linalg.norm(jet[:, 1, :], axis=1).reshape(n_pan, 49).max(axis=1) * du
        lv = np.linalg.norm(jet[:, 2, :], axis=1).reshape(n_pan, 49).max(axis=1) * dv
        return np.maximum(lu, lv)

    def build_panel_mesh(
        self,
        charts: np.ndarray,
        boxes: np.ndarray,
        order: int = 16,
        levels: np.ndarray | None = None,
    ) -> SurfacePanelMesh:
        """Assemble tensor-product Gauss--Legendre nodes, normals, and weights on
        panels.
        """
        ch = np.asarray(charts, dtype=np.int64).reshape(-1)
        box = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
        n_pan = len(ch)
        p = int(order)
        g_1d, w_1d = _cached_leggauss(p)
        gu, gv = np.meshgrid(g_1d, g_1d, indexing="ij")
        wu, wv = np.meshgrid(w_1d, w_1d, indexing="ij")
        gu_f, gv_f = gu.ravel(), gv.ravel()
        w2_f = (wu * wv).ravel()

        hu = 0.5 * (box[:, 1] - box[:, 0])
        hv = 0.5 * (box[:, 3] - box[:, 2])
        u0 = 0.5 * (box[:, 0] + box[:, 1])
        v0 = 0.5 * (box[:, 2] + box[:, 3])

        u_all = (u0[:, None] + hu[:, None] * gu_f[None, :]).ravel()
        v_all = (v0[:, None] + hv[:, None] * gv_f[None, :]).ravel()
        ch_all = np.repeat(ch, p * p)
        jet = self.eval_jet(ch_all, u_all, v_all)
        normals, area = self.eval_normals_and_area(jet)
        nodes = jet[:, 0, :].reshape(n_pan, p * p, 3)
        normals = normals.reshape(n_pan, p * p, 3)
        weights = area.reshape(n_pan, p * p) * (hu * hv)[:, None] * w2_f[None, :]
        sides = self.panel_side_lengths(ch, box)
        lvl = (
            np.zeros(n_pan, dtype=np.int64)
            if levels is None
            else np.asarray(levels, dtype=np.int64).reshape(n_pan)
        )
        return SurfacePanelMesh(
            surface=self,
            charts=ch,
            boxes=box,
            order=p,
            nodes=nodes,
            normals=normals,
            weights=weights,
            side_lengths=sides,
            levels=lvl,
        )

    def build_base_panels(
        self, panel_side: float, order: int = 16
    ) -> SurfacePanelMesh:
        """Build base surface panels of mean side at most *panel_side*."""
        lengths = self.chart_mean_lengths()
        a, b = self.param_domain
        ch_list: list[int] = []
        box_list: list[tuple[float, float, float, float]] = []
        for ch in range(self.n_charts):
            mu = max(2, math.ceil(float(lengths[ch, 0]) / panel_side - 1.0e-9))
            mv = max(2, math.ceil(float(lengths[ch, 1]) / panel_side - 1.0e-9))
            u_edges = np.linspace(a, b, mu + 1)
            v_edges = np.linspace(a, b, mv + 1)
            for i in range(mu):
                for j in range(mv):
                    ch_list.append(ch)
                    box_list.append(
                        (
                            float(u_edges[i]),
                            float(u_edges[i + 1]),
                            float(v_edges[j]),
                            float(v_edges[j + 1]),
                        )
                    )
        return self.build_panel_mesh(
            np.asarray(ch_list, dtype=np.int64),
            np.asarray(box_list, dtype=np.float64),
            order=order,
        )

    def geometry_fingerprint(self) -> str:
        """Return a SHA-256 content fingerprint of this surface's geometry."""
        h = hashlib.sha256()
        h.update(self.kind.encode("utf-8"))
        for arr in (
            np.ascontiguousarray(self.center, dtype=np.float64),
            np.ascontiguousarray(self.linear_map, dtype=np.float64),
            np.ascontiguousarray(self.exponents, dtype=np.int64),
            np.ascontiguousarray(self.coefficients, dtype=np.float64),
            np.ascontiguousarray(self.fourier_coeffs, dtype=np.float64),
        ):
            h.update(str(arr.shape).encode("ascii"))
            h.update(b":")
            h.update(arr.tobytes())
        h.update(np.float64(self.orientation_sign).tobytes())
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
        ch_parts = [self.charts[keep]]
        box_parts = [self.boxes[keep]]
        lvl_parts = [self.levels[keep]]
        s_ch = self.charts[mask]
        s_box = self.boxes[mask]
        s_lvl = self.levels[mask] + 1
        u_mid = 0.5 * (s_box[:, 0] + s_box[:, 1])
        v_mid = 0.5 * (s_box[:, 2] + s_box[:, 3])
        quarters = (
            (s_box[:, 0], u_mid, s_box[:, 2], v_mid),
            (u_mid, s_box[:, 1], s_box[:, 2], v_mid),
            (s_box[:, 0], u_mid, v_mid, s_box[:, 3]),
            (u_mid, s_box[:, 1], v_mid, s_box[:, 3]),
        )
        for q_bounds in quarters:
            ch_parts.append(s_ch)
            box_parts.append(np.stack(q_bounds, axis=1))
            lvl_parts.append(s_lvl)
        return self.surface.build_panel_mesh(
            np.concatenate(ch_parts, axis=0),
            np.concatenate(box_parts, axis=0),
            order=self.order,
            levels=np.concatenate(lvl_parts, axis=0),
        )

    def panel_fingerprint(self) -> str:
        """Return a SHA-256 content fingerprint of this panel mesh and surface."""
        h = hashlib.sha256()
        h.update(self.surface.geometry_fingerprint().encode("ascii"))
        h.update(f":{int(self.order)}:{int(self.n_panels)}:".encode("ascii"))
        for arr in (
            np.ascontiguousarray(self.charts, dtype=np.int64),
            np.ascontiguousarray(self.boxes, dtype=np.float64),
            np.ascontiguousarray(self.nodes, dtype=np.float64),
            np.ascontiguousarray(self.normals, dtype=np.float64),
        ):
            h.update(str(arr.shape).encode("ascii"))
            h.update(b":")
            h.update(arr.tobytes())
        return h.hexdigest()
