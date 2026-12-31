# SPDX-License-Identifier: MIT
"""Smooth 3D benchmark bodies, analytical Laplace sources, and nodal noise."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from volumential.fmm._cutcell_core.basis import _rotation_matrix
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D


_DEFAULT_OFFSET_CENTER = np.array([0.013, -0.021, 0.034], dtype=np.float64)
_DEFAULT_TORUS_ROTATION = _rotation_matrix((1.0, 2.0, 2.0), 0.7)

_CUBE_EXP_4 = ((0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4))
_CUBE_EXP_8 = (*_CUBE_EXP_4, (3, 0, 0), (0, 3, 0), (0, 0, 3), (1, 1, 1))

_STAR_BODY_SPECS: dict[
    str,
    tuple[
        Sequence[tuple[int, int, int]],
        Sequence[float],
        Sequence[float] | np.ndarray,
        np.ndarray | None,
    ],
] = {
    "offset_ball": ([(0, 0, 0)], [0.9], _DEFAULT_OFFSET_CENTER, None),
    "protruding_sphere_coarse": ([(0, 0, 0)], [0.8775], (0.0, 0.0, 0.0), None),
    "protruding_sphere_fine": ([(0, 0, 0)], [0.87525], (0.0, 0.0, 0.0), None),
    "sliver_sphere_a": ([(0, 0, 0)], [0.87505375], (0.0, 0.0, 0.0), None),
    "sliver_sphere_b": ([(0, 0, 0)], [0.875000125], (0.0, 0.0, 0.0), None),
    "sliver_sphere_c": ([(0, 0, 0)], [0.8749875], (0.0, 0.0, 0.0), None),
    "rounded_cube_a": (
        _CUBE_EXP_4,
        [1.093875, -0.218775, -0.218775, -0.218775],
        (0.0625, 0.0625, 0.0),
        None,
    ),
    "lobed_star": (
        [(0, 0, 0), (1, 1, 1), (2, 0, 0), (0, 2, 0), (0, 0, 3)],
        [0.66, 0.3, 0.07, -0.07, 0.05],
        (0.023, -0.031, 0.014),
        _rotation_matrix((2.0, 1.0, -1.0), 0.9),
    ),
    "asymmetric_cube_a": (
        _CUBE_EXP_8,
        [
            1.015625, -0.2011560625, -0.203000625, -0.20021875, 0.0019685625,
            -0.000125625, 0.00140625, 0.00375
        ],
        (0.0625, 0.0625, 0.0625),
        None,
    ),
    "asymmetric_cube_b": (
        _CUBE_EXP_8,
        [
            1.065625, -0.22089059375, -0.1905003125, -0.219953125, 0.00098434375,
            0.0001253125, 0.000109375, 0.005
        ],
        (0.03125, 0.0, 0.03125),
        None,
    ),
    "asymmetric_cube_c": (
        _CUBE_EXP_8,
        [
            0.90625, -0.18649996875, -0.1561253125, -0.18553125, 0.00099996875,
            0.0001253125, 0.00009375, 0.00375
        ],
        (0.03125, 0.0, 0.03125),
        None,
    ),
    "sliver_cube_d": (
        _CUBE_EXP_4,
        [
            1.0938337892434906, -0.21876675784869815, -0.21876675784869815,
            -0.21876675784869815
        ],
        (0.0625, 0.0625, 0.0),
        None,
    ),
    "sliver_cube_e": (
        _CUBE_EXP_4,
        [1.0941875, -0.2188375, -0.2188375, -0.2188375],
        (0.03125, 0.03125, 0.0),
        None,
    ),
    "oblate_quartic": (
        [(0, 0, 0), (0, 0, 4)],
        [0.826153906692897, -0.20653847667322425],
        (0.0, 0.0, 0.0),
        None,
    ),
    "thin_ellipsoid": (
        [(0, 0, 0)],
        [1.0],
        _DEFAULT_OFFSET_CENTER,
        _DEFAULT_TORUS_ROTATION @ np.diag([0.82, 0.56, 0.28]),
    ),
}


def make_benchmark_body(name: str) -> ParametricSurface3D:
    """Create one of the smooth 3D benchmark bodies inside ``[-1, 1]^3``."""
    key = name.strip().lower()
    if key in _STAR_BODY_SPECS:
        exps, coeffs, ctr, lmap = _STAR_BODY_SPECS[key]
        return ParametricSurface3D.from_star(
            exps, coeffs, ctr, linear_map=lmap, name=key
        )
    if key == "rotated_torus":
        major, minor = 0.62, 0.28
        return ParametricSurface3D.from_fourier_modes(
            [
                (0, 1, (major, 0.0, 0.0), (0.0, major, 0.0)),
                (1, 1, (minor / 2.0, 0.0, 0.0), (0.0, minor / 2.0, 0.0)),
                (1, -1, (minor / 2.0, 0.0, 0.0), (0.0, -minor / 2.0, 0.0)),
                (1, 0, (0.0, 0.0, 0.0), (0.0, 0.0, minor)),
            ],
            center=_DEFAULT_OFFSET_CENTER, scale=1.0,
            rotation=_DEFAULT_TORUS_ROTATION, name=key,
        )
    if key == "wavy_torus":
        modes = {
            (-1, -1): 0.06, (-1, 0): 0.04, (0, 0): 1.0, (0, 1): 0.07,
            (1, 0): 2.2, (2, 0): -0.12, (2, 1): -0.20,
        }
        return ParametricSurface3D.from_torus_shape_modes(
            modes, center=_DEFAULT_OFFSET_CENTER, scale=0.28,
            rotation=_DEFAULT_TORUS_ROTATION, name=key,
        )
    raise ValueError(f"unknown benchmark body {name!r}")


@dataclass(frozen=True)
class BenchmarkSource3D:
    """Manufactured 3D Poisson problem ``-Lap u = f``."""

    name: str
    potential: Callable[[np.ndarray], np.ndarray]
    rhs: Callable[[np.ndarray], np.ndarray]


def make_benchmark_source(
    name: str,
    *,
    wavenumber: float = 12.0,
    peak_center: Sequence[float] = (0.15, -0.1, 0.05),
    peak_width: float = 0.06,
) -> BenchmarkSource3D:
    """Create a manufactured 3D Poisson test source solving ``-Lap u = f``."""
    key = name.strip().lower()
    k = float(wavenumber)

    if key == "modulated_wave":
        d2 = np.array([2.0, -1.0, 2.0], dtype=np.float64) / 3.0
        e2 = np.array([1.0, 2.0, 0.0], dtype=np.float64) / math.sqrt(5.0)
        return BenchmarkSource3D(
            name=f"{key}:{k:g}",
            potential=lambda x: np.cos(k * (np.asarray(
                x, dtype=np.float64
            ) @ d2) + 0.4)
            * (1.0 + 0.5 * np.cos((k / 3.0) * (np.asarray(
                x, dtype=np.float64
            ) @ e2))),
            rhs=lambda x: np.cos(k * (np.asarray(x, dtype=np.float64) @ d2) + 0.4)
            * (k * k + (5.0 * k * k / 9.0) * np.cos((k / 3.0) * (np.asarray(
                x, dtype=np.float64
            ) @ e2))),
        )

    if key == "wave_plus_pole":
        d1 = np.array([1.0, 2.0, 2.0], dtype=np.float64) / 3.0
        pole = np.array([1.3, 1.1, 0.9], dtype=np.float64)
        return BenchmarkSource3D(
            name=f"{key}:{k:g}",
            potential=lambda x: np.cos(k * (np.asarray(
                x, dtype=np.float64
            ) @ d1) + 0.4)
            + 0.5 / np.linalg.norm(np.asarray(x, dtype=np.float64) - pole, axis=-1),
            rhs=lambda x: (k * k) * np.cos(k * (np.asarray(
                x, dtype=np.float64
            ) @ d1) + 0.4),
        )

    if key == "bessel_ridge":
        centers = (
            (0.7, np.array([0.31, -0.42, 0.55], dtype=np.float64)),
            (-0.5, np.array([-0.9, 0.2, -0.33], dtype=np.float64)),
            (0.9, np.array([0.05, 0.77, -0.61], dtype=np.float64)),
            (0.6, np.array([1.3, 0.4, 0.9], dtype=np.float64)),
        )
        qv = 1.3 * np.array([2.0, -1.0, 2.0], dtype=np.float64) / 3.0

        def _bessel_sum(pts: np.ndarray) -> np.ndarray:
            out = np.zeros(pts.shape[:-1], dtype=np.float64)
            for amp, ctr in centers:
                out += amp * np.sinc((k * np.linalg.norm(
                    pts - ctr, axis=-1
                )) / math.pi)
            return out

        def u_br(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            s = pts @ qv - 0.2
            return _bessel_sum(pts) + 0.4 / (1.0 + s * s)

        def f_br(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            s = pts @ qv - 0.2
            return (
                (k * k) * _bessel_sum(pts) - 0.4 * 1.69 * (6.0 * s * s - 2.0)
                / ((1.0 + s * s) ** 3)
            )

        return BenchmarkSource3D(name=f"{key}:{k:g}", potential=u_br, rhs=f_br)

    if key == "power_wave":
        d3 = np.array([1.0, -2.0, 2.0], dtype=np.float64) / 3.0
        alpha, r0_sq = 2.5, 1.02 * 1.02

        def u_pw(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            return (np.maximum(
                r0_sq - np.sum(pts * pts, axis=-1), 1.0e-30
            ) ** alpha) * np.cos(6.0 * (pts @ d3))

        def f_pw(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            r2 = np.sum(pts * pts, axis=-1)
            p_val = np.maximum(r0_sq - r2, 1.0e-30)
            xd = pts @ d3
            return np.cos(6.0 * xd) * (
                6.0 * alpha * (p_val ** (alpha - 1.0))
                - 4.0 * alpha * (alpha - 1.0) * r2 * (p_val ** (alpha - 2.0))
                + 36.0 * (p_val**alpha)
            ) - 24.0 * alpha * (p_val ** (alpha - 1.0)) * xd * np.sin(6.0 * xd)

        return BenchmarkSource3D(name=key, potential=u_pw, rhs=f_pw)

    if key == "gaussian_peak":
        ctr = np.asarray(peak_center, dtype=np.float64).reshape(3)
        sig = float(peak_width)
        inv_s2 = 1.0 / (sig * sig)
        return BenchmarkSource3D(
            name=f"{key}:{sig:g}",
            potential=lambda x: np.exp(-0.5 * np.sum(
                (np.asarray(x, dtype=np.float64) - ctr) ** 2, axis=-1
            ) * inv_s2),
            rhs=lambda x: (
                3.0 * inv_s2
                - np.sum(
                    (np.asarray(x, dtype=np.float64) - ctr) ** 2, axis=-1
                ) * (inv_s2 * inv_s2)
            )
            * np.exp(-0.5 * np.sum(
                (np.asarray(x, dtype=np.float64) - ctr) ** 2, axis=-1
            ) * inv_s2),
        )

    raise ValueError(f"unknown benchmark source {name!r}")


def add_nodal_noise(f_inside: np.ndarray, eps: float, seed: int) -> np.ndarray:
    """Add i.i.d. Gaussian noise ``eps * max|f_inside| * N(0, 1)`` to interior nodes.
    """
    vals = np.asarray(f_inside, dtype=np.float64)
    if eps <= 0.0 or len(vals) == 0:
        return vals.copy()
    scale = float(eps) * float(np.max(np.abs(vals)))
    return (
        vals + scale
        * np.random.default_rng(1000 + int(seed)).standard_normal(vals.shape)
    )
