# SPDX-License-Identifier: MIT
"""Smooth 3D benchmark bodies, analytical Laplace sources, and nodal noise."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from volumential.fmm._cutcell_core.basis import _rotation_matrix
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D


_DEFAULT_OFFSET_CENTER = np.array([0.013, -0.021, 0.034], dtype=np.float64)
_DEFAULT_TORUS_ROTATION = _rotation_matrix((1.0, 2.0, 2.0), 0.7)
_E0 = ((0, 0, 0),)
_E4 = ((0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4))
_E8 = (*_E4, (3, 0, 0), (0, 3, 0), (0, 0, 3), (1, 1, 1))
_Z3 = (0.0, 0.0, 0.0)


def _rc4(c0: float, c4: float) -> list[float]:
    return [c0, c4, c4, c4]


_STAR_BODY_SPECS: dict[str, tuple[Any, ...]] = {
    "offset_ball": (_E0, [0.9], _DEFAULT_OFFSET_CENTER, None),
    "protruding_sphere_coarse": (_E0, [0.8775], _Z3, None),
    "protruding_sphere_fine": (_E0, [0.87525], _Z3, None),
    "sliver_sphere_a": (_E0, [0.87505375], _Z3, None),
    "sliver_sphere_b": (_E0, [0.875000125], _Z3, None),
    "sliver_sphere_c": (_E0, [0.8749875], _Z3, None),
    "rounded_cube_a": (_E4, _rc4(1.093875, -0.218775), (0.0625, 0.0625, 0.0), None),
    "sliver_cube_d": (
        _E4, _rc4(1.0938337892434906, -0.21876675784869815),
        (0.0625, 0.0625, 0.0), None,
    ),
    "sliver_cube_e": (
        _E4, _rc4(1.0941875, -0.2188375), (0.03125, 0.03125, 0.0), None
    ),
    "oblate_quartic": (
        ((0, 0, 0), (0, 0, 4)), [0.826153906692897, -0.20653847667322425], _Z3, None,
    ),
    "lobed_star": (
        ((0, 0, 0), (1, 1, 1), (2, 0, 0), (0, 2, 0), (0, 0, 3)),
        [0.66, 0.3, 0.07, -0.07, 0.05], (0.023, -0.031, 0.014),
        _rotation_matrix((2.0, 1.0, -1.0), 0.9),
    ),
    "asymmetric_cube_a": (
        _E8, [1.015625, -0.2011560625, -0.203000625, -0.20021875,
              0.0019685625, -0.000125625, 0.00140625, 0.00375],
        (0.0625, 0.0625, 0.0625), None,
    ),
    "asymmetric_cube_b": (
        _E8, [1.065625, -0.22089059375, -0.1905003125, -0.219953125,
              0.00098434375, 0.0001253125, 0.000109375, 0.005],
        (0.03125, 0.0, 0.03125), None,
    ),
    "asymmetric_cube_c": (
        _E8, [0.90625, -0.18649996875, -0.1561253125, -0.18553125,
              0.00099996875, 0.0001253125, 0.00009375, 0.00375],
        (0.03125, 0.0, 0.03125), None,
    ),
    "thin_ellipsoid": (
        _E0, [1.0], _DEFAULT_OFFSET_CENTER,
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
        mj, mn = 0.62, 0.28
        modes = [
            (0, 1, (mj, 0.0, 0.0), (0.0, mj, 0.0)),
            (1, 1, (mn / 2.0, 0.0, 0.0), (0.0, mn / 2.0, 0.0)),
            (1, -1, (mn / 2.0, 0.0, 0.0), (0.0, -mn / 2.0, 0.0)),
            (1, 0, (0.0, 0.0, 0.0), (0.0, 0.0, mn)),
        ]
        return ParametricSurface3D.from_fourier_modes(
            modes, center=_DEFAULT_OFFSET_CENTER, scale=1.0,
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
    name: str, *, wavenumber: float = 12.0,
    peak_center: Sequence[float] = (0.15, -0.1, 0.05), peak_width: float = 0.06,
) -> BenchmarkSource3D:
    """Create a manufactured 3D Poisson test source solving ``-Lap u = f``."""
    key, k = name.strip().lower(), float(wavenumber)
    if key == "modulated_wave":
        d2 = np.array([2.0, -1.0, 2.0]) / 3.0
        e2 = np.array([1.0, 2.0, 0.0]) / math.sqrt(5.0)
        return BenchmarkSource3D(
            f"{key}:{k:g}",
            lambda x: np.cos(k * (np.asarray(x, float) @ d2) + 0.4)
            * (1.0 + 0.5 * np.cos((k / 3.0) * (np.asarray(x, float) @ e2))),
            lambda x: np.cos(k * (np.asarray(x, float) @ d2) + 0.4)
            * (k * k + (5.0 * k * k / 9.0) * np.cos(
                (k / 3.0) * (np.asarray(x, float) @ e2)
            )),
        )
    if key == "wave_plus_pole":
        d1, pole = np.array([1.0, 2.0, 2.0]) / 3.0, np.array([1.3, 1.1, 0.9])
        return BenchmarkSource3D(
            f"{key}:{k:g}",
            lambda x: np.cos(k * (np.asarray(x, float) @ d1) + 0.4)
            + 0.5 / np.linalg.norm(np.asarray(x, float) - pole, axis=-1),
            lambda x: (k * k) * np.cos(k * (np.asarray(x, float) @ d1) + 0.4),
        )
    if key == "bessel_ridge":
        ctrs = (
            (0.7, np.array([0.31, -0.42, 0.55])),
            (-0.5, np.array([-0.9, 0.2, -0.33])),
            (0.9, np.array([0.05, 0.77, -0.61])),
            (0.6, np.array([1.3, 0.4, 0.9])),
        )
        qv = 1.3 * np.array([2.0, -1.0, 2.0]) / 3.0

        def _bs(p: np.ndarray) -> np.ndarray:
            return sum(
                (a * np.sinc((k * np.linalg.norm(p - c, axis=-1)) / math.pi)
                 for a, c in ctrs),
                np.zeros(p.shape[:-1], dtype=np.float64),
            )

        return BenchmarkSource3D(
            f"{key}:{k:g}",
            lambda x: (
                _bs(p := np.asarray(x, float)) + 0.4 / (1.0 + (p @ qv - 0.2) ** 2)
            ),
            lambda x: (k * k) * _bs(p := np.asarray(x, float))
            - 0.676 * (6.0 * (s := p @ qv - 0.2) ** 2 - 2.0) / ((1.0 + s * s) ** 3),
        )
    if key == "power_wave":
        d3, a, r0_sq = np.array([1.0, -2.0, 2.0]) / 3.0, 2.5, 1.02 * 1.02

        def _f_pw(x: np.ndarray) -> np.ndarray:
            p = np.asarray(x, float)
            r2, xd = np.sum(p * p, axis=-1), p @ d3
            pv = np.maximum(r0_sq - r2, 1e-30)
            return np.cos(6.0 * xd) * (
                6.0 * a * (pv ** (a - 1.0))
                - 4.0 * a * (a - 1.0) * r2 * (pv ** (a - 2.0))
                + 36.0 * (pv**a)
            ) - 24.0 * a * (pv ** (a - 1.0)) * xd * np.sin(6.0 * xd)

        return BenchmarkSource3D(
            key,
            lambda x: (
                np.maximum(
                    r0_sq - np.sum((p := np.asarray(x, float)) * p, -1), 1e-30
                ) ** a
            ) * np.cos(6.0 * (p @ d3)),
            _f_pw,
        )
    if key == "gaussian_peak":
        ctr = np.asarray(peak_center, float).reshape(3)
        i2 = 1.0 / (float(peak_width) ** 2)

        def _g(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            r2 = np.sum((np.asarray(x, float) - ctr) ** 2, axis=-1)
            return r2, np.exp(-0.5 * r2 * i2)

        return BenchmarkSource3D(
            f"{key}:{float(peak_width):g}",
            lambda x: _g(x)[1],
            lambda x: (3.0 * i2 - (g := _g(x))[0] * (i2 * i2)) * g[1],
        )
    raise ValueError(f"unknown benchmark source {name!r}")


def add_nodal_noise(f_inside: np.ndarray, eps: float, seed: int) -> np.ndarray:
    """Add i.i.d. Gaussian noise ``eps * max|f_inside| * N(0, 1)``."""
    vals = np.asarray(f_inside, dtype=np.float64)
    if eps <= 0.0 or len(vals) == 0:
        return vals.copy()
    sc = float(eps) * float(np.max(np.abs(vals)))
    rng = np.random.default_rng(1000 + int(seed))
    return vals + sc * rng.standard_normal(vals.shape)
