# SPDX-License-Identifier: MIT
"""Smooth 3D benchmark bodies, analytical Laplace sources, and nodal noise.

Provides factory routines for curved 3D benchmark geometries inside
``[-1, 1]^3``, analytical potential/RHS source pairs, and reproducible
i.i.d. Gaussian nodal noise injection.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass

import numpy as np

from volumential.fmm.cutcell_local_fit.basis import _rotation_matrix
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D


_DEFAULT_OFFSET_CENTER = np.array([0.013, -0.021, 0.034], dtype=np.float64)
_DEFAULT_TORUS_ROTATION = _rotation_matrix((1.0, 2.0, 2.0), 0.7)


def make_benchmark_body(name: str) -> ParametricSurface3D:
    """Create one of the smooth 3D benchmark bodies inside ``[-1, 1]^3``.

    Supported names include ``"offset_ball"``, ``"protruding_sphere_coarse"``,
    ``"protruding_sphere_fine"``, ``"sliver_sphere_a"``, ``"sliver_sphere_b"``,
    ``"sliver_sphere_c"``, ``"rounded_cube_a"``, ``"lobed_star"``,
    ``"asymmetric_cube_a"``, ``"asymmetric_cube_b"``, ``"asymmetric_cube_c"``,
    ``"sliver_cube_d"``, ``"sliver_cube_e"``, ``"oblate_quartic"``,
    ``"rotated_torus"``, ``"wavy_torus"``, and ``"thin_ellipsoid"``.
    """
    key = name.strip().lower()
    if key == "offset_ball":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.9], _DEFAULT_OFFSET_CENTER, name=key
        )
    if key == "protruding_sphere_coarse":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.8775], (0.0, 0.0, 0.0), name=key
        )
    if key == "protruding_sphere_fine":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.87525], (0.0, 0.0, 0.0), name=key
        )
    if key == "sliver_sphere_a":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.87505375], (0.0, 0.0, 0.0), name=key
        )
    if key == "sliver_sphere_b":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.875000125], (0.0, 0.0, 0.0), name=key
        )
    if key == "sliver_sphere_c":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)], [0.8749875], (0.0, 0.0, 0.0), name=key
        )
    if key == "rounded_cube_a":
        return ParametricSurface3D.from_star(
            [(0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4)],
            [1.093875, -0.218775, -0.218775, -0.218775],
            (0.0625, 0.0625, 0.0),
            name=key,
        )
    if key == "lobed_star":
        return ParametricSurface3D.from_star(
            [(0, 0, 0), (1, 1, 1), (2, 0, 0), (0, 2, 0), (0, 0, 3)],
            [0.66, 0.3, 0.07, -0.07, 0.05],
            (0.023, -0.031, 0.014),
            linear_map=_rotation_matrix((2.0, 1.0, -1.0), 0.9),
            name=key,
        )
    if key == "asymmetric_cube_a":
        return ParametricSurface3D.from_star(
            [
                (0, 0, 0),
                (4, 0, 0),
                (0, 4, 0),
                (0, 0, 4),
                (3, 0, 0),
                (0, 3, 0),
                (0, 0, 3),
                (1, 1, 1),
            ],
            [
                1.015625,
                -0.2011560625,
                -0.203000625,
                -0.20021875,
                0.0019685625,
                -0.000125625,
                0.00140625,
                0.00375,
            ],
            (0.0625, 0.0625, 0.0625),
            name=key,
        )
    if key == "asymmetric_cube_b":
        return ParametricSurface3D.from_star(
            [
                (0, 0, 0),
                (4, 0, 0),
                (0, 4, 0),
                (0, 0, 4),
                (3, 0, 0),
                (0, 3, 0),
                (0, 0, 3),
                (1, 1, 1),
            ],
            [
                1.065625,
                -0.22089059375,
                -0.1905003125,
                -0.219953125,
                0.00098434375,
                0.0001253125,
                0.000109375,
                0.005,
            ],
            (0.03125, 0.0, 0.03125),
            name=key,
        )
    if key == "asymmetric_cube_c":
        return ParametricSurface3D.from_star(
            [
                (0, 0, 0),
                (4, 0, 0),
                (0, 4, 0),
                (0, 0, 4),
                (3, 0, 0),
                (0, 3, 0),
                (0, 0, 3),
                (1, 1, 1),
            ],
            [
                0.90625,
                -0.18649996875,
                -0.1561253125,
                -0.18553125,
                0.00099996875,
                0.0001253125,
                0.00009375,
                0.00375,
            ],
            (0.03125, 0.0, 0.03125),
            name=key,
        )
    if key == "sliver_cube_d":
        return ParametricSurface3D.from_star(
            [(0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4)],
            [
                1.0938337892434906,
                -0.21876675784869815,
                -0.21876675784869815,
                -0.21876675784869815,
            ],
            (0.0625, 0.0625, 0.0),
            name=key,
        )
    if key == "sliver_cube_e":
        return ParametricSurface3D.from_star(
            [(0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4)],
            [1.0941875, -0.2188375, -0.2188375, -0.2188375],
            (0.03125, 0.03125, 0.0),
            name=key,
        )
    if key == "oblate_quartic":
        return ParametricSurface3D.from_star(
            [(0, 0, 0), (0, 0, 4)],
            [0.826153906692897, -0.20653847667322425],
            (0.0, 0.0, 0.0),
            name=key,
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
            center=_DEFAULT_OFFSET_CENTER,
            scale=1.0,
            rotation=_DEFAULT_TORUS_ROTATION,
            name=key,
        )
    if key == "wavy_torus":
        modes = {
            (-1, -1): 0.06,
            (-1, 0): 0.04,
            (0, 0): 1.0,
            (0, 1): 0.07,
            (1, 0): 2.2,
            (2, 0): -0.12,
            (2, 1): -0.20,
        }
        return ParametricSurface3D.from_torus_shape_modes(
            modes,
            center=_DEFAULT_OFFSET_CENTER,
            scale=0.28,
            rotation=_DEFAULT_TORUS_ROTATION,
            name=key,
        )
    if key == "thin_ellipsoid":
        return ParametricSurface3D.from_star(
            [(0, 0, 0)],
            [1.0],
            _DEFAULT_OFFSET_CENTER,
            linear_map=_DEFAULT_TORUS_ROTATION @ np.diag([0.82, 0.56, 0.28]),
            name=key,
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
    """Create a manufactured 3D Poisson test source solving ``-Lap u = f``.

    Supported names:

    - ``"modulated_wave"``:
      :math:`u = \\cos(k x \\cdot d_2 + 0.4)(1 + 0.5 \\cos((k/3) x \\cdot e_2))`
      with orthogonal unit vectors :math:`d_2 = (2, -1, 2)/3` and
      :math:`e_2 = (1, 2, 0)/\\sqrt{5}`.
    - ``"wave_plus_pole"``:
      :math:`u = \\cos(k x \\cdot d_1 + 0.4) + 0.5 / |x - (1.3, 1.1, 0.9)|`.
    - ``"bessel_ridge"``:
      sum of four spherical Bessel :math:`j_0(k |x - a_i|)` modes plus the
      rational ridge :math:`0.4 / (1 + (q \\cdot x - 0.2)^2)`.
    - ``"power_wave"``:
      :math:`u = (1.02^2 - |x|^2)^{5/2} \\cos(6 x \\cdot d_3)`.
    - ``"gaussian_peak"``:
      localized Gaussian potential :math:`u = \\exp(-|x - x_0|^2 / (2 \\sigma^2))`
      for adaptive octree tests.
    """
    key = name.strip().lower()
    k = float(wavenumber)

    if key == "modulated_wave":
        d2 = np.array([2.0, -1.0, 2.0], dtype=np.float64) / 3.0
        e2 = np.array([1.0, 2.0, 0.0], dtype=np.float64) / math.sqrt(5.0)

        def u_mod(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            return np.cos(k * (pts @ d2) + 0.4) * (
                1.0 + 0.5 * np.cos((k / 3.0) * (pts @ e2))
            )

        def f_mod(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            return np.cos(k * (pts @ d2) + 0.4) * (
                k * k + (5.0 * k * k / 9.0) * np.cos((k / 3.0) * (pts @ e2))
            )

        return BenchmarkSource3D(name=f"{key}:{k:g}", potential=u_mod, rhs=f_mod)

    if key == "wave_plus_pole":
        d1 = np.array([1.0, 2.0, 2.0], dtype=np.float64) / 3.0
        pole = np.array([1.3, 1.1, 0.9], dtype=np.float64)

        def u_pole(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            r = np.linalg.norm(pts - pole, axis=-1)
            return np.cos(k * (pts @ d1) + 0.4) + 0.5 / r

        def f_pole(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            return (k * k) * np.cos(k * (pts @ d1) + 0.4)

        return BenchmarkSource3D(name=f"{key}:{k:g}", potential=u_pole, rhs=f_pole)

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
                r = np.linalg.norm(pts - ctr, axis=-1)
                out += amp * np.sinc((k * r) / math.pi)
            return out

        def u_br(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            s = pts @ qv - 0.2
            return _bessel_sum(pts) + 0.4 / (1.0 + s * s)

        def f_br(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            s = pts @ qv - 0.2
            return (k * k) * _bessel_sum(pts) - 0.4 * 1.69 * (6.0 * s * s - 2.0) / (
                (1.0 + s * s) ** 3
            )

        return BenchmarkSource3D(name=f"{key}:{k:g}", potential=u_br, rhs=f_br)

    if key == "power_wave":
        d3 = np.array([1.0, -2.0, 2.0], dtype=np.float64) / 3.0
        alpha = 2.5
        r0_sq = 1.02 * 1.02

        def u_pw(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            p_val = np.maximum(r0_sq - np.sum(pts * pts, axis=-1), 1.0e-30)
            return (p_val**alpha) * np.cos(6.0 * (pts @ d3))

        def f_pw(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            r2 = np.sum(pts * pts, axis=-1)
            p_val = np.maximum(r0_sq - r2, 1.0e-30)
            xd = pts @ d3
            c = np.cos(6.0 * xd)
            s = np.sin(6.0 * xd)
            return (
                c
                * (
                    6.0 * alpha * (p_val ** (alpha - 1.0))
                    - 4.0 * alpha * (alpha - 1.0) * r2 * (p_val ** (alpha - 2.0))
                    + 36.0 * (p_val**alpha)
                )
                - 24.0 * alpha * (p_val ** (alpha - 1.0)) * xd * s
            )

        return BenchmarkSource3D(name=key, potential=u_pw, rhs=f_pw)

    if key == "gaussian_peak":
        ctr = np.asarray(peak_center, dtype=np.float64).reshape(3)
        sig = float(peak_width)
        inv_s2 = 1.0 / (sig * sig)

        def u_gauss(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            r2 = np.sum((pts - ctr) ** 2, axis=-1)
            return np.exp(-0.5 * r2 * inv_s2)

        def f_gauss(x: np.ndarray) -> np.ndarray:
            pts = np.asarray(x, dtype=np.float64)
            r2 = np.sum((pts - ctr) ** 2, axis=-1)
            return (3.0 * inv_s2 - r2 * (inv_s2 * inv_s2)) * np.exp(
                -0.5 * r2 * inv_s2
            )

        return BenchmarkSource3D(
            name=f"{key}:{sig:g}", potential=u_gauss, rhs=f_gauss
        )

    raise ValueError(f"unknown benchmark source {name!r}")


def add_nodal_noise(
    f_inside: np.ndarray,
    eps: float,
    seed: int,
) -> np.ndarray:
    """Add i.i.d. Gaussian noise ``eps * max|f_inside| * N(0, 1)`` to interior nodes.

    Uses ``np.random.default_rng(1000 + seed).standard_normal(len(f_inside))``
    to provide reproducible noisy source realizations.
    """
    vals = np.asarray(f_inside, dtype=np.float64)
    if eps <= 0.0 or len(vals) == 0:
        return vals.copy()
    scale = float(eps) * float(np.max(np.abs(vals)))
    rng = np.random.default_rng(1000 + int(seed))
    return vals + scale * rng.standard_normal(vals.shape)
