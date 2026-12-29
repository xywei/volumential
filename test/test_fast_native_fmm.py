# SPDX-License-Identifier: MIT
"""Deterministic unit & accuracy tests for ``volumential.fmm.fast_native_fmm``.

Tests both end-to-end pure-host (zero PyOpenCL, zero ``boxtree``) modes:

1. :class:`~volumential.fmm.fast_native_fmm.FastNativePointFMM` (3D Laplace and
   3D Yukawa point sums against compiled C99 direct summation across
   tolerances, normalizations, layouts, and edge cases).
2. :class:`~volumential.fmm.fast_native_fmm.FastNativeVolumeFMM` (3D Laplace and
   3D Yukawa smooth volume potentials against exact analytic solutions across
   ``q = 4, 6`` and parity between the C99/OpenMP and Python List-1 drivers).
"""

from __future__ import annotations

import functools
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from volumential.fmm.fast_native_fmm import (
    FastNativePointFMM,
    FastNativePointFMMConfig,
    FastNativeVolumeFMM,
    FastNativeVolumeFMMConfig,
    clear_fast_native_volume_table_cache,
    direct_sum_3d,
    fast_native_point_fmm,
    make_fast_native_point_fmm,
    make_fast_native_volume_fmm,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.linalg.norm(a - b) / denom)


def _rel_linf(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.max(np.abs(b)))
    if denom == 0.0:
        return 0.0
    return float(np.max(np.abs(a - b)) / denom)


def _exact_gaussian_3d(
    pts: np.ndarray, kernel: str, kappa: float = 0.0, alpha: float = 38.0
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact ``(f, u)`` for ``u(x) = exp(-alpha * |x|^2)``."""
    r2 = np.sum(pts * pts, axis=-1)
    u = np.exp(-alpha * r2)
    f = (6.0 * alpha - 4.0 * (alpha**2) * r2) * u
    if kernel == "yukawa":
        f = f + (kappa**2) * u
    return np.ascontiguousarray(f, dtype=np.float64), np.ascontiguousarray(
        u, dtype=np.float64
    )


def test_direct_sum_3d_matches_numpy_reference() -> None:
    """Verify compiled C99 direct_sum_3d against pure-NumPy pairwise sums."""
    rng = np.random.default_rng(7)
    n = 64
    pts = rng.uniform(-1.0, 1.0, size=(3, n))
    q = rng.standard_normal(n)

    dx = pts[0, :, None] - pts[0, None, :]
    dy = pts[1, :, None] - pts[1, None, :]
    dz = pts[2, :, None] - pts[2, None, :]
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    with np.errstate(divide="ignore", invalid="ignore"):
        g_lap = np.where(r > 0.0, 1.0 / (4.0 * math.pi * r), 0.0)
        g_yuk = np.where(r > 0.0, np.exp(-2.0 * r) / (4.0 * math.pi * r), 0.0)

    u_lap_np = g_lap @ q
    u_yuk_np = g_yuk @ q

    u_lap_c = direct_sum_3d(pts, q, kernel="laplace", normalization="green")
    u_yuk_c = direct_sum_3d(
        pts, q, kernel="yukawa", kappa=2.0, normalization="green"
    )
    u_lap_raw = direct_sum_3d(pts.T, q, kernel="laplace", normalization="raw")

    assert _rel_linf(u_lap_c, u_lap_np) < 1e-14
    assert _rel_linf(u_yuk_c, u_yuk_np) < 1e-14
    assert _rel_linf(u_lap_raw, 4.0 * math.pi * u_lap_np) < 1e-14

    sub = np.array([0, 7, 31, 63], dtype=np.int64)
    u_sub = direct_sum_3d(pts, q, kernel="laplace", target_indices=sub)
    assert _rel_linf(u_sub, u_lap_np[sub]) < 1e-14


@functools.cache
def _point_fmm_reference(
    kernel: str, kappa: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build deterministic N=1500 cloud and exact C99 direct-sum reference once."""
    rng = np.random.default_rng(101)
    n = 1500
    pts = rng.uniform(-1.0, 1.0, size=(3, n))
    q = rng.standard_normal(n)
    u_ref = direct_sum_3d(pts, q, kernel=kernel, kappa=kappa, normalization="green")
    return pts, q, u_ref


@pytest.fixture(scope="module", autouse=True)
def _clear_fast_native_fmm_test_caches():
    yield
    _point_fmm_reference.cache_clear()


@pytest.mark.parametrize(
    ("kernel", "kappa", "tol", "level", "expected_l2"),
    [
        ("laplace", 0.0, 1e-6, 3, 1e-6),
        ("laplace", 0.0, 1e-9, 3, 1e-9),
        ("laplace", 0.0, 1e-12, 2, 1e-12),
        ("yukawa", 2.0, 1e-6, 3, 1e-6),
        ("yukawa", 2.0, 1e-9, 3, 1e-9),
    ],
)
def test_fast_native_point_fmm_accuracy(
    kernel: str,
    kappa: float,
    tol: float,
    level: int,
    expected_l2: float,
) -> None:
    """Verify FastNativePointFMM against exact C99 direct summation."""
    pts, q, u_ref = _point_fmm_reference(kernel, kappa)
    n = pts.shape[1]
    solver = make_fast_native_point_fmm(
        pts,
        kernel=kernel,  # type: ignore[arg-type]
        kappa=kappa,
        tol=tol,
        level=level,
        precision="fp64",
    )
    td: dict[str, float] = {}
    u = solver.evaluate(q, timing_data=td)

    assert u.shape == (n,)
    assert np.all(np.isfinite(u))
    assert _rel_l2(u, u_ref) < expected_l2
    assert td["near_field_s"] >= 0.0
    assert td["far_field_s"] >= 0.0
    assert td["total_s"] > 0.0
    assert solver.last_timing is not None
    assert solver.last_timing.tree_setup_s >= 0.0


def test_fast_native_point_fmm_normalization_layouts_and_direct_helper() -> None:
    """Verify ``raw`` normalization, ``(N, 3)`` layout, ``level=0``, and one-shot."""
    rng = np.random.default_rng(202)
    n = 512
    pts_nx3 = rng.uniform(-0.5, 1.5, size=(n, 3))
    q = rng.standard_normal(n)

    solver = FastNativePointFMM(
        pts_nx3,
        FastNativePointFMMConfig(
            kernel="laplace",
            tol=1e-6,
            normalization="raw",
            level=2,
            precision="fp64",
        ),
    )
    u_fmm = solver.evaluate(q)
    u_dir = solver.evaluate_direct(q)
    assert _rel_l2(u_fmm, u_dir) < 1e-6

    sub = np.array([3, 19, 255], dtype=np.int64)
    u_dir_sub = solver.evaluate_direct(q, target_indices=sub)
    assert _rel_linf(u_dir_sub, u_dir[sub]) < 1e-14

    # One-shot helper with automatic level selection (N=512 -> direct List-1 level=0)
    u_one = fast_native_point_fmm(
        pts_nx3, q, kernel="laplace", tol=1e-6, normalization="raw", precision="fp64"
    )
    assert _rel_linf(u_one, u_dir) < 1e-13

    # Empty input edge case
    empty_solver = FastNativePointFMM(np.empty((3, 0), dtype=np.float64))
    assert empty_solver.evaluate(np.empty(0, dtype=np.float64)).size == 0


def test_fast_native_point_fmm_sparse_clustered_points() -> None:
    """Verify sparse non-uniform point clouds with empty octree cells."""
    rng = np.random.default_rng(303)
    # Two separated clusters inside [-1, 1]^3 leaving most level-3 boxes empty
    c1 = rng.normal(loc=[-0.7, -0.7, -0.7], scale=0.08, size=(300, 3))
    c2 = rng.normal(loc=[0.7, 0.7, 0.7], scale=0.08, size=(300, 3))
    pts = np.vstack([c1, c2])
    q = rng.standard_normal(pts.shape[0])

    u_ref = direct_sum_3d(pts, q, kernel="yukawa", kappa=1.5)
    solver = FastNativePointFMM(
        pts, kernel="yukawa", kappa=1.5, tol=1e-6, level=3, precision="fp64"
    )
    assert solver.n_leaves < 512
    u = solver.evaluate(q)
    assert _rel_l2(u, u_ref) < 1e-6


@pytest.mark.parametrize(
    ("kernel", "kappa", "quad_order", "expected_err"),
    [
        ("laplace", 0.0, 4, 3e-3),
        ("laplace", 0.0, 6, 8e-5),
        ("yukawa", 2.0, 4, 3e-3),
        ("yukawa", 2.0, 6, 8e-5),
    ],
)
def test_fast_native_volume_fmm_analytic_gaussian(
    kernel: str,
    kappa: float,
    quad_order: int,
    expected_err: float,
) -> None:
    """Verify FastNativeVolumeFMM on exact 3D Gaussian potentials (q=4, 6)."""
    vfmm = make_fast_native_volume_fmm(
        level=3,
        quad_order=quad_order,
        kernel=kernel,  # type: ignore[arg-type]
        kappa=kappa,
        tol=1e-9,
        precision="fp64",
    )
    gp = vfmm.grid_points()
    f_grid, u_exact = _exact_gaussian_3d(gp, kernel, kappa=kappa)

    td: dict[str, float] = {}
    u = vfmm.solve(f_grid, timing_data=td)
    assert u.shape == f_grid.shape
    assert np.all(np.isfinite(u))
    assert _rel_linf(u, u_exact) < expected_err
    assert td["near_field_s"] > 0.0
    assert td["far_field_s"] > 0.0
    assert td["total_s"] > 0.0

    # Flat 1D input/output parity
    u_flat = vfmm.solve(f_grid.ravel())
    assert u_flat.shape == (vfmm.n_dof,)
    assert _rel_linf(u_flat, u.ravel()) < 1e-15


def test_fast_native_volume_fmm_c_driver_matches_python_list1_and_exact_orbit() -> (
    None
):
    """Verify C99/OpenMP List-1 driver matches apply_grid to ~1e-15."""
    clear_fast_native_volume_table_cache()
    for fmode in ("pde_conforming", "exact_orbit"):
        vfmm_c = FastNativeVolumeFMM(
            FastNativeVolumeFMMConfig(
                level=2,
                quad_order=4,
                kernel="laplace",
                tol=1e-6,
                factoring_mode=fmode,  # type: ignore[arg-type]
                precision="fp64",
                use_c_list1_driver=True,
            )
        )
        vfmm_py = FastNativeVolumeFMM(
            FastNativeVolumeFMMConfig(
                level=2,
                quad_order=4,
                kernel="laplace",
                tol=1e-6,
                factoring_mode=fmode,  # type: ignore[arg-type]
                precision="fp64",
                use_c_list1_driver=False,
            )
        )
        f_grid, u_exact = _exact_gaussian_3d(
            vfmm_c.grid_points(), "laplace", alpha=16.0
        )
        u_c = vfmm_c.solve(f_grid)
        u_py = vfmm_py.solve(f_grid)
        assert _rel_linf(u_c, u_py) < 1e-14
        assert _rel_linf(u_c, u_exact) < 2e-2

        pts_flat, w_flat = vfmm_c.flat_points_and_weights()
        assert pts_flat.shape == (3, vfmm_c.n_dof)
        assert w_flat.shape == (vfmm_c.n_dof,)
        assert math.isclose(float(np.sum(w_flat)), 8.0, rel_tol=1e-13)


def test_fast_native_fmm_input_validation() -> None:
    """Verify invalid kernel/parameter/shape inputs raise ValueError."""
    pts = np.zeros((3, 10), dtype=np.float64)
    q = np.zeros(10, dtype=np.float64)
    with pytest.raises(ValueError, match="unsupported kernel"):
        direct_sum_3d(pts, q, kernel="helmholtz")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kappa"):
        FastNativePointFMM(pts, kernel="yukawa", kappa=0.0)
    with pytest.raises(ValueError, match="kappa"):
        FastNativePointFMM(pts, kernel="laplace", kappa=1.0)
    with pytest.raises(ValueError, match="normalization"):
        direct_sum_3d(pts, q, normalization="bad")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="domain"):
        FastNativeVolumeFMM(level=2, quad_order=4, domain=(1.0, -1.0))
    with pytest.raises(ValueError, match="points_layout"):
        direct_sum_3d(pts, q, points_layout="invalid")  # type: ignore[arg-type]


def test_fast_native_point_fmm_subnormal_yukawa_and_extreme_scales() -> None:
    """Verify subnormal Yukawa exp(-710) and FP32 auto-precision scaling at 1e40."""
    # 1. Subnormal Yukawa near-field preservation (x = -710 < -708)
    pts_sub = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
        ],
        dtype=np.float64,
    )
    q_sub = np.full(5, 1.0e308, dtype=np.float64)
    u_dir = direct_sum_3d(
        pts_sub, q_sub, kernel="yukawa", kappa=710.0, normalization="raw"
    )
    solver_sub = FastNativePointFMM(
        pts_sub,
        kernel="yukawa",
        kappa=710.0,
        normalization="raw",
        level=0,
    )
    u_fmm = solver_sub.evaluate(q_sub)
    assert np.all(u_fmm > 0.0)
    assert _rel_linf(u_fmm, u_dir) < 1e-12

    # 2. Extreme FP64 charge magnitudes with precision="auto" (FP32 far-field)
    rng = np.random.default_rng(404)
    pts_ext = rng.uniform(-1.0, 1.0, size=(3, 1200))
    q_ext = rng.standard_normal(1200) * 1.0e40
    u_ref = direct_sum_3d(pts_ext, q_ext, kernel="laplace", normalization="green")
    solver_ext = FastNativePointFMM(
        pts_ext, kernel="laplace", tol=1e-6, level=3, precision="auto"
    )
    u_ext = solver_ext.evaluate(q_ext)
    assert np.all(np.isfinite(u_ext))
    assert _rel_l2(u_ext, u_ref) < 2e-6

    # 3. Extreme FP64 volume density magnitude with precision="auto"
    vfmm = FastNativeVolumeFMM(level=2, quad_order=4, kernel="laplace", tol=1e-6)
    f_grid, u_exact = _exact_gaussian_3d(
        vfmm.grid_points(), "laplace", alpha=16.0
    )
    u_vol_ext = vfmm.solve(f_grid * 1.0e40)
    assert np.all(np.isfinite(u_vol_ext))
    assert _rel_linf(u_vol_ext, u_exact * 1.0e40) < 2e-2

    # 4. Overflowing squared distance (r^2 = inf) in AVX2 Yukawa near-field -> 0.0
    pts_far = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0e155, 0.0, 0.0],
            [1.0e155, 0.0, 0.0],
            [1.0e155, 0.0, 0.0],
            [1.0e155, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    q_far = np.ones(5, dtype=np.float64)
    u_far_yuk = FastNativePointFMM(
        pts_far, kernel="yukawa", kappa=1.0, level=0
    ).evaluate(q_far)
    assert np.all(np.isfinite(u_far_yuk))
    assert u_far_yuk[0] == 0.0

    # 5. Subnormal FP64 charge scale (1e-310) & single-point 1e308 raw scale
    pts_two = np.array([[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], dtype=np.float64)
    q_tiny = np.array([1.0e-310, 0.0], dtype=np.float64)
    u_tiny = FastNativePointFMM(
        pts_two, kernel="laplace", tol=1e-6, level=2, precision="fp64"
    ).evaluate(q_tiny)
    assert np.all(np.isfinite(u_tiny))
    assert u_tiny[1] > 0.0

    u_single = FastNativePointFMM(
        np.zeros((1, 3), dtype=np.float64),
        kernel="laplace",
        normalization="raw",
        level=2,
        precision="fp64",
    ).evaluate(np.array([1.0e308], dtype=np.float64))
    assert np.all(np.isfinite(u_single))
    assert u_single[0] == 0.0


def test_fast_native_points_layout_3x3_disambiguation() -> None:
    """Verify explicit points_layout disambiguates (3, 3) point arrays."""
    pts = np.array(
        [
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 2.0],
            [0.0, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    q = np.array([1.0, 2.0, 3.0], dtype=np.float64)

    u_nx3 = direct_sum_3d(pts, q, normalization="raw", points_layout="Nx3")
    u_3xn = direct_sum_3d(pts, q, normalization="raw", points_layout="3xN")
    u_3xn_from_t = direct_sum_3d(pts.T, q, normalization="raw", points_layout="Nx3")
    assert _rel_linf(u_3xn, u_3xn_from_t) < 1e-14
    assert not np.allclose(u_nx3, u_3xn)

    fmm_3xn = FastNativePointFMM(
        pts, normalization="raw", level=0, points_layout="3xN"
    )
    fmm_nx3 = FastNativePointFMM(
        pts, normalization="raw", level=0, points_layout="Nx3"
    )
    assert _rel_linf(fmm_3xn.evaluate(q), u_3xn) < 1e-14
    assert _rel_linf(fmm_nx3.evaluate(q), u_nx3) < 1e-14


def test_fast_native_fmm_thread_safety() -> None:
    """Verify concurrent evaluate/solve calls on shared solver instances."""
    rng = np.random.default_rng(505)
    pts = rng.uniform(-1.0, 1.0, size=(3, 800))
    pfmm = FastNativePointFMM(pts, kernel="laplace", tol=1e-6, level=2)
    qs = [rng.standard_normal(800) for _ in range(4)]
    expected_p = [pfmm.evaluate(qi) for qi in qs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        got_p = list(pool.map(pfmm.evaluate, qs))
    for got, exp in zip(got_p, expected_p, strict=True):
        assert _rel_linf(got, exp) < 1e-14

    vfmm = FastNativeVolumeFMM(level=2, quad_order=4, kernel="laplace", tol=1e-6)
    shape_v = (vfmm.nb, vfmm.nb, vfmm.nb, vfmm.n_q)
    fs = [rng.standard_normal(shape_v) for _ in range(4)]
    expected_v = [vfmm.solve(fi) for fi in fs]
    with ThreadPoolExecutor(max_workers=4) as pool:
        got_v = list(pool.map(vfmm.solve, fs))
    for got, exp in zip(got_v, expected_v, strict=True):
        assert _rel_linf(got, exp) < 1e-14
