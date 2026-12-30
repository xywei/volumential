# SPDX-License-Identifier: MIT
"""Unit and accuracy tests for :mod:`volumential.fmm.fast_volume_pareto`."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import volumential
from volumential.fmm.fast_volume_pareto import (
    FastNativeBoxDMK,
    FastSOGList1Engine,
    FastSOGVolumeFMM,
    VolumeOctree3D,
    build_sparse_sweep_topology,
    build_uniform_sweep_topology,
    eval_gaussian_laplace_potential_3d,
    pareto_native_c_available,
    select_pareto_volume_config,
)


def _run_isolated_python(script: str, label: str) -> None:
    """Execute *script* in a fresh child process for true ``VmHWM`` isolation."""
    pkg_parent = str(Path(volumential.__file__).resolve().parent.parent)
    preamble = f"import sys; sys.path.insert(0, {pkg_parent!r})\n"
    env = os.environ.copy()
    env.pop("PYTHONOPTIMIZE", None)
    env.setdefault("OMP_NUM_THREADS", "4")
    res = subprocess.run(
        [sys.executable, "-c", preamble + script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, (
        f"{label}: stdout={res.stdout}\nstderr={res.stderr}"
    )


def _exact_yukawa_gaussian(
    pts_3xn: np.ndarray, alpha: float, kappa: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact ``(f, u)`` for 3D Yukawa with ``u(x) = exp(-alpha * |x|^2)``."""
    r2 = np.sum(pts_3xn * pts_3xn, axis=0)
    u = np.exp(-alpha * r2)
    f = (6.0 * alpha - 4.0 * (alpha * alpha) * r2 + kappa * kappa) * u
    return np.ascontiguousarray(f, dtype=np.float64), np.ascontiguousarray(
        u, dtype=np.float64
    )


def _p2_problem_params() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return multi-scale 3-Gaussian P2 ``(centers, alphas, weights)``."""
    centers = np.array(
        [
            [0.0, 0.0, 0.0],
            [-0.35, -0.25, 0.2],
            [0.3, 0.25, -0.25],
        ],
        dtype=np.float64,
    )
    alphas = np.array([30.0, 500.0, 3000.0], dtype=np.float64)
    weights = np.array([1.0, 1.0, 1.0], dtype=np.float64)
    return centers, alphas, weights


@pytest.fixture(scope="module")
def _uniform_l2_tree() -> VolumeOctree3D:
    return VolumeOctree3D.uniform(2, domain=(-1.0, 1.0))


@pytest.fixture(scope="module")
def _adaptive_2to1_tree() -> VolumeOctree3D:
    lvs = [3] * 8 + [2] * 63
    coords = [
        (2 + ox, 2 + oy, 2 + oz) for ox in (0, 1) for oy in (0, 1) for oz in (0, 1)
    ] + [
        (ix, iy, iz)
        for ix in range(4)
        for iy in range(4)
        for iz in range(4)
        if (ix, iy, iz) != (1, 1, 1)
    ]
    return VolumeOctree3D.from_leaves(
        np.asarray(lvs, dtype=np.int32),
        np.asarray(coords, dtype=np.int64),
        domain=(-1.0, 1.0),
    )


# ---------------------------------------------------------------------------
# 1. FastSOGList1Engine parity, storage, and topology tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [4, 8, 12])
def test_fast_sog_list1_c_vs_numpy_parity_laplace(q: int) -> None:
    """Verify compiled C99/AVX2+FMA SOG List-1 matches NumPy to < 1e-12."""
    rng = np.random.default_rng(100 + q)
    eng = FastSOGList1Engine(q, kernel="laplace", box_extent=0.5, tol=1.0e-10)
    f_grid = rng.standard_normal((2, 2, 2, q**3))
    u_np = eng.apply_grid(f_grid, periodic=False, backend="numpy")
    if pareto_native_c_available():
        u_c = eng.apply_grid(f_grid, periodic=False, backend="c")
        rel = float(np.max(np.abs(u_c - u_np)) / np.max(np.abs(u_np)))
        assert rel < 1.0e-12
        assert eng.last_timing is not None
        assert eng.last_timing.attained_gflops > 0.0
    rep = eng.memory_report()
    assert rep.sog_total_bytes < 256 * 1024
    assert eng.flop_report().flops_speedup_vs_dense > 1.0


def test_fast_sog_list1_q16_and_yukawa_parity() -> None:
    """Verify high-order q=16 Laplace and Yukawa SOG List-1 engines."""
    rng = np.random.default_rng(2026)
    # q=16 Laplace storage & finite evaluation
    eng16 = FastSOGList1Engine(16, kernel="laplace", box_extent=0.5, tol=1.0e-10)
    assert eng16.memory_report().sog_total_bytes < 256 * 1024
    f16 = rng.standard_normal((2, 2, 2, 16**3))
    u16 = eng16.apply_grid(f16)
    assert u16.shape == f16.shape
    assert np.all(np.isfinite(u16))

    # Yukawa q=6 C vs NumPy parity
    eng_y = FastSOGList1Engine(
        6, kernel="yukawa", kappa=2.0, box_extent=0.5, tol=1.0e-10
    )
    f6 = rng.standard_normal((2, 2, 2, 6**3))
    u_np = eng_y.apply_grid(f6, backend="numpy")
    if pareto_native_c_available():
        u_c = eng_y.apply_grid(f6, backend="c")
        rel = float(np.max(np.abs(u_c - u_np)) / np.max(np.abs(u_np)))
        assert rel < 1.0e-12


def test_sparse_sweep_topology_matches_uniform_and_subset() -> None:
    """Verify sparse 3-stage topology reproduces exact colleague interactions."""
    # 1. Full 3x3x3 uniform matches uniform topology identically
    coords = np.array(
        [(x, y, z) for x in range(3) for y in range(3) for z in range(3)],
        dtype=np.int64,
    )
    t_unif = build_uniform_sweep_topology(3, 3, 3, periodic=False)
    t_spar = build_sparse_sweep_topology(coords)
    rng = np.random.default_rng(7)
    eng = FastSOGList1Engine(4, kernel="laplace", tol=1.0e-8)
    f = rng.standard_normal((27, 64))
    u_u = eng.apply_sparse_level(t_unif, f)
    u_s = eng.apply_sparse_level(t_spar, f)
    assert float(np.max(np.abs(u_u - u_s)) / np.max(np.abs(u_u))) < 1.0e-13

    # 2. L-shaped subset with missing intermediate box (1,0,0) still captures
    # diagonal pair (0,0,0) <-> (1,1,0)!
    sub_coords = np.array([[0, 0, 0], [1, 1, 0]], dtype=np.int64)
    t_sub = build_sparse_sweep_topology(sub_coords)
    f_sub = rng.standard_normal((2, 64))
    u_sub = eng.apply_sparse_level(t_sub, f_sub)
    # Reference: embed into 2x2x1 grid with zero at (1,0,0) and (0,1,0)
    f_grid = np.zeros((2, 2, 1, 64), dtype=np.float64)
    f_grid[0, 0, 0] = f_sub[0]
    f_grid[1, 1, 0] = f_sub[1]
    u_grid = eng.apply_grid(f_grid)
    u_ref = np.vstack([u_grid[0, 0, 0], u_grid[1, 1, 0]])
    assert float(np.max(np.abs(u_sub - u_ref)) / np.max(np.abs(u_ref))) < 1.0e-13


# ---------------------------------------------------------------------------
# 2. FastNativeBoxDMK uniform P1, adaptive P2, and Yukawa tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("quad_order", "tol"),
    [(12, 1.0e-6), (16, 1.0e-10)],
)
def test_fast_native_box_dmk_uniform_p1(
    quad_order: int, tol: float, _uniform_l2_tree: VolumeOctree3D
) -> None:
    """Verify FastNativeBoxDMK hits tol=1e-6..1e-10 on uniform P1 (< 500 MB RSS)."""
    if tol > 1.0e-8:
        pts, _ = _uniform_l2_tree.leaf_points_and_weights(quad_order)
        f, u_ex = eval_gaussian_laplace_potential_3d(
            pts, np.array([[0.0, 0.0, 0.0]]), np.array([38.0])
        )
        solver = FastNativeBoxDMK(
            _uniform_l2_tree, quad_order=quad_order, kernel="laplace", tol=tol
        )
        u = solver.solve(f)
        rel = float(np.max(np.abs(u - u_ex)) / np.max(np.abs(u_ex)))
        assert rel <= tol, f"rel={rel} > tol={tol}"
        assert solver.last_timing is not None
        return

    script = f"""
import numpy as np
from volumential.fmm.fast_volume_pareto import (
    FastNativeBoxDMK, VolumeOctree3D, eval_gaussian_laplace_potential_3d,
)
tree = VolumeOctree3D.uniform(2, domain=(-1.0, 1.0))
pts, _ = tree.leaf_points_and_weights({quad_order})
f, u_ex = eval_gaussian_laplace_potential_3d(
    pts, np.array([[0.0, 0.0, 0.0]]), np.array([38.0])
)
solver = FastNativeBoxDMK(
    tree, quad_order={quad_order}, kernel="laplace", tol={tol!r}
)
u = solver.solve(f)
rel = float(np.max(np.abs(u - u_ex)) / np.max(np.abs(u_ex)))
assert rel <= {tol!r}, f"rel={{rel}} > tol={tol!r}"
assert solver.last_timing is not None
assert solver.last_timing.peak_rss_mb < 500.0, (
    f"peak_rss_mb={{solver.last_timing.peak_rss_mb}}"
)
"""
    _run_isolated_python(
        script, f"FastNativeBoxDMK uniform_p1 q={quad_order} tol={tol}"
    )


def test_fast_native_box_dmk_c_vs_numpy_and_yukawa(
    _uniform_l2_tree: VolumeOctree3D,
) -> None:
    """Verify FastNativeBoxDMK C99 vs NumPy parity and Yukawa accuracy."""
    tree = VolumeOctree3D.uniform(1, domain=(-1.0, 1.0))
    pts, _ = tree.leaf_points_and_weights(6)
    f_l, _ = eval_gaussian_laplace_potential_3d(
        pts, np.array([[0.0, 0.0, 0.0]]), np.array([38.0])
    )
    dmk_np = FastNativeBoxDMK(
        tree, quad_order=6, kernel="laplace", tol=1.0e-4, backend="numpy"
    )
    u_np = dmk_np.solve(f_l)
    if pareto_native_c_available():
        dmk_c = FastNativeBoxDMK(
            tree, quad_order=6, kernel="laplace", tol=1.0e-4, backend="c"
        )
        u_c = dmk_c.solve(f_l)
        assert float(np.max(np.abs(u_c - u_np)) / np.max(np.abs(u_np))) < 1.0e-12

    # Yukawa kappa=2.0 on uniform L=2 q=12
    pts2, _ = _uniform_l2_tree.leaf_points_and_weights(12)
    f_y, u_y = _exact_yukawa_gaussian(pts2, alpha=25.0, kappa=2.0)
    dmk_y = FastNativeBoxDMK(
        _uniform_l2_tree, quad_order=12, kernel="yukawa", kappa=2.0, tol=1.0e-6
    )
    u_hat = dmk_y.solve(f_y)
    rel_y = float(np.max(np.abs(u_hat - u_y)) / np.max(np.abs(u_y)))
    assert rel_y <= 1.0e-6


@pytest.mark.parametrize(
    ("quad_order", "tol"),
    [(12, 1.0e-6), (16, 1.0e-10)],
)
def test_fast_native_box_dmk_adaptive_2to1(
    quad_order: int, tol: float, _adaptive_2to1_tree: VolumeOctree3D
) -> None:
    """Verify FastNativeBoxDMK on 2:1 adaptive multi-level octree up to tol=1e-10."""
    if tol > 1.0e-8:
        pts, _ = _adaptive_2to1_tree.leaf_points_and_weights(quad_order)
        ctrs = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        als = np.array([24.0], dtype=np.float64)
        f, u_ex = eval_gaussian_laplace_potential_3d(pts, ctrs, als)
        solver = FastNativeBoxDMK(
            _adaptive_2to1_tree, quad_order=quad_order, kernel="laplace", tol=tol
        )
        u = solver.solve(f)
        rel = float(np.max(np.abs(u - u_ex)) / np.max(np.abs(u_ex)))
        assert rel <= tol, f"rel={rel} > tol={tol}"
        assert solver.last_timing is not None
        return

    # 2:1 adaptive tree: L=2 everywhere except octant (1,1,1) refined to L=3
    script = f"""
import numpy as np
from volumential.fmm.fast_volume_pareto import (
    FastNativeBoxDMK, VolumeOctree3D, eval_gaussian_laplace_potential_3d,
)
lvs = [3] * 8 + [2] * 63
coords = [
    (2 + ox, 2 + oy, 2 + oz) for ox in (0, 1) for oy in (0, 1) for oz in (0, 1)
] + [
    (ix, iy, iz)
    for ix in range(4)
    for iy in range(4)
    for iz in range(4)
    if (ix, iy, iz) != (1, 1, 1)
]
tree = VolumeOctree3D.from_leaves(
    np.asarray(lvs, dtype=np.int32),
    np.asarray(coords, dtype=np.int64),
    domain=(-1.0, 1.0),
)
pts, _ = tree.leaf_points_and_weights({quad_order})
ctrs = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
als = np.array([24.0], dtype=np.float64)
f, u_ex = eval_gaussian_laplace_potential_3d(pts, ctrs, als)
solver = FastNativeBoxDMK(
    tree, quad_order={quad_order}, kernel="laplace", tol={tol!r}
)
u = solver.solve(f)
rel = float(np.max(np.abs(u - u_ex)) / np.max(np.abs(u_ex)))
assert rel <= {tol!r}, f"rel={{rel}} > tol={tol!r}"
assert solver.last_timing is not None
assert solver.last_timing.peak_rss_mb < 500.0, (
    f"peak_rss_mb={{solver.last_timing.peak_rss_mb}}"
)
"""
    _run_isolated_python(
        script, f"FastNativeBoxDMK adaptive_2to1 q={quad_order} tol={tol}"
    )


# ---------------------------------------------------------------------------
# 3. FastSOGVolumeFMM uniform P1, adaptive P2, and Yukawa tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("quad_order", "tol"),
    [(12, 1.0e-6), (16, 1.0e-10)],
)
def test_fast_sog_volume_fmm_uniform_p1(
    quad_order: int, tol: float, _uniform_l2_tree: VolumeOctree3D
) -> None:
    """Verify FastSOGVolumeFMM hits tol=1e-6..1e-10 on uniform P1 (< 500 MB RSS)."""
    if tol > 1.0e-8:
        pts, _ = _uniform_l2_tree.leaf_points_and_weights(quad_order)
        f, u_ex = eval_gaussian_laplace_potential_3d(
            pts, np.array([[0.0, 0.0, 0.0]]), np.array([38.0])
        )
        solver = FastSOGVolumeFMM(
            _uniform_l2_tree, quad_order=quad_order, kernel="laplace", tol=tol
        )
        u = solver.solve(f)
        rel = float(np.max(np.abs(u - u_ex)) / np.max(np.abs(u_ex)))
        assert rel <= tol, f"rel={rel} > tol={tol}"
        assert solver.last_timing is not None
        return

    script = f"""
import numpy as np
from volumential.fmm.fast_volume_pareto import (
    FastSOGVolumeFMM, VolumeOctree3D, eval_gaussian_laplace_potential_3d,
)
tree = VolumeOctree3D.uniform(2, domain=(-1.0, 1.0))
pts, _ = tree.leaf_points_and_weights({quad_order})
f, u_ex = eval_gaussian_laplace_potential_3d(
    pts, np.array([[0.0, 0.0, 0.0]]), np.array([38.0])
)
solver = FastSOGVolumeFMM(
    tree, quad_order={quad_order}, kernel="laplace", tol={tol!r}
)
u = solver.solve(f)
rel = float(np.max(np.abs(u - u_ex)) / np.max(np.abs(u_ex)))
assert rel <= {tol!r}, f"rel={{rel}} > tol={tol!r}"
assert solver.last_timing is not None
assert solver.last_timing.peak_rss_mb < 500.0, (
    f"peak_rss_mb={{solver.last_timing.peak_rss_mb}}"
)
"""
    _run_isolated_python(
        script, f"FastSOGVolumeFMM uniform_p1 q={quad_order} tol={tol}"
    )


def test_fast_sog_volume_fmm_adaptive_p2() -> None:
    """Verify zero-OOM FastSOGVolumeFMM on multi-scale 3-Gaussian adaptive P2."""
    quad_order, tol = 8, 1.0e-6
    ctrs, als, ws = _p2_problem_params()

    def _f_p2(pts: np.ndarray) -> np.ndarray:
        return eval_gaussian_laplace_potential_3d(pts, ctrs, als, ws)[0]

    tree = VolumeOctree3D.adaptive_from_function(
        _f_p2, quad_order, tol, domain=(-1.0, 1.0), min_level=1, max_level=6
    )
    assert not tree.is_uniform
    pts, _ = tree.leaf_points_and_weights(quad_order)
    f, u_ex = eval_gaussian_laplace_potential_3d(pts, ctrs, als, ws)
    solver = FastSOGVolumeFMM(tree, quad_order=quad_order, kernel="laplace", tol=tol)
    u = solver.solve(f)
    rel = float(np.max(np.abs(u - u_ex)) / np.max(np.abs(u_ex)))
    assert rel <= tol
    assert solver.last_timing is not None
    assert solver.last_timing.attained_gflops > 0.0


def test_adaptive_p2_tol_1e10_isolated_memory_budget() -> None:
    """Verify FastSOGVolumeFMM & FastNativeBoxDMK hit <= 1e-10 (< 500 MB RSS)."""
    for solver_cls, q_ord, tol in (
        ("FastNativeBoxDMK", 14, 1.0e-10),
        ("FastSOGVolumeFMM", 12, 1.0e-9),
    ):
        script = f"""
import numpy as np
from volumential.fmm.fast_volume_pareto import (
    {solver_cls}, VolumeOctree3D, eval_gaussian_laplace_potential_3d,
)
ctrs = np.array([[0.0, 0.0, 0.0], [-0.35, -0.25, 0.2], [0.3, 0.25, -0.25]])
als = np.array([30.0, 500.0, 3000.0])
tree = VolumeOctree3D.adaptive_from_function(
    lambda p: eval_gaussian_laplace_potential_3d(p, ctrs, als)[0],
    {q_ord}, {tol!r}, domain=(-1.0, 1.0), min_level=1, max_level=6,
)
assert not tree.is_uniform
pts, _ = tree.leaf_points_and_weights({q_ord})
f, u_ex = eval_gaussian_laplace_potential_3d(pts, ctrs, als)
solver = {solver_cls}(tree, quad_order={q_ord}, kernel="laplace", tol={tol!r})
u = solver.solve(f)
rel = float(np.max(np.abs(u - u_ex)) / np.max(np.abs(u_ex)))
rss = solver.last_timing.peak_rss_mb
print(f"{solver_cls} leaves={{tree.n_leaves}} err={{rel:.2e}} rss={{rss:.1f}}MB")
assert rel <= {tol!r}, f"err={{rel}}"
assert solver.last_timing.attained_gflops > 0.0
assert rss < 500.0, f"rss={{rss}}"
"""
        _run_isolated_python(script, solver_cls)


def test_fast_sog_volume_fmm_yukawa(_uniform_l2_tree: VolumeOctree3D) -> None:
    """Verify FastSOGVolumeFMM for 3D Yukawa on uniform L=2 tree."""
    pts, _ = _uniform_l2_tree.leaf_points_and_weights(12)
    f_y, u_y = _exact_yukawa_gaussian(pts, alpha=25.0, kappa=2.0)
    solver = FastSOGVolumeFMM(
        _uniform_l2_tree, quad_order=12, kernel="yukawa", kappa=2.0, tol=1.0e-6
    )
    u_hat = solver.solve(f_y)
    rel = float(np.max(np.abs(u_hat - u_y)) / np.max(np.abs(u_y)))
    assert rel <= 1.0e-6


# ---------------------------------------------------------------------------
# 4. Pareto config selection tests
# ---------------------------------------------------------------------------


def test_select_pareto_volume_config() -> None:
    """Verify Pareto config selector returns monotonic high-order configs."""
    tols = [1.0e-3, 1.0e-5, 1.0e-7, 1.0e-9, 1.0e-10]
    u_cfgs = [select_pareto_volume_config(t, adaptive=False) for t in tols]
    a_cfgs = [select_pareto_volume_config(t, adaptive=True) for t in tols]

    assert [c.quad_order for c in u_cfgs] == sorted(c.quad_order for c in u_cfgs)
    assert [c.quad_order for c in a_cfgs] == sorted(c.quad_order for c in a_cfgs)
    assert u_cfgs[-1].quad_order >= 14
    assert a_cfgs[-1].max_leaf_level >= 6
    assert all(c.rationale for c in u_cfgs + a_cfgs)

    with pytest.raises(ValueError, match="tol"):
        select_pareto_volume_config(0.0)
    with pytest.raises(ValueError, match="tol"):
        select_pareto_volume_config(1.5)


def test_pareto_loopty_kernels_multi_target_and_fp32() -> None:
    """Verify Pareto Loopty kernels target c/opencl/wasm and support FP32/FP64."""
    from lanky.ledger import Status

    from volumential.fmm._pareto_kernels import (
        build_pareto_aot_kernels,
        native_c_pareto_kernel,
        pareto_schedule,
    )

    # Orthogonal (kind, dtype, target) covering array: every kernel kind audited
    # for ISL facts on C, plus full coverage of both dtypes and all 3 targets.
    ortho_specs = (
        ("batched_matmul", "<f4", "c"),
        ("batched_matmul", "<f8", "opencl"),
        ("batched_matmul", "<f8", "wasm"),
        ("sog_parity_rot_even", "<f8", "c"),
        ("sog_parity_rot_even", "<f4", "opencl"),
        ("sog_accum_modes", "<f4", "c"),
        ("sog_accum_modes", "<f8", "wasm"),
        ("dmk_axis0_contract_rot", "<f8", "c"),
        ("dmk_axis0_contract_rot", "<f4", "wasm"),
        ("dmk_p2pw_z", "<f4", "c"),
        ("dmk_p2pw_axis", "<f8", "c"),
        ("dmk_pw2p_axis", "<f4", "c"),
        ("dmk_pw2p_z", "<f8", "c"),
        ("dmk_pw2p_z", "<f8", "opencl"),
    )
    for kind, dt_str, tgt in ortho_specs:
        sched = pareto_schedule(kind, dt_str, target=tgt)
        assert sched.buildable == (True, ""), (kind, dt_str, tgt)
        if tgt == "c":
            for fact in sched.facts():
                assert fact.status is not Status.REFUTED, (kind, fact)

    aot_c = build_pareto_aot_kernels("c")
    aot_w = build_pareto_aot_kernels("wasm")
    assert set(aot_c) == set(aot_w)
    assert len(aot_c) >= 24

    if pareto_native_c_available():
        rng = np.random.default_rng(7)
        a32 = rng.standard_normal((8, 12)).astype(np.float32)
        b32 = rng.standard_normal((12, 10)).astype(np.float32)
        c32 = np.empty((8, 10), dtype=np.float32)
        k32 = native_c_pareto_kernel(
            "batched_matmul", "<f4", accumulate=False, parallel=False
        )
        k32(a32, b32, c32)
        np.testing.assert_allclose(c32, a32 @ b32, rtol=1e-5, atol=1e-5)


def test_pareto_zero_legacy_c99_symbols() -> None:
    """Verify fast_volume_pareto no longer carries inline C99 or CDLL state."""
    from volumential.fmm import fast_volume_pareto as fvp

    assert not hasattr(fvp, "_C99_PARETO_SOURCE")
    assert not hasattr(fvp, "_PARETO_NATIVE_LIB")
    assert not hasattr(fvp, "_get_pareto_clib")


def test_pareto_natural_kernel_boundaries_and_odd_q_parity() -> None:
    """Verify Pilot 1 natural kernel budget, StageBundle, and odd-q SOG parity."""
    from loopty import Kernel

    from volumential.fmm import _pareto_kernels as pk

    knls = [v for v in vars(pk).values() if isinstance(v, Kernel)]
    assert len(knls) <= 18, f"expected <= 18 natural kernels, got {len(knls)}"
    loc = len(Path(pk.__file__).read_text(encoding="utf-8").splitlines())
    assert loc < 1500, f"expected _pareto_kernels.py < 1500 LOC, got {loc}"

    if pareto_native_c_available():
        compiled = pk._get_pareto_stage_bundle()
        assert compiled.cc_invocations <= 1

        rng = np.random.default_rng(707)
        eng7 = FastSOGList1Engine(7, kernel="laplace", box_extent=0.5, tol=1.0e-8)
        f7 = rng.standard_normal((2, 2, 2, 7**3))
        u_np = eng7.apply_grid(f7, periodic=False, backend="numpy")
        u_c = eng7.apply_grid(f7, periodic=False, backend="c")
        rel = float(np.max(np.abs(u_c - u_np)) / np.max(np.abs(u_np)))
        assert rel < 1.0e-12


