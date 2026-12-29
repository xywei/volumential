# SPDX-License-Identifier: MIT
"""Regression tests for narrow-precision rescaling, high-order auto-precision,
Orbit-SVD nodal-norm scaling, and native-CPU precision selection in 3D box codes.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import math
import sys

import numpy as np
import pytest
from scipy.special import erf

import sumpy.kernel as sk

from volumential._runtime.precision import (
    AUTO_FP64_MAX_EPS,
    LINEAR_RESCALE_MAX_ABS,
    LINEAR_RESCALE_MIN_ABS,
    PrecisionPolicy,
    auto_precision_tol_for_quad_order,
    compute_linear_rescale_factor,
)
from volumential.fmm.exp_m2l import make_exp_m2l_solver, select_exp_m2l_order
from volumential.fmm.near_field_manager import clear_near_field_cache
from volumential.fmm.taylor_m2l import make_taylor_m2l_solver
from volumential.mesh.meshgen import MeshGen3D, build_geometry_info
from volumential.mesh.tree import QuadratureOnBoxTree, adapt_boxtree


def _malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS on Linux."""
    if sys.platform != "linux":
        return
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(scope="module", autouse=True)
def _release_module_memory():
    """Keep worker RSS bounded after 3D box-code precision tests."""
    yield
    clear_near_field_cache()
    gc.collect()
    _malloc_trim()


def _exact_gaussian_potential(
    pts: np.ndarray,
    alpha: float,
    center: tuple[float, float, float],
    amplitude: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(f, u)`` solving ``-Delta u = f`` for ``f = A exp(-a r^2)``."""
    dx = pts[0] - center[0]
    dy = pts[1] - center[1]
    dz = pts[2] - center[2]
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    f = amplitude * np.exp(-alpha * r * r)
    pref = amplitude * ((math.pi / alpha) ** 1.5) / (4.0 * math.pi)
    u = np.where(
        r > 1e-12,
        pref * erf(math.sqrt(alpha) * r) / np.where(r > 1e-12, r, 1.0),
        pref * 2.0 * math.sqrt(alpha / math.pi),
    )
    return f, u


def _build_adaptive_mesh(
    fp64_queue,
    q: int,
    centers_and_depths: list[tuple[tuple[float, float, float], int]],
    *,
    init_levels: int = 2,
    radius_factor: float = 1.0,
    a: float = -0.5,
    b: float = 0.5,
):
    """Build a 2:1 graded 3D adaptive mesh refined around ``(center, depth)``."""
    ctx = fp64_queue.context
    extent = float(b - a)
    mesh = MeshGen3D(q, init_levels, a=a, b=b, queue=fp64_queue)

    def mark(tree_obj):
        x = np.asarray(tree_obj.leaf_centers)
        x = x if x.shape[1] == 3 else x.T
        levs = np.asarray(tree_obj.leaf_levels)
        h = extent * (0.5**levs)
        return np.any(
            [
                (np.max(np.abs(x - np.asarray(c)), axis=1) < radius_factor * h)
                & (levs < d)
                for c, d in centers_and_depths
            ],
            axis=0,
        )

    max_depth = max(d for _, d in centers_and_depths)
    bt, _ = adapt_boxtree(mesh.boxtree, mark, max_level=max_depth)
    mesh.boxtree = bt
    mesh.quadrature = QuadratureOnBoxTree(bt, mesh.quadrature_formula)
    q_pts, q_w, _tree, trav = build_geometry_info(
        ctx, fp64_queue, 3, q, mesh, a=a, b=b
    )
    pts = np.stack([q_pts[d].get(fp64_queue) for d in range(3)], axis=0)
    w = q_w.get(fp64_queue)
    return pts, w, trav


def test_compute_linear_rescale_factor_safe_window() -> None:
    """Linear rescale catches extreme magnitudes across 1e-38..1e38."""
    assert math.isclose(LINEAR_RESCALE_MIN_ABS, 1e-12)
    assert math.isclose(LINEAR_RESCALE_MAX_ABS, 1e12)

    # Normal O(1) inputs (and zero/nonfinite) incur no rescaling
    unit = np.array([1.0, -0.5], dtype=np.float64)
    weighted = unit * 1e-6
    assert compute_linear_rescale_factor([weighted, unit]) == 1.0
    assert compute_linear_rescale_factor([np.zeros(8)]) == 1.0
    assert compute_linear_rescale_factor([np.array([np.nan, 1e-30])]) == 1.0
    assert compute_linear_rescale_factor([np.array([np.inf, 1e30])]) == 1.0

    # Small/large scales (including [1e-34, 1e-28] and [1e25, 1e34])
    for scale in (1e-38, 1e-33, 1e-32, 1e-30, 1e-28, 1e-15, 1e15, 1e25, 1e30, 1e38):
        g = compute_linear_rescale_factor([weighted * scale, unit * scale])
        assert g == pytest.approx(scale)
        scaled_peak = float(np.max(np.abs(unit * scale / g)))
        assert LINEAR_RESCALE_MIN_ABS <= scaled_peak <= 1.0

    # Secondary weighted input below safe floor while primary is O(1)
    tiny_w = unit * 1e-18
    g_geo = compute_linear_rescale_factor([tiny_w, unit])
    assert g_geo == pytest.approx(math.sqrt(1e-18))
    assert LINEAR_RESCALE_MIN_ABS < float(np.max(np.abs(tiny_w / g_geo))) < 1.0
    assert 1.0 < float(np.max(np.abs(unit / g_geo))) < LINEAR_RESCALE_MAX_ABS


def test_auto_precision_tol_for_quad_order_conditioning() -> None:
    """High-order 3D auto-precision promotes to fp64 near the fp32 floor."""
    # Orders < 14, 2D, and plain tables (pde_conforming=False) are untouched
    for q in (4, 6, 8, 10, 12):
        assert auto_precision_tol_for_quad_order(1e-6, quad_order=q, dim=3) == 1e-6
    assert auto_precision_tol_for_quad_order(1e-6, quad_order=16, dim=2) == 1e-6
    assert (
        auto_precision_tol_for_quad_order(
            1e-6, quad_order=16, dim=3, pde_conforming=False
        )
        == 1e-6
    )

    # q = 14, 16 promote tol = 1e-6 and 1e-5 below AUTO_FP64_MAX_EPS
    for q in (14, 16):
        assert (
            auto_precision_tol_for_quad_order(1e-6, quad_order=q, dim=3)
            < AUTO_FP64_MAX_EPS
        )
        assert (
            auto_precision_tol_for_quad_order(1e-5, quad_order=q, dim=3)
            < AUTO_FP64_MAX_EPS
        )
        # Relaxed tolerances well above the fp32 nodal floor stay in fp32
        assert auto_precision_tol_for_quad_order(1e-4, quad_order=q, dim=3) == 1e-4
        assert auto_precision_tol_for_quad_order(1e-3, quad_order=q, dim=3) == 1e-3

    # Custom policy fp64_max_tol is respected
    pol = PrecisionPolicy(fp64_max_tol=1e-7, fp32_max_tol=1e-3)
    assert (
        auto_precision_tol_for_quad_order(
            1e-6, quad_order=16, dim=3, fp64_max_tol=pol.fp64_max_tol
        )
        < pol.fp64_max_tol
    )


def test_select_exp_m2l_order_exact_table_and_no_blas_thread_pool() -> None:
    """Verify ``select_exp_m2l_order`` calibration and BLAS pool removal."""
    import volumential.fmm.list1_factored_table as lft

    expected = {
        1e-2: 4,
        1e-3: 5,
        1e-4: 9,
        1e-5: 12,
        1e-6: 16,
        1e-7: 19,
        1e-8: 23,
        1e-9: 27,
        1e-10: 30,
        1e-11: 34,
        1e-12: 36,
    }
    for tol, order in expected.items():
        assert select_exp_m2l_order(tol) == order

    # Confirm the legacy Python BLAS ThreadPoolExecutor was removed
    assert not hasattr(lft, "_get_blas_thread_pool")


def test_narrow_precision_scale_window_end_to_end(
    fp64_queue, shared_table_cache
) -> None:
    """Single-precision solves remain scale-invariant across 1e-38..1e38 and zero."""
    q = 8
    center = (0.21, -0.33, 0.12)
    pts, w, trav = _build_adaptive_mesh(
        fp64_queue,
        q,
        [(center, 4)],
        init_levels=2,
        a=-0.5,
        b=0.5,
    )
    tbl = shared_table_cache(3, "Laplace", q, queue=fp64_queue, builder="identity")
    f_base, u_base = _exact_gaussian_potential(pts, alpha=900.0, center=center)

    scales = (0.0, 1e-38, 1e-33, 1e-32, 1e-30, 1e-28, 1.0, 1e28, 1e34, 1e38)
    for maker in (make_exp_m2l_solver, make_taylor_m2l_solver):
        for tol in (1e-3, 1e-5):
            solver = maker(
                fp64_queue,
                trav,
                quad_order=q,
                near_field_table=tbl,
                kernel=sk.LaplaceKernel(3),
                tol=tol,
                precision="auto",
                backend="loopty-c",
                pde_conforming="auto",
            )
            assert solver.precision_report.resolved == "fp32"

            ref_err: float | None = None
            for sc in scales:
                if sc == 0.0:
                    u_zero = solver.solve(f_base * 0.0, f_base * 0.0)
                    if hasattr(u_zero, "get"):
                        u_zero = u_zero.get(fp64_queue)
                    assert np.all(np.asarray(u_zero) == 0.0)
                    continue
                u_num = solver.solve((f_base * sc) * w, f_base * sc)
                if hasattr(u_num, "get"):
                    u_num = u_num.get(fp64_queue)
                u_arr = np.asarray(u_num) / sc
                assert np.all(np.isfinite(u_arr)), f"{maker.__name__} sc={sc}"
                rel_l2 = float(
                    math.sqrt(
                        np.sum(w * (u_arr - u_base) ** 2)
                        / np.sum(w * u_base * u_base)
                    )
                )
                if sc == 1.0:
                    ref_err = rel_l2
                assert rel_l2 < tol, (
                    f"{maker.__name__} tol={tol:.0e} sc={sc:.0e}: "
                    f"rel_l2={rel_l2:.3e}"
                )
            assert ref_err is not None
            # Verify 1e-32 matches unit-scale accuracy (no subnormal loss)
            u_32 = solver.solve((f_base * 1e-32) * w, f_base * 1e-32)
            if hasattr(u_32, "get"):
                u_32 = u_32.get(fp64_queue)
            u_32_arr = np.asarray(u_32) / 1e-32
            err_32 = float(
                math.sqrt(
                    np.sum(w * (u_32_arr - u_base) ** 2)
                    / np.sum(w * u_base * u_base)
                )
            )
            assert err_32 <= max(1.5 * ref_err, 1e-6)


def test_cpu_auto_prefers_fp32_and_fp16_multiscale_orbit_svd_accurate(
    fp64_queue, shared_table_cache
) -> None:
    """CPU auto selects fp32; explicit fp16_mixed meets Linf tol."""
    q = 8
    sources = [
        (250.0, 1.0, (-0.20, 0.10, 0.15), 3),
        (2000.0, -15.0, (0.25, 0.25, -0.25), 4),
        (10000.0, 100.0, (-0.05, -0.30, 0.30), 5),
    ]
    pts, w, trav = _build_adaptive_mesh(
        fp64_queue,
        q,
        [(c, d) for _, _, c, d in sources],
        init_levels=2,
        a=-0.5,
        b=0.5,
    )
    tbl = shared_table_cache(3, "Laplace", q, queue=fp64_queue, builder="identity")
    f_tot = np.zeros(pts.shape[1], dtype=np.float64)
    u_tot = np.zeros(pts.shape[1], dtype=np.float64)
    for alpha, amp, ctr, _ in sources:
        fi, ui = _exact_gaussian_potential(
            pts, alpha=alpha, center=ctr, amplitude=amp
        )
        f_tot += fi
        u_tot += ui
    u_max = float(np.max(np.abs(u_tot)))

    for maker in (make_taylor_m2l_solver, make_exp_m2l_solver):
        for tol in (1e-3, 1e-2):
            # Auto on native CPU selects fp32 (accurate and faster than fp16)
            s_auto = maker(
                fp64_queue,
                trav,
                quad_order=q,
                near_field_table=tbl,
                kernel=sk.LaplaceKernel(3),
                tol=tol,
                precision="auto",
                backend="loopty-c",
                pde_conforming="auto",
            )
            assert s_auto.precision_report.resolved == "fp32"
            u_auto = s_auto.solve(f_tot * w, f_tot)
            if hasattr(u_auto, "get"):
                u_auto = u_auto.get(fp64_queue)
            linf_auto = float(np.max(np.abs(np.asarray(u_auto) - u_tot))) / u_max
            assert linf_auto < 2.0 * tol, (
                f"{maker.__name__} auto tol={tol:.0e}: linf={linf_auto:.3e}"
            )

            # Explicit fp16_mixed must keep Orbit-SVD Linf error inside tolerance
            s_fp16 = maker(
                fp64_queue,
                trav,
                quad_order=q,
                near_field_table=tbl,
                kernel=sk.LaplaceKernel(3),
                tol=tol,
                precision="fp16_mixed",
                backend="loopty-c",
                pde_conforming="auto",
            )
            assert s_fp16.precision_report.resolved == "fp16"
            u_fp16 = s_fp16.solve(f_tot * w, f_tot)
            if hasattr(u_fp16, "get"):
                u_fp16 = u_fp16.get(fp64_queue)
            eng_fp16 = s_fp16._pde_conforming_engine
            assert eng_fp16 is not None
            assert eng_fp16.uses_orbit_resident_list1 is True
            assert eng_fp16.resolved_orbit_svd_tol is not None
            assert eng_fp16.resolved_orbit_svd_tol < 0.05 * tol
            linf_fp16 = float(np.max(np.abs(np.asarray(u_fp16) - u_tot))) / u_max
            assert linf_fp16 < 2.0 * tol, (
                f"{maker.__name__} fp16_mixed tol={tol:.0e}: linf={linf_fp16:.3e}"
            )


def test_high_order_auto_precision_and_mixed_mode(
    fp64_queue, shared_table_cache
) -> None:
    """Order-14/16 auto promotes tight tol to fp64; mixed keeps fp64 List 1."""
    q = 14
    center = (0.07, 0.03, -0.06)
    pts, w, trav = _build_adaptive_mesh(
        fp64_queue,
        q,
        [(center, 2)],
        init_levels=1,
        radius_factor=0.63,
        a=-0.5,
        b=0.5,
    )
    tbl = shared_table_cache(3, "Laplace", q, queue=fp64_queue, builder="identity")
    f_val, u_ex = _exact_gaussian_potential(pts, alpha=120.0, center=center)
    u_max = float(np.max(np.abs(u_ex)))

    for maker in (make_exp_m2l_solver, make_taylor_m2l_solver):
        s_auto = maker(
            fp64_queue,
            trav,
            quad_order=q,
            near_field_table=tbl,
            kernel=sk.LaplaceKernel(3),
            tol=1e-6,
            precision="auto",
            backend="loopty-c",
            pde_conforming="auto",
        )
        assert s_auto.precision_report.resolved == "fp64"
        assert (
            s_auto.precision_report.fallback_reason == "high_order_fp32_conditioning"
        )
        u_auto = s_auto.solve(f_val * w, f_val)
        if hasattr(u_auto, "get"):
            u_auto = u_auto.get(fp64_queue)
        u_auto_arr = np.asarray(u_auto)
        rel_l2 = float(
            math.sqrt(
                np.sum(w * (u_auto_arr - u_ex) ** 2) / np.sum(w * u_ex * u_ex)
            )
        )
        assert rel_l2 < 5e-6, f"{maker.__name__} q=14 auto rel_l2={rel_l2:.3e}"
        del s_auto
        gc.collect()

    # Verify precision="mixed" keeps fp64 near-field (does not fall into fp16)
    s_mix = make_exp_m2l_solver(
        fp64_queue,
        trav,
        quad_order=q,
        near_field_table=tbl,
        kernel=sk.LaplaceKernel(3),
        tol=1e-6,
        precision="mixed",
        backend="loopty-c",
        pde_conforming="auto",
    )
    assert s_mix.precision_report.resolved == "mixed"
    assert s_mix.work_dtype == np.dtype(np.float32)
    u_mix = s_mix.solve(f_val * w, f_val)
    if hasattr(u_mix, "get"):
        u_mix = u_mix.get(fp64_queue)
    assert s_mix._pde_conforming_engine is not None
    assert s_mix._pde_conforming_engine.precision_mode == "mixed"
    assert s_mix._pde_conforming_engine.dtype == np.dtype(np.float64)
    linf_mix = float(np.max(np.abs(np.asarray(u_mix) - u_ex))) / u_max
    assert linf_mix < 2e-5, f"q=14 mixed linf={linf_mix:.3e}"
    del s_mix
    gc.collect()
