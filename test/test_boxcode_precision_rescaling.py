# SPDX-License-Identifier: MIT
"""Regression tests for narrow-precision rescaling, high-order auto-precision,
Orbit-SVD nodal-norm scaling, and native-CPU precision selection in 3D box codes.
"""

from __future__ import annotations

import contextlib
import ctypes
import gc
import inspect
import math
import sys

import numpy as np
import pytest
from scipy.special import erf

import sumpy.kernel as sk

from volumential._runtime.precision import (
    AUTO_FP32_MAX_EPS,
    AUTO_FP64_MAX_EPS,
    LINEAR_RESCALE_MAX_ABS,
    LINEAR_RESCALE_MIN_ABS,
    PrecisionPolicy,
    auto_precision_tol_for_quad_order,
    check_geometry_fp32_safe,
    compute_linear_rescale_factor,
    device_has_native_fp16,
    device_is_cpu,
    fp16_compressed_table_safe,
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


def _release_transient_memory(*, clear_session_tables: bool = True) -> None:
    """Evict transient solver/table caches, collect garbage, and trim arenas.

    SQLite table files and on-disk Loopty build caches remain intact; only
    in-process references are released so sequential high-order 3D/2D tests do
    not stack multi-gigabyte tables and operator matrices on one xdist worker.
    """
    clear_near_field_cache()

    if clear_session_tables:
        conftest_mod = sys.modules.get("conftest") or sys.modules.get(
            "test.conftest"
        )
        if conftest_mod is not None:
            for cache in getattr(conftest_mod, "_REGISTERED_MEM_CACHES", ()):
                with contextlib.suppress(Exception):
                    cache.clear()

    conftest_mod = sys.modules.get("conftest") or sys.modules.get("test.conftest")
    clear_kernels = (
        getattr(conftest_mod, "_clear_in_memory_kernel_and_operator_caches", None)
        if conftest_mod is not None
        else None
    )
    if callable(clear_kernels):
        with contextlib.suppress(Exception):
            clear_kernels()

    for mod_name, mod in list(sys.modules.items()):
        if mod is None or not mod_name.startswith("volumential.tables."):
            continue
        for attr_name, obj in list(vars(mod).items()):
            if inspect.getattr_static(obj, "cache_clear", None) is not None:
                cc = getattr(obj, "cache_clear", None)
                if callable(cc):
                    with contextlib.suppress(Exception):
                        cc()
            elif attr_name in (
                "_ARITHMETIC_INVARIANT_CACHE",
                "_ORBIT_CANONICAL_CACHE",
                "_ORBIT_STRUCTURE_CACHE",
                "_ORBIT_RECONSTRUCTION_MAPS_CACHE",
                "_ONLINE_SYMMETRY_MAPS_CACHE",
                "_GROUPED_ORBIT_BASE_CACHE",
            ) and hasattr(obj, "clear"):
                with contextlib.suppress(Exception):
                    obj.clear()

    gc.collect()
    _malloc_trim()


@pytest.fixture(autouse=True)
def _release_test_memory():
    """Keep worker RSS bounded before and after each precision rescaling test."""
    _release_transient_memory(clear_session_tables=True)
    yield
    _release_transient_memory(clear_session_tables=True)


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
    # 2D high-order (q >= 17) guards against compressed-table fp16 conditioning
    # (||V_H||_{2->inf} ~ 0.28 * q^2) while leaving fp32 tolerances untouched
    assert auto_precision_tol_for_quad_order(1e-6, quad_order=16, dim=2) == 1e-6
    assert auto_precision_tol_for_quad_order(1e-6, quad_order=22, dim=2) == 1e-6
    for q in (8, 12, 14):
        assert fp16_compressed_table_safe(1e-3, quad_order=q, dim=2)
        assert auto_precision_tol_for_quad_order(1e-3, quad_order=q, dim=2) == 1e-3
    for q in (15, 16, 17, 18, 19, 20, 22, 24):
        assert not fp16_compressed_table_safe(1e-3, quad_order=q, dim=2)
        eff_2d = auto_precision_tol_for_quad_order(1e-3, quad_order=q, dim=2)
        assert AUTO_FP64_MAX_EPS <= eff_2d < AUTO_FP32_MAX_EPS
        assert fp16_compressed_table_safe(
            1e-3, quad_order=q, dim=2, pde_conforming=False
        )
    # Exact vh_2_to_inf norm triggers promotion even at lower q if basis grows
    assert fp16_compressed_table_safe(
        1e-3, quad_order=12, dim=2, vh_2_to_inf=42.0
    )
    assert not fp16_compressed_table_safe(
        1e-3, quad_order=12, dim=2, vh_2_to_inf=65.0
    )
    assert not fp16_compressed_table_safe(1e-3, quad_order=12, dim=4)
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
        # Coarse tol >= 1e-3 at q >= 11 clamps below AUTO_FP32_MAX_EPS so
        # auto-precision stays in fp32 instead of selecting fp16 on any device
        eff_1e3 = auto_precision_tol_for_quad_order(1e-3, quad_order=q, dim=3)
        assert AUTO_FP64_MAX_EPS <= eff_1e3 < AUTO_FP32_MAX_EPS

    # q = 11, 12 also guard against 3D compressed-table fp16 conditioning
    for q in (11, 12):
        eff_1e3 = auto_precision_tol_for_quad_order(1e-3, quad_order=q, dim=3)
        assert AUTO_FP64_MAX_EPS <= eff_1e3 < AUTO_FP32_MAX_EPS
        assert not fp16_compressed_table_safe(1e-3, quad_order=q, dim=3)
    for q in (4, 6, 8, 10):
        assert auto_precision_tol_for_quad_order(1e-3, quad_order=q, dim=3) == 1e-3
        assert fp16_compressed_table_safe(1e-3, quad_order=q, dim=3)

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
            del solver, u_32, u_32_arr
            _release_transient_memory(clear_session_tables=False)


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
    _release_transient_memory(clear_session_tables=False)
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
            del s_auto, u_auto, s_fp16, u_fp16, eng_fp16
            _release_transient_memory(clear_session_tables=False)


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
    _release_transient_memory(clear_session_tables=False)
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
        del s_auto, u_auto, u_auto_arr
        _release_transient_memory(clear_session_tables=False)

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
    del s_mix, u_mix, tbl, trav, pts, w, f_val, u_ex
    _release_transient_memory(clear_session_tables=True)


def test_cpu_device_detection_and_geometry_fp32_guards() -> None:
    """Verify CPU OpenCL FP16 auto-guard, geometry bounds, and rescale clamp."""

    class _FakeDev:
        def __init__(self, dev_type: int) -> None:
            self.type = dev_type

    cpu_dev = _FakeDev(1 << 1)
    gpu_dev = _FakeDev(1 << 2)
    assert device_is_cpu(cpu_dev, backend="opencl") is True
    assert device_is_cpu(gpu_dev, backend="opencl") is False
    assert device_is_cpu(gpu_dev, backend="loopty-c") is True
    assert device_has_native_fp16(cpu_dev, backend="opencl") is False
    assert device_has_native_fp16(gpu_dev, backend="opencl") is True
    assert device_has_native_fp16(gpu_dev, backend="loopty-c") is False

    # Geometry volume/inverse-volume safety checks
    assert check_geometry_fp32_safe(1.0, dim=3, min_level=2, max_level=6).fp32_safe
    assert check_geometry_fp32_safe(1e-9, dim=3, min_level=2, max_level=6).fp32_safe
    tiny_chk = check_geometry_fp32_safe(1e-12, dim=3, min_level=3, max_level=3)
    assert not tiny_chk.fp32_safe
    assert tiny_chk.reason == "geometry_scale_underflow"
    huge_chk = check_geometry_fp32_safe(1e13, dim=3, min_level=2, max_level=2)
    assert not huge_chk.fp32_safe
    assert huge_chk.reason == "geometry_scale_overflow"

    # Clamped geometric mean never pushes primary array past 1e18
    unit = np.array([1.0, -0.5], dtype=np.float64)
    tiny = unit * 1e-41
    g_clamp = compute_linear_rescale_factor([tiny, unit])
    assert g_clamp == pytest.approx(1e-18)
    assert float(np.max(np.abs(unit / g_clamp))) <= 1e18 + 1e6
    assert float(np.max(np.abs(tiny / g_clamp))) > float(np.finfo(np.float32).tiny)


def test_default_opencl_cpu_auto_fp32_and_q12_fp16_mixed_compressed_tables(
    fp64_queue, shared_table_cache
) -> None:
    """Default OpenCL CPU auto picks fp32; explicit q=12 fp16_mixed meets tol."""
    q = 12
    sources = [
        (500.0, 1.0, (-0.20, 0.10, 0.15), 3),
        (8000.0, -20.0, (0.25, 0.25, -0.25), 4),
        (120000.0, 400.0, (-0.05, -0.30, 0.30), 6),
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
    _release_transient_memory(clear_session_tables=False)
    f_tot = np.zeros(pts.shape[1], dtype=np.float64)
    u_tot = np.zeros(pts.shape[1], dtype=np.float64)
    for alpha, amp, ctr, _ in sources:
        fi, ui = _exact_gaussian_potential(
            pts, alpha=alpha, center=ctr, amplitude=amp
        )
        f_tot += fi
        u_tot += ui
    u_max = float(np.max(np.abs(u_tot)))

    for maker in (make_exp_m2l_solver, make_taylor_m2l_solver):
        # Default backend ("opencl") on CPU must select fp32 under auto at tol=1e-3
        s_auto_ocl = maker(
            fp64_queue,
            trav,
            quad_order=q,
            near_field_table=tbl,
            kernel=sk.LaplaceKernel(3),
            tol=1e-3,
            precision="auto",
            pde_conforming="auto",
        )
        assert s_auto_ocl.precision_report.resolved == "fp32"
        del s_auto_ocl
        _release_transient_memory(clear_session_tables=False)

        # Explicit fp16_mixed keeps compressed modal tables in fp32 at q=12
        s_fp16 = maker(
            fp64_queue,
            trav,
            quad_order=q,
            near_field_table=tbl,
            kernel=sk.LaplaceKernel(3),
            tol=1e-3,
            precision="fp16_mixed",
            backend="loopty-c",
            pde_conforming="auto",
        )
        u_fp16 = s_fp16.solve(f_tot * w, f_tot)
        if hasattr(u_fp16, "get"):
            u_fp16 = u_fp16.get(fp64_queue)
        eng = s_fp16._pde_conforming_engine
        assert eng is not None
        assert eng._use_fp16_table_storage is False
        assert eng._use_fp16_storage is False
        assert (
            eng.precision_report.fallback_reason
            == "high_order_fp16_table_promoted_fp32"
        )
        linf_fp16 = float(np.max(np.abs(np.asarray(u_fp16) - u_tot))) / u_max
        assert linf_fp16 < 1e-3, (
            f"{maker.__name__} q=12 explicit fp16_mixed linf={linf_fp16:.3e}"
        )
        del s_fp16, u_fp16, eng
        _release_transient_memory(clear_session_tables=False)


def test_2d_high_order_compressed_table_parity_symmetrization(
    fp64_queue, shared_table_cache
) -> None:
    """2D compressed tables at q >= 18 symmetrize basis parity roundoff cleanly."""
    from volumential.fmm.pde_conforming.basis import (
        _build_equilibrated_projector_with_orthonormal,
    )
    from volumential.mesh.meshgen import MeshGen2D

    # Genuine wrong parity must still raise ValueError
    xi = np.linspace(-0.5, 0.5, 6)
    gx, _ = np.meshgrid(xi, xi, indexing="ij")
    v_bad = np.column_stack([np.ones(36), gx.ravel()])
    with pytest.raises(ValueError, match="do not have the stated parities"):
        _build_equilibrated_projector_with_orthonormal(
            v_bad, np.full(36, 1.0 / 36.0), 1, 6, 2, col_parities=[0, 0]
        )

    # Orders q = 18, 19, 20, 22 build and solve cleanly for both tol=1e-6 and 1e-11
    ctx = fp64_queue.context
    for q in (18, 19, 20, 22):
        mesh = MeshGen2D(q, 3, a=-0.5, b=0.5, queue=fp64_queue)
        _q_pts, q_w, _tree, trav = build_geometry_info(
            ctx, fp64_queue, 2, q, mesh, a=-0.5, b=0.5
        )
        tbl = shared_table_cache(2, "Laplace", q, queue=fp64_queue)
        w_h = q_w.get(fp64_queue)
        f_h = np.ones_like(w_h)
        for tol, exp_prec in ((1e-6, "fp32"), (1e-11, "fp64")):
            s = make_taylor_m2l_solver(
                fp64_queue,
                trav,
                quad_order=q,
                near_field_table=tbl,
                tol=tol,
                kernel=sk.LaplaceKernel(2),
                backend="loopty-c",
            )
            assert s.precision_report.resolved == exp_prec
            u = s.solve(f_h * w_h, f_h)
            if hasattr(u, "get"):
                u = u.get(fp64_queue)
            assert np.all(np.isfinite(np.asarray(u)))
            del s, u
            _release_transient_memory(clear_session_tables=False)
        del mesh, _q_pts, q_w, _tree, trav, tbl, w_h, f_h
        _release_transient_memory(clear_session_tables=True)


def test_extreme_tiny_domain_geometry_scale_no_nan(
    fp64_queue, shared_table_cache
) -> None:
    """Domain extent 1e-12 with f=1.0 promotes cleanly to fp64 without NaN."""
    import warnings

    q = 6
    ext = 1e-12
    ctx = fp64_queue.context
    mesh = MeshGen3D(q, 4, a=-0.5 * ext, b=0.5 * ext, queue=fp64_queue)
    _q_pts, q_w, _tree, trav = build_geometry_info(
        ctx, fp64_queue, 3, q, mesh, a=-0.5 * ext, b=0.5 * ext
    )
    tbl = shared_table_cache(3, "Laplace", q, queue=fp64_queue, builder="identity")
    w_h = q_w.get(fp64_queue)
    f_h = np.ones_like(w_h)

    for maker in (make_exp_m2l_solver, make_taylor_m2l_solver):
        s_ref = maker(
            fp64_queue,
            trav,
            quad_order=q,
            near_field_table=tbl,
            kernel=sk.LaplaceKernel(3),
            tol=1e-5,
            precision="fp64",
            backend="loopty-c",
        )
        u_ref = s_ref.solve(f_h * w_h, f_h)
        if hasattr(u_ref, "get"):
            u_ref = u_ref.get(fp64_queue)
        u_ref = np.asarray(u_ref)
        assert np.all(np.isfinite(u_ref))

        for prec, tol in (("auto", 1e-5), ("fp32", 1e-5), ("fp16_mixed", 1e-3)):
            with warnings.catch_warnings(record=True) as wrec:
                warnings.simplefilter("always")
                s = maker(
                    fp64_queue,
                    trav,
                    quad_order=q,
                    near_field_table=tbl,
                    kernel=sk.LaplaceKernel(3),
                    tol=tol,
                    precision=prec,
                    backend="loopty-c",
                )
                assert s.precision_report.resolved == "fp64"
                assert (
                    s.precision_report.fallback_reason == "geometry_scale_underflow"
                )
                u = s.solve(f_h * w_h, f_h)
                if hasattr(u, "get"):
                    u = u.get(fp64_queue)
                u = np.asarray(u)
                assert np.all(np.isfinite(u))
                rel_err = float(np.max(np.abs(u - u_ref))) / float(
                    np.max(np.abs(u_ref))
                )
                assert rel_err < (1e-12 if tol == 1e-5 else tol)
                overflow_warns = [
                    wm
                    for wm in wrec
                    if "overflow" in str(wm.message).lower()
                ]
                assert not overflow_warns, overflow_warns
            del s, u
            _release_transient_memory(clear_session_tables=False)

        # Disabling fallback raises OverflowError instead of silently emitting NaN
        no_fb = PrecisionPolicy(allow_fallback=False)
        with pytest.raises(OverflowError, match="Domain geometry scale"):
            maker(
                fp64_queue,
                trav,
                quad_order=q,
                near_field_table=tbl,
                kernel=sk.LaplaceKernel(3),
                tol=1e-5,
                precision="fp32",
                precision_policy=no_fb,
                backend="loopty-c",
            )
        del s_ref, u_ref
        _release_transient_memory(clear_session_tables=False)


def test_small_gemm_fast_path_parity() -> None:
    """Small parity-block GEMMs match NumPy exactly across dtypes and aliasing."""
    from volumential.fmm._list1_factored_kernels import (
        _BLIS_GEMM_MIN_OPS,
        _PARALLEL_GEMM_MIN_OPS,
        loopty_matmul,
    )

    assert _BLIS_GEMM_MIN_OPS == 2_000_000
    assert _PARALLEL_GEMM_MIN_OPS == 2_000_000

    rng = np.random.default_rng(7)
    for dt, rtol in ((np.float64, 1e-14), (np.float32, 1e-5)):
        for shape in ((64, 1, 26), (64, 21, 27), (64, 8, 56)):
            m, k, n = shape
            a = rng.standard_normal((m, k)).astype(dt)
            b = rng.standard_normal((k, n)).astype(dt)
            ref = a @ b
            out = np.empty((m, n), dtype=dt)
            res = loopty_matmul(a, b, out=out)
            assert res is out
            assert np.allclose(res, ref, rtol=rtol, atol=rtol)
        # Aliased out buffer in small fast path
        a_sq = rng.standard_normal((16, 16)).astype(dt)
        b_sq = rng.standard_normal((16, 16)).astype(dt)
        ref_sq = a_sq @ b_sq
        buf = a_sq.copy()
        assert loopty_matmul(buf, b_sq, out=buf) is buf
        assert np.allclose(buf, ref_sq, rtol=rtol, atol=rtol)


def test_2d_high_order_fp16_mixed_and_identity_table_q24(
    fp64_queue, tmp_path
) -> None:
    """2D q=18..22 use identity tables (<=1e-12) and keep fp16_mixed < 1e-3."""
    import warnings

    from scipy.special import exp1

    from volumential.mesh.meshgen import MeshGen2D
    from volumential.tables.cache import NearFieldInteractionTableManager
    from volumential.tables.identity import IdentityBuildConfig, max_identity_order

    assert IdentityBuildConfig().max_q_order == 24
    assert max_identity_order(2, "Laplace") == 24

    ctx = fp64_queue.context
    alpha, center = 160.0, np.array([0.02, -0.03])
    db_path = str(tmp_path / "nft_2d_q24.sqlite")

    with NearFieldInteractionTableManager(
        db_path, root_extent=1.0, queue=fp64_queue, progress_bar=False
    ) as tm:
        # Verify UserWarning is emitted when q > max_q_order falls back to Duffy
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            tm.get_table(
                2,
                "Laplace",
                3,
                queue=fp64_queue,
                identity_config=IdentityBuildConfig(max_q_order=2),
            )
        duffy_warns = [
            wm
            for wm in wrec
            if issubclass(wm.category, UserWarning)
            and "Duffy" in str(wm.message)
            and "max_q_order" in str(wm.message)
        ]
        assert duffy_warns, f"Expected UserWarning on Duffy fallback, got {wrec}"

        for q in (18, 19, 20, 22):
            mesh = MeshGen2D(q, 4, a=-0.5, b=0.5, queue=fp64_queue)
            q_pts, q_w, _tree, trav = build_geometry_info(
                ctx, fp64_queue, 2, q, mesh, a=-0.5, b=0.5
            )
            pts = np.stack([q_pts[d].get(fp64_queue) for d in range(2)], axis=1)
            w_h = q_w.get(fp64_queue)
            r2 = np.sum((pts - center) ** 2, axis=1)
            f_h = np.exp(-alpha * r2)
            u_ex = -(np.log(r2) + exp1(alpha * r2)) / (4.0 * alpha)
            u_max = float(np.max(np.abs(u_ex)))

            # Default builder="auto" must use exact identity builder up to q=24
            tab, _ = tm.get_table(2, "Laplace", q, queue=fp64_queue)

            # High-accuracy fp64 solve must reach ~1e-13 (not 2e-7 Duffy floor)
            s64 = make_taylor_m2l_solver(
                fp64_queue,
                trav,
                quad_order=q,
                near_field_table=tab,
                tol=1e-11,
                kernel=sk.LaplaceKernel(2),
                backend="loopty-c",
            )
            assert s64.precision_report.resolved == "fp64"
            u64 = s64.solve(f_h * w_h, f_h)
            if hasattr(u64, "get"):
                u64 = u64.get(fp64_queue)
            err64 = float(np.max(np.abs(np.asarray(u64) - u_ex))) / u_max
            assert err64 < 1e-11, f"2D q={q} fp64 err={err64:.3e}"
            del s64, u64
            _release_transient_memory(clear_session_tables=False)

            # Explicit fp16_mixed must keep compressed modal tables in fp32
            # so pointwise error stays well below tol=1e-3
            s16 = make_taylor_m2l_solver(
                fp64_queue,
                trav,
                quad_order=q,
                near_field_table=tab,
                tol=1e-3,
                kernel=sk.LaplaceKernel(2),
                precision="fp16_mixed",
                backend="loopty-c",
            )
            assert s16.precision_report.resolved == "fp16"
            u16 = s16.solve(f_h * w_h, f_h)
            if hasattr(u16, "get"):
                u16 = u16.get(fp64_queue)
            eng = s16._pde_conforming_engine
            assert eng is not None
            assert eng._use_fp16_table_storage is False
            assert eng._use_fp16_storage is False
            assert (
                eng.precision_report.fallback_reason
                == "high_order_fp16_table_promoted_fp32"
            )
            err16 = float(np.max(np.abs(np.asarray(u16) - u_ex))) / u_max
            assert err16 < 1e-3, f"2D q={q} fp16_mixed err={err16:.3e}"
            del s16, u16, eng, tab, mesh, q_pts, q_w, _tree, trav
            del pts, w_h, r2, f_h, u_ex
            _release_transient_memory(clear_session_tables=True)


def test_explicit_fp16_high_order_leaf_and_tol_floor_guards(
    fp64_queue, tmp_path
) -> None:
    """Explicit fp16_mixed keeps leaf data in fp32 at high q and guards tol."""
    import warnings

    from scipy.special import exp1

    from volumential._runtime.precision import resolve_precision
    from volumential.mesh.meshgen import MeshGen2D
    from volumential.tables.cache import NearFieldInteractionTableManager

    # 1. Explicit fp16_mixed below binary16 floor warns and promotes cleanly
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        rep_4 = resolve_precision("fp16_mixed", eps=1e-4)
        rep_5 = resolve_precision("fp16_mixed", eps=1e-5)
    assert rep_4.resolved == "fp32"
    assert rep_4.fallback_reason == "fp16_tol_below_floor"
    assert rep_5.resolved == "fp32"
    assert rep_5.fallback_reason == "fp16_tol_below_floor"
    assert len(wrec) == 2
    assert all(
        issubclass(w.category, UserWarning) and "binary16" in str(w.message)
        for w in wrec
    )

    # Disabling fallback keeps fp16 but still warns explicitly
    no_fb = PrecisionPolicy(allow_fallback=False)
    with warnings.catch_warnings(record=True) as wrec_nofb:
        warnings.simplefilter("always")
        rep_nofb = resolve_precision("fp16_mixed", eps=1e-5, policy=no_fb)
    assert rep_nofb.resolved == "fp16"
    assert any(issubclass(w.category, UserWarning) for w in wrec_nofb)

    # 2. 2D q=16, 24 with constant f=1 and Gaussian stay < 1e-3 (no leaf fp16)
    ctx = fp64_queue.context
    alpha, center = 160.0, np.array([0.02, -0.03])
    db_path = str(tmp_path / "nft_2d_fp16_leaf.sqlite")
    with NearFieldInteractionTableManager(
        db_path, root_extent=1.0, queue=fp64_queue, progress_bar=False
    ) as tm:
        for q in (16, 24):
            mesh = MeshGen2D(q, 4, a=-0.5, b=0.5, queue=fp64_queue)
            q_pts, q_w, _tree, trav = build_geometry_info(
                ctx, fp64_queue, 2, q, mesh, a=-0.5, b=0.5
            )
            pts = np.stack([q_pts[d].get(fp64_queue) for d in range(2)], axis=1)
            w_h = q_w.get(fp64_queue)
            r2 = np.sum((pts - center) ** 2, axis=1)
            f_g = np.exp(-alpha * r2)
            u_g = -(np.log(r2) + exp1(alpha * r2)) / (4.0 * alpha)
            f_1 = np.ones_like(w_h)

            tab, _ = tm.get_table(2, "Laplace", q, queue=fp64_queue)
            s_ref = make_taylor_m2l_solver(
                fp64_queue,
                trav,
                quad_order=q,
                near_field_table=tab,
                tol=1e-11,
                kernel=sk.LaplaceKernel(2),
                backend="loopty-c",
                precision="fp64",
            )
            u1_ref = s_ref.solve(f_1 * w_h, f_1)
            if hasattr(u1_ref, "get"):
                u1_ref = u1_ref.get(fp64_queue)
            u1_ref_arr = np.asarray(u1_ref)

            s16 = make_taylor_m2l_solver(
                fp64_queue,
                trav,
                quad_order=q,
                near_field_table=tab,
                tol=1e-3,
                kernel=sk.LaplaceKernel(2),
                backend="loopty-c",
                precision="fp16_mixed",
            )
            ug_16 = s16.solve(f_g * w_h, f_g)
            u1_16 = s16.solve(f_1 * w_h, f_1)
            eng = s16._pde_conforming_engine
            assert eng is not None
            assert eng._use_fp16_table_storage is False
            assert eng._use_fp16_storage is False
            if hasattr(ug_16, "get"):
                ug_16 = ug_16.get(fp64_queue)
            if hasattr(u1_16, "get"):
                u1_16 = u1_16.get(fp64_queue)
            err_g = float(np.max(np.abs(np.asarray(ug_16) - u_g))) / float(
                np.max(np.abs(u_g))
            )
            err_1 = float(np.max(np.abs(np.asarray(u1_16) - u1_ref_arr))) / float(
                np.max(np.abs(u1_ref_arr))
            )
            assert err_g < 1e-3, f"2D q={q} Gauss fp16_mixed err={err_g:.3e}"
            assert err_1 < 1e-3, f"2D q={q} f=1 fp16_mixed err={err_1:.3e}"

            # Tight tol=1e-5 with explicit fp16_mixed warns and meets tol
            for pde_opt in ("auto", False):
                with warnings.catch_warnings(record=True) as w_tight:
                    warnings.simplefilter("always")
                    s_tight = make_taylor_m2l_solver(
                        fp64_queue,
                        trav,
                        quad_order=q,
                        near_field_table=tab,
                        tol=1e-5,
                        kernel=sk.LaplaceKernel(2),
                        backend="loopty-c",
                        precision="fp16_mixed",
                        pde_conforming=pde_opt,
                    )
                assert any(
                    issubclass(w.category, UserWarning)
                    and "binary16" in str(w.message)
                    for w in w_tight
                )
                assert s_tight.precision_report.resolved == "fp32"
                u_t = s_tight.solve(f_g * w_h, f_g)
                if hasattr(u_t, "get"):
                    u_t = u_t.get(fp64_queue)
                err_t = float(np.max(np.abs(np.asarray(u_t) - u_g))) / float(
                    np.max(np.abs(u_g))
                )
                assert err_t < 1e-5, (
                    f"2D q={q} pde={pde_opt} tol=1e-5 err={err_t:.3e}"
                )
                del s_tight, u_t
            del s_ref, u1_ref, u1_ref_arr, s16, eng, ug_16, u1_16, tab
            del mesh, q_pts, q_w, _tree, trav, pts, w_h, r2, f_g, u_g, f_1
            _release_transient_memory(clear_session_tables=True)


def test_duffy_fallback_warns_for_recipes_and_cache_hits(
    fp64_queue, tmp_path
) -> None:
    """Duffy fallback warns for direct & recipe kernels on cold & cached calls."""
    import warnings

    from volumential.tables.cache import NearFieldInteractionTableManager
    from volumential.tables.identity import IdentityBuildConfig

    db_path = str(tmp_path / "nft_duffy_warn.sqlite")
    cfg = IdentityBuildConfig(max_q_order=2)
    kernels = (
        "Laplace",
        "Laplace-Dx",
        "Biharmonic",
        "Laplace-SrcDx",
        "Laplace-SrcDy",
        "Biharmonic-SrcDx",
    )

    for name in kernels:
        # 1. Cold build above max_q_order warns
        with warnings.catch_warnings(record=True) as w_cold:
            warnings.simplefilter("always")
            with NearFieldInteractionTableManager(
                db_path, root_extent=1.0, queue=fp64_queue, progress_bar=False
            ) as tm:
                tab1, is_new1 = tm.get_table(
                    2, name, 3, queue=fp64_queue, identity_config=cfg
                )
        assert is_new1 is True
        assert tab1.build_method == "DuffyRadial"
        assert any(
            issubclass(w.category, UserWarning)
            and "Duffy" in str(w.message)
            and "max_q_order" in str(w.message)
            for w in w_cold
        ), f"Missing cold Duffy UserWarning for {name}: {w_cold}"

        # 2. Cached repeat in a fresh manager also warns
        with warnings.catch_warnings(record=True) as w_cached:
            warnings.simplefilter("always")
            with NearFieldInteractionTableManager(
                db_path, root_extent=1.0, queue=fp64_queue, progress_bar=False
            ) as tm:
                tab2, is_new2 = tm.get_table(
                    2, name, 3, queue=fp64_queue, identity_config=cfg
                )
        assert is_new2 is False
        assert tab2.build_method == "DuffyRadial"
        assert any(
            issubclass(w.category, UserWarning)
            and "Duffy" in str(w.message)
            and "max_q_order" in str(w.message)
            for w in w_cached
        ), f"Missing cached Duffy UserWarning for {name}: {w_cached}"

        # 3. Explicit builder="duffy" silences the warning on cache hit
        with warnings.catch_warnings(record=True) as w_exp:
            warnings.simplefilter("always")
            with NearFieldInteractionTableManager(
                db_path, root_extent=1.0, queue=fp64_queue, progress_bar=False
            ) as tm:
                tm.get_table(2, name, 3, queue=fp64_queue, builder="duffy")
        assert not any(
            issubclass(w.category, UserWarning) and "Duffy" in str(w.message)
            for w in w_exp
        )


def test_single_thread_blas_context_manager_clamps_and_restores() -> None:
    """``single_thread_blas`` clamps BLAS threads to 1 (reentrantly) and restores."""
    from volumential._runtime.host import (
        blas_is_single_threaded,
        single_thread_blas,
    )
    from volumential.fmm.fast_native_fmm import FastNativeVolumeFMM

    try:
        from threadpoolctl import (  # type: ignore[import-not-found]
            threadpool_info,
        )
    except ImportError:
        threadpool_info = None

    def _blas_threads() -> list[int]:
        if threadpool_info is None:
            return []
        return [
            int(d["num_threads"])
            for d in threadpool_info()
            if d.get("user_api") == "blas"
        ]

    before = _blas_threads()
    with single_thread_blas():
        if threadpool_info is not None:
            assert blas_is_single_threaded() is True
        assert all(n == 1 for n in _blas_threads())
        # Reentrant nesting keeps threads at 1 and does not prematurely restore
        with single_thread_blas():
            assert all(n == 1 for n in _blas_threads())
        assert all(n == 1 for n in _blas_threads())
    assert _blas_threads() == before

    # End-to-end uniform solve restores caller BLAS thread count cleanly
    before_solve = _blas_threads()
    fmm = FastNativeVolumeFMM(level=2, quad_order=4, tol=1e-3, domain=(-0.5, 0.5))
    pts, _ = fmm.flat_points_and_weights()
    f_val = np.exp(-80.0 * np.sum(pts * pts, axis=0))
    u = fmm.solve(f_val)
    assert np.all(np.isfinite(u))
    assert _blas_threads() == before_solve


def test_uniform_wrangler_and_dmk_cpu_auto_fp16_guard(
    fp64_queue, shared_table_cache
) -> None:
    """Uniform FMM, volume wrangler, and Box-DMK never auto-pick fp16 on CPU."""
    from volumential.dmk import LaplaceDMKKernel, make_box_dmk_solver
    from volumential.fmm.driver import make_volume_fmm_wrangler
    from volumential.fmm.fast_native_fmm import FastNativeVolumeFMM
    from volumential.mesh.meshgen import MeshGen2D

    # 1. Uniform solver (always CPU loopty-c)
    ufmm_auto = FastNativeVolumeFMM(
        level=2, quad_order=4, kernel="laplace", tol=1e-3, precision="auto"
    )
    assert ufmm_auto._hierarchy is not None
    assert ufmm_auto._hierarchy.precision_report.resolved == "fp32"
    assert ufmm_auto._hierarchy.use_fp16_e2e is False

    ufmm_exp = FastNativeVolumeFMM(
        level=2, quad_order=4, kernel="laplace", tol=1e-3, precision="fp16_mixed"
    )
    assert ufmm_exp._hierarchy is not None
    assert ufmm_exp._hierarchy.precision_report.resolved == "fp16"
    assert ufmm_exp._hierarchy.use_fp16_e2e is True

    # 2. Volume FMM wrangler and Box-DMK on CPU OpenCL
    is_cpu_cl = device_is_cpu(fp64_queue.device, backend="opencl")
    expected_auto = "fp32" if is_cpu_cl else "fp16"
    ctx = fp64_queue.context
    q = 6
    mesh = MeshGen2D(q, 2, a=-0.5, b=0.5, queue=fp64_queue)
    _q_pts, _q_w, tree, trav = build_geometry_info(
        ctx, fp64_queue, 2, q, mesh, a=-0.5, b=0.5
    )
    tbl = shared_table_cache(2, "Laplace", q, queue=fp64_queue, builder="identity")

    for tol in (1e-1, 1e-2, 1e-3):
        w_auto = make_volume_fmm_wrangler(
            fp64_queue,
            trav,
            sk.LaplaceKernel(2),
            tbl,
            quad_order=q,
            precision="auto",
            precision_tol=tol,
        )
        assert w_auto.precision_report is not None
        assert w_auto.precision_report.resolved == expected_auto

        dmk_auto = make_box_dmk_solver(
            fp64_queue,
            tree,
            LaplaceDMKKernel(2),
            trav=trav,
            eps=tol,
            q_order=q,
            precision="auto",
        )
        assert dmk_auto.precision_report.resolved == expected_auto

    # Explicit fp16_mixed remains available on CPU
    w_exp = make_volume_fmm_wrangler(
        fp64_queue,
        trav,
        sk.LaplaceKernel(2),
        tbl,
        quad_order=q,
        precision="fp16_mixed",
        precision_tol=1e-2,
    )
    assert w_exp.precision_report is not None
    assert w_exp.precision_report.resolved == "fp16"

    dmk_exp = make_box_dmk_solver(
        fp64_queue,
        tree,
        LaplaceDMKKernel(2),
        trav=trav,
        eps=1e-2,
        q_order=q,
        precision="fp16_mixed",
    )
    assert dmk_exp.precision_report.resolved == "fp16"
