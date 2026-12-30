# SPDX-License-Identifier: MIT
"""Regression tests for 3D Box Code accuracy, precision fallback, and performance."""

from __future__ import annotations

import contextlib
import ctypes
import gc
import math
import sys

import numpy as np
import pytest
from scipy.special import erf

from volumential._runtime.precision import (
    PrecisionPolicy,
    compute_linear_rescale_factor,
)
from volumential.fmm.exp_m2l import select_exp_m2l_order
from volumential.fmm.list1_factored_table import (
    _default_harm_deg_3d,
    _parallel_matmul,
)
from volumential.fmm.near_field_manager import (
    NearFieldManager,
    clear_near_field_cache,
)
from volumential.fmm.pde_conforming.basis import (
    _build_1d_gl_to_cheb,
    _default_harm_deg,
    _eval_3d_recurrence_target_basis,
    _solid_harmonic_axis_parities_3d,
    build_bd_equivariant_target_basis,
)


def _malloc_trim() -> None:
    """Return freed glibc heap arenas to the OS on Linux."""
    if sys.platform != "linux":
        return
    with contextlib.suppress(Exception):
        ctypes.CDLL("libc.so.6").malloc_trim(0)


@pytest.fixture(scope="module", autouse=True)
def _release_boxcode_module_memory():
    """Keep worker RSS bounded after heavy high-order boxcode tests."""
    yield
    clear_near_field_cache()
    gc.collect()
    _malloc_trim()


def _exact_gaussian_laplace(
    pts: np.ndarray,
    alpha: float,
    center: tuple[float, float, float] = (0.12, 0.08, 0.05),
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(f, u)`` solving ``-Delta u = f`` for ``u = exp(-alpha r^2)``."""
    c = np.asarray(center, dtype=np.float64)[:, None]
    r2 = np.sum((pts - c) ** 2, axis=0)
    u = np.exp(-alpha * r2)
    f = (6.0 * alpha - 4.0 * alpha * alpha * r2) * u
    return f, u


def _exact_gaussian_rhs_potential(
    pts: np.ndarray,
    alpha: float,
    center: tuple[float, float, float] = (0.05, -0.03, 0.02),
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(f, u)`` solving ``-Delta u = f`` for ``f = exp(-alpha r^2)``."""
    dx = pts[0] - center[0]
    dy = pts[1] - center[1]
    dz = pts[2] - center[2]
    r = np.sqrt(dx * dx + dy * dy + dz * dz)
    f = np.exp(-alpha * r * r)
    pref = (math.pi / alpha) ** 1.5 / (4.0 * math.pi)
    u = np.where(
        r > 1e-12,
        pref * erf(math.sqrt(alpha) * r) / np.where(r > 1e-12, r, 1.0),
        pref * 2.0 * math.sqrt(alpha / math.pi),
    )
    return f, u


def test_3d_recurrence_harm_deg_rule_and_q16_conditioning() -> None:
    """3D Laplace/Yukawa/Helmholtz keep ``3*q - 5`` to ``q = 16`` via recurrences."""
    for q in range(3, 17):
        assert _default_harm_deg(3, q, 2, pde_kind="laplace") == 3 * q - 5
        assert _default_harm_deg(3, q, 2, pde_kind="yukawa") == 3 * q - 5
        assert _default_harm_deg(3, q, 2, pde_kind="helmholtz") == 3 * q - 5
        # Generic Sumpy monomial Taylor default remains capped at 28
        assert _default_harm_deg(3, q, 2) == min(3 * q - 5, 28)

    q = 16
    deg_h = _default_harm_deg(3, q, 2, pde_kind="laplace")
    assert deg_h == 43
    xi, w1d, _, _ = _build_1d_gl_to_cheb(q)
    g = np.meshgrid(xi, xi, xi, indexing="ij")
    pts = np.stack([a.ravel() for a in g], axis=0)
    w = np.multiply.outer(np.multiply.outer(w1d, w1d), w1d).ravel()
    h_par = _solid_harmonic_axis_parities_3d(deg_h)

    for pde_kind, sigma in (("laplace", 0.0), ("yukawa", 4.0), ("helmholtz", -4.0)):
        v_raw = _eval_3d_recurrence_target_basis(
            pts, deg_h, pde_kind, sigma=sigma, box_extent=0.5
        )
        assert v_raw.shape == (q**3, (deg_h + 1) ** 2)
        bd = build_bd_equivariant_target_basis(v_raw, w, q, 3, h_par)
        assert bd.is_sd_equivariant
        assert bd.n_orth == (deg_h + 1) ** 2
        if pde_kind == "laplace":
            src = np.array([[1.5], [0.3], [-0.2]])
            u_harm = 1.0 / (4.0 * math.pi * np.linalg.norm(pts - src, axis=0))
            proj_err = float(
                np.max(np.abs(bd.Q_H @ (bd.P_Q @ u_harm) - u_harm))
                / np.max(np.abs(u_harm))
            )
            assert proj_err < 1e-12, f"q=16 deg=43 projection err={proj_err:.3e}"


def test_precision_dynamic_range_ignores_negligible_tail_boxes() -> None:
    """Per-box dynamic-range check ignores tail boxes <= 1e-12 * max_abs."""
    pol = PrecisionPolicy()

    # Decaying source on adaptive tree: active peak 0.07, far corner box 1e-43
    arr = np.zeros((16, 64), dtype=np.float64)
    arr[0] = 7.365e-2
    arr[1:12] = 1e-5
    arr[12:] = 1e-43
    chk = pol.check_dynamic_range(arr, per_box=True)
    assert chk.fp32_safe is True
    assert chk.fp16_safe is True
    assert chk.reason is None

    # Globally underflowing array still triggers fp32_scale_underflow
    tiny = np.ones((4, 16), dtype=np.float64) * 1e-40
    chk_tiny = pol.check_dynamic_range(tiny, per_box=True)
    assert chk_tiny.fp32_safe is False
    assert chk_tiny.reason == "fp32_scale_underflow"

    # Linear rescale helper rescues globally tiny/huge arrays without touching O(1)
    assert compute_linear_rescale_factor([arr]) == 1.0
    assert compute_linear_rescale_factor([tiny]) == pytest.approx(1e-40)
    assert compute_linear_rescale_factor([tiny * 1e80]) == pytest.approx(1e40)


def test_uniform_harm_deg_and_exp_m2l_order_calibration() -> None:
    """Verify tight-tolerance uniform order-16 parameters reach ~1e-12."""
    assert _default_harm_deg_3d(16) == 32
    assert select_exp_m2l_order(1e-3) >= 5
    assert select_exp_m2l_order(1e-10) >= 28
    assert select_exp_m2l_order(1e-12) == 36


@pytest.mark.parametrize("dtype", [np.float64, np.float32])
@pytest.mark.parametrize(
    ("m", "k", "n"),
    [(16, 20, 32), (128, 256, 128), (256, 256, 256), (19, 17, 29)],
)
def test_parallel_matmul_matches_numpy(
    dtype: type[np.floating], m: int, k: int, n: int
) -> None:
    """Loopty BLIS-packed GEMM matmul matches NumPy across shapes and dtypes."""
    rng = np.random.default_rng(1234 + m + k + n)
    a = rng.standard_normal((m, k)).astype(dtype)
    b = rng.standard_normal((k, n)).astype(dtype)
    tol = 1e-12 if dtype is np.float64 else 1e-4

    out = np.empty((m, n), dtype=dtype)
    res = _parallel_matmul(a, b, out=out)
    assert res is out
    assert np.allclose(res, a @ b, rtol=tol, atol=tol)
    res2 = _parallel_matmul(a, b)
    assert np.allclose(res2, a @ b, rtol=tol, atol=tol)
    # Also exercise zero-copy right-transposed (F-contiguous) B path
    b_t = np.ascontiguousarray(b.T).T
    res3 = _parallel_matmul(a, b_t)
    assert np.allclose(res3, a @ b, rtol=tol, atol=tol)


def test_near_field_manager_projected_disk_cache_roundtrip(
    tmp_path, monkeypatch
) -> None:
    """``NearFieldManager`` persists factored tables via projected disk cache."""
    import volumential.fmm.near_field_manager as nfm

    monkeypatch.setenv("VOLUMENTIAL_PROJECTED_CACHE_DIR", str(tmp_path))
    monkeypatch.setenv("VOLUMENTIAL_USE_PROJECTED_CACHE", "1")
    monkeypatch.setattr(nfm, "_MIN_DISK_CACHE_QUAD_ORDER", 2)
    clear_near_field_cache()

    mgr1 = NearFieldManager(4, kernel="laplace", box_extent=0.25, use_cache=True)
    entry1 = mgr1.get("folded_pde")
    assert not entry1.from_cache
    cached_files = list(tmp_path.glob("*.vpt"))
    assert len(cached_files) == 1

    # Clear process memory cache and confirm clean reload from disk matches exactly
    clear_near_field_cache()
    mgr2 = NearFieldManager(4, kernel="laplace", box_extent=0.25, use_cache=True)
    entry2 = mgr2.get("folded_pde")
    assert not entry2.from_cache

    rng = np.random.default_rng(7)
    f_grid = rng.standard_normal((2, 2, 2, 4**3))
    u1 = entry1.table.apply_grid(f_grid)
    u2 = entry2.table.apply_grid(f_grid)
    assert np.allclose(u1, u2, rtol=1e-14, atol=1e-14)
    clear_near_field_cache()


def test_3d_adaptive_tol1e3_auto_precision_no_underflow(
    fp64_queue, shared_table_cache
) -> None:
    """Adaptive 3D Laplace at ``tol=1e-3`` runs without ``fp32_scale_underflow``."""
    import sumpy.kernel as sk

    from volumential.fmm.exp_m2l import make_exp_m2l_solver
    from volumential.fmm.taylor_m2l import make_taylor_m2l_solver
    from volumential.mesh.meshgen import MeshGen3D, build_geometry_info

    ctx = fp64_queue.context
    q = 8
    mesh = MeshGen3D(q, 2, a=-1.0, b=1.0, queue=fp64_queue)
    ctrs = mesh.get_cell_centers()
    r = np.linalg.norm(ctrs - np.array([0.12, 0.08, 0.05]), axis=1)
    ind = np.zeros(len(ctrs))
    ind[np.argsort(r)[:5]] = 1.0
    mesh.update_mesh(
        ind, top_fraction_of_cells=5.0 / 8.0, bottom_fraction_of_cells=0.0
    )
    assert mesh.n_active_cells() == 43

    q_pts, q_w, _tree, trav = build_geometry_info(
        ctx, fp64_queue, 3, q, mesh, a=-1.0, b=1.0
    )
    pts = np.stack([q_pts[d].get(fp64_queue) for d in range(3)], axis=0)
    w = q_w.get(fp64_queue)
    tbl = shared_table_cache(3, "Laplace", q, queue=fp64_queue, builder="identity")
    f_base, u_base = _exact_gaussian_rhs_potential(
        pts, alpha=45.0, center=(0.12, 0.08, 0.05)
    )
    assert float(np.min(np.abs(f_base * w))) < 1e-40

    for scale in (1.0, 1e-40, 1e40):
        f_s = f_base * scale
        u_s = u_base * scale
        for maker in (make_exp_m2l_solver, make_taylor_m2l_solver):
            for prec in ("auto", "fp16_mixed"):
                solver = maker(
                    fp64_queue,
                    trav,
                    quad_order=q,
                    near_field_table=tbl,
                    kernel=sk.LaplaceKernel(3),
                    tol=1e-3,
                    precision=prec,
                    pde_conforming="auto",
                )
                u_num = solver.solve(f_s * w, f_s)
                if hasattr(u_num, "get"):
                    u_num = u_num.get(fp64_queue)
                u_arr = np.asarray(u_num)
                assert np.all(np.isfinite(u_arr))
                rel_l2 = float(
                    np.linalg.norm(u_arr - u_s) / np.linalg.norm(u_s)
                )
                assert rel_l2 < 1e-3, (
                    f"{maker.__name__} prec={prec} scale={scale:g}: "
                    f"rel_l2={rel_l2:.3e}"
                )


def test_3d_adaptive_high_order_compressed_matches_plain(
    fp64_queue, shared_table_cache
) -> None:
    """Adaptive 3D Laplace at ``q=12`` (``deg_H=31 > 28``) matches plain tables."""
    import pyopencl.array as cla
    import sumpy.kernel as sk

    from volumential.fmm.exp_m2l import make_exp_m2l_solver
    from volumential.fmm.taylor_m2l import make_taylor_m2l_solver
    from volumential.mesh.meshgen import MeshGen3D, build_geometry_info

    ctx = fp64_queue.context
    q = 12
    mesh = MeshGen3D(q, 2, a=-1.0, b=1.0, queue=fp64_queue)
    ctrs = mesh.get_cell_centers()
    r = np.linalg.norm(ctrs - np.array([0.12, 0.08, 0.05]), axis=1)
    ind = np.zeros(len(ctrs))
    ind[np.argsort(r)[:5]] = 1.0
    mesh.update_mesh(
        ind, top_fraction_of_cells=5.0 / 8.0, bottom_fraction_of_cells=0.0
    )
    assert mesh.n_active_cells() == 43

    q_pts, q_w, tree, trav = build_geometry_info(
        ctx, fp64_queue, 3, q, mesh, a=-1.0, b=1.0
    )
    pts = np.stack([q_pts[d].get(fp64_queue) for d in range(3)], axis=0)
    w = q_w.get(fp64_queue)
    tbl = shared_table_cache(3, "Laplace", q, queue=fp64_queue, builder="identity")

    levs = tree.box_levels.get(fp64_queue)
    starts = tree.box_source_starts.get(fp64_queue)
    counts = tree.box_source_counts_nonchild.get(fp64_queue)
    u_ids = tree.user_source_ids.get(fp64_queue)
    coarse_mask = np.zeros(pts.shape[1], dtype=bool)
    fine_mask = np.zeros(pts.shape[1], dtype=bool)
    for b in range(len(levs)):
        if counts[b] > 0:
            idx = u_ids[starts[b] : starts[b] + counts[b]]
            if levs[b] == 1:
                coarse_mask[idx] = True
            else:
                fine_mask[idx] = True

    f_val, u_ex = _exact_gaussian_rhs_potential(
        pts, alpha=25.0, center=(0.02, 0.01, 0.01)
    )
    f_d = cla.to_device(fp64_queue, f_val)
    sw_d = cla.to_device(fp64_queue, f_val * w)
    u_max = float(np.max(np.abs(u_ex)))

    s_plain = make_exp_m2l_solver(
        fp64_queue,
        trav,
        quad_order=q,
        near_field_table=tbl,
        kernel=sk.LaplaceKernel(3),
        tol=1e-8,
        pde_conforming=False,
    )
    u_plain = np.asarray(s_plain.solve(sw_d, f_d).get(fp64_queue))
    plain_err = float(np.max(np.abs(u_plain - u_ex))) / u_max
    del s_plain
    gc.collect()
    _malloc_trim()

    for maker in (make_exp_m2l_solver, make_taylor_m2l_solver):
        s_pde = maker(
            fp64_queue,
            trav,
            quad_order=q,
            near_field_table=tbl,
            kernel=sk.LaplaceKernel(3),
            tol=1e-8,
            pde_conforming="auto",
        )
        u_pde = np.asarray(s_pde.solve(sw_d, f_d).get(fp64_queue))
        assert s_pde._pde_conforming_engine.harm_deg == 3 * q - 5
        err_c = float(np.max(np.abs(u_pde[coarse_mask] - u_ex[coarse_mask]))) / u_max
        err_f = float(np.max(np.abs(u_pde[fine_mask] - u_ex[fine_mask]))) / u_max
        vs_plain = float(np.max(np.abs(u_pde - u_plain))) / u_max
        assert err_c <= max(2.0 * plain_err, 5e-8)
        assert err_f <= max(2.0 * plain_err, 5e-8)
        assert vs_plain < max(2.0 * plain_err, 5e-8), (
            f"{maker.__name__}: vs_plain={vs_plain:.3e}, plain_err={plain_err:.3e}"
        )
        del s_pde, u_pde
        gc.collect()
        _malloc_trim()

    del tbl, trav, tree, mesh, f_d, sw_d, u_plain
    clear_near_field_cache()
    gc.collect()
    _malloc_trim()


@pytest.mark.full_accuracy
@pytest.mark.slow
def test_3d_adaptive_q16_compressed_matches_plain_exact(
    fp64_queue, shared_table_cache
) -> None:
    """Adaptive 43-leaf ``q=16, tol=1e-8`` compressed tables match plain tables.

    Gated under ``full_accuracy`` because building and unpacking dense
    ``q=16`` (``4096 x 4096``) 3D adaptive plain and compressed tables peaks
    above 9-11 GiB RSS on a single worker, exceeding 16 GiB multi-worker CI
    runners; ``q=16`` ``deg_H=43`` basis conditioning, ``q=12`` adaptive
    compressed-vs-plain parity, and uniform ``8^3`` ``q=16`` ``tol=1e-12``
    accuracy all run in the default suite.
    """
    import pyopencl.array as cla
    import sumpy.kernel as sk

    from volumential.fmm.exp_m2l import make_exp_m2l_solver
    from volumential.fmm.taylor_m2l import make_taylor_m2l_solver
    from volumential.mesh.meshgen import MeshGen3D, build_geometry_info

    ctx = fp64_queue.context
    q = 16
    center = (0.25, 0.25, 0.25)
    mesh = MeshGen3D(q, 2, a=-1.0, b=1.0, queue=fp64_queue)
    ctrs = mesh.get_cell_centers()
    r = np.linalg.norm(ctrs - np.array(center), axis=1)
    ind = np.zeros(len(ctrs))
    ind[np.argsort(r)[:5]] = 1.0
    mesh.update_mesh(
        ind, top_fraction_of_cells=5.0 / 8.0, bottom_fraction_of_cells=0.0
    )
    assert mesh.n_active_cells() == 43

    q_pts, q_w, tree, trav = build_geometry_info(
        ctx, fp64_queue, 3, q, mesh, a=-1.0, b=1.0
    )
    pts = np.stack([q_pts[d].get(fp64_queue) for d in range(3)], axis=0)
    w = q_w.get(fp64_queue)
    tbl = shared_table_cache(3, "Laplace", q, queue=fp64_queue, builder="identity")

    levs = tree.box_levels.get(fp64_queue)
    starts = tree.box_source_starts.get(fp64_queue)
    counts = tree.box_source_counts_nonchild.get(fp64_queue)
    u_ids = tree.user_source_ids.get(fp64_queue)
    coarse_mask = np.zeros(pts.shape[1], dtype=bool)
    fine_mask = np.zeros(pts.shape[1], dtype=bool)
    for b in range(len(levs)):
        if counts[b] > 0:
            idx = u_ids[starts[b] : starts[b] + counts[b]]
            if levs[b] == 1:
                coarse_mask[idx] = True
            else:
                fine_mask[idx] = True

    f_val, u_ex = _exact_gaussian_rhs_potential(pts, alpha=60.0, center=center)
    f_d = cla.to_device(fp64_queue, f_val)
    sw_d = cla.to_device(fp64_queue, f_val * w)
    u_max = float(np.max(np.abs(u_ex)))

    s_plain = make_exp_m2l_solver(
        fp64_queue,
        trav,
        quad_order=q,
        near_field_table=tbl,
        kernel=sk.LaplaceKernel(3),
        tol=1e-8,
        pde_conforming=False,
    )
    u_plain = np.asarray(s_plain.solve(sw_d, f_d).get(fp64_queue))
    del s_plain
    gc.collect()
    _malloc_trim()

    for maker in (make_exp_m2l_solver, make_taylor_m2l_solver):
        s_pde = maker(
            fp64_queue,
            trav,
            quad_order=q,
            near_field_table=tbl,
            kernel=sk.LaplaceKernel(3),
            tol=1e-8,
            pde_conforming="auto",
        )
        u_pde = np.asarray(s_pde.solve(sw_d, f_d).get(fp64_queue))
        assert s_pde._pde_conforming_engine.harm_deg == 43
        err_c = float(np.max(np.abs(u_pde[coarse_mask] - u_ex[coarse_mask]))) / u_max
        err_f = float(np.max(np.abs(u_pde[fine_mask] - u_ex[fine_mask]))) / u_max
        vs_plain = float(np.max(np.abs(u_pde - u_plain))) / u_max
        assert err_c <= 5e-9, f"{maker.__name__}: coarse err={err_c:.3e}"
        assert err_f <= 2e-8, f"{maker.__name__}: fine err={err_f:.3e}"
        assert vs_plain <= 5e-9, f"{maker.__name__}: vs_plain={vs_plain:.3e}"
        del s_pde, u_pde
        gc.collect()
        _malloc_trim()

    del tbl, trav, tree, mesh, f_d, sw_d, u_plain
    clear_near_field_cache()
    gc.collect()
    _malloc_trim()


@pytest.mark.slow
def test_uniform_8cube_q16_tight_tol_reaches_1e12() -> None:
    """Uniform ``8^3`` leaves at order 16 and ``tol=1e-12`` reach ``~1e-12``."""
    from volumential.fmm.fast_native_fmm import (
        FastNativeVolumeFMM,
        FastNativeVolumeFMMConfig,
    )

    fmm = FastNativeVolumeFMM(
        FastNativeVolumeFMMConfig(
            level=3,
            quad_order=16,
            tol=1e-12,
            domain=(-0.5, 0.5),
            near_field="folded_pde",
        )
    )
    pts, _ = fmm.flat_points_and_weights()
    f_val, u_ex = _exact_gaussian_rhs_potential(
        pts, alpha=200.0, center=(0.03, -0.02, 0.01)
    )
    u_num = fmm.solve(f_val)
    rel_inf = float(np.max(np.abs(u_num - u_ex)) / np.max(np.abs(u_ex)))
    rel_l2 = float(np.linalg.norm(u_num - u_ex) / np.linalg.norm(u_ex))
    assert rel_l2 < 1e-12, f"8^3 q=16 rel_l2={rel_l2:.3e}"
    assert rel_inf < 2e-12, f"8^3 q=16 rel_inf={rel_inf:.3e}"
    del fmm, pts, f_val, u_ex, u_num
    clear_near_field_cache()
    gc.collect()
    _malloc_trim()
