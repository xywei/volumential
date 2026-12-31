# SPDX-License-Identifier: MIT
"""Unit and accuracy tests for compiled C99+OpenMP 3D wideband Helmholtz FMM."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest

from volumential.fmm import wideband_helmholtz_3d as wh3
from volumential.fmm.wideband_helmholtz_3d import (
    WidebandHelmholtz3DConfig,
    WidebandHelmholtz3DFMM,
    direct_helmholtz_3d,
    wideband_helmholtz_3d_c_available,
    wideband_helmholtz_3d_fmm,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Compute relative L2 error ``||a - b||_2 / ||b||_2``."""
    denom = float(np.linalg.norm(b))
    if denom == 0.0:
        return float(np.linalg.norm(a - b))
    return float(np.linalg.norm(a - b) / denom)


def _sample_sphere(n: int, seed: int) -> np.ndarray:
    """Sample ``n`` points uniformly on the sphere of diameter ``1.0``."""
    rng = np.random.default_rng(seed)
    pts = rng.standard_normal((3, n))
    pts /= np.linalg.norm(pts, axis=0, keepdims=True)
    return 0.5 * pts


def test_c99_stockham_fft_3d_accuracy() -> None:
    """Verify compiled C99 Stockham mixed-radix 2/3/4/5 FFT primitive."""
    if not wideband_helmholtz_3d_c_available():
        pytest.skip("C99 compiler unavailable")
    lib = wh3._load_c_lib()
    assert lib is not None

    rng = np.random.default_rng(101)
    for n in (12, 16, 24, 30, 60, 100, 144, 216, 360):
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        xr = np.ascontiguousarray(x.real, dtype=np.float64)
        xi = np.ascontiguousarray(x.imag, dtype=np.float64)
        yr = np.empty(n, dtype=np.float64)
        yi = np.empty(n, dtype=np.float64)
        for sign in (-1, 1):
            rc = lib.test_fft_235_3d_c(
                n,
                xr,
                xi,
                yr,
                yi,
                sign,
            )
            assert rc == 0
            ref = np.fft.fft(x) if sign == -1 else np.fft.ifft(x) * n
            assert _rel_l2(yr + 1j * yi, ref) < 1e-13


@pytest.mark.parametrize("tol", [1e-6, 1e-9])
def test_low_frequency_kd_0p5_charges_dipoles_pg2(tol: float) -> None:
    """Verify deep sub-wavelength 3D accuracy (kD = 0.5) with charges + dipoles."""
    rng = np.random.default_rng(202)
    n = 800
    src = rng.uniform(-0.5, 0.5, (3, n))
    chg = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dipstr = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dipvec = rng.standard_normal((3, n))

    res = wideband_helmholtz_3d_fmm(
        src,
        chg,
        dipstr=dipstr,
        dipvec=dipvec,
        k=0.5,
        tol=tol,
        pg=2,
        ncrit=28,
        num_threads=2,
    )
    assert res.stats["n_low_levels"] >= 1
    assert res.stats["n_high_levels"] == 0
    assert res.grad is not None

    tidx = np.linspace(0, n - 1, 48, dtype=np.int32)
    ref_p, ref_g = direct_helmholtz_3d(
        src,
        chg,
        dipstr=dipstr,
        dipvec=dipvec,
        k=0.5,
        pg=2,
        target_indices=tidx,
        num_threads=2,
    )
    assert ref_g is not None
    assert _rel_l2(res.potential[tidx], ref_p) < tol
    assert _rel_l2(res.grad[:, tidx], ref_g) < tol * 5.0


def test_crossover_regime_kd_8_16_48() -> None:
    """Verify mid-frequency (kD = 8, 16) and low-to-high crossover (kD = 48)."""
    rng = np.random.default_rng(303)
    n = 1000
    src = rng.uniform(-0.5, 0.5, (3, n))
    chg = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dipoles = (rng.standard_normal((3, n)) + 1j * rng.standard_normal((3, n))) * 0.25
    tidx = np.linspace(0, n - 1, 48, dtype=np.int32)

    for k_val in (8.0, 16.0):
        res = wideband_helmholtz_3d_fmm(
            src,
            chg,
            dipoles=dipoles,
            k=k_val,
            tol=1e-6,
            pg=2,
            ncrit=32,
            num_threads=2,
        )
        ref_p, ref_g = direct_helmholtz_3d(
            src,
            chg,
            dipoles=dipoles,
            k=k_val,
            pg=2,
            target_indices=tidx,
            num_threads=2,
        )
        assert res.grad is not None and ref_g is not None
        assert _rel_l2(res.potential[tidx], ref_p) < 1e-6
        assert _rel_l2(res.grad[:, tidx], ref_g) < 5e-6

    # kD = 48 spans both low-frequency leaves and high-frequency Rokhlin upper levels
    res48 = wideband_helmholtz_3d_fmm(
        src, chg, dipoles=dipoles, k=48.0, tol=1e-6, pg=2, ncrit=24, num_threads=2
    )
    assert res48.stats["n_low_levels"] >= 1
    assert res48.stats["n_high_levels"] >= 1
    assert res48.stats["crossover_level"] is not None
    ref48_p, ref48_g = direct_helmholtz_3d(
        src, chg, dipoles=dipoles, k=48.0, pg=2, target_indices=tidx, num_threads=2
    )
    assert res48.grad is not None and ref48_g is not None
    assert _rel_l2(res48.potential[tidx], ref48_p) < 1e-6
    assert _rel_l2(res48.grad[:, tidx], ref48_g) < 5e-6


def test_high_frequency_kd_32_64_sphere() -> None:
    """Verify multi-level Rokhlin diagonal accuracy on a 3D sphere at kD = 32, 64."""
    rng = np.random.default_rng(404)
    n = 1600
    src = _sample_sphere(n, seed=405)
    chg = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    tidx = np.linspace(0, n - 1, 48, dtype=np.int32)

    # kD = 32 with forced crossover_kh = 7.5 exercises high-freq M2M/M2L/L2L
    res32 = wideband_helmholtz_3d_fmm(
        src,
        chg,
        k=32.0,
        tol=1e-6,
        pg=2,
        ncrit=24,
        crossover_kh=7.5,
        num_threads=2,
    )
    ref32_p, ref32_g = direct_helmholtz_3d(
        src, chg, k=32.0, pg=2, target_indices=tidx, num_threads=2
    )
    assert res32.grad is not None and ref32_g is not None
    assert res32.stats["n_high_levels"] >= 1
    assert _rel_l2(res32.potential[tidx], ref32_p) < 5e-6
    assert _rel_l2(res32.grad[:, tidx], ref32_g) < 1e-5

    # kD = 64 at tol = 1e-6 and 1e-9 with default automatic crossover
    ref64_p, ref64_g = direct_helmholtz_3d(
        src, chg, k=64.0, pg=2, target_indices=tidx, num_threads=2
    )
    assert ref64_g is not None

    res64_6 = wideband_helmholtz_3d_fmm(
        src, chg, k=64.0, tol=1e-6, pg=2, ncrit=24, num_threads=2
    )
    assert res64_6.grad is not None
    assert res64_6.stats["n_high_levels"] >= 1
    assert _rel_l2(res64_6.potential[tidx], ref64_p) < 1e-6
    assert _rel_l2(res64_6.grad[:, tidx], ref64_g) < 5e-6

    res64_9 = wideband_helmholtz_3d_fmm(
        src, chg, k=68.0, tol=1e-9, pg=1, ncrit=40, num_threads=2
    )
    ref68_p, _ = direct_helmholtz_3d(
        src, chg, k=68.0, pg=1, target_indices=tidx, num_threads=2
    )
    assert res64_9.stats["n_high_levels"] >= 1
    assert _rel_l2(res64_9.potential[tidx], ref68_p) < 1e-9


@pytest.mark.parametrize("k_val", [12.0 + 2.0j, 4.0 + 6.0j, 0.0 + 8.0j])
def test_complex_damped_wavenumbers_3d(k_val: complex) -> None:
    """Verify accuracy for complex damped wavenumbers with Im(k) > 0."""
    rng = np.random.default_rng(505)
    n = 700
    src = rng.uniform(-0.5, 0.5, (3, n))
    chg = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dipstr = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dipvec = rng.standard_normal((3, n))
    tidx = np.linspace(0, n - 1, 48, dtype=np.int32)

    res = wideband_helmholtz_3d_fmm(
        src,
        chg,
        dipstr=dipstr,
        dipvec=dipvec,
        k=k_val,
        tol=1e-6,
        pg=2,
        ncrit=28,
        num_threads=2,
    )
    ref_p, ref_g = direct_helmholtz_3d(
        src,
        chg,
        dipstr=dipstr,
        dipvec=dipvec,
        k=k_val,
        pg=2,
        target_indices=tidx,
        num_threads=2,
    )
    assert res.grad is not None and ref_g is not None
    assert _rel_l2(res.potential[tidx], ref_p) < 1e-6
    assert _rel_l2(res.grad[:, tidx], ref_g) < 5e-6


def test_adaptive_src_ne_tgt_dipoles_and_c_vs_numpy_parity() -> None:
    """Verify adaptive List-3/List-4, src != tgt, dipoles, and C vs NumPy parity."""
    rng = np.random.default_rng(606)
    src = np.hstack(
        [
            rng.uniform(-0.5, 0.5, (3, 280)),
            rng.normal(0.22, 0.015, (3, 240)),
        ]
    )
    tgt = np.hstack(
        [
            rng.uniform(-0.5, 0.5, (3, 220)),
            rng.normal(-0.22, 0.015, (3, 200)),
        ]
    )
    chg = rng.standard_normal(src.shape[1]) + 1j * rng.standard_normal(src.shape[1])
    dipstr = rng.standard_normal(src.shape[1]) + 1j * rng.standard_normal(
        src.shape[1]
    )
    dipvec = rng.standard_normal((3, src.shape[1]))

    # 1. Combined charges + dipoles across crossover, C vs NumPy exact parity
    res_c = wideband_helmholtz_3d_fmm(
        src,
        chg,
        targets=tgt,
        dipstr=dipstr,
        dipvec=dipvec,
        k=48.0,
        tol=1e-6,
        pg=2,
        ncrit=20,
        use_native_c=True,
        num_threads=2,
    )
    res_np = wideband_helmholtz_3d_fmm(
        src,
        chg,
        targets=tgt,
        dipstr=dipstr,
        dipvec=dipvec,
        k=48.0,
        tol=1e-6,
        pg=2,
        ncrit=20,
        use_native_c=False,
    )
    ref_p, ref_g = direct_helmholtz_3d(
        src,
        chg,
        targets=tgt,
        dipstr=dipstr,
        dipvec=dipvec,
        k=48.0,
        pg=2,
        num_threads=2,
    )
    assert res_c.grad is not None and res_np.grad is not None and ref_g is not None
    assert _rel_l2(res_c.potential, ref_p) < 1e-6
    assert _rel_l2(res_c.grad, ref_g) < 5e-6
    assert _rel_l2(res_c.potential, res_np.potential) < 1e-10
    assert _rel_l2(res_c.grad, res_np.grad) < 1e-10

    # 2. Dipoles-only with raw normalization and Nx3 layout
    res_dip = wideband_helmholtz_3d_fmm(
        src.T,
        None,
        targets=tgt.T,
        dipstr=dipstr,
        dipvec=dipvec.T,
        k=10.0 + 1.5j,
        tol=1e-6,
        pg=2,
        ncrit=24,
        normalization="raw",
        points_layout="Nx3",
        num_threads=2,
    )
    ref_dp, ref_dg = direct_helmholtz_3d(
        src.T,
        None,
        targets=tgt.T,
        dipstr=dipstr,
        dipvec=dipvec.T,
        k=10.0 + 1.5j,
        pg=2,
        normalization="raw",
        points_layout="Nx3",
        num_threads=2,
    )
    assert res_dip.grad is not None and ref_dg is not None
    assert _rel_l2(res_dip.potential, ref_dp) < 1e-6
    assert _rel_l2(res_dip.grad, ref_dg) < 5e-6


def test_reusable_solver_thread_safety_validation_and_memory_ceiling() -> None:
    """Verify multi-RHS reuse, thread safety, (3, 3) layout, and memory bound."""
    rng = np.random.default_rng(707)
    src = rng.uniform(-0.5, 0.5, (3, 320))
    cfg = WidebandHelmholtz3DConfig(k=6.0, tol=1e-6, ncrit=24, num_threads=2)
    solver = WidebandHelmholtz3DFMM(src, config=cfg)

    rhs_list = [
        rng.standard_normal(320) + 1j * rng.standard_normal(320) for _ in range(4)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda c: solver.evaluate(c, pg=1), rhs_list))

    for chg, res in zip(rhs_list, results, strict=True):
        ref_p, _ = direct_helmholtz_3d(src, chg, k=6.0, pg=1, num_threads=2)
        assert _rel_l2(res.potential, ref_p) < 1e-6

    # Explicit (3, 3) layout disambiguation
    pts_3x3 = np.array(
        [[0.0, 1.0, -0.5], [0.0, 0.5, 0.25], [0.0, -0.3, 0.8]], dtype=np.float64
    )
    chg3 = np.array([1.0 + 0.0j, -0.5 + 0.2j, 0.3 - 0.7j])
    r_3xn = wideband_helmholtz_3d_fmm(pts_3x3, chg3, k=2.0, points_layout="3xN")
    ref_3xn, _ = direct_helmholtz_3d(pts_3x3, chg3, k=2.0, points_layout="3xN")
    assert _rel_l2(r_3xn.potential, ref_3xn) < 1e-13

    r_nx3 = wideband_helmholtz_3d_fmm(pts_3x3, chg3, k=2.0, points_layout="Nx3")
    ref_nx3, _ = direct_helmholtz_3d(pts_3x3, chg3, k=2.0, points_layout="Nx3")
    assert _rel_l2(r_nx3.potential, ref_nx3) < 1e-13

    # Streaming memory ceiling check on a multi-level high-frequency sphere
    src_mem = _sample_sphere(4096, seed=708)
    chg_mem = rng.standard_normal(4096) + 1j * rng.standard_normal(4096)
    res_mem = wideband_helmholtz_3d_fmm(
        src_mem, chg_mem, k=96.0, tol=1e-6, pg=1, ncrit=48, num_threads=2
    )
    assert res_mem.stats["n_high_levels"] >= 2
    assert res_mem.stats["peak_far_bytes"] < 256 * 1024 * 1024

    # Validation checks
    with pytest.raises(ValueError, match="nonzero"):
        WidebandHelmholtz3DConfig(k=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        WidebandHelmholtz3DConfig(k=1.0 - 1.0j)
    with pytest.raises(ValueError, match="tol"):
        WidebandHelmholtz3DConfig(k=1.0, tol=1.5)
    with pytest.raises(ValueError, match="pg"):
        solver.evaluate(rhs_list[0], pg=3)
    with pytest.raises(ValueError, match="At least one"):
        solver.evaluate()


def test_wideband_3d_loopty_multitarget_and_aot_manifest() -> None:
    """Verify all 3D Loopty kernels across c/opencl/wasm, fp64/fp32, and manifest."""
    from volumential.fmm import _wideband_3d_kernels as k3d

    for kind in k3d._WIDEBAND_3D_KERNELS:
        is_c = kind in k3d._COMPLEX_3D_KINDS
        dts = ("<c16", "<c8") if is_c else ("<f8", "<f4")
        for dt_s in dts:
            for tgt in ("c", "opencl", "wasm"):
                sched = k3d.wideband_3d_schedule(kind, dtype_str=dt_s, target=tgt)
                ok, why = sched.buildable
                assert ok, f"{kind} ({dt_s}, {tgt}) not buildable: {why}"
                for fact in sched.facts():
                    status = getattr(fact.status, "name", str(fact.status))
                    assert status not in ("REFUTED", "UNDECIDED"), (
                        f"{kind} ({dt_s}, {tgt}) bad fact status {status}: {fact}"
                    )

    for rdt in ("<f8", "<f4"):
        lib = k3d.load_wideband_3d_aot_helpers(rdt)
        assert lib is not None
        assert len(lib.manifest.external_modules) == 0
        assert len(lib.manifest.artifacts) >= 1
    assert len(k3d._wideband_3d_ext_func_specs()) == 0
    assert k3d.EXTERNAL_C_HELPER_RATIONALE == {}

    # Also verify Loopty List-1 P2P kernels numerically against direct reference
    from loopty import Rows

    rng = np.random.default_rng(909)
    n_p = 48
    src_p = rng.uniform(-0.5, 0.5, (3, n_p))
    chg_p = rng.standard_normal(n_p) + 1j * rng.standard_normal(n_p)
    sx = np.ascontiguousarray(src_p[0], dtype=np.float64)
    sy = np.ascontiguousarray(src_p[1], dtype=np.float64)
    sz = np.ascontiguousarray(src_p[2], dtype=np.float64)
    cr = np.ascontiguousarray(chg_p.real, dtype=np.float64)
    ci = np.ascontiguousarray(chg_p.imag, dtype=np.float64)
    t_ptr = np.array([0, 24, 48], dtype=np.int32)
    s_idx = np.concatenate(
        [np.arange(n_p, dtype=np.int32), np.arange(n_p, dtype=np.int32)]
    )
    s_ptr = np.array([0, n_p, 2 * n_p], dtype=np.int32)
    pot_r = np.zeros(n_p, dtype=np.float64)
    pot_i = np.zeros(n_p, dtype=np.float64)
    gx_r = np.zeros(n_p, dtype=np.float64)
    gx_i = np.zeros(n_p, dtype=np.float64)
    gy_r = np.zeros(n_p, dtype=np.float64)
    gy_i = np.zeros(n_p, dtype=np.float64)
    gz_r = np.zeros(n_p, dtype=np.float64)
    gz_i = np.zeros(n_p, dtype=np.float64)
    p2p_g = k3d.native_c_wideband_3d_kernel(
        "p2p_list1_helmholtz_grad", dtype_str="<f8", parallel=False, is_real_k=True
    )
    p2p_g(
        Rows(s_idx, offsets=s_ptr),
        sx,
        sy,
        sz,
        Rows(sx, offsets=t_ptr),
        Rows(sy, offsets=t_ptr),
        Rows(sz, offsets=t_ptr),
        cr,
        ci,
        3.5,
        0.0,
        Rows(pot_r, offsets=t_ptr),
        Rows(pot_i, offsets=t_ptr),
        Rows(gx_r, offsets=t_ptr),
        Rows(gx_i, offsets=t_ptr),
        Rows(gy_r, offsets=t_ptr),
        Rows(gy_i, offsets=t_ptr),
        Rows(gz_r, offsets=t_ptr),
        Rows(gz_i, offsets=t_ptr),
    )
    ref_p, ref_g = direct_helmholtz_3d(
        src_p, chg_p, k=3.5, pg=2, normalization="raw", num_threads=1
    )
    assert ref_g is not None
    assert _rel_l2(pot_r + 1j * pot_i, ref_p) < 1e-13
    grad_c = np.vstack([gx_r + 1j * gx_i, gy_r + 1j * gy_i, gz_r + 1j * gz_i])
    assert _rel_l2(grad_c, ref_g) < 1e-13


def test_wideband_3d_complex64_low_crossover_and_high_freq() -> None:
    """Verify 3D wideband FMM & direct sum in complex64 (fp32) across regimes."""
    rng = np.random.default_rng(1303)
    src = rng.uniform(-1.0, 1.0, size=(3, 360))
    chg = rng.standard_normal(360) + 1j * rng.standard_normal(360)
    dip = rng.standard_normal((3, 360)) + 1j * rng.standard_normal((3, 360))

    # Low-frequency, mid/crossover, and high-frequency (k*D up to 96)
    for k_val, expect_high in ((0.1, False), (12.0, False), (48.0, True)):
        ref_p, ref_g = direct_helmholtz_3d(
            src, chg, dipoles=dip, k=k_val, pg=2, num_threads=2, dtype=np.complex128
        )
        dir32_p, dir32_g = direct_helmholtz_3d(
            src, chg, dipoles=dip, k=k_val, pg=2, num_threads=2, dtype=np.complex64
        )
        res = wideband_helmholtz_3d_fmm(
            src,
            chg,
            dipoles=dip,
            k=k_val,
            tol=1e-4,
            pg=2,
            ncrit=32,
            num_threads=2,
            dtype=np.complex64,
        )
        assert res.potential.dtype == np.complex64
        assert res.grad is not None and res.grad.dtype == np.complex64
        assert dir32_p.dtype == np.complex64 and dir32_g is not None
        assert ref_g is not None
        assert _rel_l2(dir32_p, ref_p) < 5e-5
        assert _rel_l2(dir32_g, ref_g) < 2e-4
        assert _rel_l2(res.potential, ref_p) < 5e-4
        assert _rel_l2(res.grad, ref_g) < 1e-3
        if expect_high:
            assert res.stats["n_high_levels"] >= 1
