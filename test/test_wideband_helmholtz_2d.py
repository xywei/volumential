# SPDX-License-Identifier: MIT
"""Unit and accuracy tests for compiled C99+OpenMP 2D wideband Helmholtz FMM."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from scipy.special import hankel1

from volumential.fmm import wideband_helmholtz_2d as wh
from volumential.fmm.wideband_helmholtz_2d import (
    WidebandHelmholtz2DConfig,
    WidebandHelmholtz2DFMM,
    WidebandVolumeFarFieldAdapter,
    direct_helmholtz_2d,
    make_wideband_far_field_evaluator,
    wideband_helmholtz_2d_c_available,
    wideband_helmholtz_2d_fmm,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(b))
    if denom == 0.0:
        return float(np.linalg.norm(a - b))
    return float(np.linalg.norm(a - b) / denom)


def test_c99_hankel_and_stockham_fft_accuracy() -> None:
    """Verify compiled C99 Hankel H0/H1 and Stockham 2/3/4/5 FFT primitives."""
    if not wideband_helmholtz_2d_c_available():
        pytest.skip("C99 compiler unavailable")
    lib = wh._load_c_lib()
    assert lib is not None

    zs = np.array(
        [
            *np.logspace(-6, 5, 160),
            0.01 + 0.02j,
            1.2 + 1.8j,
            4.5 + 2.5j,
            5.4 + 0.05j,
            5.6 + 0.05j,
            10.0 + 10.0j,
            40.0 + 4.0j,
            0.0 + 8.0j,
            120.0 + 0.01j,
        ],
        dtype=np.complex128,
    )
    zr = np.ascontiguousarray(zs.real, dtype=np.float64)
    zi = np.ascontiguousarray(zs.imag, dtype=np.float64)
    h0r = np.empty_like(zr)
    h0i = np.empty_like(zr)
    h1r = np.empty_like(zr)
    h1i = np.empty_like(zr)
    lib.test_hankel01_batch_c(
        len(zs),
        zr,
        zi,
        h0r,
        h0i,
        h1r,
        h1i,
    )
    h0_ref = hankel1(0, zs)
    h1_ref = hankel1(1, zs)
    err0 = np.max(np.abs((h0r + 1j * h0i) - h0_ref) / np.abs(h0_ref))
    err1 = np.max(np.abs((h1r + 1j * h1i) - h1_ref) / np.abs(h1_ref))
    assert err0 < 1e-12
    assert err1 < 5e-12

    rng = np.random.default_rng(101)
    for n in (16, 24, 30, 60, 100, 144, 216, 360, 1500, 2880, 65536):
        x = rng.standard_normal(n) + 1j * rng.standard_normal(n)
        xr = np.ascontiguousarray(x.real, dtype=np.float64)
        xi = np.ascontiguousarray(x.imag, dtype=np.float64)
        yr = np.empty(n, dtype=np.float64)
        yi = np.empty(n, dtype=np.float64)
        for sign in (-1, 1):
            rc = lib.test_fft_235_c(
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


@pytest.mark.parametrize("tol", [1e-6, 1e-9, 1e-12])
def test_low_frequency_kd_0p2_charges_dipoles_pg2(tol: float) -> None:
    """Verify deep sub-wavelength accuracy (kD = 0.2) across tolerances."""
    rng = np.random.default_rng(202)
    n = 600
    src = rng.uniform(-0.5, 0.5, (2, n))
    chg = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dipstr = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dipvec = rng.standard_normal((2, n))

    res = wideband_helmholtz_2d_fmm(
        src,
        chg,
        dipstr=dipstr,
        dipvec=dipvec,
        k=0.2,
        tol=tol,
        pg=2,
        ncrit=24,
        num_threads=2,
    )
    assert res.stats["n_low_levels"] >= 1
    assert res.stats["n_high_levels"] == 0
    assert res.grad is not None

    tidx = np.linspace(0, n - 1, 64, dtype=np.int32)
    ref_p, ref_g = direct_helmholtz_2d(
        src, chg, dipstr=dipstr, dipvec=dipvec, k=0.2, pg=2, target_indices=tidx
    )
    assert ref_g is not None
    assert _rel_l2(res.potential[tidx], ref_p) < tol
    assert _rel_l2(res.grad[:, tidx], ref_g) < tol * 5.0


def test_crossover_regime_kd_16_and_kd_64() -> None:
    """Verify seamless crossover with both low- and high-frequency levels."""
    rng = np.random.default_rng(303)
    n = 1200
    src = rng.uniform(-0.5, 0.5, (2, n))
    chg = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dipoles = (rng.standard_normal((2, n)) + 1j * rng.standard_normal((2, n))) * 0.25
    tidx = np.linspace(0, n - 1, 64, dtype=np.int32)

    # kD = 16: low-frequency / near-crossover transition
    res16 = wideband_helmholtz_2d_fmm(
        src, chg, dipoles=dipoles, k=16.0, tol=1e-6, pg=2, ncrit=24, num_threads=2
    )
    ref16_p, ref16_g = direct_helmholtz_2d(
        src, chg, dipoles=dipoles, k=16.0, pg=2, target_indices=tidx
    )
    assert res16.grad is not None and ref16_g is not None
    assert _rel_l2(res16.potential[tidx], ref16_p) < 1e-6
    assert _rel_l2(res16.grad[:, tidx], ref16_g) < 5e-6

    # kD = 64: spans both low-frequency leaves and high-frequency upper levels
    res64 = wideband_helmholtz_2d_fmm(
        src, chg, dipoles=dipoles, k=64.0, tol=1e-6, pg=2, ncrit=24, num_threads=2
    )
    assert res64.stats["n_low_levels"] >= 1
    assert res64.stats["n_high_levels"] >= 1
    assert res64.stats["crossover_level"] is not None
    ref64_p, ref64_g = direct_helmholtz_2d(
        src, chg, dipoles=dipoles, k=64.0, pg=2, target_indices=tidx
    )
    assert res64.grad is not None and ref64_g is not None
    assert _rel_l2(res64.potential[tidx], ref64_p) < 1e-6
    assert _rel_l2(res64.grad[:, tidx], ref64_g) < 5e-6


def test_high_frequency_kd_200_and_extreme_kd_7500() -> None:
    """Verify Rokhlin diagonal accuracy at kD = 200 and extreme kD = 7,500."""
    rng = np.random.default_rng(404)

    # 1. 2D domain at kD = 200, tol = 1e-9, pg = 2
    n200 = 1500
    src200 = rng.uniform(-0.5, 0.5, (2, n200))
    chg200 = rng.standard_normal(n200) + 1j * rng.standard_normal(n200)
    tidx200 = np.linspace(0, n200 - 1, 48, dtype=np.int32)
    res200 = wideband_helmholtz_2d_fmm(
        src200, chg200, k=200.0, tol=1e-9, pg=2, ncrit=32, num_threads=2
    )
    assert res200.stats["n_high_levels"] >= 1
    ref200_p, ref200_g = direct_helmholtz_2d(
        src200, chg200, k=200.0, pg=2, target_indices=tidx200
    )
    assert res200.grad is not None and ref200_g is not None
    assert _rel_l2(res200.potential[tidx200], ref200_p) < 1e-9
    assert _rel_l2(res200.grad[:, tidx200], ref200_g) < 5e-9

    # 2. Extreme high-frequency curve at kD = 7,500 (tol = 1e-6 and 1e-9, pg = 2)
    n_c = 4000
    theta = np.linspace(0.0, 2.0 * np.pi, n_c, endpoint=False)
    src_c = np.vstack([0.5 * np.cos(theta), 0.5 * np.sin(theta)])
    chg_c = rng.standard_normal(n_c) + 1j * rng.standard_normal(n_c)
    tidx_c = np.linspace(0, n_c - 1, 32, dtype=np.int32)
    ref_c_p, ref_c_g = direct_helmholtz_2d(
        src_c, chg_c, k=7500.0, pg=2, target_indices=tidx_c, num_threads=2
    )
    assert ref_c_g is not None

    res_7500_6 = wideband_helmholtz_2d_fmm(
        src_c, chg_c, k=7500.0, tol=1e-6, pg=1, ncrit=64, num_threads=2
    )
    assert res_7500_6.stats["n_high_levels"] >= 3
    assert _rel_l2(res_7500_6.potential[tidx_c], ref_c_p) < 1e-6

    res_7500_9 = wideband_helmholtz_2d_fmm(
        src_c, chg_c, k=7500.0, tol=1e-9, pg=2, ncrit=64, num_threads=2
    )
    assert res_7500_9.grad is not None
    assert _rel_l2(res_7500_9.potential[tidx_c], ref_c_p) < 1e-9
    assert _rel_l2(res_7500_9.grad[:, tidx_c], ref_c_g) < 5e-9


@pytest.mark.parametrize("k_val", [30.0 + 3.0j, 5.0 + 15.0j, 0.0 + 8.0j])
def test_complex_damped_wavenumbers(k_val: complex) -> None:
    """Verify accuracy for complex damped wavenumbers with Im(k) > 0."""
    rng = np.random.default_rng(505)
    n = 700
    src = rng.uniform(-0.5, 0.5, (2, n))
    chg = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dipstr = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    dipvec = rng.standard_normal((2, n))
    tidx = np.linspace(0, n - 1, 48, dtype=np.int32)

    res = wideband_helmholtz_2d_fmm(
        src,
        chg,
        dipstr=dipstr,
        dipvec=dipvec,
        k=k_val,
        tol=1e-6,
        pg=2,
        ncrit=24,
        num_threads=2,
    )
    ref_p, ref_g = direct_helmholtz_2d(
        src, chg, dipstr=dipstr, dipvec=dipvec, k=k_val, pg=2, target_indices=tidx
    )
    assert res.grad is not None and ref_g is not None
    assert _rel_l2(res.potential[tidx], ref_p) < 1e-6
    assert _rel_l2(res.grad[:, tidx], ref_g) < 5e-6


def test_adaptive_sources_ne_targets_dipoles_and_c_vs_numpy_parity() -> None:
    """Verify adaptive List-3/List-4, dipoles-only, and C vs NumPy parity."""
    rng = np.random.default_rng(606)
    src = np.hstack(
        [
            rng.uniform(-0.5, 0.5, (2, 300)),
            rng.normal(0.22, 0.012, (2, 300)),
        ]
    )
    tgt = np.hstack(
        [
            rng.uniform(-0.5, 0.5, (2, 240)),
            rng.normal(-0.22, 0.015, (2, 240)),
        ]
    )
    chg = rng.standard_normal(src.shape[1]) + 1j * rng.standard_normal(src.shape[1])
    dipstr = rng.standard_normal(src.shape[1]) + 1j * rng.standard_normal(
        src.shape[1]
    )
    dipvec = rng.standard_normal((2, src.shape[1]))

    # 1. Combined charges + dipoles, crossover k = 60, C vs NumPy parity
    res_c = wideband_helmholtz_2d_fmm(
        src,
        chg,
        targets=tgt,
        dipstr=dipstr,
        dipvec=dipvec,
        k=60.0,
        tol=1e-6,
        pg=2,
        ncrit=18,
        use_native_c=True,
        num_threads=2,
    )
    res_np = wideband_helmholtz_2d_fmm(
        src,
        chg,
        targets=tgt,
        dipstr=dipstr,
        dipvec=dipvec,
        k=60.0,
        tol=1e-6,
        pg=2,
        ncrit=18,
        use_native_c=False,
    )
    ref_p, ref_g = direct_helmholtz_2d(
        src, chg, targets=tgt, dipstr=dipstr, dipvec=dipvec, k=60.0, pg=2
    )
    assert res_c.grad is not None and res_np.grad is not None and ref_g is not None
    assert _rel_l2(res_c.potential, ref_p) < 1e-6
    assert _rel_l2(res_c.grad, ref_g) < 5e-6
    assert _rel_l2(res_c.potential, res_np.potential) < 1e-10
    assert _rel_l2(res_c.grad, res_np.grad) < 1e-10

    # 2. Dipoles-only with raw Hankel normalization and Nx2 layout
    res_dip = wideband_helmholtz_2d_fmm(
        src.T,
        None,
        targets=tgt.T,
        dipstr=dipstr,
        dipvec=dipvec.T,
        k=12.0 + 1.5j,
        tol=1e-6,
        pg=2,
        ncrit=20,
        normalization="hankel",
        points_layout="Nx2",
        num_threads=2,
    )
    ref_dp, ref_dg = direct_helmholtz_2d(
        src.T,
        None,
        targets=tgt.T,
        dipstr=dipstr,
        dipvec=dipvec.T,
        k=12.0 + 1.5j,
        pg=2,
        normalization="hankel",
        points_layout="Nx2",
    )
    assert res_dip.grad is not None and ref_dg is not None
    assert _rel_l2(res_dip.potential, ref_dp) < 1e-6
    assert _rel_l2(res_dip.grad, ref_dg) < 5e-6


def test_reusable_solver_thread_safety_and_validation() -> None:
    """Verify multi-RHS reuse, thread safety, (2, 2) layout, and error handling."""
    rng = np.random.default_rng(707)
    src = rng.uniform(-0.5, 0.5, (2, 300))
    cfg = WidebandHelmholtz2DConfig(k=8.0, tol=1e-6, ncrit=24, num_threads=2)
    solver = WidebandHelmholtz2DFMM(src, config=cfg)

    rhs_list = [
        rng.standard_normal(300) + 1j * rng.standard_normal(300) for _ in range(4)
    ]
    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(lambda c: solver.evaluate(c, pg=1), rhs_list))

    for chg, res in zip(rhs_list, results, strict=True):
        ref_p, _ = direct_helmholtz_2d(src, chg, k=8.0, pg=1)
        assert _rel_l2(res.potential, ref_p) < 1e-6

    # Explicit (2, 2) layout disambiguation
    pts_2x2 = np.array([[0.0, 1.0], [0.0, 0.5]], dtype=np.float64)
    chg2 = np.array([1.0 + 0.0j, -0.5 + 0.2j])
    r_2xn = wideband_helmholtz_2d_fmm(pts_2x2, chg2, k=2.0, points_layout="2xN")
    ref_2xn, _ = direct_helmholtz_2d(pts_2x2, chg2, k=2.0, points_layout="2xN")
    assert _rel_l2(r_2xn.potential, ref_2xn) < 1e-13

    r_nx2 = wideband_helmholtz_2d_fmm(pts_2x2, chg2, k=2.0, points_layout="Nx2")
    ref_nx2, _ = direct_helmholtz_2d(pts_2x2, chg2, k=2.0, points_layout="Nx2")
    assert _rel_l2(r_nx2.potential, ref_nx2) < 1e-13

    # Validation checks
    with pytest.raises(ValueError, match="nonzero"):
        WidebandHelmholtz2DConfig(k=0.0)
    with pytest.raises(ValueError, match="non-negative"):
        WidebandHelmholtz2DConfig(k=1.0 - 1.0j)
    with pytest.raises(ValueError, match="tol"):
        WidebandHelmholtz2DConfig(k=1.0, tol=1.5)
    with pytest.raises(ValueError, match="pg"):
        solver.evaluate(rhs_list[0], pg=3)
    with pytest.raises(ValueError, match="At least one"):
        solver.evaluate()


def test_overflow_free_extreme_k_order_and_rokhlin_selectors() -> None:
    """Verify overflow-free order/Rokhlin parameter selection up to kD = 1e6."""
    h_level2 = 0.25
    prev_p = 0
    for kd in (7500.0, 30000.0, 100000.0, 200000.0, 500000.0, 1000000.0):
        for tol in (1e-6, 1e-9):
            p = wh._select_multipole_order(complex(kd, 0.0), h_level2, tol)
            is_high, l_rok, p_sig = wh._select_rokhlin_params(
                complex(kd, 0.0), h_level2, tol, p, None
            )
            z_in = 0.5 * np.sqrt(2.0) * kd * h_level2
            assert is_high
            assert np.isfinite(p) and p > z_in
            # Ensure excess bandwidth is not prematurely truncated at large kD
            assert p > z_in + 2.5 * (z_in ** (1.0 / 3.0))
            assert np.isfinite(l_rok) and l_rok >= p
            assert p_sig > l_rok + 2 * p
            assert p_sig % 4 == 0
        p6 = wh._select_multipole_order(complex(kd, 0.0), h_level2, 1e-6)
        assert p6 > prev_p
        prev_p = p6

    # Complex damped wavenumber must also remain finite and overflow-free
    p_c = wh._select_multipole_order(100000.0 + 4.0j, h_level2, 1e-6)
    is_high_c, l_c, ps_c = wh._select_rokhlin_params(
        100000.0 + 4.0j, h_level2, 1e-6, p_c, None
    )
    assert is_high_c and p_c > 17000 and l_c >= p_c and ps_c % 4 == 0

    # Loose tol must retain the oscillatory bandwidth floor ceil(|z_in|), and
    # subnormal-adjacent tol must not raise ValueError in log cancellation guard.
    p_loose = wh._select_multipole_order(complex(100000.0, 0.0), h_level2, 0.6)
    assert p_loose >= int(np.ceil(0.5 * np.sqrt(2.0) * 100000.0 * h_level2))
    is_high_tiny, _, _ = wh._select_rokhlin_params(
        complex(10.0, 0.0), 0.25, 1e-323, 30, None
    )
    assert not is_high_tiny


def test_extreme_high_frequency_kd_30k_and_100k() -> None:
    """Verify extreme high-frequency FMM accuracy at kD = 30,000 and 100,000."""
    rng = np.random.default_rng(808)
    n_c = 2000
    theta = np.linspace(0.0, 2.0 * np.pi, n_c, endpoint=False)
    src_c = np.vstack([0.5 * np.cos(theta), 0.5 * np.sin(theta)])
    chg_c = rng.standard_normal(n_c) + 1j * rng.standard_normal(n_c)
    tidx_c = np.linspace(0, n_c - 1, 32, dtype=np.int32)

    # 1. kD = 30,000 at tol = 1e-6 and 1e-9 (including gradient pg = 2)
    ref_30k_p, ref_30k_g = direct_helmholtz_2d(
        src_c, chg_c, k=30000.0, pg=2, target_indices=tidx_c, num_threads=2
    )
    assert ref_30k_g is not None

    res_30k_6 = wideband_helmholtz_2d_fmm(
        src_c, chg_c, k=30000.0, tol=1e-6, pg=1, ncrit=64, num_threads=2
    )
    assert res_30k_6.stats["n_high_levels"] >= 3
    assert _rel_l2(res_30k_6.potential[tidx_c], ref_30k_p) < 1e-6

    res_30k_9 = wideband_helmholtz_2d_fmm(
        src_c, chg_c, k=30000.0, tol=1e-9, pg=2, ncrit=64, num_threads=2
    )
    assert res_30k_9.grad is not None
    assert _rel_l2(res_30k_9.potential[tidx_c], ref_30k_p) < 1e-9
    assert _rel_l2(res_30k_9.grad[:, tidx_c], ref_30k_g) < 5e-9

    # 2. kD = 100,000 and 150,000 at tol = 1e-6 (well beyond previous 20k order cap)
    for kd_ext, min_p in ((100000.0, 17000), (150000.0, 26000)):
        ref_ext_p, _ = direct_helmholtz_2d(
            src_c, chg_c, k=kd_ext, pg=1, target_indices=tidx_c, num_threads=2
        )
        res_ext = wideband_helmholtz_2d_fmm(
            src_c, chg_c, k=kd_ext, tol=1e-6, pg=1, ncrit=64, num_threads=2
        )
        assert max(res_ext.stats["level_orders"].values()) > min_p
        assert _rel_l2(res_ext.potential[tidx_c], ref_ext_p) < 1e-6
        assert np.all(np.isfinite(res_ext.potential))


def test_wideband_2d_loopty_multitarget_and_aot_manifest() -> None:
    """Verify all 2D Loopty kernels across c/opencl/wasm, fp64/fp32, and manifest."""
    from volumential.fmm import _wideband_2d_kernels as k2d

    for kind in k2d._WIDEBAND_2D_KERNELS:
        dts = ("<c16", "<c8") if kind != "build_rokhlin_shifts" else ("<f8", "<f4")
        for dt_s in dts:
            for tgt in ("c", "opencl", "wasm"):
                sched = k2d.wideband_2d_schedule(kind, dtype_str=dt_s, target=tgt)
                ok, why = sched.buildable
                assert ok, f"{kind} ({dt_s}, {tgt}) not buildable: {why}"
                for fact in sched.facts():
                    status = getattr(fact.status, "name", str(fact.status))
                    assert status not in ("REFUTED", "UNDECIDED"), (
                        f"{kind} ({dt_s}, {tgt}) bad fact status {status}: {fact}"
                    )

    for rdt in ("<f8", "<f4"):
        lib = k2d.load_wideband_2d_aot_helpers(rdt)
        assert lib is not None
        assert len(lib.manifest.external_modules) == 0
        assert len(lib.manifest.artifacts) >= 1
    assert len(k2d._wideband_2d_ext_func_specs()) == 0
    assert k2d.EXTERNAL_C_HELPER_RATIONALE == {}


def test_wideband_2d_complex64_low_crossover_and_high_freq() -> None:
    """Verify 2D wideband FMM & direct sum in complex64 (fp32) across regimes."""
    rng = np.random.default_rng(1202)
    src = rng.uniform(-1.0, 1.0, size=(2, 240))
    chg = rng.standard_normal(240) + 1j * rng.standard_normal(240)
    dip = rng.standard_normal((2, 240)) + 1j * rng.standard_normal((2, 240))

    # Low-frequency, mid/crossover, and high-frequency (k*D up to 256)
    for k_val, expect_high in ((0.1, False), (16.0, False), (128.0, True)):
        ref_p, ref_g = direct_helmholtz_2d(
            src, chg, dipoles=dip, k=k_val, pg=2, num_threads=2, dtype=np.complex128
        )
        dir32_p, dir32_g = direct_helmholtz_2d(
            src, chg, dipoles=dip, k=k_val, pg=2, num_threads=2, dtype=np.complex64
        )
        res = wideband_helmholtz_2d_fmm(
            src,
            chg,
            dipoles=dip,
            k=k_val,
            tol=1e-4,
            pg=2,
            ncrit=24,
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


def _direct_list1_near_2d(
    solver: WidebandHelmholtz2DFMM,
    src: np.ndarray,
    chg: np.ndarray,
    *,
    tgt: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    k: complex,
    pg: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute exact direct sum restricted to *solver*'s List-1 box pairs."""
    n_tgt = solver._n_tgt
    pot = np.zeros(n_tgt, dtype=np.complex128)
    grad = np.zeros((2, n_tgt), dtype=np.complex128) if pg == 2 else None
    tgt_pts = src if tgt is None else tgt
    for li, t_box in enumerate(solver._tgt_leaf_ids):
        t0, t1 = int(solver._tgt_start[t_box]), int(solver._tgt_end[t_box])
        t_orig = solver._tgt_perm[t0:t1]
        p0, p1 = int(solver._l1_ptr[li]), int(solver._l1_ptr[li + 1])
        s_chunks = [
            solver._src_perm[
                int(solver._src_start[sb]) : int(solver._src_end[sb])
            ]
            for sb in solver._l1_src_boxes[p0:p1]
        ]
        if not s_chunks:
            continue
        s_orig = np.concatenate(s_chunks)
        sub_dip = None if dipoles is None else dipoles[:, s_orig]
        # For self-evaluation, skip identical source/target indices explicitly.
        if tgt is None:
            for ti in t_orig:
                keep = s_orig[s_orig != ti]
                if keep.size == 0:
                    continue
                d_sub = None if dipoles is None else dipoles[:, keep]
                p_i, g_i = direct_helmholtz_2d(
                    src[:, keep],
                    chg[keep],
                    targets=tgt_pts[:, ti : ti + 1],
                    dipoles=d_sub,
                    k=k,
                    pg=pg,
                    num_threads=1,
                )
                pot[ti] = p_i[0]
                if grad is not None and g_i is not None:
                    grad[:, ti] = g_i[:, 0]
        else:
            p_b, g_b = direct_helmholtz_2d(
                src[:, s_orig],
                chg[s_orig],
                targets=tgt_pts[:, t_orig],
                dipoles=sub_dip,
                k=k,
                pg=pg,
                num_threads=1,
            )
            pot[t_orig] = p_b
            if grad is not None and g_b is not None:
                grad[:, t_orig] = g_b
    return pot, grad


def test_include_near_field_switch_and_far_field_exactness_2d() -> None:
    """Verify 2D include_near_field=False skips List-1 and preserves far-field."""
    rng = np.random.default_rng(1402)
    src = np.hstack(
        [
            rng.uniform(-0.5, 0.5, (2, 180)),
            rng.normal(0.2, 0.02, (2, 120)),
        ]
    )
    chg = rng.standard_normal(src.shape[1]) + 1j * rng.standard_normal(
        src.shape[1]
    )
    dip = rng.standard_normal((2, src.shape[1])) + 1j * rng.standard_normal(
        (2, src.shape[1])
    )

    for k_val in (8.0, 64.0):
        cfg_full = WidebandHelmholtz2DConfig(
            k=k_val, tol=1e-9, ncrit=20, num_threads=2, include_near_field=True
        )
        solver_full = WidebandHelmholtz2DFMM(src, config=cfg_full)
        res_full = solver_full.evaluate(
            chg, dipoles=dip, pg=2, include_near_field=True
        )
        res_far = solver_full.evaluate(
            chg, dipoles=dip, pg=2, include_near_field=False
        )
        assert res_full.stats["include_near_field"] is True
        assert res_far.stats["include_near_field"] is False
        assert res_far.timings["near_s"] == 0.0
        assert res_full.grad is not None and res_far.grad is not None

        near_p, near_g = _direct_list1_near_2d(
            solver_full, src, chg, dipoles=dip, k=k_val, pg=2
        )
        assert near_g is not None
        assert _rel_l2(res_full.potential - res_far.potential, near_p) < 1e-13
        assert _rel_l2(res_full.grad - res_far.grad, near_g) < 1e-13

        cfg_far = WidebandHelmholtz2DConfig(
            k=k_val, tol=1e-9, ncrit=20, num_threads=2, include_near_field=False
        )
        solver_far = WidebandHelmholtz2DFMM(src, config=cfg_far)
        assert solver_far._l1_src_boxes.size == 0
        res_cfg_far = solver_far.evaluate(chg, dipoles=dip, pg=2)
        assert res_cfg_far.grad is not None
        assert _rel_l2(res_cfg_far.potential, res_far.potential) < 1e-14
        assert _rel_l2(res_cfg_far.grad, res_far.grad) < 1e-14

        res_oneshot = wideband_helmholtz_2d_fmm(
            src, chg, dipoles=dip, k=k_val, tol=1e-9, pg=2, ncrit=20,
            num_threads=2, include_near_field=False,
        )
        assert _rel_l2(res_oneshot.potential, res_far.potential) < 1e-14

        with pytest.raises(ValueError, match="include_near_field=False"):
            solver_far.evaluate(chg, include_near_field=True)

    with pytest.raises(ValueError, match="include_near_field"):
        WidebandHelmholtz2DConfig(k=4.0, include_near_field=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="include_near_field"):
        solver_full.evaluate(chg, include_near_field=0)  # type: ignore[arg-type]


def test_wideband_volume_far_field_adapter_2d() -> None:
    """Verify drop-in 2D WidebandVolumeFarFieldAdapter and factory."""
    rng = np.random.default_rng(1502)
    n = 320
    pts = rng.uniform(-0.5, 0.5, (2, n))
    weights = rng.uniform(0.5, 1.5, n)
    density = rng.standard_normal(n) + 1j * rng.standard_normal(n)

    adapter = make_wideband_far_field_evaluator(
        pts, weights=weights, k=24.0, tol=1e-9, ncrit=24, num_threads=2
    )
    assert isinstance(adapter, WidebandVolumeFarFieldAdapter)
    assert adapter.dim == 2
    assert adapter.n_src == n and adapter.n_tgt == n
    assert adapter.config.include_near_field is False
    assert adapter.weights is not None

    ref_res = wideband_helmholtz_2d_fmm(
        pts, weights * density, k=24.0, tol=1e-9, pg=2, ncrit=24,
        num_threads=2, include_near_field=False,
    )
    assert ref_res.grad is not None

    u_far = adapter(density)
    assert isinstance(u_far, np.ndarray)
    assert adapter.last_result is not None
    assert adapter.last_result.timings["near_s"] == 0.0
    assert _rel_l2(u_far, ref_res.potential) < 1e-14

    u_p, u_g = adapter.apply(density, pg=2)
    assert _rel_l2(u_p, ref_res.potential) < 1e-14
    assert _rel_l2(u_g, ref_res.grad) < 1e-14

    linop = adapter.as_linear_operator()
    assert linop.shape == (n, n)
    assert _rel_l2(linop @ density, ref_res.potential) < 1e-14

    with pytest.raises(ValueError, match="weights length"):
        make_wideband_far_field_evaluator(pts, weights=weights[:-1], k=24.0)
    with pytest.raises(ValueError, match="density length"):
        adapter.apply(density[:-1])
