# SPDX-License-Identifier: MIT
"""Wave-14c tests: Symbolic Wideband FMM with L1-Resident Clenshaw T_L Synthesis.

Verifies:
1. Octant-symmetric :math:`S^2` (3D) and :math:`S^1` (2D) quadrature grids,
   exact 15-radius (3D) and 7-radius (2D) canonical List-2 classification,
   L1-resident Hankel table compression ratios (``2,500x+`` at ``L = 100``),
   and conditioning-aware Rokhlin bandwidth selection (including strict
   :math:`L < 2 k H` mode).
2. Loopty ISL obligation discharge (``0 REFUTED``, ``buildable == (True, '')``)
   across all 6 Wave-14c ``@kernel`` definitions and all 12 Native-C AVX-512
   OpenMP schedules (``float64`` and ``float32``).
3. Machine-precision parity (``rel_l2 < 1e-13``) between zero-table L1-resident
   box-tiled Clenshaw :math:`T_L` M2L and classical dense precomputed :math:`T_L`
   M2L in both 3D (Legendre) and 2D (Chebyshev), across single- and multi-channel
   inputs and both ``"loopty-c"`` and ``"numpy"`` backends.
4. Compact ``pswf0`` / prolate local spherical interpolation spectral accuracy
   (``< 1e-7`` on worst-case 3D FMM plane waves), exact machine-precision
   algebraic adjointness (``< 1e-13`` for both scalar ``+1`` and tangential
   ``-1`` polar parity), ``16x``-compressed octant phase butterfly exactness
   (``< 1e-13``), and parity against the :math:`O(L^3)` dense SHT baseline.
5. Symbolic characteristic-variety polarization compression (``sympy`` symbol
   factorization + direct analytical Green's tensors) for:
   - 3D / 2D Helmholtz potential & gradient (``4x`` compression),
   - 3D Helmholtz double-layer & second-order mixed derivatives (``0`` extra),
   - 3D Time-Harmonic Maxwell :math:`(\\mathbf{E}, \\mathbf{H})` (2 tangential
     signatures, ``3x`` compression),
   - 3D Time-Harmonic Navier Elastodynamics :math:`(\\mathbf{u},
       \\boldsymbol{\\sigma})`
     (1 :math:`P`-wave + 2 :math:`S`-wave signatures, ``3x`` compression).
6. End-to-end two-regime wideband accuracy against direct analytical references
   across:
   - 3D Helmholtz super-wavelength (``D = 8*lambda, 16*lambda``),
   - 3D Helmholtz two-regime sub-wavelength crossover bridge
     (:math:`j_n(k H / 2)` ``T2S`` / ``S2T``),
   - 3D Helmholtz + Gradient, 3D Maxwell, 3D Navier Elastodynamics,
   - 2D high-frequency Helmholtz (``D = 16*lambda``) and two-regime crossover.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, facts_for

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.wideband_fmm import (
    CANONICAL_2D_LIST2_R2,
    CANONICAL_3D_LIST2_R2,
    WidebandFMMConfig,
    WidebandFMMEngine,
    all_wideband_native_c_schedules,
    anterpolate_signature,
    apply_clenshaw_m2l,
    apply_dense_m2l,
    apply_dense_sht_interp,
    apply_phi_fft_anterp,
    apply_phi_fft_interp,
    apply_pswf_octant_l2l,
    apply_pswf_octant_m2m,
    build_canonical_list2_table,
    build_dense_sht_plan,
    build_dense_tl_table,
    build_octant_phase_butterfly,
    build_phi_fft_plan,
    build_pswf_level_transfer_plan,
    build_rokhlin_coefficient_table,
    build_signature_grid,
    build_synthetic_cousin_m2l_plan,
    build_t2s_s2t_bridge,
    compile_helmholtz_spec,
    compile_maxwell_spec,
    compile_navier_elastodynamics_spec,
    direct_helmholtz_potential,
    direct_helmholtz_second_deriv,
    direct_maxwell_fields,
    direct_navier_elastodynamics,
    eval_pswf0_window,
    evaluate_tl_clenshaw_numpy,
    expand_plan_for_channels,
    interpolate_signature,
    l2p_symbolic_box,
    m2l_roofline_telemetry,
    p2m_symbolic_box,
    rokhlin_clenshaw_m2l_tiled_kernel,
    rokhlin_dense_m2l_tiled_kernel,
    rokhlin_octant_phase_l2l_kernel,
    rokhlin_octant_phase_m2m_kernel,
    rokhlin_pswf_theta_anterp_kernel,
    rokhlin_pswf_theta_interp_kernel,
    select_rokhlin_bandwidth,
    table_compression_metrics,
)


# ---------------------------------------------------------------------------
# 1. Signature Grid, 15/7-Radius Canonical List-2 & Rokhlin Tables
# ---------------------------------------------------------------------------


def test_canonical_list2_radii_exact() -> None:
    """Verify exact 15 unique squared radii in 3D and 7 in 2D."""
    t3 = build_canonical_list2_table(3)
    assert t3.offsets.shape == (316, 3)
    assert tuple(int(v) for v in t3.unique_r2) == CANONICAL_3D_LIST2_R2
    assert len(t3.unique_r2) == 15
    assert np.allclose(np.linalg.norm(t3.unit_dirs, axis=1), 1.0, atol=1e-15)

    t2 = build_canonical_list2_table(2)
    assert t2.offsets.shape == (40, 2)
    assert tuple(int(v) for v in t2.unique_r2) == CANONICAL_2D_LIST2_R2
    assert len(t2.unique_r2) == 7
    assert np.allclose(np.linalg.norm(t2.unit_dirs, axis=1), 1.0, atol=1e-15)


@pytest.mark.parametrize("dim", [2, 3])
def test_signature_grid_quadrature_and_octant_symmetry(dim: int) -> None:
    """Verify exact surface area, polynomial integration, and octant symmetry."""
    grid = build_signature_grid(18, dim=dim, oversample_theta=1.3)
    expected_area = 4.0 * math.pi if dim == 3 else 2.0 * math.pi
    assert abs(float(np.sum(grid.weights)) - expected_area) < 1e-13

    # Exact orthogonality of unit sphere vectors
    norms = np.sqrt(grid.sx**2 + grid.sy**2 + grid.sz**2)
    assert np.allclose(norms, 1.0, atol=1e-15)

    if dim == 3:
        assert grid.n_theta % 2 == 0
        assert grid.n_phi % 8 == 0
        # Exact equatorial symmetry: cos_theta[N-1-i] == -cos_theta[i]
        assert np.allclose(grid.cos_theta, -grid.cos_theta[::-1], atol=1e-15)
        # Orthonormal tangent frame (s, e_theta, e_phi)
        s_vec = np.column_stack([grid.sx, grid.sy, grid.sz])
        assert np.allclose(np.sum(s_vec * grid.e_theta, axis=1), 0.0, atol=1e-14)
        assert np.allclose(np.sum(s_vec * grid.e_phi, axis=1), 0.0, atol=1e-14)
        assert np.allclose(
            np.sum(grid.e_theta * grid.e_phi, axis=1), 0.0, atol=1e-14
        )
        assert np.allclose(np.cross(s_vec, grid.e_theta), grid.e_phi, atol=1e-14)
        # Integrate spherical polynomial s_x^2 * s_y^2 * s_z^2 = 4*pi / 105
        val = float(
            np.sum(grid.weights * (grid.sx**2) * (grid.sy**2) * (grid.sz**2))
        )
        assert abs(val - 4.0 * math.pi / 105.0) < 1e-14


def test_l1_table_compression_and_bandwidth_selector() -> None:
    """Verify 2,500x+ table compression at L=100 and strict L < 2*k*H mode."""
    grid = build_signature_grid(100, dim=3, oversample_theta=1.0)
    ctab = build_rokhlin_coefficient_table(60.0, 1.0, 100, dim=3)
    # 15 * 101 * 16 = 24,240 bytes (~24.2 KB)
    assert ctab.table_bytes == 15 * 101 * 16
    metrics = table_compression_metrics(grid, ctab)
    assert metrics["compression_ratio_classical"] > 2500.0

    # Strict turning-point mode guarantees L < 2 * k * H
    for kh in (10.0, 20.0, 40.0, 64.0):
        ell_strict = select_rokhlin_bandwidth(
            kh, tol=1e-6, dim=3, strict_below_turning_point=True
        )
        assert ell_strict < 2.0 * kh
        ct = build_rokhlin_coefficient_table(kh, 1.0, ell_strict, dim=3)
        assert ct.max_hankel_ratio < 50.0


# ---------------------------------------------------------------------------
# 2. Loopty ISL Verification (0 REFUTED across all 6 kernels & 12 schedules)
# ---------------------------------------------------------------------------


def test_all_wave14c_loopty_kernels_and_schedules_discharged() -> None:
    """Verify 0 REFUTED ISL facts and buildable schedules across all Wave-14c
    kernels."""
    oracle = IslOracle()
    kernels = (
        rokhlin_clenshaw_m2l_tiled_kernel,
        rokhlin_dense_m2l_tiled_kernel,
        rokhlin_pswf_theta_interp_kernel,
        rokhlin_pswf_theta_anterp_kernel,
        rokhlin_octant_phase_m2m_kernel,
        rokhlin_octant_phase_l2l_kernel,
    )
    for knl in kernels:
        facts = facts_for(knl.term, oracle)
        refuted = [f for f in facts if f.status == Status.REFUTED]
        assert not refuted, f"{knl.term.name} refuted facts: {refuted}"

    schedules = all_wideband_native_c_schedules()
    assert len(schedules) == 12
    for name, sched in schedules:
        assert sched.buildable == (True, ""), (name, sched.buildable)
        refuted = [f for f in sched.facts() if f.status == Status.REFUTED]
        assert not refuted, f"{name} refuted schedule facts: {refuted}"


# ---------------------------------------------------------------------------
# 3. Clenshaw vs Dense M2L Machine-Precision Parity (3D & 2D, Single & Multi-Ch)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("n_channels", [1, 2])
def test_clenshaw_vs_dense_m2l_machine_precision_parity(
    dim: int, n_channels: int
) -> None:
    """Verify rel_l2 < 1e-13 between Clenshaw-tiled M2L and dense-table baseline."""
    bw = 24
    grid = build_signature_grid(bw, dim=dim, oversample_theta=1.3)
    ctab = build_rokhlin_coefficient_table(14.0, 1.0, bw, dim=dim)
    base_plan = build_synthetic_cousin_m2l_plan(
        12, 6, dim=dim, n_cousins=(15 if dim == 3 else 7), seed=11 + dim
    )
    plan = expand_plan_for_channels(base_plan, n_channels)
    dtab = build_dense_tl_table(plan, grid, ctab)

    rng = np.random.default_rng(100 + 10 * dim + n_channels)
    shape = (12, grid.n_dir) if n_channels == 1 else (12, n_channels, grid.n_dir)
    mp = rng.standard_normal(shape) + 1j * rng.standard_normal(shape)

    out_cl_np = apply_clenshaw_m2l(plan, grid, ctab, mp, backend="numpy")
    out_dn_np = apply_dense_m2l(plan, grid, dtab, mp, backend="numpy")
    assert np.linalg.norm(out_cl_np - out_dn_np) / np.linalg.norm(out_dn_np) < 1e-14

    if native_c_available():
        out_cl_c = apply_clenshaw_m2l(plan, grid, ctab, mp, backend="loopty-c")
        out_dn_c = apply_dense_m2l(plan, grid, dtab, mp, backend="loopty-c")
        rel_c = np.linalg.norm(out_cl_c - out_dn_c) / np.linalg.norm(out_dn_c)
        rel_np = np.linalg.norm(out_cl_c - out_cl_np) / np.linalg.norm(out_cl_np)
        assert rel_c < 1e-13
        assert rel_np < 1e-13

    # Verify roofline telemetry reports 0 DRAM bytes for T_L in Clenshaw mode
    tel_cl = m2l_roofline_telemetry(plan, grid, ctab, 0.01, mode="clenshaw")
    tel_dn = m2l_roofline_telemetry(plan, grid, ctab, 0.01, mode="dense")
    assert tel_cl["tl_dram_bytes"] == 0
    assert tel_dn["tl_dram_bytes"] == dtab.table_bytes


# ---------------------------------------------------------------------------
# 4. Compact pswf0 Local Spherical Interpolation + 8x Octant Phase Butterfly
# ---------------------------------------------------------------------------


def test_pswf0_window_and_phi_fft_exact_adjoint() -> None:
    """Verify pswf0 window support/normalization and exact phi-FFT transpose."""
    t = np.array([-1.2, -0.5, 0.0, 0.5, 1.2])
    w = eval_pswf0_window(6.0, t)
    assert w[0] == 0.0 and w[4] == 0.0
    assert abs(w[2] - 1.0) < 1e-15
    assert abs(w[1] - w[3]) < 1e-15

    rng = np.random.default_rng(21)
    plan = build_phi_fft_plan(32, 64)
    x = rng.standard_normal((4, 32)) + 1j * rng.standard_normal((4, 32))
    y = rng.standard_normal((4, 64)) + 1j * rng.standard_normal((4, 64))
    ix = apply_phi_fft_interp(plan, x)
    ity = apply_phi_fft_anterp(plan, y)
    lhs = np.sum(ix * y)
    rhs = np.sum(x * ity)
    assert abs(lhs - rhs) / abs(lhs) < 1e-14


@pytest.mark.parametrize("polar_sign", [1, -1])
def test_pswf_spherical_interp_accuracy_and_adjoint(polar_sign: int) -> None:
    """Verify < 1e-7 accuracy on 3D FMM plane waves and machine-precision adjoint."""
    k_h = 20.0
    bw_c = select_rokhlin_bandwidth(k_h, tol=1e-6, dim=3)
    bw_p = select_rokhlin_bandwidth(2.0 * k_h, tol=1e-6, dim=3)
    g_c = build_signature_grid(bw_c, dim=3, oversample_theta=1.3)
    g_p = build_signature_grid(bw_p, dim=3, oversample_theta=1.3)
    tp = build_pswf_level_transfer_plan(
        g_c, g_p, k_h, 2.0, half_width=8, polar_sign=polar_sign
    )

    # Test on worst-case corner plane wave (scalar for +1, tangential for -1)
    r_vec = np.array([0.45, -0.42, 0.46])
    pw_c = np.exp(
        -1j * k_h * (g_c.sx * r_vec[0] + g_c.sy * r_vec[1] + g_c.sz * r_vec[2])
    )
    pw_p = np.exp(
        -1j * k_h * (g_p.sx * r_vec[0] + g_p.sy * r_vec[1] + g_p.sz * r_vec[2])
    )
    if polar_sign == 1:
        f_c = pw_c[None, :]
        f_p_exact = pw_p[None, :]
    else:
        j_vec = np.array([1.0 - 0.5j, -0.7 + 0.3j, 0.4 + 0.9j])
        f_c = ((g_c.e_theta @ j_vec) * pw_c)[None, :]
        f_p_exact = ((g_p.e_theta @ j_vec) * pw_p)[None, :]

    f_p_pswf = interpolate_signature(tp, f_c, backend="loopty-c")
    rel_err = np.linalg.norm(f_p_pswf - f_p_exact) / np.linalg.norm(f_p_exact)
    assert rel_err < 1e-7

    # Exact algebraic adjointness: <I x, y> == <x, I^T y>
    rng = np.random.default_rng(77 + polar_sign)
    x = rng.standard_normal((2, g_c.n_dir)) + 1j * rng.standard_normal(
        (2, g_c.n_dir)
    )
    y = rng.standard_normal((2, g_p.n_dir)) + 1j * rng.standard_normal(
        (2, g_p.n_dir)
    )
    lhs = np.sum(interpolate_signature(tp, x, backend="loopty-c") * y)
    rhs = np.sum(x * anterpolate_signature(tp, y, backend="loopty-c"))
    assert abs(lhs - rhs) / abs(lhs) < 1e-13

    # Verify octant phase butterfly compresses by 16x in 3D and matches explicit
    # phases
    pb = build_octant_phase_butterfly(g_p, k_h, 2.0)
    assert pb.naive_bytes == 16 * pb.compressed_bytes

    ch_slots = np.arange(8, dtype=np.int32).reshape(1, 8)
    ch_mask = np.ones((1, 8), dtype=np.float64)
    ch_sigs = rng.standard_normal((8, g_c.n_dir)) + 1j * rng.standard_normal(
        (8, g_c.n_dir)
    )
    par_c = apply_pswf_octant_m2m(tp, ch_sigs, ch_slots, ch_mask, backend="loopty-c")
    par_np = apply_pswf_octant_m2m(tp, ch_sigs, ch_slots, ch_mask, backend="numpy")
    assert np.linalg.norm(par_c - par_np) / np.linalg.norm(par_np) < 1e-13

    par_loc = rng.standard_normal((1, g_p.n_dir)) + 1j * rng.standard_normal(
        (1, g_p.n_dir)
    )
    ch_c = apply_pswf_octant_l2l(
        tp,
        par_loc,
        np.zeros(8, dtype=np.int32),
        np.arange(8, dtype=np.int32),
        backend="loopty-c",
    )
    ch_np = apply_pswf_octant_l2l(
        tp,
        par_loc,
        np.zeros(8, dtype=np.int32),
        np.arange(8, dtype=np.int32),
        backend="numpy",
    )
    assert np.linalg.norm(ch_c - ch_np) / np.linalg.norm(ch_np) < 1e-13


def test_dense_sht_baseline_accuracy() -> None:
    """Verify O(L^3) dense SHT baseline agrees with exact plane waves."""
    k_h = 12.0
    g_c = build_signature_grid(28, dim=3, oversample_theta=1.2)
    g_p = build_signature_grid(52, dim=3, oversample_theta=1.2)
    sht = build_dense_sht_plan(g_c, g_p)
    r_vec = np.array([0.4, -0.3, 0.45])
    f_c = np.exp(
        -1j * k_h * (g_c.sx * r_vec[0] + g_c.sy * r_vec[1] + g_c.sz * r_vec[2])
    )[None, :]
    f_p_exact = np.exp(
        -1j * k_h * (g_p.sx * r_vec[0] + g_p.sy * r_vec[1] + g_p.sz * r_vec[2])
    )[None, :]
    f_p = apply_dense_sht_interp(sht, f_c)
    assert np.linalg.norm(f_p - f_p_exact) / np.linalg.norm(f_p_exact) < 1e-8


# ---------------------------------------------------------------------------
# 5. Symbolic Characteristic-Variety Polarization Compression
# ---------------------------------------------------------------------------


def test_symbolic_polarization_lifts_single_pair_exactness() -> None:
    """Verify Helmholtz+grad, double-layer, 2nd deriv, Maxwell, and Navier lifts."""
    rng = np.random.default_rng(314)
    c_s = np.zeros(3)
    c_t = np.array([2.0, 1.0, 0.0])
    d_hat = (c_t - c_s) / np.linalg.norm(c_t - c_s)
    src = c_s + rng.uniform(-0.35, 0.35, (6, 3))
    tgt = c_t + rng.uniform(-0.35, 0.35, (5, 3))
    q = rng.standard_normal(6) + 1j * rng.standard_normal(6)
    f_vec = rng.standard_normal((6, 3)) + 1j * rng.standard_normal((6, 3))
    normals = rng.standard_normal((6, 3))
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)

    k = 16.0
    bw = 44
    grid = build_signature_grid(bw, dim=3, oversample_theta=1.3)
    ctab = build_rokhlin_coefficient_table(k, 1.0, bw, dim=3)
    # Offset (2, 1, 0) -> r^2 = 5 -> unique radius index 1
    mu = grid.sx * d_hat[0] + grid.sy * d_hat[1] + grid.sz * d_hat[2]
    tr, ti = evaluate_tl_clenshaw_numpy(
        mu, ctab.c_rev_re[1], ctab.c_rev_im[1], ctab.a_rev, ctab.d_rev
    )
    tl_w = grid.weights * (tr + 1j * ti)

    # 1) Helmholtz + gradient (4 outputs from 1 signature -> 4x reduction)
    sp_hg = compile_helmholtz_spec(k, dim=3, include_gradient=True)
    assert sp_hg.total_signature_channels == 1
    assert sp_hg.bandwidth_reduction_factor == 4.0
    mp_hg = p2m_symbolic_box(sp_hg, 0, grid, src, q, c_s)
    out_hg = l2p_symbolic_box(sp_hg, 0, grid, tgt, tl_w[None, :] * mp_hg, c_t)
    ref_hg = direct_helmholtz_potential(tgt, src, q, k, include_gradient=True)
    assert np.linalg.norm(out_hg - ref_hg) / np.linalg.norm(ref_hg) < 1e-10

    # 2) Helmholtz double-layer potential + gradient (0 extra signatures!)
    mp_dl = p2m_symbolic_box(sp_hg, 0, grid, src, q, c_s, dipole_normals=normals)
    out_dl = l2p_symbolic_box(sp_hg, 0, grid, tgt, tl_w[None, :] * mp_dl, c_t)
    ref_dl = direct_helmholtz_potential(
        tgt, src, q, k, include_gradient=True, dipole_normals=normals
    )
    assert np.linalg.norm(out_dl - ref_dl) / np.linalg.norm(ref_dl) < 1e-9

    # 3) Arbitrary 2nd-order mixed target derivatives (d^2/dx^2, d^2/dxdy, d^2/dy dz)
    derivs = ((2, 0, 0), (1, 1, 0), (0, 1, 1))
    sp_d2 = compile_helmholtz_spec(k, dim=3, target_derivs=derivs)
    assert sp_d2.total_signature_channels == 1
    mp_d2 = p2m_symbolic_box(sp_d2, 0, grid, src, q, c_s)
    out_d2 = l2p_symbolic_box(sp_d2, 0, grid, tgt, tl_w[None, :] * mp_d2, c_t)
    for j, alpha in enumerate(derivs):
        ref_a = direct_helmholtz_second_deriv(tgt, src, q, k, alpha)
        assert np.linalg.norm(out_d2[:, j] - ref_a) / np.linalg.norm(ref_a) < 1e-9

    # 4) 3D Maxwell (E, H from 2 tangential signatures -> 3x compression)
    sp_mx = compile_maxwell_spec(k, omega_mu=2.5, include_magnetic=True)
    assert sp_mx.total_signature_channels == 2
    assert sp_mx.bandwidth_reduction_factor == 3.0
    mp_mx = p2m_symbolic_box(sp_mx, 0, grid, src, f_vec, c_s)
    out_mx = l2p_symbolic_box(sp_mx, 0, grid, tgt, tl_w[None, :] * mp_mx, c_t)
    ref_mx = direct_maxwell_fields(
        tgt, src, f_vec, k, omega_mu=2.5, include_magnetic=True
    )
    assert (
        np.linalg.norm(out_mx[:, :3] - ref_mx[:, :3]) / np.linalg.norm(ref_mx[:, :3])
        < 1e-10
    )
    assert (
        np.linalg.norm(out_mx[:, 3:] - ref_mx[:, 3:]) / np.linalg.norm(ref_mx[:, 3:])
        < 1e-10
    )

    # 5) 3D Navier Elastodynamics (u + 6-comp stress from 1 P + 2 S -> 3x
    # compression)
    sp_nv = compile_navier_elastodynamics_spec(
        omega=16.0, lam=2.0, mu=1.0, rho=1.0, include_stress=True
    )
    assert sp_nv.total_signature_channels == 3
    assert sp_nv.bandwidth_reduction_factor == 3.0
    out_nv = np.zeros((tgt.shape[0], 9), dtype=np.complex128)
    for b_idx, (br, b_ord) in enumerate(zip(sp_nv.branches, (24, 44), strict=True)):
        gb = build_signature_grid(b_ord, dim=3, oversample_theta=1.3)
        ctb = build_rokhlin_coefficient_table(br.wavenumber, 1.0, b_ord, dim=3)
        mub = gb.sx * d_hat[0] + gb.sy * d_hat[1] + gb.sz * d_hat[2]
        trb, tib = evaluate_tl_clenshaw_numpy(
            mub, ctb.c_rev_re[1], ctb.c_rev_im[1], ctb.a_rev, ctb.d_rev
        )
        tl_wb = gb.weights * (trb + 1j * tib)
        mp_b = p2m_symbolic_box(sp_nv, b_idx, gb, src, f_vec, c_s)
        out_nv += l2p_symbolic_box(sp_nv, b_idx, gb, tgt, tl_wb[None, :] * mp_b, c_t)
    ref_nv = direct_navier_elastodynamics(
        tgt, src, f_vec, omega=16.0, lam=2.0, mu=1.0, rho=1.0, include_stress=True
    )
    assert (
        np.linalg.norm(out_nv[:, :3] - ref_nv[:, :3]) / np.linalg.norm(ref_nv[:, :3])
        < 1e-8
    )
    assert (
        np.linalg.norm(out_nv[:, 3:] - ref_nv[:, 3:]) / np.linalg.norm(ref_nv[:, 3:])
        < 1e-8
    )


# ---------------------------------------------------------------------------
# 6. Exact Closed-Form j_n(kH/2) T2S / S2T Crossover Bridge & End-to-End FMM
# ---------------------------------------------------------------------------


def test_t2s_s2t_spherical_bessel_bridge_accuracy() -> None:
    """Verify closed-form j_n(kH/2) T2S and S2T projections on a box."""
    k = 2.5
    h = 1.0
    order = 10
    grid = build_signature_grid(18, dim=3, oversample_theta=1.3)
    bridge = build_t2s_s2t_bridge(k, h, order, grid)

    rng = np.random.default_rng(55)
    pts = rng.uniform(-0.45 * h, 0.45 * h, (8, 3))
    q = rng.standard_normal(8) + 1j * rng.standard_normal(8)

    # T2S: Legendre multipole -> S^2 signature must match direct P2M
    from volumential.fmm.directional_fmm.envelope_basis import (
        eval_isotropic_pde_basis,
    )

    v_src = eval_isotropic_pde_basis(bridge.basis, pts / h)
    mp_leg = v_src.T @ q
    sig_t2s = bridge.t2s_mat @ mp_leg
    pw_exact = np.exp(
        -1j * k * (pts @ np.column_stack([grid.sx, grid.sy, grid.sz]).T)
    )
    sig_exact = q @ pw_exact
    assert np.linalg.norm(sig_t2s - sig_exact) / np.linalg.norm(sig_exact) < 1e-8

    # S2T: Weighted local signature -> Legendre local expansion must match direct L2P
    loc_w = grid.weights * (
        rng.standard_normal(grid.n_dir) + 1j * rng.standard_normal(grid.n_dir)
    )
    b_loc = bridge.s2t_mat @ loc_w
    v_loc = eval_isotropic_pde_basis(bridge.basis, pts / h)
    phi_s2t = v_loc @ b_loc
    pref = (1j * k) / ((4.0 * math.pi) ** 2)
    phi_exact = pref * (
        np.exp(+1j * k * (pts @ np.column_stack([grid.sx, grid.sy, grid.sz]).T))
        @ loc_w
    )
    assert np.linalg.norm(phi_s2t - phi_exact) / np.linalg.norm(phi_exact) < 1e-7


@pytest.mark.parametrize("wavelengths", [8.0, 16.0])
def test_end_to_end_3d_helmholtz_wideband_accuracy(wavelengths: float) -> None:
    """Verify end-to-end 3D Helmholtz Clenshaw-Rokhlin FMM at D = 8*lambda and
    16*lambda."""
    rng = np.random.default_rng(int(10 * wavelengths))
    n_pts = 320
    pts = rng.uniform(-0.48, 0.48, (n_pts, 3))
    q = rng.standard_normal(n_pts) + 1j * rng.standard_normal(n_pts)
    k = 2.0 * math.pi * wavelengths
    n_levels = 3 if wavelengths <= 8.0 else 4

    eng = WidebandFMMEngine(
        WidebandFMMConfig(
            dim=3,
            wavenumber=k,
            n_levels=n_levels,
            domain_size=1.0,
            tol=1e-6,
            kh_switch=4.0,
            m2l_mode="clenshaw",
            backend="loopty-c",
        ),
        pts,
    )
    res = eng.evaluate(q)
    ref = eng.evaluate_direct_reference(q)
    rel_l2 = np.linalg.norm(res.potential - ref) / np.linalg.norm(ref)
    assert rel_l2 < 1e-5

    # Verify Clenshaw vs Dense mode parity end-to-end on the 8*lambda case
    if wavelengths <= 8.0:
        eng_dn = WidebandFMMEngine(
            WidebandFMMConfig(
                dim=3,
                wavenumber=k,
                n_levels=n_levels,
                domain_size=1.0,
                tol=1e-6,
                kh_switch=4.0,
                m2l_mode="dense",
                backend="loopty-c",
            ),
            pts,
        )
        res_dn = eng_dn.evaluate(q)
        rel_par = np.linalg.norm(res.potential - res_dn.potential) / np.linalg.norm(
            res_dn.potential
        )
        assert rel_par < 5e-13


def test_end_to_end_two_regime_subwavelength_crossover() -> None:
    """Verify sub-wavelength Legendre <-> super-wavelength Clenshaw bridge."""
    rng = np.random.default_rng(2026)
    pts = rng.uniform(-0.48, 0.48, (256, 3))
    q = rng.standard_normal(256) + 1j * rng.standard_normal(256)
    k = (
        2.0 * math.pi * 4.0
    )  # D = 4*lambda -> L=2 (kH=6.3), L=3 (kH=3.1), L=4 (kH=1.6)

    eng = WidebandFMMEngine(
        WidebandFMMConfig(
            dim=3,
            wavenumber=k,
            n_levels=4,
            domain_size=1.0,
            tol=1e-6,
            kh_switch=3.0,
            subwavelength_order=6,
        ),
        pts,
    )
    regimes = {s["regime"] for s in eng.level_stats}
    assert "rokhlin_clenshaw" in regimes
    assert "subwavelength_legendre" in regimes

    res = eng.evaluate(q)
    ref = eng.evaluate_direct_reference(q)
    rel_l2 = np.linalg.norm(res.potential - ref) / np.linalg.norm(ref)
    assert rel_l2 < 5e-5


def test_end_to_end_3d_helmholtz_grad_maxwell_and_navier() -> None:
    """Verify end-to-end 3D Helmholtz+grad, Maxwell (E, H), and Navier (u, sigma)."""
    rng = np.random.default_rng(909)
    pts = rng.uniform(-0.48, 0.48, (200, 3))
    q = rng.standard_normal(200) + 1j * rng.standard_normal(200)
    qv = rng.standard_normal((200, 3)) + 1j * rng.standard_normal((200, 3))
    k = 2.0 * math.pi * 8.0

    # 1) Helmholtz + Gradient
    eng_g = WidebandFMMEngine(
        WidebandFMMConfig(
            dim=3,
            pde_spec=compile_helmholtz_spec(k, dim=3, include_gradient=True),
            n_levels=3,
            domain_size=1.0,
            tol=1e-6,
            kh_switch=4.0,
        ),
        pts,
    )
    res_g = eng_g.evaluate(q)
    ref_g = eng_g.evaluate_direct_reference(q)
    assert (
        np.linalg.norm(res_g.potential[:, 0] - ref_g[:, 0])
        / np.linalg.norm(ref_g[:, 0])
        < 1e-5
    )
    assert (
        np.linalg.norm(res_g.potential[:, 1:] - ref_g[:, 1:])
        / np.linalg.norm(ref_g[:, 1:])
        < 1e-5
    )

    # 2) 3D Maxwell (E, H from 2 tangential signatures)
    eng_m = WidebandFMMEngine(
        WidebandFMMConfig(
            dim=3,
            pde_spec=compile_maxwell_spec(k, include_magnetic=True),
            n_levels=3,
            domain_size=1.0,
            tol=1e-6,
            kh_switch=4.0,
        ),
        pts,
    )
    res_m = eng_m.evaluate(qv)
    ref_m = eng_m.evaluate_direct_reference(qv)
    assert (
        np.linalg.norm(res_m.potential[:, :3] - ref_m[:, :3])
        / np.linalg.norm(ref_m[:, :3])
        < 1e-5
    )
    assert (
        np.linalg.norm(res_m.potential[:, 3:] - ref_m[:, 3:])
        / np.linalg.norm(ref_m[:, 3:])
        < 1e-5
    )

    # 3) 3D Navier Elastodynamics (u, sigma from 1 P + 2 S signatures;
    # omega = 2*pi*12 ensures both P-wave k_p*H >= 4.7 and S-wave k_s*H >= 9.4)
    k_nav = 2.0 * math.pi * 12.0
    eng_n = WidebandFMMEngine(
        WidebandFMMConfig(
            dim=3,
            pde_spec=compile_navier_elastodynamics_spec(
                omega=k_nav, lam=2.0, mu=1.0, rho=1.0, include_stress=True
            ),
            n_levels=3,
            domain_size=1.0,
            tol=1e-6,
            kh_switch=4.0,
        ),
        pts,
    )
    res_n = eng_n.evaluate(qv)
    ref_n = eng_n.evaluate_direct_reference(qv)
    assert (
        np.linalg.norm(res_n.potential[:, :3] - ref_n[:, :3])
        / np.linalg.norm(ref_n[:, :3])
        < 5e-5
    )
    assert (
        np.linalg.norm(res_n.potential[:, 3:] - ref_n[:, 3:])
        / np.linalg.norm(ref_n[:, 3:])
        < 5e-5
    )


def test_end_to_end_2d_helmholtz_wideband_and_crossover() -> None:
    """Verify 2D Helmholtz 7-radius Chebyshev Clenshaw FMM and two-regime bridge."""
    rng = np.random.default_rng(2027)
    pts = rng.uniform(-0.48, 0.48, (300, 2))
    q = rng.standard_normal(300) + 1j * rng.standard_normal(300)

    # Pure high-frequency 2D (D = 16*lambda)
    k16 = 2.0 * math.pi * 16.0
    eng_hf = WidebandFMMEngine(
        WidebandFMMConfig(
            dim=2,
            wavenumber=k16,
            n_levels=4,
            domain_size=1.0,
            tol=1e-6,
            kh_switch=4.0,
        ),
        pts,
    )
    res_hf = eng_hf.evaluate(q)
    ref_hf = eng_hf.evaluate_direct_reference(q)
    assert np.linalg.norm(res_hf.potential - ref_hf) / np.linalg.norm(ref_hf) < 1e-5

    # Two-regime 2D crossover (D = 4*lambda)
    k4 = 2.0 * math.pi * 4.0
    eng_2r = WidebandFMMEngine(
        WidebandFMMConfig(
            dim=2,
            wavenumber=k4,
            n_levels=4,
            domain_size=1.0,
            tol=1e-6,
            kh_switch=3.0,
            subwavelength_order=6,
        ),
        pts,
    )
    res_2r = eng_2r.evaluate(q)
    ref_2r = eng_2r.evaluate_direct_reference(q)
    assert np.linalg.norm(res_2r.potential - ref_2r) / np.linalg.norm(ref_2r) < 5e-5
