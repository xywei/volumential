# SPDX-License-Identifier: MIT
"""Wave-14b tests: Parabolic Directional Cone FMM with Shifted-PDE Envelopes.

Verifies:
1. Exact shifted-PDE orthonormal Legendre nullspace residual (``< 1e-13``),
   condition number (``kappa(Q) = 1.0``), exact mode counts (``2*p + 1`` in 2D,
   ``(p + 1)^2`` in 3D), and axis-reflected source duals.
2. Compression ablation proving shifted-PDE Legendre envelopes beat
   uncompressed tensor Chebyshev at matched DOF in 2D and 3D parabolic wedges.
3. Exact partition of unity of level-dependent parabolic directional +
   isotropic interaction lists across multi-level 2D and 3D trees, plus exact
   ``C_4`` (2D) / chiral octahedral ``O`` (3D) cone equivariance.
4. Loopty ISL obligation discharge (``0 REFUTED``, ``buildable == (True, '')``)
   across all Wave-14b Native-C AVX-512 kernels and schedules, and machine-
   precision parity between ``backend="loopty-c"`` and ``backend="numpy"``.
5. End-to-end accuracy against direct reference for:
   - 2D high-frequency Helmholtz (``D = 8*lambda, 16*lambda, 32*lambda, 64*lambda``),
   - 3D high-frequency Helmholtz (``D = 6*lambda, 12*lambda, 20*lambda``),
   - 2D and 3D large-``kappa`` Yukawa boundary-layer regime
     (``kappa * H = 10, 20, 40``),
   - two-regime ``Iso2Dir`` / ``Dir2Iso`` crossover and SVD-compressed M2L.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, decided_facts

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.directional_fmm import (
    ParabolicDirectionalFMMConfig,
    ParabolicDirectionalFMMEngine,
    all_directional_native_c_schedules,
    assign_vectors_to_cones,
    build_cone_level_spec,
    build_isotropic_pde_basis,
    build_parabolic_cone_tree,
    build_shifted_pde_basis,
    compare_envelope_vs_chebyshev,
    dir_gather_matvec_complex_kernel,
    dir_gather_matvec_real_kernel,
    dir_m2l_csr_complex_kernel,
    dir_m2l_csr_real_kernel,
    dir_m2l_svd_csr_complex_kernel,
    dir_m2l_svd_csr_real_kernel,
    direct_reference_potential,
    shifted_pde_operator_matrix,
)


# ---------------------------------------------------------------------------
# 1. Orthonormal Shifted-PDE Legendre Envelope Basis
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("order", [3, 5, 7])
@pytest.mark.parametrize("alpha", [1j * 4.0, 1j * 12.0, -10.0, -30.0])
def test_shifted_pde_basis_exactness_and_orthonormality(
    dim: int,
    order: int,
    alpha: complex | float,
) -> None:
    """Verify exact mode count, kappa(Q) == 1.0, and ||L Q|| / ||L|| < 1e-13."""
    basis = build_shifted_pde_basis(dim, order, alpha)
    expected_modes = (2 * order + 1) if dim == 2 else (order + 1) ** 2
    assert basis.n_modes == expected_modes
    assert basis.Q_loc.shape[1] == expected_modes
    assert basis.Q_src.shape == basis.Q_loc.shape

    # Orthonormality kappa(Q) == 1.0
    assert abs(basis.condition_number - 1.0) < 1e-12
    gram_loc = basis.Q_loc.conj().T @ basis.Q_loc
    gram_src = basis.Q_src.conj().T @ basis.Q_src
    eye = np.eye(expected_modes)
    assert np.linalg.norm(gram_loc - eye) < 1e-12
    assert np.linalg.norm(gram_src - eye) < 1e-12

    # Explicit operator nullspace residual check for +alpha (loc) and -alpha (src)
    l_loc = shifted_pde_operator_matrix(dim, order, alpha)
    l_src = shifted_pde_operator_matrix(dim, order, -alpha)
    res_loc = np.linalg.norm(l_loc @ basis.Q_loc) / np.linalg.norm(l_loc)
    res_src = np.linalg.norm(l_src @ basis.Q_src) / np.linalg.norm(l_src)
    assert basis.residual < 1e-13
    assert res_loc < 1e-13
    assert res_src < 1e-13


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("react", [0.0, 4.0, -9.0])
def test_isotropic_pde_basis_exactness(dim: int, react: float) -> None:
    """Verify isotropic low-frequency PDE-conforming Legendre basis."""
    order = 5
    iso = build_isotropic_pde_basis(dim, order, react)
    expected_modes = (2 * order + 1) if dim == 2 else (order + 1) ** 2
    assert iso.n_modes == expected_modes
    assert abs(iso.condition_number - 1.0) < 1e-12
    assert iso.residual < 1e-13
    assert iso.Q.dtype == np.float64


@pytest.mark.parametrize("kernel_type", ["helmholtz", "yukawa"])
def test_compression_ablation_beats_uncompressed_chebyshev(
    kernel_type: str,
) -> None:
    """Prove shifted-PDE Legendre beats uncompressed tensor Chebyshev per DOF."""
    # 2D parabolic wedge (p=6 -> 13 DOF vs 16 DOF uncompressed Chebyshev)
    res_2d = compare_envelope_vs_chebyshev(
        dim=2,
        order=6,
        kernel_type=kernel_type,  # type: ignore[arg-type]
        wavenumber=8.0,
        c_par=1.5,
    )
    assert res_2d["pde_modes"] == 13
    assert res_2d["cheb_same_order_modes"] == 49
    assert float(res_2d["pde_residual"]) < 1e-13
    assert float(res_2d["err_shifted_pde"]) < 1e-8
    assert float(res_2d["accuracy_gain_at_matched_dof"]) > 1000.0

    # 3D parabolic wedge: p=7 -> 64 DOF vs 64 DOF Cheb (512 same-order)
    res_3d = compare_envelope_vs_chebyshev(
        dim=3,
        order=7,
        kernel_type=kernel_type,  # type: ignore[arg-type]
        wavenumber=8.0,
        c_par=1.5,
    )
    assert res_3d["pde_modes"] == 64
    assert res_3d["cheb_same_order_modes"] == 512
    assert float(res_3d["dof_compression_ratio"]) == pytest.approx(8.0)
    assert float(res_3d["pde_residual"]) < 1e-13
    assert float(res_3d["err_shifted_pde"]) < 1e-5
    assert float(res_3d["accuracy_gain_at_matched_dof"]) > 50.0


# ---------------------------------------------------------------------------
# 2. Parabolic Cone Hierarchy & Exact Partition of Unity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "dim,ell_hf", [(2, 0), (2, 1), (2, 2), (3, 0), (3, 1), (3, 2)]
)
def test_cone_level_spec_equivariance_and_nesting(dim: int, ell_hf: int) -> None:
    """Verify exact cone counts, SO(d) frames, C_4/O equivariance, and nesting."""
    spec = build_cone_level_spec(dim, ell_hf)
    expected_n = (4 * (1 << ell_hf)) if dim == 2 else (6 * (4**ell_hf))
    assert spec.n_cones == expected_n

    # Verify every frame is right-handed orthonormal with last column == axis
    for c in range(spec.n_cones):
        r_mat = spec.frames[c]
        assert np.linalg.norm(r_mat.T @ r_mat - np.eye(dim)) < 1e-14
        assert np.linalg.det(r_mat) == pytest.approx(1.0, abs=1e-14)
        assert np.linalg.norm(r_mat[:, -1] - spec.axes[c]) < 1e-14
        # Exact equivariance under g_c in C_4 / O
        c0 = spec.canon_cone_ids[int(spec.cone_to_canon_idx[c])]
        g_c = spec.cone_rotations[c]
        assert np.linalg.norm(g_c @ spec.axes[c0] - spec.axes[c]) < 1e-14
        assert np.linalg.norm(g_c @ spec.frames[c0] - r_mat) < 1e-14

    # Cone center vectors must map back to their own cone ID
    assigned = assign_vectors_to_cones(spec, spec.axes)
    assert np.array_equal(assigned, np.arange(spec.n_cones, dtype=np.int32))

    # Hierarchical nesting: every finer cone axis lies in its coarse parent cone
    if ell_hf > 0:
        assert spec.coarsen_map is not None
        coarse = build_cone_level_spec(dim, ell_hf - 1)
        coarse_assigned = assign_vectors_to_cones(coarse, spec.axes)
        assert np.array_equal(coarse_assigned, spec.coarsen_map)


@pytest.mark.parametrize(
    "dim,n_levels,wavenumber,kh_switch,c_par,expect_iso,expect_dir",
    [
        # 2D pure directional (all levels HF)
        (2, 4, 2.0 * math.pi * 16, math.pi, 0.35, False, True),
        # 2D two-regime crossover (levels 0..3 HF, level 4 isotropic)
        (2, 4, 2.0 * math.pi * 6, math.pi, 0.35, True, True),
        # 2D pure low-frequency isotropic
        (2, 3, 1.0, math.pi, 0.35, True, False),
        # 3D pure directional (all levels HF)
        (3, 3, 2.0 * math.pi * 8, math.pi, 0.4, False, True),
        # 3D two-regime crossover (levels 0..2 HF, level 3 isotropic)
        (3, 3, 2.0 * math.pi * 3, math.pi, 0.4, True, True),
    ],
)
def test_exact_partition_of_unity(
    dim: int,
    n_levels: int,
    wavenumber: float,
    kh_switch: float,
    c_par: float,
    expect_iso: bool,
    expect_dir: bool,
) -> None:
    """Every leaf pair must be covered once across List-1 + iso + dir List-2."""
    tree = build_parabolic_cone_tree(
        dim,
        n_levels,
        domain_size=1.0,
        wavenumber=wavenumber,
        kh_switch=kh_switch,
        c_par=c_par,
    )
    ok, stats = tree.verify_partition_of_unity()
    assert ok, stats
    assert stats["min_coverage"] == 1
    assert stats["max_coverage"] == 1
    if expect_iso:
        assert stats["iso_list2_leaf_pairs"] > 0
    if expect_dir:
        assert stats["dir_parabolic_leaf_pairs"] > 0


# ---------------------------------------------------------------------------
# 3. Loopty ISL Gate (0 REFUTED) & Native-C / NumPy Parity
# ---------------------------------------------------------------------------


def test_loopty_isl_zero_refuted_gate() -> None:
    """Assert 0 REFUTED ISL facts and buildable==True on all Wave-14b kernels."""
    oracle = IslOracle()
    kernels = (
        dir_m2l_csr_real_kernel,
        dir_m2l_csr_complex_kernel,
        dir_m2l_svd_csr_real_kernel,
        dir_m2l_svd_csr_complex_kernel,
        dir_gather_matvec_real_kernel,
        dir_gather_matvec_complex_kernel,
    )
    for knl in kernels:
        term_facts = decided_facts(knl.term)
        assert term_facts, knl.term.name
        for fact in term_facts:
            assert fact.status is not Status.REFUTED, (knl.term.name, fact)
            if fact.status is Status.ASSUMED:
                verdict = oracle.decide(fact.term)
                assert verdict.ok, (knl.term.name, fact, verdict)

    schedules = all_directional_native_c_schedules()
    assert len(schedules) == 12
    for name, sched in schedules:
        assert sched.buildable == (True, ""), (name, sched.buildable)
        sfacts = sched.facts()
        assert sfacts, name
        for fact in sfacts:
            assert fact.status is not Status.REFUTED, (name, fact)


@pytest.mark.skipif(
    not native_c_available(), reason="No working C99 compiler for loopty-c"
)
@pytest.mark.parametrize(
    "kernel_type,svd_tol,kh_switch",
    [
        ("helmholtz", None, math.pi),
        ("helmholtz", 1e-8, math.pi),
        ("helmholtz", None, 2.5 * math.pi),  # exercises Iso2Dir / Dir2Iso
        ("yukawa", None, 4.0),
        ("yukawa", 1e-8, 4.0),
    ],
)
def test_native_c_vs_numpy_parity(
    kernel_type: str,
    svd_tol: float | None,
    kh_switch: float,
) -> None:
    """Verify machine-precision parity between loopty-c and numpy backends."""
    rng = np.random.default_rng(101)
    k_val = 2.0 * math.pi * 8 if kernel_type == "helmholtz" else 40.0
    pts = rng.uniform(-0.48, 0.48, size=(120, 2))
    q = (
        rng.normal(size=120) + 1j * rng.normal(size=120)
        if kernel_type == "helmholtz"
        else rng.normal(size=120)
    )
    cfg_c = ParabolicDirectionalFMMConfig(
        dim=2,
        kernel_type=kernel_type,  # type: ignore[arg-type]
        wavenumber=k_val,
        n_levels=4,
        domain_size=1.0,
        order=6,
        kh_switch=kh_switch,
        c_par=0.45,
        m2l_svd_tol=svd_tol,
        backend="loopty-c",
    )
    cfg_np = ParabolicDirectionalFMMConfig(
        dim=2,
        kernel_type=kernel_type,  # type: ignore[arg-type]
        wavenumber=k_val,
        n_levels=4,
        domain_size=1.0,
        order=6,
        kh_switch=kh_switch,
        c_par=0.45,
        m2l_svd_tol=svd_tol,
        backend="numpy",
    )
    u_c = ParabolicDirectionalFMMEngine(cfg_c).evaluate(pts, q)
    u_np = ParabolicDirectionalFMMEngine(cfg_np).evaluate(pts, q)
    rel_diff = np.linalg.norm(u_c - u_np) / np.linalg.norm(u_np)
    assert rel_diff < 1e-13


# ---------------------------------------------------------------------------
# 4. End-to-End High-Frequency Helmholtz & Large-kappa Yukawa Accuracy
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "n_wavelengths,n_levels,order,c_par,shift,tol",
    [
        (8, 4, 8, 0.50, 1, 2e-5),
        (16, 5, 8, 0.50, 1, 2e-5),
        (32, 6, 8, 0.50, 1, 2e-5),
        (64, 7, 8, 0.50, 1, 2e-5),
    ],
)
def test_helmholtz_2d_high_frequency_accuracy(
    n_wavelengths: int,
    n_levels: int,
    order: int,
    c_par: float,
    shift: int,
    tol: float,
) -> None:
    """Verify 2D Helmholtz D=8*lam..64*lam against direct reference."""
    rng = np.random.default_rng(200 + n_wavelengths)
    k_val = 2.0 * math.pi * n_wavelengths
    backend = "loopty-c" if native_c_available() else "numpy"
    cfg = ParabolicDirectionalFMMConfig(
        dim=2,
        kernel_type="helmholtz",
        wavenumber=k_val,
        n_levels=n_levels,
        domain_size=1.0,
        order=order,
        kh_switch=math.pi,
        c_par=c_par,
        cone_refinement_shift=shift,
        backend=backend,
    )
    eng = ParabolicDirectionalFMMEngine(cfg)
    n_src = 320
    n_tgt = 160
    src = rng.uniform(-0.48, 0.48, size=(n_src, 2))
    tgt = rng.uniform(-0.48, 0.48, size=(n_tgt, 2))
    q = rng.normal(size=n_src) + 1j * rng.normal(size=n_src)

    u_fmm = eng.evaluate(src, q, targets=tgt)
    u_ref = direct_reference_potential(
        src, q, targets=tgt, kernel_type="helmholtz", wavenumber=k_val
    )
    rel_l2 = float(np.linalg.norm(u_fmm - u_ref) / np.linalg.norm(u_ref))
    assert rel_l2 < tol, f"2D D={n_wavelengths}*lam rel_L2={rel_l2:.2e}"


def test_helmholtz_2d_high_accuracy_crossover() -> None:
    """Verify < 1e-6 rel L2 on 2D Helmholtz with Iso2Dir/Dir2Iso crossover."""
    rng = np.random.default_rng(77)
    k_val = 2.0 * math.pi * 12
    backend = "loopty-c" if native_c_available() else "numpy"
    cfg = ParabolicDirectionalFMMConfig(
        dim=2,
        kernel_type="helmholtz",
        wavenumber=k_val,
        n_levels=5,  # H_5 = 12/32 = 0.375 lam -> kH_5 = 2.36 < pi => isotropic leaf!
        domain_size=1.0,
        order=10,
        order_iso=12,
        kh_switch=math.pi,
        c_par=0.50,
        cone_refinement_shift=1,
        backend=backend,
    )
    eng = ParabolicDirectionalFMMEngine(cfg)
    assert 0 <= eng.tree.switch_level < eng.tree.n_levels
    pts = rng.uniform(-0.48, 0.48, size=(300, 2))
    q = rng.normal(size=300) + 1j * rng.normal(size=300)
    u_fmm = eng.evaluate(pts, q)
    u_ref = direct_reference_potential(
        pts, q, kernel_type="helmholtz", wavenumber=k_val
    )
    rel_l2 = float(np.linalg.norm(u_fmm - u_ref) / np.linalg.norm(u_ref))
    assert rel_l2 < 1e-6, f"2D crossover rel_L2={rel_l2:.2e}"


@pytest.mark.parametrize(
    "n_wavelengths,n_levels,order,c_par,shift,tol",
    [
        (6, 3, 8, 0.65, 1, 1e-4),
        (12, 4, 8, 0.65, 1, 1e-4),
        (20, 4, 8, 0.65, 1, 1e-4),
    ],
)
def test_helmholtz_3d_high_frequency_accuracy(
    n_wavelengths: int,
    n_levels: int,
    order: int,
    c_par: float,
    shift: int,
    tol: float,
) -> None:
    """Verify 3D Helmholtz D=6*lam, 12*lam, 20*lam against direct reference."""
    rng = np.random.default_rng(300 + n_wavelengths)
    k_val = 2.0 * math.pi * n_wavelengths
    backend = "loopty-c" if native_c_available() else "numpy"
    cfg = ParabolicDirectionalFMMConfig(
        dim=3,
        kernel_type="helmholtz",
        wavenumber=k_val,
        n_levels=n_levels,
        domain_size=1.0,
        order=order,
        kh_switch=math.pi,
        c_par=c_par,
        cone_refinement_shift=shift,
        backend=backend,
    )
    eng = ParabolicDirectionalFMMEngine(cfg)
    n_src = 250
    n_tgt = 120
    src = rng.uniform(-0.48, 0.48, size=(n_src, 3))
    tgt = rng.uniform(-0.48, 0.48, size=(n_tgt, 3))
    q = rng.normal(size=n_src) + 1j * rng.normal(size=n_src)

    u_fmm = eng.evaluate(src, q, targets=tgt)
    u_ref = direct_reference_potential(
        src, q, targets=tgt, kernel_type="helmholtz", wavenumber=k_val
    )
    rel_l2 = float(np.linalg.norm(u_fmm - u_ref) / np.linalg.norm(u_ref))
    assert rel_l2 < tol, f"3D D={n_wavelengths}*lam rel_L2={rel_l2:.2e}"


@pytest.mark.parametrize("dim,n_levels", [(2, 3), (3, 2)])
@pytest.mark.parametrize("kappa_h_leaf", [10.0, 20.0, 40.0])
def test_yukawa_large_kappa_boundary_layer(
    dim: int,
    n_levels: int,
    kappa_h_leaf: float,
) -> None:
    """Verify large-kappa Yukawa boundary-layer accuracy (kappa*H = 10, 20, 40)."""
    rng = np.random.default_rng(400 + dim * 100 + int(kappa_h_leaf))
    h_leaf = 1.0 / (1 << n_levels)
    kappa = kappa_h_leaf / h_leaf
    backend = "loopty-c" if native_c_available() else "numpy"
    cfg = ParabolicDirectionalFMMConfig(
        dim=dim,
        kernel_type="yukawa",
        wavenumber=kappa,
        n_levels=n_levels,
        domain_size=1.0,
        order=6,
        kh_switch=4.0,
        c_par=0.35,
        backend=backend,
    )
    eng = ParabolicDirectionalFMMEngine(cfg)
    assert eng.tree.switch_level == n_levels
    n_pts = 240
    pts = rng.uniform(-0.48, 0.48, size=(n_pts, dim))
    q = rng.normal(size=n_pts)

    u_fmm = eng.evaluate(pts, q)
    u_ref = direct_reference_potential(
        pts, q, kernel_type="yukawa", wavenumber=kappa
    )
    assert np.all(np.isfinite(u_fmm))
    rel_l2 = float(np.linalg.norm(u_fmm - u_ref) / np.linalg.norm(u_ref))
    assert rel_l2 < 1e-5, f"{dim}D Yukawa kappa*H={kappa_h_leaf} rel_L2={rel_l2:.2e}"


def test_review_edge_cases() -> None:
    """Regression tests for CodeRabbit review edge cases."""
    from dataclasses import replace

    # 1. verify_partition_of_unity detects duplicate List-1 entries
    t0 = build_parabolic_cone_tree(2, 0, domain_size=1.0, wavenumber=1.0)
    t_dup = replace(
        t0,
        list1_tgt_ptr=np.array([0, 2], dtype=np.int32),
        list1_src_box=np.array([0, 0], dtype=np.int32),
    )
    ok_dup, stats_dup = t_dup.verify_partition_of_unity()
    assert not ok_dup
    assert stats_dup["max_coverage"] == 2

    # 2. domain_min caller array stays writable and independent of tree storage
    caller_min = np.array([-0.5, -0.5], dtype=np.float64)
    t_min = build_parabolic_cone_tree(
        2, 1, domain_size=1.0, domain_min=caller_min, wavenumber=1.0
    )
    caller_min[0] = 99.0
    assert float(t_min.domain_min[0]) == -0.5

    # 3. Nonpositive chunk_parent_pairs raises ValueError
    for bad_chunk in (0, -1):
        with pytest.raises(ValueError, match="chunk_parent_pairs"):
            build_parabolic_cone_tree(
                2, 1, domain_size=1.0, wavenumber=1.0, chunk_parent_pairs=bad_chunk
            )

    # 4. Direct-only tree (n_levels=0) with huge Yukawa kappa avoids overflow NaN
    cfg_huge = ParabolicDirectionalFMMConfig(
        dim=2,
        kernel_type="yukawa",
        wavenumber=2000.0,
        n_levels=0,
        domain_size=1.0,
        order=4,
        backend="numpy",
    )
    eng_huge = ParabolicDirectionalFMMEngine(cfg_huge)
    u_self = eng_huge.evaluate(
        np.array([[0.49, 0.49]]), np.array([1.0]), include_list1=True
    )
    assert np.all(np.isfinite(u_self))
    assert float(u_self[0]) == 0.0

    # 5. Complex charges preserved for real Yukawa operators
    cfg_yuk_c = ParabolicDirectionalFMMConfig(
        dim=2,
        kernel_type="yukawa",
        wavenumber=1.0,
        n_levels=0,
        domain_size=1.0,
        order=4,
        backend="numpy",
    )
    eng_yuk_c = ParabolicDirectionalFMMEngine(cfg_yuk_c)
    s_pt = np.array([[0.0, 0.0]])
    t_pt = np.array([[0.1, 0.0]])
    q_c = np.array([0.5 + 1.25j])
    u_c = eng_yuk_c.evaluate(s_pt, q_c, targets=t_pt)
    u_c_ref = direct_reference_potential(
        s_pt, q_c, targets=t_pt, kernel_type="yukawa", wavenumber=1.0
    )
    assert np.iscomplexobj(u_c)
    assert np.linalg.norm(u_c - u_c_ref) / np.linalg.norm(u_c_ref) < 1e-14

    # 6. Large-kappa compare_envelope_vs_chebyshev stays finite (combined exponent)
    res_big_k = compare_envelope_vs_chebyshev(
        dim=3, order=5, kernel_type="yukawa", wavenumber=32.0, c_par=1.5
    )
    assert math.isfinite(float(res_big_k["err_shifted_pde"]))
    assert float(res_big_k["err_shifted_pde"]) < 1e-4

    # 7. Blocked List-1 handles >256 targets cleanly and matches direct reference
    rng = np.random.default_rng(999)
    pts_blk = rng.uniform(-0.4, 0.4, size=(400, 2))
    q_blk = rng.normal(size=400)
    u_blk = eng_yuk_c.evaluate(pts_blk, q_blk)
    u_blk_ref = direct_reference_potential(
        pts_blk, q_blk, kernel_type="yukawa", wavenumber=1.0
    )
    assert np.linalg.norm(u_blk - u_blk_ref) / np.linalg.norm(u_blk_ref) < 1e-14
