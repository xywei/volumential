# SPDX-License-Identifier: MIT
"""Fast deterministic tests for unified non-classical 3D PDE orthonormal FMM.

Validates the spherical-harmonic-free orthonormal PDE-conforming FMM, the
Ying--Biros--Zorin Proxy-Surface KIFMM baseline, and exact direct summation
across all four non-classical 3D PDE families:

1. 3D rotated anisotropic diffusion (non-axis-aligned SPD tensor),
2. 3D non-symmetric advection--diffusion (distinct target/adjoint source bases),
3. 3D biharmonic and modified biharmonic (fourth-order PDEs),
4. 3D Navier linear elasticity (coupled 3x3 Kelvinlet tensor PDE).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
import pytest

from volumential.fmm.nonclassical_pde_fmm import (
    OrthonormalPDEFMM3D,
    ProxySurfaceKIFMM3D,
    _build_m2l_dict_for_basis,
    a_priori_error_bound,
    b3_canonical_orbit,
    basis_dimension_comparison,
    build_navier_all_orthant_m2m,
    build_navier_orthonormal_basis,
    build_orthonormal_pde_basis,
    build_uniform_octree_3d,
    compute_potential_errors,
    direct_evaluate_3d,
    eval_navier_orthonormal_basis,
    kifmm_cube_surface_points,
    make_advection_diffusion_pde,
    make_anisotropic_diffusion_pde,
    make_biharmonic_pde,
    make_modified_biharmonic_pde,
    make_navier_elasticity_pde,
    make_smooth_test_distribution,
    run_nonclassical_pde_comparison,
    verify_geometric_convergence,
)


def test_pde_specifications_and_free_space_residuals() -> None:
    """Verify free-space Green's functions satisfy L G = 0 away from the origin."""
    x0 = np.array([1.3, -0.8, 2.1], dtype=np.float64)
    h = 1e-4
    eye = np.eye(3, dtype=np.float64)

    # 1. Rotated 3D anisotropic diffusion: sum_{i,j} A_{ij} d_i d_j G = 0
    pde_aniso = make_anisotropic_diffusion_pde((1.0, 4.0, 9.0))
    assert pde_aniso.metadata is not None
    a_mat = np.asarray(pde_aniso.metadata["tensor_A"], dtype=np.float64)
    # Confirm genuinely rotated (all off-diagonals strictly nonzero)
    assert abs(a_mat[0, 1]) > 0.1
    assert abs(a_mat[0, 2]) > 0.1
    assert abs(a_mat[1, 2]) > 0.1
    hess = np.zeros((3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            hess[i, j] = (
                pde_aniso.kernel_eval(x0 + h * eye[i] + h * eye[j])
                - pde_aniso.kernel_eval(x0 + h * eye[i] - h * eye[j])
                - pde_aniso.kernel_eval(x0 - h * eye[i] + h * eye[j])
                + pde_aniso.kernel_eval(x0 - h * eye[i] - h * eye[j])
            ) / (4.0 * h * h)
    res_aniso = abs(float(np.sum(a_mat * hess))) / float(np.linalg.norm(hess))
    assert res_aniso < 1e-6

    # 2. 3D advection-diffusion: (-Delta + 2 b . grad) G = 0
    drift = (1.2, -0.8, 1.5)
    pde_adv = make_advection_diffusion_pde(drift)
    assert not pde_adv.is_self_adjoint
    grad = np.array(
        [
            (
                pde_adv.kernel_eval(x0 + h * eye[i])
                - pde_adv.kernel_eval(x0 - h * eye[i])
            )
            / (2.0 * h)
            for i in range(3)
        ],
        dtype=np.float64,
    )
    lap = sum(
        (
            pde_adv.kernel_eval(x0 + h * eye[i])
            - 2.0 * pde_adv.kernel_eval(x0)
            + pde_adv.kernel_eval(x0 - h * eye[i])
        )
        / (h * h)
        for i in range(3)
    )
    res_adv = abs(float(-lap + 2.0 * np.dot(drift, grad))) / abs(float(lap))
    assert res_adv < 1e-5

    # 3. 3D biharmonic & modified biharmonic: Delta^2 G = 0, (Delta-k^2) Delta G = 0
    h4 = 5e-3
    for pde_4, kap in (
        (make_biharmonic_pde(), 0.0),
        (make_modified_biharmonic_pde(2.0), 2.0),
    ):

        def _lap_at(pt: np.ndarray, fn=pde_4.kernel_eval, step: float = h4) -> float:
            val0 = float(fn(pt))
            return float(
                sum(
                    (
                        float(fn(pt + step * eye[i]))
                        - 2.0 * val0
                        + float(fn(pt - step * eye[i]))
                    )
                    / (step * step)
                    for i in range(3)
                )
            )

        l0 = _lap_at(x0)
        bih0 = sum(
            (_lap_at(x0 + h4 * eye[i]) - 2.0 * l0 + _lap_at(x0 - h4 * eye[i]))
            / (h4 * h4)
            for i in range(3)
        )
        res_4 = abs(bih0 - (kap * kap) * l0) / max(abs(l0), 1e-12)
        assert res_4 < 2e-3

    # 4. 3D Navier elasticity (Kelvinlet): mu Delta u + (lam+mu) grad(div u) = 0
    mu, nu = 1.0, 0.3
    lam = 2.0 * mu * nu / (1.0 - 2.0 * nu)
    pde_nav = make_navier_elasticity_pde(mu=mu, nu=nu)
    hess_u = np.zeros((3, 3, 3), dtype=np.float64)
    for i in range(3):
        for j in range(3):
            g_pp = pde_nav.kernel_eval(x0 + h * eye[i] + h * eye[j])[:, 0]
            g_pm = pde_nav.kernel_eval(x0 + h * eye[i] - h * eye[j])[:, 0]
            g_mp = pde_nav.kernel_eval(x0 - h * eye[i] + h * eye[j])[:, 0]
            g_mm = pde_nav.kernel_eval(x0 - h * eye[i] - h * eye[j])[:, 0]
            hess_u[:, i, j] = (g_pp - g_pm - g_mp + g_mm) / (4.0 * h * h)
    res_vec = np.array(
        [
            mu * (hess_u[c, 0, 0] + hess_u[c, 1, 1] + hess_u[c, 2, 2])
            + (lam + mu) * (hess_u[0, c, 0] + hess_u[1, c, 1] + hess_u[2, c, 2])
            for c in range(3)
        ],
        dtype=np.float64,
    )
    assert float(np.linalg.norm(res_vec)) / float(np.linalg.norm(hess_u)) < 1e-6

    # Input validation
    with pytest.raises(ValueError):
        make_anisotropic_diffusion_pde((-1.0, 2.0, 3.0))
    with pytest.raises(ValueError):
        make_modified_biharmonic_pde(0.0)
    with pytest.raises(ValueError):
        make_navier_elasticity_pde(nu=0.5)


def test_orthonormal_basis_conditioning_dimensions_and_m2m() -> None:
    """Verify cond_2(Q)=1, exact O(p^2) dimensions, and Navier 8-orthant M2M."""
    p = 6
    pdes_expected = [
        (make_anisotropic_diffusion_pde(), (p + 1) ** 2),
        (make_advection_diffusion_pde(), (p + 1) ** 2),
        (make_biharmonic_pde(), (p + 1) ** 2 + (p - 1) ** 2),
        (make_modified_biharmonic_pde(2.0), (p + 1) ** 2 + (p - 1) ** 2),
        (make_navier_elasticity_pde(1.0, 0.3), 3 * (p + 1) ** 2),
    ]
    for pde, expected_dim in pdes_expected:
        bas = build_orthonormal_pde_basis(pde, p, box_extent=0.25)
        assert bas.n_modes == expected_dim
        assert bas.n_source_modes == expected_dim

        q_t = bas.q_mat_target
        eye = np.eye(bas.n_modes, dtype=np.float64)
        assert float(np.linalg.norm(q_t.T @ q_t - eye)) < 1e-12
        s_vals = np.linalg.svd(q_t, compute_uv=False)
        assert abs(float(s_vals[0] / s_vals[-1]) - 1.0) < 1e-12

        if not pde.is_self_adjoint:
            q_s = bas.q_mat_source
            assert float(np.linalg.norm(q_s.T @ q_s - eye)) < 1e-12
            # Adjoint source subspace must differ from target subspace
            assert float(np.linalg.norm(q_t @ q_t.T - q_s @ q_s.T)) > 1e-2

        dim_cmp = basis_dimension_comparison(pde, order=p, p_ki=8)
        assert dim_cmp["n_pde_basis"] == expected_dim
        assert dim_cmp["poly_to_pde_ratio"] > 1.0
        assert dim_cmp["kifmm_to_pde_ratio"] > 2.0

    # Verify Navier vector basis exact 8-orthant M2M shift identity
    nav_bas = build_navier_orthonormal_basis(6, mu=1.0, nu=0.3)
    t_m2m = build_navier_all_orthant_m2m(nav_bas)
    assert t_m2m.shape == (8, nav_bas.n_modes, nav_bas.n_modes)
    rng = np.random.default_rng(77)
    u_pts = rng.uniform(-0.48, 0.48, size=(16, 3))
    b_child = eval_navier_orthonormal_basis(nav_bas, u_pts)  # (N, 3, nm)
    for oct_id in range(8):
        signs = np.array(
            [-1.0 if ((oct_id >> ax) & 1) else 1.0 for ax in range(3)],
            dtype=np.float64,
        )
        u_parent = 0.5 * u_pts + 0.25 * signs[None, :]
        lhs = eval_navier_orthonormal_basis(nav_bas, u_parent)
        rhs = np.einsum("ncm,pm->ncp", b_child, t_m2m[oct_id])
        rel = float(np.linalg.norm(rhs - lhs) / np.linalg.norm(lhs))
        assert rel < 1e-12

    # KIFMM surface point count formula: 6 * (p_ki - 1)^2 + 2
    for p_ki in (4, 6, 8, 10):
        pts_ki = kifmm_cube_surface_points(p_ki, 0.5)
        assert pts_ki.shape == (6 * (p_ki - 1) ** 2 + 2, 3)


def test_octree_exact_partition_isotropic_and_anisotropic() -> None:
    """Verify List-1 + multi-level List-2 cover every leaf pair exactly once."""
    rng = np.random.default_rng(11)
    pts = rng.uniform(-0.49, 0.49, size=(256, 3))
    for pde, nlev in (
        (make_biharmonic_pde(), 3),
        (make_anisotropic_diffusion_pde(), 2),
    ):
        tree = build_uniform_octree_3d(
            pts, pde, nlevels=nlev, root_center=(0.0, 0.0, 0.0), root_extent=1.0
        )
        n_l = tree.n_leaves
        cov = np.zeros((n_l, n_l), dtype=np.int32)
        for t_box in range(n_l):
            for s_box in tree.leaf_list1_neighbors[t_box]:
                cov[t_box, int(s_box)] += 1
        ns_leaf = 1 << tree.nlevels
        grid_ids = np.arange(n_l, dtype=np.int32).reshape(ns_leaf, ns_leaf, ns_leaf)
        for lev in range(2, tree.nlevels + 1):
            l2 = tree.level_list2[lev]
            ns = 1 << lev
            stride = ns_leaf // ns
            for idx_o in range(l2.n_offsets):
                for tb, sb in zip(
                    l2.pair_tgts[idx_o], l2.pair_srcs[idx_o], strict=True
                ):
                    tx, rem = divmod(int(tb), ns * ns)
                    ty, tz = divmod(rem, ns)
                    sx, rem = divmod(int(sb), ns * ns)
                    sy, sz = divmod(rem, ns)
                    t_leaves = grid_ids[
                        tx * stride : (tx + 1) * stride,
                        ty * stride : (ty + 1) * stride,
                        tz * stride : (tz + 1) * stride,
                    ].ravel()
                    s_leaves = grid_ids[
                        sx * stride : (sx + 1) * stride,
                        sy * stride : (sy + 1) * stride,
                        sz * stride : (sz + 1) * stride,
                    ].ravel()
                    cov[np.ix_(t_leaves, s_leaves)] += 1
        assert np.all(cov == 1)


def test_a_priori_geometric_convergence_all_pdes() -> None:
    """Verify non-tautological Cauchy analytic bounds across all five PDEs."""
    pdes = [
        make_anisotropic_diffusion_pde(),
        make_advection_diffusion_pde(),
        make_biharmonic_pde(),
        make_modified_biharmonic_pde(),
        make_navier_elasticity_pde(),
    ]
    for pde in pdes:
        orders = (2, 4, 6, 8, 10)
        conv = verify_geometric_convergence(pde, orders=orders, box_extent=0.25)
        errs = [float(r["rel_err"]) for r in conv["records"]]
        bounds = [float(r["analytic_bound"]) for r in conv["records"]]

        # Non-tautological check: empirical error strictly bounded by independent
        # closed-form Cauchy analytic upper bound at every order p.
        assert conv["all_bounds_satisfied"], f"{pde.name}: bound violated"
        for rec in conv["records"]:
            assert rec["rel_err"] <= rec["analytic_bound"], (
                f"{pde.name} p={rec['order']}: "
                f"{rec['rel_err']:.2e} > {rec['analytic_bound']:.2e}"
            )
        # Analytic bound must decay monotonically with order p
        for b_prev, b_next in itertools.pairwise(bounds):
            assert b_next < b_prev
        assert errs[-1] < 5e-5, f"{pde.name}: final err={errs[-1]:.2e}"
        assert errs[-1] < 1e-2 * errs[0], f"{pde.name}: non-geometric decay {errs}"
        assert conv["measured_decay_rate"] < conv["analytic_decay_factor"]
        assert conv["rho_analytic"] > 1.0
        assert conv["d_sing"] >= conv["d_sing_metric_lower"] > 0.0

        # Independent sanity check on single-order bound API
        b_p = a_priori_error_bound(pde, 10, box_extent=0.25)
        b_p2 = a_priori_error_bound(pde, 12, box_extent=0.25)
        assert b_p["rho_analytic"] > 1.0
        assert 0.0 < b_p["analytic_decay_factor"] < 1.0
        assert b_p2["analytic_bound"] < b_p["analytic_bound"]

    # Dense integer-order sweep p = 2..16 on biharmonic verifying strict upper bound
    conv_full = verify_geometric_convergence(
        make_biharmonic_pde(), orders=tuple(range(2, 17)), box_extent=0.25
    )
    assert conv_full["all_bounds_satisfied"]
    assert conv_full["records"][-1]["rel_err"] < 1e-9


def test_b3_octahedral_orbit_symmetry_exact_parity() -> None:
    """Verify 316 -> 16 B3 orbit reduction and <1e-13 parity vs direct build."""
    offs_316 = [
        (dx, dy, dz)
        for dx in range(-3, 4)
        for dy in range(-3, 4)
        for dz in range(-3, 4)
        if max(abs(dx), abs(dy), abs(dz)) >= 2
    ]
    assert len(offs_316) == 316
    canonical_orbits: set[tuple[int, int, int]] = set()
    for off in offs_316:
        canon, perm, signs = b3_canonical_orbit(off)
        assert 0 <= canon[0] <= canon[1] <= canon[2]
        reconstructed = tuple(signs[i] * canon[perm[i]] for i in range(3))
        assert reconstructed == off
        canonical_orbits.add(canon)
    assert len(canonical_orbits) == 16

    # Verify exact matrix-level M2L parity (<1e-13) across all 3 isotropic PDEs
    sample_offs = [
        (2, 0, 0),
        (0, -2, 0),
        (0, 0, -2),
        (1, -2, 3),
        (-3, 1, -2),
        (2, -3, 1),
        (-2, -2, -3),
        (3, 0, -2),
    ]
    for pde in (
        make_biharmonic_pde(),
        make_modified_biharmonic_pde(),
        make_navier_elasticity_pde(),
    ):
        bas = build_orthonormal_pde_basis(pde, 5, box_extent=0.25)
        t_b3, n_b3 = _build_m2l_dict_for_basis(
            pde, bas, sample_offs, 0.25, use_b3_orbits=True
        )
        t_dir, n_dir = _build_m2l_dict_for_basis(
            pde, bas, sample_offs, 0.25, use_b3_orbits=False
        )
        assert n_b3 < n_dir
        for off in sample_offs:
            rel = float(
                np.linalg.norm(t_b3[off] - t_dir[off])
                / max(float(np.linalg.norm(t_dir[off])), 1e-300)
            )
            assert rel < 1e-13, f"{pde.name} off={off}: rel={rel:.2e}"

    # Verify end-to-end B3 SVD parity and exact 16-orbit count on a level-3 tree
    pde_bih = make_biharmonic_pde()
    pts, chg = make_smooth_test_distribution(512, pde_bih, seed=13)
    tree = build_uniform_octree_3d(
        pts, pde_bih, nlevels=3, root_center=(0.0, 0.0, 0.0), root_extent=1.0
    )
    fmm_b3 = OrthonormalPDEFMM3D(
        tree, pde_bih, order=5, tol=1e-9, m2l_compression="svd", use_b3_orbits=True
    )
    fmm_dir = OrthonormalPDEFMM3D(
        tree, pde_bih, order=5, tol=1e-9, m2l_compression="svd", use_b3_orbits=False
    )
    assert fmm_b3.used_b3_orbits
    assert fmm_b3.n_canonical_m2l_builds == 16
    assert fmm_dir.n_canonical_m2l_builds == 158
    r_b3 = fmm_b3.evaluate(chg)
    r_dir = fmm_dir.evaluate(chg)
    parity_err = compute_potential_errors(r_b3.potential, r_dir.potential)[
        "max_rel_err"
    ]
    assert parity_err < 1e-9


def test_proxy_shell_batched_blas_parity() -> None:
    """Verify proxy-shell batched-BLAS cone SVD matches direct build."""
    for pde, p in (
        (make_anisotropic_diffusion_pde(), 6),
        (make_advection_diffusion_pde(), 7),
    ):
        pts, chg = make_smooth_test_distribution(256, pde, seed=23)
        tree = build_uniform_octree_3d(
            pts, pde, nlevels=2, root_center=(0.0, 0.0, 0.0), root_extent=1.0
        )
        fmm_proxy = OrthonormalPDEFMM3D(
            tree,
            pde,
            order=p,
            tol=1e-7,
            m2l_compression="svd",
            use_proxy_shell=True,
        )
        fmm_direct = OrthonormalPDEFMM3D(
            tree,
            pde,
            order=p,
            tol=1e-7,
            m2l_compression="svd",
            use_proxy_shell=False,
        )
        assert fmm_proxy.used_proxy_shell
        r_proxy = fmm_proxy.evaluate(chg)
        r_direct = fmm_direct.evaluate(chg)
        par = compute_potential_errors(r_proxy.potential, r_direct.potential)[
            "max_rel_err"
        ]
        assert par < 1e-6, f"{pde.name}: proxy parity={par:.2e}"


def test_kifmm_fourth_order_requires_two_shells() -> None:
    """Confirm 4th-order KIFMM needs two shells while 1-shell stagnates."""
    pde = make_modified_biharmonic_pde(2.0)
    pts, chg = make_smooth_test_distribution(512, pde, seed=19)
    tree = build_uniform_octree_3d(
        pts, pde, nlevels=2, root_center=(0.0, 0.0, 0.0), root_extent=1.0
    )
    ref_idx = np.arange(0, 512, 8, dtype=np.int64)
    direct = direct_evaluate_3d(pts, chg, pde, target_indices=ref_idx)

    ki_1sh = ProxySurfaceKIFMM3D(
        tree, pde, p_ki=6, two_shell_for_order4=False
    ).evaluate(chg)
    ki_2sh = ProxySurfaceKIFMM3D(
        tree, pde, p_ki=6, two_shell_for_order4=True
    ).evaluate(chg)
    err_1sh = compute_potential_errors(ki_1sh.potential[ref_idx], direct.potential)[
        "max_rel_err"
    ]
    err_2sh = compute_potential_errors(ki_2sh.potential[ref_idx], direct.potential)[
        "max_rel_err"
    ]
    assert err_2sh < 1e-5
    assert err_2sh < 0.05 * err_1sh


@pytest.mark.parametrize(
    "pde_factory,order_ortho,p_ki,tol_check,check_dense",
    [
        (make_anisotropic_diffusion_pde, 7, 7, 5e-6, False),
        (make_advection_diffusion_pde, 9, 7, 5e-6, False),
        (make_biharmonic_pde, 6, 6, 5e-6, True),
        (make_modified_biharmonic_pde, 6, 6, 5e-6, False),
        (make_navier_elasticity_pde, 6, 6, 5e-5, False),
    ],
)
def test_end_to_end_orthonormal_fmm_vs_kifmm_vs_direct(
    pde_factory,
    order_ortho: int,
    p_ki: int,
    tol_check: float,
    check_dense: bool,
) -> None:
    """Verify end-to-end accuracy and basis/FLOP reduction on the same 3D octree."""
    pde = pde_factory()
    res = run_nonclassical_pde_comparison(
        pde,
        n_points=512,
        nlevels=2,
        tol=1e-6,
        order_ortho=order_ortho,
        p_ki=p_ki,
        n_ref_targets=64,
        include_kifmm=True,
        include_dense_ortho=check_dense,
    )
    o_svd = res["orthonormal_pde_svd"]
    ki = res["kifmm"]

    assert o_svd["max_rel_err"] < tol_check
    if check_dense:
        assert res["orthonormal_pde_dense"]["max_rel_err"] < tol_check
    assert ki["max_rel_err"] < tol_check
    assert ki["baseline_kind"] == "internal_ybz_kifmm"
    assert o_svd["n_basis"] < ki["n_basis"]
    assert o_svd["m2l_flops"] < ki["m2l_flops"]
    assert o_svd["total_s"] > 0.0
    assert ki["total_s"] > 0.0
    assert math.isfinite(o_svd["setup_s"]) and math.isfinite(o_svd["far_s"])


def test_multilevel_m2m_l2l_high_accuracy_1e9() -> None:
    """Verify multi-level (nlevels=3) M2M/M2L/L2L across homogeneous & drift PDEs."""
    for pde, tol_req, err_cap in (
        (make_biharmonic_pde(), 1e-9, 1e-8),
        (make_advection_diffusion_pde(), 1e-6, 2e-6),
    ):
        pts, chg = make_smooth_test_distribution(1024, pde, seed=7)
        tree = build_uniform_octree_3d(
            pts, pde, nlevels=3, root_center=(0.0, 0.0, 0.0), root_extent=1.0
        )
        ref_idx = np.arange(0, 1024, 16, dtype=np.int64)
        direct = direct_evaluate_3d(pts, chg, pde, target_indices=ref_idx)
        solver = OrthonormalPDEFMM3D(tree, pde, tol=tol_req, m2l_compression="svd")
        res = solver.evaluate(chg)
        errs = compute_potential_errors(res.potential[ref_idx], direct.potential)
        assert errs["max_rel_err"] < err_cap, f"{pde.name}: {errs}"
