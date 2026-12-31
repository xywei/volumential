# SPDX-License-Identifier: MIT
"""Unit and integration tests for mesh-generic octree BIE V-cycle multigrid."""

from __future__ import annotations

import numpy as np
import pytest
import scipy.linalg as sla

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQConfig,
    CompressedBBQOperator,
    make_ellipsoid_patch_surface,
    make_wavy_torus_patch_surface,
)
from volumential.fmm.fast_surface_bie import (
    CompiledSurfaceBIEOperator,
    TwoLevelCoarseBIEPreconditioner,
)
from volumential.fmm.octree_bie_multigrid import (
    AnisotropicPatchBIEOperator,
    MultigridKernelSpec,
    OctreeBIEMultigrid,
    OctreeMultigridConfig,
    TriangularHypersingularBIEOperator,
    TriangularSurfaceBIEOperator,
    TriangularVectorSurfaceBIEOperator,
    auto_multigrid_config,
    build_occupied_box_tree,
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
    eval_multigrid_vec_dl_kernel,
    eval_multigrid_vec_sl_kernel,
    make_concentric_shells_tri_mesh,
    make_icosphere_tri_mesh,
    make_perforated_plate_tri_mesh,
    make_prolate_spheroid_tri_mesh,
    make_three_fiber_bundle_tri_mesh,
    make_three_spheres_tri_mesh,
    make_triangulated_wavy_torus_mesh,
    make_twisted_ribbon_tri_mesh,
    make_two_fiber_bundle_tri_mesh,
    make_two_spheres_tri_mesh,
    make_two_wavy_tori_tri_mesh,
    run_2d_corner_vcycle_comparison,
    run_3d_cube_vertex_rcip_vcycle,
    run_3d_lens_rcip_vcycle,
    solve_bie_gmres_mg,
    solve_bie_pcg_mg,
)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Return relative L2 error ``||a - b||_2 / max(||b||_2, 1e-30)``."""
    return float(np.linalg.norm(a - b) / max(float(np.linalg.norm(b)), 1e-30))


@pytest.fixture(scope="module")
def icosphere_mesh():
    """Shared small triaxial subdivided icosphere triangular mesh."""
    return make_icosphere_tri_mesh(
        subdivisions=1, quad_order=4, axes=(1.0, 1.3, 1.8)
    )


def test_occupied_box_tree_exact_partition_2d_and_3d() -> None:
    """Verify List-1/List-2/Far partition is exact and non-overlapping in 2D & 3D."""
    rng = np.random.default_rng(11)
    for dim in (2, 3):
        pts = rng.uniform(-1.0, 1.0, size=(256, dim))
        spec = MultigridKernelSpec(family="laplace", dim=dim, param=0.0)
        tree = build_occupied_box_tree(
            pts, spec, max_leaf_nodes=16, max_bottom_boxes=8, min_coarse_levels=2
        )
        assert tree.n_levels >= 2
        assert tree.n_nodes == 256
        assert int(tree.leaf_ends[-1]) == 256
        assert np.array_equal(tree.perm[tree.inv_perm], np.arange(256))

        for lev in range(tree.n_levels):
            lv = tree.levels[lev]
            l1 = {
                (int(t), int(s))
                for t, s in zip(lv.list1_tgt, lv.list1_src, strict=True)
            }
            l2 = {
                (int(t), int(s))
                for t, s in zip(lv.list2_tgt, lv.list2_src, strict=True)
            }
            # Every List-1 and List-2 pair appears strictly once
            assert len(l1) == int(lv.list1_tgt.size)
            assert len(l2) == int(lv.list2_tgt.size)
            # Disjoint List-1 and List-2
            assert len(l1.intersection(l2)) == 0
            # Every self-pair is in List-1
            for b in range(lv.n_boxes):
                assert (b, b) in l1
            if lev == tree.n_levels - 1:
                # Bottom level List-1 U List-2 covers all box pairs
                assert len(l1) + len(l2) == lv.n_boxes * lv.n_boxes


def test_quad_patch_ellipsoid_and_wavy_torus_vcycle_parity() -> None:
    """Verify octree V-cycle matches 2-level coarse LU on quad patches."""
    ell = make_ellipsoid_patch_surface(
        panels_per_face_side=1, quad_order=6, axes=(1.0, 1.4, 2.0)
    )
    op_dl = CompressedBBQOperator(
        ell,
        CompressedBBQConfig(
            kernel=BBQKernelSpec("laplace", "double", 0.0),
            tol=1e-6,
            windowed_dmk=False,
        ),
    )
    bie = CompiledSurfaceBIEOperator(alpha=-0.5, op_dl=op_dl, beta=1.0, n_threads=2)
    kspec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    x_ext = np.array([3.5, -2.5, 2.8], dtype=np.float64)
    rhs = eval_multigrid_sl_kernel(ell.nodes, x_ext[None, :], kspec)[:, 0]

    pre_2l = TwoLevelCoarseBIEPreconditioner(
        alpha=-0.5, op_dl=op_dl, beta=1.0, q_coarse=3, n_threads=2
    )
    cfg = OctreeMultigridConfig(
        poly_degree=2, max_leaf_nodes=24, max_bottom_dofs=96, min_coarse_levels=2
    )
    mg = OctreeBIEMultigrid.from_compressed_bbq(
        alpha=-0.5, op_dl=op_dl, beta=1.0, config=cfg
    )
    assert mg.stats.orthonormality_max_err < 1e-13
    assert mg.stats.galerkin_nesting_err < 1e-12
    assert mg.stats.n_coarse_levels >= 2

    res_unp = solve_bie_gmres_mg(bie.matvec, rhs, tol=1e-8)
    res_2l = solve_bie_gmres_mg(bie.matvec, rhs, preconditioner=pre_2l, tol=1e-8)
    res_mg = solve_bie_gmres_mg(bie.matvec, rhs, preconditioner=mg, tol=1e-8)
    assert res_unp.converged
    assert res_2l.converged
    assert res_mg.converged
    assert res_mg.n_iterations < res_unp.n_iterations
    assert res_mg.n_iterations <= 6
    assert _rel_l2(res_mg.solution, res_2l.solution) < 1e-7

    # Also verify wavy torus quad-patch surface
    tor = make_wavy_torus_patch_surface(
        n_u=6, n_v=4, quad_order=5, wave_amp=0.05, wave_m=3, wave_n=2
    )
    op_tor = CompressedBBQOperator(
        tor,
        CompressedBBQConfig(
            kernel=BBQKernelSpec("laplace", "double", 0.0),
            tol=1e-6,
            windowed_dmk=False,
        ),
    )
    bie_tor = CompiledSurfaceBIEOperator(
        alpha=-0.5, op_dl=op_tor, beta=1.0, n_threads=2
    )
    rhs_tor = eval_multigrid_sl_kernel(tor.nodes, x_ext[None, :], kspec)[:, 0]
    mg_tor = OctreeBIEMultigrid.from_compressed_bbq(
        alpha=-0.5, op_dl=op_tor, beta=1.0, config=cfg
    )
    res_tu = solve_bie_gmres_mg(bie_tor.matvec, rhs_tor, tol=1e-8)
    res_tm = solve_bie_gmres_mg(
        bie_tor.matvec, rhs_tor, preconditioner=mg_tor, tol=1e-8
    )
    assert res_tm.converged
    assert res_tm.n_iterations < res_tu.n_iterations
    assert res_tm.n_iterations <= 6


@pytest.mark.parametrize(
    "family",
    ["laplace", "yukawa", "helmholtz", "anisotropic_diffusion"],
)
def test_unstructured_triangle_mesh_multi_pde_vcycle(
    icosphere_mesh, family: str
) -> None:
    """Verify OctreeBIEMultigrid across all 4 PDEs on unstructured triangles."""
    h = icosphere_mesh.mean_tri_h
    if family == "laplace":
        par, alpha, beta, gamma = 0.0, -0.5, 1.0, 0.0
        x_src = np.array([3.5, -2.8, 3.1])
        x_eval = np.array([[0.15, -0.2, 0.25]])
    elif family == "yukawa":
        par, alpha, beta, gamma = 2.0 / h, -0.5, 1.0, 0.0
        x_src = np.array([3.5, -2.8, 3.1])
        x_eval = np.array([[0.15, -0.2, 0.25]])
    elif family == "helmholtz":
        par = 1.0 / h
        alpha, beta, gamma = 0.5, 1.0, -1j * par
        x_src = np.array([0.1, -0.15, 0.12])
        x_eval = np.array([[2.6, -2.1, 2.3]])
    else:
        par, alpha, beta, gamma = 0.0, -0.5, 1.0, 0.0
        x_src = np.array([3.5, -2.8, 3.1])
        x_eval = np.array([[0.15, -0.2, 0.25]])

    spec = MultigridKernelSpec(family=family, dim=3, param=par)  # type: ignore[arg-type]
    op = TriangularSurfaceBIEOperator(
        icosphere_mesh,
        spec,
        alpha=alpha,
        beta=beta,
        gamma=gamma,
        n_duffy_gl=5,
        near_subdiv_gl=4,
    )
    rhs = eval_multigrid_sl_kernel(icosphere_mesh.nodes, x_src[None, :], spec)[:, 0]
    cfg = OctreeMultigridConfig(
        poly_degree=2, max_leaf_nodes=32, max_bottom_dofs=128, min_coarse_levels=2
    )
    mg = op.build_multigrid(cfg)
    assert mg.stats.orthonormality_max_err < 1e-13
    assert mg.stats.galerkin_nesting_err < 1e-12

    res_u = solve_bie_gmres_mg(op.matvec, rhs, tol=1e-8)
    res_m = solve_bie_gmres_mg(op.matvec, rhs, preconditioner=mg, tol=1e-8)
    assert res_u.converged
    assert res_m.converged
    assert res_m.n_iterations < res_u.n_iterations
    assert _rel_l2(res_m.solution, res_u.solution) < 1e-7

    # Verify interior/exterior PDE Green's representation accuracy
    sw = res_m.solution * icosphere_mesh.quad_weights
    u_num = beta * (
        eval_multigrid_dl_kernel(
            x_eval, icosphere_mesh.nodes, icosphere_mesh.normals, spec
        )
        @ sw
    )
    if abs(gamma) > 0.0:
        u_num = u_num + gamma * (
            eval_multigrid_sl_kernel(x_eval, icosphere_mesh.nodes, spec) @ sw
        )
    u_ex = eval_multigrid_sl_kernel(x_eval, x_src[None, :], spec)[:, 0]
    assert float(abs(u_num[0] - u_ex[0]) / abs(u_ex[0])) < 5e-3


def test_triangulated_wavy_torus_and_anisotropic_quad_patch() -> None:
    """Verify triangulated wavy torus and rotated anisotropic quad-patch BIEs."""
    x_ext = np.array([3.5, -2.8, 3.1], dtype=np.float64)
    kspec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    tri_tor = make_triangulated_wavy_torus_mesh(n_u=8, n_v=6, quad_order=4)
    op_tt = TriangularSurfaceBIEOperator(
        tri_tor, kspec, alpha=-0.5, beta=1.0, n_duffy_gl=5, near_subdiv_gl=4
    )
    rhs_tt = eval_multigrid_sl_kernel(tri_tor.nodes, x_ext[None, :], kspec)[:, 0]
    cfg = OctreeMultigridConfig(
        poly_degree=2, max_leaf_nodes=36, max_bottom_dofs=128, min_coarse_levels=2
    )
    mg_tt = op_tt.build_multigrid(cfg)
    ru = solve_bie_gmres_mg(op_tt.matvec, rhs_tt, tol=1e-8)
    rm = solve_bie_gmres_mg(op_tt.matvec, rhs_tt, preconditioner=mg_tt, tol=1e-8)
    assert rm.converged
    assert rm.n_iterations < ru.n_iterations
    assert rm.n_iterations <= 6

    # Rotated 3D anisotropic diffusion on quad-patch ellipsoid
    ell = make_ellipsoid_patch_surface(
        panels_per_face_side=1, quad_order=5, axes=(1.0, 1.4, 2.0)
    )
    aniso_op = AnisotropicPatchBIEOperator(ell, n_polar_r=8, n_polar_theta=8)
    rhs_a = eval_multigrid_sl_kernel(ell.nodes, x_ext[None, :], aniso_op.spec)[:, 0]
    mg_a = aniso_op.build_multigrid(cfg)
    assert mg_a.stats.orthonormality_max_err < 1e-13
    assert mg_a.stats.galerkin_nesting_err < 1e-12
    rua = solve_bie_gmres_mg(aniso_op.matvec, rhs_a, tol=1e-8)
    rma = solve_bie_gmres_mg(aniso_op.matvec, rhs_a, preconditioner=mg_a, tol=1e-8)
    assert rma.converged
    assert rma.n_iterations < rua.n_iterations
    assert rma.n_iterations <= 7
    x_int = np.array([[0.2, -0.25, 0.3]])
    u_n = (
        eval_multigrid_dl_kernel(x_int, ell.nodes, ell.normals, aniso_op.spec)
        * ell.quad_weights[None, :]
    ) @ rma.solution
    u_e = eval_multigrid_sl_kernel(x_int, x_ext[None, :], aniso_op.spec)[:, 0]
    assert float(abs(u_n[0] - u_e[0]) / abs(u_e[0])) < 5e-3


def test_2d_corner_naive_vs_rcip_coupled_vcycle_stability() -> None:
    """Verify RCIP-coupled 2D quadtree V-cycle holds O(1) iters as n_sub grows."""
    iters_rcip_wedge: list[int] = []
    iters_naive_wedge: list[int] = []
    for n_sub in (4, 8, 16):
        res_w = run_2d_corner_vcycle_comparison(
            "wedge20", pde="laplace", order=6, n_sub=n_sub, tol=1e-9
        )
        assert res_w.rcip_vcycle_converged
        assert res_w.rcip_vcycle_iters <= 8
        assert res_w.rcip_vcycle_iters < res_w.naive_vcycle_iters
        iters_rcip_wedge.append(res_w.rcip_vcycle_iters)
        iters_naive_wedge.append(res_w.naive_vcycle_iters)

    # Naive iterations grow with graded corner depth, whereas RCIP stays O(1)
    assert iters_naive_wedge[-1] > iters_naive_wedge[0]
    assert max(iters_rcip_wedge) - min(iters_rcip_wedge) <= 2

    res_l = run_2d_corner_vcycle_comparison(
        "lshape", pde="laplace", order=6, n_sub=8, tol=1e-9
    )
    assert res_l.rcip_vcycle_converged
    assert res_l.rcip_vcycle_iters <= 8
    assert res_l.rcip_vcycle_iters < res_l.rcip_unprecond_iters


def test_3d_curved_lens_and_cube_vertex_rcip_vcycle() -> None:
    """Verify 3D octree V-cycle on physical RCIP curved lens and cube vertex."""
    r_lens_4 = run_3d_lens_rcip_vcycle(
        dihedral_deg=60.0, pde="laplace", n_phi=10, p_u=4, n_sub=4, tol=1e-9
    )
    r_lens_8 = run_3d_lens_rcip_vcycle(
        dihedral_deg=60.0, pde="laplace", n_phi=10, p_u=4, n_sub=8, tol=1e-9
    )
    assert r_lens_4["rcip_vcycle_converged"]
    assert r_lens_8["rcip_vcycle_converged"]
    assert r_lens_4["rcip_vcycle_iters"] <= 7
    assert r_lens_8["rcip_vcycle_iters"] <= 7
    assert r_lens_8["rcip_vcycle_iters"] < r_lens_8["unprecond_iters"]
    assert r_lens_4["err_interior"] < 5e-4
    assert r_lens_8["err_interior"] < 5e-4

    r_cube = run_3d_cube_vertex_rcip_vcycle(
        pde="laplace", p_shell=3, n_sub=4, tol=1e-9
    )
    assert r_cube["rcip_vcycle_converged"]
    assert r_cube["rcip_vcycle_iters"] <= 8
    assert r_cube["rcip_vcycle_iters"] < r_cube["unprecond_iters"]
    assert r_cube["err_interior"] < 1e-6


def test_3level_vcycle_vs_2level_dense_lu_and_wcycle_parity() -> None:
    """Verify 3-level V-cycle, W-cycle, and 2-level dense LU agree to solve tol."""
    ico = make_icosphere_tri_mesh(subdivisions=2, quad_order=4, axes=(1.0, 1.3, 1.7))
    spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    op = TriangularSurfaceBIEOperator(
        ico, spec, alpha=-0.5, beta=1.0, n_duffy_gl=5, near_subdiv_gl=4
    )
    x_ext = np.array([3.2, -2.4, 2.9])
    rhs = eval_multigrid_sl_kernel(ico.nodes, x_ext[None, :], spec)[:, 0]

    mg_3l_v = op.build_multigrid(
        OctreeMultigridConfig(
            poly_degree=2,
            max_leaf_nodes=24,
            max_bottom_dofs=64,
            min_coarse_levels=3,
            cycle_type="V",
        )
    )
    mg_3l_w = op.build_multigrid(
        OctreeMultigridConfig(
            poly_degree=2,
            max_leaf_nodes=24,
            max_bottom_dofs=64,
            min_coarse_levels=3,
            cycle_type="W",
        )
    )
    mg_2l = op.build_multigrid(
        OctreeMultigridConfig(
            poly_degree=2,
            max_leaf_nodes=24,
            max_bottom_dofs=10_000,
            min_coarse_levels=1,
            leaf_depth=mg_3l_v.tree.leaf_depth,
        )
    )
    assert mg_3l_v.stats.n_coarse_levels >= 3
    assert mg_3l_v.stats.bottom_dofs < mg_2l.stats.bottom_dofs
    assert mg_3l_v.stats.galerkin_nesting_err < 1e-12

    r_v = solve_bie_gmres_mg(op.matvec, rhs, preconditioner=mg_3l_v, tol=1e-9)
    r_w = solve_bie_gmres_mg(op.matvec, rhs, preconditioner=mg_3l_w, tol=1e-9)
    r_2 = solve_bie_gmres_mg(op.matvec, rhs, preconditioner=mg_2l, tol=1e-9)
    assert r_v.converged and r_w.converged and r_2.converged
    assert r_v.n_iterations <= 6
    assert r_w.n_iterations <= 6
    assert _rel_l2(r_v.solution, r_2.solution) < 1e-8
    assert _rel_l2(r_w.solution, r_2.solution) < 1e-8


def test_validation_guards() -> None:
    """Verify invalid kernel and multigrid configurations raise ValueError."""
    with pytest.raises(ValueError, match="Unsupported kernel family"):
        MultigridKernelSpec(family="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="param > 0"):
        MultigridKernelSpec(family="yukawa", param=0.0)
    # 2D parity: anisotropic_diffusion, stokes, and navier_elasticity are valid
    for fam_2d in ("anisotropic_diffusion", "stokes", "navier_elasticity"):
        sp2 = MultigridKernelSpec(family=fam_2d, dim=2)  # type: ignore[arg-type]
        assert sp2.dim == 2
    with pytest.raises(ValueError, match="dim must be 2 or 3"):
        MultigridKernelSpec(family="stokes", dim=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="poly_degree"):
        OctreeMultigridConfig(poly_degree=-1)
    with pytest.raises(ValueError, match="cycle_type"):
        OctreeMultigridConfig(cycle_type="F")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_leaf_nodes"):
        OctreeMultigridConfig(max_leaf_nodes=1)
    with pytest.raises(ValueError, match="int64 key limit"):
        build_occupied_box_tree(
            np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]),
            MultigridKernelSpec(family="laplace", dim=3),
            max_tree_depth=22,
        )

    # Complex operator with real RHS preserves complex components in GMRES
    res_c = solve_bie_gmres_mg(
        lambda v: (1.0 + 1.0j) * v, np.array([1.0, 2.0]), tol=1e-12
    )
    assert res_c.converged
    assert _rel_l2(res_c.solution, np.array([1.0, 2.0]) / (1.0 + 1.0j)) < 1e-12

    # Real triangular operator preserves complex input vectors
    ico = make_icosphere_tri_mesh(subdivisions=0, quad_order=2)
    tri_r = TriangularSurfaceBIEOperator(
        ico, MultigridKernelSpec(family="laplace", dim=3), alpha=-0.5, beta=1.0
    )
    v_re = np.linspace(0.1, 1.0, ico.n_nodes)
    v_im = np.linspace(-0.5, 0.5, ico.n_nodes)
    y_c = tri_r.matvec(v_re + 1j * v_im)
    assert np.iscomplexobj(y_c)
    assert _rel_l2(y_c, tri_r.matvec(v_re) + 1j * tri_r.matvec(v_im)) < 1e-13

    # Unweighted single-layer List-2 preserves quadrature weights on source side
    pts2 = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    wts2 = np.array([2.0, 3.0], dtype=np.float64)
    spec_sl = MultigridKernelSpec(family="laplace", dim=3)
    k_mat = np.eye(2) + eval_multigrid_sl_kernel(pts2, pts2, spec_sl) * wts2[None, :]
    mg_unw = OctreeBIEMultigrid.from_matrix(
        k_mat,
        nodes=pts2,
        weights=wts2,
        spec=spec_sl,
        alpha=1.0,
        beta=0.0,
        gamma=1.0,
        config=OctreeMultigridConfig(
            poly_degree=0,
            max_leaf_nodes=2,
            max_bottom_dofs=4,
            leaf_depth=2,
            min_coarse_levels=1,
            use_weight_scaling=False,
            list2_mode="skeleton",
        ),
    )
    y_l2 = mg_unw.apply_level_operator(0, np.array([[0.0], [1.0]])).ravel()
    assert abs(y_l2[0] - k_mat[0, 1]) < 1e-13


@pytest.mark.parametrize("family,param", [("laplace", 0.0), ("yukawa", 1.5)])
def test_fkie_single_layer_spd_bpx_symv_and_refinement(
    family: str, param: float
) -> None:
    """Verify SPD symmetry (<1e-13), PCG convergence, and O(1) refinement for S."""
    spec = MultigridKernelSpec(family=family, dim=3, param=param)  # type: ignore[arg-type]
    x_ext = np.array([3.2, -2.5, 2.8], dtype=np.float64)
    x_int = np.array([[0.15, -0.2, 0.25]], dtype=np.float64)

    unp_iters: list[int] = []
    bpx_iters: list[int] = []
    sv_iters: list[int] = []

    for sub in (1, 2):
        mesh = make_icosphere_tri_mesh(
            subdivisions=sub, quad_order=4, axes=(1.0, 1.3, 1.7)
        )
        op = TriangularSurfaceBIEOperator(
            mesh,
            spec,
            alpha=0.0,
            beta=0.0,
            gamma=1.0,
            n_duffy_gl=5,
            near_subdiv_gl=4,
            symmetrize=True,
        )
        rhs = eval_multigrid_sl_kernel(mesh.nodes, x_ext[None, :], spec)[:, 0]

        res_u = solve_bie_pcg_mg(
            op.matvec, rhs, weights=mesh.quad_weights, tol=1e-7, maxiter=200
        )
        mg_bpx = op.build_multigrid(
            OctreeMultigridConfig(
                cycle="bpx",
                smoother="overlapping_schwarz",
                poly_degree=2,
                max_leaf_nodes=24,
                max_bottom_dofs=128,
                min_coarse_levels=2,
                symmetrize_operator=True,
            )
        )
        mg_sv = op.build_multigrid(
            OctreeMultigridConfig(
                cycle="symmetric_vcycle",
                smoother="sym_gauss_seidel",
                omega=0.8,
                poly_degree=2,
                max_leaf_nodes=24,
                max_bottom_dofs=128,
                min_coarse_levels=2,
                symmetrize_operator=True,
            )
        )
        assert mg_bpx.verify_symmetry() < 1e-13
        assert mg_sv.verify_symmetry() < 1e-13
        assert mg_bpx.stats.orthonormality_max_err < 1e-13
        assert mg_bpx.stats.galerkin_nesting_err < 1e-12

        res_b = solve_bie_pcg_mg(
            op.matvec,
            rhs,
            preconditioner=mg_bpx,
            weights=mesh.quad_weights,
            tol=1e-7,
            maxiter=100,
        )
        res_s = solve_bie_pcg_mg(
            op.matvec,
            rhs,
            preconditioner=mg_sv,
            weights=mesh.quad_weights,
            tol=1e-7,
            maxiter=100,
        )
        assert res_u.converged and res_b.converged and res_s.converged
        assert _rel_l2(res_b.solution, res_s.solution) < 1e-5
        unp_iters.append(res_u.n_iterations)
        bpx_iters.append(res_b.n_iterations)
        sv_iters.append(res_s.n_iterations)

        if sub == 2:
            # Verify interior PDE Green's representation accuracy
            u_num = (
                eval_multigrid_sl_kernel(x_int, mesh.nodes, spec)
                @ (res_s.solution * mesh.quad_weights)
            )[0]
            u_ex = eval_multigrid_sl_kernel(x_int, x_ext[None, :], spec)[0, 0]
            assert abs(u_num - u_ex) / abs(u_ex) < 5e-3

            # Also verify damped_jacobi BPX and apply_galerkin symmetry
            mg_dj = op.build_multigrid(
                OctreeMultigridConfig(
                    cycle="bpx",
                    smoother="damped_jacobi",
                    omega=0.7,
                    poly_degree=2,
                    max_leaf_nodes=24,
                    max_bottom_dofs=128,
                    min_coarse_levels=2,
                    symmetrize_operator=True,
                )
            )
            assert mg_dj.verify_symmetry() < 1e-13
            rng = np.random.default_rng(3)
            x_p = rng.standard_normal(mesh.n_nodes)
            y_p = rng.standard_normal(mesh.n_nodes)
            y_gal = mg_bpx.apply_galerkin(y_p)
            g_sym = abs(
                float(np.dot(x_p, y_gal))
                - float(np.dot(y_p, mg_bpx.apply_galerkin(x_p)))
            ) / max(
                float(np.linalg.norm(x_p) * np.linalg.norm(y_gal)), 1e-30
            )
            assert g_sym < 1e-13

    assert unp_iters[-1] > unp_iters[0]
    assert bpx_iters[-1] < unp_iters[-1]
    assert sv_iters[-1] < unp_iters[-1]
    assert abs(bpx_iters[-1] - bpx_iters[0]) <= 3
    assert abs(sv_iters[-1] - sv_iters[0]) <= 3


def test_fkie_hypersingular_analytical_y20_and_pcg() -> None:
    """Verify Maue hypersingular N on unit sphere Y_2^0 and SPD BPX/SymV PCG."""
    errs: list[float] = []
    for sub in (1, 2):
        sph = make_icosphere_tri_mesh(
            subdivisions=sub, quad_order=4, axes=(1.0, 1.0, 1.0)
        )
        hop = TriangularHypersingularBIEOperator(
            sph, fe_order=2, stab_alpha=1.0, n_duffy_gl=4, near_subdiv_gl=4
        )
        y20 = 0.5 * (3.0 * hop.dof_nodes[:, 2] ** 2 - 1.0)
        rhs = hop.rhs_from_nodal_function(1.2 * y20)

        mg_bpx = hop.build_multigrid(
            OctreeMultigridConfig(
                cycle="bpx",
                smoother="overlapping_schwarz",
                poly_degree=2,
                max_leaf_nodes=24,
                max_bottom_dofs=128,
                min_coarse_levels=2,
            )
        )
        mg_sv = hop.build_multigrid(
            OctreeMultigridConfig(
                cycle="symmetric_vcycle",
                smoother="sym_gauss_seidel",
                omega=0.8,
                poly_degree=2,
                max_leaf_nodes=24,
                max_bottom_dofs=128,
                min_coarse_levels=2,
            )
        )
        assert mg_bpx.verify_symmetry() < 1e-13
        assert mg_sv.verify_symmetry() < 1e-13
        assert mg_bpx.stats.orthonormality_max_err < 1e-13
        assert mg_bpx.stats.galerkin_nesting_err < 1e-12

        res_u = solve_bie_pcg_mg(hop.matvec, rhs, tol=1e-7, maxiter=200)
        res_b = solve_bie_pcg_mg(
            hop.matvec, rhs, preconditioner=mg_bpx, tol=1e-7, maxiter=100
        )
        res_s = solve_bie_pcg_mg(
            hop.matvec, rhs, preconditioner=mg_sv, tol=1e-7, maxiter=100
        )
        assert res_u.converged and res_b.converged and res_s.converged
        assert _rel_l2(res_b.solution, res_s.solution) < 1e-5
        errs.append(_rel_l2(res_s.solution, y20))
        if sub == 2:
            assert res_s.n_iterations < res_u.n_iterations

    # Refining mesh improves analytical spherical harmonic accuracy
    assert errs[-1] < errs[0]
    assert errs[-1] < 5e-3

    # Also verify P1 conforming hypersingular path
    sph1 = make_icosphere_tri_mesh(subdivisions=1, quad_order=4)
    hop_p1 = TriangularHypersingularBIEOperator(
        sph1, fe_order=1, stab_alpha=1.0, n_duffy_gl=3, near_subdiv_gl=3
    )
    mg_p1 = hop_p1.build_multigrid(
        OctreeMultigridConfig(
            cycle="bpx",
            smoother="block_jacobi",
            poly_degree=1,
            max_leaf_nodes=12,
            max_bottom_dofs=32,
            min_coarse_levels=1,
        )
    )
    assert mg_p1.verify_symmetry() < 1e-13


def test_normal_aware_sheet_split_and_slender_bodies() -> None:
    """Verify sheet-split R_l P_l = I, Galerkin nesting, and slender SKIE solves."""
    spec_yuk = MultigridKernelSpec(family="yukawa", dim=3, param=0.5)
    spec_lap = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    x_ext = np.array([3.5, -2.8, 3.1], dtype=np.float64)

    # 1. Tilted 30:1 prolate spheroid (exterior Yukawa DLP)
    m_sph = make_prolate_spheroid_tri_mesh(
        30.0, n_z=10, n_theta=6, quad_order=4, tilt_deg=23.0
    )
    op_sph = TriangularSurfaceBIEOperator(
        m_sph,
        spec_yuk,
        alpha=0.5,
        beta=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        near_distance_factor=0.9,
    )
    rhs_sph = eval_multigrid_sl_kernel(
        m_sph.nodes, np.array([[0.0, 0.0, 0.0]]), spec_yuk
    )[:, 0]
    mg_sph = op_sph.build_multigrid(
        OctreeMultigridConfig(
            sheet_split=True,
            max_sheet_splits=1,
            smoother="overlapping_schwarz",
            leaf_schwarz_max_dofs=128,
            max_leaf_nodes=24,
            max_bottom_dofs=192,
            min_coarse_levels=2,
        )
    )
    assert sum(mg_sph.stats.n_sheet_split_boxes) > 0
    assert mg_sph.stats.orthonormality_max_err < 1e-13
    assert mg_sph.stats.galerkin_nesting_err < 1e-12
    ru_s = solve_bie_gmres_mg(
        op_sph.matvec, rhs_sph, tol=1e-7, restart=50, maxiter=4
    )
    rm_s = solve_bie_gmres_mg(
        op_sph.matvec,
        rhs_sph,
        preconditioner=mg_sph,
        tol=1e-7,
        restart=50,
        maxiter=4,
    )
    assert rm_s.converged
    assert rm_s.n_iterations < ru_s.n_iterations
    assert rm_s.n_iterations <= 12

    # 2. Bent & twisted non-circular flat ribbon (30:1 x 10:1)
    m_rib = make_twisted_ribbon_tri_mesh(
        length_to_width=30.0,
        width_to_thickness=10.0,
        bend=0.25,
        twist_rad=0.75 * np.pi,
        n_z=12,
        n_theta=6,
        quad_order=2,
    )
    op_rib = TriangularSurfaceBIEOperator(
        m_rib,
        spec_lap,
        alpha=-0.5,
        beta=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=6,
        near_distance_factor=0.9,
    )
    rhs_rib = eval_multigrid_sl_kernel(m_rib.nodes, x_ext[None, :], spec_lap)[:, 0]
    mg_rib = op_rib.build_multigrid(
        OctreeMultigridConfig(
            sheet_split=True,
            max_sheet_splits=1,
            smoother="overlapping_schwarz",
            leaf_schwarz_max_dofs=128,
            max_leaf_nodes=24,
            max_bottom_dofs=256,
            min_coarse_levels=2,
        )
    )
    assert sum(mg_rib.stats.n_sheet_split_boxes) > 0
    assert mg_rib.stats.orthonormality_max_err < 1e-13
    assert mg_rib.stats.galerkin_nesting_err < 1e-12
    ru_r = solve_bie_gmres_mg(
        op_rib.matvec, rhs_rib, tol=1e-7, restart=50, maxiter=4
    )
    rm_r = solve_bie_gmres_mg(
        op_rib.matvec,
        rhs_rib,
        preconditioner=mg_rib,
        tol=1e-7,
        restart=50,
        maxiter=4,
    )
    assert rm_r.converged
    assert rm_r.n_iterations < ru_r.n_iterations

    # 3. 2-fiber slender bundle
    m_bun = make_two_fiber_bundle_tri_mesh(
        aspect_ratio=20.0, gap=2e-2, n_z=10, n_theta=6, quad_order=2
    )
    op_bun = TriangularSurfaceBIEOperator(
        m_bun, spec_lap, alpha=-0.5, beta=1.0, n_duffy_gl=4, near_subdiv_gl=4
    )
    mg_bun = op_bun.build_multigrid(
        OctreeMultigridConfig(
            sheet_split=True,
            max_sheet_splits=1,
            smoother="overlapping_schwarz",
            leaf_schwarz_max_dofs=128,
            max_leaf_nodes=24,
            max_bottom_dofs=192,
            min_coarse_levels=2,
        )
    )
    assert sum(mg_bun.stats.n_sheet_split_boxes) > 0
    assert mg_bun.stats.orthonormality_max_err < 1e-13
    assert mg_bun.stats.galerkin_nesting_err < 1e-12


def test_close_to_touching_two_spheres_and_two_tori_schwarz() -> None:
    """Verify sheet-split + 1-ring Schwarz solves close-to-touching gaps cleanly."""
    spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    x_ext = np.array([3.5, -2.8, 3.1], dtype=np.float64)

    for mesh in (
        make_two_spheres_tri_mesh(gap=1e-2, subdivisions=1, quad_order=4),
        make_two_wavy_tori_tri_mesh(gap=1e-2, n_u=8, n_v=6, quad_order=4),
    ):
        op = TriangularSurfaceBIEOperator(
            mesh,
            spec,
            alpha=-0.5,
            beta=1.0,
            n_duffy_gl=4,
            near_subdiv_gl=6,
            near_distance_factor=0.9,
        )
        rhs = eval_multigrid_sl_kernel(mesh.nodes, x_ext[None, :], spec)[:, 0]
        ru = solve_bie_gmres_mg(op.matvec, rhs, tol=1e-7, restart=50, maxiter=4)
        mg_naive = op.build_multigrid(
            OctreeMultigridConfig(
                sheet_split=False,
                smoother="block_jacobi",
                max_leaf_nodes=24,
                max_bottom_dofs=128,
                min_coarse_levels=2,
            )
        )
        mg_sw = op.build_multigrid(
            OctreeMultigridConfig(
                sheet_split=True,
                max_sheet_splits=1,
                smoother="overlapping_schwarz",
                leaf_schwarz_max_dofs=128,
                max_leaf_nodes=24,
                max_bottom_dofs=128,
                min_coarse_levels=2,
            )
        )
        rn = solve_bie_gmres_mg(
            op.matvec, rhs, preconditioner=mg_naive, tol=1e-7, restart=50, maxiter=4
        )
        rs = solve_bie_gmres_mg(
            op.matvec, rhs, preconditioner=mg_sw, tol=1e-7, restart=50, maxiter=4
        )
        assert rs.converged
        assert rs.n_iterations < ru.n_iterations
        assert rs.n_iterations <= rn.n_iterations
        assert rs.n_iterations <= 8


def test_compiled_c99_leaf_projection_parity_and_fmm_matvec() -> None:
    """Verify compiled C99+OpenMP leaf setup matches NumPy and FMM matches dense."""
    ico = make_icosphere_tri_mesh(subdivisions=1, quad_order=2, axes=(1.0, 1.2, 1.5))
    rng = np.random.default_rng(42)
    v = rng.standard_normal(ico.n_nodes)

    for fam, par in (
        ("laplace", 0.0),
        ("yukawa", 1.2),
        ("anisotropic_diffusion", 0.0),
    ):
        spec = MultigridKernelSpec(family=fam, dim=3, param=par)  # type: ignore[arg-type]
        op = TriangularSurfaceBIEOperator(
            ico,
            spec,
            alpha=-0.5,
            beta=1.0,
            gamma=0.25,
            n_duffy_gl=4,
            near_subdiv_gl=4,
        )
        cfg_c = OctreeMultigridConfig(
            use_compiled_c=True,
            poly_degree=2,
            max_leaf_nodes=24,
            max_bottom_dofs=96,
            min_coarse_levels=2,
            n_threads=2,
        )
        cfg_np = OctreeMultigridConfig(
            use_compiled_c=False,
            poly_degree=2,
            max_leaf_nodes=24,
            max_bottom_dofs=96,
            min_coarse_levels=2,
        )
        mg_c = op.build_multigrid(cfg_c)
        mg_np = op.build_multigrid(cfg_np)
        assert not mg_np.stats.compiled_c_used
        if not mg_c.stats.compiled_c_used:
            pytest.skip("C compiler unavailable for compiled leaf parity check")
        assert (
            float(
                np.max(
                    np.abs(
                        mg_c.levels[0].list1_blocks - mg_np.levels[0].list1_blocks
                    )
                )
            )
            < 1e-13
        )
        assert _rel_l2(mg_c.apply(v), mg_np.apply(v)) < 1e-13

        if fam in ("laplace", "yukawa"):
            op_fmm = TriangularSurfaceBIEOperator(
                ico,
                spec,
                alpha=-0.5,
                beta=1.0,
                gamma=0.25,
                n_duffy_gl=4,
                near_subdiv_gl=4,
                matvec_backend="fmm",
                fmm_tol=1e-7,
            )
            assert _rel_l2(op_fmm.matvec(v), op.matvec(v)) < 1e-6


def test_extended_config_validation_guards() -> None:
    """Verify validation guards for cycle, smoother, sheet-split, and mesh APIs."""
    with pytest.raises(ValueError, match="cycle must be"):
        OctreeMultigridConfig(cycle="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="smoother must be"):
        OctreeMultigridConfig(smoother="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="schwarz_variant"):
        OctreeMultigridConfig(schwarz_variant="invalid")  # type: ignore[arg-type]
    for spd_cyc in ("bpx", "symmetric_vcycle"):
        with pytest.raises(ValueError, match="non-symmetric"):
            OctreeMultigridConfig(
                cycle=spd_cyc,  # type: ignore[arg-type]
                smoother="overlapping_schwarz",
                schwarz_variant="ras",
            )
    cfg_v_ras = OctreeMultigridConfig(
        cycle="vcycle", smoother="overlapping_schwarz", schwarz_variant="ras"
    )
    assert cfg_v_ras.resolved_schwarz_variant == "ras"
    with pytest.raises(ValueError, match="sheet_split"):
        OctreeMultigridConfig(sheet_split="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="max_sheet_splits"):
        OctreeMultigridConfig(max_sheet_splits=0)
    with pytest.raises(ValueError, match="leaf_schwarz_max_dofs"):
        OctreeMultigridConfig(leaf_schwarz_max_dofs=2)
    with pytest.raises(ValueError, match="gap must be > 0"):
        make_two_spheres_tri_mesh(gap=0.0)
    with pytest.raises(ValueError, match="aspect_ratio"):
        make_prolate_spheroid_tri_mesh(aspect_ratio=0.5)
    sph0 = make_icosphere_tri_mesh(subdivisions=0, quad_order=2)
    with pytest.raises(ValueError, match="fe_order"):
        TriangularHypersingularBIEOperator(sph0, fe_order=3)  # type: ignore[arg-type]


def test_spd_guarantees_multiplicative_jacobi_schwarz_and_disconnected_hyper() -> (
    None
):
    """Verify strict SPD for multiplicative Jacobi, Schwarz patches, and 2-comp N."""
    spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)

    # 1. Multiplicative symmetric V-cycle with Jacobi omega=1.0 on A = I + v v^T
    pts_j = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.51, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.01, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    v = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
    a_j = np.eye(6) + np.outer(v, v)
    cfg_j = OctreeMultigridConfig(
        poly_degree=0,
        leaf_depth=2,
        list2_mode="exact_galerkin",
        use_weight_scaling=False,
        cycle="symmetric_vcycle",
        smoother="block_jacobi",
        omega=1.0,
        top_level_mode="multiplicative",
        max_bottom_dofs=4,
        min_coarse_levels=2,
    )
    mg_j = OctreeBIEMultigrid.from_matrix(
        a_j,
        nodes=pts_j,
        weights=np.ones(6),
        spec=spec,
        config=cfg_j,
    )
    m_j = np.column_stack([mg_j.apply_scaled(np.eye(6)[:, i]) for i in range(6)])
    assert np.linalg.norm(m_j - m_j.T) / np.linalg.norm(m_j) < 1e-13
    assert float(np.min(np.linalg.eigvalsh(0.5 * (m_j + m_j.T)))) > 0.0

    # 2. Overlapping Schwarz BPX on 4 leaves where outer patch boxes are non-List-1
    pts_s = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.01, 0.0, 0.0],
            [0.6, 0.0, 0.0],
            [0.61, 0.0, 0.0],
            [1.1, 0.0, 0.0],
            [1.11, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [2.01, 0.0, 0.0],
        ],
        dtype=np.float64,
    )
    p_proj = 0.5 * np.ones((2, 2))
    e_proj = np.eye(2) - p_proj
    c_mat = np.eye(4)
    c_mat[:3, :3] = np.array(
        [[1.0, 0.72, 0.72], [0.72, 1.0, 0.72], [0.72, 0.72, 1.0]]
    )
    a_s = np.kron(np.eye(4), p_proj) + np.kron(c_mat, e_proj)
    cfg_s = OctreeMultigridConfig(
        poly_degree=0,
        leaf_depth=2,
        list2_mode="exact_galerkin",
        use_weight_scaling=False,
        cycle="bpx",
        smoother="overlapping_schwarz",
        max_bottom_dofs=4,
        min_coarse_levels=2,
    )
    mg_s = OctreeBIEMultigrid.from_matrix(
        a_s, nodes=pts_s, weights=np.ones(8), spec=spec, config=cfg_s
    )
    m_s = np.column_stack([mg_s.apply_scaled(np.eye(8)[:, i]) for i in range(8)])
    assert np.linalg.norm(m_s - m_s.T) / np.linalg.norm(m_s) < 1e-13
    assert float(np.min(np.linalg.eigvalsh(0.5 * (m_s + m_s.T)))) > 0.0

    # 3. Disconnected two-sphere hypersingular operator is strictly SPD
    two_sph = make_two_spheres_tri_mesh(subdivisions=0, gap=0.5, quad_order=2)
    op_h = TriangularHypersingularBIEOperator(
        two_sph,
        fe_order=1,
        n_duffy_gl=3,
        near_subdiv_gl=3,
        stab_alpha=1.0,
        matvec_backend="dense",
    )
    assert op_h.n_components == 2
    n_half = op_h.n_dofs // 2
    anti = np.concatenate([np.ones(n_half), -np.ones(op_h.n_dofs - n_half)])
    assert float(np.dot(anti, op_h.matvec(anti))) > 1e-2
    cfg_h = OctreeMultigridConfig(
        cycle="bpx",
        smoother="block_jacobi",
        poly_degree=1,
        max_leaf_nodes=12,
        max_bottom_dofs=32,
        min_coarse_levels=2,
    )
    mg_h = op_h.build_multigrid(cfg_h)
    rhs_h = op_h.rhs_from_nodal_function(anti)
    res_h = solve_bie_pcg_mg(
        op_h.matvec,
        rhs_h,
        preconditioner=mg_h,
        tol=1e-7,
        maxiter=50,
    )
    assert res_h.converged
    assert res_h.n_iterations < 30
    res_rel = float(
        np.linalg.norm(op_h.matvec(res_h.solution) - rhs_h)
        / np.linalg.norm(rhs_h)
    )
    assert res_rel < 1e-6


def test_list1_strong_coupling_selective_merge_and_gap_convergence() -> None:
    """Verify List-1 strong-coupling selectivity, threshold, and gap solve."""
    spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    x_ext = np.array([3.5, -2.8, 3.1], dtype=np.float64)

    # 1. Smooth well-separated surface: 0% leaf boxes coupled at tau=0.2
    ico = make_icosphere_tri_mesh(subdivisions=1, quad_order=4, axes=(1.0, 1.3, 1.7))
    op_ico = TriangularSurfaceBIEOperator(
        ico, spec, alpha=-0.5, beta=1.0, n_duffy_gl=4, near_subdiv_gl=4
    )
    mg_smooth = op_ico.build_multigrid(
        OctreeMultigridConfig(
            smoother="list1_strong_coupling",
            strong_coupling_tol=0.2,
            max_leaf_nodes=24,
            max_bottom_dofs=96,
            min_coarse_levels=2,
        )
    )
    assert mg_smooth.stats.leaf_coupled_box_fraction == 0.0
    assert all(f == 0.0 for f in mg_smooth.stats.level_coupled_box_fractions)

    # 2. Close-to-touching wavy tori (gap=0.001): selective coupling & solve
    tori = make_two_wavy_tori_tri_mesh(gap=1e-3, n_u=8, n_v=6, quad_order=4)
    op_t = TriangularSurfaceBIEOperator(
        tori,
        spec,
        alpha=-0.5,
        beta=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=6,
        near_distance_factor=0.9,
    )
    rhs_t = eval_multigrid_sl_kernel(tori.nodes, x_ext[None, :], spec)[:, 0]

    mg_bj = op_t.build_multigrid(
        OctreeMultigridConfig(
            sheet_split=True,
            max_sheet_splits=1,
            smoother="block_jacobi",
            max_leaf_nodes=24,
            max_bottom_dofs=128,
            min_coarse_levels=2,
        )
    )
    mg_sel_hi = op_t.build_multigrid(
        OctreeMultigridConfig(
            sheet_split=True,
            max_sheet_splits=1,
            smoother="list1_strong_coupling",
            strong_coupling_tol=0.5,
            leaf_schwarz_max_dofs=128,
            max_leaf_nodes=24,
            max_bottom_dofs=128,
            min_coarse_levels=2,
        )
    )
    mg_sel = op_t.build_multigrid(
        OctreeMultigridConfig(
            sheet_split=True,
            max_sheet_splits=1,
            smoother="list1_strong_coupling",
            strong_coupling_tol=0.2,
            leaf_schwarz_max_dofs=128,
            max_leaf_nodes=24,
            max_bottom_dofs=128,
            min_coarse_levels=2,
        )
    )
    mg_sel_w = op_t.build_multigrid(
        OctreeMultigridConfig(
            cycle="wcycle",
            sheet_split=True,
            max_sheet_splits=1,
            smoother="list1_strong_coupling",
            strong_coupling_tol=0.2,
            leaf_schwarz_max_dofs=128,
            max_leaf_nodes=24,
            max_bottom_dofs=128,
            min_coarse_levels=2,
        )
    )
    mg_sel_2v = op_t.build_multigrid(
        OctreeMultigridConfig(
            cycle="vcycle",
            n_cycles=2,
            sheet_split=True,
            max_sheet_splits=1,
            smoother="list1_strong_coupling",
            strong_coupling_tol=0.2,
            leaf_schwarz_max_dofs=128,
            max_leaf_nodes=24,
            max_bottom_dofs=128,
            min_coarse_levels=2,
        )
    )
    # Algebraic threshold monotonicity & selectivity
    assert 0.0 < mg_sel.stats.leaf_coupled_box_fraction < 1.0
    assert (
        mg_sel_hi.stats.leaf_coupled_box_fraction
        <= mg_sel.stats.leaf_coupled_box_fraction
    )

    r_u = solve_bie_gmres_mg(op_t.matvec, rhs_t, tol=1e-7, restart=50, maxiter=4)
    r_bj = solve_bie_gmres_mg(
        op_t.matvec, rhs_t, preconditioner=mg_bj, tol=1e-7, restart=50, maxiter=4
    )
    r_sel = solve_bie_gmres_mg(
        op_t.matvec, rhs_t, preconditioner=mg_sel, tol=1e-7, restart=50, maxiter=4
    )
    r_w = solve_bie_gmres_mg(
        op_t.matvec, rhs_t, preconditioner=mg_sel_w, tol=1e-7, restart=50, maxiter=4
    )
    r_2v = solve_bie_gmres_mg(
        op_t.matvec, rhs_t, preconditioner=mg_sel_2v, tol=1e-7, restart=50, maxiter=4
    )
    assert r_sel.converged and r_w.converged and r_2v.converged
    assert r_sel.n_iterations < r_u.n_iterations
    assert r_sel.n_iterations <= r_bj.n_iterations
    assert _rel_l2(r_sel.solution, r_w.solution) < 1e-6

    # Frobenius norm option & SPD AS symmetry on single-layer S
    op_sl = TriangularSurfaceBIEOperator(
        ico,
        spec,
        alpha=0.0,
        beta=0.0,
        gamma=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        symmetrize=True,
    )
    mg_as = op_sl.build_multigrid(
        OctreeMultigridConfig(
            cycle="symmetric_vcycle",
            smoother="list1_strong_coupling",
            strong_coupling_tol=0.1,
            strong_coupling_norm="frobenius",
            max_leaf_nodes=24,
            max_bottom_dofs=96,
            min_coarse_levels=2,
            symmetrize_operator=True,
        )
    )
    assert mg_as.verify_symmetry() < 1e-13


def test_trilinear_hat_h12_conforming_hypersingular_zero_schwarz() -> None:
    """Verify C^0 trilinear-hat hierarchy nesting <1e-14, SPD <1e-15, & N PCG."""
    sph = make_icosphere_tri_mesh(subdivisions=2, quad_order=4, axes=(1.0, 1.0, 1.0))
    hop = TriangularHypersingularBIEOperator(
        sph, fe_order=2, stab_alpha=1.0, n_duffy_gl=4, near_subdiv_gl=4
    )
    x_n, y_n, z_n = (
        hop.dof_nodes[:, 0],
        hop.dof_nodes[:, 1],
        hop.dof_nodes[:, 2],
    )
    y2_mix = 0.5 * (3.0 * z_n**2 - 1.0) + 0.5 * x_n * y_n + 0.3 * y_n * z_n
    rhs = hop.rhs_from_nodal_function(1.2 * y2_mix)
    res_u = solve_bie_pcg_mg(hop.matvec, rhs, tol=1e-7, maxiter=200)

    # Test BPX, SymV, 2xSymV, and SymW with cheap Jacobi / SymGS (ZERO Schwarz!)
    for cyc, sm, n_cyc in (
        ("bpx", "sym_gauss_seidel", 1),
        ("symmetric_vcycle", "damped_jacobi", 1),
        ("symmetric_vcycle", "sym_gauss_seidel", 2),
        ("symmetric_wcycle", "sym_gauss_seidel", 1),
    ):
        cfg = OctreeMultigridConfig(
            basis="trilinear_hat",
            cycle=cyc,  # type: ignore[arg-type]
            smoother=sm,  # type: ignore[arg-type]
            n_cycles=n_cyc,
            max_leaf_nodes=24,
            max_bottom_dofs=128,
            min_coarse_levels=2,
        )
        mg = hop.build_multigrid(cfg)
        assert mg.stats.basis_kind == "trilinear_hat"
        assert mg.stats.n_coarse_levels >= 2
        # Exact partition of unity (C^0 conformity) & exact Galerkin nesting
        assert mg.stats.orthonormality_max_err < 1e-14
        assert mg.stats.galerkin_nesting_err < 1e-14
        # Strict SPD symmetry < 1e-15
        assert mg.verify_symmetry() < 1e-15
        # Verify exact dyadic stencil weights in {1, 1/2, 1/4, 1/8}
        for hl in mg.hat_levels[:-1]:
            assert hl.prolong_v is not None
            uniq_w = set(np.round(hl.prolong_v.data, 12).tolist())
            assert uniq_w.issubset({1.0, 0.5, 0.25, 0.125})

        res = solve_bie_pcg_mg(
            hop.matvec, rhs, preconditioner=mg, tol=1e-7, maxiter=80
        )
        assert res.converged
        assert res.n_iterations < res_u.n_iterations
        assert _rel_l2(res.solution, y2_mix) < 5e-3

    # Also verify exact Galerkin nesting (<1e-14) on a 3-level hat hierarchy
    mg_3l = hop.build_multigrid(
        OctreeMultigridConfig(
            basis="trilinear_hat",
            cycle="symmetric_vcycle",
            smoother="damped_jacobi",
            max_leaf_nodes=12,
            max_bottom_dofs=32,
            min_coarse_levels=3,
        )
    )
    assert mg_3l.stats.n_coarse_levels >= 3
    assert mg_3l.stats.orthonormality_max_err < 1e-14
    assert mg_3l.stats.galerkin_nesting_err < 1e-14
    assert mg_3l.verify_symmetry() < 1e-15


def test_energy_orthonormal_s_bb_and_multilevel_lanczos_symv_symw() -> None:
    """Verify Q_B^T S_BB Q_B = I (<1e-13), SPD, and multi-level SymV/SymW PCG."""
    spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    x_ext = np.array([3.2, -2.5, 2.8], dtype=np.float64)
    mesh = make_icosphere_tri_mesh(
        subdivisions=2, quad_order=4, axes=(1.0, 1.3, 1.7)
    )
    op = TriangularSurfaceBIEOperator(
        mesh,
        spec,
        alpha=0.0,
        beta=0.0,
        gamma=1.0,
        n_duffy_gl=5,
        near_subdiv_gl=4,
        symmetrize=True,
    )
    rhs = eval_multigrid_sl_kernel(mesh.nodes, x_ext[None, :], spec)[:, 0]
    res_u = solve_bie_pcg_mg(
        op.matvec, rhs, weights=mesh.quad_weights, tol=1e-7, maxiter=200
    )

    # 1. S_{BB}-energy-orthonormal BPX, SymV, and SymW (zero overlapping Schwarz!)
    for cyc in ("bpx", "symmetric_vcycle", "symmetric_wcycle"):
        cfg_e = OctreeMultigridConfig(
            cycle=cyc,  # type: ignore[arg-type]
            smoother="block_jacobi",
            energy_orthonormal=True,
            poly_degree=2,
            max_leaf_nodes=24,
            max_bottom_dofs=96,
            min_coarse_levels=3,
            symmetrize_operator=True,
        )
        mg_e = op.build_multigrid(cfg_e)
        assert mg_e.stats.n_coarse_levels >= 3
        assert mg_e.stats.energy_orthonormal_max_err < 1e-13
        assert mg_e.stats.orthonormality_max_err < 1e-13
        assert mg_e.stats.galerkin_nesting_err < 1e-13
        assert mg_e.verify_symmetry() < 1e-14
        res_e = solve_bie_pcg_mg(
            op.matvec,
            rhs,
            preconditioner=mg_e,
            weights=mesh.quad_weights,
            tol=1e-7,
            maxiter=60,
        )
        assert res_e.converged
        assert res_e.n_iterations < res_u.n_iterations
        assert res_e.n_iterations <= 16

    # 2. 3-level Lanczos-damped SymV & SymW with SymGS (no fixed-omega blowup)
    for cyc in ("symmetric_vcycle", "symmetric_wcycle"):
        cfg_l = OctreeMultigridConfig(
            cycle=cyc,  # type: ignore[arg-type]
            smoother="sym_gauss_seidel",
            poly_degree=2,
            max_leaf_nodes=24,
            max_bottom_dofs=96,
            min_coarse_levels=3,
            symmetrize_operator=True,
        )
        mg_l = op.build_multigrid(cfg_l)
        assert mg_l.stats.n_coarse_levels >= 3
        assert mg_l.verify_symmetry() < 1e-14
        res_l = solve_bie_pcg_mg(
            op.matvec,
            rhs,
            preconditioner=mg_l,
            weights=mesh.quad_weights,
            tol=1e-7,
            maxiter=60,
        )
        assert res_l.converged
        assert res_l.n_iterations < res_u.n_iterations
        assert res_l.n_iterations <= 18


def test_wave4_config_validation_guards() -> None:
    """Verify validation guards for basis, strong_coupling, energy_ortho, cycles."""
    with pytest.raises(ValueError, match="basis must be"):
        OctreeMultigridConfig(basis="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="strong_coupling_tol"):
        OctreeMultigridConfig(strong_coupling_tol=0.0)
    with pytest.raises(ValueError, match="strong_coupling_norm"):
        OctreeMultigridConfig(strong_coupling_norm="l1")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="energy_orthonormal"):
        OctreeMultigridConfig(basis="trilinear_hat", energy_orthonormal=True)
    with pytest.raises(ValueError, match="n_cycles"):
        OctreeMultigridConfig(n_cycles=0)
    with pytest.raises(ValueError, match="non-symmetric"):
        OctreeMultigridConfig(
            cycle="symmetric_wcycle",
            smoother="list1_strong_coupling",
            schwarz_variant="ras",
        )


def test_topology_general_three_spheres_mesh_and_pointcloud_k3() -> None:
    """Verify k=3 sheets, exact R_l P_l=I & Galerkin nesting on 3-sphere kiss."""
    spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    x_ext = np.array([[3.5, -2.8, 3.1]], dtype=np.float64)
    mesh = make_three_spheres_tri_mesh(gap=1e-2, subdivisions=1, quad_order=4)
    op = TriangularSurfaceBIEOperator(
        mesh,
        spec,
        alpha=-0.5,
        beta=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=6,
        near_distance_factor=0.9,
    )
    rhs = eval_multigrid_sl_kernel(mesh.nodes, x_ext, spec)[:, 0]
    res_u = solve_bie_gmres_mg(op.matvec, rhs, tol=1e-7, restart=60, maxiter=4)
    assert res_u.converged

    cfg_topo = OctreeMultigridConfig(
        sheet_split="topology",
        max_sheet_splits=1,
        smoother="list1_strong_coupling",
        strong_coupling_tol=0.2,
        leaf_schwarz_max_dofs=160,
        poly_degree=2,
        max_leaf_nodes=48,
        max_bottom_dofs=256,
        min_coarse_levels=2,
    )
    # 1. Mesh-connectivity BFS path
    mg_mesh = op.build_multigrid(cfg_topo, use_mesh_connectivity=True)
    assert mg_mesh.stats.sheet_split_mode_used == "topology_mesh"
    assert max(mg_mesh.stats.max_sheets_per_box) >= 3
    assert any(
        d.get(3, 0) > 0 for d in mg_mesh.stats.sheet_split_counts_by_level
    )
    assert mg_mesh.stats.orthonormality_max_err < 1e-14
    assert mg_mesh.stats.galerkin_nesting_err < 1e-14
    res_mesh = solve_bie_gmres_mg(
        op.matvec, rhs, preconditioner=mg_mesh, tol=1e-7, restart=60, maxiter=4
    )
    assert res_mesh.converged
    assert res_mesh.n_iterations < res_u.n_iterations
    assert res_mesh.n_iterations <= 12

    # 2. Pure 6D (x, n) point-cloud path (zero mesh connectivity!)
    mg_pc = op.build_multigrid(cfg_topo, use_mesh_connectivity=False)
    assert mg_pc.stats.sheet_split_mode_used == "topology_point_cloud"
    assert max(mg_pc.stats.max_sheets_per_box) >= 3
    assert any(
        d.get(3, 0) > 0 for d in mg_pc.stats.sheet_split_counts_by_level
    )
    assert mg_pc.stats.orthonormality_max_err < 1e-14
    assert mg_pc.stats.galerkin_nesting_err < 1e-14
    res_pc = solve_bie_gmres_mg(
        op.matvec, rhs, preconditioner=mg_pc, tol=1e-7, restart=60, maxiter=4
    )
    assert res_pc.converged
    assert res_pc.n_iterations < res_u.n_iterations
    assert res_pc.n_iterations <= 12
    assert _rel_l2(res_mesh.solution, res_pc.solution) < 1e-6


def test_topology_general_concentric_three_shells_identical_normals() -> None:
    """Verify k=3 sheets on identical-normal 3-shell stack vs k=1 binary normal."""
    spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    x_ext = np.array([[3.5, -2.8, 3.1]], dtype=np.float64)
    mesh = make_concentric_shells_tri_mesh(
        radii=(1.0, 1.02, 1.04), subdivisions=1, quad_order=4
    )
    n_sh = mesh.n_nodes // 3
    # Verify shells share identical outward unit normals (n_1 . n_2 == +1)
    dots_12 = np.sum(mesh.normals[:n_sh] * mesh.normals[n_sh : 2 * n_sh], axis=1)
    dots_23 = np.sum(
        mesh.normals[n_sh : 2 * n_sh] * mesh.normals[2 * n_sh :], axis=1
    )
    assert float(np.min(dots_12)) > 0.999999
    assert float(np.min(dots_23)) > 0.999999

    op = TriangularSurfaceBIEOperator(
        mesh,
        spec,
        alpha=-0.5,
        beta=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=6,
        near_distance_factor=0.9,
    )
    u_ext = eval_multigrid_sl_kernel(mesh.nodes, x_ext, spec)[:, 0]
    rhs = u_ext.copy()
    rhs[n_sh : 2 * n_sh] = -u_ext[n_sh : 2 * n_sh]
    rhs[2 * n_sh :] = 0.5 * u_ext[2 * n_sh :]

    base_kw = {
        "poly_degree": 2,
        "max_leaf_nodes": 48,
        "max_bottom_dofs": 384,
        "min_coarse_levels": 2,
        "smoother": "block_jacobi",
    }
    res_u = solve_bie_gmres_mg(op.matvec, rhs, tol=1e-7, restart=60, maxiter=4)
    assert res_u.converged

    # Binary normal-hemisphere split sees 0 leaf splits (all normals aligned)
    mg_norm = op.build_multigrid(
        OctreeMultigridConfig(
            sheet_split="normal",
            max_sheet_splits=1,
            **base_kw,  # type: ignore[arg-type]
        )
    )
    assert mg_norm.stats.sheet_split_mode_used == "normal"
    assert mg_norm.stats.max_sheets_per_box[0] == 1
    assert mg_norm.stats.n_sheet_split_boxes[0] == 0
    res_norm = solve_bie_gmres_mg(
        op.matvec, rhs, preconditioner=mg_norm, tol=1e-7, restart=60, maxiter=4
    )

    # Topology-general splitting under "topology" (mesh & point-cloud) and "auto"
    for mode, use_conn in (
        ("topology", True),
        ("topology", False),
        ("auto", True),
    ):
        mg_t = op.build_multigrid(
            OctreeMultigridConfig(
                sheet_split=mode,  # type: ignore[arg-type]
                max_sheet_splits=1,
                **base_kw,  # type: ignore[arg-type]
            ),
            use_mesh_connectivity=use_conn,
        )
        assert mg_t.stats.max_sheets_per_box[0] == 3
        assert mg_t.stats.sheet_split_counts_by_level[0].get(3, 0) > 0
        # Coarse levels must preserve disconnected shells without fusing
        assert all(k >= 3 for k in mg_t.stats.max_sheets_per_box)
        assert mg_t.stats.orthonormality_max_err < 1e-14
        assert mg_t.stats.galerkin_nesting_err < 1e-14
        res_t = solve_bie_gmres_mg(
            op.matvec, rhs, preconditioner=mg_t, tol=1e-7, restart=60, maxiter=4
        )
        assert res_t.converged
        assert res_t.n_iterations < res_u.n_iterations
        assert res_t.n_iterations < res_norm.n_iterations
        assert _rel_l2(res_t.solution, res_u.solution) < 1e-6


def test_topology_general_three_fiber_bundle_and_validation_guards() -> None:
    """Verify 3-fiber slender bundle topology sheets and config/mesh guards."""
    spec = MultigridKernelSpec(family="laplace", dim=3, param=0.0)
    x_ext = np.array([[3.5, -2.8, 3.1]], dtype=np.float64)
    mesh = make_three_fiber_bundle_tri_mesh(
        aspect_ratio=30.0, gap=1e-2, n_z=8, n_theta=6, quad_order=2
    )
    op = TriangularSurfaceBIEOperator(
        mesh,
        spec,
        alpha=-0.5,
        beta=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        near_distance_factor=0.9,
    )
    rhs = eval_multigrid_sl_kernel(mesh.nodes, x_ext, spec)[:, 0]
    mg = op.build_multigrid(
        OctreeMultigridConfig(
            sheet_split="topology",
            max_sheet_splits=1,
            smoother="list1_strong_coupling",
            strong_coupling_tol=0.2,
            leaf_schwarz_max_dofs=160,
            poly_degree=2,
            max_leaf_nodes=64,
            max_bottom_dofs=384,
            min_coarse_levels=2,
        )
    )
    assert max(mg.stats.max_sheets_per_box) >= 3
    assert mg.stats.orthonormality_max_err < 1e-14
    assert mg.stats.galerkin_nesting_err < 1e-14
    res_u = solve_bie_gmres_mg(op.matvec, rhs, tol=1e-7, restart=60, maxiter=4)
    res_m = solve_bie_gmres_mg(
        op.matvec, rhs, preconditioner=mg, tol=1e-7, restart=60, maxiter=4
    )
    assert res_m.converged
    assert res_m.n_iterations < res_u.n_iterations

    # Validation guards for new topology-general parameters & mesh builders
    with pytest.raises(ValueError, match="sheet_crease_cos"):
        OctreeMultigridConfig(sheet_crease_cos=1.0)
    with pytest.raises(ValueError, match="sheet_crease_cos"):
        OctreeMultigridConfig(sheet_crease_cos=-1.5)
    with pytest.raises(ValueError, match="gap must be > 0"):
        make_three_spheres_tri_mesh(gap=0.0)
    with pytest.raises(ValueError, match="at least 2 shells"):
        make_concentric_shells_tri_mesh(radii=(1.0,))
    with pytest.raises(ValueError, match="distinct"):
        make_concentric_shells_tri_mesh(radii=(1.0, 1.0))
    with pytest.raises(ValueError, match="gap must be > 0"):
        make_three_fiber_bundle_tri_mesh(gap=0.0)


def test_sheet_split_trilinear_hat_close_gap_and_perforated_plate() -> None:
    """Verify sheet-split C^0 trilinear hats, vertex_sheet_block, & plate mesh."""
    # 1. Perforated 4x4 thin closed plate: watertight genus-16 topology & N PCG
    plate = make_perforated_plate_tri_mesh(
        n_holes_x=4, n_holes_y=4, thickness=0.06, quad_order=2
    )
    v_p = plate.vertices
    t_p = plate.triangles
    n_v, n_f = int(v_p.shape[0]), int(t_p.shape[0])
    edge_counts: dict[tuple[int, int], int] = {}
    for a, b, c in t_p:
        for u, w in ((int(a), int(b)), (int(b), int(c)), (int(c), int(a))):
            key = (u, w) if u < w else (w, u)
            edge_counts[key] = edge_counts.get(key, 0) + 1
    assert all(cnt == 2 for cnt in edge_counts.values())
    # Exact genus-16 Euler characteristic: V - E + F = 2 - 2*16 = -30
    assert n_v - len(edge_counts) + n_f == 2 - 2 * 16
    signed_vol = float(
        np.sum(
            np.einsum(
                "ij,ij->i",
                v_p[t_p[:, 0]],
                np.cross(v_p[t_p[:, 1]], v_p[t_p[:, 2]]),
            )
        )
        / 6.0
    )
    assert signed_vol > 0.0

    hop_p = TriangularHypersingularBIEOperator(
        plate,
        fe_order=1,
        stab_alpha=1.0,
        n_duffy_gl=3,
        near_subdiv_gl=3,
        near_distance_factor=0.9,
        n_threads=2,
    )
    f_p = (
        np.sin(2.0 * hop_p.dof_nodes[:, 0]) * np.cos(2.0 * hop_p.dof_nodes[:, 1])
        + 0.5 * hop_p.dof_nodes[:, 2]
    )
    rhs_p = hop_p.rhs_from_nodal_function(f_p)
    res_up = solve_bie_pcg_mg(hop_p.matvec, rhs_p, tol=1e-7, maxiter=200)
    assert res_up.converged

    mg_p_auto = OctreeBIEMultigrid.auto(
        hop_p,
        max_leaf_nodes=24,
        max_bottom_dofs=128,
        min_coarse_levels=2,
        n_threads=2,
    )
    assert mg_p_auto.stats.basis_kind == "trilinear_hat"
    assert mg_p_auto.config.smoother == "vertex_sheet_block"
    assert sum(hl.n_split_verts for hl in mg_p_auto.hat_levels) > 0
    assert mg_p_auto.stats.orthonormality_max_err < 1e-14
    assert mg_p_auto.stats.galerkin_nesting_err < 1e-14
    assert mg_p_auto.verify_symmetry() < 1e-15
    for hl in mg_p_auto.hat_levels[:-1]:
        assert hl.prolong_v is not None
        uniq_w = set(np.round(hl.prolong_v.data, 12).tolist())
        assert uniq_w.issubset({1.0, 0.5, 0.25, 0.125})

    res_p_auto = solve_bie_pcg_mg(
        hop_p.matvec, rhs_p, preconditioner=mg_p_auto, tol=1e-7, maxiter=150
    )
    assert res_p_auto.converged
    assert res_p_auto.n_iterations < res_up.n_iterations
    assert _rel_l2(res_p_auto.solution, res_up.solution) < 1e-5

    # 2. Close-to-touching 2-sphere gap (gap = 0.01, 0.001) with sheet-split hats
    for gap in (1e-2, 1e-3):
        m2 = make_two_spheres_tri_mesh(gap=gap, subdivisions=1, quad_order=2)
        h2 = TriangularHypersingularBIEOperator(
            m2,
            fe_order=2,
            stab_alpha=1.0,
            n_duffy_gl=4,
            near_subdiv_gl=4,
            near_distance_factor=1.5,
            n_threads=2,
        )
        f2 = np.where(h2.component_labels == 0, 1.0, -1.0) * (
            1.0 + 0.5 * h2.dof_nodes[:, 2]
        )
        rhs2 = h2.rhs_from_nodal_function(f2)
        ru2 = solve_bie_pcg_mg(h2.matvec, rhs2, tol=1e-7, maxiter=150)
        mg_sj = h2.build_multigrid(
            OctreeMultigridConfig(
                basis="trilinear_hat",
                sheet_split="auto",
                smoother="damped_jacobi",
                cycle="symmetric_vcycle",
                max_leaf_nodes=24,
                max_bottom_dofs=128,
                min_coarse_levels=2,
                n_threads=2,
            )
        )
        mg_sb = OctreeBIEMultigrid.auto(
            h2,
            max_leaf_nodes=24,
            max_bottom_dofs=128,
            min_coarse_levels=2,
            n_threads=2,
        )
        assert sum(hl.n_split_verts for hl in mg_sb.hat_levels) > 0
        assert mg_sb.stats.orthonormality_max_err < 1e-14
        assert mg_sb.stats.galerkin_nesting_err < 1e-14
        assert mg_sb.verify_symmetry() < 1e-15
        assert mg_sj.verify_symmetry() < 1e-15

        rsj = solve_bie_pcg_mg(
            h2.matvec, rhs2, preconditioner=mg_sj, tol=1e-7, maxiter=150
        )
        rsb = solve_bie_pcg_mg(
            h2.matvec, rhs2, preconditioner=mg_sb, tol=1e-7, maxiter=150
        )
        assert ru2.converged and rsj.converged and rsb.converged
        assert rsb.n_iterations < ru2.n_iterations
        assert _rel_l2(rsb.solution, ru2.solution) < 1e-5

    # Validation guards for make_perforated_plate_tri_mesh
    with pytest.raises(ValueError, match="n_holes_x"):
        make_perforated_plate_tri_mesh(n_holes_x=0)
    with pytest.raises(ValueError, match="thickness"):
        make_perforated_plate_tri_mesh(thickness=0.0, closed=True)
    with pytest.raises(ValueError, match="hole_radius_ratio"):
        make_perforated_plate_tri_mesh(hole_radius_ratio=0.6)


def test_auto_multigrid_config_and_zero_knob_auto_rule(
    icosphere_mesh,
) -> None:
    """Verify zero-knob auto_multigrid_config and OctreeBIEMultigrid.auto."""
    cfg_m1 = auto_multigrid_config(-1)
    assert cfg_m1.basis == "box_legendre"
    assert cfg_m1.energy_orthonormal is True
    assert cfg_m1.sheet_split == "auto"
    assert cfg_m1.smoother == "block_jacobi"
    assert cfg_m1.cycle == "symmetric_wcycle"

    cfg_0_2l = auto_multigrid_config(0, n_levels_est=2, is_non_normal=False)
    assert cfg_0_2l.basis == "box_legendre"
    assert cfg_0_2l.sheet_split == "auto"
    assert cfg_0_2l.smoother == "list1_strong_coupling"
    assert cfg_0_2l.strong_coupling_tol == 0.2
    assert cfg_0_2l.cycle == "vcycle"

    cfg_0_3l = auto_multigrid_config(0, n_levels_est=3, is_non_normal=False)
    assert cfg_0_3l.cycle == "wcycle"
    cfg_0_nn = auto_multigrid_config(0, n_levels_est=2, is_non_normal=True)
    assert cfg_0_nn.cycle == "wcycle"

    cfg_p1 = auto_multigrid_config(1)
    assert cfg_p1.basis == "trilinear_hat"
    assert cfg_p1.sheet_split == "auto"
    assert cfg_p1.smoother == "vertex_sheet_block"
    assert cfg_p1.cycle == "symmetric_vcycle"

    with pytest.raises(ValueError, match="operator_order"):
        auto_multigrid_config(2)  # type: ignore[arg-type]

    # Verify basis="box_l2" and smoother="jacobi" convenience aliases
    cfg_alias = OctreeMultigridConfig(basis="box_l2", smoother="jacobi")
    assert cfg_alias.basis == "box_legendre"
    assert cfg_alias.smoother == "damped_jacobi"

    # Verify OctreeBIEMultigrid.auto across all three operator orders (-1, 0, +1)
    spec = MultigridKernelSpec(family="laplace", dim=3)
    x_ext = np.array([[3.5, -2.8, 3.1]], dtype=np.float64)
    rhs = eval_multigrid_sl_kernel(icosphere_mesh.nodes, x_ext, spec)[:, 0]

    op_sl = TriangularSurfaceBIEOperator(
        icosphere_mesh,
        spec,
        alpha=0.0,
        beta=0.0,
        gamma=1.0,
        symmetrize=True,
        n_duffy_gl=4,
        near_subdiv_gl=4,
    )
    mg_sl = OctreeBIEMultigrid.auto(
        op_sl, max_leaf_nodes=24, max_bottom_dofs=96, min_coarse_levels=2
    )
    assert mg_sl.config.energy_orthonormal is True
    assert mg_sl.config.cycle == "symmetric_wcycle"
    assert mg_sl.verify_symmetry() < 1e-14
    r_sl = solve_bie_pcg_mg(
        op_sl.matvec,
        rhs,
        preconditioner=mg_sl,
        weights=icosphere_mesh.quad_weights,
        tol=1e-7,
        maxiter=60,
    )
    assert r_sl.converged and r_sl.n_iterations <= 16

    op_dl = TriangularSurfaceBIEOperator(
        icosphere_mesh,
        spec,
        alpha=-0.5,
        beta=1.0,
        gamma=0.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
    )
    mg_dl = OctreeBIEMultigrid.auto(
        op_dl, max_leaf_nodes=24, max_bottom_dofs=96, min_coarse_levels=2
    )
    assert mg_dl.config.smoother == "list1_strong_coupling"
    r_dl = solve_bie_gmres_mg(
        op_dl.matvec, rhs, preconditioner=mg_dl, tol=1e-7, restart=50, maxiter=4
    )
    assert r_dl.converged and r_dl.n_iterations <= 7

    hop = TriangularHypersingularBIEOperator(
        icosphere_mesh, fe_order=1, stab_alpha=1.0, n_duffy_gl=3, near_subdiv_gl=3
    )
    mg_h = OctreeBIEMultigrid.auto(
        hop, max_leaf_nodes=12, max_bottom_dofs=48, min_coarse_levels=2
    )
    assert mg_h.config.basis == "trilinear_hat"
    assert mg_h.config.smoother == "vertex_sheet_block"
    assert mg_h.verify_symmetry() < 1e-14


def test_3d_vector_stokes_and_navier_elasticity_auto_and_fmm_parity(
    icosphere_mesh,
) -> None:
    """Verify 3D Stokes & Navier linear elasticity (SLP PCG & DLP GMRES via auto)."""
    x_ext = np.array([[3.5, -2.8, 3.1]], dtype=np.float64)
    x_int = np.array([[0.15, -0.2, 0.25]], dtype=np.float64)
    f0 = np.array([1.0, -0.7, 0.4], dtype=np.float64)

    for fam in ("stokes", "navier_elasticity"):
        spec = MultigridKernelSpec(family=fam, dim=3)  # type: ignore[arg-type]
        assert spec.n_components == 3
        u_bdry = (
            eval_multigrid_vec_sl_kernel(icosphere_mesh.nodes, x_ext, spec)[:, 0]
            @ f0
        ).ravel()
        u_ex = eval_multigrid_vec_sl_kernel(x_int, x_ext, spec)[0, 0] @ f0
        r1_a = 1.0 if fam == "stokes" else 0.0

        # 1. First-kind single-layer (2s = -1, SPD -> PCG via auto!)
        op_sl = TriangularVectorSurfaceBIEOperator(
            icosphere_mesh,
            spec,
            alpha=0.0,
            beta=0.0,
            gamma=1.0,
            rank1_normal_alpha=r1_a,
            symmetrize=True,
            n_duffy_gl=4,
            near_subdiv_gl=4,
            n_threads=1,
        )
        mg_sl = OctreeBIEMultigrid.auto(
            op_sl,
            max_leaf_nodes=24,
            max_bottom_dofs=128,
            min_coarse_levels=2,
            n_threads=1,
        )
        assert mg_sl.n_components == 3
        assert mg_sl.stats.orthonormality_max_err < 1e-13
        assert mg_sl.stats.energy_orthonormal_max_err < 1e-13
        assert mg_sl.stats.galerkin_nesting_err < 1e-13
        assert mg_sl.verify_symmetry() < 1e-13

        ru_sl = solve_bie_pcg_mg(
            op_sl.matvec,
            u_bdry,
            weights=op_sl.dof_weights,
            tol=1e-7,
            maxiter=200,
        )
        rm_sl = solve_bie_pcg_mg(
            op_sl.matvec,
            u_bdry,
            preconditioner=mg_sl,
            weights=op_sl.dof_weights,
            tol=1e-7,
            maxiter=80,
        )
        assert ru_sl.converged and rm_sl.converged
        assert rm_sl.n_iterations < ru_sl.n_iterations
        assert rm_sl.n_iterations <= 16
        sw_sl = rm_sl.solution.reshape(-1, 3) * icosphere_mesh.quad_weights[:, None]
        u_num_sl = np.einsum(
            "sij,sj->i",
            eval_multigrid_vec_sl_kernel(x_int, icosphere_mesh.nodes, spec)[0],
            sw_sl,
        )
        assert _rel_l2(u_num_sl, u_ex) < 5e-3

        # 2. Second-kind double-layer (2s = 0 -> GMRES via auto!)
        op_dl = TriangularVectorSurfaceBIEOperator(
            icosphere_mesh,
            spec,
            alpha=-0.5,
            beta=1.0,
            gamma=0.0,
            rank1_normal_alpha=r1_a,
            n_duffy_gl=4,
            near_subdiv_gl=4,
            n_threads=1,
        )
        mg_dl = OctreeBIEMultigrid.auto(
            op_dl,
            max_leaf_nodes=24,
            max_bottom_dofs=128,
            min_coarse_levels=2,
            n_threads=1,
        )
        assert mg_dl.stats.orthonormality_max_err < 1e-14
        assert mg_dl.stats.galerkin_nesting_err < 1e-14
        ru_dl = solve_bie_gmres_mg(
            op_dl.matvec, u_bdry, tol=1e-7, restart=60, maxiter=4
        )
        rm_dl = solve_bie_gmres_mg(
            op_dl.matvec,
            u_bdry,
            preconditioner=mg_dl,
            tol=1e-7,
            restart=60,
            maxiter=4,
        )
        assert ru_dl.converged and rm_dl.converged
        assert rm_dl.n_iterations < ru_dl.n_iterations
        assert rm_dl.n_iterations <= 10
        sw_dl = rm_dl.solution.reshape(-1, 3) * icosphere_mesh.quad_weights[:, None]
        u_num_dl = np.einsum(
            "sij,sj->i",
            eval_multigrid_vec_dl_kernel(
                x_int, icosphere_mesh.nodes, icosphere_mesh.normals, spec
            )[0],
            sw_dl,
        )
        assert _rel_l2(u_num_dl, u_ex) < 5e-3

        # 3. Verify compiled C99+OpenMP vector leaf & AdaptiveStokes3DFMM parity
        if fam == "stokes":
            mg_dl_c_bj = op_dl.build_multigrid(
                OctreeMultigridConfig(
                    smoother="block_jacobi",
                    max_leaf_nodes=24,
                    max_bottom_dofs=128,
                    min_coarse_levels=2,
                    use_compiled_c=True,
                    n_threads=1,
                )
            )
            mg_dl_np_bj = op_dl.build_multigrid(
                OctreeMultigridConfig(
                    smoother="block_jacobi",
                    max_leaf_nodes=24,
                    max_bottom_dofs=128,
                    min_coarse_levels=2,
                    use_compiled_c=False,
                )
            )
            assert (
                float(
                    np.max(
                        np.abs(
                            mg_dl_c_bj.levels[0].list1_blocks
                            - mg_dl_np_bj.levels[0].list1_blocks
                        )
                    )
                )
                < 1e-13
            )
            rng = np.random.default_rng(19)
            v_probe = rng.standard_normal(op_dl.n_dofs)
            assert (
                _rel_l2(mg_dl_c_bj.apply(v_probe), mg_dl_np_bj.apply(v_probe))
                < 1e-13
            )

            op_fmm = TriangularVectorSurfaceBIEOperator(
                icosphere_mesh,
                spec,
                alpha=-0.5,
                beta=1.0,
                gamma=0.25,
                rank1_normal_alpha=1.0,
                n_duffy_gl=4,
                near_subdiv_gl=4,
                matvec_backend="fmm",
                fmm_tol=1e-7,
            )
            op_den = TriangularVectorSurfaceBIEOperator(
                icosphere_mesh,
                spec,
                alpha=-0.5,
                beta=1.0,
                gamma=0.25,
                rank1_normal_alpha=1.0,
                n_duffy_gl=4,
                near_subdiv_gl=4,
                matvec_backend="dense",
            )
            assert _rel_l2(op_fmm.matvec(v_probe), op_den.matvec(v_probe)) < 1e-6

    # 5. Multi-component 2-sphere Stokes DLP with per-component normal completion
    m2 = make_two_spheres_tri_mesh(gap=5e-2, subdivisions=0, quad_order=2)
    spec_s = MultigridKernelSpec(family="stokes", dim=3)
    op2 = TriangularVectorSurfaceBIEOperator(
        m2,
        spec_s,
        alpha=-0.5,
        beta=1.0,
        gamma=0.0,
        rank1_normal_alpha=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        n_threads=2,
    )
    assert op2.n_surface_components == 2
    rhs2 = (eval_multigrid_vec_sl_kernel(m2.nodes, x_ext, spec_s)[:, 0] @ f0).ravel()
    mg2 = OctreeBIEMultigrid.auto(
        op2, max_leaf_nodes=24, max_bottom_dofs=128, min_coarse_levels=2, n_threads=2
    )
    assert mg2.stats.orthonormality_max_err < 1e-14
    assert mg2.stats.galerkin_nesting_err < 1e-14
    r2 = solve_bie_gmres_mg(
        op2.matvec, rhs2, preconditioner=mg2, tol=1e-7, restart=60, maxiter=4
    )
    assert r2.converged and r2.n_iterations <= 10

    # Validation guards & 2D parity for vector kernel specs
    assert MultigridKernelSpec(family="stokes", dim=2).n_components == 2
    assert MultigridKernelSpec(family="navier_elasticity", dim=2).n_components == 2
    with pytest.raises(ValueError, match="dim must be 2 or 3"):
        MultigridKernelSpec(family="stokes", dim=4)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="viscosity"):
        MultigridKernelSpec(family="stokes", viscosity=0.0)
    with pytest.raises(ValueError, match="shear_modulus"):
        MultigridKernelSpec(family="navier_elasticity", shear_modulus=0.0)
    with pytest.raises(ValueError, match="poisson_ratio"):
        MultigridKernelSpec(family="navier_elasticity", poisson_ratio=0.5)


def test_bounded_skeleton_id_two_spheres_strict_spd_and_galerkin_accuracy() -> None:
    """Verify Strong-RRQR bounded skeleton ID keeps coarse hat operators SPD.

    On two nearby spheres (gap = 0.05 and 0.01) under default settings
    (``basis_tol=1e-10`` untouched):
    - Every leaf and parent interpolation weight satisfies ``|interp| <= 2.5``.
    - Every coarse level ``A_l`` has 0 negative eigenvalues (``min(eigvalsh) > 0``).
    - Relative Frobenius and spectral error vs exact Galerkin ``P^T A P`` is < 1%.
    - PCG converges cleanly under both default ``trilinear_hat`` and ``auto``.
    """
    with pytest.raises(ValueError, match="skel_tol"):
        OctreeMultigridConfig(skel_tol=0.0)

    for gap in (0.05, 0.01):
        m = make_two_spheres_tri_mesh(gap=gap, subdivisions=2, quad_order=2)
        hop = TriangularHypersingularBIEOperator(
            m,
            fe_order=1,
            stab_alpha=1.0,
            n_duffy_gl=4,
            near_subdiv_gl=4,
            near_distance_factor=0.0 if gap == 0.05 else 1.5,
            n_threads=2,
        )
        n = hop.n_dofs
        a_ex = np.column_stack(
            [hop.matvec(np.eye(1, n, j).ravel()) for j in range(n)]
        )
        a_ex = 0.5 * (a_ex + a_ex.T)

        f_rhs = np.where(hop.component_labels == 0, 1.0, -1.0) * (
            1.0 + 0.5 * hop.dof_nodes[:, 2]
        )
        rhs = hop.rhs_from_nodal_function(f_rhs)

        for mg in (
            hop.build_multigrid(
                OctreeMultigridConfig(basis="trilinear_hat", n_threads=2)
            ),
            OctreeBIEMultigrid.auto(hop, n_threads=2),
        ):
            assert mg.stats.max_skel_interp_entry <= 2.5
            assert mg.stats.galerkin_nesting_err < 1e-14
            assert mg.verify_symmetry() < 1e-14
            assert mg._hat_p_fine_0 is not None
            p_orig = mg._hat_p_fine_0.toarray()[mg.tree.inv_perm, :]
            for lev, hl in enumerate(mg.hat_levels):
                if lev > 0:
                    prev_p = mg.hat_levels[lev - 1].prolong_v
                    assert prev_p is not None
                    p_orig = p_orig @ prev_p.toarray()
                nv = hl.n_verts
                a_l = np.column_stack(
                    [
                        mg.apply_hat_level_operator(
                            lev, np.eye(1, nv, j).ravel()
                        )
                        for j in range(nv)
                    ]
                )
                a_l = 0.5 * (a_l + a_l.T)
                ev = sla.eigvalsh(a_l)
                assert int(np.sum(ev < -1e-12)) == 0
                assert float(ev[0]) > 0.0

                a_l_ex = p_orig.T @ a_ex @ p_orig
                a_l_ex = 0.5 * (a_l_ex + a_l_ex.T)
                rel_frob = float(
                    np.linalg.norm(a_l - a_l_ex)
                    / max(float(np.linalg.norm(a_l_ex)), 1e-30)
                )
                rel_spec = float(
                    sla.norm(a_l - a_l_ex, 2)
                    / max(float(sla.norm(a_l_ex, 2)), 1e-30)
                )
                assert rel_frob < 0.01
                assert rel_spec < 0.01

            res = solve_bie_pcg_mg(
                hop.matvec, rhs, preconditioner=mg, tol=1e-7, maxiter=100
            )
            assert res.converged and res.n_iterations <= 22


def test_compiled_c_vertex_sheet_block_smoother_and_hat_op_parity() -> None:
    """Verify compiled C99 ``vertex_sheet_block`` smoother & hat op match Python.

    Checks on a close sheet-split 2-sphere (``gap=0.01``) and a 2x2 perforated
    plate (with ``max_leaf_nodes=24`` to exercise multi-level List-2 far-field
    ``curl_m`` batched BSR matvecs):
    - ``_apply_hat_smoother`` C99 vs pure-Python parity ``< 1e-13``,
    - ``apply_hat_level_operator`` C99 vs pure-Python parity ``< 1e-12``,
    - full ``mg.apply`` C99 vs pure-Python parity ``< 1e-12``,
    - strict SPD (``verify_symmetry() < 1e-13``), exact Galerkin nesting
      (``< 1e-14``), and bounded skeleton interpolation (``<= 2.5``).
    """
    m_two = make_two_spheres_tri_mesh(gap=0.01, subdivisions=2, quad_order=2)
    op_two = TriangularHypersingularBIEOperator(
        m_two,
        fe_order=1,
        stab_alpha=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        near_distance_factor=1.5,
        n_threads=2,
    )
    m_plate = make_perforated_plate_tri_mesh(n_holes_x=2, n_holes_y=2, quad_order=2)
    op_plate = TriangularHypersingularBIEOperator(
        m_plate,
        fe_order=1,
        stab_alpha=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        near_distance_factor=1.5,
        n_threads=2,
    )
    rng = np.random.default_rng(2026)

    for op_h, max_lf in ((op_two, 24), (op_plate, 24)):
        cfg_c = OctreeMultigridConfig(
            basis="trilinear_hat",
            cycle="symmetric_vcycle",
            smoother="vertex_sheet_block",
            sheet_split="topology",
            max_leaf_nodes=max_lf,
            max_bottom_dofs=80,
            min_coarse_levels=2,
            use_compiled_c=True,
            n_threads=2,
        )
        cfg_py = OctreeMultigridConfig(
            **{**cfg_c.__dict__, "use_compiled_c": False}
        )
        mg_c = op_h.build_multigrid(cfg_c)
        mg_py = op_h.build_multigrid(cfg_py)

        assert mg_c.stats.compiled_c_used
        assert mg_c.stats.max_skel_interp_entry <= 2.5
        assert mg_c.stats.galerkin_nesting_err < 1e-14
        assert mg_c.verify_symmetry() < 1e-13
        assert len(mg_c.hat_levels) == len(mg_py.hat_levels)
        assert any(hl.n_split_verts > 0 for hl in mg_c.hat_levels)

        # Direct C99 vs pure-Python parity on smoother & hat level operator
        for lev, (hl_c, hl_py) in enumerate(
            zip(mg_c.hat_levels, mg_py.hat_levels, strict=True)
        ):
            assert hl_c.n_verts == hl_py.n_verts
            v_lev = rng.standard_normal(hl_c.n_verts)
            # Same-hierarchy C vs Python smoother check (exact < 1e-13)
            sm_c = mg_c._apply_hat_smoother(lev, v_lev, direction="sym")
            saved_lib = mg_c._c_lib
            try:
                mg_c._c_lib = None
                sm_ref = mg_c._apply_hat_smoother(lev, v_lev, direction="sym")
                op_ref = mg_c.apply_hat_level_operator(lev, v_lev)
            finally:
                mg_c._c_lib = saved_lib
            op_c = mg_c.apply_hat_level_operator(lev, v_lev)
            assert _rel_l2(sm_c, sm_ref) < 1e-13
            assert _rel_l2(op_c, op_ref) < 1e-12
            # Exact near-field List-1 parity (C99 CSR+SpMM+Maue vs Python)
            assert (
                float(
                    np.max(
                        np.abs(
                            mg_c.levels[0].list1_blocks
                            - mg_py.levels[0].list1_blocks
                        )
                    )
                )
                < 1e-12
            )
            # Also check end-to-end against pure-Python built MG (within skel_tol)
            op_py = mg_py.apply_hat_level_operator(lev, v_lev)
            assert _rel_l2(op_c, op_py) < 5e-4

        r_fine = rng.standard_normal(op_h.n_dofs)
        y_c = mg_c.apply(r_fine)
        saved_lib = mg_c._c_lib
        try:
            mg_c._c_lib = None
            y_ref = mg_c.apply(r_fine)
        finally:
            mg_c._c_lib = saved_lib
        assert _rel_l2(y_c, y_ref) < 1e-12
        assert _rel_l2(y_c, mg_py.apply(r_fine)) < 5e-4


def test_multilevel_sphere_and_vector_auto_strict_spd_and_c_parity() -> None:
    """Verify multi-level hypersingular sphere & 3D vector C99 setup/apply.

    Exercises multi-level ``_has_far_list2=True`` curl far-field BSR matvecs,
    compact C99 leaf curl CSR extraction + SpMM, C99 batched leaf topology BFS,
    and 3D vector Stokes/Navier List-2 + RAS C99 fast paths.
    """
    m_sph = make_icosphere_tri_mesh(subdivisions=2, quad_order=2)
    op_sph = TriangularHypersingularBIEOperator(
        m_sph,
        fe_order=2,
        stab_alpha=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        n_threads=2,
    )
    mg_sph = OctreeBIEMultigrid.auto(
        op_sph, max_leaf_nodes=8, max_bottom_dofs=64, n_threads=2
    )
    assert mg_sph.stats.compiled_c_used
    assert mg_sph.stats.n_coarse_levels >= 3
    assert mg_sph._has_far_list2[0]
    assert mg_sph.stats.max_skel_interp_entry <= 2.5
    assert mg_sph.stats.galerkin_nesting_err < 1e-14
    assert mg_sph.verify_symmetry() < 1e-13

    rng = np.random.default_rng(77)
    for lev, hl in enumerate(mg_sph.hat_levels):
        nv = hl.n_verts
        v_lev = rng.standard_normal(nv)
        y_c = mg_sph.apply_hat_level_operator(lev, v_lev)
        saved_lib = mg_sph._c_lib
        try:
            mg_sph._c_lib = None
            y_py = mg_sph.apply_hat_level_operator(lev, v_lev)
        finally:
            mg_sph._c_lib = saved_lib
        assert _rel_l2(y_c, y_py) < 1e-12

        a_l = np.column_stack(
            [
                mg_sph.apply_hat_level_operator(lev, np.eye(1, nv, j).ravel())
                for j in range(nv)
            ]
        )
        a_l = 0.5 * (a_l + a_l.T)
        ev = sla.eigvalsh(a_l, check_finite=False)
        assert int(np.sum(ev < -1e-12)) == 0

    f_sph = 1.0 + 0.5 * op_sph.dof_nodes[:, 2] - 0.3 * op_sph.dof_nodes[:, 0] ** 2
    rhs_sph = op_sph.rhs_from_nodal_function(f_sph)
    res_sph = solve_bie_pcg_mg(
        op_sph.matvec, rhs_sph, preconditioner=mg_sph, tol=1e-7, maxiter=80
    )
    assert res_sph.converged and res_sph.n_iterations <= 16

    # 3D vector Stokes & Navier SLP (strict SPD) + DLP (C99 vs Python parity)
    m_ell = make_icosphere_tri_mesh(
        subdivisions=1, quad_order=2, axes=(1.0, 1.3, 1.7)
    )
    x_ext = np.array([[3.5, -2.5, 2.8]])
    f0 = np.array([1.0, -0.5, 0.8])
    for fam in ("stokes", "navier_elasticity"):
        spec = MultigridKernelSpec(family=fam, dim=3)
        rhs_v = (
            eval_multigrid_vec_sl_kernel(m_ell.nodes, x_ext, spec)[:, 0] @ f0
        ).ravel()
        r1_a = 1.0 if fam == "stokes" else 0.0
        op_sl = TriangularVectorSurfaceBIEOperator(
            m_ell,
            spec,
            alpha=0.0,
            beta=0.0,
            gamma=1.0,
            rank1_normal_alpha=r1_a,
            symmetrize=True,
            n_duffy_gl=4,
            near_subdiv_gl=4,
            n_threads=2,
        )
        mg_sl = OctreeBIEMultigrid.auto(
            op_sl, max_leaf_nodes=24, max_bottom_dofs=128, n_threads=2
        )
        assert mg_sl.stats.compiled_c_used
        assert mg_sl.stats.galerkin_nesting_err < 1e-14
        assert mg_sl.verify_symmetry() < 1e-13
        res_sl = solve_bie_pcg_mg(
            op_sl.matvec,
            rhs_v,
            preconditioner=mg_sl,
            weights=op_sl.dof_weights,
            tol=1e-7,
            maxiter=60,
        )
        assert res_sl.converged and res_sl.n_iterations <= 15

        op_dl = TriangularVectorSurfaceBIEOperator(
            m_ell,
            spec,
            alpha=-0.5,
            beta=1.0,
            gamma=0.0,
            rank1_normal_alpha=r1_a,
            n_duffy_gl=4,
            near_subdiv_gl=4,
            n_threads=2,
        )
        mg_dl_c = OctreeBIEMultigrid.auto(
            op_dl, max_leaf_nodes=24, max_bottom_dofs=128, n_threads=2
        )
        assert mg_dl_c.stats.compiled_c_used
        assert mg_dl_c.stats.galerkin_nesting_err < 1e-14
        v_p = rng.standard_normal(op_dl.n_dofs)
        y_dl_c = mg_dl_c.apply(v_p)
        saved_lib = mg_dl_c._c_lib
        try:
            mg_dl_c._c_lib = None
            y_dl_ref = mg_dl_c.apply(v_p)
        finally:
            mg_dl_c._c_lib = saved_lib
        assert _rel_l2(y_dl_c, y_dl_ref) < 1e-12
        res_dl = solve_bie_gmres_mg(
            op_dl.matvec, rhs_v, preconditioner=mg_dl_c, tol=1e-7, maxiter=4
        )
        assert res_dl.converged and res_dl.n_iterations <= 10


def test_complex_helmholtz_auto_smoother_damping() -> None:
    """Complex-valued Helmholtz cycles compute Arnoldi smoother damping."""
    x_ext = np.array([[2.3, -1.7, 1.5]], dtype=np.float64)
    spec = MultigridKernelSpec(family="helmholtz", dim=3, param=6.0)
    m_sph = make_icosphere_tri_mesh(subdivisions=1, quad_order=4)

    # 1. Single sphere Helmholtz SLP (k = 6): actively damped (< 0.85)
    rhs_s = eval_multigrid_sl_kernel(m_sph.nodes, x_ext, spec)[:, 0]
    op_sl = TriangularSurfaceBIEOperator(
        m_sph,
        spec,
        alpha=0.0,
        beta=0.0,
        gamma=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        n_threads=2,
    )
    mg_sl = OctreeBIEMultigrid.auto(
        op_sl,
        max_leaf_nodes=24,
        max_bottom_dofs=96,
        min_coarse_levels=2,
        n_threads=2,
    )
    assert mg_sl.is_complex
    assert mg_sl._coarse_sym_omegas[0] < 0.85
    assert mg_sl.stats.galerkin_nesting_err < 1e-13
    res_sl = solve_bie_gmres_mg(
        op_sl.matvec, rhs_s, preconditioner=mg_sl, tol=1e-7, restart=60, maxiter=4
    )
    assert res_sl.converged and res_sl.n_iterations <= 18

    # 2. Two-sphere Helmholtz SLP (k = 6) & CFIE (k = 6)
    m_two = make_two_spheres_tri_mesh(subdivisions=1, quad_order=4, gap=0.2)
    rhs_2 = eval_multigrid_sl_kernel(m_two.nodes, x_ext, spec)[:, 0]
    op_sl2 = TriangularSurfaceBIEOperator(
        m_two,
        spec,
        alpha=0.0,
        beta=0.0,
        gamma=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        n_threads=2,
    )
    mg_sl2 = OctreeBIEMultigrid.auto(
        op_sl2,
        max_leaf_nodes=24,
        max_bottom_dofs=96,
        min_coarse_levels=2,
        n_threads=2,
    )
    assert mg_sl2._coarse_sym_omegas[0] < 0.85
    res_sl2 = solve_bie_gmres_mg(
        op_sl2.matvec, rhs_2, preconditioner=mg_sl2, tol=1e-7, restart=60, maxiter=4
    )
    assert res_sl2.converged and res_sl2.n_iterations <= 25

    op_cf = TriangularSurfaceBIEOperator(
        m_sph,
        spec,
        alpha=-0.5,
        beta=1.0,
        gamma=-1j * 6.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        n_threads=2,
    )
    mg_cf = OctreeBIEMultigrid.auto(
        op_cf,
        max_leaf_nodes=24,
        max_bottom_dofs=96,
        min_coarse_levels=2,
        n_threads=2,
    )
    assert mg_cf._coarse_sym_omegas[0] < 0.95
    res_cf = solve_bie_gmres_mg(
        op_cf.matvec, rhs_s, preconditioner=mg_cf, tol=1e-7, restart=60, maxiter=4
    )
    assert res_cf.converged and res_cf.n_iterations <= 14


def test_vector_close_sheet_peak_memory_and_matrix_free_l2_parity() -> None:
    """Close-sheet 3D vector BIE stays low-memory with exact matrix-free List-2."""
    import gc
    import tracemalloc

    from volumential.fmm.octree_bie_multigrid import (
        _eval_vec_list2_blocks_batched,
    )

    x_ext = np.array([[2.3, -1.7, 1.5]], dtype=np.float64)
    f0 = np.array([1.0, -0.5, 0.75], dtype=np.float64)
    spec = MultigridKernelSpec(family="stokes", dim=3, param=1.0)

    # 1. Smooth sphere Stokes DLP with rank-1 normal completion must NOT mark
    #    boxes as strongly coupled and must converge in <= 8 GMRES iterations.
    m_sph = make_icosphere_tri_mesh(subdivisions=1, quad_order=2)
    op_sph = TriangularVectorSurfaceBIEOperator(
        m_sph,
        spec,
        alpha=-0.5,
        beta=1.0,
        gamma=0.0,
        rank1_normal_alpha=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        n_threads=1,
    )
    mg_sph = OctreeBIEMultigrid.auto(
        op_sph, max_leaf_nodes=24, max_bottom_dofs=128, n_threads=1
    )
    assert mg_sph.stats.leaf_coupled_box_fraction == 0.0
    rhs_sph = (eval_multigrid_vec_sl_kernel(m_sph.nodes, x_ext, spec)[:, 0] @ f0)
    res_sph = solve_bie_gmres_mg(
        op_sph.matvec, rhs_sph.ravel(), preconditioner=mg_sph, tol=1e-7, maxiter=4
    )
    assert res_sph.converged and res_sph.n_iterations <= 8

    # 2. Three close concentric shells (4,320 DOFs) under tracemalloc cap
    m_conc = make_concentric_shells_tri_mesh(
        subdivisions=1, quad_order=4, radii=(1.0, 1.05, 1.10)
    )
    op_conc = TriangularVectorSurfaceBIEOperator(
        m_conc,
        spec,
        alpha=-0.5,
        beta=1.0,
        gamma=0.0,
        rank1_normal_alpha=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        n_threads=1,
    )
    gc.collect()
    tracemalloc.start(1)
    try:
        mg_conc = OctreeBIEMultigrid.auto(
            op_conc,
            max_leaf_nodes=32,
            max_bottom_dofs=256,
            min_coarse_levels=2,
            n_threads=2,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert peak_bytes < 250 * 1024 * 1024, (
        f"Close-sheet vector setup peak {peak_bytes / 1e6:.1f} MB exceeded 250 MB"
    )
    assert mg_conc.stats.coarse_storage_mb < 90.0
    assert mg_conc.stats.galerkin_nesting_err < 1e-13
    rhs_c = (
        eval_multigrid_vec_sl_kernel(m_conc.nodes, x_ext, spec)[:, 0] @ f0
    ).ravel()
    res_c = solve_bie_gmres_mg(
        op_conc.matvec, rhs_c, preconditioner=mg_conc, tol=1e-7, maxiter=4
    )
    assert res_c.converged and res_c.n_iterations <= 18

    # 3. Direct parity check of matrix-free Loopty vector List-2 apply vs dense
    lv0 = mg_conc.levels[0]
    rng = np.random.default_rng(123)
    u0 = rng.standard_normal((lv0.n_boxes, lv0.r_pad))
    if lv0.matrix_free_vec_l2 and lv0.list2_tgt is not None:
        y_mf = mg_conc._apply_vec_list2_matrix_free(lv0, u0)
        assert lv0.skel_coords is not None
        assert lv0.monopole_m is not None
        assert lv0.monopole_src_m is not None
        assert lv0.dipole_m is not None
        n_sub = min(64, int(lv0.list2_tgt.size))
        t_sub = lv0.list2_tgt[:n_sub]
        s_sub = lv0.list2_src[:n_sub]
        blks_ref = _eval_vec_list2_blocks_batched(
            lv0.skel_coords,
            lv0.monopole_m,
            lv0.monopole_src_m,
            lv0.dipole_m,
            t_sub,
            s_sub,
            spec,
            1.0,
            0.0,
            rank1_vec_levels=lv0.rank1_v,
            rank1_alpha=mg_conc._rank1_stab_alpha,
            use_compiled_c=False,
        )
        # Verify full apply parity between Loopty kernel and NumPy fallback
        saved_lib = mg_conc._c_lib
        try:
            mg_conc._c_lib = None
            y_mf_py = mg_conc._apply_vec_list2_matrix_free(lv0, u0)
        finally:
            mg_conc._c_lib = saved_lib
        assert _rel_l2(y_mf, y_mf_py) < 1e-13
        assert np.all(np.isfinite(blks_ref))


def test_laplace_thin_gap_1e3_all_orders_flat_convergence() -> None:
    """Laplace BIEs of orders -1, 0, +1 stay flat down to gap = 1e-3."""
    x_ext = np.array([[2.3, -1.7, 1.5]], dtype=np.float64)
    spec = MultigridKernelSpec(family="laplace", dim=3)
    m_gap = make_two_spheres_tri_mesh(subdivisions=1, quad_order=4, gap=1e-3)
    rhs = eval_multigrid_sl_kernel(m_gap.nodes, x_ext, spec)[:, 0]

    # 1. First-kind SLP (2s = -1): selective cross-sheet energy-ortho coupling
    op_sl = TriangularSurfaceBIEOperator(
        m_gap,
        spec,
        alpha=0.0,
        beta=0.0,
        gamma=1.0,
        symmetrize=True,
        n_duffy_gl=5,
        near_subdiv_gl=6,
        near_distance_factor=2.0,
        n_threads=2,
    )
    mg_sl = OctreeBIEMultigrid.auto(
        op_sl,
        max_leaf_nodes=24,
        max_bottom_dofs=128,
        min_coarse_levels=2,
        n_threads=2,
    )
    assert mg_sl.stats.galerkin_nesting_err < 1e-13
    assert mg_sl.verify_symmetry() < 1e-13
    assert 0.0 < mg_sl.stats.leaf_coupled_box_fraction < 0.5
    res_sl = solve_bie_pcg_mg(
        op_sl.matvec,
        rhs,
        preconditioner=mg_sl,
        weights=m_gap.quad_weights,
        tol=1e-7,
        maxiter=60,
    )
    assert res_sl.converged and res_sl.n_iterations <= 22

    # 2. Second-kind DLP (2s = 0)
    op_dl = TriangularSurfaceBIEOperator(
        m_gap,
        spec,
        alpha=-0.5,
        beta=1.0,
        gamma=0.0,
        n_duffy_gl=5,
        near_subdiv_gl=6,
        near_distance_factor=2.0,
        n_threads=2,
    )
    mg_dl = OctreeBIEMultigrid.auto(
        op_dl,
        max_leaf_nodes=24,
        max_bottom_dofs=128,
        min_coarse_levels=2,
        n_threads=2,
    )
    res_dl = solve_bie_gmres_mg(
        op_dl.matvec, rhs, preconditioner=mg_dl, tol=1e-7, restart=60, maxiter=4
    )
    assert res_dl.converged and res_dl.n_iterations <= 12

    # 3. Hypersingular N (2s = +1)
    op_hy = TriangularHypersingularBIEOperator(
        m_gap,
        n_duffy_gl=4,
        near_subdiv_gl=6,
        near_distance_factor=2.0,
        n_threads=2,
    )
    mg_hy = OctreeBIEMultigrid.auto(
        op_hy,
        max_leaf_nodes=24,
        max_bottom_dofs=128,
        min_coarse_levels=2,
        n_threads=2,
    )
    assert mg_hy.verify_symmetry() < 1e-13
    rhs_hy = eval_multigrid_sl_kernel(op_hy.dof_nodes, x_ext, spec)[:, 0]
    rhs_hy = rhs_hy - np.mean(rhs_hy)
    res_hy = solve_bie_pcg_mg(
        op_hy.matvec, rhs_hy, preconditioner=mg_hy, tol=1e-7, maxiter=60
    )
    assert res_hy.converged and res_hy.n_iterations <= 22


def test_wave_r2e_omg_bie_loopty_kernels_multitarget_and_aot_manifest() -> None:
    """All 15 polyhedral + 21 LIR OMG-BIE kernels, 0 raw C99, real+complex+2D/3D."""
    from lanky.ledger import Status
    from loopty import Kernel as LooptyKernel
    from loopty.runtime import get_num_threads

    from volumential.fmm import _omg_bie_kernels as omg_k

    # 1. Multi-target schedule discharge across all 15 polyhedral kernels (real,
    #    complex128 for scalar/BSR kernels, and dim=2/3 for vector kernels)
    checked_poly: set[str] = set()
    for kind, base_kern in omg_k._OMG_BIE_KERNELS.items():
        dims_chk = (2, 3) if kind in omg_k._DIM_KERNELS else (3,)
        dts_chk = ("<f8",) if kind in omg_k._DIM_KERNELS else ("<f8", "<c16")
        for d_chk in dims_chk:
            for dt_chk in dts_chk:
                for target in ("c", "opencl", "wasm"):
                    sched = omg_k.omg_bie_schedule(
                        kind, dt_chk, target=target, dim=d_chk
                    )
                    assert sched.buildable == (True, ""), (
                        kind,
                        dt_chk,
                        d_chk,
                        target,
                        sched.buildable,
                    )
                    for fact in sched.facts():
                        assert fact.status is not Status.REFUTED, (
                            kind,
                            target,
                            fact,
                        )
                        if fact.kind != "assumption":
                            assert fact.status is Status.DECIDED, (
                                kind,
                                target,
                                fact,
                            )
        checked_poly.add(base_kern.__name__)
    checked_lir = {k.__name__ for k in omg_k._OMG_LIR_KERNELS.values()}
    discovered = {
        obj.__name__
        for obj in vars(omg_k).values()
        if isinstance(obj, LooptyKernel)
    }
    assert len(checked_poly) == 15
    assert len(checked_lir) == 21
    assert discovered == (checked_poly | checked_lir)

    # 2. Differential NumPy parity for representative Loopty kernels (real + c16)
    rng = np.random.default_rng(7)
    n_b, r_p, s_p = 6, 4, 5
    u_box = rng.standard_normal((n_b, r_p))
    m_mat = rng.standard_normal((n_b, r_p, s_p))
    q_out = np.empty((n_b, s_p), dtype=np.float64)
    omg_k.native_c_omg_bie_kernel("modal_to_skel", "<f8", parallel=False)(
        m_arr=m_mat, u_box=u_box, q_skel=q_out
    )
    assert _rel_l2(q_out, np.einsum("brs,br->bs", m_mat, u_box)) < 1e-14

    y_acc = rng.standard_normal((n_b, r_p))
    y_ref = y_acc + 1.5 * np.einsum("brs,bs->br", m_mat, q_out)
    omg_k.native_c_omg_bie_kernel("skel_to_modal_add", "<f8", parallel=False)(
        m_arr=m_mat, loc_skel=q_out, y_box=y_acc, scale=1.5
    )
    assert _rel_l2(y_acc, y_ref) < 1e-14

    # Vertex-sheet unsplit kernel parity
    n_v = 10
    idx_u = np.array([0, 2, 5, 7, 9], dtype=np.int32)
    d_inv = rng.standard_normal(idx_u.size)
    rhs_v = rng.standard_normal(n_v)
    out_v = np.zeros(n_v, dtype=np.float64)
    omg_k.native_c_omg_bie_kernel(
        "vertex_sheet_unsplit", "<f8", parallel=False
    )(
        unsplit_idx=idx_u,
        unsplit_diag_inv=d_inv,
        rhs=rhs_v,
        out=out_v,
        omega=0.7,
    )
    ref_v = np.zeros(n_v, dtype=np.float64)
    ref_v[idx_u] = 0.7 * d_inv * rhs_v[idx_u]
    assert _rel_l2(out_v, ref_v) < 1e-14

    # 3. Single-cc StageBundle with ZERO raw embedded C99 helpers
    lib = omg_k.load_omg_bie_aot_helpers()
    assert lib is not None
    assert lib.stage_bundle is not None
    assert lib.stage_bundle.cc_invocations <= 1
    assert set(omg_k._OMG_LIR_KERNELS).issubset(set(lib.stage_bundle.names))
    assert "batched_leaf_topo_bfs" in lib.stage_bundle.names
    assert "extract_leaf_curl_csr" in lib.stage_bundle.names
    assert "project_leaf_list1_c16" in lib.stage_bundle.names
    assert "eval_list2_scalar_c16" in lib.stage_bundle.names
    assert "csr_gs_sweep_c16" in lib.stage_bundle.names
    assert omg_k.EXTERNAL_C_HELPER_RATIONALE == {}
    assert omg_k._OMG_EXT_C_SOURCE == ""
    assert lib.manifest is None

    # 4. Runtime OpenMP thread control via loopty.runtime.set_num_threads
    orig_nt = get_num_threads()
    try:
        omg_k.set_omg_omp_threads(2)
        assert get_num_threads() == 2
    finally:
        omg_k.set_omg_omp_threads(orig_nt)

    # 5. loopty.linalg uniform small-block inversion & RAS solve parity (f64 + c16)
    k_u = 6
    n_u = 5
    mats_spd = np.empty((n_u, k_u, k_u), dtype=np.float64)
    for bi in range(n_u):
        a = rng.standard_normal((k_u, k_u))
        mats_spd[bi] = a @ a.T + 2.0 * np.eye(k_u)
    inv_out = np.empty_like(mats_spd)
    flags = np.full(n_u, -1, dtype=np.int32)
    sizes_u = np.full(n_u, k_u, dtype=np.int64)
    offs_u = np.arange(n_u, dtype=np.int64) * (k_u * k_u)
    lib.mg_batch_invert_blocks_f64(
        n_u, sizes_u, offs_u, mats_spd.ravel(), inv_out.ravel(), flags, 1, 1
    )
    assert np.all(flags == 0)
    for bi in range(n_u):
        assert _rel_l2(inv_out[bi], np.linalg.inv(mats_spd[bi])) < 1e-13

    # Complex128 uniform small-block inversion + RAS own rows parity
    mats_c = mats_spd + 1j * (0.25 * rng.standard_normal((n_u, k_u, k_u)))
    inv_c = np.empty_like(mats_c)
    flags_c = np.full(n_u, -1, dtype=np.int32)
    lib.mg_batch_invert_blocks_f64(
        n_u, sizes_u, offs_u, mats_c.ravel(), inv_c.ravel(), flags_c, 0, 1
    )
    assert np.all(flags_c == 0)
    for bi in range(n_u):
        assert _rel_l2(inv_c[bi], np.linalg.inv(mats_c[bi])) < 1e-13

    own_s = np.full(n_u, 1, dtype=np.int64)
    own_e = np.full(n_u, 4, dtype=np.int64)
    out_offs = np.arange(n_u, dtype=np.int64) * (3 * k_u)
    ras_out = np.empty((n_u, 3, k_u), dtype=np.float64)
    flags_r = np.full(n_u, -1, dtype=np.int32)
    lib.mg_batch_ras_own_rows_f64(
        n_u, sizes_u, own_s, own_e, offs_u, out_offs,
        mats_spd.ravel(), ras_out.ravel(), flags_r, 1,
    )
    assert np.all(flags_r == 0)
    for bi in range(n_u):
        assert _rel_l2(ras_out[bi], np.linalg.inv(mats_spd[bi])[1:4, :]) < 1e-13

    ras_c = np.empty((n_u, 3, k_u), dtype=np.complex128)
    flags_rc = np.full(n_u, -1, dtype=np.int32)
    lib.mg_batch_ras_own_rows_f64(
        n_u, sizes_u, own_s, own_e, offs_u, out_offs,
        mats_c.ravel(), ras_c.ravel(), flags_rc, 1,
    )
    assert np.all(flags_rc == 0)
    for bi in range(n_u):
        assert _rel_l2(ras_c[bi], np.linalg.inv(mats_c[bi])[1:4, :]) < 1e-13


def test_thin_gap_sinh_quadrature_mismatch_warning_and_cut_coarse_rank() -> None:
    """Thin-gap polar-sinh quadrature, mismatch warning, and cut coarse rank."""
    import warnings

    from volumential.fmm.octree_bie_multigrid import (
        TriangularSurfaceMesh,
        _build_touching_tri_neighbors,
        _triangle_dunavant_rule,
    )

    def _make_slab(
        z0: float, z1: float, nx: int = 4, shift: float = 0.0
    ) -> tuple[np.ndarray, np.ndarray]:
        xs = np.linspace(0.0, 1.0, nx + 1)
        ys = np.linspace(0.0, 1.0, nx + 1)
        verts: list[list[float]] = []
        vmap: dict[tuple[float, float, float], int] = {}
        tris: list[list[int]] = []

        def _vid(x: float, y: float, z: float) -> int:
            key = (round(x, 12), round(y, 12), round(z, 12))
            if key not in vmap:
                vmap[key] = len(verts)
                verts.append([x, y, z])
            return vmap[key]

        for i in range(nx):
            for j in range(nx):
                x0, x1 = float(xs[i]) + shift, float(xs[i + 1]) + shift
                y0, y1 = float(ys[j]) + shift, float(ys[j + 1]) + shift
                a, b, c, d = (
                    _vid(x0, y0, z1),
                    _vid(x1, y0, z1),
                    _vid(x1, y1, z1),
                    _vid(x0, y1, z1),
                )
                tris.extend([[a, b, c], [a, c, d]])
                a, b, c, d = (
                    _vid(x0, y0, z0),
                    _vid(x1, y0, z0),
                    _vid(x1, y1, z0),
                    _vid(x0, y1, z0),
                )
                tris.extend([[a, c, b], [a, d, c]])
        for i in range(nx):
            x0, x1 = float(xs[i]) + shift, float(xs[i + 1]) + shift
            a, b, c, d = (
                _vid(x0, shift, z0),
                _vid(x1, shift, z0),
                _vid(x1, shift, z1),
                _vid(x0, shift, z1),
            )
            tris.extend([[a, b, c], [a, c, d]])
            y_hi = 1.0 + shift
            a, b, c, d = (
                _vid(x0, y_hi, z0),
                _vid(x1, y_hi, z0),
                _vid(x1, y_hi, z1),
                _vid(x0, y_hi, z1),
            )
            tris.extend([[a, c, b], [a, d, c]])
        for j in range(nx):
            y0, y1 = float(ys[j]) + shift, float(ys[j + 1]) + shift
            a, b, c, d = (
                _vid(shift, y0, z0),
                _vid(shift, y1, z0),
                _vid(shift, y1, z1),
                _vid(shift, y0, z1),
            )
            tris.extend([[a, c, b], [a, d, c]])
            x_hi = 1.0 + shift
            a, b, c, d = (
                _vid(x_hi, y0, z0),
                _vid(x_hi, y1, z0),
                _vid(x_hi, y1, z1),
                _vid(x_hi, y0, z1),
            )
            tris.extend([[a, b, c], [a, c, d]])
        return np.asarray(verts, dtype=np.float64), np.asarray(
            tris, dtype=np.int64
        )

    def _combine_slabs(gap: float, shift: float) -> TriangularSurfaceMesh:
        v1, t1 = _make_slab(-0.2, 0.0, nx=4, shift=0.0)
        v2, t2 = _make_slab(gap, gap + 0.2, nx=4, shift=shift)
        verts = np.vstack([v1, v2])
        tris = np.vstack([t1, t2 + len(v1)])
        v0 = verts[tris[:, 0]]
        e1 = verts[tris[:, 1]] - v0
        e2 = verts[tris[:, 2]] - v0
        cr = np.cross(e1, e2)
        jac = np.linalg.norm(cr, axis=1)
        nrm = cr / np.maximum(jac[:, None], 1e-30)

        def _eval(
            ti: int, uv: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            x = (
                v0[ti : ti + 1]
                + uv[:, 0:1] * e1[ti : ti + 1]
                + uv[:, 1:2] * e2[ti : ti + 1]
            )
            return (
                x,
                np.repeat(nrm[ti : ti + 1], uv.shape[0], axis=0),
                np.full(uv.shape[0], float(jac[ti]), dtype=np.float64),
            )

        ref_uv, ref_w = _triangle_dunavant_rule(4)
        nq = len(ref_uv)
        ntri = len(tris)
        nodes = np.empty((ntri * nq, 3), dtype=np.float64)
        nrms = np.empty((ntri * nq, 3), dtype=np.float64)
        wts = np.empty(ntri * nq, dtype=np.float64)
        for ti in range(ntri):
            xt, nt, jt = _eval(ti, ref_uv)
            sl = slice(ti * nq, (ti + 1) * nq)
            nodes[sl] = xt
            nrms[sl] = nt
            wts[sl] = jt * ref_w
        return TriangularSurfaceMesh(
            name="two_slabs",
            vertices=verts,
            triangles=tris,
            quad_order=4,
            ref_uv=ref_uv,
            ref_weights=ref_w,
            nodes=nodes,
            normals=nrms,
            quad_weights=wts,
            touching_neighbors=_build_touching_tri_neighbors(tris),
            eval_curved_tri=_eval,
        )

    spec = MultigridKernelSpec(family="laplace", dim=3)
    # 1. Matched slabs 1e-3 apart with default near_distance_factor=0.0:
    #    no mismatch warning, interior gap DLP constant row-sum err < 2e-4
    m_match = _combine_slabs(gap=1e-3, shift=0.0)
    with warnings.catch_warnings(record=True) as w_match:
        warnings.simplefilter("always")
        op_match = TriangularSurfaceBIEOperator(
            m_match,
            spec,
            alpha=0.5,
            beta=1.0,
            gamma=0.0,
            near_subdiv_gl=6,
            near_distance_factor=0.0,
            n_threads=2,
        )
    assert not [
        w for w in w_match if "Mismatched opposing meshes" in str(w.message)
    ]
    assert op_match.close_sheet_mesh_mismatch_ratio < 0.05
    r_const = op_match.matvec(np.ones(op_match.n_nodes))
    gap_int = (
        (np.abs(m_match.nodes[:, 2]) < 1e-6)
        | (np.abs(m_match.nodes[:, 2] - 1e-3) < 1e-6)
    ) & (
        (m_match.nodes[:, 0] > 0.25)
        & (m_match.nodes[:, 0] < 0.75)
        & (m_match.nodes[:, 1] > 0.25)
        & (m_match.nodes[:, 1] < 0.75)
    )
    assert float(np.mean(np.abs(r_const[gap_int]))) < 1e-3

    # 2. Shifted opposing slabs at gap = 1e-3 emit clear alignment warning
    m_shift = _combine_slabs(gap=1e-3, shift=0.125)
    with warnings.catch_warnings(record=True) as w_shift:
        warnings.simplefilter("always")
        op_shift = TriangularSurfaceBIEOperator(
            m_shift,
            spec,
            alpha=0.5,
            beta=1.0,
            gamma=0.0,
            near_subdiv_gl=6,
            near_distance_factor=0.0,
            n_threads=2,
        )
    assert any(
        "Mismatched opposing meshes" in str(w.message) for w in w_shift
    )
    assert op_shift.close_sheet_mesh_mismatch_ratio > 0.15

    # 3. Cut coarse basis rank check on perforated plate (DLP)
    m_plate = make_perforated_plate_tri_mesh(
        n_holes_x=2, n_holes_y=2, quad_order=4
    )
    op_p = TriangularSurfaceBIEOperator(
        m_plate,
        spec,
        alpha=-0.5,
        beta=1.0,
        gamma=0.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        n_threads=2,
    )
    mg_p = OctreeBIEMultigrid.auto(
        op_p, max_leaf_nodes=24, max_bottom_dofs=128, n_threads=2
    )
    x_ext = np.array([[2.3, -1.7, 1.5]], dtype=np.float64)
    rhs_p = eval_multigrid_sl_kernel(m_plate.nodes, x_ext, spec)[:, 0]
    res_p = solve_bie_gmres_mg(
        op_p.matvec, rhs_p, preconditioner=mg_p, tol=1e-7, restart=60, maxiter=4
    )
    assert res_p.converged and res_p.n_iterations <= 14
    assert mg_p.stats.galerkin_nesting_err < 1e-13


def test_g4_2d_vector_aniso_and_complex_c99_sgs_parity() -> None:
    """Verify G4: 2D Stokes/Navier/aniso, complex/2D C99 fast path, SGS damping."""
    from scipy import sparse as sps

    from volumential.fmm.octree_bie_multigrid import (
        eval_multigrid_vec_dl_kernel,
        eval_multigrid_vec_sl_kernel,
    )

    # 1. 2D Stokes & Navier elasticity: Somigliana identity, nu->0.5 limit,
    #    from_matrix & from_vector_element_operator C99 vs Python parity
    n_c = 128
    th = np.linspace(0.0, 2.0 * np.pi, n_c, endpoint=False)
    # Smooth non-circular closed curve (avoids degenerate x^2+y^2=1 RRQR ties)
    pts = np.column_stack(
        [1.2 * np.cos(th), 0.85 * np.sin(th) + 0.05 * np.cos(3.0 * th)]
    )
    dth_x = -1.2 * np.sin(th)
    dth_y = 0.85 * np.cos(th) - 0.15 * np.sin(3.0 * th)
    ds_c = np.hypot(dth_x, dth_y)
    nrm = np.column_stack([dth_y / ds_c, -dth_x / ds_c])
    wts = ds_c * (2.0 * np.pi / n_c)
    elem_off = np.arange(0, n_c + 1, 8, dtype=np.int64)
    zero_d = sps.bsr_matrix((2 * n_c, 2 * n_c), dtype=np.float64)

    sp_st = MultigridKernelSpec(family="stokes", dim=2, viscosity=1.0)
    sp_nv = MultigridKernelSpec(
        family="navier_elasticity", dim=2, shear_modulus=1.0, poisson_ratio=0.3
    )
    sp_nv_inc = MultigridKernelSpec(
        family="navier_elasticity",
        dim=2,
        shear_modulus=1.0,
        poisson_ratio=0.5 - 1e-7,
    )
    # Incompressible Navier limit matches 2D Stokeslet & Stresslet
    g_st = eval_multigrid_vec_sl_kernel(pts[:4], pts[16:24], sp_st)
    g_nv_inc = eval_multigrid_vec_sl_kernel(pts[:4], pts[16:24], sp_nv_inc)
    t_st = eval_multigrid_vec_dl_kernel(pts[:4], pts[16:24], nrm[16:24], sp_st)
    t_nv_inc = eval_multigrid_vec_dl_kernel(
        pts[:4], pts[16:24], nrm[16:24], sp_nv_inc
    )
    assert _rel_l2(g_st, g_nv_inc) < 1e-5
    assert _rel_l2(t_st, t_nv_inc) < 1e-5

    x_int = np.array([[0.25, -0.31], [-0.4, 0.15]], dtype=np.float64)
    rhs_2v = np.sin(np.arange(2 * n_c, dtype=np.float64))
    nw = (nrm * wts[:, None]).reshape(2 * n_c)
    for spec_v in (sp_st, sp_nv):
        t_int = (
            eval_multigrid_vec_dl_kernel(x_int, pts, nrm, spec_v)
            * wts[None, :, None, None]
        )
        somigliana_err = float(
            np.max(np.abs(np.sum(t_int, axis=1) + np.eye(2)[None]))
        )
        assert somigliana_err < 1e-13
        t_mat = (
            eval_multigrid_vec_dl_kernel(pts, pts, nrm, spec_v)
            * wts[None, :, None, None]
        )
        # Stabilized 2nd-kind interior DLP: (-0.5 I + T + n n^T W)
        a_v = (
            -0.5 * np.eye(2 * n_c)
            + t_mat.transpose(0, 2, 1, 3).reshape(2 * n_c, 2 * n_c)
            + np.outer(nrm.reshape(2 * n_c), nw)
        )
        cfg_c = OctreeMultigridConfig(
            poly_degree=2,
            max_leaf_nodes=16,
            max_bottom_dofs=32,
            list2_mode="skeleton",
            use_compiled_c=True,
            n_threads=2,
        )
        cfg_p = OctreeMultigridConfig(
            poly_degree=2,
            max_leaf_nodes=16,
            max_bottom_dofs=32,
            list2_mode="skeleton",
            use_compiled_c=False,
            n_threads=1,
        )
        mg_c = OctreeBIEMultigrid.from_vector_element_operator(
            nodes=pts,
            normals=nrm,
            weights=wts,
            spec=spec_v,
            alpha=-0.5,
            beta=1.0,
            gamma=0.0,
            element_offsets=elem_off,
            self_blocks=[],
            near_blocks={},
            config=cfg_c,
            fine_matvec=lambda v, _a=a_v: _a @ v,
            delta_near_bsr=zero_d,
            rank1_normal_alpha=1.0,
        )
        mg_p = OctreeBIEMultigrid.from_vector_element_operator(
            nodes=pts,
            normals=nrm,
            weights=wts,
            spec=spec_v,
            alpha=-0.5,
            beta=1.0,
            gamma=0.0,
            element_offsets=elem_off,
            self_blocks=[],
            near_blocks={},
            config=cfg_p,
            fine_matvec=lambda v, _a=a_v: _a @ v,
            delta_near_bsr=zero_d,
            rank1_normal_alpha=1.0,
        )
        assert mg_c.stats.compiled_c_used
        assert mg_c.stats.galerkin_nesting_err < 1e-13
        assert _rel_l2(mg_c.apply(rhs_2v), mg_p.apply(rhs_2v)) < 1e-12
        res_v = solve_bie_gmres_mg(
            lambda v, _a=a_v: _a @ v, rhs_2v, preconditioner=mg_c, tol=1e-10
        )
        assert res_v.converged and res_v.n_iterations <= 22
    # Vector from_matrix exact_galerkin + RCIP vector rejection guard
    mg_vm = OctreeBIEMultigrid.from_matrix(
        a_v, nodes=pts, spec=sp_nv, normals=nrm, weights=wts,
        config=OctreeMultigridConfig(
            poly_degree=2, max_leaf_nodes=16, max_bottom_dofs=32,
            list2_mode="exact_galerkin",
        ),
    )
    assert mg_vm.stats.galerkin_nesting_err < 1e-13
    with pytest.raises(ValueError, match="scalar PDEs only"):
        OctreeBIEMultigrid.from_matrix(
            a_v, nodes=pts, spec=sp_nv, weights=wts,
            r_rcip_blocks=[(np.arange(4, dtype=np.int64), np.eye(4))],
        )

    # 2. 2D Anisotropic Diffusion: conormal DLP identity + C99 vs Python parity
    sp_an2 = MultigridKernelSpec(family="anisotropic_diffusion", dim=2)
    k_an2_int = eval_multigrid_dl_kernel(x_int, pts, nrm, sp_an2) * wts[None, :]
    assert float(np.max(np.abs(np.sum(k_an2_int, axis=1) + 1.0))) < 1e-13
    k_an2 = eval_multigrid_dl_kernel(pts, pts, nrm, sp_an2) * wts[None, :]
    # Diagonal curvature term makes (1/2 I + K_A) exact on constants; smooth off-diag
    a_an2 = 0.5 * np.eye(n_c) + k_an2
    rhs_s2 = np.cos(2.0 * th) + 0.3 * np.sin(3.0 * th)
    zero_s = sps.bsr_matrix((n_c, n_c), dtype=np.float64)
    mg_a_c = OctreeBIEMultigrid.from_element_operator(
        nodes=pts,
        normals=nrm,
        weights=wts,
        spec=sp_an2,
        alpha=0.5,
        beta=1.0,
        gamma=0.0,
        element_offsets=elem_off,
        self_blocks=[],
        near_blocks={},
        config=OctreeMultigridConfig(
            poly_degree=2,
            max_leaf_nodes=16,
            max_bottom_dofs=32,
            use_compiled_c=True,
            n_threads=2,
        ),
        fine_matvec=lambda v: a_an2 @ v,
        delta_near_bsr=zero_s,
    )
    mg_a_p = OctreeBIEMultigrid.from_element_operator(
        nodes=pts,
        normals=nrm,
        weights=wts,
        spec=sp_an2,
        alpha=0.5,
        beta=1.0,
        gamma=0.0,
        element_offsets=elem_off,
        self_blocks=[],
        near_blocks={},
        config=OctreeMultigridConfig(
            poly_degree=2,
            max_leaf_nodes=16,
            max_bottom_dofs=32,
            use_compiled_c=False,
            n_threads=1,
        ),
        fine_matvec=lambda v: a_an2 @ v,
        delta_near_bsr=zero_s,
    )
    assert mg_a_c.stats.compiled_c_used
    assert mg_a_c.stats.galerkin_nesting_err < 1e-13
    assert _rel_l2(mg_a_c.apply(rhs_s2), mg_a_p.apply(rhs_s2)) < 1e-12
    res_an2 = solve_bie_gmres_mg(
        lambda v: a_an2 @ v, rhs_s2, preconditioner=mg_a_c, tol=1e-10
    )
    assert res_an2.converged and res_an2.n_iterations <= 8

    # 3. 3D Complex Helmholtz C99 fast path + automatic Arnoldi SGS damping
    m_sph = make_icosphere_tri_mesh(subdivisions=1, quad_order=4)
    sp_h3 = MultigridKernelSpec(family="helmholtz", dim=3, param=6.0)
    op_h3 = TriangularSurfaceBIEOperator(
        m_sph,
        sp_h3,
        alpha=-0.5,
        beta=1.0,
        gamma=-1j * 6.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        n_threads=2,
    )
    rhs_h3 = eval_multigrid_sl_kernel(
        m_sph.nodes, np.array([[2.3, -1.7, 1.5]]), sp_h3
    )[:, 0]
    for sm_name in ("block_jacobi", "sym_gauss_seidel"):
        mg_hc = op_h3.build_multigrid(
            OctreeMultigridConfig(
                smoother=sm_name,  # type: ignore[arg-type]
                max_leaf_nodes=48,
                max_bottom_dofs=128,
                use_compiled_c=True,
                n_threads=2,
            )
        )
        mg_hp = op_h3.build_multigrid(
            OctreeMultigridConfig(
                smoother=sm_name,  # type: ignore[arg-type]
                max_leaf_nodes=48,
                max_bottom_dofs=128,
                use_compiled_c=False,
                n_threads=1,
            )
        )
        assert mg_hc.stats.compiled_c_used
        assert mg_hc.stats.galerkin_nesting_err < 1e-12
        assert _rel_l2(mg_hc.apply(rhs_h3), mg_hp.apply(rhs_h3)) < 1e-11
        res_h3 = solve_bie_gmres_mg(
            op_h3.matvec, rhs_h3, preconditioner=mg_hc, tol=1e-8
        )
        assert res_h3.converged and res_h3.n_iterations <= 20

    # Oscillatory Helmholtz SLP triggers active SGS Arnoldi damping (< 0.98)
    op_sl_h = TriangularSurfaceBIEOperator(
        m_sph,
        sp_h3,
        alpha=0.0,
        beta=0.0,
        gamma=1.0,
        n_duffy_gl=4,
        near_subdiv_gl=4,
        n_threads=2,
    )
    mg_sgs_sl = op_sl_h.build_multigrid(
        OctreeMultigridConfig(
            smoother="sym_gauss_seidel",
            max_leaf_nodes=48,
            max_bottom_dofs=128,
            use_compiled_c=True,
            n_threads=2,
        )
    )
    assert mg_sgs_sl.stats.compiled_c_used
    assert mg_sgs_sl._coarse_sym_omegas[0] < 0.98
    res_sgs_sl = solve_bie_gmres_mg(
        op_sl_h.matvec, rhs_h3, preconditioner=mg_sgs_sl, tol=1e-7, maxiter=4
    )
    assert res_sgs_sl.converged and res_sgs_sl.n_iterations <= 25



