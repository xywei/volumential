# SPDX-License-Identifier: MIT
"""Unit and integration tests for mesh-generic octree BIE V-cycle multigrid."""

from __future__ import annotations

import numpy as np
import pytest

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
    TriangularSurfaceBIEOperator,
    build_occupied_box_tree,
    eval_multigrid_dl_kernel,
    eval_multigrid_sl_kernel,
    make_icosphere_tri_mesh,
    make_triangulated_wavy_torus_mesh,
    run_2d_corner_vcycle_comparison,
    run_3d_cube_vertex_rcip_vcycle,
    run_3d_lens_rcip_vcycle,
    solve_bie_gmres_mg,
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
    with pytest.raises(ValueError, match="3D only"):
        MultigridKernelSpec(family="anisotropic_diffusion", dim=2)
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
