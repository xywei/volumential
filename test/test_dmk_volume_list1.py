# SPDX-License-Identifier: MIT
"""Tests for volume-integral DMK List 1 table integration and eval_smooth."""

from __future__ import annotations

from functools import partial

import numpy as np
import pytest

import pyopencl as cl
import pyopencl.array as cla
from sumpy.expansion import DefaultExpansionFactory
from sumpy.kernel import HelmholtzKernel, LaplaceKernel, YukawaKernel

from volumential.dmk import (
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    MaxwellDMKKernel,
    StokesDMKKernel,
    VolumeDMKList1Evaluator,
    YukawaDMKKernel,
    make_volume_dmk_solver,
    select_dmk_parameters,
)
from volumential.expansion_wrangler_fpnd import (
    FPNDSumpyExpansionWrangler,
    FPNDTreeIndependentDataForWrangler,
)
from volumential.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.nearfield_potential_table import DuffyBuildConfig
from volumential.table_manager import NearFieldInteractionTableManager
from volumential.volume_fmm import drive_volume_fmm


@pytest.fixture
def cl_ctx_queue(fp64_queue):
    """Shared FP64 OpenCL context and command queue."""
    return fp64_queue.context, fp64_queue


def _run_sumpy_volume_fmm(
    ctx,
    queue,
    tree,
    trav,
    sumpy_knl,
    near_field_table,
    q_order,
    source_vals_np,
    q_weights_np,
    *,
    m_order=16,
    kernel_extra_kwargs=None,
    list4_upsampling=None,
):
    """Run Volumential's reference FPNDSumpyExpansionWrangler volume FMM."""
    dtype = np.complex128 if sumpy_knl.is_complex_valued else np.float64
    expn_factory = DefaultExpansionFactory()
    local_cls = expn_factory.get_local_expansion_class(sumpy_knl)
    mpole_cls = expn_factory.get_multipole_expansion_class(sumpy_knl)
    tree_indep = FPNDTreeIndependentDataForWrangler(
        ctx,
        partial(mpole_cls, sumpy_knl),
        partial(local_cls, sumpy_knl),
        [sumpy_knl],
        exclude_self=True,
    )
    wrangler = FPNDSumpyExpansionWrangler(
        tree_indep=tree_indep,
        queue=queue,
        traversal=trav,
        near_field_table=near_field_table,
        dtype=dtype,
        fmm_level_to_order=lambda kernel, kernel_args, t, lev: m_order,
        quad_order=q_order,
        kernel_extra_kwargs=kernel_extra_kwargs or {},
        self_extra_kwargs={"target_to_source": np.arange(tree.ntargets, dtype=np.int32)},
        list4_upsampling=list4_upsampling,
        pde_conforming=False,
    )
    src_dev = cla.to_device(queue, np.ascontiguousarray(source_vals_np, dtype=dtype))
    w_dev = cla.to_device(queue, np.ascontiguousarray(q_weights_np, dtype=np.float64))
    (pot_dev,) = drive_volume_fmm(trav, wrangler, src_dev * w_dev, src_dev)
    return pot_dev.get(queue=queue)


@pytest.mark.parametrize(
    "kernel",
    [
        pytest.param(LaplaceDMKKernel(2), id="laplace-2d"),
        pytest.param(LaplaceDMKKernel(3), id="laplace-3d"),
        pytest.param(YukawaDMKKernel(2, lam=1.7), id="yukawa-2d"),
        pytest.param(YukawaDMKKernel(3, lam=1.7), id="yukawa-3d"),
        pytest.param(StokesDMKKernel(2), id="stokes-2d"),
        pytest.param(StokesDMKKernel(3), id="stokes-3d"),
        pytest.param(HelmholtzDMKKernel(2, k=2.3), id="helmholtz-2d"),
        pytest.param(HelmholtzDMKKernel(3, k=2.3), id="helmholtz-3d"),
        pytest.param(MaxwellDMKKernel(k=2.3), id="maxwell-3d"),
    ],
)
def test_eval_smooth_matches_splitting_and_continuous_at_zero(kernel):
    """Verify W_sigma + G_local == G across radii and smooth continuity at r = 0."""
    dim = kernel.dim
    sigma = 0.13
    rng = np.random.default_rng(1234)
    dirs = rng.standard_normal((dim, 24))
    dirs /= np.linalg.norm(dirs, axis=0, keepdims=True)
    radii = np.geomspace(1e-3, 1.5, 24)
    dx = dirs * radii[None, :]

    g_free = kernel.eval_free_space(dx)
    g_loc = kernel.eval_local_residual(dx, sigma)
    w_sm = kernel.eval_smooth(dx, sigma)

    rel_err = np.linalg.norm((w_sm + g_loc) - g_free) / np.linalg.norm(g_free)
    assert rel_err < 1e-12, f"splitting mismatch rel_err={rel_err:.3e}"

    # Verify smooth continuity at r = 0 vs small r = 1e-6 * sigma
    dx0 = np.zeros((dim, 1), dtype=np.float64)
    dx_tiny = np.zeros((dim, 1), dtype=np.float64)
    dx_tiny[0, 0] = 1e-6 * sigma
    w0 = kernel.eval_smooth(dx0, sigma)
    w_tiny = kernel.eval_smooth(dx_tiny, sigma)
    assert np.all(np.isfinite(w0))
    rel_zero = np.linalg.norm(w0 - w_tiny) / max(np.linalg.norm(w0), 1e-30)
    assert rel_zero < 1e-9, f"r=0 continuity rel_zero={rel_zero:.3e}"


def test_volume_dmk_2d_uniform_laplace_vs_sumpy_and_exact(cl_ctx_queue, tmp_path):
    """2D uniform Laplace volume potential: DMK+List1 matches Sumpy FMM and exact u."""
    ctx, queue = cl_ctx_queue
    dim = 2
    q_order = 5
    n_levels = 4
    a, b = -0.5, 0.5
    alpha = 160.0

    mesh = MeshGen2D(q_order, n_levels, a=a, b=b, queue=queue)
    pts = mesh.get_q_points()
    w_np = mesh.get_q_weights()
    r2 = np.sum(pts * pts, axis=1)
    u_exact = np.exp(-alpha * r2)
    f_src = -(4.0 * alpha * alpha * r2 - 4.0 * alpha) * u_exact

    _, _, tree, trav = build_geometry_info(ctx, queue, dim, q_order, mesh, a=a, b=b)

    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_lap2d.sqlite"), root_extent=2.0, queue=queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=16, radial_quad_order=35
    )
    nftable, _ = tm.get_table(dim, "Laplace", q_order, queue=queue, build_config=cfg)

    dmk_knl = LaplaceDMKKernel(dim)
    solver = make_volume_dmk_solver(
        queue, tree, trav, dmk_knl, nftable, eps=1e-9, quad_order=q_order
    )

    u_dmk_cpu = solver.evaluate(f_src, q_weights=w_np, transform="cpu")
    u_dmk_gpu = solver.evaluate(f_src, q_weights=w_np, transform="gpu")
    u_sumpy = _run_sumpy_volume_fmm(
        ctx, queue, tree, trav, LaplaceKernel(dim), nftable, q_order, f_src, w_np, m_order=18
    )

    err_vs_sumpy = np.max(np.abs(u_dmk_cpu - u_sumpy))
    err_vs_exact = np.max(np.abs(u_dmk_cpu - u_exact))
    sumpy_vs_exact = np.max(np.abs(u_sumpy - u_exact))
    cpu_gpu_diff = np.max(np.abs(u_dmk_cpu - u_dmk_gpu))

    assert err_vs_sumpy < 1e-8, f"DMK vs Sumpy max err={err_vs_sumpy:.3e}"
    assert err_vs_exact < 5e-4, f"DMK vs exact max err={err_vs_exact:.3e}"
    assert abs(err_vs_exact - sumpy_vs_exact) < 1e-8
    assert cpu_gpu_diff < 1e-13, f"CPU/GPU parity diff={cpu_gpu_diff:.3e}"

    # Pre-multiplied charges (q_weights=None) and return_device=True match identically
    u_premul_dev = solver.evaluate(
        f_src * w_np, transform="cpu", return_device=True
    )
    assert isinstance(u_premul_dev, cla.Array)
    assert np.max(np.abs(u_premul_dev.get(queue=queue) - u_dmk_cpu)) < 1e-14


def test_volume_dmk_2d_adaptive_graded_laplace_vs_sumpy(cl_ctx_queue, tmp_path):
    """2D 2:1 graded adaptive Laplace volume potential matches Sumpy FMM and exact u."""
    ctx, queue = cl_ctx_queue
    dim = 2
    q_order = 4
    a, b = -0.5, 0.5
    alpha = 160.0

    mesh = MeshGen2D(q_order, 3, a=a, b=b, queue=queue)
    for _ in range(2):
        centers = mesh.get_cell_centers()
        dist = np.linalg.norm(centers, axis=1)
        mesh.update_mesh(-dist, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0)

    leaf_levels = np.asarray(mesh.boxtree._tree.box_levels[mesh.boxtree._tree.leaf_boxes])
    assert len(np.unique(leaf_levels)) >= 3

    pts = mesh.get_q_points()
    w_np = mesh.get_q_weights()
    r2 = np.sum(pts * pts, axis=1)
    u_exact = np.exp(-alpha * r2)
    f_src = -(4.0 * alpha * alpha * r2 - 4.0 * alpha) * u_exact

    _, _, tree, trav = build_geometry_info(ctx, queue, dim, q_order, mesh, a=a, b=b)

    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_lap2d_adapt.sqlite"), root_extent=2.0, queue=queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=16, radial_quad_order=35
    )
    nftable, _ = tm.get_table(dim, "Laplace", q_order, queue=queue, build_config=cfg)

    solver = make_volume_dmk_solver(
        queue, tree, trav, LaplaceDMKKernel(dim), nftable, eps=1e-9, quad_order=q_order
    )
    u_dmk = solver.evaluate(f_src, q_weights=w_np, transform="cpu")
    u_dmk_gpu = solver.evaluate(f_src, q_weights=w_np, transform="gpu")
    u_sumpy = _run_sumpy_volume_fmm(
        ctx,
        queue,
        tree,
        trav,
        LaplaceKernel(dim),
        nftable,
        q_order,
        f_src,
        w_np,
        m_order=18,
        list4_upsampling=1,
    )

    assert np.max(np.abs(u_dmk - u_sumpy)) < 1e-8
    assert np.max(np.abs(u_dmk - u_exact)) < 5e-4
    assert np.max(np.abs(u_dmk - u_dmk_gpu)) < 1e-13


def test_volume_dmk_3d_uniform_laplace_vs_sumpy_and_exact(cl_ctx_queue, tmp_path):
    """3D uniform Laplace volume potential matches Sumpy FMM and exact Gaussian u."""
    ctx, queue = cl_ctx_queue
    dim = 3
    q_order = 3
    n_levels = 3
    a, b = -0.5, 0.5
    alpha = 45.0

    mesh = MeshGen3D(q_order, n_levels, a=a, b=b, queue=queue)
    pts = mesh.get_q_points()
    w_np = mesh.get_q_weights()
    r2 = np.sum(pts * pts, axis=1)
    u_exact = np.exp(-alpha * r2)
    f_src = (6.0 * alpha - 4.0 * alpha * alpha * r2) * u_exact

    _, _, tree, trav = build_geometry_info(ctx, queue, dim, q_order, mesh, a=a, b=b)

    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_lap3d.sqlite"), root_extent=1.0, queue=queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=10, radial_quad_order=25
    )
    nftable, _ = tm.get_table(dim, "Laplace", q_order, queue=queue, build_config=cfg)

    solver = make_volume_dmk_solver(
        queue, tree, trav, LaplaceDMKKernel(dim), nftable, eps=1e-7, quad_order=q_order
    )
    u_dmk_cpu = solver.evaluate(f_src, q_weights=w_np, transform="cpu")
    u_dmk_gpu = solver.evaluate(f_src, q_weights=w_np, transform="gpu")
    u_sumpy = _run_sumpy_volume_fmm(
        ctx,
        queue,
        tree,
        trav,
        LaplaceKernel(dim),
        nftable,
        q_order,
        f_src,
        w_np,
        m_order=10,
    )
    # Cross-check against higher-precision DMK (eps=1e-9) to confirm 3D accuracy
    # beyond Sumpy's m_order=10 multipole truncation (~1.4e-6).
    u_dmk_tight = make_volume_dmk_solver(
        queue, tree, trav, LaplaceDMKKernel(dim), nftable, eps=1e-9, quad_order=q_order
    ).evaluate(f_src, q_weights=w_np, transform="cpu")

    assert np.max(np.abs(u_dmk_cpu - u_dmk_tight)) < 1e-8
    assert np.max(np.abs(u_dmk_cpu - u_sumpy)) < 3e-6
    assert np.max(np.abs(u_dmk_cpu - u_exact)) < 5e-2
    assert np.max(np.abs(u_dmk_cpu - u_dmk_gpu)) < 1e-12


@pytest.mark.parametrize(
    ("family", "param_name", "param_val"),
    [
        pytest.param("Yukawa", "lam", 2.5, id="yukawa-2d"),
        pytest.param("Helmholtz", "k", 3.0, id="helmholtz-2d"),
    ],
)
def test_volume_dmk_2d_parameterized_per_level_tables(
    cl_ctx_queue, tmp_path, family, param_name, param_val
):
    """2D Yukawa and Helmholtz volume potentials with per-level tables match Sumpy FMM."""
    ctx, queue = cl_ctx_queue
    dim = 2
    q_order = 5
    n_levels = 4
    a, b = -0.5, 0.5
    alpha = 120.0

    mesh = MeshGen2D(q_order, n_levels, a=a, b=b, queue=queue)
    pts = mesh.get_q_points()
    w_np = mesh.get_q_weights()
    r2 = np.sum(pts * pts, axis=1)
    u_exact = np.exp(-alpha * r2)
    neg_lap_u = -(4.0 * alpha * alpha * r2 - 4.0 * alpha) * u_exact
    if family == "Yukawa":
        f_src = neg_lap_u + (param_val**2) * u_exact
        dmk_knl = YukawaDMKKernel(dim, lam=param_val)
        sumpy_knl = YukawaKernel(dim)
        extra_kwargs = {"lam": param_val}
    else:
        f_src = (neg_lap_u - (param_val**2) * u_exact).astype(np.complex128)
        dmk_knl = HelmholtzDMKKernel(dim, k=param_val)
        sumpy_knl = HelmholtzKernel(dim)
        extra_kwargs = {"k": param_val}

    _, _, tree, trav = build_geometry_info(ctx, queue, dim, q_order, mesh, a=a, b=b)

    if family == "Yukawa":
        tm = NearFieldInteractionTableManager(
            str(tmp_path / "nft_yukawa2d.sqlite"), root_extent=1.0, queue=queue
        )
        cfg = DuffyBuildConfig(
            radial_rule="tanh-sinh-fast", regular_quad_order=12, radial_quad_order=29
        )
        tables = [
            tm.get_table(
                dim,
                "Yukawa",
                q_order,
                source_box_level=lev,
                queue=queue,
                build_config=cfg,
                **extra_kwargs,
            )[0]
            for lev in range(tree.nlevels)
        ]
        table_arg = tables
    else:
        from volumential.rke_table_assembly import (
            assemble_windowed_parameterized_table,
        )

        # Windowed RKE table at the uniform leaf level
        rke_tbl, _ = assemble_windowed_parameterized_table(
            str(tmp_path / "nft_helmholtz2d.sqlite"),
            dim,
            "Helmholtz",
            q_order,
            param_val,
            source_box_level=n_levels - 1,
            root_extent=1.0,
        )
        table_arg = rke_tbl

    solver = make_volume_dmk_solver(
        queue, tree, trav, dmk_knl, table_arg, eps=1e-7, quad_order=q_order
    )
    u_dmk_cpu = solver.evaluate(f_src, q_weights=w_np, transform="cpu")
    u_dmk_gpu = solver.evaluate(f_src, q_weights=w_np, transform="gpu")
    u_sumpy = _run_sumpy_volume_fmm(
        ctx,
        queue,
        tree,
        trav,
        sumpy_knl,
        table_arg,
        q_order,
        f_src,
        w_np,
        m_order=14,
        kernel_extra_kwargs=extra_kwargs,
    )

    assert np.max(np.abs(u_dmk_cpu - u_sumpy)) < 1e-7
    assert np.max(np.abs(u_dmk_cpu - u_exact)) < 5e-4
    assert np.max(np.abs(u_dmk_cpu - u_dmk_gpu)) < 1e-12


def test_eval_smooth_edge_cases_and_backward_compat():
    """Verify 2D Helmholtz large-kr, Maxwell tiny-sigma, and optional eval_smooth."""
    from volumential.dmk import DMKKernel

    # 1. 2D Helmholtz with z < 1e-3 but large k*r = 10 must use direct Hankel branch
    h2 = HelmholtzDMKKernel(2, k=500.0)
    dx = np.array([[0.02], [0.0]], dtype=np.float64)
    w_sm = h2.eval_smooth(dx, sigma=1.0)
    w_ref = h2.eval_free_space(dx) - h2.eval_local_residual(dx, sigma=1.0)
    assert abs(w_sm[0] - w_ref[0]) / abs(w_ref[0]) < 1e-13

    # 2. 3D Maxwell at dx=0 with tiny sigma=1e-25 must not overflow
    mx = MaxwellDMKKernel(k=1.0)
    dx0 = np.zeros((3, 1), dtype=np.float64)
    w0 = mx.eval_smooth(dx0, sigma=1e-25)
    assert w0.shape == (3, 3, 1)
    assert np.all(np.isfinite(w0))
    assert np.allclose(w0[:, :, 0], w0[0, 0, 0] * np.eye(3))

    # 3. Custom DMKKernel subclass without eval_smooth still instantiates
    class _LegacyKernel(DMKKernel):
        dim = 2
        n_in = 1
        n_out = 1
        is_complex = False

        def eval_free_space(self, dx):
            return np.zeros(dx.shape[1])

        def eval_local_residual(self, dx, sigma):
            return np.zeros(dx.shape[1])

        def eval_diff_fourier(self, k_grid, sigma_fine, sigma_coarse):
            return np.zeros_like(k_grid[0])

        def eval_root_fourier(self, k_grid, sigma_root, r_trunc):
            return np.zeros_like(k_grid[0])

    legacy = _LegacyKernel()
    with pytest.raises(NotImplementedError):
        legacy.eval_smooth(dx, 0.1)


def test_volume_dmk_list1_validation_errors(cl_ctx_queue, tmp_path):
    """Verify clear validation errors for unsupported kernels, provenance, kind-2, and overrides."""
    ctx, queue = cl_ctx_queue
    mesh = MeshGen2D(2, 2, a=-0.5, b=0.5, queue=queue)
    _, _, tree, trav = build_geometry_info(ctx, queue, 2, 2, mesh, a=-0.5, b=0.5)
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_val.sqlite"), root_extent=1.0, queue=queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=8, radial_quad_order=21
    )
    nftable, _ = tm.get_table(2, "Laplace", 2, queue=queue, build_config=cfg)
    yuk_tbl_lam1, _ = tm.get_table(
        2, "Yukawa", 2, source_box_level=0, queue=queue, build_config=cfg, lam=1.0
    )
    lap = LaplaceDMKKernel(2)
    plan = select_dmk_parameters(2, lap, float(tree.root_extent), 1, eps=1e-6)

    with pytest.raises(ValueError, match="scalar isotropic"):
        VolumeDMKList1Evaluator(queue, tree, trav, StokesDMKKernel(2), plan, nftable)

    with pytest.raises(ValueError, match="potential_kind"):
        VolumeDMKList1Evaluator(
            queue, tree, trav, lap, plan, nftable, potential_kind=3
        )

    with pytest.raises(ValueError, match="unknown transform"):
        VolumeDMKList1Evaluator(
            queue, tree, trav, lap, plan, nftable, transform="bad"
        )

    # Kind-2 requires populated positive exterior normalizers
    with pytest.raises(ValueError, match="kernel_exterior_normalizers"):
        VolumeDMKList1Evaluator(
            queue, tree, trav, lap, plan, nftable, potential_kind=2
        )

    # Mismatched kernel family (Laplace table with YukawaDMKKernel)
    yuk1 = YukawaDMKKernel(2, lam=1.0)
    yuk2 = YukawaDMKKernel(2, lam=2.0)
    yuk_plan = select_dmk_parameters(2, yuk1, float(tree.root_extent), 1, eps=1e-6)
    with pytest.raises(ValueError, match="kernel family"):
        VolumeDMKList1Evaluator(queue, tree, trav, yuk1, yuk_plan, nftable)

    # Mismatched kernel parameter (lam=1.0 table with lam=2.0 kernel)
    with pytest.raises(ValueError, match="parameter lam"):
        VolumeDMKList1Evaluator(queue, tree, trav, yuk2, yuk_plan, yuk_tbl_lam1)

    # Single Yukawa table at root_extent=1.0 != active leaf extent 0.5
    with pytest.raises(ValueError, match="per-level list"):
        VolumeDMKList1Evaluator(queue, tree, trav, yuk1, yuk_plan, yuk_tbl_lam1)

    # Factory solver created with transform="cpu" honors evaluate(transform="gpu")
    # and restores absent _active_transform cleanly on exit
    solver = make_volume_dmk_solver(
        queue, tree, trav, lap, nftable, eps=1e-6, quad_order=2, transform="cpu"
    )
    assert solver.local_evaluator.transform == "auto"
    q_np = np.ones(tree.nsources, dtype=np.float64)
    w_np = mesh.get_q_weights()
    u_gpu = solver.evaluate(q_np, q_weights=w_np, transform="gpu")
    assert not hasattr(solver, "_active_transform")
    assert np.all(np.isfinite(u_gpu))
    launched = {
        k[-1]
        for k in getattr(solver.local_evaluator, "_list1_canon_executors", {})
        if k[0] == "list1_canon_csr"
    }
    assert "gpu" in launched
