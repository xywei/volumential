# SPDX-License-Identifier: MIT
"""Tests for table-free Box-DMK (SOG + heat-semigroup tail + volume projection)."""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from volumential.dmk import (
    BoxDMKLocalEvaluator,
    DMKBoxTreeSolver,
    LaplaceDMKKernel,
    StokesDMKKernel,
    YukawaDMKKernel,
    box_dmk_apply_laplacian_tail,
    box_dmk_csr_sog,
    box_dmk_directional_sog,
    build_1d_gaussian_box_matrices,
    build_1d_second_derivative_matrix,
    build_sog_decomposition,
    make_box_dmk_solver,
    make_volume_dmk_solver,
    select_dmk_parameters,
)
from volumential.dmk import ops as dmk_ops
from volumential.dmk.box_dmk import _compute_tail_gammas
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.table import (
    DuffyBuildConfig,
    NearFieldInteractionTable,
)
from volumential.tables.cache import NearFieldInteractionTableManager


@pytest.fixture
def cl_ctx_queue(fp64_queue):
    """Shared FP64 OpenCL context and command queue."""
    return fp64_queue.context, fp64_queue


def _record_dmk_schedule_kinds(monkeypatch) -> list[tuple[str, str]]:
    """Wrap Box-DMK schedule builders to record ``(builder_name, transform_kind)``."""
    recorded: list[tuple[str, str]] = []
    specs = (
        ("box_dmk_sog_sweep_schedule", 0),
        ("box_dmk_sog_reduce_schedule", 0),
        ("box_dmk_csr_sog_axis_schedule", 0),
        ("box_dmk_csr_sog_reduce_schedule", 0),
        ("box_dmk_laplacian_schedule", 1),
        ("box_dmk_scaled_add_schedule", 0),
    )
    for name, kind_pos in specs:
        orig = getattr(dmk_ops, name)

        def _make_wrapper(fn, fn_name, pos):
            def _wrapped(*args, **kwargs):
                kind = kwargs.get("transform_kind", args[pos])
                recorded.append((fn_name, kind))
                return fn(*args, **kwargs)

            return _wrapped

        monkeypatch.setattr(dmk_ops, name, _make_wrapper(orig, name, kind_pos))
    return recorded


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("transform", ["cpu", "gpu"])
def test_box_dmk_directional_and_csr_sog_parity(
    cl_ctx_queue, dim, transform, monkeypatch
):
    """Verify directional and CSR SOG Loopy kernels match a NumPy reference."""
    _, queue = cl_ctx_queue
    rng = np.random.default_rng(42 + dim)
    grid_shape = (3, 3) if dim == 2 else (2, 2, 2)
    coords = list(itertools.product(*[range(s) for s in grid_shape]))
    coord_to_idx = {c: i for i, c in enumerate(coords)}
    n_leaves = len(coords)
    q = 4
    n_m = 5

    f_leaf = rng.standard_normal((n_leaves, *([q] * dim))).astype(np.float64)
    # 3 same-level 1D matrices: -1 (ap), 0 (a0), +1 (am)
    mats = rng.standard_normal((n_m, 3, q, q)).astype(np.float64)
    c_weights = rng.uniform(0.1, 1.5, size=(n_m,)).astype(np.float64)

    # Directional neighbor tables
    nbr_minus = []
    nbr_plus = []
    for ax in range(dim):
        nm = np.full(n_leaves, -1, dtype=np.int32)
        np_ = np.full(n_leaves, -1, dtype=np.int32)
        for i, c in enumerate(coords):
            cm = tuple(c[a] - (1 if a == ax else 0) for a in range(dim))
            cp = tuple(c[a] + (1 if a == ax else 0) for a in range(dim))
            if cm in coord_to_idx:
                nm[i] = coord_to_idx[cm]
            if cp in coord_to_idx:
                np_[i] = coord_to_idx[cp]
        nbr_minus.append(nm)
        nbr_plus.append(np_)

    # Equivalent CSR pair list
    csr_starts = [0]
    pair_sbox = []
    pair_lev = []
    pair_mids = [[] for _ in range(dim)]
    offsets = list(itertools.product((-1, 0, 1), repeat=dim))
    ref = np.zeros_like(f_leaf)
    for bt, c_t in enumerate(coords):
        for off in offsets:
            c_s = tuple(c_t[a] - off[a] for a in range(dim))
            if c_s not in coord_to_idx:
                continue
            bs = coord_to_idx[c_s]
            pair_sbox.append(bs)
            pair_lev.append(0)
            # c_t - c_s = +off -> shift code = off + 1 in {0, 1, 2}
            codes = [off[a] + 1 for a in range(dim)]
            for ax in range(dim):
                pair_mids[ax].append(codes[ax])
            for m in range(n_m):
                tmp = f_leaf[bs]
                for ax in range(dim):
                    tmp = np.moveaxis(
                        np.tensordot(mats[m, codes[ax]], tmp, axes=([1], [ax])), 0, ax
                    )
                ref[bt] += c_weights[m] * tmp
        csr_starts.append(len(pair_sbox))

    recorded = _record_dmk_schedule_kinds(monkeypatch)
    out_dir, e1 = box_dmk_directional_sog(
        queue,
        f_leaf,
        np.ascontiguousarray(mats[:, 1]),
        np.ascontiguousarray(mats[:, 2]),
        np.ascontiguousarray(mats[:, 0]),
        c_weights,
        nbr_minus,
        nbr_plus,
        transform=transform,
    )
    dir_calls = list(recorded)
    recorded.clear()
    out_csr, e2 = box_dmk_csr_sog(
        queue,
        f_leaf,
        mats,
        c_weights[:, None],
        np.asarray(csr_starts, dtype=np.int32),
        np.asarray(pair_sbox, dtype=np.int32),
        np.asarray(pair_lev, dtype=np.int32),
        np.asarray(pair_mids, dtype=np.int32),
        transform=transform,
    )
    csr_calls = list(recorded)
    e1.wait()
    e2.wait()

    if transform == "gpu":
        assert ("box_dmk_sog_sweep_schedule", "gpu") in dir_calls
        assert ("box_dmk_sog_reduce_schedule", "gpu") in dir_calls
        assert all(kind == "gpu" for _, kind in dir_calls), dir_calls
        assert ("box_dmk_csr_sog_axis_schedule", "gpu") in csr_calls
        assert ("box_dmk_csr_sog_reduce_schedule", "gpu") in csr_calls
        assert all(kind == "gpu" for _, kind in csr_calls), csr_calls

    got_dir = out_dir.get(queue=queue)
    got_csr = out_csr.get(queue=queue)
    assert np.linalg.norm(got_dir - ref) / np.linalg.norm(ref) < 1e-13
    assert np.linalg.norm(got_csr - ref) / np.linalg.norm(ref) < 1e-13


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("transform", ["cpu", "gpu"])
def test_box_dmk_laplacian_tail_kernel(cl_ctx_queue, dim, transform, monkeypatch):
    """Verify fused leaf Laplacian tail Loopy kernel against exact NumPy sum."""
    _, queue = cl_ctx_queue
    import pyopencl.array as cla

    rng = np.random.default_rng(100 + dim)
    n_leaves = 7
    q = 5
    d2 = build_1d_second_derivative_matrix(q)
    f_leaf = rng.standard_normal((n_leaves, *([q] * dim))).astype(np.float64)
    inv_h2 = rng.uniform(1.0, 16.0, size=(n_leaves,)).astype(np.float64)
    gammas = [rng.uniform(1e-5, 1e-3, size=(n_leaves,)).astype(np.float64) for _ in range(4)]

    # Exact NumPy reference
    ref = np.zeros_like(f_leaf)
    cur = f_leaf.copy()
    for n, g in enumerate(gammas):
        ref += g.reshape(n_leaves, *([1] * dim)) * cur
        if n + 1 < len(gammas):
            nxt = np.zeros_like(cur)
            for ax in range(dim):
                nxt += np.moveaxis(
                    np.tensordot(d2, cur, axes=([1], [ax + 1])), 0, ax + 1
                )
            cur = inv_h2.reshape(n_leaves, *([1] * dim)) * nxt

    recorded = _record_dmk_schedule_kinds(monkeypatch)
    u_dev = cla.zeros(queue, f_leaf.shape, dtype=np.float64)
    _, evt = box_dmk_apply_laplacian_tail(
        queue, f_leaf, d2, inv_h2, gammas, u_dev, transform=transform
    )
    evt.wait()
    if transform == "gpu":
        assert ("box_dmk_laplacian_schedule", "gpu") in recorded
        assert all(kind == "gpu" for _, kind in recorded), recorded
    got = u_dev.get(queue=queue)
    assert np.linalg.norm(got - ref) / np.linalg.norm(ref) < 1e-13


def test_box_dmk_2d_uniform_laplace_vs_list1_and_exact(cl_ctx_queue, tmp_path):
    """2D uniform Laplace: Box-DMK matches List-1 DMK and exact Gaussian potential."""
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

    dmk_knl = LaplaceDMKKernel(dim)
    box_solver = make_box_dmk_solver(queue, tree, dmk_knl, eps=1e-9, q_order=q_order)
    assert isinstance(box_solver.local_evaluator, BoxDMKLocalEvaluator)
    assert box_solver.local_evaluator.use_directional is True

    u_box_cpu = box_solver.evaluate(f_src, q_weights=w_np, transform="cpu")
    u_box_gpu = box_solver.evaluate(f_src, q_weights=w_np, transform="gpu")
    u_box_noweight = box_solver.evaluate(f_src, transform="cpu")

    # Compare against List 1 table DMK on the exact same tree
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_boxdmk_2d.sqlite"), root_extent=2.0, queue=queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=16, radial_quad_order=35
    )
    nftable, _ = tm.get_table(dim, "Laplace", q_order, queue=queue, build_config=cfg)
    list1_solver = make_volume_dmk_solver(
        queue, tree, trav, dmk_knl, nftable, eps=1e-9, quad_order=q_order
    )
    u_list1 = list1_solver.evaluate(f_src, q_weights=w_np, transform="cpu")

    # Note: Box-DMK uses exact polynomial volume projection across List 2+ while
    # VolumeDMKList1Evaluator uses q-point GL quadrature outside List 1, so the
    # two agree up to the tiny O(1e-7) non-List-1 quadrature difference.
    assert np.max(np.abs(u_box_cpu - u_list1)) < 5e-7
    assert np.max(np.abs(u_box_cpu - u_exact)) < 5e-4
    assert np.max(np.abs(u_box_cpu - u_box_gpu)) < 1e-13
    assert np.max(np.abs(u_box_cpu - u_box_noweight)) < 1e-14


def test_box_dmk_2d_adaptive_graded_laplace_vs_list1_and_exact(cl_ctx_queue, tmp_path):
    """2D 2:1 graded adaptive Laplace: table-free Box-DMK matches List-1 DMK and exact."""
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

    pts = mesh.get_q_points()
    w_np = mesh.get_q_weights()
    r2 = np.sum(pts * pts, axis=1)
    u_exact = np.exp(-alpha * r2)
    f_src = -(4.0 * alpha * alpha * r2 - 4.0 * alpha) * u_exact

    _, _, tree, trav = build_geometry_info(ctx, queue, dim, q_order, mesh, a=a, b=b)

    dmk_knl = LaplaceDMKKernel(dim)
    box_solver = make_box_dmk_solver(
        queue, tree, dmk_knl, trav=trav, eps=1e-9, q_order=q_order
    )
    assert isinstance(box_solver.local_evaluator, BoxDMKLocalEvaluator)
    assert box_solver.local_evaluator.use_directional is False

    u_box_cpu = box_solver.evaluate(f_src, q_weights=w_np, transform="cpu")
    u_box_gpu = box_solver.evaluate(f_src, q_weights=w_np, transform="gpu")

    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_boxdmk_2d_adapt.sqlite"), root_extent=2.0, queue=queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=16, radial_quad_order=35
    )
    nftable, _ = tm.get_table(dim, "Laplace", q_order, queue=queue, build_config=cfg)
    list1_solver = make_volume_dmk_solver(
        queue, tree, trav, dmk_knl, nftable, eps=1e-9, quad_order=q_order
    )
    u_list1 = list1_solver.evaluate(f_src, q_weights=w_np, transform="cpu")

    # Exact polynomial source (f = 1) tests 2:1 adaptive Box-DMK vs List 1
    # directly across all same-level, coarse-to-fine, and fine-to-coarse pairs.
    f_const = np.ones_like(w_np)
    u_box_c = box_solver.evaluate(f_const, q_weights=w_np, transform="cpu")
    u_list1_c = list1_solver.evaluate(f_const, q_weights=w_np, transform="cpu")
    assert np.max(np.abs(u_box_c - u_list1_c)) < 5e-7

    # For sharply peaked alpha=160 at q=4, Box-DMK and List 1 match u_exact
    # identically (~1.75e-4) and differ by the O(3e-6) List 2/4 quadrature gap.
    assert np.max(np.abs(u_box_cpu - u_list1)) < 5e-6
    assert np.max(np.abs(u_box_cpu - u_exact)) < 5e-4
    assert np.max(np.abs(u_box_cpu - u_box_gpu)) < 1e-13


def test_box_dmk_3d_high_order_laplace_table_free(cl_ctx_queue, monkeypatch):
    """3D Laplace at q=4 and high-order q=6: zero table build, spectral convergence."""
    ctx, queue = cl_ctx_queue
    dim = 3
    a, b = -0.5, 0.5
    alpha = 55.0
    dmk_knl = LaplaceDMKKernel(dim)

    def _forbid_table_build(*args, **kwargs):
        raise AssertionError("Box-DMK must not invoke NearFieldInteractionTable.build_table")

    monkeypatch.setattr(NearFieldInteractionTable, "build_table", _forbid_table_build)

    errs = {}
    for q_order in (4, 6):
        mesh = MeshGen3D(q_order, 3, a=a, b=b, queue=queue)
        pts = mesh.get_q_points()
        w_np = mesh.get_q_weights()
        r2 = np.sum(pts * pts, axis=1)
        u_exact = np.exp(-alpha * r2)
        f_src = -(4.0 * alpha * alpha * r2 - 6.0 * alpha) * u_exact
        _, _, tree, _ = build_geometry_info(ctx, queue, dim, q_order, mesh, a=a, b=b)

        solver = make_box_dmk_solver(queue, tree, dmk_knl, eps=1e-7, q_order=q_order)

        u_cpu = solver.evaluate(f_src, q_weights=w_np, transform="cpu")
        u_gpu = solver.evaluate(f_src, q_weights=w_np, transform="gpu")
        assert np.max(np.abs(u_cpu - u_gpu)) < 1e-12
        errs[q_order] = float(np.max(np.abs(u_cpu - u_exact)))

    # High-order q=6 achieves >30x sharper accuracy than q=4 on the same 4^3 mesh
    assert errs[4] < 1e-2
    assert errs[6] < 5e-4
    assert errs[6] < 0.05 * errs[4]


@pytest.mark.parametrize(
    ("dim", "q_order", "n_levels", "alpha", "lam", "tol"),
    [
        pytest.param(2, 5, 4, 160.0, 2.5, 5e-4, id="yukawa-2d"),
        pytest.param(3, 6, 3, 55.0, 2.0, 5e-4, id="yukawa-3d"),
    ],
)
def test_box_dmk_yukawa_exact_gaussian(cl_ctx_queue, dim, q_order, n_levels, alpha, lam, tol):
    """2D and 3D Yukawa volume potentials via table-free Box-DMK match exact Gaussian."""
    ctx, queue = cl_ctx_queue
    a, b = -0.5, 0.5
    mesh = (
        MeshGen2D(q_order, n_levels, a=a, b=b, queue=queue)
        if dim == 2
        else MeshGen3D(q_order, n_levels, a=a, b=b, queue=queue)
    )
    pts = mesh.get_q_points()
    w_np = mesh.get_q_weights()
    r2 = np.sum(pts * pts, axis=1)
    u_exact = np.exp(-alpha * r2)
    # (-Delta + lam^2) exp(-alpha r^2) = (lam^2 + 2*dim*alpha - 4*alpha^2*r^2) u_exact
    f_src = (lam * lam + 2.0 * dim * alpha - 4.0 * alpha * alpha * r2) * u_exact

    _, _, tree, _ = build_geometry_info(ctx, queue, dim, q_order, mesh, a=a, b=b)
    solver = make_box_dmk_solver(
        queue, tree, YukawaDMKKernel(dim, lam=lam), eps=1e-7, q_order=q_order
    )
    u_cpu = solver.evaluate(f_src, q_weights=w_np, transform="cpu")
    u_gpu = solver.evaluate(f_src, q_weights=w_np, transform="gpu")

    assert np.max(np.abs(u_cpu - u_exact)) < tol
    assert np.max(np.abs(u_cpu - u_gpu)) < 1e-12


def test_box_dmk_validation_and_helpers(cl_ctx_queue):
    """Verify clear errors, strongly screened Yukawa tails, and gamma_0 fast path."""
    import pyopencl.array as cla

    ctx, queue = cl_ctx_queue
    sog = build_sog_decomposition(3, 6, 0.18, 1e-7)
    assert sog.deltas_unit.ndim == 1 and sog.deltas_unit.size >= 6
    mats = build_1d_gaussian_box_matrices(6, sog.deltas_unit, include_adaptive=True)
    assert mats.shape == (sog.deltas_unit.size, 11, 6, 6)

    # Strongly screened Yukawa tail (lam^2 * t_min >> 1): gamma_0 == 1 / lam^2
    g_screened = _compute_tail_gammas(t_min_phys=8.5e-4, lam=3000.0, tail_order=2)
    assert abs(g_screened[0] - (1.0 / 3000.0**2)) / (1.0 / 3000.0**2) < 1e-13

    # gamma_0-only tail avoids evaluating Laplacian (zero overflow/NaN)
    f_huge = np.array([[[1e200]]], dtype=np.float64)
    u_dev = cla.zeros(queue, (1, 1, 1), dtype=np.float64)
    _, evt = box_dmk_apply_laplacian_tail(
        queue,
        f_huge,
        np.array([[2.0]], dtype=np.float64),
        np.array([1e200], dtype=np.float64),
        [np.array([1.0], dtype=np.float64)],
        u_dev,
        transform="cpu",
    )
    evt.wait()
    assert np.all(np.isfinite(u_dev.get(queue=queue)))
    assert u_dev.get(queue=queue)[0, 0, 0] == 1e200

    mesh = MeshGen2D(4, 2, a=-0.5, b=0.5, queue=queue)
    _, _, tree, _ = build_geometry_info(ctx, queue, 2, 4, mesh, a=-0.5, b=0.5)
    with pytest.raises(
        TypeError,
        match="LaplaceDMKKernel, YukawaDMKKernel, and HelmholtzDMKKernel",
    ):
        make_box_dmk_solver(queue, tree, StokesDMKKernel(2), eps=1e-6)

    # volume_projection=True without local_evaluator must reject include_local=True
    plan = select_dmk_parameters(2, LaplaceDMKKernel(2), eps=1e-6, root_extent=1.0, nlevels=2)
    vol_only = DMKBoxTreeSolver(
        queue, tree, LaplaceDMKKernel(2), plan, q_order=4, volume_projection=True
    )
    f_ones = np.ones(tree.nsources, dtype=np.float64)
    with pytest.raises(ValueError, match="volume_projection=True requires"):
        vol_only.evaluate(f_ones, include_local=True)
    # Smooth-only volume pass (include_local=False) stays allowed
    u_smooth = vol_only.evaluate(f_ones, include_local=False)
    assert u_smooth.shape == (tree.nsources,) and np.all(np.isfinite(u_smooth))

    # make_box_dmk_solver forwards max_workspace_bytes and slab-chunked matches single-shot
    mesh3 = MeshGen2D(3, 4, a=-0.5, b=0.5, queue=queue)
    _, _, tree3, _ = build_geometry_info(ctx, queue, 2, 3, mesh3, a=-0.5, b=0.5)
    f3 = np.sin(mesh3.get_q_points()[:, 0]) + np.cos(mesh3.get_q_points()[:, 1])
    w3 = mesh3.get_q_weights()
    b_full = make_box_dmk_solver(queue, tree3, LaplaceDMKKernel(2), eps=1e-6, q_order=3)
    b_slab = make_box_dmk_solver(
        queue, tree3, LaplaceDMKKernel(2), eps=1e-6, q_order=3, max_workspace_bytes=1
    )
    assert any(p.slabs is not None for p in b_slab.diff_pw_plans)
    u_bf = b_full.evaluate(f3, q_weights=w3, transform="cpu")
    u_bs = b_slab.evaluate(f3, q_weights=w3, transform="cpu")
    assert np.max(np.abs(u_bs - u_bf)) < 1e-13


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("eps", [1e-6, 1e-9])
def test_box_dmk_sog_self_modes_activate_with_eps(cl_ctx_queue, dim, eps):
    """Verify eps-scaled self-only SOG routing activates without accuracy regression."""
    ctx, queue = cl_ctx_queue
    q_order = 8 if dim == 2 else 4
    nlevels = 4 if dim == 2 else 3
    a, b = -0.5, 0.5
    alpha = 140.0 if dim == 2 else 60.0

    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q_order, nlevels, a=a, b=b, queue=queue)
    pts = mesh.get_q_points()
    r2 = np.sum(pts * pts, axis=1)
    u_exact = np.exp(-alpha * r2)
    f_src = -(4.0 * alpha * alpha * r2 - 2.0 * dim * alpha) * u_exact
    _, _, tree, _ = build_geometry_info(ctx, queue, dim, q_order, mesh, a=a, b=b)

    knl = LaplaceDMKKernel(dim)
    solver = make_box_dmk_solver(queue, tree, knl, eps=eps, q_order=q_order)
    loc = solver.local_evaluator
    assert isinstance(loc, BoxDMKLocalEvaluator)
    assert loc.use_directional
    assert loc._n_self_modes > 0, (
        f"Expected eps-scaled self-only SOG modes to activate for {dim}D eps={eps}"
    )

    u_self = solver.evaluate(f_src)

    # Compare directly against routing ALL modes through the full neighbor stencil
    import pyopencl.array as cla

    mats_all = build_1d_gaussian_box_matrices(
        loc.q_order, loc.sog.deltas_unit, include_adaptive=False
    )
    b_uni = float(tree.root_extent) * (0.5 ** (nlevels - 1))
    c_all = (b_uni * b_uni) * loc.sog.base_weights_unit
    loc_all = BoxDMKLocalEvaluator(
        queue, tree, knl, solver.plan, q_order=q_order
    )
    loc_all._n_self_modes = 0
    loc_all._n_nbr_modes = int(mats_all.shape[0])
    loc_all._self_a0_dev = None
    loc_all._self_c_weights_dev = None
    loc_all._a0_dev = cla.to_device(
        queue, np.ascontiguousarray(mats_all[:, 1], dtype=np.float64)
    )
    loc_all._am_dev = cla.to_device(
        queue, np.ascontiguousarray(mats_all[:, 2], dtype=np.float64)
    )
    loc_all._ap_dev = cla.to_device(
        queue, np.ascontiguousarray(mats_all[:, 0], dtype=np.float64)
    )
    loc_all._c_weights_dev = cla.to_device(
        queue, np.ascontiguousarray(c_all, dtype=np.float64)
    )
    solver.local_evaluator = loc_all
    u_full = solver.evaluate(f_src)

    routing_diff = float(np.linalg.norm(u_self - u_full) / np.linalg.norm(u_full))
    assert routing_diff < 0.1 * eps, (
        f"{dim}D eps={eps} self-mode routing diff={routing_diff:.3e} "
        f"({loc._n_self_modes} self modes)"
    )
    rel_l2 = float(np.linalg.norm(u_self - u_exact) / np.linalg.norm(u_exact))
    rel_l2_full = float(np.linalg.norm(u_full - u_exact) / np.linalg.norm(u_exact))
    assert rel_l2 <= rel_l2_full + eps
