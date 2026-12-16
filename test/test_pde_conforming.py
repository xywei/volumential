# SPDX-License-Identifier: MIT
"""Tests for PDE-conforming and modal-compressed leaf acceleration on Sumpy wranglers."""

from __future__ import annotations

import numpy as np
import pyopencl.array as cla
import pytest
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sk

from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.table import DuffyBuildConfig
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
    PDEConformingBoxcodeEngine,
    PDEConformingConfig,
)
from volumential.fmm.pde_conforming import (
    normalize_pde_conforming_config,
    select_chebyshev_mode_indices,
)
from volumential.fmm.pde_conforming.basis import (
    _build_1d_gl_to_cheb,
    _build_exact_oh_symmetric_particular_solver_cheb,
    _build_octant_butterfly_meta,
    _build_particular_solver_derivatives,
    _fold_modal_to_octant_matrix,
    _mode_parity,
    _strip_muted_bubbles_basis,
)


def _exact_gaussian(dim: int, pts: np.ndarray, alpha: float = 20.0):
    r2 = np.sum(pts * pts, axis=0)
    u = np.exp(-alpha * r2)
    f = (2.0 * dim * alpha - 4.0 * (alpha**2) * r2) * u
    return f, u


def _make_laplace_tree_indep(ctx, dim: int, *, conforming: bool = True):
    knl = sk.LaplaceKernel(dim)
    if conforming:
        mp_cls = sem.LinearPDEConformingVolumeTaylorMultipoleExpansion
        loc_cls = sel.LinearPDEConformingVolumeTaylorLocalExpansion
    else:
        mp_cls = sem.VolumeTaylorMultipoleExpansion
        loc_cls = sel.VolumeTaylorLocalExpansion
    return FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda o, use_rscale=True: mp_cls(
            knl, o, use_rscale=use_rscale
        ),
        local_expansion_factory=lambda o, use_rscale=True: loc_cls(
            knl, o, use_rscale=use_rscale
        ),
        target_kernels=[knl],
    )


def _build_mesh_and_table(ctx, queue, tmp_path, *, dim: int, q: int, level: int, adaptive: bool = False):
    a, b = -1.0, 1.0
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q, level, a=a, b=b, queue=queue)
    if adaptive:
        for _ in range(2):
            ctrs = mesh.get_cell_centers()
            r = np.linalg.norm(ctrs, axis=1)
            mesh.update_mesh(-r, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0)
    q_pts, q_w, tree, trav = build_geometry_info(ctx, queue, dim, q, mesh, a=a, b=b)
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)

    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_pde_{dim}d_q{q}.sqlite"), root_extent=2.0, queue=queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=16 if dim == 2 else 8,
        radial_quad_order=35 if dim == 2 else 15,
    )
    tbl, _ = tm.get_table(dim, "Laplace", q_order=q, queue=queue, build_config=cfg)
    return pts_np, w_np, tree, trav, tbl


# ---------------------------------------------------------------------------
# Unit tests: config, octant parity folding, oblique muted-bubble stripping
# ---------------------------------------------------------------------------


def test_pde_conforming_config_validation():
    assert normalize_pde_conforming_config(None) is None
    assert normalize_pde_conforming_config(False) is None
    cfg_default = normalize_pde_conforming_config(True)
    assert cfg_default == PDEConformingConfig()
    assert normalize_pde_conforming_config("auto") == PDEConformingConfig()
    assert cfg_default.source_truncation == "max"
    assert cfg_default.strip_muted is True
    assert cfg_default.harm_deg is None
    assert cfg_default.truncate_l2p is False

    cfg_dict = normalize_pde_conforming_config({"source_truncation": "euclidean", "harm_deg": 7})
    assert cfg_dict is not None
    assert cfg_dict.source_truncation == "euclidean"
    assert cfg_dict.harm_deg == 7

    assert normalize_pde_conforming_config(PDEConformingConfig(enabled=False)) is None

    with pytest.raises(ValueError, match="source_truncation"):
        PDEConformingConfig(source_truncation="invalid")
    with pytest.raises(ValueError, match="transform"):
        PDEConformingConfig(transform="fpga")
    with pytest.raises(ValueError, match="harm_deg"):
        PDEConformingConfig(harm_deg=-1)
    with pytest.raises(TypeError, match="harm_deg"):
        PDEConformingConfig(harm_deg=-0.5)  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="harm_deg"):
        PDEConformingConfig(harm_deg=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="pde_conforming"):
        normalize_pde_conforming_config("yes")
    with pytest.raises(TypeError, match="pde_conforming"):
        normalize_pde_conforming_config(123)  # type: ignore[arg-type]


@pytest.mark.parametrize(("dim", "q"), [(2, 3), (2, 4), (2, 6), (3, 3), (3, 4)])
def test_octant_folding_exact_even_and_odd_orders(fp64_queue, dim: int, q: int):
    queue = fp64_queue
    xi_1d, _, _, _ = _build_1d_gl_to_cheb(q)
    grids = np.meshgrid(*([xi_1d] * dim), indexing="ij")
    pts = np.stack([g.ravel() for g in grids], axis=0)
    modes = select_chebyshev_mode_indices(dim, q, "max")
    S_up = _build_exact_oh_symmetric_particular_solver_cheb(dim, modes, pts)
    col_par = [_mode_parity(m) for m in modes]

    oct_meta = _build_octant_butterfly_meta(queue, dim, q, np.dtype(np.float64))
    # _fold_modal_to_octant_matrix verifies exact reconstruction internally (<1e-11)
    M_oct = _fold_modal_to_octant_matrix(S_up, col_par, oct_meta, verify_tol=1e-13)
    nnz_oct = int(np.count_nonzero(np.abs(M_oct) > 1e-14))
    assert nnz_oct <= oct_meta.n_oct * len(modes)


@pytest.mark.parametrize(("dim", "q", "expected_mut"), [(2, 6, 4), (2, 8, 16), (3, 6, 8)])
def test_oblique_muted_bubble_stripping_properties(dim: int, q: int, expected_mut: int):
    xi_1d, w_1d, _, _ = _build_1d_gl_to_cheb(q)
    grids = np.meshgrid(*([xi_1d] * dim), indexing="ij")
    pts = np.stack([g.ravel() for g in grids], axis=0)
    modes = select_chebyshev_mode_indices(dim, q, "max")
    P_act, R_act, P_mut, U_mut_by_alpha = _strip_muted_bubbles_basis(dim, modes, pts)
    U_mut = U_mut_by_alpha[(0,) * dim]

    assert P_mut.shape[0] == expected_mut
    assert R_act.shape[1] == len(modes) - expected_mut
    assert U_mut.shape == (q**dim, expected_mut)

    # Smooth low-degree polynomials (total degree < 4) must have ZERO muted-bubble amplitude!
    for i, m in enumerate(modes):
        if sum(m) < 4:
            e = np.zeros(len(modes))
            e[i] = 1.0
            assert np.max(np.abs(P_mut @ e)) < 1e-14


# ---------------------------------------------------------------------------
# End-to-end FMM accuracy, stage parity, cpu/gpu parity, adaptive, and fallbacks
# ---------------------------------------------------------------------------


def test_2d_uniform_exact_stage_parity_and_options(fp64_queue, tmp_path):
    queue = fp64_queue
    ctx = queue.context
    dim, q, level, p_fmm = 2, 6, 4, 10
    pts_np, w_np, tree, trav, tbl = _build_mesh_and_table(
        ctx, queue, tmp_path, dim=dim, q=q, level=level
    )
    f_np, u_ex = _exact_gaussian(dim, pts_np, alpha=20.0)
    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)

    ti = _make_laplace_tree_indep(ctx, dim, conforming=True)
    l2o = lambda k, o, t, lev: p_fmm
    bw = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=False,
    )
    assert bw._pde_conforming_engine is None
    # Default pde_conforming="auto" activates automatically for q >= 3 and list1_backend="auto"
    w_auto = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    assert w_auto._pde_conforming_engine is not None
    # Explicit list1_backend="loopy" disables auto activation
    w_loopy = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True, "list1_backend": "loopy"},
    )
    assert w_loopy._pde_conforming_engine is None
    u_base = drive_volume_fmm(trav, bw, sw_dev, f_dev)[0].get(queue)
    err_base = float(np.linalg.norm(u_base - u_ex) / np.linalg.norm(u_ex))
    assert err_base < 1e-5

    # 1. Isolated P2M & L2P exact parity (max, strip=False, truncate_l2p=False)
    w_exact = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(
            source_truncation="max",
            strip_muted=False,
            truncate_l2p=False,
            transform="cpu",
        ),
    )
    assert isinstance(w_exact._pde_conforming_engine, PDEConformingBoxcodeEngine)
    sw_tree = bw.reorder_sources(sw_dev)
    mp_b, _ = bw.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    mp_p, _ = w_exact.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    assert np.linalg.norm(mp_p.get(queue) - mp_b.get(queue)) / np.linalg.norm(mp_b.get(queue)) < 1e-13

    mp_c, _ = bw.coarsen_multipoles(
        trav.level_start_source_parent_box_nrs, trav.source_parent_boxes, mp_b
    )
    loc_b, _ = bw.multipole_to_local(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        trav.from_sep_siblings_starts,
        trav.from_sep_siblings_lists,
        mp_c,
    )
    loc_b, _ = bw.refine_locals(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        loc_b,
    )
    l_b, _ = bw.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc_b)
    l_p, _ = w_exact.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc_b)
    assert np.linalg.norm(l_p[0].get(queue) - l_b[0].get(queue)) / np.linalg.norm(l_b[0].get(queue)) < 1e-13

    # 2. Default pde_conforming=True (max + strip), cpu vs gpu transform agreement
    w_cpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(transform="cpu"),
    )
    w_gpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(transform="gpu"),
    )
    u_cpu = drive_volume_fmm(trav, w_cpu, sw_dev, f_dev)[0].get(queue)
    u_gpu = drive_volume_fmm(trav, w_gpu, sw_dev, f_dev)[0].get(queue)
    assert np.linalg.norm(u_cpu - u_gpu) / np.linalg.norm(u_cpu) < 1e-13
    assert np.linalg.norm(u_cpu - u_ex) / np.linalg.norm(u_ex) < 5e-5

    # 3. Repeated solve with a second distinct RHS verifies zero stale cache state
    f2_np, u2_ex = _exact_gaussian(dim, pts_np, alpha=30.0)
    u2_cpu = drive_volume_fmm(
        trav, w_cpu, cla.to_device(queue, f2_np * w_np), cla.to_device(queue, f2_np)
    )[0].get(queue)
    assert np.linalg.norm(u2_cpu - u2_ex) / np.linalg.norm(u2_ex) < 2e-4

    # 4. Opt-in euclidean source truncation
    w_l2 = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming={"source_truncation": "euclidean", "transform": "cpu"},
    )
    assert w_l2._pde_conforming_engine is not None
    u_l2 = drive_volume_fmm(trav, w_l2, sw_dev, f_dev)[0].get(queue)
    assert w_l2._pde_conforming_engine.n_src < q**dim
    assert np.linalg.norm(u_l2 - u_ex) / np.linalg.norm(u_ex) < 2e-4

    # 5. list1_only=True and exclude_list1=True modes
    u_l1_base = drive_volume_fmm(trav, bw, sw_dev, f_dev, list1_only=True)[0].get(queue)
    u_l1_pde = drive_volume_fmm(trav, w_cpu, sw_dev, f_dev, list1_only=True)[0].get(queue)
    assert np.linalg.norm(u_l1_pde - u_l1_base) / np.linalg.norm(u_l1_base) < 2e-3

    u_far_base = drive_volume_fmm(trav, bw, sw_dev, f_dev, exclude_list1=True)[0].get(queue)
    u_far_pde = drive_volume_fmm(trav, w_exact, sw_dev, f_dev, exclude_list1=True)[0].get(queue)
    assert np.linalg.norm(u_far_pde - u_far_base) / np.linalg.norm(u_far_base) < 1e-13

    # 6. Standalone eval_direct must not consume cached modes from an earlier form_multipoles
    w_cpu.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    z_out, _ = w_cpu.eval_direct(
        trav.target_boxes,
        trav.neighbor_source_boxes_starts,
        trav.neighbor_source_boxes_lists,
        cla.zeros_like(f_dev),
    )
    assert float(np.max(np.abs(z_out[0].get(queue)))) == 0.0

    # 7. check_finite=True disables deferral so full List 1 output is checked
    u_cf = drive_volume_fmm(trav, w_cpu, sw_dev, f_dev, check_finite=True)[0].get(queue)
    assert np.linalg.norm(u_cf - u_cpu) / np.linalg.norm(u_cpu) < 1e-13


def test_2d_adaptive_multilevel_log_displacement(fp64_queue, tmp_path):
    queue = fp64_queue
    ctx = queue.context
    dim, q, level, p_fmm = 2, 4, 3, 8
    pts_np, w_np, tree, trav, tbl = _build_mesh_and_table(
        ctx, queue, tmp_path, dim=dim, q=q, level=level, adaptive=True
    )
    assert tree.nlevels >= 5
    f_np, u_ex = _exact_gaussian(dim, pts_np, alpha=20.0)
    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)

    ti = _make_laplace_tree_indep(ctx, dim, conforming=True)
    l2o = lambda k, o, t, lev: p_fmm
    for tf in ("cpu", "gpu"):
        w = FPNDSumpyExpansionWrangler(
            ti, queue, trav, np.float64, l2o, tbl, q,
            list1_extra_kwargs={"infer_kernel_scaling": True},
            pde_conforming=PDEConformingConfig(transform=tf),
        )
        u = drive_volume_fmm(trav, w, sw_dev, f_dev)[0].get(queue)
        assert np.linalg.norm(u - u_ex) / np.linalg.norm(u_ex) < 3e-4


@pytest.mark.parametrize(("q", "level", "adaptive"), [(3, 3, False), (4, 3, False), (3, 2, True)])
def test_3d_uniform_and_adaptive_even_and_odd_q(fp64_queue, tmp_path, q: int, level: int, adaptive: bool):
    queue = fp64_queue
    ctx = queue.context
    dim = 3
    p_fmm = q + 2
    pts_np, w_np, tree, trav, tbl = _build_mesh_and_table(
        ctx, queue, tmp_path, dim=dim, q=q, level=level, adaptive=adaptive
    )
    f_np, u_ex = _exact_gaussian(dim, pts_np, alpha=15.0)
    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)

    ti = _make_laplace_tree_indep(ctx, dim, conforming=True)
    l2o = lambda k, o, t, lev: p_fmm
    bw = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=False,
    )
    u_base = drive_volume_fmm(trav, bw, sw_dev, f_dev)[0].get(queue)
    err_base = float(np.linalg.norm(u_base - u_ex) / np.linalg.norm(u_ex))

    w_cpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(transform="cpu"),
    )
    w_gpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(transform="gpu"),
    )
    u_cpu = drive_volume_fmm(trav, w_cpu, sw_dev, f_dev)[0].get(queue)
    u_gpu = drive_volume_fmm(trav, w_gpu, sw_dev, f_dev)[0].get(queue)
    err_pde = float(np.linalg.norm(u_cpu - u_ex) / np.linalg.norm(u_ex))

    assert np.linalg.norm(u_cpu - u_gpu) / np.linalg.norm(u_cpu) < 1e-13
    assert err_pde < max(2.5 * err_base, 1e-3)


def test_incompatible_configurations_fall_back_cleanly(fp64_queue, tmp_path):
    queue = fp64_queue
    ctx = queue.context
    dim, q, level = 2, 4, 3
    pts_np, w_np, tree, trav, tbl = _build_mesh_and_table(
        ctx, queue, tmp_path, dim=dim, q=q, level=level
    )
    f_np, u_ex = _exact_gaussian(dim, pts_np, alpha=20.0)
    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)
    l2o = lambda k, o, t, lev: 8

    # Non-PDE-conforming expansion -> automatic fallback matching pde_conforming=False
    ti_plain = _make_laplace_tree_indep(ctx, dim, conforming=False)
    w_plain_ref = FPNDSumpyExpansionWrangler(
        ti_plain, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=False,
    )
    w_plain = FPNDSumpyExpansionWrangler(
        ti_plain, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=True,
    )
    assert w_plain._pde_conforming_engine is None
    u_ref = drive_volume_fmm(trav, w_plain_ref, sw_dev, f_dev)[0].get(queue)
    u_plain = drive_volume_fmm(trav, w_plain, sw_dev, f_dev)[0].get(queue)
    assert np.linalg.norm(u_plain - u_ref) / np.linalg.norm(u_ref) < 1e-14

    # Unsupported base kernel (Heat) with matching spatial+time dim -> automatic fallback
    hknl = sk.HeatKernel(dim - 1)
    assert hknl.dim == dim
    ti_heat = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda o, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                hknl, o, use_rscale=use_rscale
            )
        ),
        local_expansion_factory=lambda o, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                hknl, o, use_rscale=use_rscale
            )
        ),
        target_kernels=[hknl],
    )
    w_heat = FPNDSumpyExpansionWrangler(
        ti_heat, queue, trav, np.float64, l2o, {repr(hknl): tbl}, q,
        pde_conforming=True,
    )
    assert w_heat._pde_conforming_engine is None

    # Mismatched explicit source_kernels vs target_kernels -> automatic fallback
    sknl = sk.AxisSourceDerivative(0, sk.LaplaceKernel(dim))
    ti_sderiv = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda o, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                sk.LaplaceKernel(dim), o, use_rscale=use_rscale
            )
        ),
        local_expansion_factory=lambda o, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                sk.LaplaceKernel(dim), o, use_rscale=use_rscale
            )
        ),
        target_kernels=[sk.LaplaceKernel(dim)],
        source_kernels=[sknl],
    )
    w_sderiv = FPNDSumpyExpansionWrangler(
        ti_sderiv, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=True,
    )
    assert w_sderiv._pde_conforming_engine is None

    # Unsupported custom List 1 scaling policy -> automatic fallback
    ti_conf = _make_laplace_tree_indep(ctx, dim, conforming=True)
    w_custom = FPNDSumpyExpansionWrangler(
        ti_conf, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={
            "infer_kernel_scaling": False,
            "kernel_scaling_code": "2.0",
            "kernel_displacement_code": "0.0",
        },
        pde_conforming=True,
    )
    assert w_custom._pde_conforming_engine is None


def test_2d_q2_and_use_rscale_false(fp64_queue, tmp_path):
    queue = fp64_queue
    ctx = queue.context
    dim, q, level, p_fmm = 2, 2, 4, 6
    pts_np, w_np, tree, trav, tbl = _build_mesh_and_table(
        ctx, queue, tmp_path, dim=dim, q=q, level=level
    )
    f_np, u_ex = _exact_gaussian(dim, pts_np, alpha=15.0)
    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)
    knl = sk.LaplaceKernel(dim)
    ti_norscale = FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda o, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(knl, o, use_rscale=False)
        ),
        local_expansion_factory=lambda o, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(knl, o, use_rscale=False)
        ),
        target_kernels=[knl],
    )
    l2o = lambda k, o, t, lev: p_fmm
    bw = FPNDSumpyExpansionWrangler(
        ti_norscale, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=False,
    )
    # Default "auto" skips q=2; explicit pde_conforming forces it on
    w_q2_auto = FPNDSumpyExpansionWrangler(
        ti_norscale, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
    )
    assert w_q2_auto._pde_conforming_engine is None
    pw = FPNDSumpyExpansionWrangler(
        ti_norscale, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(truncate_l2p=False, transform="cpu"),
    )
    assert pw._pde_conforming_engine is not None
    assert pw._pde_conforming_engine.config.harm_deg is None
    sw_tree = bw.reorder_sources(sw_dev)
    mp_b, _ = bw.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    mp_p, _ = pw.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    assert np.linalg.norm(mp_p.get(queue) - mp_b.get(queue)) / np.linalg.norm(mp_b.get(queue)) < 1e-13

    u_p = drive_volume_fmm(trav, pw, sw_dev, f_dev)[0].get(queue)
    assert pw._pde_conforming_engine.harm_deg == 1
    assert np.linalg.norm(u_p - u_ex) / np.linalg.norm(u_ex) < 1e-1


# ---------------------------------------------------------------------------
# Derivatives, Yukawa, and Helmholtz support
# ---------------------------------------------------------------------------


def _make_pde_tree_indep(ctx, base_knl, target_kernels, *, source_kernels=None):
    return FPNDSumpyTreeIndependentDataForWrangler(
        ctx,
        multipole_expansion_factory=lambda o, use_rscale=True: (
            sem.LinearPDEConformingVolumeTaylorMultipoleExpansion(
                base_knl, o, use_rscale=use_rscale
            )
        ),
        local_expansion_factory=lambda o, use_rscale=True: (
            sel.LinearPDEConformingVolumeTaylorLocalExpansion(
                base_knl, o, use_rscale=use_rscale
            )
        ),
        target_kernels=target_kernels,
        source_kernels=source_kernels,
    )


def _exact_screened_gaussian(dim: int, pts: np.ndarray, *, sigma: float | complex, alpha: float = 20.0):
    """Exact solution ``u = exp(-alpha r^2)`` of ``(-Delta + sigma) u = f`` and its gradient."""
    r2 = np.sum(pts * pts, axis=0)
    u = np.exp(-alpha * r2)
    f = (2.0 * dim * alpha - 4.0 * (alpha**2) * r2 + sigma) * u
    grad_u = [-2.0 * alpha * pts[a] * u for a in range(dim)]
    return f, u, grad_u


@pytest.mark.parametrize(("dim", "q", "sigma_hat"), [(2, 6, 1.5), (2, 6, -1.5), (3, 4, 1.2), (3, 4, -1.2)])
def test_inhomogeneous_particular_solver_and_muted_bubbles(dim: int, q: int, sigma_hat: float):
    """Verify (-Delta + sigma_hat) u_p = f, analytical derivatives, and muted bubbles."""
    from numpy.polynomial.chebyshev import chebvander

    xi_1d, _, _, _ = _build_1d_gl_to_cheb(q)
    grids = np.meshgrid(*([xi_1d] * dim), indexing="ij")
    pts = np.stack([g.ravel() for g in grids], axis=0)
    modes = select_chebyshev_mode_indices(dim, q, "max")

    # 1. Check (-Delta + sigma_hat) u_p = f via finite differences at interior points
    h_fd = 1e-4
    probe = np.zeros((dim, 1 + 2 * dim), dtype=np.float64)
    p0 = np.array([0.13, -0.09, 0.07][:dim], dtype=np.float64)
    probe[:, 0] = p0
    for ax in range(dim):
        probe[:, 1 + 2 * ax] = p0
        probe[ax, 1 + 2 * ax] += h_fd
        probe[:, 2 + 2 * ax] = p0
        probe[ax, 2 + 2 * ax] -= h_fd

    alpha_0 = (0,) * dim
    alpha_dx = tuple(1 if a == 0 else 0 for a in range(dim))
    up_probe = _build_particular_solver_derivatives(
        dim, modes, probe, sigma_hat=sigma_hat, deriv_alphas=[alpha_0, alpha_dx]
    )
    U0 = up_probe[alpha_0]
    Udx = up_probe[alpha_dx]

    # Evaluate Chebyshev modes at p0
    V_p0 = [chebvander(np.array([2.0 * p0[a]]), q - 1)[0] for a in range(dim)]
    f_p0 = np.array([np.prod([V_p0[a][m[a]] for a in range(dim)]) for m in modes])
    lap_u = sum((U0[1 + 2 * ax] - 2.0 * U0[0] + U0[2 + 2 * ax]) / (h_fd**2) for ax in range(dim))
    res = np.linalg.norm((-lap_u + sigma_hat * U0[0]) - f_p0) / np.linalg.norm(f_p0)
    assert res < 1e-6

    # Check analytical d/dx against central finite difference
    fd_dx = (U0[1] - U0[2]) / (2.0 * h_fd)
    err_dx = np.linalg.norm(Udx[0] - fd_dx) / max(float(np.linalg.norm(fd_dx)), 1.0)
    assert err_dx < 1e-7

    # 2. Check inhomogeneous muted-bubble stripping on q >= 6
    if q >= 6:
        P_act, R_act, P_mut, U_mut_by_alpha = _strip_muted_bubbles_basis(
            dim, modes, pts, sigma_hat=sigma_hat, deriv_alphas=[alpha_0, alpha_dx]
        )
        assert P_mut.shape[0] > 0
        assert U_mut_by_alpha[alpha_0].shape == (q**dim, P_mut.shape[0])
        assert U_mut_by_alpha[alpha_dx].shape == (q**dim, P_mut.shape[0])
        for i, m in enumerate(modes):
            if sum(m) < 4:
                e = np.zeros(len(modes))
                e[i] = 1.0
                assert np.max(np.abs(P_mut @ e)) < 1e-13


@pytest.mark.parametrize(("dim", "q", "level", "p_fmm"), [(2, 4, 3, 10), (3, 3, 3, 6)])
def test_laplace_derivatives_multi_kernel_source_and_second_order(
    fp64_queue, tmp_path, dim: int, q: int, level: int, p_fmm: int
):
    """Multi-kernel [Laplace, grad], source derivative, and 2D 2nd-order mixed derivative."""
    queue = fp64_queue
    ctx = queue.context
    a, b = -1.0, 1.0
    alpha = 12.0
    mesh = (MeshGen2D if dim == 2 else MeshGen3D)(q, level, a=a, b=b, queue=queue)
    q_pts, q_w, tree, trav = build_geometry_info(ctx, queue, dim, q, mesh, a=a, b=b)
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)
    f_np, u_ex, grad_ex = _exact_screened_gaussian(dim, pts_np, sigma=0.0, alpha=alpha)
    f_dev = cla.to_device(queue, f_np)
    sw_dev = cla.to_device(queue, f_np * w_np)

    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_deriv_{dim}d_q{q}.sqlite"), root_extent=2.0, queue=queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=16 if dim == 2 else 8,
        radial_quad_order=35 if dim == 2 else 17,
    )
    base = sk.LaplaceKernel(dim)
    axis_names = ("Dx", "Dy", "Dz")[:dim]
    tgt_knls = [base] + [sk.AxisTargetDerivative(ax, base) for ax in range(dim)]
    tbl_dict = {
        repr(base): tm.get_table(dim, "Laplace", q_order=q, queue=queue, build_config=cfg)[0],
    }
    for ax, ax_name in enumerate(axis_names):
        tbl_dict[repr(tgt_knls[1 + ax])] = tm.get_table(
            dim, f"Laplace-{ax_name}", q_order=q, queue=queue, build_config=cfg
        )[0]

    l2o = lambda k, o, t, lev: p_fmm
    ti_multi = _make_pde_tree_indep(ctx, base, tgt_knls)
    bw = FPNDSumpyExpansionWrangler(
        ti_multi, queue, trav, np.float64, l2o, tbl_dict, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=False,
    )
    w_exact = FPNDSumpyExpansionWrangler(
        ti_multi, queue, trav, np.float64, l2o, tbl_dict, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(strip_muted=False, truncate_l2p=False, transform="cpu"),
    )
    assert w_exact._pde_conforming_engine is not None
    w_cpu = FPNDSumpyExpansionWrangler(
        ti_multi, queue, trav, np.float64, l2o, tbl_dict, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(transform="cpu"),
    )
    w_gpu = FPNDSumpyExpansionWrangler(
        ti_multi, queue, trav, np.float64, l2o, tbl_dict, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(transform="gpu"),
    )
    assert w_cpu._pde_conforming_engine is not None

    # Exact isolated L2P parity across all components [u, dx, dy(, dz)]
    sw_tree = bw.reorder_sources(sw_dev)
    mp_b, _ = bw.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    mp_c, _ = bw.coarsen_multipoles(
        trav.level_start_source_parent_box_nrs, trav.source_parent_boxes, mp_b
    )
    loc_b, _ = bw.multipole_to_local(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        trav.from_sep_siblings_starts,
        trav.from_sep_siblings_lists,
        mp_c,
    )
    loc_b, _ = bw.refine_locals(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        loc_b,
    )
    l_b, _ = bw.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc_b)
    l_p, _ = w_exact.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc_b)
    for comp in range(len(tgt_knls)):
        lb_np = l_b[comp].get(queue)
        lp_np = l_p[comp].get(queue)
        assert np.linalg.norm(lb_np) > 0.0
        assert np.linalg.norm(lp_np - lb_np) / np.linalg.norm(lb_np) < 1e-13

    # Full FMM accuracy, cpu/gpu parity, and exact gradient check
    out_base = [arr.get(queue) for arr in drive_volume_fmm(trav, bw, sw_dev, f_dev)]
    out_cpu = [arr.get(queue) for arr in drive_volume_fmm(trav, w_cpu, sw_dev, f_dev)]
    out_gpu = [arr.get(queue) for arr in drive_volume_fmm(trav, w_gpu, sw_dev, f_dev)]
    exact_comps = [u_ex, *grad_ex]
    for comp in range(len(tgt_knls)):
        assert np.linalg.norm(out_cpu[comp] - out_gpu[comp]) / np.linalg.norm(out_cpu[comp]) < 1e-13
        err_b = float(np.linalg.norm(out_base[comp] - exact_comps[comp]) / np.linalg.norm(exact_comps[comp]))
        err_p = float(np.linalg.norm(out_cpu[comp] - exact_comps[comp]) / np.linalg.norm(exact_comps[comp]))
        assert err_p < max(3.0 * err_b, 3e-3)

    # Pure AxisSourceDerivative(0, Laplace): exact P2M + antisymmetry with AxisTargetDerivative(0)
    src_dx_knl = sk.AxisSourceDerivative(0, base)
    tbl_sdx = tm.get_table(
        dim, "Laplace-SrcDx", q_order=q, queue=queue, build_config=cfg, sumpy_knl=src_dx_knl
    )[0]
    ti_sdx = _make_pde_tree_indep(ctx, base, [src_dx_knl])
    bw_sdx = FPNDSumpyExpansionWrangler(
        ti_sdx, queue, trav, np.float64, l2o, {repr(src_dx_knl): tbl_sdx}, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=False,
    )
    pw_sdx = FPNDSumpyExpansionWrangler(
        ti_sdx, queue, trav, np.float64, l2o, {repr(src_dx_knl): tbl_sdx}, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(strip_muted=False, truncate_l2p=False, transform="cpu"),
    )
    assert pw_sdx._pde_conforming_engine is not None
    mp_sb, _ = bw_sdx.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    mp_sp, _ = pw_sdx.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    assert np.linalg.norm(mp_sp.get(queue) - mp_sb.get(queue)) / np.linalg.norm(mp_sb.get(queue)) < 1e-13

    u_sdx_base = drive_volume_fmm(trav, bw_sdx, sw_dev, f_dev)[0].get(queue)
    u_sdx = drive_volume_fmm(trav, pw_sdx, sw_dev, f_dev)[0].get(queue)
    out_exact = [arr.get(queue) for arr in drive_volume_fmm(trav, w_exact, sw_dev, f_dev)]
    assert np.linalg.norm(u_sdx + out_exact[1]) / np.linalg.norm(out_exact[1]) < 5e-3
    assert np.linalg.norm(u_sdx - u_sdx_base) / np.linalg.norm(u_sdx_base) < max(
        3.0 * float(np.linalg.norm(out_base[1] - grad_ex[0]) / np.linalg.norm(grad_ex[0])),
        2e-2,
    )

    # 2D 2nd-order mixed target derivative d^2/(dx dy) with fixed leaf-level table
    if dim == 2:
        dxy_knl = sk.AxisTargetDerivative(0, sk.AxisTargetDerivative(1, base))
        tbl_dxy = tm.get_table(
            dim,
            "Laplace-Dxy",
            q_order=q,
            source_box_level=tree.nlevels - 1,
            queue=queue,
            build_config=cfg,
            sumpy_knl=dxy_knl,
        )[0]
        ti_dxy = _make_pde_tree_indep(ctx, base, [dxy_knl])
        bw_dxy = FPNDSumpyExpansionWrangler(
            ti_dxy, queue, trav, np.float64, l2o, {repr(dxy_knl): tbl_dxy}, q,
            list1_extra_kwargs={"infer_kernel_scaling": False},
            pde_conforming=False,
        )
        pw_dxy = FPNDSumpyExpansionWrangler(
            ti_dxy, queue, trav, np.float64, l2o, {repr(dxy_knl): tbl_dxy}, q,
            list1_extra_kwargs={"infer_kernel_scaling": False},
            pde_conforming=PDEConformingConfig(truncate_l2p=False, transform="cpu"),
        )
        assert pw_dxy._pde_conforming_engine is not None
        # Inferred canonical scaling (power=2-2=0) now matches the 2nd-order derivative;
        # explicitly mismatched scaling code still falls back cleanly.
        pw_dxy_inferred = FPNDSumpyExpansionWrangler(
            ti_dxy, queue, trav, np.float64, l2o, {repr(dxy_knl): tbl_dxy}, q,
            list1_extra_kwargs={"infer_kernel_scaling": True},
            pde_conforming=True,
        )
        assert pw_dxy_inferred._pde_conforming_engine is not None
        pw_dxy_bad = FPNDSumpyExpansionWrangler(
            ti_dxy, queue, trav, np.float64, l2o, {repr(dxy_knl): tbl_dxy}, q,
            list1_extra_kwargs={
                "infer_kernel_scaling": False,
                "kernel_scaling_code": "pow(extent, 1)",
                "kernel_displacement_code": "0.0",
            },
            pde_conforming=True,
        )
        assert pw_dxy_bad._pde_conforming_engine is None
        u_dxy_base = drive_volume_fmm(trav, bw_dxy, sw_dev, f_dev)[0].get(queue)
        u_dxy_pde = drive_volume_fmm(trav, pw_dxy, sw_dev, f_dev)[0].get(queue)
        u_dxy_ex = 4.0 * (alpha**2) * pts_np[0] * pts_np[1] * u_ex
        err_b = float(np.linalg.norm(u_dxy_base - u_dxy_ex) / np.linalg.norm(u_dxy_ex))
        err_p = float(np.linalg.norm(u_dxy_pde - u_dxy_ex) / np.linalg.norm(u_dxy_ex))
        assert err_p < max(3.0 * err_b, 5e-3)


@pytest.mark.parametrize(
    ("dim", "q", "level", "adaptive", "lam"),
    [(2, 4, 3, False, 2.5), (2, 4, 3, True, 2.5), (3, 3, 3, False, 2.0)],
)
def test_yukawa_2d_and_3d_uniform_adaptive_and_derivative(
    fp64_queue, tmp_path, dim: int, q: int, level: int, adaptive: bool, lam: float
):
    """2D/3D Yukawa (uniform, adaptive per-level, and target derivative) parity and accuracy."""
    queue = fp64_queue
    ctx = queue.context
    a, b = -1.0, 1.0
    mesh = (MeshGen2D if dim == 2 else MeshGen3D)(q, level, a=a, b=b, queue=queue)
    if adaptive:
        ctrs = mesh.get_cell_centers()
        mesh.update_mesh(-np.linalg.norm(ctrs, axis=1), top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0)
    q_pts, q_w, tree, trav = build_geometry_info(ctx, queue, dim, q, mesh, a=a, b=b)
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)
    f_np, u_ex, grad_ex = _exact_screened_gaussian(dim, pts_np, sigma=lam**2, alpha=12.0)
    f_dev = cla.to_device(queue, f_np.astype(np.complex128))
    sw_dev = cla.to_device(queue, (f_np * w_np).astype(np.complex128))

    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_yuk_{dim}d_q{q}_{adaptive}.sqlite"), root_extent=2.0, queue=queue
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=12 if dim == 2 else 8,
        radial_quad_order=29 if dim == 2 else 17,
    )
    base = sk.YukawaKernel(dim)
    dx_knl = sk.AxisTargetDerivative(0, base)
    if adaptive:
        tbl_u = [
            tm.get_table(dim, "Yukawa", q, source_box_level=lv, queue=queue, build_config=cfg, lam=lam)[0]
            for lv in range(tree.nlevels)
        ]
        tbl_dx = [
            tm.get_table(dim, "Yukawa-Dx", q, source_box_level=lv, queue=queue, build_config=cfg, lam=lam)[0]
            for lv in range(tree.nlevels)
        ]
    else:
        leaf_lv = tree.nlevels - 1
        tbl_u = tm.get_table(dim, "Yukawa", q, source_box_level=leaf_lv, queue=queue, build_config=cfg, lam=lam)[0]
        tbl_dx = tm.get_table(dim, "Yukawa-Dx", q, source_box_level=leaf_lv, queue=queue, build_config=cfg, lam=lam)[0]

    p_fmm = 10 if dim == 2 else 6
    l2o = lambda k, o, t, lev: p_fmm
    tgt_knls = [base, dx_knl]
    tbl_dict = {repr(base): tbl_u, repr(dx_knl): tbl_dx}
    ti = _make_pde_tree_indep(ctx, base, tgt_knls)
    kkw = {"lam": lam}

    bw = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw,
        pde_conforming=False,
    )
    w_exact = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw,
        pde_conforming=PDEConformingConfig(strip_muted=False, truncate_l2p=False, transform="cpu"),
    )
    assert w_exact._pde_conforming_engine is not None
    w_cpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw,
        pde_conforming=PDEConformingConfig(transform="cpu"),
    )
    w_gpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw,
        pde_conforming=PDEConformingConfig(transform="gpu"),
    )
    assert w_cpu._pde_conforming_engine is not None

    # Exact isolated P2M & L2P parity (< 1e-13)
    sw_tree = bw.reorder_sources(sw_dev)
    mp_b, _ = bw.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    mp_p, _ = w_exact.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    assert np.linalg.norm(mp_p.get(queue) - mp_b.get(queue)) / np.linalg.norm(mp_b.get(queue)) < 1e-13

    mp_c, _ = bw.coarsen_multipoles(
        trav.level_start_source_parent_box_nrs, trav.source_parent_boxes, mp_b
    )
    loc_b, _ = bw.multipole_to_local(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        trav.from_sep_siblings_starts,
        trav.from_sep_siblings_lists,
        mp_c,
    )
    loc_b, _ = bw.refine_locals(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        loc_b,
    )
    l_b, _ = bw.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc_b)
    l_p, _ = w_exact.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc_b)
    for comp in range(2):
        lb_np = l_b[comp].get(queue)
        lp_np = l_p[comp].get(queue)
        assert np.linalg.norm(lb_np) > 0.0
        assert np.linalg.norm(lp_np - lb_np) / np.linalg.norm(lb_np) < 1e-13

    # Full FMM accuracy & cpu/gpu agreement
    out_base = [arr.get(queue) for arr in drive_volume_fmm(trav, bw, sw_dev, f_dev)]
    out_cpu = [arr.get(queue) for arr in drive_volume_fmm(trav, w_cpu, sw_dev, f_dev)]
    out_gpu = [arr.get(queue) for arr in drive_volume_fmm(trav, w_gpu, sw_dev, f_dev)]
    for comp, ex_val in enumerate((u_ex, grad_ex[0])):
        assert np.linalg.norm(out_cpu[comp] - out_gpu[comp]) / np.linalg.norm(out_cpu[comp]) < 1e-13
        err_b = float(np.linalg.norm(out_base[comp] - ex_val) / np.linalg.norm(ex_val))
        err_p = float(np.linalg.norm(out_cpu[comp] - ex_val) / np.linalg.norm(ex_val))
        assert err_p < max(3.0 * err_b, 3e-3)


@pytest.mark.parametrize(
    ("dim", "q", "level", "adaptive", "k_val"),
    [(2, 4, 3, False, 2.5), (2, 4, 3, True, 2.5), (3, 3, 3, False, 2.0)],
)
def test_helmholtz_2d_and_3d_uniform_adaptive_derivative_and_fallback(
    fp64_queue, tmp_path, dim: int, q: int, level: int, adaptive: bool, k_val: float
):
    """2D/3D Helmholtz (complex128, uniform, adaptive, target derivative, ord < harm_deg, fallback)."""
    queue = fp64_queue
    ctx = queue.context
    a, b = -1.0, 1.0
    mesh = (MeshGen2D if dim == 2 else MeshGen3D)(q, level, a=a, b=b, queue=queue)
    if adaptive:
        ctrs = mesh.get_cell_centers()
        mesh.update_mesh(-np.linalg.norm(ctrs, axis=1), top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0)
    q_pts, q_w, tree, trav = build_geometry_info(ctx, queue, dim, q, mesh, a=a, b=b)
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)
    f_np, u_ex, grad_ex = _exact_screened_gaussian(dim, pts_np, sigma=-(k_val**2), alpha=12.0)
    f_dev = cla.to_device(queue, f_np.astype(np.complex128))
    sw_dev = cla.to_device(queue, (f_np * w_np).astype(np.complex128))

    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_helm_{dim}d_q{q}_{adaptive}.sqlite"),
        root_extent=2.0,
        dtype=np.complex128,
        queue=queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=10 if dim == 2 else 6,
        radial_quad_order=25 if dim == 2 else 15,
    )
    base = sk.HelmholtzKernel(dim)
    dx_knl = sk.AxisTargetDerivative(0, base)
    if adaptive:
        tbl_u = [
            tm.get_table(
                dim, "Helmholtz", q, source_box_level=lv,
                queue=queue, sumpy_knl=base, build_config=cfg, k=k_val,
            )[0]
            for lv in range(tree.nlevels)
        ]
        tbl_dx = [
            tm.get_table(
                dim, "Helmholtz-Dx", q, source_box_level=lv,
                queue=queue, sumpy_knl=dx_knl, build_config=cfg, k=k_val,
            )[0]
            for lv in range(tree.nlevels)
        ]
    else:
        leaf_lv = tree.nlevels - 1
        tbl_u = tm.get_table(
            dim, "Helmholtz", q, source_box_level=leaf_lv,
            queue=queue, sumpy_knl=base, build_config=cfg, k=k_val,
        )[0]
        tbl_dx = tm.get_table(
            dim, "Helmholtz-Dx", q, source_box_level=leaf_lv,
            queue=queue, sumpy_knl=dx_knl, build_config=cfg, k=k_val,
        )[0]

    p_fmm = 10 if dim == 2 else 6
    l2o = lambda k, o, t, lev: p_fmm
    tgt_knls = [base, dx_knl]
    tbl_dict = {repr(base): tbl_u, repr(dx_knl): tbl_dx}
    ti = _make_pde_tree_indep(ctx, base, tgt_knls)
    kkw = {"k": k_val}

    bw = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw,
        pde_conforming=False,
    )
    w_exact = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw,
        pde_conforming=PDEConformingConfig(strip_muted=False, truncate_l2p=False, transform="cpu"),
    )
    assert w_exact._pde_conforming_engine is not None
    w_cpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw,
        pde_conforming=PDEConformingConfig(transform="cpu"),
    )
    w_gpu = FPNDSumpyExpansionWrangler(
        ti, queue, trav, np.complex128, l2o, tbl_dict, q,
        kernel_extra_kwargs=kkw,
        pde_conforming=PDEConformingConfig(transform="gpu"),
    )
    assert w_cpu._pde_conforming_engine is not None

    # Exact isolated P2M & L2P parity (< 1e-13)
    sw_tree = bw.reorder_sources(sw_dev)
    mp_b, _ = bw.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    mp_p, _ = w_exact.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
    assert np.linalg.norm(mp_p.get(queue) - mp_b.get(queue)) / np.linalg.norm(mp_b.get(queue)) < 1e-13

    mp_c, _ = bw.coarsen_multipoles(
        trav.level_start_source_parent_box_nrs, trav.source_parent_boxes, mp_b
    )
    loc_b, _ = bw.multipole_to_local(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        trav.from_sep_siblings_starts,
        trav.from_sep_siblings_lists,
        mp_c,
    )
    loc_b, _ = bw.refine_locals(
        trav.level_start_target_or_target_parent_box_nrs,
        trav.target_or_target_parent_boxes,
        loc_b,
    )
    l_b, _ = bw.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc_b)
    l_p, _ = w_exact.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc_b)
    for comp in range(2):
        lb_np = l_b[comp].get(queue)
        lp_np = l_p[comp].get(queue)
        assert np.linalg.norm(lb_np) > 0.0
        assert np.linalg.norm(lp_np - lb_np) / np.linalg.norm(lb_np) < 1e-13

    # Full FMM accuracy & cpu/gpu agreement
    out_base = [arr.get(queue) for arr in drive_volume_fmm(trav, bw, sw_dev, f_dev)]
    out_cpu = [arr.get(queue) for arr in drive_volume_fmm(trav, w_cpu, sw_dev, f_dev)]
    out_gpu = [arr.get(queue) for arr in drive_volume_fmm(trav, w_gpu, sw_dev, f_dev)]
    for comp, ex_val in enumerate((u_ex, grad_ex[0])):
        assert np.linalg.norm(out_cpu[comp] - out_gpu[comp]) / np.linalg.norm(out_cpu[comp]) < 1e-13
        err_b = float(np.linalg.norm(out_base[comp] - ex_val) / np.linalg.norm(ex_val))
        err_p = float(np.linalg.norm(out_cpu[comp] - ex_val) / np.linalg.norm(ex_val))
        assert err_p < max(3.0 * err_b, 3e-3)

    # Extra 2D uniform edge-case checks: opt-in euclidean, ord_lv < deg_H exact L2P + large-|kb| fallback
    if dim == 2 and not adaptive:
        w_l2 = FPNDSumpyExpansionWrangler(
            ti, queue, trav, np.complex128, l2o, tbl_dict, q,
            kernel_extra_kwargs=kkw,
            pde_conforming=PDEConformingConfig(source_truncation="euclidean", transform="cpu"),
        )
        assert w_l2._pde_conforming_engine is not None
        u_l2 = drive_volume_fmm(trav, w_l2, sw_dev, f_dev)[0].get(queue)
        assert w_l2._pde_conforming_engine.n_src < q**dim
        assert np.linalg.norm(u_l2 - u_ex) / np.linalg.norm(u_ex) < 5e-2

        l2o_low = lambda k, o, t, lev: 3
        bw_low = FPNDSumpyExpansionWrangler(
            ti, queue, trav, np.complex128, l2o_low, tbl_dict, q,
            kernel_extra_kwargs=kkw,
            pde_conforming=False,
        )
        pw_low = FPNDSumpyExpansionWrangler(
            ti, queue, trav, np.complex128, l2o_low, tbl_dict, q,
            kernel_extra_kwargs=kkw,
            pde_conforming=PDEConformingConfig(truncate_l2p=False, transform="cpu"),
        )
        assert pw_low._pde_conforming_engine is not None
        mp_lo, _ = bw_low.form_multipoles(trav.level_start_source_box_nrs, trav.source_boxes, [sw_tree])
        mp_lo, _ = bw_low.coarsen_multipoles(
            trav.level_start_source_parent_box_nrs, trav.source_parent_boxes, mp_lo
        )
        loc_lo, _ = bw_low.multipole_to_local(
            trav.level_start_target_or_target_parent_box_nrs,
            trav.target_or_target_parent_boxes,
            trav.from_sep_siblings_starts,
            trav.from_sep_siblings_lists,
            mp_lo,
        )
        loc_lo, _ = bw_low.refine_locals(
            trav.level_start_target_or_target_parent_box_nrs,
            trav.target_or_target_parent_boxes,
            loc_lo,
        )
        lb_lo, _ = bw_low.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc_lo)
        lp_lo, _ = pw_low.eval_locals(trav.level_start_target_box_nrs, trav.target_boxes, loc_lo)
        assert (
            np.linalg.norm(lp_lo[0].get(queue) - lb_lo[0].get(queue))
            / np.linalg.norm(lb_lo[0].get(queue))
            < 1e-13
        )

        # Excessive |k*b|^2 > 25 falls back cleanly to standard Sumpy
        w_huge_k = FPNDSumpyExpansionWrangler(
            ti, queue, trav, np.complex128, l2o, tbl_dict, q,
            kernel_extra_kwargs={"k": 40.0},
            pde_conforming=True,
        )
        assert w_huge_k._pde_conforming_engine is None
