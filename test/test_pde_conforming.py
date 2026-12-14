# SPDX-License-Identifier: MIT
"""Tests for PDE-conforming and modal-compressed leaf acceleration on Sumpy wranglers."""

from __future__ import annotations

import numpy as np
import pyopencl.array as cla
import pytest
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sk

from volumential.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.nearfield_potential_table import DuffyBuildConfig
from volumential.table_manager import NearFieldInteractionTableManager
from volumential.volume_fmm import drive_volume_fmm
from volumential.wranglers import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
    PDEConformingBoxcodeEngine,
    PDEConformingConfig,
)
from volumential.wranglers.pde_conforming import (
    _build_1d_gl_to_cheb,
    _build_exact_oh_symmetric_particular_solver_cheb,
    _build_octant_butterfly_meta,
    _fold_modal_to_octant_matrix,
    _mode_parity,
    _strip_muted_bubbles_basis,
    normalize_pde_conforming_config,
    select_chebyshev_mode_indices,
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
    assert cfg_default.source_truncation == "max"
    assert cfg_default.strip_muted is True
    assert cfg_default.harm_deg is None
    assert cfg_default.truncate_l2p is True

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
    with pytest.raises(TypeError, match="pde_conforming"):
        normalize_pde_conforming_config("yes")  # type: ignore[arg-type]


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
    P_act, R_act, P_mut, U_mut = _strip_muted_bubbles_basis(dim, modes, pts)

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
    )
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

    # Derivative target kernel -> automatic fallback
    dknl = sk.AxisTargetDerivative(0, sk.LaplaceKernel(dim))
    ti_deriv = FPNDSumpyTreeIndependentDataForWrangler(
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
        target_kernels=[dknl],
    )
    w_deriv = FPNDSumpyExpansionWrangler(
        ti_deriv, queue, trav, np.float64, l2o, tbl, q,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=True,
    )
    assert w_deriv._pde_conforming_engine is None

    # Derivative source kernel -> automatic fallback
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
    )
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
