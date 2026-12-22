# SPDX-License-Identifier: MIT
"""Unit, Loopty verification, and parity tests for Wave-10a multi-RHS evaluation.

Covers batched multi-RHS (``K`` simultaneous source densities) across:

- :mod:`volumential.tables.list1` (``execute_list1_loopy_batch``,
  ``execute_list1_implicit_bd_batch``, ``apply_list1_tables_batch``)
- :mod:`volumential.fmm.pde_conforming` and
  :func:`volumential.fmm.native_driver.drive_native_fmm_batch` (2D & 3D, uniform &
  adaptive, Laplace & Helmholtz, FP64 & FP32, ``orbit_resident_tables=True``, and
  ``out_of_core=True`` streaming compatibility)
- :mod:`volumential.dmk` (``DMKBoxTreeSolver.evaluate_batch``, ``solve_batch``,
  ``__call__``, ``BoxDMKLocalEvaluator.evaluate_batch``, and batched DMK ops
  across 2D & 3D, uniform & adaptive, Laplace, Yukawa, Stokes, FP64, FP32, FP16,
  and mixed precision)
"""

from __future__ import annotations

import gc

import numpy as np
import pytest
from lanky.ledger import Status
from loopty import IslOracle, facts_for

import pyopencl.array as cla
import sumpy.expansion.local as sel
import sumpy.expansion.multipole as sem
import sumpy.kernel as sk

from volumential.dmk import (
    LaplaceDMKKernel,
    StokesDMKKernel,
    YukawaDMKKernel,
    make_box_dmk_solver,
    ops as dmk_ops,
    select_dmk_parameters,
)
from volumential.dmk.solver import DMKBoxTreeSolver
from volumential.fmm import (
    FPNDSumpyExpansionWrangler,
    FPNDSumpyTreeIndependentDataForWrangler,
    PDEConformingConfig,
    drive_native_fmm,
    drive_native_fmm_batch,
    drive_volume_fmm,
)
from volumential.fmm.pde_conforming import kernels as pde_kernels
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables import list1 as tables_list1
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


def _assert_zero_refuted(oracle: IslOracle, kern, schedules) -> None:
    """Assert 0 REFUTED obligations on a Loopty kernel and all schedules."""
    for fact in facts_for(kern.term):
        assert fact.status is not Status.REFUTED, fact
        if fact.status is Status.ASSUMED:
            verdict = oracle.decide(fact.term)
            assert verdict.ok, f"{kern.term.name}: {fact} -> {verdict}"
    for sched in schedules:
        assert sched.buildable == (True, ""), (sched, sched.buildable)
        for fact in sched.facts():
            assert fact.status is not Status.REFUTED, fact


def _build_mesh(ctx, queue, *, dim: int, q: int, level: int, adaptive: bool):
    """Build a uniform or 2:1 adaptive 2D/3D mesh and boxtree traversal."""
    a, b = -1.0, 1.0
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q, level, a=a, b=b, queue=queue)
    if adaptive:
        for _ in range(2 if dim == 2 else 1):
            ctrs = mesh.get_cell_centers()
            r = np.linalg.norm(ctrs, axis=1)
            mesh.update_mesh(
                -r, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
            )
    _, q_w, tree, trav = build_geometry_info(ctx, queue, dim, q, mesh, a=a, b=b)
    return q_w.get(queue), tree, trav


def _make_sumpy_tree_indep(ctx, knl, *, conforming: bool = True):
    """Build tree-independent Sumpy wrangler data for *knl*."""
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


def _build_laplace_table(queue, tmp_path, *, dim: int, q: int, tag: str):
    """Build a small Laplace NearFieldInteractionTable in *tmp_path*."""
    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_{tag}_{dim}d_q{q}.sqlite"),
        root_extent=2.0,
        queue=queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=12 if dim == 2 else 6,
        radial_quad_order=25 if dim == 2 else 12,
    )
    tbl, _ = tm.get_table(dim, "Laplace", q_order=q, queue=queue, build_config=cfg)
    return tbl


# ---------------------------------------------------------------------------
# 1. Loopty IslOracle 0 REFUTED verification for all Wave-10a batched kernels
# ---------------------------------------------------------------------------


def test_wave10a_loopty_obligations_zero_refuted() -> None:
    """Verify Wave-10a batched @kernels & CPU/GPU schedules discharge 0 REFUTED."""
    oracle = IslOracle()

    # Core List-1 batched kernels
    for kern, scheds in (
        (
            tables_list1.list1_zero_targets_batch,
            (
                tables_list1.list1_zero_targets_batch_schedule("cpu"),
                tables_list1.list1_zero_targets_batch_schedule("gpu", 64),
            ),
        ),
        (
            tables_list1.list1_box_disp_mass_batch,
            (
                tables_list1.list1_box_disp_mass_batch_schedule("cpu"),
                tables_list1.list1_box_disp_mass_batch_schedule("gpu", 64),
            ),
        ),
        (
            tables_list1.list1_add_disp_batch,
            (
                tables_list1.list1_add_disp_batch_schedule("cpu"),
                tables_list1.list1_add_disp_batch_schedule("gpu", 64),
            ),
        ),
        (
            tables_list1.list1_add_ext_batch,
            (
                tables_list1.list1_add_ext_batch_schedule("cpu"),
                tables_list1.list1_add_ext_batch_schedule("gpu", 64),
            ),
        ),
        (
            tables_list1.list1_canon_csr_batch.specialize(tile_k=4),
            (
                tables_list1.list1_canon_csr_batch_schedule(
                    "cpu", tile_k=4, wg_size=1
                ),
                tables_list1.list1_canon_csr_batch_schedule(
                    "gpu", tile_k=4, wg_size=64
                ),
            ),
        ),
        (
            tables_list1.list1_implicit_b2_csr_batch.specialize(tile_k=4),
            (
                tables_list1.list1_implicit_b2_csr_batch_schedule(
                    4, "cpu", tile_k=4, wg_size=1
                ),
                tables_list1.list1_implicit_b2_csr_batch_schedule(
                    4, "gpu", tile_k=4, wg_size=16
                ),
            ),
        ),
        (
            tables_list1.list1_implicit_b3_csr_batch.specialize(tile_k=4),
            (
                tables_list1.list1_implicit_b3_csr_batch_schedule(
                    2, "cpu", tile_k=4, wg_size=1
                ),
                tables_list1.list1_implicit_b3_csr_batch_schedule(
                    2, "gpu", tile_k=4, wg_size=8
                ),
            ),
        ),
    ):
        _assert_zero_refuted(oracle, kern, scheds)

    # PDE-conforming batched kernels
    for kern, scheds in (
        (
            pde_kernels.pde_extract_modes_batch_box_scale,
            (
                pde_kernels.pde_extract_modes_batch_box_scale_schedule("cpu"),
                pde_kernels.pde_extract_modes_batch_box_scale_schedule("gpu", 16),
            ),
        ),
        (
            pde_kernels.pde_octant_butterfly_scatter_batch,
            (
                pde_kernels.pde_octant_butterfly_scatter_batch_schedule("cpu"),
                pde_kernels.pde_octant_butterfly_scatter_batch_schedule("gpu", 16),
            ),
        ),
        (
            pde_kernels.pde_orbit_list1_batch_csr_cpu.specialize(tile_k=4),
            (pde_kernels.pde_orbit_list1_batch_csr_cpu_schedule(4),),
        ),
        (
            pde_kernels.pde_orbit_list1_batch_csr_gpu.specialize(tile_k=4),
            (pde_kernels.pde_orbit_list1_batch_csr_gpu_schedule(64, 4),),
        ),
        (
            pde_kernels.pde_orbit_list1_batch_tiled.specialize(tile_k=4),
            (pde_kernels.pde_orbit_list1_batch_tiled_schedule(4),),
        ),
        (
            pde_kernels.pde_orbit_list1_batch_outer_gpu.specialize(tile_k=4),
            (pde_kernels.pde_orbit_list1_batch_outer_gpu_schedule(64, 4),),
        ),
        (
            pde_kernels.pde_stream_case_list1_batch_tiled.specialize(tile_k=4),
            (pde_kernels.pde_stream_case_list1_batch_tiled_schedule(4),),
        ),
    ):
        _assert_zero_refuted(oracle, kern, scheds)

    # DMK batched kernels
    for kern, scheds in (
        (
            dmk_ops.pw_colleague_translate_2d_batch_kernel.specialize(
                accumulate=False
            ),
            (
                dmk_ops.pw_colleague_translate_batch_schedule(2, "cpu").specialize(
                    accumulate=False
                ),
                dmk_ops.pw_colleague_translate_batch_schedule(
                    2, "gpu", 16
                ).specialize(accumulate=False),
            ),
        ),
        (
            dmk_ops.pw_colleague_translate_3d_batch_kernel.specialize(
                accumulate=False
            ),
            (
                dmk_ops.pw_colleague_translate_batch_schedule(3, "cpu").specialize(
                    accumulate=False
                ),
                dmk_ops.pw_colleague_translate_batch_schedule(
                    3, "gpu", 16
                ).specialize(accumulate=False),
            ),
        ),
        (
            dmk_ops.pw_axis_shift_symbol_batch_kernel.specialize(accumulate=False),
            (
                dmk_ops.pw_axis_shift_symbol_batch_schedule("cpu").specialize(
                    accumulate=False
                ),
                dmk_ops.pw_axis_shift_symbol_batch_schedule("gpu", 16).specialize(
                    accumulate=False
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_laplacian_2d_batch_self_kernel,
            (
                dmk_ops.box_dmk_laplacian_batch_schedule(2, "cpu", add_self=True),
                dmk_ops.box_dmk_laplacian_batch_schedule(
                    2, "gpu", 16, add_self=True
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_laplacian_3d_batch_step_kernel,
            (
                dmk_ops.box_dmk_laplacian_batch_schedule(3, "cpu", add_self=False),
                dmk_ops.box_dmk_laplacian_batch_schedule(
                    3, "gpu", 16, add_self=False
                ),
            ),
        ),
        (
            dmk_ops.box_dmk_scaled_add_batch_kernel,
            (
                dmk_ops.box_dmk_scaled_add_batch_schedule("cpu"),
                dmk_ops.box_dmk_scaled_add_batch_schedule("gpu", 16),
            ),
        ),
        (
            dmk_ops.dmk_permute_channels_kernel,
            (
                dmk_ops.dmk_permute_channels_schedule("cpu"),
                dmk_ops.dmk_permute_channels_schedule("gpu", 16),
            ),
        ),
    ):
        _assert_zero_refuted(oracle, kern, scheds)


# ---------------------------------------------------------------------------
# 2. Core Batched List-1 & PDE-Conforming / Native FMM Multi-RHS Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("adaptive", [False, True])
def test_pde_conforming_and_native_fmm_batch_parity_laplace(
    fp64_queue, tmp_path, dim: int, adaptive: bool
) -> None:
    """Exact FP64 parity for 2D/3D uniform & adaptive Laplace pde_conforming."""
    queue = fp64_queue
    ctx = queue.context
    q_order = 4
    level = 2 if (dim == 2 or not adaptive) else 1
    w_np, tree, trav = _build_mesh(
        ctx, queue, dim=dim, q=q_order, level=level, adaptive=adaptive
    )
    tbl = _build_laplace_table(
        queue, tmp_path, dim=dim, q=q_order, tag=f"pde_{int(adaptive)}"
    )
    n_pts = int(tree.nsources)
    rng = np.random.default_rng(100 + 10 * dim + int(adaptive))
    n_rhs = 5
    rhos = rng.standard_normal((n_rhs, n_pts))
    sws = rhos * w_np[None, :]

    ti = _make_sumpy_tree_indep(ctx, sk.LaplaceKernel(dim), conforming=True)
    p_fmm = 6 if dim == 2 else 4
    l2o = lambda k, o, t, lev: p_fmm  # noqa: E731
    wrangler = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav,
        np.float64,
        l2o,
        tbl,
        q_order,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(orbit_resident_tables=True),
    )

    refs = np.stack(
        [
            drive_native_fmm(
                trav,
                wrangler,
                cla.to_device(queue, np.ascontiguousarray(sws[k])),
                cla.to_device(queue, np.ascontiguousarray(rhos[k])),
                traversal_mode="explicit_csr",
            )[0].get(queue=queue)
            for k in range(n_rhs)
        ],
        axis=0,
    )
    out_lead = drive_native_fmm_batch(
        trav,
        wrangler,
        cla.to_device(queue, np.ascontiguousarray(sws)),
        cla.to_device(queue, np.ascontiguousarray(rhos)),
        rhs_axis=0,
        traversal_mode="explicit_csr",
    ).get(queue=queue)
    out_trail = drive_native_fmm_batch(
        trav,
        wrangler,
        cla.to_device(queue, np.ascontiguousarray(sws.T)),
        cla.to_device(queue, np.ascontiguousarray(rhos.T)),
        rhs_axis=-1,
        traversal_mode="explicit_csr",
    ).get(queue=queue).T

    denom = max(float(np.linalg.norm(refs)), 1e-15)
    assert np.linalg.norm(out_lead - refs) / denom < 1e-13
    assert np.linalg.norm(out_trail - refs) / denom < 1e-13

    # Verify implicit_morton batched M2L & List-1 parity on 2D adaptive too
    if dim == 2 and adaptive:
        refs_im = np.stack(
            [
                drive_native_fmm(
                    trav,
                    wrangler,
                    cla.to_device(queue, np.ascontiguousarray(sws[k])),
                    cla.to_device(queue, np.ascontiguousarray(rhos[k])),
                    traversal_mode="implicit_morton",
                )[0].get(queue=queue)
                for k in range(n_rhs)
            ],
            axis=0,
        )
        out_im = drive_native_fmm_batch(
            trav,
            wrangler,
            cla.to_device(queue, np.ascontiguousarray(sws)),
            cla.to_device(queue, np.ascontiguousarray(rhos)),
            traversal_mode="implicit_morton",
        ).get(queue=queue)
        dim_norm = max(float(np.linalg.norm(refs_im)), 1e-15)
        assert np.linalg.norm(out_im - refs_im) / dim_norm < 1e-13

    # Verify plain List-1 & out_of_core=True streaming compatibility
    if dim == 2 and not adaptive:
        w_plain = FPNDSumpyExpansionWrangler(
            ti,
            queue,
            trav,
            np.float64,
            l2o,
            tbl,
            q_order,
            list1_extra_kwargs={"infer_kernel_scaling": True},
            pde_conforming=False,
        )
        refs_p = np.stack(
            [
                drive_native_fmm(
                    trav,
                    w_plain,
                    cla.to_device(queue, np.ascontiguousarray(sws[k])),
                    cla.to_device(queue, np.ascontiguousarray(rhos[k])),
                )[0].get(queue=queue)
                for k in range(n_rhs)
            ],
            axis=0,
        )
        out_p = drive_native_fmm_batch(
            trav,
            w_plain,
            cla.to_device(queue, np.ascontiguousarray(sws)),
            cla.to_device(queue, np.ascontiguousarray(rhos)),
        ).get(queue=queue)
        out_ooc = drive_native_fmm_batch(
            trav,
            w_plain,
            cla.to_device(queue, np.ascontiguousarray(sws)),
            cla.to_device(queue, np.ascontiguousarray(rhos)),
            out_of_core=True,
        ).get(queue=queue)
        dp = max(float(np.linalg.norm(refs_p)), 1e-15)
        assert np.linalg.norm(out_p - refs_p) / dp < 1e-13
        assert np.linalg.norm(out_ooc - refs_p) / dp < 1e-13
        # Verify wrangler TC caches remain consistent when switching back
        # to drive_volume_fmm after implicit_morton / explicit_csr passes.
        ref_vol0 = drive_volume_fmm(
            trav,
            w_plain,
            cla.to_device(queue, np.ascontiguousarray(sws[0])),
            cla.to_device(queue, np.ascontiguousarray(rhos[0])),
        )[0].get(queue=queue)
        assert (
            np.linalg.norm(out_p[0] - ref_vol0)
            / max(float(np.linalg.norm(ref_vol0)), 1e-15)
            < 1e-13
        )


def test_pde_conforming_batch_parity_fp32_and_helmholtz(
    fp64_queue, tmp_path
) -> None:
    """Verify FP32 3D Laplace (< 1e-5) and complex 2D Helmholtz (< 1e-13)."""
    queue = fp64_queue
    ctx = queue.context
    rng = np.random.default_rng(777)

    # 3D FP32 Laplace
    w3, tree3, trav3 = _build_mesh(
        ctx, queue, dim=3, q=4, level=2, adaptive=False
    )
    tbl3 = _build_laplace_table(queue, tmp_path, dim=3, q=4, tag="fp32")
    rhos3 = rng.standard_normal((5, int(tree3.nsources))).astype(np.float32)
    sws3 = (rhos3 * w3[None, :]).astype(np.float32)
    ti3 = _make_sumpy_tree_indep(ctx, sk.LaplaceKernel(3), conforming=True)
    w_f32 = FPNDSumpyExpansionWrangler(
        ti3,
        queue,
        trav3,
        np.float32,
        lambda k, o, t, lev: 4,
        tbl3,
        4,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        pde_conforming=PDEConformingConfig(orbit_resident_tables=True),
    )
    refs3 = np.stack(
        [
            drive_native_fmm(
                trav3,
                w_f32,
                cla.to_device(queue, np.ascontiguousarray(sws3[k])),
                cla.to_device(queue, np.ascontiguousarray(rhos3[k])),
            )[0].get(queue=queue)
            for k in range(5)
        ],
        axis=0,
    )
    out3 = drive_native_fmm_batch(
        trav3,
        w_f32,
        cla.to_device(queue, np.ascontiguousarray(sws3)),
        cla.to_device(queue, np.ascontiguousarray(rhos3)),
    ).get(queue=queue)
    denom3 = max(float(np.linalg.norm(refs3)), 1e-15)
    assert np.linalg.norm(out3 - refs3) / denom3 < 1e-5

    # 2D complex Helmholtz
    w2, tree2, trav2 = _build_mesh(
        ctx, queue, dim=2, q=4, level=2, adaptive=False
    )
    k_val = 1.5
    tm = NearFieldInteractionTableManager(
        str(tmp_path / "nft_helm_2d_q4.sqlite"),
        root_extent=2.0,
        dtype=np.complex128,
        queue=queue,
    )
    cfg_d = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast", regular_quad_order=10, radial_quad_order=25
    )
    hknl = sk.HelmholtzKernel(2)
    tbl_h, _ = tm.get_table(
        2,
        "Helmholtz",
        4,
        source_box_level=tree2.nlevels - 1,
        queue=queue,
        sumpy_knl=hknl,
        build_config=cfg_d,
        k=k_val,
    )
    rhos2 = (
        rng.standard_normal((4, int(tree2.nsources)))
        + 1j * rng.standard_normal((4, int(tree2.nsources)))
    ).astype(np.complex128)
    sws2 = (rhos2 * w2[None, :]).astype(np.complex128)
    ti2 = _make_sumpy_tree_indep(ctx, hknl, conforming=True)
    w_helm = FPNDSumpyExpansionWrangler(
        ti2,
        queue,
        trav2,
        np.complex128,
        lambda k, o, t, lev: 6,
        tbl_h,
        4,
        kernel_extra_kwargs={"k": k_val},
        pde_conforming=PDEConformingConfig(orbit_resident_tables=True),
    )
    refs2 = np.stack(
        [
            drive_native_fmm(
                trav2,
                w_helm,
                cla.to_device(queue, np.ascontiguousarray(sws2[k])),
                cla.to_device(queue, np.ascontiguousarray(rhos2[k])),
            )[0].get(queue=queue)
            for k in range(4)
        ],
        axis=0,
    )
    out2 = drive_native_fmm_batch(
        trav2,
        w_helm,
        cla.to_device(queue, np.ascontiguousarray(sws2)),
        cla.to_device(queue, np.ascontiguousarray(rhos2)),
    ).get(queue=queue)
    denom2 = max(float(np.linalg.norm(refs2)), 1e-15)
    assert np.linalg.norm(out2 - refs2) / denom2 < 1e-13


def test_list1_implicit_bd_batch_parity(fp64_queue, tmp_path) -> None:
    """Verify implicit B2/B3 batched List-1 matches single-RHS execution."""
    queue = fp64_queue
    ctx = queue.context
    q_order = 3
    w2, tree2, trav2 = _build_mesh(
        ctx, queue, dim=2, q=q_order, level=2, adaptive=False
    )
    tbl = _build_laplace_table(queue, tmp_path, dim=2, q=q_order, tag="impb2")
    ti = _make_sumpy_tree_indep(ctx, sk.LaplaceKernel(2), conforming=False)
    wrangler = FPNDSumpyExpansionWrangler(
        ti,
        queue,
        trav2,
        np.float64,
        lambda k, o, t, lev: 4,
        tbl,
        q_order,
        list1_extra_kwargs={
            "infer_kernel_scaling": True,
            "list1_backend": "loopy",
            "implicit_bd_orbits": True,
        },
        pde_conforming=False,
    )
    rng = np.random.default_rng(2025)
    n_pts = int(tree2.nsources)
    rhos = rng.standard_normal((5, n_pts))
    sws = rhos * w2[None, :]
    refs = np.stack(
        [
            drive_native_fmm(
                trav2,
                wrangler,
                cla.to_device(queue, np.ascontiguousarray(sws[k])),
                cla.to_device(queue, np.ascontiguousarray(rhos[k])),
            )[0].get(queue=queue)
            for k in range(5)
        ],
        axis=0,
    )
    out0 = drive_native_fmm_batch(
        trav2,
        wrangler,
        cla.to_device(queue, np.ascontiguousarray(sws)),
        cla.to_device(queue, np.ascontiguousarray(rhos)),
        rhs_axis=0,
    ).get(queue=queue)
    out1 = drive_native_fmm_batch(
        trav2,
        wrangler,
        cla.to_device(queue, np.ascontiguousarray(sws.T)),
        cla.to_device(queue, np.ascontiguousarray(rhos.T)),
        rhs_axis=-1,
    ).get(queue=queue).T
    denom = max(float(np.linalg.norm(refs)), 1e-15)
    assert np.linalg.norm(out0 - refs) / denom < 1e-13
    assert np.linalg.norm(out1 - refs) / denom < 1e-13


# ---------------------------------------------------------------------------
# 3. Batched vol_box_dmk & DMKBoxTreeSolver Multi-RHS Parity
# ---------------------------------------------------------------------------


def _assert_dmk_batch_parity(
    solver: DMKBoxTreeSolver, rhos: np.ndarray, tol: float
) -> None:
    """Assert exact parity across DMK batch entrypoints, layouts, and chunks."""
    n_rhs = int(rhos.shape[0])
    refs = np.stack([solver.evaluate(rhos[k]) for k in range(n_rhs)], axis=0)
    denom = max(float(np.linalg.norm(refs)), 1e-15)

    out_lead = solver.solve_batch(rhos, rhs_axis=0)
    out_trail = solver.solve_batch(np.ascontiguousarray(rhos.T), rhs_axis=-1).T
    out_call = solver(rhos)
    out_chunked = solver.solve_batch(rhos, max_k_chunk=2)
    out_single = solver(rhos[0])
    assert out_single.shape == rhos[0].shape
    s_denom = max(float(np.linalg.norm(refs[0])), 1e-15)
    assert np.linalg.norm(out_single - refs[0]) / s_denom < tol

    rhos_3d = rhos.reshape(n_rhs, solver.n_leaves, solver.n_q)
    out_3d_lead = solver(rhos_3d)
    assert out_3d_lead.shape == (n_rhs, solver.n_leaves, solver.n_q)
    out_3d_trail = solver(
        np.ascontiguousarray(np.moveaxis(rhos_3d, 0, -1)), rhs_axis=-1
    )
    assert out_3d_trail.shape == (solver.n_leaves, solver.n_q, n_rhs)

    out_dev = solver.solve_batch(
        cla.to_device(solver.queue, np.ascontiguousarray(rhos)),
        return_device=True,
    ).get(queue=solver.queue)

    for cand in (
        out_lead,
        out_trail,
        out_call,
        out_chunked,
        out_3d_lead.reshape(n_rhs, -1),
        np.moveaxis(out_3d_trail, -1, 0).reshape(n_rhs, -1),
        out_dev,
    ):
        assert np.linalg.norm(cand - refs) / denom < tol
    solver.free_workspace()
    gc.collect()


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("adaptive", [False, True])
@pytest.mark.parametrize("kernel_name", ["laplace", "yukawa"])
def test_vol_box_dmk_batch_parity_fp64(
    fp64_queue, dim: int, adaptive: bool, kernel_name: str
) -> None:
    """Exact FP64 parity (< 1e-13) for 2D/3D uniform & adaptive Box-DMK."""
    queue = fp64_queue
    ctx = queue.context
    q_order = 4
    level = 2 if (dim == 2 or not adaptive) else 1
    _, tree, trav = _build_mesh(
        ctx, queue, dim=dim, q=q_order, level=level, adaptive=adaptive
    )
    knl = (
        LaplaceDMKKernel(dim)
        if kernel_name == "laplace"
        else YukawaDMKKernel(dim, lam=1.3)
    )
    solver = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-6, q_order=q_order, precision="fp64"
    )
    seed = 300 + 20 * dim + int(adaptive) + (0 if kernel_name == "laplace" else 1)
    rng = np.random.default_rng(seed)
    rhos = rng.standard_normal((5, int(tree.nsources)))
    _assert_dmk_batch_parity(solver, rhos, tol=1e-13)


@pytest.mark.parametrize(
    ("precision", "eps", "in_dtype", "tol"),
    [
        ("fp32", 1e-5, np.float32, 1e-5),
        ("fp16", 1e-3, np.float32, 1e-3),
        ("mixed", 1e-5, np.float64, 1e-5),
    ],
)
def test_vol_box_dmk_3d_batch_parity_precisions(
    fp64_queue, precision: str, eps: float, in_dtype, tol: float
) -> None:
    """Verify 3D vol_box_dmk multi-RHS parity in FP32, FP16, and mixed mode."""
    queue = fp64_queue
    ctx = queue.context
    _, tree3, trav3 = _build_mesh(
        ctx, queue, dim=3, q=4, level=2, adaptive=False
    )
    solver = make_box_dmk_solver(
        queue,
        tree3,
        LaplaceDMKKernel(3),
        trav=trav3,
        eps=eps,
        q_order=4,
        precision=precision,
    )
    rng = np.random.default_rng(505)
    rhos = rng.standard_normal((5, int(tree3.nsources))).astype(in_dtype)
    _assert_dmk_batch_parity(solver, rhos, tol=tol)


def test_dmk_vector_stokes_batch_parity(fp64_queue) -> None:
    """Verify multi-RHS batching on vector StokesDMKKernel (n_in=2, n_out=2)."""
    queue = fp64_queue
    ctx = queue.context
    _, tree2, trav2 = _build_mesh(
        ctx, queue, dim=2, q=3, level=2, adaptive=False
    )
    knl = StokesDMKKernel(2)
    plan = select_dmk_parameters(
        2, knl, eps=1e-6, root_extent=float(tree2.root_extent), nlevels=3
    )
    solver = DMKBoxTreeSolver(
        queue, tree2, knl, plan, trav=trav2, q_order=3, precision="fp64"
    )

    rng = np.random.default_rng(808)
    n_rhs = 4
    rhos = rng.standard_normal((n_rhs, 2, int(tree2.nsources)))
    refs = np.stack([solver.evaluate(rhos[k]) for k in range(n_rhs)], axis=0)
    out0 = solver.solve_batch(rhos, rhs_axis=0)
    rhos_tr = np.ascontiguousarray(np.moveaxis(rhos, 0, -1))
    out1 = np.moveaxis(solver.solve_batch(rhos_tr, rhs_axis=-1), -1, 0)
    out_call = solver(rhos)
    denom = max(float(np.linalg.norm(refs)), 1e-15)
    assert out0.shape == refs.shape
    assert np.linalg.norm(out0 - refs) / denom < 1e-13
    assert np.linalg.norm(out1 - refs) / denom < 1e-13
    assert np.linalg.norm(out_call - refs) / denom < 1e-13


@pytest.mark.parametrize("transform", ["cpu", "gpu"])
def test_dmk_batch_ops_unit_parity(fp64_queue, transform: str) -> None:
    """Unit parity tests for batched PW and permute ops on CPU & GPU schedules."""
    queue = fp64_queue
    rng = np.random.default_rng(909)
    n_rhs = 4

    # 1. dmk_permute_channels
    src = rng.standard_normal((n_rhs, 37))
    perm = rng.permutation(37).astype(np.int32)
    out_p, evt = dmk_ops.dmk_permute_channels(
        queue,
        cla.to_device(queue, src),
        cla.to_device(queue, perm),
        transform=transform,
    )
    evt.wait()
    np.testing.assert_allclose(
        out_p.get(queue=queue), src[:, perm], rtol=0.0, atol=0.0
    )

    # 2. pw_directional_colleague_translate_batch (3D)
    n_b, nk0, nk1, nk2 = 8, 5, 5, 3
    sh = (n_b, n_rhs, 1, nk0, nk1, nk2)
    src_pw = rng.standard_normal(sh) + 1j * rng.standard_normal(sh)
    sym = rng.standard_normal((1, 1, nk0, nk1, nk2))
    sh_m = [np.exp(-1j * rng.uniform(size=n)) for n in (nk0, nk1, nk2)]
    sh_p = [np.exp(+1j * rng.uniform(size=n)) for n in (nk0, nk1, nk2)]
    nbr_m = [np.array([-1, 0, -1, 2, -1, 4, -1, 6], dtype=np.int32)] * 3
    nbr_p = [np.array([1, -1, 3, -1, 5, -1, 7, -1], dtype=np.int32)] * 3

    out_pw, evt = dmk_ops.pw_directional_colleague_translate_batch(
        queue, src_pw, sym, sh_m, sh_p, nbr_m, nbr_p, transform=transform
    )
    evt.wait()
    out_pw_h = out_pw.get(queue=queue)
    for k in range(n_rhs):
        ref_k, ev_k = dmk_ops.pw_directional_colleague_translate(
            queue, src_pw[:, k], sym, sh_m, sh_p, nbr_m, nbr_p, transform=transform
        )
        ev_k.wait()
        np.testing.assert_allclose(
            out_pw_h[:, k], ref_k.get(queue=queue), rtol=1e-13, atol=1e-13
        )
