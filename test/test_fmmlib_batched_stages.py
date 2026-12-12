# SPDX-License-Identifier: MIT
"""Agreement tests for batched FMMLib P2M and GEMM L2P against boxtree reference."""

from types import SimpleNamespace

import numpy as np
import pytest
from boxtree.pyfmmlib_integration import FMMLibExpansionWrangler

import volumential.meshgen as mg
from volumential.wranglers.fmmlib_batched import FMMLibBatchedStagesMixin


def _build_wrangler(queue, *, dim, kernel_type, q_order, nlevels, fmm_order, graded=False, helmholtz_k=2.0):
    from sumpy.kernel import HelmholtzKernel, LaplaceKernel

    from volumential.expansion_wrangler_fpnd import (
        FPNDFMMLibExpansionWrangler,
        FPNDFMMLibTreeIndependentDataForWrangler,
    )

    ctx = queue.context
    mesh = {2: mg.MeshGen2D, 3: mg.MeshGen3D}[dim](q_order, nlevels, -0.5, 0.5, queue=queue)
    if graded:
        centers = mesh.get_cell_centers()
        mesh.update_mesh(-np.linalg.norm(centers - np.full(dim, -0.5), axis=1), 0.2, 0.0)

    q_points, q_weights, tree, traversal = mg.build_geometry_info(
        ctx, queue, dim, q_order, mesh, bbox=np.array([[-0.5, 0.5]] * dim, dtype=np.float64),
    )
    knl = LaplaceKernel(dim) if kernel_type == "laplace" else HelmholtzKernel(dim)
    kernel_extra_kwargs = {} if kernel_type == "laplace" else {knl.helmholtz_k_name: helmholtz_k}
    tree_indep = FPNDFMMLibTreeIndependentDataForWrangler(ctx, None, None, [knl], exclude_self=True)
    fake_table = SimpleNamespace(source_box_extent=1.0, quad_order=q_order, is_built=True)
    wrangler = FPNDFMMLibExpansionWrangler(
        tree_indep, queue, tree, [fake_table], np.complex128,
        lambda kernel, kernel_args, tree_, lev: fmm_order, q_order,
        kernel_extra_kwargs=kernel_extra_kwargs, traversal=traversal,
    )
    coords = np.array([c.get(queue) for c in q_points])
    density = np.exp(-16 * np.sum(coords**2, axis=0)) * (1 + coords[0] - 2 * coords[-2] * coords[-1])
    weights = wrangler.reorder_sources(density * q_weights.get(queue))
    return wrangler, weights


def _random_locals(wrangler, seed=17):
    rng = np.random.default_rng(seed)
    exps = wrangler.local_expansion_zeros()
    exps[:] = rng.standard_normal(exps.shape) + 1j * rng.standard_normal(exps.shape)
    return exps


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kernel_type", ["laplace", "helmholtz"])
@pytest.mark.parametrize("graded", [False, True])
def test_batched_form_multipoles_and_gemm_eval_locals_agree_with_boxtree(fp64_queue, dim, kernel_type, graded):
    """Verify both batched P2M (*formmp_imany) and GEMM L2P match boxtree's reference."""
    wrangler, weights = _build_wrangler(
        fp64_queue, dim=dim, kernel_type=kernel_type,
        q_order=4, nlevels=3, fmm_order=8, graded=graded,
    )
    trav = wrangler.traversal

    # 1) GEMM L2P
    assert wrangler._gemm_l2p_supported()
    local_exps = _random_locals(wrangler)
    l2p_args = (trav.level_start_target_box_nrs, trav.target_boxes, local_exps)
    pot_new, _ = wrangler.eval_locals(*l2p_args)
    pot_ref = FMMLibExpansionWrangler.eval_locals(wrangler, wrangler._fmmlib_actx, *l2p_args)
    assert np.linalg.norm(pot_ref) > 0
    assert np.linalg.norm(pot_new - pot_ref) / np.linalg.norm(pot_ref) <= 1e-12

    # 2) Batched P2M (when pyfmmlib provides *_imany)
    if wrangler._get_batched_formmp_routine() is not None:
        p2m_args = (trav.level_start_source_box_nrs, trav.source_boxes, [weights])
        mp_new, _ = wrangler.form_multipoles(*p2m_args)
        mp_ref = FMMLibExpansionWrangler.form_multipoles(wrangler, wrangler._fmmlib_actx, *p2m_args)
        assert np.abs(mp_ref).max() > 0
        assert np.abs(mp_new - mp_ref).max() / np.abs(mp_ref).max() <= 1e-14


def test_batched_stage_fallback_paths(fp64_queue, monkeypatch):
    """Fallback paths for both form_multipoles and eval_locals match the fast paths."""
    wrangler, weights = _build_wrangler(
        fp64_queue, dim=3, kernel_type="laplace", q_order=3, nlevels=2, fmm_order=6,
    )
    trav = wrangler.traversal
    p2m_args = (trav.level_start_source_box_nrs, trav.source_boxes, [weights])
    mp_fast, _ = wrangler.form_multipoles(*p2m_args)
    local_exps = _random_locals(wrangler)
    l2p_args = (trav.level_start_target_box_nrs, trav.target_boxes, local_exps)
    pot_fast, _ = wrangler.eval_locals(*l2p_args)

    monkeypatch.setattr(type(wrangler), "_get_batched_formmp_routine", lambda self: None)
    monkeypatch.setattr(type(wrangler), "_gemm_l2p_supported", lambda self: False)
    mp_fb, _ = wrangler.form_multipoles(*p2m_args)
    pot_fb, _ = wrangler.eval_locals(*l2p_args)
    assert np.abs(mp_fast - mp_fb).max() / np.abs(mp_fb).max() <= 1e-14
    assert np.linalg.norm(pot_fast - pot_fb) / np.linalg.norm(pot_fb) <= 1e-12


def _layout_checker(n_boxes, n_targets_per_box, dim=2):
    rng = np.random.default_rng(20260910)
    pattern = rng.uniform(-0.2, 0.2, size=(dim, n_targets_per_box))
    centers = rng.uniform(-1.0, 1.0, size=(dim, n_boxes))
    targets = np.concatenate([centers[:, b][:, None] + pattern for b in range(n_boxes)], axis=1)
    starts = np.arange(n_boxes) * n_targets_per_box
    checker = SimpleNamespace(
        tree=SimpleNamespace(root_extent=2.0, box_centers=centers),
        box_target_starts=lambda: starts,
        _get_targets=lambda pslice: targets[:, pslice],
        _L2P_OFFSET_RTOL=FMMLibBatchedStagesMixin._L2P_OFFSET_RTOL,
        targets=targets,
        pattern=pattern,
    )
    checker.ok = lambda: FMMLibBatchedStagesMixin._l2p_level_layout_ok(
        checker, lev=1, boxes=np.arange(n_boxes),
        counts=np.full(n_boxes, n_targets_per_box), ref_offsets=pattern,
    )
    return checker


@pytest.mark.parametrize("bad_box", [None, 0, 1, 2, 4, 5, 7, 8])
def test_l2p_layout_check_detects_any_misplaced_box(bad_box):
    checker = _layout_checker(n_boxes=9, n_targets_per_box=4)
    if bad_box is None:
        assert checker.ok()
    else:
        checker.targets[0, bad_box * 4] += 0.5
        assert not checker.ok()


def test_l2p_layout_check_rejects_mismatched_count():
    checker = _layout_checker(n_boxes=5, n_targets_per_box=4)
    counts = np.full(5, 4)
    counts[2] = 3
    assert not FMMLibBatchedStagesMixin._l2p_level_layout_ok(
        checker, lev=1, boxes=np.arange(5), counts=counts, ref_offsets=checker.pattern,
    )
