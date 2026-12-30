# SPDX-License-Identifier: MIT
"""Regression tests for leaf-node volume-potential cancellation, BIE cache
content keying, compiled near-field kernels, and solve-side caching/box search.
"""

from __future__ import annotations

import ast
import gc
from pathlib import Path

import numpy as np
import pytest

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm import cutcell_local_fit as clf
from volumential.fmm.cutcell_local_fit import (
    _volpot_kernels as vk,
    bvp,
    surface_bie,
)
from volumential.fmm.cutcell_local_fit.bvp import (
    _MAX_VOLPOT_CACHE_BYTES,
    _MAX_VOLPOT_CACHE_ENTRIES,
    _VOLPOT_NEAR_CACHE,
    clear_volpot_near_cache,
)
from volumential.fmm.cutcell_local_fit.surface_bie import (
    _NEAR_PANEL_BIE_CACHE,
    _SELF_PANEL_DUFFY_CACHE,
    _eval_double_layer_interior,
    _solve_surface_double_layer_bie,
)
from volumential.mesh._uniform_boxes import BOX_NODES


def _with_volpot_compiled_disabled(fn):
    """Run *fn* with compiled volume-potential Loopty stages disabled."""
    vk._get_compiled_stages()
    saved_stages = vk._BUNDLE_STATE["stages"]
    saved_attempted = vk._BUNDLE_STATE["attempted"]
    vk._BUNDLE_STATE["stages"] = None
    vk._BUNDLE_STATE["attempted"] = True
    try:
        return fn()
    finally:
        vk._BUNDLE_STATE["stages"] = saved_stages
        vk._BUNDLE_STATE["attempted"] = saved_attempted


def test_volpot_kernels_zero_raw_c_loc_budget_and_no_id_cache() -> None:
    """Verify <1,500 LOC per file, zero raw C/CDLL, OpenMP lowering, and no
    ``id(...)`` cache keys in ``surface_bie.py``.
    """
    pkg_dir = Path(bvp.__file__).resolve().parent
    for py_file in sorted(pkg_dir.glob("*.py")):
        n_lines = len(py_file.read_text(encoding="utf-8").splitlines())
        assert n_lines < 1500, f"{py_file.name} exceeds 1,500 LOC ({n_lines})"

    vk_text = Path(vk.__file__).resolve().read_text(encoding="utf-8")
    vk_tree = ast.parse(vk_text)
    imported: set[str] = set()
    for node in ast.walk(vk_tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not ({"ctypes", "subprocess", "loopy"} & imported)
    assert "CDLL" not in vk_text

    # Confirm surface_bie.py has zero id() calls and zero .kind branching
    bie_tree = ast.parse(
        Path(surface_bie.__file__).resolve().read_text(encoding="utf-8")
    )
    for node in ast.walk(bie_tree):
        if isinstance(node, ast.Attribute) and node.attr == "kind":
            raise AssertionError(
                f"surface_bie.py must not access .kind (L{node.lineno})"
            )
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "id"
        ):
            raise AssertionError(
                f"surface_bie.py must not key caches with id() (L{node.lineno})"
            )

    if native_c_available() and hasattr(vk.loopty, "StageBundle"):
        for stage_name in vk._VOLPOT_STAGES:
            src = vk.cutcell_volpot_schedule(stage_name).emit_c(openmp=True)
            assert "#pragma omp" in src, f"Expected OpenMP pragma in {stage_name}"
        stages = vk._get_compiled_stages()
        assert stages is not None
        assert set(stages) == set(vk._VOLPOT_STAGES)


@pytest.mark.parametrize("body_name", ("offset_ball", "rotated_torus", "lobed_star"))
def test_leaf_node_and_ultra_near_targets_uniform_bvp(body_name: str) -> None:
    """Verify volume potential at exact leaf nodes and ultra-near offsets
    (``0`` through ``1e-2 h``) stays cleanly at the discretization accuracy floor.
    """
    body = clf.make_benchmark_body(body_name)
    ext = clf.LocalCutCellExtension(
        body, n_per_axis=8, piece_gauss_order=3, workers=2
    )
    prob = clf.make_benchmark_source("modulated_wave", wavenumber=1.0 / ext.h)
    rng = np.random.default_rng(101)

    # Sample both inner-leaf and cut-leaf nodes well inside the domain
    inner_l, inner_n = np.nonzero(ext.active_inside[: ext.n_inner])
    cut_l, cut_n = np.nonzero(ext.active_inside[ext.n_inner :])
    cut_l = cut_l + ext.n_inner

    x_inner = ext._active_lo[inner_l] + ext.h * BOX_NODES[inner_n]
    x_cut = ext._active_lo[cut_l] + ext.h * BOX_NODES[cut_n]
    x_inner = x_inner[rng.permutation(len(x_inner))[:600]]
    x_cut = x_cut[rng.permutation(len(x_cut))[:600]]
    x_inner = x_inner[
        body.signed_depth(x_inner, sample_spacing=0.15 * ext.h) > 0.05 * ext.h
    ][:30]
    x_cut = x_cut[
        body.signed_depth(x_cut, sample_spacing=0.15 * ext.h) > 0.05 * ext.h
    ][:30]
    base_nodes = np.concatenate([x_inner, x_cut], axis=0)
    assert len(base_nodes) >= 20

    offsets = (0.0, 1.0e-12, 1.0e-10, 1.0e-8, 1.0e-7, 1.0e-6, 1.0e-4, 1.0e-2)
    target_blocks: list[np.ndarray] = []
    for d_off in offsets:
        u = rng.standard_normal(base_nodes.shape)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        target_blocks.append(base_nodes + (d_off * ext.h) * u)
    targets = np.concatenate(target_blocks, axis=0)

    res = clf.solve_cutcell_laplace_bvp(
        ext,
        prob.rhs,
        prob.potential,
        targets,
        exact_fn=prob.potential,
        bie_order=10,
        workers=2,
    )
    err = np.abs(res.phi_targets - prob.potential(targets)) / res.potential_scale_m
    err_by_off = err.reshape(len(offsets), len(base_nodes))
    max_per_off = err_by_off.max(axis=1)
    floor_far = float(max_per_off[-1])
    for d_off, max_e in zip(offsets, max_per_off, strict=True):
        assert float(max_e) < max(5.0e-9, 5.0 * floor_far), (
            f"{body_name} offset={d_off:.1e}h: err={max_e:.2e}, "
            f"far_floor={floor_far:.2e}"
        )

    # Verify compiled vs pure-NumPy parity on adaptive_volume_potential_at_points
    # including exact nodes and ultra-near offsets
    sub_tgts = np.concatenate(
        [
            base_nodes[:8],
            target_blocks[1][:8],
            target_blocks[5][:8],
            target_blocks[-1][:8],
        ],
        axis=0,
    )
    v_comp = clf.adaptive_volume_potential_at_points(res.extension, sub_tgts)
    v_num = _with_volpot_compiled_disabled(
        lambda: clf.adaptive_volume_potential_at_points(res.extension, sub_tgts)
    )
    np.testing.assert_allclose(v_comp, v_num, rtol=1.0e-13, atol=1.0e-13)


def test_leaf_node_and_ultra_near_targets_adaptive_bvp() -> None:
    """Verify adaptive volume-potential and adaptive BVP drivers stay accurate
    on leaf nodes and ultra-near offsets down to ``1e-12 h``.
    """
    ball = clf.make_benchmark_body("offset_ball")
    src = clf.make_benchmark_source(
        "gaussian_peak", peak_center=(0.15, -0.1, 0.05), peak_width=0.14
    )
    adap = clf.AdaptiveCutCellExtension(
        ball, base_level=2, max_level=3, piece_gauss_order=3
    )
    ext_res = adap.fit_and_extend(
        src.rhs,
        tau_eta=1.0e-5,
        max_passes=1,
        lender_mode="lender",
        workers=2,
    )

    rng = np.random.default_rng(77)
    all_nodes = (
        ext_res.leaf_lower[:, None, :]
        + ext_res.leaf_h[:, None, None] * BOX_NODES[None, :, :]
    ).reshape(-1, 3)
    all_h = np.repeat(ext_res.leaf_h, len(BOX_NODES))
    pick = rng.permutation(len(all_nodes))[:800]
    cand_x = all_nodes[pick]
    cand_h = all_h[pick]
    keep = ball.signed_depth(cand_x, sample_spacing=0.05) > 0.08
    base_x = cand_x[keep][:25]
    base_h = cand_h[keep][:25]
    assert len(base_x) >= 10

    offsets = (0.0, 1.0e-12, 1.0e-10, 1.0e-7, 1.0e-6, 1.0e-4, 1.0e-2)
    blocks: list[np.ndarray] = []
    for d_off in offsets:
        u = rng.standard_normal(base_x.shape)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        blocks.append(base_x + (d_off * base_h)[:, None] * u)
    tgts = np.concatenate(blocks, axis=0)

    phi, _ = clf.solve_adaptive_cutcell_laplace_bvp(
        ball,
        ext_res,
        src.potential,
        tgts,
        panel_side=0.35,
        bie_order=8,
        workers=2,
    )
    u_ex = src.potential(tgts)
    scale = max(float(np.max(np.abs(u_ex))), 1.0e-30)
    err = np.abs(phi - u_ex).reshape(len(offsets), len(base_x)) / scale
    max_per_off = err.max(axis=1)
    floor_far = float(max_per_off[-1])
    for d_off, max_e in zip(offsets, max_per_off, strict=True):
        assert float(max_e) < max(5.0e-7, 5.0 * floor_far), (
            f"adaptive offset={d_off:.1e}h: err={max_e:.2e}, far={floor_far:.2e}"
        )


def test_bie_cache_five_distinct_ellipsoids_with_gc_reuse() -> None:
    """Loop over 5 distinct ellipsoids forcing ``gc.collect()`` between iterations
    and verify zero stale cache collisions (every ellipsoid ``<= 1e-11``).
    """
    _SELF_PANEL_DUFFY_CACHE.clear()
    _NEAR_PANEL_BIE_CACHE.clear()

    rng = np.random.default_rng(2026)
    base_pts = rng.uniform(-0.32, 0.32, size=(40, 3))
    pole = np.array([2.4, -1.8, 2.1], dtype=np.float64)

    def u_harm(x: np.ndarray) -> np.ndarray:
        return 1.0 / np.linalg.norm(x - pole[None, :], axis=-1)

    ellipsoid_axes = [
        (0.80, 0.70, 0.62),
        (0.80, 0.70, 0.60),
        (0.80, 0.70, 0.58),
        (0.80, 0.70, 0.56),
        (0.80, 0.70, 0.54),
        (0.90, 0.90, 0.50),
        (0.85, 0.70, 0.65),
    ]

    prev_fps: set[str] = set()
    for axes in ellipsoid_axes:
        surf = clf.ParametricSurface3D.from_star(
            [(0, 0, 0)], [1.0], linear_map=np.diag(axes)
        )
        mesh = surf.build_base_panels(0.5, order=10)
        fp = mesh.panel_fingerprint()
        assert fp not in prev_fps
        prev_fps.add(fp)

        b_surf = u_harm(mesh.nodes.reshape(-1, 3))
        mu, _ = _solve_surface_double_layer_bie(
            mesh, b_surf, gmres_tol=1.0e-12, fmm_tol=1.0e-12
        )
        tgts = base_pts * np.asarray(axes, dtype=np.float64)[None, :]
        val = _eval_double_layer_interior(mesh, mu, tgts, fmm_tol=1.0e-12)
        exact = u_harm(tgts)
        rel_err = float(np.max(np.abs(val - exact)) / np.max(np.abs(b_surf)))
        assert rel_err <= 1.0e-11, f"Ellipsoid {axes} got stale error {rel_err:.2e}"

        del surf, mesh, mu, b_surf
        gc.collect()

    # Identical geometry built in a fresh surface object MUST hit the cache
    s_a = clf.ParametricSurface3D.from_star(
        [(0, 0, 0)], [1.0], linear_map=np.diag((0.85, 0.70, 0.65))
    )
    m_a = s_a.build_base_panels(0.5, order=10)
    fp_a = m_a.panel_fingerprint()
    assert any(k[0] == fp_a for k in _SELF_PANEL_DUFFY_CACHE)
    assert any(k[0] == fp_a for k in _NEAR_PANEL_BIE_CACHE)


def test_repeat_solve_reuses_panel_mesh_and_bounded_volpot_cache() -> None:
    """Verify repeat solves across different sources and target sets reuse
    panel meshes, BIE operators, and bounded volume-potential near plans.
    """
    clear_volpot_near_cache()
    _SELF_PANEL_DUFFY_CACHE.clear()
    _NEAR_PANEL_BIE_CACHE.clear()

    star = clf.make_benchmark_body("lobed_star")
    ext = clf.LocalCutCellExtension(
        star, n_per_axis=8, piece_gauss_order=3, workers=2
    )
    rng = np.random.default_rng(19)
    cand = rng.uniform(-0.9, 0.9, size=(2000, 3))
    ins = cand[star.eval_inside_indicator(cand, sample_spacing=0.15 * ext.h) > 0.04]
    tgts_1 = ins[:40]
    tgts_2 = ins[40:80]

    src1 = clf.make_benchmark_source("modulated_wave", wavenumber=1.0 / ext.h)
    src2 = clf.make_benchmark_source("wave_plus_pole", wavenumber=1.0 / ext.h)

    r1 = clf.solve_cutcell_laplace_bvp(
        ext,
        src1.rhs,
        src1.potential,
        tgts_1,
        exact_fn=src1.potential,
        bie_order=10,
        workers=2,
    )
    assert r1.rel_error is not None and r1.rel_error < 5.0e-8
    n_volpot_after_1 = len(_VOLPOT_NEAR_CACHE)
    n_self_after_1 = len(_SELF_PANEL_DUFFY_CACHE)
    n_near_after_1 = len(_NEAR_PANEL_BIE_CACHE)
    assert n_volpot_after_1 == 1
    assert n_self_after_1 == 1
    assert n_near_after_1 == 1

    # Second solve with a DIFFERENT source AND DIFFERENT target points reuses
    # the refined panel mesh, BIE operator, and surf_pts near-field plan!
    r2 = clf.solve_cutcell_laplace_bvp(
        ext,
        src2.rhs,
        src2.potential,
        tgts_2,
        exact_fn=src2.potential,
        bie_order=10,
        workers=2,
    )
    assert r2.rel_error is not None and r2.rel_error < 5.0e-8
    assert r2.panel_refinement.n_final_panels == r1.panel_refinement.n_final_panels
    assert len(_VOLPOT_NEAR_CACHE) == 1
    assert len(_SELF_PANEL_DUFFY_CACHE) == 1
    assert len(_NEAR_PANEL_BIE_CACHE) == 1
    assert len(_VOLPOT_NEAR_CACHE) <= _MAX_VOLPOT_CACHE_ENTRIES
    assert (
        sum(p.exact_bytes for p in _VOLPOT_NEAR_CACHE.values())
        <= _MAX_VOLPOT_CACHE_BYTES
    )
