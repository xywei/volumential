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
    _normal_hybrid,
    _volpot_kernels as vk,
    bvp,
    local_fit,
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


def test_leaf_node_non_power_of_two_n10_exact_cancellation() -> None:
    """Verify bit-exact source-node coordinates for non-power-of-two ``N=10``
    (``h = 0.2``) so FMA contraction never breaks self-node omission.
    """
    lo = np.array([[-1.0, -1.0, -1.0]], dtype=np.float64)
    hs = np.array([0.2], dtype=np.float64)
    box_nodes_1d = np.ascontiguousarray(
        lo[:, :, None] + hs[:, None, None] * bvp._UNIT_NODES[None, None, :],
        dtype=np.float64,
    )
    src_grid = np.empty((1, 8, 8, 8, 3), dtype=np.float64)
    src_grid[..., 0] = box_nodes_1d[:, 0, :][:, :, None, None]
    src_grid[..., 1] = box_nodes_1d[:, 1, :][:, None, :, None]
    src_grid[..., 2] = box_nodes_1d[:, 2, :][:, None, None, :]
    tgt = src_grid.reshape(-1, 3)

    w8_3d = np.einsum("i,j,k->ijk", bvp._W8, bvp._W8, bvp._W8).ravel() / 8.0
    charge_8 = np.ones((1, 512), dtype=np.float64) * (
        (hs**3)[:, None] * (w8_3d / (4.0 * np.pi))[None, :]
    )
    tgt_ptr = np.arange(len(tgt) + 1, dtype=np.int64)
    pair_bi = np.zeros(len(tgt), dtype=np.int64)

    out_comp = np.zeros(len(tgt), dtype=np.float64)
    if vk.subtract_naive_8pt_compiled(
        tgt_ptr, pair_bi, tgt, box_nodes_1d, charge_8, out_comp
    ):
        ref = np.zeros(len(tgt), dtype=np.float64)
        for t in range(len(tgt)):
            diff = tgt[t][None, :] - tgt
            r2 = np.sum(diff * diff, axis=1)
            m = r2 > 0.0
            ref[t] = -np.sum(charge_8[0, m] / np.sqrt(r2[m]))
        np.testing.assert_allclose(out_comp, ref, rtol=1.0e-13, atol=1.0e-13)

    # Full N=10 BVP check on exact leaf nodes and ultra-near offsets
    ball = clf.make_benchmark_body("offset_ball")
    ext = clf.LocalCutCellExtension(
        ball, n_per_axis=10, piece_gauss_order=3, workers=2
    )
    prob = clf.make_benchmark_source("modulated_wave", wavenumber=1.0 / ext.h)
    rng = np.random.default_rng(1010)
    inner_l, inner_n = np.nonzero(ext.active_inside[: ext.n_inner])
    x_in = ext._active_lo[inner_l] + ext.h * BOX_NODES[inner_n]
    x_in = x_in[rng.permutation(len(x_in))[:400]]
    base_nodes = x_in[
        ball.signed_depth(x_in, sample_spacing=0.15 * ext.h) > 0.05 * ext.h
    ][:25]
    assert len(base_nodes) >= 15

    offsets = (0.0, 1.0e-12, 1.0e-7, 1.0e-6, 1.0e-2)
    blocks: list[np.ndarray] = []
    for d_off in offsets:
        u = rng.standard_normal(base_nodes.shape)
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        blocks.append(base_nodes + (d_off * ext.h) * u)
    targets = np.concatenate(blocks, axis=0)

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
    max_per_off = err.reshape(len(offsets), len(base_nodes)).max(axis=1)
    floor_far = float(max_per_off[-1])
    for d_off, max_e in zip(offsets, max_per_off, strict=True):
        assert float(max_e) < max(5.0e-9, 5.0 * floor_far), (
            f"N=10 offset={d_off:.1e}h: err={max_e:.2e}, far_floor={floor_far:.2e}"
        )


def test_local_fit_fallback_compares_full_family_errors_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Fallback selection must compare full 48-direction family errors so a
    screen-failing candidate with a low 8-direction screen error cannot displace
    a candidate with a smaller true 48-direction error.
    """
    leaf_lo = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    leaf_h = 0.25
    pts = leaf_lo[None, :] + leaf_h * BOX_NODES[:64]
    wts = np.full(len(pts), (leaf_h**3) / len(pts), dtype=np.float64)
    piece = local_fit.CutPieceGeometry(
        leaf_lower=leaf_lo,
        leaf_h=leaf_h,
        extent=np.array([[0.0, leaf_h]] * 3, dtype=np.float64),
        reaches=np.ones((3, 2), dtype=np.bool_),
        points=pts,
        weights=wts,
        volume=float(np.sum(wts)),
        share=1.0,
        centroid=np.full(3, 0.5 * leaf_h, dtype=np.float64),
        foot=np.zeros(3, dtype=np.float64),
        normal=np.array([1.0, 0.0, 0.0], dtype=np.float64),
        shape=np.zeros((3, 3), dtype=np.float64),
        w_k=1.0,
    )
    node_idx = np.arange(512, dtype=np.int64)
    node_xyz = leaf_lo[None, :] + leaf_h * BOX_NODES
    out_nodes = node_xyz.copy()

    def _node_query(_lo: np.ndarray, _hi: np.ndarray):
        return node_idx, node_xyz

    # Candidate 0: fails 8-dir screen (2e-8), high full 48-dir error (1e-6).
    # Candidate 1: passes 8-dir screen (5e-9), smaller full 48-dir error (3e-8).
    schedule_two = (((1.5, 1.5, 1.5), 9), ((2.0, 2.0, 2.0), 11))
    monkeypatch.setattr(local_fit, "_CANDIDATE_SCHEDULE", schedule_two)
    monkeypatch.setattr(
        local_fit,
        "_qr_factor_design",
        lambda v: (
            np.eye(v.shape[0], v.shape[1], dtype=np.float64),
            np.eye(v.shape[1], dtype=np.float64),
            1.0,
        ),
    )

    n_pts = len(piece.points)
    cand_state = {"idx": -1}

    def _fake_eval_basis(
        p: np.ndarray, _bl: np.ndarray, _bh: np.ndarray, deg: int
    ) -> np.ndarray:
        if len(p) == len(node_xyz) and deg in (9, 11):
            cand_state["idx"] = 0 if deg == 9 else 1
        return np.zeros((len(p), int(local_fit._DEG_NB[deg])), dtype=np.float64)

    monkeypatch.setattr(local_fit, "eval_legendre_product_basis", _fake_eval_basis)
    monkeypatch.setattr(
        local_fit,
        "_eval_interpolated_basis_on_leaf",
        lambda p, _lo, _h, _bl, _bh, deg: np.zeros(
            (len(p), int(local_fit._DEG_NB[deg])), dtype=np.float64
        ),
    )

    # Scale synthetic residuals so _family_error_from_sq yields exact target errors.
    scale_denom = piece.w_k * np.sqrt(float(np.sum(piece.weights)))

    def _fake_test_family(
        _piece, p: np.ndarray, _inv_h: float, _body_scale: float, dirs: np.ndarray
    ):
        nc = len(dirs)
        if len(p) == len(node_xyz):
            return (
                np.zeros((len(p), 4 * nc), dtype=np.float64),
                np.zeros((len(p), 2 * nc), dtype=np.float64),
            )
        f1 = np.zeros((n_pts, 4 * nc), dtype=np.float64)
        f2 = np.zeros((n_pts, 2 * nc), dtype=np.float64)
        if cand_state["idx"] == 0:
            # 8-dir screen sees 2e-8; full 48-dir chunk (nc=16) sees 1e-6
            f2[:, 0] = 2.0e-8 / scale_denom
            if nc > 8:
                f2[:, 1] = 1.0e-6 / scale_denom
        else:
            # Passes 8-dir screen (5e-9); full 48-dir sees 3e-8
            f2[:, 0] = 5.0e-9 / scale_denom
            if nc > 8:
                f2[:, 1] = 3.0e-8 / scale_denom
        return f1, f2

    monkeypatch.setattr(local_fit, "_eval_test_family", _fake_test_family)
    rec = local_fit._fit_single_cut_leaf(
        0,
        piece,
        _node_query,
        out_nodes,
        body_scale=1.0,
        enforce_sprime_on_select=False,
    )
    assert rec is not None
    assert rec.leaf_geo is True
    assert rec.candidate_index == 1
    assert rec.fam_error < 5.0e-8

    # Preserve None return when no candidate reaches a valid factored fit
    monkeypatch.setattr(local_fit, "_qr_factor_design", lambda _v: None)
    assert (
        local_fit._fit_single_cut_leaf(
            0,
            piece,
            _node_query,
            out_nodes,
            body_scale=1.0,
            enforce_sprime_on_select=False,
        )
        is None
    )


def test_load_extension_geometry_accepts_legacy_v1_fingerprint(
    tmp_path: Path,
) -> None:
    """Version-1 saved geometry files written with the legacy fingerprint must
    still load for the identical surface and reject mismatched surfaces.
    """
    ball = clf.make_benchmark_body("offset_ball")
    ext = clf.LocalCutCellExtension(
        ball, n_per_axis=8, piece_gauss_order=2, workers=2
    )
    cache_path = _normal_hybrid.save_extension_geometry(ext, tmp_path / "ext.npz")

    # Rewrite surface_fp to the legacy v1 format (no shapes/separators)
    legacy_fp = _normal_hybrid._legacy_v1_surface_fingerprint(ball)
    assert legacy_fp != _normal_hybrid.surface_fingerprint(ball)
    with np.load(str(cache_path), allow_pickle=False) as orig:
        payload = {k: orig[k] for k in orig.files}
    payload["surface_fp"] = np.array(
        list(legacy_fp.encode("ascii")), dtype=np.uint8
    )
    legacy_path = tmp_path / "ext_legacy_v1.npz"
    np.savez(str(legacy_path), **payload)

    reloaded = _normal_hybrid.load_extension_geometry(legacy_path, ball, workers=1)
    assert reloaded.n_per_axis == ext.n_per_axis
    assert reloaded.n_cut == ext.n_cut

    other = clf.ParametricSurface3D.from_star(
        [(0, 0, 0)], [1.0], linear_map=np.diag((0.8, 0.7, 0.6))
    )
    with pytest.raises(ValueError, match="does not match"):
        _normal_hybrid.load_extension_geometry(legacy_path, other, workers=1)


def test_check_double_layer_identity_trigger_and_resolved() -> None:
    """Verify ``check_double_layer_identity`` catches under-resolved near rows
    and stays silent at ``<= 1e-10`` on a well-resolved smooth panel mesh.
    """
    import warnings

    ball = clf.make_benchmark_body("offset_ball")
    mesh_fine = ball.build_base_panels(0.45, order=10)
    with warnings.catch_warnings(record=True) as rec_ok:
        warnings.simplefilter("always")
        defect_fine = surface_bie.check_double_layer_identity(
            mesh_fine, n_probes=12, duffy_order=14, warn_tol=1.0e-6
        )
    assert defect_fine < 1.0e-10
    assert len(rec_ok) == 0

    # Trigger case: coarse mesh without near correction exhibits >= 1e-3 drift
    mesh_coarse = ball.build_base_panels(0.95, order=4)
    with pytest.warns(UserWarning, match="double-layer identity defect"):
        defect_bad = surface_bie.check_double_layer_identity(
            mesh_coarse, n_probes=12, close_ratio=0.0, warn_tol=1.0e-3
        )
    assert defect_bad > 1.0e-2


def test_bvp_near_field_preset_fast_accuracy_and_cache_separation() -> None:
    """Verify ``near_field_preset='fast'`` reduces exact-row work while keeping
    ``<= 1e-10`` agreement against ``'standard'`` and separating cache keys.
    """
    clear_volpot_near_cache()
    n = 3
    h = 2.0 / n
    g = np.arange(n, dtype=np.int64)
    gi, gj, gk = np.meshgrid(g, g, g, indexing="ij")
    lo = -1.0 + h * np.stack([gi.ravel(), gj.ravel(), gk.ravel()], axis=1)
    hs = np.full(len(lo), h, dtype=np.float64)
    pts = lo[:, None, :] + h * BOX_NODES[None, :, :]
    f_arr = (
        np.cos(3.0 * pts[..., 0])
        * np.cos(2.5 * pts[..., 1])
        * np.cos(2.0 * pts[..., 2])
    )
    rng = np.random.default_rng(314)
    tgt = rng.standard_normal((48, 3))
    tgt = 0.55 * tgt / np.linalg.norm(tgt, axis=1, keepdims=True)

    p_std = bvp._get_or_build_cached_near_plan(lo, hs, tgt, "standard")
    p_fast = bvp._get_or_build_cached_near_plan(lo, hs, tgt, "fast")
    assert len(_VOLPOT_NEAR_CACHE) == 2
    assert len(p_fast.exact_bi) < len(p_std.exact_bi)

    v_std = bvp._eval_volume_potential_multilevel(
        lo, hs, f_arr, tgt, cache_prefix_len=len(tgt), near_field_preset="standard"
    )
    v_fast = bvp._eval_volume_potential_multilevel(
        lo, hs, f_arr, tgt, cache_prefix_len=len(tgt), near_field_preset="fast"
    )
    rel_err = float(
        np.max(np.abs(v_fast - v_std)) / max(float(np.max(np.abs(v_std))), 1e-30)
    )
    assert rel_err < 1.0e-10
    with pytest.raises(ValueError, match="unsupported near_field_preset"):
        bvp._build_near_field_plan(lo, hs, tgt, near_field_preset="bad")  # type: ignore[arg-type]


def test_volpot_cached_ring_delta_rows_parity_and_memory_cap() -> None:
    """Verify per-tier cached f64/f32 ring-delta rows match uncached ring eval
    to ``< 1e-12``, respect byte caps, and clear cleanly.
    """
    clear_volpot_near_cache()
    n = 3
    h = 2.0 / n
    g = np.arange(n, dtype=np.int64)
    gi, gj, gk = np.meshgrid(g, g, g, indexing="ij")
    lo = -1.0 + h * np.stack([gi.ravel(), gj.ravel(), gk.ravel()], axis=1)
    hs = np.full(len(lo), h, dtype=np.float64)
    pts = lo[:, None, :] + h * BOX_NODES[None, :, :]
    f_arr = (
        np.sin(2.3 * pts[..., 0] + 0.1)
        * np.cos(1.9 * pts[..., 1] - 0.2)
        * np.cos(2.7 * pts[..., 2])
    )
    rng = np.random.default_rng(2718)
    tgt = rng.standard_normal((36, 3))
    tgt = 0.58 * tgt / np.linalg.norm(tgt, axis=1, keepdims=True)

    p_cached = bvp._get_or_build_cached_near_plan(
        lo, hs, tgt, "standard", cache_ring_weights=True
    )
    p_uncached = bvp._get_or_build_cached_near_plan(
        lo, hs, tgt, "standard", cache_ring_weights=False
    )
    if vk._get_volpot_stages() is not None:
        for rp in p_cached.ring_plans:
            if len(rp.pair_bi) > 0:
                assert rp.delta_rows is not None
                want_dt = np.float64 if rp.order_q >= 16 else np.float32
                assert rp.delta_rows.dtype == want_dt
        for rp in p_uncached.ring_plans:
            assert rp.delta_rows is None

    v_cached = bvp._eval_volume_potential_multilevel(
        lo, hs, f_arr, tgt, cache_prefix_len=len(tgt), cache_ring_weights=True
    )
    v_uncached = bvp._eval_volume_potential_multilevel(
        lo, hs, f_arr, tgt, cache_prefix_len=len(tgt), cache_ring_weights=False
    )
    rel = float(
        np.max(np.abs(v_cached - v_uncached))
        / max(float(np.max(np.abs(v_uncached))), 1e-30)
    )
    assert rel < 1.0e-12

    # Tiny byte cap must skip allocating ring delta rows without crashing
    p_capped = bvp._build_near_field_plan(
        lo, hs, tgt, precompute_exact_rows=True,
        cache_ring_weights=True, max_bytes=1024,
    )
    assert p_capped.exact_bytes <= 1024
    assert all(rp.delta_rows is None for rp in p_capped.ring_plans)
    clear_volpot_near_cache()
    assert len(_VOLPOT_NEAR_CACHE) == 0


def test_torus_closest_point_batch_parity() -> None:
    """Verify vectorized batched torus closest-point projection satisfies
    on-surface, orthogonality, global-min, and 1-vs-batch parity to ``1e-12``.
    """
    from volumential.fmm._cutcell_core import closest_point as cp
    from volumential.fmm.cutcell_high_order_bvp.domains import (
        make_wavy_torus_domain,
    )

    rm, r0, amp, m, n, ctr = 1.0, 0.35, 0.05, 3, 2, (0.0, 0.0, 0.0)
    dom = make_wavy_torus_domain(rm, r0, amp, m, n, ctr)
    rng = np.random.default_rng(2027)
    pts = rng.uniform(-1.2, 1.2, size=(48, 3))
    pts[:6] = np.array([
        [1.0, 0.0, 0.0], [-1.0, 1e-8, 0.05], [0.0, 1.0, -0.1],
        [1.35, 0.0, 0.0], [0.65, 0.0, 0.25], [1.0, 0.0, 0.35],
    ])
    b_foot, b_n, b_phi, b_th = cp._project_torus_closest_point_batch(
        pts, rm, r0, amp, m, n, ctr
    )
    rep = cp.validate_closest_points(
        pts, b_foot, dom, normals=b_n,
        parametric_uv=np.column_stack([b_phi, b_th]) / (2.0 * np.pi),
        raise_on_failure=True,
    )
    assert rep.valid
    assert rep.max_surface_residual < 1e-12
    assert rep.max_orthogonality_residual < 1e-11
    for i in (0, 1, 5, 12, 31):
        s_foot, s_n, s_phi, s_th = cp._project_torus_closest_point_batch(
            pts[i : i + 1], rm, r0, amp, m, n, ctr
        )
        np.testing.assert_allclose(b_foot[i], s_foot[0], atol=1e-13, rtol=1e-13)
        np.testing.assert_allclose(b_n[i], s_n[0], atol=1e-13, rtol=1e-13)
        assert abs(float(np.sin(0.5 * (float(b_phi[i]) - float(s_phi[0]))))) < 1e-12
        assert abs(float(np.sin(0.5 * (float(b_th[i]) - float(s_th[0]))))) < 1e-12


def test_local_fit_alias_r_cache_parity() -> None:
    """Verify ``CutCellFitRecord.compute_eta`` lazy ``_alias_r_cache`` gives
    machine-precision parity between cold and cached repeat evaluations.
    """
    ball = clf.make_benchmark_body("offset_ball")
    ext = clf.LocalCutCellExtension(ball, n_per_axis=6, piece_gauss_order=3)
    src = clf.make_benchmark_source("modulated_wave", wavenumber=3.0)
    f_flat = ext.sample_source_nodes(src.rhs).reshape(-1)
    checked = 0
    for fit in ext.fits:
        if fit is None or fit.degree < 8 or len(fit.piece.points) == 0:
            continue
        c_f, d_f, _, _, _, rms = fit.solve_source(f_flat)
        eta_cold = fit.compute_eta(c_f, d_f, rms)
        assert getattr(fit, "_alias_r_cache", None) is not None
        eta_warm = fit.compute_eta(c_f, d_f, rms)
        assert abs(eta_cold - eta_warm) <= 1e-15 * max(abs(eta_cold), 1.0)
        checked += 1
        if checked >= 5:
            break
    assert checked >= 5
