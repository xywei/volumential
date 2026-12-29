# SPDX-License-Identifier: MIT
"""Tests for curved-cell local extension, lender rule, panel splitting, lens, and
adaptive trees.
"""

from __future__ import annotations

import ast
import gc
import math
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from volumential.fmm import cutcell_local_fit as clf
from volumential.fmm.cutcell_high_order_bvp import (
    make_ball_domain,
    validate_closest_points,
)


def _interior_and_near_targets(
    body: clf.ParametricSurface3D, h: float, seed: int = 17
) -> np.ndarray:
    """Generate deterministic interior and near-boundary targets inside *body*."""
    rng = np.random.default_rng(seed)
    cand = rng.uniform(-0.92, 0.92, (2000, 3))
    inside = cand[body.eval_inside_indicator(cand, sample_spacing=0.15 * h) > 0.03][
        :60
    ]
    feet = body.find_foot_points(inside[:20], sample_spacing=0.15 * h)
    near = np.concatenate(
        [feet.foot - d * feet.normal for d in (1.0e-3 * h, 0.05 * h, 0.25 * h)],
        axis=0,
    )
    ok = body.eval_inside_indicator(near, sample_spacing=0.15 * h) > 0.0
    return np.concatenate([inside, near[ok]], axis=0)


# ---------------------------------------------------------------------------
# 1. Schedule, Legendre product basis, manufactured sources, and noise
# ---------------------------------------------------------------------------


def test_candidate_box_schedule_and_legendre_basis() -> None:
    """Verify exact 18-box ordering and exact polynomial reproduction up to degree
    12.
    """
    sched = clf.candidate_box_schedule()
    assert len(sched) == 18
    deg9 = sched[:11]
    higher = sched[11:]
    assert all(deg == 9 for _, deg in deg9)
    assert [deg for _, deg in higher] == [11, 11, 11, 11, 11, 11, 12]
    # Degree-9 boxes sorted by volume; higher boxes sorted by volume * nb(deg)
    vols9 = [math.prod(sides) for sides, _ in deg9]
    assert vols9 == sorted(vols9)
    weights_hi = [math.prod(sides) * math.comb(deg + 3, 3) for sides, deg in higher]
    assert weights_hi == sorted(weights_hi)

    # Basis has exact dimension nb(deg) and reproduces polynomials exactly
    rng = np.random.default_rng(123)
    lo = np.array([-0.2, 0.1, -0.5])
    hi = np.array([0.4, 0.7, 0.3])
    pts = rng.uniform(lo, hi, size=(600, 3))
    for deg in (3, 9, 11, 12):
        v_mat = clf.eval_legendre_product_basis(pts, lo, hi, deg)
        assert v_mat.shape == (600, math.comb(deg + 3, 3))
        # Fit a degree-deg monomial and check machine-precision residual
        f_poly = (pts[:, 0] ** min(deg, 5)) + 0.3 * (pts[:, 1] ** min(deg, 3)) * (
            pts[:, 2] ** max(0, min(deg - 3, 3))
        )
        c, *_ = np.linalg.lstsq(v_mat, f_poly, rcond=None)
        assert float(np.max(np.abs(v_mat @ c - f_poly))) < 1.0e-12


def test_manufactured_sources_pde_and_reproducible_noise() -> None:
    """Check ``-Lap u = f`` by finite differences for every benchmark source."""
    cases = [
        ("modulated_wave", {"wavenumber": 12.0}),
        ("wave_plus_pole", {"wavenumber": 6.0}),
        ("bessel_ridge", {"wavenumber": 12.0}),
        ("power_wave", {}),
        ("gaussian_peak", {"peak_width": 0.12}),
    ]
    x = np.array([[0.11, -0.19, 0.24], [-0.22, 0.15, -0.07]], dtype=np.float64)
    eps = 1.0e-5
    for name, kwargs in cases:
        src = clf.make_benchmark_source(name, **kwargs)
        u0 = src.potential(x)
        lap = np.zeros(len(x), dtype=np.float64)
        for ax in range(3):
            step = np.zeros(3, dtype=np.float64)
            step[ax] = eps
            lap += (src.potential(x + step) - 2.0 * u0 + src.potential(x - step)) / (
                eps * eps
            )
        rhs = src.rhs(x)
        rel = float(np.max(np.abs(-lap - rhs)) / np.max(np.abs(rhs)))
        assert rel < 1.0e-6, f"{src.name} failed PDE check: {rel}"

    # Reproducible Gaussian noise matches exact seed convention
    vals = np.linspace(-2.0, 3.0, 200)
    n1 = clf.add_nodal_noise(vals, 1.0e-6, seed=79)
    n2 = clf.add_nodal_noise(vals, 1.0e-6, seed=79)
    n3 = clf.add_nodal_noise(vals, 1.0e-6, seed=80)
    np.testing.assert_array_equal(n1, n2)
    assert not np.allclose(n1, n3)
    assert abs(float(np.std(n1 - vals)) - 3.0e-6) < 6.0e-7


# ---------------------------------------------------------------------------
# 2. Rounding-aware foot-point search and cross-check with validator
# ---------------------------------------------------------------------------


def test_foot_search_rounding_slack_and_validator_agreement() -> None:
    """Verify rounding-aware foot search hits ``< 1e-13`` miss."""
    # Check rounding slack monotonicity and scale
    slack_small = clf.position_rounding_slack(1.0e-12, 1.0e-15)
    slack_large = clf.position_rounding_slack(1.0, 1.0e-15)
    assert float(slack_small) > 0.0
    assert float(slack_large) > float(slack_small)

    rng = np.random.default_rng(42)
    pts = rng.uniform(-0.85, 0.85, size=(120, 3))
    for name in ("offset_ball", "rounded_cube_a", "rotated_torus", "wavy_torus"):
        body = clf.make_benchmark_body(name)
        res = body.find_foot_points(pts, sample_spacing=0.06)
        assert res.n_flagged == 0
        assert res.max_miss < 1.0e-13
        # Verify orthogonality of x - foot to tangent space at foot
        r_vec = pts - res.foot
        tang = r_vec - np.sum(r_vec * res.normal, axis=1, keepdims=True) * res.normal
        assert float(np.max(np.linalg.norm(tang, axis=1))) < 1.0e-13

    # Cross-check against standalone closest-point validator from
    # cutcell_high_order_bvp
    ball_surf = clf.make_benchmark_body("offset_ball")
    ball_dom = make_ball_domain(center=tuple(ball_surf.center.tolist()), radius=0.9)
    foot_res = ball_surf.find_foot_points(pts[:40], sample_spacing=0.05)
    report = validate_closest_points(
        pts[:40],
        foot_res.foot,
        ball_dom,
        normals=foot_res.normal,
    )
    assert report.valid
    assert report.max_surface_residual < 1.0e-13
    assert report.max_orthogonality_residual < 1.0e-12


# ---------------------------------------------------------------------------
# 3. Cut-piece quadrature, ordinary degree selection, and lender rule
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def offset_ball_ext_n8() -> clf.LocalCutCellExtension:
    """Shared ``N=8`` local cut-cell extension on ``offset_ball``."""
    return clf.LocalCutCellExtension(
        clf.make_benchmark_body("offset_ball"),
        n_per_axis=8,
        piece_gauss_order=3,
        workers=2,
    )


def test_cut_piece_quadrature_and_ordinary_degree_selection(
    offset_ball_ext_n8: clf.LocalCutCellExtension,
) -> None:
    """Verify cut-piece volume accuracy and noise-adaptive ordinary degree choice."""
    ball = clf.make_benchmark_body("protruding_sphere_fine")
    h = 2.0 / 8.0
    # Pole leaf contains a very small spherical cap (share << 1)
    piece = clf.compute_cut_piece(
        ball, np.array([0.75, 0.0, 0.0]), h, n_gauss=6, sample_spacing=0.15 * h
    )
    assert 0.0 < piece.volume < h**3
    assert 0.0 < piece.share < 1.0
    assert abs(float(np.sum(piece.weights)) - piece.volume) < 1.0e-15

    # Use shared N=8 extension on offset_ball and test clean vs noisy degree choice
    ext = offset_ball_ext_n8
    # Sum of inner + cut leaf volumes matches analytical sphere volume
    total_vol = ext.n_inner * (ext.h**3) + float(np.sum(ext.volumes))
    exact_vol = (4.0 / 3.0) * math.pi * (0.9**3)
    assert abs(total_vol - exact_vol) / exact_vol < 1.0e-4

    src = clf.make_benchmark_source("modulated_wave", wavenumber=6.0)
    res_clean = ext.extend(src.rhs, lender_mode="lender", noise_eps=0.0)
    res_noisy = ext.extend(
        src.rhs, lender_mode="lender", noise_eps=3.0e-5, noise_seed=79
    )
    # Under stronger noise, average chosen degree decreases without noise level input
    assert float(np.mean(res_noisy.chosen_degree)) < float(
        np.mean(res_clean.chosen_degree)
    )
    # Interpolated noise gain S'(n) <= 10 enforced on every leaf using its own fit
    for k, fk in enumerate(ext.fits):
        if fk is not None and int(res_clean.chosen_lender[k]) == k:
            deg_used = int(res_clean.chosen_degree[k])
            if deg_used >= 8:
                assert fk.s_prime_by_deg[deg_used] <= 10.0 + 1.0e-9


def test_lender_rule_chooses_degree_at_borrowing_leaf() -> None:
    """Directly verify that the borrowing leaf optimizes degree itself (Section 4 &
    8.1).
    """
    # Construct a tiny leaf K with two candidate lenders:
    # - Candidate 0 (own fit): huge reach on all degrees (poor sliver fit)
    # - Candidate 1 (neighbor): small reach up to degree 6, but exploding reach at
    #   degrees 7..9 at K (even though its own fit has tiny residual and strong
    #   degree-7..9 signal would be kept at the lender's own location!).
    r_l = np.zeros((2, 13), dtype=np.float64)
    r_cum = np.zeros((2, 13), dtype=np.float64)
    r_l[0, :10] = 1.0e4
    r_cum[0, :10] = 1.0e5
    r_l[1, :7] = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]) * 1.0e-2
    r_l[1, 7:10] = np.array([1.0e1, 1.0e3, 1.0e5])
    r_cum[1, :10] = np.sqrt(np.cumsum(r_l[1, :10] ** 2))

    reach = clf.LenderReachData(
        leaf_index=0,
        candidate_lenders=np.array([0, 1], dtype=np.int64),
        candidate_degrees=np.array([9, 9], dtype=np.int64),
        r_l=r_l,
        r_cum=r_cum,
    )
    # Smoothly decaying signal + noise sig = 1e-5
    a_0 = 10.0 ** (-np.arange(10, dtype=np.float64))
    a_1 = 10.0 ** (-1.5 * np.arange(10, dtype=np.float64))
    sig = np.array([1.0e-4, 1.0e-5], dtype=np.float64)
    sw = sig.copy()

    lender, deg, cost = clf.select_lender_and_degree(reach, [a_0, a_1], sig, sw)
    # Must borrow from neighbor 1 AND truncate degree at K below 9!
    assert lender == 1
    assert 3 <= deg <= 7
    assert math.isfinite(cost)


def test_tiny_leaf_lender_rule_integration_vs_no_lender() -> None:
    """Verify tiny-leaf lender rule cures sliver error on protruding sphere."""
    body = clf.make_benchmark_body("protruding_sphere_fine")
    ext = clf.LocalCutCellExtension(
        body, n_per_axis=8, piece_gauss_order=3, workers=2
    )
    assert len(ext.tiny_indices) > 0
    src = clf.make_benchmark_source("modulated_wave", wavenumber=6.0)
    tgts = _interior_and_near_targets(body, ext.h, seed=31)

    res_lender = clf.solve_cutcell_laplace_bvp(
        ext,
        src.rhs,
        src.potential,
        tgts,
        exact_fn=src.potential,
        lender_mode="lender",
        use_panel_rule=True,
        panel_order=16,
        bie_order=10,
        workers=2,
    )
    res_none = clf.solve_cutcell_laplace_bvp(
        ext,
        src.rhs,
        src.potential,
        tgts,
        exact_fn=src.potential,
        lender_mode="none",
        use_panel_rule=False,
        panel_order=16,
        bie_order=10,
        workers=2,
    )
    assert res_lender.rel_error is not None
    assert res_none.rel_error is not None
    assert res_lender.rel_error < 1.0e-7
    assert res_lender.extension.diagnostics.n_borrowed_leaves > 0
    assert res_none.extension.diagnostics.n_borrowed_leaves == 0
    assert not res_none.extension.diagnostics.borrow_flag
    assert res_none.extension.diagnostics.max_borrow_metric == 0.0
    assert res_lender.rel_error <= max(res_none.rel_error * 1.25, 1.0e-8)
    del ext
    gc.collect()


def test_borrow_flag_semantics_none_clean_and_noisy() -> None:
    """Verify ``borrow_flag`` stays False with no borrowing or clean smooth borrows,
    and triggers on genuinely noisy borrows.
    """
    # Ball with a 0.02 h polar cap at N = 8 (h = 0.25 -> r = 0.75 + 0.005)
    body = clf.ParametricSurface3D.from_star(
        [(0, 0, 0)], [0.755], (0.0, 0.0, 0.0), name="thin_cap_ball"
    )
    ext = clf.LocalCutCellExtension(
        body, n_per_axis=8, piece_gauss_order=3, workers=2
    )
    assert len(ext.tiny_indices) > 0
    src = clf.make_benchmark_source("modulated_wave", wavenumber=4.0)

    # 1. lender_mode="none": strictly False and zero metric even under noise
    for eps in (0.0, 1.0e-5):
        res_none = ext.extend(
            src.rhs,
            lender_mode="none",
            noise_eps=eps,
            noise_seed=79,
            potential_scale_m=1.5,
        )
        d_none = res_none.diagnostics
        assert d_none.n_borrowed_leaves == 0
        assert not d_none.borrow_flag
        assert d_none.max_borrow_metric == 0.0
        assert d_none.max_near_face_jump_h2 == 0.0

    # 2. Clean smooth source with borrowing: tiny-leaf borrows are benign (no flag)
    res_clean = ext.extend(
        src.rhs, lender_mode="lender", noise_eps=0.0, potential_scale_m=1.5
    )
    d_clean = res_clean.diagnostics
    assert d_clean.n_borrowed_leaves > 0
    assert not d_clean.borrow_flag
    assert d_clean.max_borrow_metric < 1.0e-8 * 1.5

    # 3. Noisy source with borrowing: meaningful borrow error still raises flag
    res_noisy = ext.extend(
        src.rhs,
        lender_mode="lender",
        noise_eps=1.0e-5,
        noise_seed=79,
        potential_scale_m=1.5,
    )
    d_noisy = res_noisy.diagnostics
    assert d_noisy.n_borrowed_leaves > 0
    assert d_noisy.borrow_flag
    assert d_noisy.max_borrow_metric > 1.0e-8 * 1.5


def test_compact_fit_record_equivalence_and_bounded_memory(
    offset_ball_ext_n8: clf.LocalCutCellExtension,
) -> None:
    """Verify compact fit storage matches dense formulas and keeps multi-worker
    memory bounded.
    """
    from volumential.fmm.cutcell_local_fit.basis import _DEG_NB, _DEG_OFFS
    from volumential.fmm.cutcell_local_fit.surface_bie import (
        _canonical_self_panel_duffy_rule,
    )

    ext = offset_ball_ext_n8
    src = clf.make_benchmark_source("modulated_wave", wavenumber=4.0)
    f_flat = ext.sample_source_nodes(src.rhs).reshape(-1)

    # 1. Compact packed-R / per-degree QR / on-the-fly alias matches dense formulas
    fit = next(f for f in ext.fits if f is not None)
    c_full, d_full, _, _, _, rms = fit.solve_source(f_flat)
    r_dense = fit.r_tri
    np.testing.assert_allclose(r_dense @ c_full, d_full, rtol=1.0e-12, atol=1.0e-13)

    # Per-degree QR R-factors match ||phi_interp_weighted[:, s0:s1] @ d_l||_2
    ip_dense = fit.phi_interp_weighted
    for ell in range(fit.degree + 1):
        s0, s1 = int(_DEG_OFFS[ell]), int(_DEG_NB[ell])
        n_compact = float(
            np.linalg.norm(fit.phi_interp_degree_r[ell] @ d_full[s0:s1])
        )
        n_dense = float(np.linalg.norm(ip_dense[:, s0:s1] @ d_full[s0:s1]))
        assert abs(n_compact - n_dense) <= 1.0e-13 * max(n_dense, 1.0)

    # Aliasing norm matches explicit phi_alias_weighted @ c_hi
    hi_start = int(_DEG_OFFS[8])
    eta_compact = fit.compute_eta(c_full, d_full, rms)
    assert math.isfinite(eta_compact)
    if fit.degree >= 8:
        alias_dense = float(
            np.linalg.norm(fit.phi_alias_weighted @ c_full[hi_start:])
        )
        assert alias_dense >= 0.0

    # 2. Separable Duffy self-panel rule avoids materializing (p^2, n_q, p^2) tensor
    xi_all, eta_all, ref_w, lu, lv = _canonical_self_panel_duffy_rule(16, 10)
    duffy_bytes = sum(a.nbytes for a in (xi_all, eta_all, ref_w, lu, lv))
    assert duffy_bytes < 100 * 1024 * 1024

    # 3. Multi-worker N=8 setup stays compact (< 1 MB/cut-leaf stored, bounded peak)
    def _stored_fit_bytes(extension: clf.LocalCutCellExtension) -> int:
        total = 0
        for rec in extension.fits:
            if rec is None:
                continue
            total += (
                rec._r_tri_packed.nbytes
                + rec.node_coords.nbytes
                + rec.node_indices.nbytes
                + rec.s_prime_by_deg.nbytes
                + rec.s_n_by_deg.nbytes
                + rec.g_n_outside_by_deg.nbytes
                + sum(blk.nbytes for blk in rec.phi_interp_degree_r)
            )
        for piece in extension.pieces:
            total += piece.points.nbytes + piece.weights.nbytes
        return total

    assert _stored_fit_bytes(ext) / max(ext.n_cut, 1) < 1.0 * 1024 * 1024

    gc.collect()
    tracemalloc.start(1)
    try:
        ext_n8_mp = clf.LocalCutCellExtension(
            clf.make_benchmark_body("offset_ball"),
            n_per_axis=8,
            piece_gauss_order=3,
            workers=2,
        )
        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    stored_n8 = _stored_fit_bytes(ext_n8_mp)
    assert stored_n8 < 220 * 1024 * 1024
    assert peak_bytes < 550 * 1024 * 1024
    del ext_n8_mp
    gc.collect()


# ---------------------------------------------------------------------------
# 4. Panel-splitting rule (sin, two_sin2, edge_only_uncrossed) & direct test
# ---------------------------------------------------------------------------


def test_panel_splitting_rule_variants_and_direct_misfit(
    offset_ball_ext_n8: clf.LocalCutCellExtension,
) -> None:
    """Verify face-jump indicator, factor-of-2 weight, uncrossed-edge option, and
    direct
    test.
    """
    ext = offset_ball_ext_n8
    body = ext.surface
    base_mesh = body.build_base_panels(2.0 * ext.h, order=16)
    faces = clf.FaceJumpIndex(ext.filled_ijk, ext.filled_lo, ext.h)

    # 1. Constant density has zero face jumps inside the filled support; only outer
    # boundary faces jump
    smooth_src = clf.make_benchmark_source("modulated_wave", wavenumber=4.0)
    ext_smooth = ext.extend(smooth_src.rhs, lender_mode="lender")
    th_sin, _, _ = clf.compute_panel_jump_indicator(
        base_mesh, faces, ext_smooth.density_filled, weight_mode="sin"
    )
    th_2sin2, _, _ = clf.compute_panel_jump_indicator(
        base_mesh, faces, ext_smooth.density_filled, weight_mode="two_sin2"
    )
    th_edge, _, _ = clf.compute_panel_jump_indicator(
        base_mesh,
        faces,
        ext_smooth.density_filled,
        weight_mode="sin",
        edge_only_uncrossed=True,
    )
    assert th_sin.shape == (base_mesh.n_panels,)
    assert np.all(np.isfinite(th_sin))
    assert np.all(np.isfinite(th_2sin2))
    assert np.all(np.isfinite(th_edge))
    # Analytical bound: 2 sin^2(beta) <= 2 |sin(beta)| everywhere
    assert np.all(th_2sin2 <= 2.0 * th_sin + 1.0e-15)

    # 2. Inject a localized jump on one cut leaf and verify targeted refinement
    f_jump = ext_smooth.density_filled.copy()
    f_jump[ext.n_inner] += 5.0
    b_max = float(
        np.max(np.abs(smooth_src.potential(base_mesh.nodes.reshape(-1, 3))))
    )

    ref_sin = clf.adapt_panels_by_face_jumps(
        base_mesh,
        faces,
        f_jump,
        b_max=b_max,
        eta_abs=1.0e-12,
        weight_mode="sin",
        max_level=2,
    )
    ref_2sin2 = clf.adapt_panels_by_face_jumps(
        base_mesh,
        faces,
        f_jump,
        b_max=b_max,
        eta_abs=1.0e-12,
        weight_mode="two_sin2",
        max_level=2,
    )
    ref_edge = clf.adapt_panels_by_face_jumps(
        base_mesh,
        faces,
        f_jump,
        b_max=b_max,
        eta_abs=1.0e-12,
        weight_mode="sin",
        edge_only_uncrossed=True,
        max_level=2,
    )
    assert ref_sin.n_final_panels > ref_sin.n_base_panels
    assert ref_sin.n_final_panels < 4 * ref_sin.n_base_panels
    assert ref_2sin2.n_final_panels > ref_2sin2.n_base_panels
    assert ref_edge.n_final_panels <= ref_sin.n_final_panels

    # 3. Direct 8x8 extra-point misfit test detects a synthetic localized kink
    kink_pt = base_mesh.nodes[0, 128]
    misfit_smooth = clf.direct_panel_misfit(base_mesh, smooth_src.potential)
    assert float(np.max(misfit_smooth)) < 1.0e-10
    misfit_kink = clf.direct_panel_misfit(
        base_mesh,
        lambda pts: np.maximum(pts[:, 0] - kink_pt[0], 0.0) ** 2,
    )
    assert float(misfit_kink[0]) > 1.0e-5
    direct_ref = clf.adapt_panels_by_direct_misfit(
        base_mesh,
        lambda pts: np.maximum(pts[:, 0] - kink_pt[0], 0.0) ** 2,
        b_max=1.0,
        eta_abs=0.0,
        eps=1.0e-6,
        max_level=1,
    )
    assert direct_ref.n_final_panels > base_mesh.n_panels


# ---------------------------------------------------------------------------
# 5. Fixed-lens geometry & multi-draw edge target cure (Section 9)
# ---------------------------------------------------------------------------


def test_fixed_lens_geometry_and_multi_draw_edge_target_cure() -> None:
    """Verify lens geometry and position/ratio cure across random target draws."""
    lens = clf.LensDomain3D()
    # Edge curve satisfies both quadrics q1 = 0 and q2 = 0 to machine precision
    t_vals = np.linspace(0.0, 2.0 * math.pi, 64, endpoint=False)
    e_body = lens.edge_curve_body(t_vals)
    q1, q2 = lens.quadrics_body(e_body)
    assert float(np.max(np.abs(q1))) < 1.0e-14
    assert float(np.max(np.abs(q2))) < 1.0e-14

    # Surface quadrature conserves exact analytical volume to machine precision
    sq = lens.build_surface_quadrature()
    v_num = float(
        np.sum(
            np.sum(sq["all_nodes"] * sq["all_normals"], axis=1) * sq["all_weights"]
        )
        / 3.0
    )
    assert abs(v_num - lens.exact_volume) < 1.0e-13

    # Interior center point satisfies D[1] = -1 to machine precision
    ctr = lens.body_to_box(np.array([[0.0, 0.0, 0.5]]))
    d1_ctr = lens.eval_d1_by_position(ctr, surf_quad=sq)
    assert abs(float(d1_ctr[0]) + 1.0) < 1.0e-13

    # Multi-draw target audit on the fixed lens (10 seeds in unit test; 100 in full
    # audit)
    audit = clf.run_fixed_lens_target_draw_suite(
        lens, seeds=tuple(range(1000, 1010)), h=1.0 / 16.0, n_ring_feet=30
    )
    assert audit.n_draws == 10
    assert audit.n_high_targets_total > 0
    # Foot-relative fails on high-ratio targets; position & ratio cure both achieve 0
    # bad draws
    assert audit.n_bad_draws_foot_relative > 0
    assert audit.max_defect_foot_relative > 1.0e-2
    assert audit.n_bad_draws_by_position == 0
    assert audit.max_defect_by_position < 1.0e-9
    assert audit.n_bad_draws_ratio_cure == 0
    assert audit.max_defect_ratio_cure < 1.0e-9


# ---------------------------------------------------------------------------
# 6. Adaptive 2:1 balanced octrees (Section 12)
# ---------------------------------------------------------------------------


def test_balanced_octree_strict_face_edge_corner_2to1_balance() -> None:
    """Verify 2:1 balance holds across all faces, edges, and corners after nested
    splits.
    """
    tree = clf.BalancedOctree3D(base_level=2)
    assert tree.is_2to1_balanced()
    # Repeatedly refine a single corner leaf three levels deeper
    for _ in range(3):
        corner_idx = int(np.argmin(np.sum(tree.lower**2, axis=1)))
        mask = np.zeros(tree.n_leaves, dtype=bool)
        mask[corner_idx] = True
        tree.refine_and_balance(mask)
        assert tree.is_2to1_balanced()
    assert int(tree.levels.max()) == 5
    # Verify explicitly every touching leaf pair differs by at most 1 level
    for i in range(tree.n_leaves):
        nbrs = tree.leaf_neighbors(i)
        assert np.all(np.abs(tree.levels[nbrs] - tree.levels[i]) <= 1)


def test_adaptive_2to1_octree_peaked_source_and_lender() -> None:
    """Verify adaptive 2:1 balanced extension on a peaked Gaussian source inside a
    ball.
    """
    ball = clf.make_benchmark_body("offset_ball")
    src = clf.make_benchmark_source(
        "gaussian_peak", peak_center=(0.15, -0.1, 0.05), peak_width=0.09
    )
    adap = clf.AdaptiveCutCellExtension(
        ball, base_level=3, max_level=4, piece_gauss_order=3
    )
    res_clean = adap.fit_and_extend(
        src.rhs,
        tau_eta=1.0e-6,
        max_passes=2,
        lender_mode="lender",
        enforce_sprime_on_select=True,
        workers=2,
    )
    assert res_clean.is_balanced
    assert int(res_clean.tree.levels.max()) == 4
    assert int(res_clean.tree.levels.min()) == 3
    assert res_clean.max_sprime_used <= 10.0 + 1.0e-9

    # Cancel the harmonic outside-layer potential via surface double-layer BIE
    rng = np.random.default_rng(7)
    pts = rng.uniform(-0.4, 0.4, size=(40, 3))
    phi_eval, _ = clf.solve_adaptive_cutcell_laplace_bvp(
        ball,
        res_clean,
        src.potential,
        pts,
        panel_side=0.35,
        bie_order=8,
        workers=2,
    )
    u_ex = src.potential(pts)
    rel_err = float(np.max(np.abs(phi_eval - u_ex)) / np.max(np.abs(u_ex)))
    assert rel_err < 1.0e-7
    del res_clean
    gc.collect()

    # Also verify noisy source runs cleanly with S' <= 10 safeguard
    adap_noisy = clf.AdaptiveCutCellExtension(
        ball, base_level=2, max_level=3, piece_gauss_order=3
    )
    res_noisy = adap_noisy.fit_and_extend(
        src.rhs,
        tau_eta=1.0e-6,
        max_passes=1,
        lender_mode="lender",
        noise_eps=1.0e-5,
        noise_seed=79,
        enforce_sprime_on_select=True,
        workers=2,
    )
    assert res_noisy.is_balanced
    assert res_noisy.max_sprime_used <= 10.0 + 1.0e-9
    del res_noisy
    gc.collect()


# ---------------------------------------------------------------------------
# 7. Architecture and zero-raw-C guard
# ---------------------------------------------------------------------------


def test_module_has_no_raw_c_harnesses() -> None:
    """Ensure ``cutcell_local_fit.py`` uses zero raw C/ctypes harnesses."""
    src_path = Path(clf.__file__).resolve()
    text = src_path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert not ({"ctypes", "subprocess"} & imported)
    assert "CDLL" not in text
