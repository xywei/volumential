# SPDX-License-Identifier: MIT
"""Regression and accuracy tests for Tier 1B + Tier 2 cutcell_local_fit speedups.

Covers:
1. Fast simple-connectivity bypass (and ``0.1 h`` thin-gap isolation).
2. Compact 12-direction icosahedral screening, Lanczos eigenvalue parity, lazy
   Cholesky, and compact ``compute_eta`` parity.
3. Order-adaptive ``tol`` parameter (``1e-6``, ``1e-9``, ``1e-11``) and backward
   compatibility when omitted.
4. Hybrid ``mode="normal_hybrid"`` normal-collar extension, tiny-leaf fallback,
   noise adaptation, outside-layer boundedness, and runtime off-node fallback.
5. Pickle-free geometry-only disk cache (``save_geometry`` / ``load_geometry``)
   with surface fingerprint validation and fast repeat-RHS reuse.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
from scipy import linalg as sla

from volumential.fmm import cutcell_local_fit as clf
from volumential.fmm.cutcell_local_fit._normal_hybrid import (
    compute_sample_normals,
    fast_inside_indicator,
)
from volumential.fmm.cutcell_local_fit.basis import (
    _TEST_DIRECTIONS_12,
    _interp_leaf_nodes_to_points,
)
from volumential.fmm.cutcell_local_fit.local_fit import (
    CutPieceGeometry,
    _certify_simple_connectivity,
    _sym_largest_eig,
)


def _max_source_err_on_k(
    ext: clf.LocalCutCellExtension,
    res: clf.LocalExtensionResult,
    rhs_fn,
) -> float:
    """Compute max relative interpolation error over all cut pieces ``K``."""
    worst = 0.0
    max_f = 0.0
    for k, piece in enumerate(ext.pieces):
        if len(piece.points) == 0:
            continue
        f_ex = rhs_fn(piece.points)
        max_f = max(max_f, float(np.max(np.abs(f_ex))))
        f_st = _interp_leaf_nodes_to_points(
            res.density_filled[ext.n_inner + k],
            piece.leaf_lower,
            piece.leaf_h,
            piece.points,
        )
        worst = max(worst, float(np.max(np.abs(f_st - f_ex))))
    return worst / max(max_f, 1.0e-30)


# ---------------------------------------------------------------------------
# 1. Icosahedral 12-direction screen, Lanczos eig, and order-adaptive schedule
# ---------------------------------------------------------------------------


def test_icosahedral_directions_lanczos_and_order_adaptive_params() -> None:
    """Verify 12-dir icosahedral geometry, Lanczos accuracy, and tol mapping."""
    assert _TEST_DIRECTIONS_12.shape == (12, 3)
    norms = np.linalg.norm(_TEST_DIRECTIONS_12, axis=1)
    np.testing.assert_allclose(norms, 1.0, atol=1.0e-14)
    assert np.all(_TEST_DIRECTIONS_12[:, 2] >= -1.0e-15)
    # Pairwise dots strictly below 0.92 (well-separated coverage)
    dots = np.abs(_TEST_DIRECTIONS_12 @ _TEST_DIRECTIONS_12.T)
    np.fill_diagonal(dots, 0.0)
    assert float(dots.max()) < 0.92

    # Lanczos largest eigenvalue matches LAPACK eigh on small and large SPD matrices
    rng = np.random.default_rng(42)
    for n in (24, 120, 364):
        a = rng.standard_normal((n + 40, n))
        g = a.T @ a
        ev_fast = _sym_largest_eig(g)
        ev_ref = float(
            sla.eigh(
                g,
                eigvals_only=True,
                subset_by_index=[n - 1, n - 1],
                check_finite=False,
            )[0]
        )
        assert abs(ev_fast - ev_ref) <= 1.0e-10 * ev_ref

    assert clf.select_order_adaptive_params(1.0e-6) == (7, 450, False)
    assert clf.select_order_adaptive_params(1.0e-9) == (9, 800, True)
    assert clf.select_order_adaptive_params(1.0e-11) == (11, 2048, True)
    with pytest.raises(ValueError, match="positive"):
        clf.select_order_adaptive_params(0.0)
    with pytest.raises(ValueError, match="positive"):
        clf.select_order_adaptive_params(-1.0e-6)

    sched7 = clf.candidate_box_schedule(oversampled=True, max_degree=7)
    assert sched7[0] == ((1.25, 1.25, 1.25), 7)
    assert all(deg <= 7 for _, deg in sched7)


# ---------------------------------------------------------------------------
# 2. Fast simple-connectivity bypass & 0.1 h thin-gap preservation
# ---------------------------------------------------------------------------


def test_simple_connectivity_bypass_and_thin_gap_isolation() -> None:
    """Verify O(1) simple-connectivity bypass matches full kNN on smooth cells
    while preserving 100% thin-gap isolation across a ``0.1 h`` gap.
    """
    ball = clf.make_benchmark_body("offset_ball")
    h = 2.0 / 8.0
    sp = 0.15 * h
    s_nrm = compute_sample_normals(ball, sp)

    # Smooth cut cell on offset_ball: bypass proves connectivity & matches full kNN
    piece = clf.compute_cut_piece(
        ball,
        np.array([0.5, 0.25, 0.0], dtype=np.float64),
        h,
        n_gauss=4,
        sample_spacing=sp,
        sample_normals=s_nrm,
    )
    box_lo = piece.leaf_lower - 0.25 * h
    box_hi = piece.leaf_lower + h
    r3 = clf.roberts_r3_sequence(400)
    cand = box_lo[None, :] + (box_hi - box_lo)[None, :] * r3
    in_fn = lambda x: ball.eval_inside_indicator(x, sample_spacing=sp) >= 0.0  # noqa: E731
    pts_in = cand[in_fn(cand)]

    assert _certify_simple_connectivity(piece, box_lo, box_hi, ball, s_nrm, in_fn)
    m_fast, split_fast = clf.filter_connected_samples(
        pts_in,
        piece,
        in_fn,
        surface=ball,
        sample_normals=s_nrm,
        box_bounds=(box_lo, box_hi),
        fast_bypass=True,
    )
    m_exact, split_exact = clf.filter_connected_samples(
        pts_in,
        piece,
        in_fn,
        fast_bypass=False,
    )
    assert not split_fast
    assert not split_exact
    np.testing.assert_array_equal(m_fast, m_exact)

    # Thin-gap (0.1 h) two-sheet test: 2-stage spanning-first kNN isolates gap 100%
    normal = np.array([1.0, 0.0, 2.0], dtype=np.float64) / math.sqrt(5.0)
    plane_a = 1.25 * h
    gap = 0.1 * h

    def gap_inside(x: np.ndarray) -> np.ndarray:
        d = x @ normal - plane_a
        return np.minimum(d, gap - d) < 0.0

    lo = np.zeros(3, dtype=np.float64)
    g1, w1 = np.polynomial.legendre.leggauss(6)
    g = np.concatenate([(g1 + 1.0) / 4.0, (g1 + 3.0) / 4.0])
    w = np.concatenate([w1, w1]) / 4.0
    p_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    for u, wu in zip(g, w, strict=True):
        for v, wv in zip(g, w, strict=True):
            z_end = min(h, (plane_a - normal[0] * h * u) / normal[2])
            if z_end <= 0.0:
                continue
            pts_seg = np.empty((len(g), 3), dtype=np.float64)
            pts_seg[:, 0] = h * u
            pts_seg[:, 1] = h * v
            pts_seg[:, 2] = z_end * g
            p_list.append(pts_seg)
            w_list.append(w * z_end * (h * wu) * (h * wv))
    q_pts = np.concatenate(p_list, axis=0)
    q_wts = np.concatenate(w_list, axis=0)
    vol = float(np.sum(q_wts))
    ctr = (q_wts @ q_pts) / vol
    foot = ctr + (plane_a - float(ctr @ normal)) * normal
    extent = np.stack([q_pts.min(axis=0), q_pts.max(axis=0)], axis=1)
    reaches = np.stack(
        [extent[:, 0] <= 1.0e-11 * h, extent[:, 1] >= h * (1.0 - 1.0e-11)], axis=1
    )
    w_k = math.sqrt((3.0 * vol / (4.0 * math.pi)) ** (1.0 / 3.0) / (4.0 * math.pi))
    gap_piece = CutPieceGeometry(
        leaf_lower=lo,
        leaf_h=h,
        extent=extent,
        reaches=reaches,
        points=q_pts,
        weights=q_wts,
        volume=vol,
        share=vol / (h**3),
        centroid=ctr,
        foot=foot,
        normal=normal,
        shape=np.zeros((3, 3), dtype=np.float64),
        w_k=w_k,
    )

    # Sample both sheets around [0, h]^3
    rng = np.random.default_rng(7)
    box_pts = rng.uniform(-0.25 * h, 1.75 * h, size=(1600, 3))
    box_pts = box_pts[gap_inside(box_pts)]
    keep_mask, _ = clf.filter_connected_samples(box_pts, gap_piece, gap_inside)
    # Every kept point must lie on sheet 1 (x.n < plane_a), zero on sheet 2!
    assert keep_mask.any()
    assert not keep_mask.all()
    assert np.all(box_pts[keep_mask] @ normal < plane_a + 1.0e-12)
    assert np.all(box_pts[~keep_mask] @ normal > plane_a + gap - 1.0e-12)


# ---------------------------------------------------------------------------
# 3. Order-adaptive tol mode & compact compute_eta parity
# ---------------------------------------------------------------------------


def test_order_adaptive_tol_modes_and_compact_eta_parity() -> None:
    """Verify ``tol=1e-6`` (deg 7, zero 512x512 correction) vs ``tol=1e-9``
    (deg 9) accuracy hierarchy and exact compact ``compute_eta`` parity.
    """
    ball = clf.make_benchmark_body("offset_ball")
    ext_1e6 = clf.LocalCutCellExtension(ball, n_per_axis=8, tol=1.0e-6, workers=2)
    ext_1e9 = clf.LocalCutCellExtension(ball, n_per_axis=8, tol=1.0e-9, workers=2)

    assert ext_1e6.max_degree == 7
    assert ext_1e6.cut_cell_samples == 450
    assert not ext_1e6.allow_nodal_correction
    assert all(f is None or not f.corrected for f in ext_1e6.fits)

    assert ext_1e9.max_degree == 9
    assert ext_1e9.cut_cell_samples == 800
    assert ext_1e9.allow_nodal_correction

    src = clf.make_benchmark_source("modulated_wave", wavenumber=1.5 / ext_1e6.h)
    res_1e6 = ext_1e6.extend(src.rhs)
    res_1e9 = ext_1e9.extend(src.rhs)

    assert res_1e6.diagnostics.n_corrected_leaves == 0
    err_1e6 = _max_source_err_on_k(ext_1e6, res_1e6, src.rhs)
    err_1e9 = _max_source_err_on_k(ext_1e9, res_1e9, src.rhs)
    assert err_1e6 < 2.0e-5
    assert err_1e9 < err_1e6 / 5.0
    assert err_1e9 < 1.0e-6

    # Verify compact phi_top_r / phi_sub_r compute_eta matches dense recomputation
    fit = next(f for f in ext_1e9.fits if f is not None and f.phi_top_r is not None)
    f_flat = ext_1e9.sample_source_samples(src.rhs)
    c_f, d_f, _, _, _, rms_f = fit.solve_source(f_flat)
    eta_fast = fit.compute_eta(c_f, d_f, rms_f)
    saved_top, saved_sub = fit.phi_top_r, fit.phi_sub_r
    fit.phi_top_r = None
    fit.phi_sub_r = None
    try:
        eta_dense = fit.compute_eta(c_f, d_f, rms_f)
    finally:
        fit.phi_top_r = saved_top
        fit.phi_sub_r = saved_sub
    assert abs(eta_fast - eta_dense) <= 1.0e-11 * max(eta_dense, 1.0e-30)


# ---------------------------------------------------------------------------
# 4. Tier 2 normal_hybrid mode (accuracy, tiny fallback, noise, off-node fallback)
# ---------------------------------------------------------------------------


def test_normal_hybrid_accuracy_fallbacks_noise_and_fourier() -> None:
    """Verify ``mode="normal_hybrid"`` on both star and Fourier bodies."""
    ball = clf.make_benchmark_body("offset_ball")
    ext_hyb = clf.LocalCutCellExtension(
        ball, n_per_axis=8, mode="normal_hybrid", workers=2
    )
    n_hyb = sum(1 for r in ext_hyb.normal_collars if r is not None)
    # Vast majority (>75%) of cut cells use the fast normal collar
    assert n_hyb > 0.75 * ext_hyb.n_cut
    # Every tiny leaf (share < lender_search_limit) must fall back to 3D fit
    for k in ext_hyb.tiny_indices:
        assert ext_hyb.normal_collars[int(k)] is None
        assert ext_hyb.fits[int(k)] is not None

    # 1. Exact degree-4 reproduction (< 1e-11) and degree-7 accuracy (< 1e-9).
    # Quadratic surface pullback maps degree 4 -> degree 8 <= p_tang - 1 = 9.
    def poly4(x: np.ndarray) -> np.ndarray:
        return (
            x[:, 0] ** 4
            - 0.4 * (x[:, 1] ** 2) * (x[:, 2] ** 2)
            + 0.3 * x[:, 0] * (x[:, 1] ** 2) * x[:, 2]
            - 0.7 * x[:, 2]
            + 0.5
        )

    res_p4 = ext_hyb.extend(poly4)
    assert res_p4.diagnostics.n_normal_hybrid_leaves == n_hyb
    assert _max_source_err_on_k(ext_hyb, res_p4, poly4) < 1.0e-11

    def poly7(x: np.ndarray) -> np.ndarray:
        return (
            x[:, 0] ** 7
            - 0.4 * (x[:, 1] ** 5) * (x[:, 2] ** 2)
            + 0.3 * (x[:, 0] ** 2) * (x[:, 1] ** 3) * (x[:, 2] ** 2)
            - 0.7 * x[:, 2]
            + 0.5
        )

    res_p7 = ext_hyb.extend(poly7)
    assert res_p7.diagnostics.n_normal_hybrid_leaves == n_hyb
    assert _max_source_err_on_k(ext_hyb, res_p7, poly7) < 1.0e-9

    # 2. High accuracy on modulated_wave (kh = 1.5) & bounded outside layer
    src = clf.make_benchmark_source("modulated_wave", wavenumber=1.5 / ext_hyb.h)
    res_w = ext_hyb.extend(src.rhs)
    err_w = _max_source_err_on_k(ext_hyb, res_w, src.rhs)
    assert err_w < 5.0e-8
    f_max_in = float(np.max(np.abs(res_w.density_filled[: ext_hyb.n_inner])))
    f_max_out = float(
        np.max(np.abs(res_w.density_filled[ext_hyb.n_inner + ext_hyb.n_cut :]))
    )
    assert f_max_out < 3.0 * f_max_in

    # 3. Noise adaptation lowers degree without blowing up outside layer
    res_noisy = ext_hyb.extend(src.rhs, noise_eps=3.0e-5, noise_seed=79)
    assert float(np.mean(res_noisy.chosen_degree)) < float(
        np.mean(res_w.chosen_degree)
    )
    assert np.all(np.isfinite(res_noisy.density_filled))

    # 4. Runtime off-node residual check automatically falls back on a sharp kink
    hyb_k = next(k for k, r in enumerate(ext_hyb.normal_collars) if r is not None)
    kink_x0 = float(ext_hyb.pieces[hyb_k].centroid[0])

    def kink_fn(x: np.ndarray) -> np.ndarray:
        return np.where(x[:, 0] > kink_x0, 1.0, -1.0)

    res_kink = ext_hyb.extend(kink_fn)
    assert res_kink.diagnostics.n_normal_hybrid_leaves < n_hyb
    assert ext_hyb.fits[hyb_k] is not None

    # 5. Fourier narrow-band indicator parity against exact eval_inside_indicator
    torus = clf.make_benchmark_body("rotated_torus")
    sp_t = 0.15 * (2.0 / 8.0)
    nrm_t = compute_sample_normals(torus, sp_t)
    rng = np.random.default_rng(19)
    probe = rng.uniform(-0.95, 0.95, size=(120, 3))
    d_fast = fast_inside_indicator(
        torus, probe, sample_spacing=sp_t, sample_normals=nrm_t
    )
    d_exact = torus.eval_inside_indicator(probe, sample_spacing=sp_t)
    np.testing.assert_array_equal(d_fast >= 0.0, d_exact >= 0.0)

    # 6. Validation errors
    with pytest.raises(ValueError, match="unsupported extension mode"):
        clf.LocalCutCellExtension(ball, n_per_axis=8, mode="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="callable"):
        ext_hyb.extend(np.zeros(10, dtype=np.float64))


# ---------------------------------------------------------------------------
# 5. Geometry-only disk cache (save_geometry / load_geometry)
# ---------------------------------------------------------------------------


def test_geometry_disk_cache_roundtrip_and_fingerprint_guard(
    tmp_path: Path,
) -> None:
    """Verify pickle-free geometry disk cache reproduces extend() identically
    and rejects mismatched surfaces.
    """
    ball = clf.make_benchmark_body("offset_ball")
    src1 = clf.make_benchmark_source("modulated_wave", wavenumber=6.0)
    src2 = clf.make_benchmark_source("bessel_ridge", wavenumber=6.0)

    for mode_name, kwargs in (
        ("tol_1e6", {"tol": 1.0e-6, "workers": 2}),
        ("normal_hybrid", {"mode": "normal_hybrid", "workers": 2}),
    ):
        ext = clf.LocalCutCellExtension(ball, n_per_axis=8, **kwargs)
        cache_path = ext.save_geometry(tmp_path / f"{mode_name}_geom.npz")
        assert cache_path.exists()

        reloaded = clf.LocalCutCellExtension.load_geometry(
            cache_path, ball, workers=2
        )
        for src in (src1, src2):
            r_orig = ext.extend(src.rhs)
            r_load = reloaded.extend(src.rhs)
            np.testing.assert_allclose(
                r_load.density_filled,
                r_orig.density_filled,
                rtol=1.0e-14,
                atol=1.0e-14,
            )
            np.testing.assert_array_equal(r_load.chosen_lender, r_orig.chosen_lender)
            np.testing.assert_array_equal(r_load.chosen_degree, r_orig.chosen_degree)

        # Fingerprint guard rejects a different surface geometry
        other = clf.make_benchmark_body("lobed_star")
        with pytest.raises(ValueError, match="does not match"):
            clf.LocalCutCellExtension.load_geometry(cache_path, other)
