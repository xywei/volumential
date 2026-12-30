# SPDX-License-Identifier: MIT
"""Regression tests for periodic seam angle wrapping and oversampled cut-cell
source fitting (Fryklund and Greengard, 2023).
"""

from __future__ import annotations

import ast
import math
from pathlib import Path

import numpy as np
import pytest

from volumential.fmm import cutcell_local_fit as clf
from volumential.fmm.cutcell_local_fit import surface_bie
from volumential.fmm.cutcell_local_fit.basis import (
    _DEG_NB,
    _DEG_OFFS,
    _eval_poly_on_leaf_nodes,
    _interp_leaf_nodes_to_points,
)
from volumential.fmm.cutcell_local_fit.local_fit import (
    CutPieceGeometry,
    _fit_single_cut_leaf,
)
from volumential.fmm.cutcell_local_fit.surface_bie import (
    _eval_double_layer_interior,
    _solve_surface_double_layer_bie,
)
from volumential.mesh._uniform_boxes import BOX_NODES as _BOX_NODES


# ---------------------------------------------------------------------------
# 1. Surface chart periodicity metadata & canonicalization (zero kind branching)
# ---------------------------------------------------------------------------


def test_surface_bie_has_no_surface_kind_branching() -> None:
    """Ensure ``surface_bie.py`` uses surface canonicalization, not ``.kind``."""
    src_path = Path(surface_bie.__file__).resolve()
    tree = ast.parse(src_path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "kind":
            raise AssertionError(
                f"surface_bie.py must not inspect .kind (line {node.lineno})"
            )


def test_canonicalize_params_and_clip_params_to_box() -> None:
    """Verify chart periodicity metadata, canonical wrapping, star recharting,
    and periodic box-relative clamping.
    """
    two_pi = 2.0 * math.pi
    torus = clf.make_benchmark_body("rotated_torus")
    ball = clf.make_benchmark_body("offset_ball")

    assert torus.param_periods == (two_pi, two_pi)
    assert ball.param_periods == (None, None)

    u_raw = np.array([-0.0424, -1.0e-17, 0.0, two_pi + 0.03, 1.25], dtype=np.float64)
    v_raw = np.array([0.0715, -0.0143, two_pi, -0.004, 3.307], dtype=np.float64)
    u_can, v_can = torus.canonicalize_params(u_raw, v_raw)
    assert np.all((u_can >= 0.0) & (u_can < two_pi))
    assert np.all((v_can >= 0.0) & (v_can < two_pi))
    # Wrapping preserves exact surface positions
    ch0 = np.zeros(len(u_raw), dtype=np.int64)
    jet_raw = torus.eval_jet(ch0, u_raw, v_raw)
    jet_can = torus.eval_jet(ch0, u_can, v_can)
    np.testing.assert_allclose(jet_can[:, 0, :], jet_raw[:, 0, :], atol=1.0e-14)

    # Periodic box clamping preserves signed offset across u=0 / u=2*pi seam
    last_box = np.array([5.5, two_pi, 0.0, 0.8], dtype=np.float64)
    u_last, v_last = torus.clip_params_to_box(-0.0424, 0.0715, last_box)
    assert abs(u_last - (two_pi - 0.0424)) < 1.0e-14
    assert abs(v_last - 0.0715) < 1.0e-14

    # Exact seam value 0.0 on the last panel maps to the 2*pi right edge
    u_edge, _ = torus.clip_params_to_box(0.0, 0.2, last_box)
    assert abs(u_edge - two_pi) < 1.0e-14

    # Slightly above 2*pi on the first panel maps near 0.0 (not the right edge)
    first_box = np.array([0.0, 0.785, 0.0, 0.8], dtype=np.float64)
    u_first, _ = torus.clip_params_to_box(two_pi + 0.03, 0.2, first_box)
    assert abs(u_first - 0.03) < 1.0e-14

    # Star-shaped surfaces rechart parameters outside [-pi/4, pi/4]^2
    ch_s = np.array([0, 2], dtype=np.int64)
    u_s = np.array([0.25 * math.pi + 0.15, -0.25 * math.pi - 0.12], dtype=np.float64)
    v_s = np.array([0.1, -0.2], dtype=np.float64)
    rc_ch, rc_u, rc_v = ball.canonicalize_chart_params(ch_s, u_s, v_s)
    assert np.all(np.abs(rc_u) <= 0.25 * math.pi + 1.0e-14)
    assert np.all(np.abs(rc_v) <= 0.25 * math.pi + 1.0e-14)
    np.testing.assert_allclose(
        ball.eval_jet(rc_ch, rc_u, rc_v)[:, 0, :],
        ball.eval_jet(ch_s, u_s, v_s)[:, 0, :],
        atol=1.0e-14,
    )


# ---------------------------------------------------------------------------
# 2. Torus seam double-layer potential accuracy (regression guard)
# ---------------------------------------------------------------------------


def test_torus_seam_double_layer_interior_accuracy() -> None:
    """Verify interior double-layer evaluation near periodic torus seams."""
    torus = clf.make_benchmark_body("rotated_torus")
    mesh = torus.build_base_panels(0.5, order=8)
    # Smooth exterior harmonic pole (strictly outside the torus)
    pole = torus.center + np.array([0.0, 0.0, 1.5], dtype=np.float64)

    def u_harm(x: np.ndarray) -> np.ndarray:
        return 1.0 / np.linalg.norm(x - pole[None, :], axis=-1)

    b_surf = u_harm(mesh.nodes.reshape(-1, 3))
    mu, _iters = _solve_surface_double_layer_bie(mesh, b_surf, gmres_tol=1.0e-12)

    # Targets whose foot points sit right across the u = 0 / 2*pi and v = 0 / 2*pi
    # periodic seams at depths 0.001 h .. 0.12 h (h = 1/8)
    seam_uv = np.array(
        [
            [-0.042, 0.072],
            [-0.027, -0.004],
            [-0.036, 0.713],
            [-0.002, 4.742],
            [1.264, -0.014],
            [0.001, 2.0 * math.pi - 0.003],
        ],
        dtype=np.float64,
    )
    depths = np.array(
        [0.011, 0.015, 0.0002, 0.0002, 0.009, 0.0005], dtype=np.float64
    )
    jet = torus.eval_jet(
        np.zeros(len(seam_uv), dtype=np.int64), seam_uv[:, 0], seam_uv[:, 1]
    )
    nrms, _ = torus.eval_normals_and_area(jet)
    seam_targets = jet[:, 0, :] - depths[:, None] * nrms

    # Foot search returns canonical [0, 2*pi) parameters
    foot_res = torus.find_foot_points(
        seam_targets, sample_spacing=0.15 * float(np.min(mesh.side_lengths))
    )
    assert np.all((foot_res.params >= 0.0) & (foot_res.params < 2.0 * math.pi))

    val = _eval_double_layer_interior(mesh, mu, seam_targets)
    exact = u_harm(seam_targets)
    rel_err = float(np.max(np.abs(val - exact)) / np.max(np.abs(b_surf)))

    # Compare against non-seam interior targets at identical depths
    ref_uv = np.array(
        [
            [1.9, 1.1],
            [2.7, 2.4],
            [3.5, 0.9],
            [4.2, 4.1],
            [1.264, 1.8],
            [2.3, 3.7],
        ],
        dtype=np.float64,
    )
    jet_ref = torus.eval_jet(
        np.zeros(len(ref_uv), dtype=np.int64), ref_uv[:, 0], ref_uv[:, 1]
    )
    nrms_ref, _ = torus.eval_normals_and_area(jet_ref)
    ref_targets = jet_ref[:, 0, :] - depths[:, None] * nrms_ref
    val_ref = _eval_double_layer_interior(mesh, mu, ref_targets)
    ref_err = float(
        np.max(np.abs(val_ref - u_harm(ref_targets))) / np.max(np.abs(b_surf))
    )

    # Before the seam angle-wrapping fix, seam targets exceeded ~1e-4 (>1000x
    # worse than non-seam targets); after the fix, seam error matches non-seam.
    assert rel_err < 5.0e-7
    assert rel_err <= max(5.0 * ref_err, 1.0e-9)


# ---------------------------------------------------------------------------
# 3. Roberts R_3 sequence and oversampled candidate schedule
# ---------------------------------------------------------------------------


def test_roberts_r3_sequence_and_oversampled_schedule() -> None:
    """Verify Roberts R_3 quasi-random sequence properties and schedule ordering."""
    pts = clf.roberts_r3_sequence(2048)
    assert pts.shape == (2048, 3)
    assert np.all((pts >= 0.0) & (pts < 1.0))
    assert np.all(np.abs(pts.mean(axis=0) - 0.5) < 0.02)
    assert len(np.unique(pts, axis=0)) == 2048
    with pytest.raises(ValueError, match="positive"):
        clf.roberts_r3_sequence(0)

    base = clf.candidate_box_schedule()
    over = clf.candidate_box_schedule(oversampled=True)
    assert len(base) == 18
    assert len(over) == 26
    assert over[0] == ((1.25, 1.25, 1.25), 11)
    assert over[8:] == base


# ---------------------------------------------------------------------------
# 4. Oversampled cut-cell source fit (Fryklund & Greengard, 2023)
# ---------------------------------------------------------------------------


def test_oversampled_cutcell_fit_accuracy_storage_and_noise() -> None:
    """Verify Fryklund & Greengard (2023) oversampled fit on ``offset_ball``:
    degree-7 exactness, K-fitted storage correction, outside-cell plain
    polynomials, stored-sample ``M=896`` mode, and noise-adaptive degree lowering.
    """
    ball = clf.make_benchmark_body("offset_ball")
    ext_base = clf.LocalCutCellExtension(
        ball, n_per_axis=8, oversample_cut_cells=False, workers=2
    )
    ext_2048 = clf.LocalCutCellExtension(
        ball,
        n_per_axis=8,
        oversample_cut_cells=True,
        cut_cell_samples=2048,
        workers=2,
    )
    ext_896 = clf.LocalCutCellExtension(
        ball,
        n_per_axis=8,
        oversample_cut_cells=True,
        cut_cell_samples=896,
        workers=2,
    )

    # Every cut piece with positive volume meets the >= 1,024 point quadrature rule
    for piece in ext_2048.pieces:
        if piece.volume > 1.0e-12:
            assert len(piece.points) >= 1024

    # 1. Exact degree-7 polynomial reproduction on K to machine precision
    def poly7(x: np.ndarray) -> np.ndarray:
        return (
            x[:, 0] ** 7
            - 0.5 * (x[:, 1] ** 5) * (x[:, 2] ** 2)
            + 0.3 * (x[:, 0] ** 3) * (x[:, 1] ** 2) * (x[:, 2] ** 2)
            + 0.2 * (x[:, 2] ** 4)
            - 1.1 * x[:, 0]
            + 0.7
        )

    res_p7 = ext_2048.extend(poly7)
    max_p7_err = 0.0
    for k, piece in enumerate(ext_2048.pieces):
        if len(piece.points) == 0:
            continue
        vals = _interp_leaf_nodes_to_points(
            res_p7.density_filled[ext_2048.n_inner + k],
            piece.leaf_lower,
            piece.leaf_h,
            piece.points,
        )
        max_p7_err = max(
            max_p7_err, float(np.max(np.abs(vals - poly7(piece.points))))
        )
    assert max_p7_err < 1.0e-12

    # 2. Significant cut-cell source accuracy gain on modulated_wave (k h = 1.5)
    src = clf.make_benchmark_source("modulated_wave", wavenumber=6.0)
    res_base = ext_base.extend(src.rhs)
    res_2048 = ext_2048.extend(src.rhs)
    # Stored-sample array path for M = 896
    f_896 = src.rhs(ext_896.source_sample_coords)
    res_896 = ext_896.extend(f_896)
    with pytest.raises(ValueError, match="length"):
        ext_896.extend(np.zeros(10, dtype=np.float64))

    def _max_source_err_on_k(
        ext: clf.LocalCutCellExtension, res: clf.LocalExtensionResult
    ) -> float:
        worst = 0.0
        max_f = 0.0
        for k, piece in enumerate(ext.pieces):
            if len(piece.points) == 0:
                continue
            f_ex = src.rhs(piece.points)
            max_f = max(max_f, float(np.max(np.abs(f_ex))))
            f_st = _interp_leaf_nodes_to_points(
                res.density_filled[ext.n_inner + k],
                piece.leaf_lower,
                piece.leaf_h,
                piece.points,
            )
            worst = max(worst, float(np.max(np.abs(f_st - f_ex))))
        return worst / max(max_f, 1.0e-30)

    err_base = _max_source_err_on_k(ext_base, res_base)
    err_2048 = _max_source_err_on_k(ext_2048, res_2048)
    err_896 = _max_source_err_on_k(ext_896, res_896)
    assert err_2048 < err_base / 5.0
    assert err_896 < err_base / 5.0
    assert res_2048.diagnostics.n_corrected_leaves > 0
    assert res_2048.diagnostics.max_sprime_used <= 10.0 + 1.0e-9

    # 3. Outside cells receive the plain donor polynomial (no nodal correction)
    f_flat_2048 = ext_2048.sample_source_samples(src.rhs)
    checked_outside = False
    for out_idx, donor_k_raw in enumerate(ext_2048.outside_donors):
        donor_k = int(donor_k_raw)
        j = int(res_2048.chosen_lender[donor_k])
        fj = ext_2048.fits[j]
        if fj is None or not fj.corrected:
            continue
        _, d_j, _, _, _, _ = fj.solve_source(f_flat_2048)
        c_trunc = fj.truncated_coefficients(
            d_j, int(res_2048.chosen_degree[donor_k])
        )
        row_out = ext_2048.n_inner + ext_2048.n_cut + out_idx
        plain_out = _eval_poly_on_leaf_nodes(
            c_trunc,
            fj.degree,
            fj.box_lower,
            fj.box_upper,
            ext_2048.filled_lo[row_out],
            ext_2048.h,
        )
        np.testing.assert_allclose(
            res_2048.density_filled[row_out], plain_out, rtol=1.0e-13, atol=1.0e-13
        )
        checked_outside = True
        break
    assert checked_outside

    # 4. Compact phi_interp_degree_r matches dense phi_interp_weighted
    corr_fit = next(f for f in ext_2048.fits if f is not None and f.corrected)
    c_f, d_f, _, _, _, rms_f = corr_fit.solve_source(f_flat_2048)
    ip_dense = corr_fit.phi_interp_weighted
    for ell in range(corr_fit.degree + 1):
        s0, s1 = int(_DEG_OFFS[ell]), int(_DEG_NB[ell])
        n_comp = float(
            np.linalg.norm(corr_fit.phi_interp_degree_r[ell] @ d_f[s0:s1])
        )
        n_dens = float(np.linalg.norm(ip_dense[:, s0:s1] @ d_f[s0:s1]))
        assert abs(n_comp - n_dens) <= 1.0e-12 * max(n_dens, 1.0)
    assert math.isfinite(corr_fit.compute_eta(c_f, d_f, rms_f))

    # 5. Noise-adaptive degree lowering remains active
    res_noisy = ext_2048.extend(src.rhs, noise_eps=3.0e-5, noise_seed=79)
    assert float(np.mean(res_noisy.chosen_degree)) < float(
        np.mean(res_2048.chosen_degree)
    )


# ---------------------------------------------------------------------------
# 5. Thin-gap connected-sample isolation (0.1 h gap)
# ---------------------------------------------------------------------------


def test_connected_sample_filter_isolates_thin_gap() -> None:
    """Verify ``filter_connected_samples`` excludes disconnected samples across a
    ``0.1 h`` gap carrying opposite-sign source data.
    """
    h = 1.0 / 8.0
    normal = np.array([1.0, 0.0, 2.0], dtype=np.float64) / math.sqrt(5.0)
    plane_a = 1.25 * h
    gap = 0.1 * h

    def inside_fn(x: np.ndarray) -> np.ndarray:
        d = x @ normal - plane_a
        return np.minimum(d, gap - d) < 0.0

    # Cut cell [0, h]^3 cut by the first plane n.x = 1.25 h
    lo = np.zeros(3, dtype=np.float64)
    # Build a >= 1024-point quadrature rule on K = [0, h]^3 & {n.x < plane_a}
    g1, w1 = np.polynomial.legendre.leggauss(8)
    g = np.concatenate([(g1 + 1.0) / 4.0, (g1 + 3.0) / 4.0])
    w = np.concatenate([w1, w1]) / 4.0
    p_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    # Cut along z (axis 2 has largest |normal| = 2/sqrt(5))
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
    extent[:, 0] = np.maximum(0.0, extent[:, 0])
    extent[:, 1] = np.minimum(h, extent[:, 1])
    reaches = np.stack(
        [extent[:, 0] <= 1.0e-11 * h, extent[:, 1] >= h * (1.0 - 1.0e-11)], axis=1
    )
    w_k = math.sqrt((3.0 * vol / (4.0 * math.pi)) ** (1.0 / 3.0) / (4.0 * math.pi))
    piece = CutPieceGeometry(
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

    # Generate R_3 / Gauss samples in the 3-layer neighborhood around [0, h]^3
    r3 = clf.roberts_r3_sequence(2048)
    samples_list: list[np.ndarray] = []
    t_chk = np.linspace(0.0, 1.0, 9)
    gx, gy, gz = np.meshgrid(t_chk, t_chk, t_chk, indexing="ij")
    chk_unit = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    for ix in range(-2, 3):
        for iy in range(-2, 3):
            for iz in range(-2, 3):
                c_lo = h * np.array([ix, iy, iz], dtype=np.float64)
                s_in = inside_fn(c_lo[None, :] + h * chk_unit)
                if s_in.all():
                    samples_list.append(c_lo[None, :] + h * _BOX_NODES)
                elif s_in.any():
                    cand = c_lo[None, :] + h * r3
                    samples_list.append(cand[inside_fn(cand)])
    all_x = np.concatenate(samples_list, axis=0)

    src = clf.make_benchmark_source("modulated_wave", wavenumber=1.5 / h)

    def f_split(x: np.ndarray) -> np.ndarray:
        return np.where(x @ normal < plane_a + 0.5 * gap, src.rhs(x), -src.rhs(x))

    f_all = f_split(all_x)
    max_f = float(np.max(np.abs(src.rhs(all_x))))
    out_nodes = (
        lo[None, :] + h * _BOX_NODES[~inside_fn(lo[None, :] + h * _BOX_NODES)]
    )

    def _run_fit(connect: bool) -> float:
        def _query(
            b_lo: np.ndarray, b_hi: np.ndarray
        ) -> tuple[np.ndarray, np.ndarray]:
            idx = np.flatnonzero(
                np.all((all_x >= b_lo[None, :]) & (all_x <= b_hi[None, :]), axis=1)
            )
            if connect and len(idx) > 0:
                keep, _ = clf.filter_connected_samples(all_x[idx], piece, inside_fn)
                idx = idx[keep]
            return idx, all_x[idx]

        rec = _fit_single_cut_leaf(
            0, piece, _query, out_nodes, 1.0, oversampled=True
        )
        assert rec is not None
        c_full, *_ = rec.solve_source(f_all)
        stored = rec.eval_stored_leaf_nodes(c_full, apply_correction=True)
        pred = _interp_leaf_nodes_to_points(stored, lo, h, piece.points)
        return float(np.max(np.abs(pred - src.rhs(piece.points)))) / max_f

    err_connected = _run_fit(connect=True)
    err_unconnected = _run_fit(connect=False)
    assert err_connected < 1.0e-7
    assert err_unconnected > 5.0e-2
