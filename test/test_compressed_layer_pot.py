# SPDX-License-Identifier: MIT
"""Unit and accuracy tests for compressed intrinsic-chart 3D layer potentials."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from volumential.fmm.compressed_layer_pot import (
    CompressedLayerConfig,
    CompressedLayerPotentialOperator,
    LayerKernelSpec,
    benchmark_compressed_layer_case,
    build_shared_patch_skeletons,
    eval_layer_kernel,
    greens_boundary_data_3d,
    make_ellipsoid_patch_surface,
    make_sphere_patch_surface,
    make_wavy_torus_patch_surface,
)


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    return float(
        np.linalg.norm(actual - ref) / max(float(np.linalg.norm(ref)), 1e-30)
    )


@pytest.mark.parametrize(
    ("family", "layer_kind", "param"),
    [
        ("laplace", "single", 0.0),
        ("laplace", "double", 0.0),
        ("yukawa", "single", 3.5),
        ("yukawa", "double", 3.5),
        ("helmholtz", "single", 3.5),
        ("helmholtz", "double", 3.5),
        ("stokeslet", "stokeslet", 0.0),
    ],
)
def test_windowed_kernel_splitting_exactness(
    family: str, layer_kind: str, param: float
) -> None:
    """Verify G_long + G_short == G_full, smooth r->0 limit, and decay."""
    spec = LayerKernelSpec(family=family, layer_kind=layer_kind, param=param)  # type: ignore[arg-type]
    sigma = 0.12

    rng = np.random.default_rng(12345)
    radii = np.geomspace(1e-3 * sigma, 10.0 * sigma, 64)
    dirs = rng.standard_normal((len(radii), 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    diff = radii[:, None] * dirs
    nrm = rng.standard_normal((len(radii), 3))
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)

    g_full = eval_layer_kernel(diff, nrm, spec, part="full")
    g_short = eval_layer_kernel(diff, nrm, spec, part="short", sigma=sigma)
    g_long = eval_layer_kernel(diff, nrm, spec, part="long", sigma=sigma)

    assert _rel_l2(g_short + g_long, g_full) < 1e-13

    if family == "helmholtz":
        assert not np.iscomplexobj(g_short)
        assert np.iscomplexobj(g_long)

    # Smoothness as r -> 0 (including r = 0)
    tiny_diff = np.array(
        [[0.0, 0.0, 0.0], [1e-7 * sigma, 0.0, 0.0], [1e-4 * sigma, 0.0, 0.0]],
        dtype=np.float64,
    )
    tiny_nrm = np.tile(np.array([1.0, 0.0, 0.0]), (3, 1))
    g_long_tiny = eval_layer_kernel(
        tiny_diff, tiny_nrm, spec, part="long", sigma=sigma
    )
    assert np.all(np.isfinite(g_long_tiny))

    # Super-exponential Gaussian decay outside support radius
    far_diff = np.array([[7.0 * sigma, 0.0, 0.0]], dtype=np.float64)
    far_nrm = np.array([[1.0, 0.0, 0.0]], dtype=np.float64)
    g_short_far = eval_layer_kernel(
        far_diff, far_nrm, spec, part="short", sigma=sigma
    )
    assert float(np.max(np.abs(g_short_far))) < 1e-16


def test_intrinsic_patch_surfaces_and_blind_geometry() -> None:
    """Verify blind patch-native normals, areas, volumes, and 1-ring symmetry."""
    sph = make_sphere_patch_surface(panels_per_face_side=2, quad_order=10)
    assert sph.n_panels == 48
    assert sph.n_nodes == 48 * 100
    nrm_len = np.linalg.norm(sph.normals, axis=-1)
    assert float(np.max(np.abs(nrm_len - 1.0))) < 1e-14
    area = float(np.sum(sph.panel_weights))
    assert abs(area - 4.0 * math.pi) / (4.0 * math.pi) < 1e-8

    # Symmetric touching 1-ring adjacency
    for i, nbrs in enumerate(sph.touching_neighbors):
        assert i not in nbrs
        assert 7 <= len(nbrs) <= 8
        for j in nbrs:
            assert i in sph.touching_neighbors[j]

    # Ellipsoid (1 : 1.5 : 2.5) volume via divergence theorem
    axes = (1.0, 1.5, 2.5)
    ell = make_ellipsoid_patch_surface(
        panels_per_face_side=2, quad_order=12, axes=axes
    )
    vol = (
        float(
            np.sum(
                np.sum(ell.nodes * ell.normals, axis=-1)
                * ell.panel_weights.ravel()
            )
        )
        / 3.0
    )
    vol_exact = (4.0 / 3.0) * math.pi * axes[0] * axes[1] * axes[2]
    assert abs(vol - vol_exact) / vol_exact < 1e-9

    # Blind wavy torus (non-trivial curvature, outward normals, symmetric 1-ring)
    tor = make_wavy_torus_patch_surface(
        n_u=12, n_v=10, quad_order=8, wave_amp=0.06, wave_m=3, wave_n=2
    )
    assert tor.n_panels == 120
    for i, nbrs in enumerate(tor.touching_neighbors):
        assert len(nbrs) >= 8
        for j in nbrs:
            assert i in tor.touching_neighbors[j]


def test_greens_identity_and_interior_exterior_harmonic_sphere() -> None:
    """Verify D[1]=-1/2 and interior/exterior harmonic solutions on a sphere."""
    sph = make_sphere_patch_surface(panels_per_face_side=2, quad_order=12)
    spec_sl = LayerKernelSpec("laplace", "single")
    spec_dl = LayerKernelSpec("laplace", "double")
    op_sl = CompressedLayerPotentialOperator(
        sph, CompressedLayerConfig(kernel=spec_sl, tol=1e-9)
    )
    op_dl = CompressedLayerPotentialOperator(
        sph, CompressedLayerConfig(kernel=spec_dl, tol=1e-9)
    )

    # 1. Green's identity: D[1] = -1/2
    d_ones = op_dl.evaluate(np.ones(sph.n_nodes, dtype=np.float64))
    assert _rel_l2(d_ones, np.full(sph.n_nodes, -0.5)) < 2e-9

    # 2. Interior harmonic solution (source outside sphere): S[du/dn] - D[u] = u/2
    x_ext = np.array([1.9, -1.4, 1.6], dtype=np.float64)
    u_in, dudn_in = greens_boundary_data_3d(
        sph.nodes, sph.normals, spec_sl, x_ext
    )
    lhs_in = op_sl.evaluate(dudn_in) - op_dl.evaluate(u_in)
    assert _rel_l2(lhs_in, 0.5 * u_in) < 2e-9

    # 3. Exterior harmonic solution (source inside sphere): S[du/dn] - D[u] = -u/2
    x_int = np.array([0.22, -0.18, 0.15], dtype=np.float64)
    u_ex, dudn_ex = greens_boundary_data_3d(
        sph.nodes, sph.normals, spec_sl, x_int
    )
    lhs_ex = op_sl.evaluate(dudn_ex) - op_dl.evaluate(u_ex)
    assert _rel_l2(lhs_ex, -0.5 * u_ex) < 2e-9

    # 4. Close off-surface evaluation at 1e-3 h, 1e-2 h, 1e-1 h (corner & interior)
    h_m = sph.mean_panel_h
    targets = np.stack(
        [
            sph.panel_nodes[0, ab] - frac * h_m * sph.panel_normals[0, ab]
            for ab in (0, sph.n_b // 2)
            for frac in (1e-3, 1e-2, 1e-1)
        ],
        axis=0,
    )
    u_ref, _ = greens_boundary_data_3d(
        targets, np.zeros_like(targets), spec_sl, x_ext
    )
    u_num = op_sl.evaluate_off_surface(
        targets, dudn_in
    ) - op_dl.evaluate_off_surface(targets, u_in)
    assert _rel_l2(u_num, u_ref) < 2e-9


def test_ellipsoid_and_blind_wavy_torus_accuracy() -> None:
    """Verify accuracy on ellipsoid (1:1.5:2.5) and blind wavy torus."""
    # Ellipsoid (1 : 1.5 : 2.5)
    ell = make_ellipsoid_patch_surface(
        panels_per_face_side=2, quad_order=10, axes=(1.0, 1.5, 2.5)
    )
    res_ell = benchmark_compressed_layer_case(
        ell, kernel_family="laplace", tol=1e-7, test_off_surface=True
    )
    assert res_ell.greens_identity_err < 1e-5
    assert res_ell.pde_solution_err < 1e-5
    assert res_ell.off_surface_max_err is not None
    assert res_ell.off_surface_max_err < 1e-5
    assert res_ell.storage_compression_vs_dense >= 3.0
    assert res_ell.apply_flop_reduction_vs_dense >= 2.0

    # High-curvature blind wavy torus (on-surface + close off-surface 1e-3h..1e-1h)
    tor = make_wavy_torus_patch_surface(
        n_u=8, n_v=6, quad_order=10, wave_amp=0.06, wave_m=3, wave_n=2
    )
    res_tor = benchmark_compressed_layer_case(
        tor, kernel_family="laplace", tol=1e-8, test_off_surface=True
    )
    assert res_tor.greens_identity_err < 2e-6
    assert res_tor.pde_solution_err < 2e-6
    assert res_tor.off_surface_max_err is not None
    assert res_tor.off_surface_max_err < 2e-6
    assert res_tor.storage_compression_vs_dense >= 3.0
    assert res_tor.apply_flop_reduction_vs_dense >= 2.0


def test_compression_ratios_rank_and_zero_accuracy_loss() -> None:
    """Verify r << q^2, >=3x storage, >=2x FLOP reduction, and zero accuracy loss."""
    rng = np.random.default_rng(2026)

    for q in (8, 10):
        sph = make_sphere_patch_surface(panels_per_face_side=2, quad_order=q)
        spec_dl = LayerKernelSpec("laplace", "double")
        tol = 1e-9

        op_comp = CompressedLayerPotentialOperator(
            sph,
            CompressedLayerConfig(
                kernel=spec_dl,
                tol=tol,
                windowed_dmk=True,
            ),
        )
        cm = op_comp.cost_metrics
        assert cm.mean_rank < 0.35 * (q * q)
        assert cm.storage_compression_ratio >= 3.0
        assert cm.nbr_storage_compression_ratio >= 4.0
        assert cm.apply_flop_reduction >= 2.0

        # Compare compressed apply_near against exact uncompressed near blocks
        if q == 8:
            op_dense = CompressedLayerPotentialOperator(
                sph,
                CompressedLayerConfig(
                    kernel=spec_dl,
                    tol=tol,
                    windowed_dmk=True,
                    compress_blocks=False,
                ),
            )
            dens = rng.standard_normal(sph.n_nodes)
            y_comp = op_comp.apply_near(dens)
            y_ref = op_dense.apply_near(dens)
            # Operator-norm error relative to ||dens|| and relative L2 error
            op_err = float(
                np.linalg.norm(y_comp - y_ref) / np.linalg.norm(dens)
            )
            assert op_err < tol
            assert _rel_l2(y_comp, y_ref) < 10.0 * tol

    # Shared per-patch proxy-sphere skeletonization accuracy check
    ell = make_ellipsoid_patch_surface(
        panels_per_face_side=2, quad_order=10, axes=(1.0, 1.5, 2.5)
    )
    spec_dl = LayerKernelSpec("laplace", "double")
    sk = build_shared_patch_skeletons(
        ell, spec_dl, tol=1e-9, proxy_radius_factor=3.2
    )
    assert float(np.mean(sk.ranks_t)) < ell.n_b
    assert float(np.mean(sk.ranks_s)) < ell.n_b
    checked = 0
    for i in range(ell.n_panels):
        for j in range(ell.n_panels):
            c_dist = float(
                np.linalg.norm(ell.panel_centers[i] - ell.panel_centers[j])
            )
            r_lim = (
                3.2 * max(float(ell.panel_radii[i]), float(ell.panel_radii[j]))
                + float(ell.panel_radii[i])
                + float(ell.panel_radii[j])
            )
            if c_dist > r_lim:
                checked += 1
                diff = (
                    ell.panel_nodes[i][:, None, :]
                    - ell.panel_nodes[j][None, :, :]
                )
                m_ex = (
                    eval_layer_kernel(
                        diff,
                        ell.panel_normals[j][None, :, :],
                        spec_dl,
                        part="full",
                    )
                    * ell.panel_weights[j][None, :]
                )
                st = sk.skel_nodes_t[i]
                ss = sk.skel_nodes_s[j]
                diff_sk = (
                    ell.panel_nodes[i, st][:, None, :]
                    - ell.panel_nodes[j, ss][None, :, :]
                )
                m_core = eval_layer_kernel(
                    diff_sk,
                    ell.panel_normals[j, ss][None, :, :],
                    spec_dl,
                    part="full",
                )
                m_ap = sk.u_bases[i] @ m_core @ sk.v_bases[j].T
                assert _rel_l2(m_ap, m_ex) < 2e-8
                if checked >= 20:
                    break
        if checked >= 20:
            break
    assert checked >= 10


def test_general_pde_unified_operator() -> None:
    """Verify the exact same operator works on Laplace, Yukawa, Helmholtz, Stokes."""
    sph = make_sphere_patch_surface(panels_per_face_side=2, quad_order=10)
    h = sph.mean_panel_h
    tol = 1e-7

    # 1. Yukawa (kappa * h = 2)
    res_yuk = benchmark_compressed_layer_case(
        sph,
        kernel_family="yukawa",
        param=2.0 / h,
        tol=tol,
        test_off_surface=True,
    )
    assert res_yuk.pde_solution_err < 5e-7
    assert res_yuk.off_surface_max_err is not None
    assert res_yuk.off_surface_max_err < 5e-7
    assert res_yuk.storage_compression_vs_dense >= 3.0
    assert res_yuk.apply_flop_reduction_vs_dense >= 2.0

    # 2. Helmholtz (k * h = 2)
    res_hel = benchmark_compressed_layer_case(
        sph,
        kernel_family="helmholtz",
        param=2.0 / h,
        tol=tol,
        test_off_surface=True,
    )
    assert res_hel.pde_solution_err < 5e-7
    assert res_hel.off_surface_max_err is not None
    assert res_hel.off_surface_max_err < 5e-7
    assert res_hel.storage_compression_vs_dense >= 3.0
    assert res_hel.apply_flop_reduction_vs_dense >= 2.0

    # 3. 3D Stokeslet: S[n] = 0 and on unit sphere S[c] = (2/3) c
    spec_st = LayerKernelSpec("stokeslet", "stokeslet", 0.0)
    op_st = CompressedLayerPotentialOperator(
        sph, CompressedLayerConfig(kernel=spec_st, tol=tol)
    )
    u_n = op_st.evaluate(sph.normals)
    stokes_n_err = float(
        np.linalg.norm(u_n) / max(float(np.linalg.norm(sph.normals)), 1e-30)
    )
    assert stokes_n_err < 5e-7

    c_vec = np.tile(np.array([1.0, -0.5, 0.25]), (sph.n_nodes, 1))
    u_c = op_st.evaluate(c_vec)
    assert _rel_l2(u_c, (2.0 / 3.0) * c_vec) < 5e-7
    assert op_st.cost_metrics.storage_compression_ratio >= 3.0
    assert op_st.cost_metrics.apply_flop_reduction >= 2.0


def test_benchmark_harness_cost_ratios_and_json() -> None:
    """Verify counted FLOP/storage cost ratios beat Dense and DRQ targets."""
    sph = make_sphere_patch_surface(panels_per_face_side=2, quad_order=8)
    res = benchmark_compressed_layer_case(
        sph, kernel_family="laplace", tol=1e-7, n_gmres=20
    )
    assert res.r_it_vs_dense < 0.7
    assert res.r_stor_vs_dense < 1.0
    assert res.r_sol_vs_dense < 0.5
    assert res.r_it_vs_drq < 0.7
    assert res.r_stor_vs_drq < 1.0
    assert res.r_sol_vs_drq < 0.5

    payload = res.to_dict()
    encoded = json.dumps(payload)
    decoded = json.loads(encoded)
    assert decoded["geometry"] == sph.name
    assert decoded["R_sol_vs_drq"] == pytest.approx(res.r_sol_vs_drq)
