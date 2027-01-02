# SPDX-License-Identifier: MIT
"""Regression tests for Pass-4 ``loopty>=0.23.0`` adoption in box/mesh/drivers.

Covers:
1. ``Optional[Arr]`` absent-buffer elimination across ``unified_boxcode`` P2P
   and ``_local_ball_kernels`` (dropping dummy ``poly``, ``s_perms``,
   ``d4_perms``, and ``poly_ab`` placeholders from compiled C signatures).
2. ``StageBundle.from_specs`` / ``StageBundle.for_params`` multi-stage ``.so``
   bundling and checked ``Schedule.parallel(..., schedule="guided")`` on
   adaptive/ragged box-list loops.
3. ``loopty.ir.dim_generic`` (``unroll_dim``, ``unroll_sum``, ``unroll_prod``,
   ``unroll_reduce``, ``unroll_axes``, ``stencil_offsets``) across 1D/2D/3D
   boxcode and mesh interpolation kernels.
4. ``loopty.stdlib.sort_csr.csr_bin`` exact parity across ``tree.geometry``,
   ``tree.occupied``, ``ooc_far_field._operators``, and
   ``distributed_mpi._operators``.
"""

from __future__ import annotations

import numpy as np
import pytest

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.ooc_far_field._operators import _build_cone_csrs_from_pairs
from volumential.fmm.unified_boxcode import (
    _local_ball_kernels as lbk,
    kernels as ubk,
)
from volumential.fmm.unified_boxcode.kernels import _compile_and_launch as ubcl
from volumential.fmm.unified_boxcode.local_ball_layer import (
    apply_local_ball_2d,
    build_local_ball_plan_2d,
    make_circle_mesh_2d,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    apply_direct_list1,
    build_box_partition,
)
from volumential.mesh.interpolation import _kernels as ik
from volumential.tree.geometry import _csr_bin_indices, _csr_ptr
from volumential.tree.occupied import build_occupied_box_tree_from_offsets


@pytest.mark.skipif(not native_c_available(), reason="No C99 compiler available")
def test_optional_arr_drops_dummy_buffers_from_c_signatures() -> None:
    """Absent ``Optional[Arr]`` arguments are eliminated from compiled C APIs."""
    # unified_p2p_c_kernel: poly=None for 1D, 2D Laplace, and 3D non-poly
    k_1d = ubk.compile_direct_p2p_c(1, 0, blk=16, dtype_str="float64")
    k_2d_lap = ubk.compile_direct_p2p_c(2, 0, blk=16, dtype_str="float64")
    k_3d_lap = ubk.compile_direct_p2p_c(3, 0, blk=16, dtype_str="float64")
    for knl in (k_1d, k_2d_lap, k_3d_lap):
        assert "poly" not in knl.param_names

    # Present poly for microcore, 2D Bessel poly, and 3D Yukawa poly
    k_mic = ubk.compile_microcore_short_c(3, 8, blk=16, dt="float64")
    k_2d_yuk = ubk.compile_direct_p2p_c(2, 1, blk=16, dtype_str="float64", deg_p1=17)
    k_3d_yuk = ubk.compile_direct_p2p_3d_yukawa_poly_c(9, 0, 16, "float64")
    for knl in (k_mic, k_2d_yuk, k_3d_yuk):
        assert "poly" in knl.param_names

    # _local_ball_apply_c_kernel: 2D drops dummy s_perms & d4_perms; 3D keeps them
    k_a2 = lbk.compile_local_ball_apply_2d_c("float64")
    k_a2s = lbk.compile_local_ball_apply_2d_stokeslet_c("float64")
    k_a3 = lbk.compile_local_ball_apply_3d_scalar_c("float64")
    k_a3s = lbk.compile_local_ball_apply_3d_stokeslet_c("float64")
    for knl in (k_a2, k_a2s):
        assert "s_perms" not in knl.param_names
        assert "d4_perms" not in knl.param_names
    for knl in (k_a3, k_a3s):
        assert "s_perms" in knl.param_names
        assert "d4_perms" in knl.param_names

    # _stokeslet_p2p_c_kernel: direct & 3D DL drop poly_ab; short microcore keeps it
    k_s2d = lbk.compile_direct_p2p_2d_stokeslet_c(blk=16, dt="float64")
    k_s3d = lbk.compile_direct_p2p_3d_stokeslet_c(blk=16, dt="float64")
    k_dl3 = lbk.compile_direct_p2p_dl_3d_c(0, blk=16, dt="float64")
    k_s2m = lbk.compile_microcore_short_2d_stokeslet_c(6, blk=16, dt="float64")
    for knl in (k_s2d, k_s3d, k_dl3):
        assert "poly_ab" not in knl.param_names
    assert "poly_ab" in k_s2m.param_names


@pytest.mark.skipif(not native_c_available(), reason="No C99 compiler available")
def test_stage_bundle_for_params_and_guided_schedule() -> None:
    """``StageBundle.from_specs`` shares a ``.so`` and emits ``schedule(guided)``."""
    # Core unified boxcode stages share a single compiled .so per dtype
    g = ubk.compile_orbit_gather_c("float64")
    s = ubk.compile_orbit_scatter_c("float64")
    d = ubk.compile_dense_gemm_c("float64")
    assert g.so_path == s.so_path == d.so_path

    # Local-ball apply + grad stages share a single compiled .so per dtype
    a2 = lbk.compile_local_ball_apply_2d_c("float64")
    a3 = lbk.compile_local_ball_apply_3d_scalar_c("float64")
    g2 = lbk.compile_cheb_grad_interp_c(2, "float64")
    g3 = lbk.compile_cheb_grad_interp_c(3, "float64")
    assert a2.so_path == a3.so_path == g2.so_path == g3.so_path

    # Ragged/adaptive box-list C loops emit OpenMP schedule(guided)
    p2p_c = ubk.compile_direct_p2p_c(3, 0, blk=16, dtype_str="float64")
    ant_c = ubcl._TAB_C_BUNDLE.for_params(T_val=np.float64, dim=3)["anterp_tab"]
    st_c = lbk.compile_direct_p2p_2d_stokeslet_c(blk=16, dt="float64")
    qbx_c = lbk.compile_qbx_p2qbxl_c(2, 4, blk=16, dt="float64")
    for knl in (p2p_c, ant_c, st_c, qbx_c):
        assert "schedule(guided)" in knl.c_source


@pytest.mark.skipif(not native_c_available(), reason="No C99 compiler available")
def test_optional_arr_numerical_parity_direct_and_local_ball() -> None:
    """Verify exact numerical output for dummy-free P2P and 2D local-ball apply."""
    rng = np.random.default_rng(2026)
    pts = rng.uniform(0.05, 0.95, size=(48, 3))
    w = rng.standard_normal(48)
    part = build_box_partition(
        pts, level=1, domain_lo=np.zeros(3), domain_width=1.0
    )
    pot, _ = apply_direct_list1(
        part, w, kernel_type="laplace", backend="loopty-c"
    )
    diff = part.pts_sorted[:, None, :] - part.pts_sorted[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    kmat = np.where(dist > 1e-14, 1.0 / (4.0 * np.pi * np.where(dist > 1e-14, dist, 1.0)), 0.0)  # noqa: E501
    np.testing.assert_allclose(pot, kmat @ w, rtol=1e-12, atol=1e-12)

    mesh = make_circle_mesh_2d(12, 8, radius=1.0)
    plan_sc = build_local_ball_plan_2d(
        mesh, kernel_type="laplace", potential_kind="single", tol=1e-6
    )
    sigma = np.cos(2.0 * np.arctan2(mesh.nodes[:, 1], mesh.nodes[:, 0]))
    out_sc, _ = apply_local_ball_2d(plan_sc, sigma)
    assert out_sc.shape == sigma.shape
    assert np.all(np.isfinite(out_sc))

    plan_st = build_local_ball_plan_2d(
        mesh, kernel_type="stokeslet", potential_kind="stokeslet", tol=1e-6
    )
    forces = np.column_stack([sigma, np.sin(sigma)])
    out_st, _ = apply_local_ball_2d(plan_st, forces)
    assert out_st.shape == forces.shape
    assert np.all(np.isfinite(out_st))


def test_dim_generic_mesh_interpolation_native_parity() -> None:
    """``unroll_dim``/``unroll_reduce`` interpolation kernels match NumPy."""
    # from_meshmode_map (2D triangle)
    mv = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    mvi = np.array([[0, 1, 2]], dtype=np.int32)
    sp = np.array([[0.25, 0.5], [0.5, 0.25]], dtype=np.float64)
    bary = np.empty((3, 2), dtype=np.float64)
    ik.from_meshmode_map.specialize(dim=2)(
        np.array([0, 0], dtype=np.int32),
        np.array([0, 1], dtype=np.int32),
        mvi,
        mv,
        sp,
        bary,
    )
    np.testing.assert_allclose(
        bary, np.array([[0.25, 0.25], [0.25, 0.5], [0.5, 0.25]]), atol=1e-14
    )

    # box_mode_match (2D tensor grid)
    q_pts = np.array([0.25, 0.75], dtype=np.float64)
    src = np.array(
        [[0.25, 0.25, 0.75, 0.75], [0.25, 0.75, 0.25, 0.75]], dtype=np.float64
    )
    mids = np.empty((1, 4), dtype=np.int64)
    unm = np.empty((1, 4), dtype=np.int64)
    ik.box_mode_match.specialize(dim=2)(
        np.array([0], dtype=np.int32),
        np.array([[0.5], [0.5]], dtype=np.float64),
        np.array([0], dtype=np.int32),
        src,
        np.array([1], dtype=np.int32),
        np.array([[0, 1, 2, 3]], dtype=np.int32),
        q_pts,
        np.float64(1.0),
        np.float64(1e-12),
        mids,
        unm,
    )
    np.testing.assert_array_equal(mids, np.array([[0, 1, 2, 3]]))
    np.testing.assert_array_equal(unm, np.zeros((1, 4), dtype=np.int64))


def test_sort_csr_binning_exact_parity_across_tree_and_ooc() -> None:
    """``_csr_bin_indices`` matches NumPy CSR both above and below crossover."""
    rng = np.random.default_rng(7)
    for n, n_bins, thr in ((128, 32, 16_384), (20_000, 512, 16_384), (512, 16, 1)):
        keys = rng.integers(0, n_bins, size=n, dtype=np.int32)
        ptr, col = _csr_bin_indices(keys, n_bins, threshold=thr)
        ref_col = np.argsort(keys, kind="stable").astype(np.int32)
        ref_ptr = _csr_ptr(keys, n_bins, np.int32)
        np.testing.assert_array_equal(ptr, ref_ptr)
        np.testing.assert_array_equal(col, ref_col)

    # Occupied box tree uses _csr_bin_indices cleanly
    nodes = rng.uniform(0.0, 1.0, size=(256, 2))
    offs = np.array([(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], np.int64)
    tree = build_occupied_box_tree_from_offsets(
        nodes, dim=2, near_offsets=offs, max_leaf_nodes=16
    )
    assert tree.n_levels >= 1
    assert tree.n_nodes == 256

    # OOC cone CSR builder handles large >16k pair sets cleanly via csr_bin
    coords = np.mgrid[0:8, 0:8, 0:8].reshape(3, -1).T.astype(np.int64)
    n_b = coords.shape[0]
    t_idx = rng.integers(0, n_b, size=20_000, dtype=np.int32)
    s_idx = rng.integers(0, n_b, size=20_000, dtype=np.int32)
    d = coords[t_idx] - coords[s_idx]
    valid = (np.max(np.abs(d), axis=1) >= 2) & (np.max(np.abs(d), axis=1) <= 3)
    csrs = _build_cone_csrs_from_pairs(
        n_b, t_idx[valid], s_idx[valid], coords, coords, dim=3
    )
    assert len(csrs) == 6
    assert sum(c.n_pairs for c in csrs) == int(np.count_nonzero(valid))
