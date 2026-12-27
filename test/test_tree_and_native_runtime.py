# SPDX-License-Identifier: MIT
"""Unit tests for shared Layer-0 native compiler runtime, Layer-1 tree, and kernels.

Covers:
- :mod:`volumential._runtime.native_compile` (compiler probing, ISA fingerprint,
  ``0o700`` private cache security checks, symlink rejection, SHA-256 atomic
  compilation, :class:`CachedNativeLibrary`, and ``ctypes`` pointer helpers),
- :mod:`volumential.tree` (point normalization, bounding cube, 2D/3D Morton
  codecs, multi-level box adjacency, canonical List-2 offsets & 6-cone tables,
  dimension-generic adaptive tree + Lists 1--4 partition completeness, pair-dict
  conversion, 6-cone CSR plans, and sparse occupied box trees),
- :mod:`volumential.kernels.special_functions` and
  :mod:`volumential.kernels.greens` (Schmidt harmonics & CSR differentiation,
  reduced/scaled spherical Bessel & Hankel recurrences, Chebyshev & Legendre
  shifts, analytical 2D/3D scalar/vector Green's functions, direct summation,
  and 3D Legendre addition theorems).
"""

from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path

import numpy as np
import pytest
from scipy.special import spherical_in, spherical_jn, spherical_kn, spherical_yn

from volumential._runtime.native_compile import (
    CachedNativeLibrary,
    as_f64_ptr,
    as_i32_ptr,
    as_i64_ptr,
    as_u8_ptr,
    compile_and_load_c99_library,
    cpu_isa_fingerprint,
    find_c99_compiler,
    is_trusted_cache_dir,
    is_trusted_shared_lib,
    private_native_cache_dir,
    probe_c99_compiler,
)
from volumential.kernels.greens import (
    direct_scalar_eval_numpy,
    eval_addition_theorem_layer_3d,
    eval_scalar_dl_grad_y,
    eval_scalar_radial_derivatives,
    eval_scalar_sl_greens,
    eval_vector_dl_greens_3d,
    eval_vector_dl_tensor_3d,
    eval_vector_sl_greens_3d,
)
from volumential.kernels.special_functions import (
    build_legendre_child_to_parent_shifts,
    cheb_diff_matrix,
    cheb_nodes_and_transform,
    eval_cheb_vander,
    eval_orthonormal_legendre_basis,
    eval_reduced_bessel_h_3d,
    eval_reduced_bessel_i_3d,
    eval_reduced_bessel_j_3d,
    eval_reduced_bessel_k_3d,
    eval_scaled_sph_bessel_j_scalar,
    eval_schmidt_pnm,
    eval_schmidt_solid_harmonics,
    eval_sph_hankel1_scalar,
    schmidt_diff_csr,
    schmidt_mode_parities,
    total_degree_multi_indices,
)
from volumential.tree import (
    adaptive_tree_to_pair_dict,
    boxes_adjacent,
    build_3d_cone_plans,
    build_adaptive_tree_numpy,
    build_occupied_box_tree_from_offsets,
    canonical_list2_cone_tables_3d,
    canonical_list2_offsets_2d,
    classify_list2_cone_3d,
    compute_bounding_cube,
    decode_morton_2d,
    decode_morton_3d,
    encode_lexicographic_grid_keys,
    encode_morton_2d,
    encode_morton_3d,
    normalize_points,
    offset_to_local_frame_3d,
)


# ---------------------------------------------------------------------------
# 1. Layer-0 Native Compiler Runtime Tests
# ---------------------------------------------------------------------------


def test_native_compile_pointer_helpers_and_fingerprint() -> None:
    """Verify ctypes pointer helpers and neutral ISA fingerprinting."""
    assert as_f64_ptr(None) is None
    assert as_i32_ptr(None) is None
    assert as_i64_ptr(None) is None
    assert as_u8_ptr(None) is None

    a64 = np.array([1.0, 2.0], dtype=np.float64)
    a32 = np.array([1, 2], dtype=np.int32)
    ai64 = np.array([1, 2], dtype=np.int64)
    au8 = np.array([0, 1], dtype=np.uint8)
    assert ctypes.cast(as_f64_ptr(a64), ctypes.c_void_p).value == a64.ctypes.data
    assert ctypes.cast(as_i32_ptr(a32), ctypes.c_void_p).value == a32.ctypes.data
    assert ctypes.cast(as_i64_ptr(ai64), ctypes.c_void_p).value == ai64.ctypes.data
    assert ctypes.cast(as_u8_ptr(au8), ctypes.c_void_p).value == au8.ctypes.data

    fp = cpu_isa_fingerprint()
    fp_all = cpu_isa_fingerprint(include_all_flags=True)
    assert "ptr" in fp and "|" in fp
    assert len(fp_all) >= len(fp)


def test_private_cache_dir_trust_and_symlink_rejection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify 0o700 permission enforcement and symlink refusal."""
    cache_root = tmp_path / "cache_root"
    cache_root.mkdir(mode=0o755)
    monkeypatch.setenv("VOLUMENTIAL_NATIVE_C_CACHE_DIR", str(cache_root))

    ns_dir = private_native_cache_dir("unit_test_ns")
    assert ns_dir == cache_root / "unit_test_ns"
    assert is_trusted_cache_dir(ns_dir)
    assert (os.lstat(ns_dir).st_mode & 0o777) == 0o700

    # Symlinked override namespace must be refused
    real_dir = tmp_path / "real_target"
    real_dir.mkdir(mode=0o700)
    sym_dir = cache_root / "sym_ns"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(PermissionError, match="symlinked"):
        private_native_cache_dir("sym_ns")


def test_compile_and_load_cached_c99_library(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Compile a tiny C99 library via CachedNativeLibrary and verify caching."""
    if find_c99_compiler() is None:
        pytest.skip("No C99 compiler available")
    ok, cc_path, _, _ = probe_c99_compiler()
    assert ok and cc_path is not None

    monkeypatch.setenv("VOLUMENTIAL_NATIVE_C_CACHE_DIR", str(tmp_path))
    c_src = (
        "#include <stdint.h>\n"
        "double add_scaled_f64(double a, double b, double scale) {\n"
        "    return (a + b) * scale;\n"
        "}\n"
    )

    def _bind(lib: ctypes.CDLL) -> None:
        lib.add_scaled_f64.argtypes = [
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.add_scaled_f64.restype = ctypes.c_double

    res = compile_and_load_c99_library(
        c_src,
        lib_prefix="libtest_add",
        cache_namespace="unit_test_add",
        bind_signatures=_bind,
        raise_on_error=True,
    )
    assert res is not None
    lib, info = res
    assert is_trusted_shared_lib(info.so_path)
    assert lib.add_scaled_f64(2.5, 3.5, 4.0) == pytest.approx(24.0)

    holder = CachedNativeLibrary(
        source=c_src,
        lib_prefix="libtest_add",
        cache_namespace="unit_test_add",
        bind_signatures=_bind,
    )
    assert holder.is_available()
    assert holder.info["available"] is True
    assert holder.require().add_scaled_f64(1.0, 2.0, 3.0) == pytest.approx(9.0)


# ---------------------------------------------------------------------------
# 2. Layer-1 Tree Geometry, Morton Codes, Adaptive & Occupied Tree Tests
# ---------------------------------------------------------------------------


def test_morton_2d_3d_and_lexicographic_roundtrips() -> None:
    """Verify 2D/3D Morton encoding/decoding roundtrips and ordering."""
    rng = np.random.default_rng(7)
    ix2 = rng.integers(0, 1 << 20, size=256, dtype=np.uint32)
    iy2 = rng.integers(0, 1 << 20, size=256, dtype=np.uint32)
    codes2 = encode_morton_2d(ix2, iy2)
    dx2, dy2 = decode_morton_2d(codes2)
    assert np.array_equal(dx2, ix2)
    assert np.array_equal(dy2, iy2)

    ix3 = rng.integers(0, 1 << 18, size=256, dtype=np.uint32)
    iy3 = rng.integers(0, 1 << 18, size=256, dtype=np.uint32)
    iz3 = rng.integers(0, 1 << 18, size=256, dtype=np.uint32)
    codes3 = encode_morton_3d(ix3, iy3, iz3)
    dx3, dy3, dz3 = decode_morton_3d(codes3)
    assert np.array_equal(dx3, ix3)
    assert np.array_equal(dy3, iy3)
    assert np.array_equal(dz3, iz3)

    ijk = np.array([[0, 1, 2], [3, 2, 1]], dtype=np.int64)
    keys = encode_lexicographic_grid_keys(ijk, 8)
    assert np.array_equal(keys, np.array([10, 209], dtype=np.int64))


def test_point_normalization_bounding_cube_and_canonical_list2() -> None:
    """Verify point normalization layouts, bounding cube, and List-2 tables."""
    pts_2x5 = np.arange(10, dtype=np.float64).reshape(2, 5)
    out, dim = normalize_points(pts_2x5, layout="2xN")
    assert dim == 2 and out.shape == (2, 5)
    out_t, dim_t = normalize_points(pts_2x5.T, layout="Nx2")
    assert dim_t == 2 and np.array_equal(out_t, pts_2x5)

    pts_3x3 = np.eye(3, dtype=np.float64)
    out3, dim3 = normalize_points(pts_3x3, dim=3, layout="Nx3")
    assert dim3 == 3 and np.array_equal(out3, pts_3x3.T)

    center, extent = compute_bounding_cube(pts_2x5, axis=1)
    assert center.shape == (2,)
    assert extent > 4.0

    offs_2d = canonical_list2_offsets_2d()
    assert offs_2d.shape == (40, 2)
    assert np.all(np.max(np.abs(offs_2d), axis=1) >= 2)

    cones, cone_lut, cid_lut = canonical_list2_cone_tables_3d()
    assert len(cones) == 6
    assert sum(c.shape[0] for c in cones) == 316
    assert classify_list2_cone_3d(0, 0, 2) == 0
    assert offset_to_local_frame_3d(1, -2, -3, 1) == (1, -2, 3)
    assert int(np.sum(cone_lut >= 0)) == 316
    assert int(np.sum(cid_lut >= 0)) == 316


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("separate_targets", [False, True])
def test_adaptive_tree_exact_four_list_partition(
    dim: int, separate_targets: bool
) -> None:
    """Every (target_pt, source_pt) pair appears in exactly one of Lists 1--4."""
    rng = np.random.default_rng(100 + dim + (10 if separate_targets else 0))
    # Strongly clustered + uniform points to trigger Lists 1, 2, 3, and 4
    s_unif = rng.uniform(-1.0, 1.0, size=(dim, 120))
    s_clst = rng.normal(0.45, 0.03, size=(dim, 100))
    src = np.hstack((s_unif, s_clst))
    tgt = (
        rng.uniform(-1.0, 1.0, size=(dim, 140))
        if separate_targets
        else None
    )
    center, extent = compute_bounding_cube(src, tgt, axis=1)
    tree = build_adaptive_tree_numpy(
        dim, src, tgt, center, extent, max_leaf_size=12, max_level=8
    )

    n_src = tree.n_src
    n_tgt = tree.n_tgt
    covered = np.zeros((n_tgt, n_src), dtype=np.int32)
    for offs, boxes in (
        (tree.list1_offsets, tree.list1_boxes),
        (tree.list2_offsets, tree.list2_boxes),
        (tree.list3_offsets, tree.list3_boxes),
        (tree.list4_offsets, tree.list4_boxes),
    ):
        for tb in range(tree.n_boxes):
            t0, t1 = int(tree.tgt_start[tb]), int(tree.tgt_end[tb])
            for k in range(int(offs[tb]), int(offs[tb + 1])):
                sb = int(boxes[k])
                s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                covered[t0:t1, s0:s1] += 1

    assert np.all(covered == 1), (
        f"Incomplete/overlapping Lists 1-4 partition in {dim}D: "
        f"min={covered.min()}, max={covered.max()}"
    )

    # Check pair-dict conversion & 3D cone plans
    style = "wh2d" if dim == 2 else "wh3d"
    pdict = adaptive_tree_to_pair_dict(tree, key_style=style)
    assert pdict["n_boxes"] == tree.n_boxes
    if dim == 3:
        plans = build_3d_cone_plans(tree)
        assert len(plans) >= 1


def test_boxes_adjacent_and_occupied_box_tree() -> None:
    """Verify multi-level box adjacency and occupied 2D/3D box-tree lists."""
    assert boxes_adjacent(2, 1, 0, 0, 0, 2, 2, 1, 0)
    assert not boxes_adjacent(2, 1, 0, 0, 0, 2, 3, 1, 0)
    assert boxes_adjacent(3, 2, 1, 1, 1, 1, 1, 0, 0)

    rng = np.random.default_rng(19)
    theta = np.linspace(0.0, 2.0 * math.pi, 300, endpoint=False)
    pts2 = np.column_stack((np.cos(theta), np.sin(theta)))
    near2 = np.array(
        [(dx, dy) for dx in (-1, 0, 1) for dy in (-1, 0, 1)], dtype=np.int64
    )
    tree2 = build_occupied_box_tree_from_offsets(
        pts2, dim=2, near_offsets=near2, max_leaf_nodes=24, max_bottom_boxes=8
    )
    assert tree2.n_nodes == 300
    assert tree2.n_levels >= 2
    assert tree2.levels[0].n_list1_pairs >= tree2.levels[0].n_boxes

    pts3 = rng.normal(size=(240, 3))
    pts3 /= np.linalg.norm(pts3, axis=1, keepdims=True)
    near3 = np.array(
        [
            (dx, dy, dz)
            for dx in (-1, 0, 1)
            for dy in (-1, 0, 1)
            for dz in (-1, 0, 1)
        ],
        dtype=np.int64,
    )
    tree3 = build_occupied_box_tree_from_offsets(
        pts3, dim=3, near_offsets=near3, max_leaf_nodes=24, max_bottom_boxes=8
    )
    assert tree3.n_nodes == 240
    assert tree3.n_levels >= 2


# ---------------------------------------------------------------------------
# 3. Layer-1 Special Functions & Green's Function Tests
# ---------------------------------------------------------------------------


def test_special_functions_harmonics_bessel_cheb_and_legendre() -> None:
    """Verify special-function recurrences, CSR derivatives, and shifts."""
    rng = np.random.default_rng(31)
    p = 5
    pts = rng.uniform(-0.8, 0.8, size=(12, 3))
    r_sh = eval_schmidt_solid_harmonics(p, pts[:, 0], pts[:, 1], pts[:, 2])
    ox, cx, vx, *_ = schmidt_diff_csr(p)

    # Check dR/dx via CSR against central finite difference
    eps = 1e-6
    r_xp = eval_schmidt_solid_harmonics(p, pts[:, 0] + eps, pts[:, 1], pts[:, 2])
    r_xm = eval_schmidt_solid_harmonics(p, pts[:, 0] - eps, pts[:, 1], pts[:, 2])
    dr_dx_fd = (r_xp - r_xm) / (2.0 * eps)
    dr_dx_csr = np.zeros_like(r_sh)
    for row in range(ox.size - 1):
        s, e = int(ox[row]), int(ox[row + 1])
        if e > s:
            dr_dx_csr[:, row] = r_sh[:, cx[s:e]] @ vx[s:e]
    np.testing.assert_allclose(dr_dx_csr, dr_dx_fd, atol=1e-8, rtol=1e-7)
    assert schmidt_mode_parities(p).shape == ((p + 1) ** 2,)
    assert eval_schmidt_pnm(p, np.linspace(-1.0, 1.0, 5)).shape == (
        p + 1,
        p + 1,
        5,
    )

    # Reduced Bessel i_n / k_n / j_n / h_n vs scipy reference
    z_real = np.array([0.05, 0.7, 2.3])
    fi = eval_reduced_bessel_i_3d(4, z_real)
    fk = eval_reduced_bessel_k_3d(4, z_real)
    for n in range(5):
        dfac = math.prod(range(1, 2 * n + 2, 2))
        np.testing.assert_allclose(
            fi[:, n], dfac * spherical_in(n, z_real) / (z_real**n), rtol=1e-12
        )
        dfac_m1 = 1.0 if n == 0 else math.prod(range(1, 2 * n, 2))
        np.testing.assert_allclose(
            fk[:, n],
            (2.0 / math.pi)
            * (z_real ** (n + 1))
            * spherical_kn(n, z_real)
            / dfac_m1,
            rtol=1e-12,
        )

    z_cplx = np.array([0.2 + 0.1j, 1.5 + 0.0j])
    fj = eval_reduced_bessel_j_3d(4, z_cplx)
    fh = eval_reduced_bessel_h_3d(4, z_cplx)
    assert fj.shape == (2, 5) and fh.shape == (2, 5)
    j_sc = eval_scaled_sph_bessel_j_scalar(4, 1.5 + 0.0j)
    np.testing.assert_allclose(j_sc, fj[1], rtol=1e-12)
    h_sc = eval_sph_hankel1_scalar(3, 1.5 + 0.0j)
    ref_h = np.array(
        [spherical_jn(l_i, 1.5) + 1j * spherical_yn(l_i, 1.5) for l_i in range(4)]
    )
    np.testing.assert_allclose(h_sc, ref_h, rtol=1e-12)

    # Chebyshev nodes / diff / Vander
    xc, w_mat = cheb_nodes_and_transform(8)
    d_mat = cheb_diff_matrix(8)
    v_mat = eval_cheb_vander(xc, 8)
    f_vals = xc**3 - 2.0 * xc + 1.0
    coeffs = w_mat @ f_vals
    df_vals = v_mat @ (d_mat @ coeffs)
    np.testing.assert_allclose(df_vals, 3.0 * xc**2 - 2.0, atol=1e-13)

    # Legendre child-to-parent shift exactness
    mi = total_degree_multi_indices(2, 3)
    shifts = build_legendre_child_to_parent_shifts(2, 3, mi)
    t_ch = rng.uniform(-1.0, 1.0, size=(10, 2))
    p_ch = eval_orthonormal_legendre_basis(t_ch, mi, 3)
    p_par = eval_orthonormal_legendre_basis(0.5 * t_ch + 0.5, mi, 3)
    np.testing.assert_allclose(p_ch @ shifts[(1, 1)], p_par, atol=1e-13)


def test_greens_evaluators_and_addition_theorem() -> None:
    """Verify scalar/vector Green's functions, direct eval, and addition theorem."""
    rng = np.random.default_rng(77)
    x = rng.uniform(-0.5, 0.5, size=(6, 3))
    y = rng.uniform(2.0, 3.0, size=(8, 3))
    n_y = rng.normal(size=(8, 3))
    n_y /= np.linalg.norm(n_y, axis=1, keepdims=True)
    diff = x[:, None, :] - y[None, :, :]

    for fam, param in (("laplace", 0.0), ("yukawa", 1.3), ("helmholtz", 2.1)):
        g_sl = eval_scalar_sl_greens(diff, dim=3, family=fam, param=param)
        grad_y = eval_scalar_dl_grad_y(diff, dim=3, family=fam, param=param)
        assert g_sl.shape == (6, 8)
        assert grad_y.shape == (6, 8, 3)
        # Finite-difference check on grad_y along y_0
        eps = 1e-6
        y_p = y.copy()
        y_m = y.copy()
        y_p[:, 0] += eps
        y_m[:, 0] -= eps
        fd = (
            eval_scalar_sl_greens(
                x[:, None, :] - y_p[None, :, :], dim=3, family=fam, param=param
            )
            - eval_scalar_sl_greens(
                x[:, None, :] - y_m[None, :, :], dim=3, family=fam, param=param
            )
        ) / (2.0 * eps)
        np.testing.assert_allclose(grad_y[:, :, 0], fd, rtol=1e-6, atol=1e-8)

        # Addition theorem matches exact SL + DL for well-separated pair
        w = rng.standard_normal(8)
        centers = np.zeros_like(x)
        u_add = eval_addition_theorem_layer_3d(
            x,
            centers,
            y,
            n_y,
            w,
            family=fam,
            param=param,
            beta_dl=0.7,
            gamma_sl=1.2,
            order=18,
            is_complex=(fam == "helmholtz"),
        )
        u_ref = (1.2 * g_sl + 0.7 * np.sum(grad_y * n_y[None, :, :], axis=-1)) @ w
        np.testing.assert_allclose(u_add, u_ref, rtol=1e-10, atol=1e-12)

    # Vector 3D Stokeslet / Kelvinlet & Stresslet / Traction consistency
    for vfam in ("stokes", "navier_elasticity"):
        sl_v = eval_vector_sl_greens_3d(diff, family=vfam, mu=1.2, nu=0.25)
        assert sl_v.shape == (6, 8, 3, 3)
        dl_ten = eval_vector_dl_tensor_3d(diff, family=vfam, nu=0.25)
        dl_v = eval_vector_dl_greens_3d(
            diff, n_y[None, :, :], family=vfam, nu=0.25
        )
        np.testing.assert_allclose(
            np.einsum("tsija,sa->tsij", dl_ten, n_y), dl_v, rtol=1e-13, atol=1e-14
        )

    # Radial derivatives + direct_scalar_eval_numpy pg=3
    r2 = np.sum(diff * diff, axis=-1)
    a0, a1, a2, a3 = eval_scalar_radial_derivatives(r2, dim=3, family="laplace")
    assert a0.shape == a1.shape == a2.shape == a3.shape == (6, 8)
    q = rng.standard_normal((1, 8))
    pot, grad, hess = direct_scalar_eval_numpy(
        3,
        y.T,
        x.T,
        q,
        None,
        kernel="laplace",
        kappa=0.0,
        helmholtz_k=0.0j,
        scale=1.0 / (4.0 * math.pi),
        pg=3,
    )
    assert grad is not None and hess is not None
    # Harmonicity: trace of Hessian = u_xx + u_yy + u_zz == 0
    lap_u = hess[0, 0] + hess[0, 3] + hess[0, 5]
    np.testing.assert_allclose(lap_u, 0.0, atol=1e-13)
    np.testing.assert_allclose(
        pot[0],
        eval_scalar_sl_greens(diff, dim=3, family="laplace") @ q[0],
        rtol=1e-13,
    )
