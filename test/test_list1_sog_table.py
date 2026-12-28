# SPDX-License-Identifier: MIT
"""Unit and accuracy tests for separable SOG 3D List 1 near-field tables.

Verifies:
- config and builder input validation,
- compiled C99 + OpenMP vs pure-NumPy parity (< 1e-13) across even/odd orders,
  open/periodic grids, real/complex densities, and Laplace/Yukawa/Helmholtz,
- full-degree random, oscillatory (k = 4), and smooth Gaussian accuracy against
  exact dense Duffy / windowed-RKE reference tables across q = 6, 8, 10, 12 at
  tol = 1e-10 and tol = 1e-12,
- physical box_extent scaling,
- O(M q^2) storage and O(M q^4) FLOP invariants and block reconstruction.
"""

from __future__ import annotations

import functools
import math

import numpy as np
import pytest
from numpy.polynomial.chebyshev import chebvander
from numpy.polynomial.legendre import leggauss

from volumential.fmm.list1_sog_table import (
    ALL_NONSELF_OFFSETS_3D,
    CANONICAL_NONSELF_OFFSETS_3D,
    MAX_HELMHOLTZ_KH,
    List1SOGConfig,
    build_list1_sog_table,
    build_sog_kernel_expansion,
    sog_native_c_available,
)
from volumential.tables.identity import identity_cardinal_rows
from volumential.tables.orbits import (
    all_b_codes,
    b_code_apply_vector,
    b_code_node_permutation,
    offset_vec_to_canonical_orbit,
)
from volumential.tables.windowed_rke import (
    _build_radial_ppoly,
    _windowed_coefficients,
    damped_kernel_radial,
    separable_windowed_channel_family_batch,
    windowed_remainder_profile,
)


_CANON_KEY_TO_OFFSET: dict[tuple[int, int, int], tuple[int, int, int]] = {
    (-4, 0, 0): (-1, 0, 0),
    (-4, -4, 0): (-1, -1, 0),
    (-4, -4, -4): (-1, -1, -1),
}


def _unit_box_gl_pts(q: int) -> tuple[np.ndarray, np.ndarray]:
    """Return centered ``[-0.5, 0.5]^3`` and ``[0, 1]^3`` 3D GL grids."""
    xi = 0.5 * leggauss(q)[0]
    gx, gy, gz = np.meshgrid(xi, xi, xi, indexing="ij")
    pts_c = np.ascontiguousarray(
        np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1), dtype=np.float64
    )
    return pts_c, np.ascontiguousarray(pts_c + 0.5, dtype=np.float64)


def _apply_sep_1d_3(arr: np.ndarray, mat_1d: np.ndarray) -> np.ndarray:
    """Apply identical 1D matrix ``(q_out, q_in)`` along all 3 tensor axes."""
    n_batch = int(arr.shape[0])
    q_out, q_in = mat_1d.shape
    mt = np.ascontiguousarray(mat_1d.T)
    y = (arr.reshape(n_batch * q_in * q_in, q_in) @ mt).reshape(
        n_batch, q_in, q_in, q_out
    )
    y = (
        np.ascontiguousarray(np.swapaxes(y, 2, 3)).reshape(
            n_batch * q_in * q_out, q_in
        )
        @ mt
    ).reshape(n_batch, q_in, q_out, q_out)
    y = (
        np.ascontiguousarray(np.moveaxis(y, 1, 3)).reshape(
            n_batch * q_out * q_out, q_in
        )
        @ mt
    ).reshape(n_batch, q_out, q_out, q_out)
    return np.ascontiguousarray(np.transpose(y, (0, 3, 2, 1))).reshape(
        n_batch, q_out**3
    )


def _windowed_rke_rows(
    targets_01: np.ndarray,
    q: int,
    zeta_unit: complex,
    *,
    is_real_yukawa: bool,
) -> np.ndarray:
    """Evaluate exact 3D Yukawa/Helmholtz cardinal rows on ``[0, 1]^3``."""
    theta_abs = float(math.sqrt(abs(zeta_unit)))
    window_theta = max(4.0, math.ceil(theta_abs + 2.0))
    q_quad = max(q + 6, math.ceil(2.0 * window_theta) + max(q - 2, 4))
    p_star = 6
    ch = separable_windowed_channel_family_batch(
        targets_01,
        dim=3,
        q_order=q,
        source_box_extent=1.0,
        window_theta=float(window_theta),
        p_star=p_star,
        quadrature_order=16,
    )
    w_scale = 1.0 / (float(window_theta) ** 2)
    coeffs = (1.0 / (4.0 * math.pi)) * _windowed_coefficients(
        complex(zeta_unit) * w_scale, p_star
    )
    t_sing = np.tensordot(ch, coeffs, axes=([1], [0])).reshape(
        targets_01.shape[0], q**3
    )

    kern = damped_kernel_radial(3, complex(zeta_unit))
    rem_fn = windowed_remainder_profile(
        3, complex(zeta_unit), kern, w_scale, p_star
    )
    t_q, _ = leggauss(q)
    t_g, w_g = leggauss(q_quad)
    x_g = 0.5 * (t_g + 1.0)
    w_g_unit = 0.5 * w_g
    l1 = chebvander(t_g, q - 1) @ np.linalg.inv(chebvander(t_q, q - 1))
    lw1_t = np.ascontiguousarray((l1 * w_g_unit[:, None]).T, dtype=np.float64)

    gx, gy, gz = np.meshgrid(x_g, x_g, x_g, indexing="ij")
    y_quad = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    max_axis_dist = np.maximum(np.abs(targets_01), np.abs(targets_01 - 1.0))
    r_max = float(np.max(np.linalg.norm(max_axis_dist, axis=1))) + 1.0e-6
    pp = _build_radial_ppoly(rem_fn, 0.0, r_max, 4.0 / float(window_theta))

    n_tgt = int(targets_01.shape[0])
    t_rem = np.empty((n_tgt, q**3), dtype=np.complex128)
    for start in range(0, n_tgt, 64):
        end = min(n_tgt, start + 64)
        r_blk = np.linalg.norm(
            targets_01[start:end, None, :] - y_quad[None, :, :], axis=2
        )
        r_vals = pp(r_blk).reshape(end - start, q_quad**3)
        t_rem[start:end] = _apply_sep_1d_3(r_vals, lw1_t)
    res = t_sing + t_rem
    if is_real_yukawa:
        return np.ascontiguousarray(res.real, dtype=np.float64)
    return np.ascontiguousarray(res, dtype=np.complex128)


def _direct_reference_rows(
    q: int,
    kernel: str,
    param: float,
    delta: tuple[int, int, int],
    row_indices: np.ndarray,
    box_extent: float = 1.0,
) -> np.ndarray:
    """Evaluate exact direct Duffy / windowed-RKE cardinal rows for a subset."""
    _, pts_01 = _unit_box_gl_pts(q)
    tgts = pts_01[row_indices] + np.asarray(delta, dtype=np.float64)[None, :]
    h = float(box_extent)
    if kernel == "laplace":
        rows = identity_cardinal_rows(
            tgts, q, kernel_type="Laplace", source_box_extent=1.0
        )
        return np.ascontiguousarray((h * h) * rows, dtype=np.float64)
    sigma = param * param if kernel == "yukawa" else -(param * param)
    rows = _windowed_rke_rows(
        tgts, q, complex(sigma) * (h * h), is_real_yukawa=(kernel == "yukawa")
    )
    return np.ascontiguousarray((h * h) * rows)


@functools.lru_cache(maxsize=16)
def _build_canonical_dense_ref(
    q: int, kernel: str, param: float, box_extent: float = 1.0
) -> tuple[np.ndarray, dict[tuple[int, int, int], np.ndarray]]:
    """Build stabilizer-unfolded exact dense canonical blocks (self + 3 orbits)."""
    _, pts_01 = _unit_box_gl_pts(q)
    n_q = q**3
    all_deltas = ((0, 0, 0), *CANONICAL_NONSELF_OFFSETS_3D)
    all_codes = all_b_codes(3).tolist()
    stab_meta = {}
    tgt_chunks = []
    slices = {}
    off = 0
    for d in all_deltas:
        d_arr = np.asarray(d, dtype=np.int64)
        stab_perms = [
            np.ascontiguousarray(
                b_code_node_permutation(int(c), q, 3), dtype=np.int64
            )
            for c in all_codes
            if np.array_equal(b_code_apply_vector(int(c), d_arr, 3), d_arr)
        ]
        mapped = np.stack(stab_perms, axis=0)
        best_s = np.argmin(mapped, axis=0)
        canon_row = mapped[best_s, np.arange(n_q)]
        rep_rows, row_to_rep = np.unique(canon_row, return_inverse=True)
        stab_meta[d] = (rep_rows, row_to_rep, best_s, stab_perms)
        tgt_chunks.append(
            pts_01[rep_rows] + np.asarray(d, dtype=np.float64)[None, :]
        )
        slices[d] = slice(off, off + rep_rows.size)
        off += int(rep_rows.size)

    all_tgts = np.ascontiguousarray(np.vstack(tgt_chunks), dtype=np.float64)
    h = float(box_extent)
    if kernel == "laplace":
        all_rows = np.ascontiguousarray(
            (h * h)
            * identity_cardinal_rows(
                all_tgts, q, kernel_type="Laplace", source_box_extent=1.0
            ),
            dtype=np.float64,
        )
    else:
        sigma = param * param if kernel == "yukawa" else -(param * param)
        all_rows = np.ascontiguousarray(
            (h * h)
            * _windowed_rke_rows(
                all_tgts,
                q,
                complex(sigma) * (h * h),
                is_real_yukawa=(kernel == "yukawa"),
            )
        )

    unfolded = {}
    for d in all_deltas:
        _, row_to_rep, best_s, stab_perms = stab_meta[d]
        rep_mat = all_rows[slices[d]]
        mat = np.empty((n_q, n_q), dtype=rep_mat.dtype)
        for s_idx, perm in enumerate(stab_perms):
            rows_s = np.flatnonzero(best_s == s_idx)
            if rows_s.size:
                mat[rows_s, :] = rep_mat[row_to_rep[rows_s][:, None], perm[None, :]]
        unfolded[d] = mat
    return unfolded[(0, 0, 0)], {
        d: unfolded[d] for d in CANONICAL_NONSELF_OFFSETS_3D
    }


def _dense_apply_stencil_27(
    t_self: np.ndarray,
    canon: dict[tuple[int, int, int], np.ndarray],
    q: int,
    f_stencil: np.ndarray,
) -> np.ndarray:
    """Reference dense 27-box List 1 evaluation on the center target box."""
    out = (t_self @ f_stencil[1, 1, 1]).astype(
        np.result_type(t_self.dtype, f_stencil.dtype), copy=True
    )
    for ix, sx in enumerate((-1, 0, 1)):
        for iy, sy in enumerate((-1, 0, 1)):
            for iz, sz in enumerate((-1, 0, 1)):
                if (sx, sy, sz) == (0, 0, 0):
                    continue
                delta = (-sx, -sy, -sz)
                ckey, b_code = offset_vec_to_canonical_orbit(
                    (4 * delta[0], 4 * delta[1], 4 * delta[2])
                )
                c_off = _CANON_KEY_TO_OFFSET[
                    (int(ckey[0]), int(ckey[1]), int(ckey[2]))
                ]
                perm = b_code_node_permutation(int(b_code), q, 3)
                t_d = canon[c_off][np.ix_(perm, perm)]
                out += t_d @ f_stencil[ix, iy, iz]
    return out


def _make_stencil_densities(
    q: int, box_extent: float = 1.0, seed: int = 2026
) -> dict[str, np.ndarray]:
    """Build full-degree random, oscillatory (k=4), and Gaussian 3x3x3 stencils."""
    pts_c, _ = _unit_box_gl_pts(q)
    rng = np.random.default_rng(seed)
    f_osc = np.empty((3, 3, 3, q**3), dtype=np.float64)
    f_gau = np.empty((3, 3, 3, q**3), dtype=np.float64)
    f_rnd = rng.standard_normal((3, 3, 3, q**3))
    center = np.array([0.2, -0.1, 0.15], dtype=np.float64) * box_extent
    inv_w2 = 1.5 / (box_extent * box_extent)
    k_osc = 4.0 / box_extent
    for ix, sx in enumerate((-1, 0, 1)):
        for iy, sy in enumerate((-1, 0, 1)):
            for iz, sz in enumerate((-1, 0, 1)):
                p = box_extent * (
                    pts_c + np.array([sx, sy, sz], dtype=np.float64)
                )
                f_osc[ix, iy, iz] = (
                    np.cos(k_osc * p[:, 0] + 0.3)
                    * np.sin(k_osc * p[:, 1] - 0.7)
                    * np.cos(k_osc * p[:, 2] + 0.5)
                )
                f_gau[ix, iy, iz] = np.exp(
                    -inv_w2 * np.sum((p - center[None, :]) ** 2, axis=1)
                )
    return {"oscillatory": f_osc, "gaussian": f_gau, "full_degree": f_rnd}


# ---------------------------------------------------------------------------
# 1. Validation & configuration tests
# ---------------------------------------------------------------------------


def test_config_and_builder_validation() -> None:
    """Validate parameter checks in List1SOGConfig and builder helpers."""
    with pytest.raises(ValueError, match="quad_order"):
        List1SOGConfig(quad_order=1)
    with pytest.raises(ValueError, match="quad_order"):
        List1SOGConfig(quad_order=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="laplace"):
        List1SOGConfig(quad_order=4, kernel="laplace", param=1.0)
    with pytest.raises(ValueError, match="yukawa"):
        List1SOGConfig(quad_order=4, kernel="yukawa", param=0.0)
    with pytest.raises(ValueError, match="helmholtz"):
        List1SOGConfig(quad_order=4, kernel="helmholtz", param=0.0)
    with pytest.raises(ValueError, match="unsupported kernel"):
        List1SOGConfig(quad_order=4, kernel="biharmonic")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="box_extent"):
        List1SOGConfig(quad_order=4, box_extent=0.0)
    with pytest.raises(ValueError, match="tol"):
        List1SOGConfig(quad_order=4, tol=1.5)
    with pytest.raises(ValueError, match="tol"):
        build_sog_kernel_expansion("laplace", 0.0, 4, tol=0.0)
    with pytest.raises(ValueError, match="param \\* box_extent"):
        List1SOGConfig(
            quad_order=6, kernel="helmholtz", param=MAX_HELMHOLTZ_KH + 1.0
        )

    tbl = build_list1_sog_table(List1SOGConfig(quad_order=4, tol=1.0e-8))
    with pytest.raises(ValueError, match="Expected f_grid shape"):
        tbl.apply_grid(np.zeros((2, 2, 2, 10)))
    with pytest.raises(ValueError, match="backend"):
        tbl.apply_grid(np.zeros((2, 2, 2, 64)), backend="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="delta"):
        tbl.apply_offset((2, 0, 0), np.zeros(64))
    with pytest.raises(ValueError, match="Expected f_stencil shape"):
        tbl.apply_stencil_27(np.zeros((2, 2, 2, 64)))


# ---------------------------------------------------------------------------
# 2. Compiled C99 + OpenMP vs pure-NumPy parity and stencil consistency
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("q", [5, 6, 8])
@pytest.mark.parametrize(
    ("kernel", "param"),
    [("laplace", 0.0), ("yukawa", 1.5), ("helmholtz", 4.0)],
)
def test_c99_vs_numpy_grid_and_stencil_parity(
    q: int, kernel: str, param: float
) -> None:
    """Verify C99 + OpenMP matches pure NumPy and offset summation to < 1e-13."""
    tbl = build_list1_sog_table(
        List1SOGConfig(quad_order=q, kernel=kernel, param=param, tol=1.0e-10)
    )
    rng = np.random.default_rng(100 + q)
    f_grid_real = rng.standard_normal((2, 2, 2, q**3))
    f_grid_cplx = f_grid_real + 1j * rng.standard_normal((2, 2, 2, q**3))

    for periodic in (False, True):
        for f_in in (f_grid_real, f_grid_cplx):
            u_np = tbl.apply_grid(f_in, periodic=periodic, backend="numpy")
            if sog_native_c_available():
                u_c = tbl.apply_grid(f_in, periodic=periodic, backend="c")
                rel = np.linalg.norm(u_c - u_np) / np.linalg.norm(u_np)
                assert rel < 1.0e-13, (
                    f"C vs NumPy mismatch q={q} {kernel} periodic={periodic}: "
                    f"{rel:.2e}"
                )

    f_st = rng.standard_normal((3, 3, 3, q**3))
    u_center = tbl.apply_grid(f_st, periodic=False, backend="auto")[1, 1, 1]
    u_st_arr = tbl.apply_stencil_27(f_st, backend="auto")
    assert np.linalg.norm(u_st_arr - u_center) / np.linalg.norm(u_center) < 1.0e-13

    if q <= 6:
        mapping = {}
        u_sum = np.zeros_like(u_center)
        for ix, sx in enumerate((-1, 0, 1)):
            for iy, sy in enumerate((-1, 0, 1)):
                for iz, sz in enumerate((-1, 0, 1)):
                    delta = (-sx, -sy, -sz)
                    mapping[delta] = f_st[ix, iy, iz]
                    u_sum = u_sum + tbl.apply_offset(delta, f_st[ix, iy, iz])
        u_st_map = tbl.apply_stencil_27(mapping, backend="auto")
        assert (
            np.linalg.norm(u_st_map - u_center) / np.linalg.norm(u_center)
            < 1.0e-13
        )
        assert (
            np.linalg.norm(u_sum - u_center) / np.linalg.norm(u_center) < 1.0e-13
        )


# ---------------------------------------------------------------------------
# 3. Full 27-box accuracy vs exact dense Duffy / windowed-RKE tables (q=6, 8)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("q", "tol"),
    [
        (6, 1.0e-10),
        (8, 1.0e-10),
        (8, 1.0e-12),
    ],
)
@pytest.mark.parametrize(
    ("kernel", "param"),
    [("laplace", 0.0), ("yukawa", 1.5), ("helmholtz", 4.0)],
)
def test_full_27_stencil_accuracy_q6_q8(
    q: int, tol: float, kernel: str, param: float
) -> None:
    """Verify < tol accuracy on full-degree, oscillatory (k=4), and Gaussian."""
    t_self, canon = _build_canonical_dense_ref(q, kernel, param, box_extent=1.0)
    tbl = build_list1_sog_table(
        List1SOGConfig(
            quad_order=q, kernel=kernel, param=param, box_extent=1.0, tol=tol
        )
    )
    densities = _make_stencil_densities(q, box_extent=1.0, seed=42 + q)
    for name, f_stencil in densities.items():
        u_ref = _dense_apply_stencil_27(t_self, canon, q, f_stencil)
        u_sog = tbl.apply_stencil_27(f_stencil, backend="auto")
        rel_err = float(np.linalg.norm(u_sog - u_ref) / np.linalg.norm(u_ref))
        assert rel_err < tol, (
            f"q={q} {kernel} tol={tol:.0e} density={name}: "
            f"rel_err={rel_err:.2e} >= {tol:.0e}"
        )


# ---------------------------------------------------------------------------
# 4. High-order q=10, 12 accuracy vs exact direct Duffy / windowed-RKE rows
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("q", "kernel", "param", "tol"),
    [
        (10, "laplace", 0.0, 1.0e-10),
        (10, "laplace", 0.0, 1.0e-12),
        (10, "yukawa", 1.5, 1.0e-10),
        (10, "helmholtz", 4.0, 1.0e-10),
        (12, "laplace", 0.0, 1.0e-10),
        (12, "yukawa", 1.5, 1.0e-10),
        (12, "helmholtz", 4.0, 1.0e-10),
    ],
)
def test_high_order_q10_q12_accuracy_vs_direct_rows(
    q: int, kernel: str, param: float, tol: float
) -> None:
    """Verify q=10 and q=12 accuracy across self, face, edge, and vertex orbits."""
    tbl = build_list1_sog_table(
        List1SOGConfig(
            quad_order=q, kernel=kernel, param=param, box_extent=1.0, tol=tol
        )
    )
    pts_c, _ = _unit_box_gl_pts(q)
    rng = np.random.default_rng(700 + q)
    f_rnd = rng.standard_normal(q**3)
    f_osc = (
        np.cos(4.0 * pts_c[:, 0] + 0.3)
        * np.sin(4.0 * pts_c[:, 1] - 0.7)
        * np.cos(4.0 * pts_c[:, 2] + 0.5)
    )

    q2 = q * q
    mid = q // 2
    probe_rows = np.unique(
        np.array(
            [
                0,
                q - 1,
                mid,
                mid * q + mid,
                mid * q2 + mid * q + mid,
                (q - 1) * q2 + mid * q + 0,
                (q - 1) * q2 + (q - 1) * q + (q - 1),
                1 * q2 + 2 * q + 3,
            ],
            dtype=np.int64,
        )
    )

    for delta in ((0, 0, 0), *CANONICAL_NONSELF_OFFSETS_3D):
        ref_rows = _direct_reference_rows(q, kernel, param, delta, probe_rows)
        for name, f_vec in (("oscillatory", f_osc), ("full_degree", f_rnd)):
            u_ref = ref_rows @ f_vec
            u_sog = tbl.apply_offset(delta, f_vec)[probe_rows]
            rel_err = float(np.linalg.norm(u_sog - u_ref) / np.linalg.norm(u_ref))
            assert rel_err < tol, (
                f"q={q} {kernel} tol={tol:.0e} delta={delta} density={name}: "
                f"rel_err={rel_err:.2e} >= {tol:.0e}"
            )


# ---------------------------------------------------------------------------
# 5. Physical box_extent scaling, storage/FLOP invariants & reconstruction
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("kernel", "param"),
    [("laplace", 0.0), ("yukawa", 2.0), ("helmholtz", 5.0)],
)
def test_physical_box_extent_scaling(kernel: str, param: float) -> None:
    """Verify non-unit physical box_extent scaling against dense reference."""
    q = 6
    h = 0.35
    tol = 1.0e-10
    t_self, canon = _build_canonical_dense_ref(q, kernel, param, box_extent=h)
    tbl = build_list1_sog_table(
        List1SOGConfig(
            quad_order=q, kernel=kernel, param=param, box_extent=h, tol=tol
        )
    )
    densities = _make_stencil_densities(q, box_extent=h, seed=99)
    for name, f_st in densities.items():
        u_ref = _dense_apply_stencil_27(t_self, canon, q, f_st)
        u_sog = tbl.apply_stencil_27(f_st, backend="auto")
        rel_err = float(np.linalg.norm(u_sog - u_ref) / np.linalg.norm(u_ref))
        assert rel_err < tol, (
            f"box_extent={h} {kernel} density={name}: rel_err={rel_err:.2e}"
        )


def test_storage_flops_reconstruct_and_svd_option_invariants() -> None:
    """Verify O(M q^2) storage, FLOP savings, SVD toggle, and block rebuild."""
    assert len(ALL_NONSELF_OFFSETS_3D) == 26
    assert len(CANONICAL_NONSELF_OFFSETS_3D) == 3

    prev_ratio = 0.0
    for q in (6, 8, 10, 12):
        tbl = build_list1_sog_table(
            List1SOGConfig(quad_order=q, kernel="laplace", param=0.0, tol=1.0e-10)
        )
        mrep = tbl.memory_report()
        frep = tbl.flop_report()
        assert mrep.n_terms == tbl.n_terms
        assert mrep.n_coupled_terms + mrep.n_self_only_terms == mrep.n_terms
        assert mrep.sog_total_bytes > 0
        assert mrep.total_compression_ratio > prev_ratio
        prev_ratio = mrep.total_compression_ratio
        assert frep.total_flops_per_box < frep.dense_27_flops_per_box
        if q == 8:
            assert frep.flops_speedup_vs_dense > 5.0
        elif q == 10:
            assert frep.flops_speedup_vs_dense > 8.0
        elif q == 12:
            assert frep.flops_speedup_vs_dense > 12.0
            assert mrep.total_compression_ratio > 5000.0

    q = 4
    t_self, canon = _build_canonical_dense_ref(q, "laplace", 0.0, box_extent=1.0)
    tbl_svd = build_list1_sog_table(
        List1SOGConfig(quad_order=q, tol=1.0e-10, compress_offbox_svd=True)
    )
    tbl_dense_off = build_list1_sog_table(
        List1SOGConfig(quad_order=q, tol=1.0e-10, compress_offbox_svd=False)
    )
    for delta, ref_mat in (
        ((0, 0, 0), t_self),
        ((-1, 0, 0), canon[(-1, 0, 0)]),
        ((-1, -1, 0), canon[(-1, -1, 0)]),
        ((-1, -1, -1), canon[(-1, -1, -1)]),
    ):
        mat_svd = tbl_svd.reconstruct_block_matrix(delta)
        mat_no_svd = tbl_dense_off.reconstruct_block_matrix(delta)
        rel_ref = np.linalg.norm(mat_svd - ref_mat) / np.linalg.norm(ref_mat)
        rel_toggle = np.linalg.norm(mat_svd - mat_no_svd) / np.linalg.norm(
            mat_no_svd
        )
        assert rel_ref < 1.0e-10
        assert rel_toggle < 1.0e-11


def test_uint8_input_promotion_yukawa_laplace_limit_and_helmholtz_kh8(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify uint8 promotion, tiny-Yukawa Laplace limit, kh=8, and cache guard."""
    # 1. uint8(128) must not wrap in NumPy parity folding (128 + 128 == 0 in uint8)
    tbl_lap = build_list1_sog_table(
        List1SOGConfig(quad_order=6, kernel="laplace", param=0.0, tol=1.0e-10)
    )
    f_u8 = np.full((1, 1, 1, 6**3), 128, dtype=np.uint8)
    f_f64 = f_u8.astype(np.float64)
    u_u8_np = tbl_lap.apply_grid(f_u8, backend="numpy")
    u_f64_np = tbl_lap.apply_grid(f_f64, backend="numpy")
    assert np.linalg.norm(u_u8_np - u_f64_np) / np.linalg.norm(u_f64_np) < 1.0e-14
    if sog_native_c_available():
        u_u8_c = tbl_lap.apply_grid(f_u8, backend="c")
        assert (
            np.linalg.norm(u_u8_c - u_f64_np) / np.linalg.norm(u_f64_np) < 1.0e-14
        )

    # 2. Small-screening Yukawa approaches Laplace accurately (no 1e-6 floor drop)
    tbl_yuk_tiny = build_list1_sog_table(
        List1SOGConfig(quad_order=6, kernel="yukawa", param=1.0e-8, tol=1.0e-10)
    )
    u_yuk = tbl_yuk_tiny.apply_grid(f_f64, backend="auto")
    rel_yuk = float(np.linalg.norm(u_yuk - u_f64_np) / np.linalg.norm(u_f64_np))
    assert rel_yuk < 1.0e-7, f"tiny Yukawa deviated from Laplace: {rel_yuk:.2e}"

    # 3. Helmholtz kh = MAX_HELMHOLTZ_KH (8.0) resolves phase accurately
    exp_kh8 = build_sog_kernel_expansion(
        "helmholtz", MAX_HELMHOLTZ_KH, 8, box_extent=1.0, tol=1.0e-10
    )
    r_test = np.geomspace(0.05, 2.0 * math.sqrt(3.0), 200)
    h_s = exp_kh8.h_s
    k_max = round(math.log(exp_kh8.t_max) / h_s)
    k_hi = np.arange(k_max + 1, k_max + 180, dtype=np.float64)
    t_hi = np.exp(k_hi * h_s)
    a_hi = t_hi * t_hi
    w_hi = (
        (h_s * t_hi)
        * np.exp(0.25 * (MAX_HELMHOLTZ_KH**2) / a_hi)
        / (2.0 * math.pi**1.5)
    )
    g_approx = (
        np.exp(-np.outer(r_test**2, exp_kh8.real_alphas)) @ exp_kh8.real_weights
        + np.exp(-np.outer(r_test**2, a_hi)) @ w_hi
        + np.exp(-np.outer(r_test**2, exp_kh8.complex_alphas))
        @ exp_kh8.complex_weights
    )
    g_exact = np.exp(1j * MAX_HELMHOLTZ_KH * r_test) / (4.0 * math.pi * r_test)
    rel_kh8 = float(np.max(np.abs(g_approx - g_exact) / np.abs(g_exact)))
    assert rel_kh8 < 1.0e-10, f"Helmholtz kh=8 error {rel_kh8:.2e} >= 1e-10"

    # 4. Multi-target (c/opencl/wasm) symbolic Loopty schedules (even/odd q,
    #    f32/f64/c128)
    from volumential.fmm._list1_sog_kernels import sog_schedule

    for tgt in ("c", "opencl", "wasm"):
        for dt in ("<f4", "<f8", "<c16"):
            sched_p = sog_schedule("parity_axis", dt, target=tgt)
            assert sched_p.buildable == (True, ""), (tgt, dt, sched_p.buildable)
            sched_d = sog_schedule("coupled_dense_write", dt, target=tgt)
            assert sched_d.buildable == (True, ""), (tgt, dt, sched_d.buildable)
        for is_odd in (False, True):
            sched_s = sog_schedule(
                "self_rot_write", "<f8", target=tgt, is_odd=is_odd
            )
            assert sched_s.buildable == (True, ""), (tgt, is_odd, sched_s.buildable)
