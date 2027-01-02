# SPDX-License-Identifier: MIT
"""Comprehensive coverage-matrix and edge-case tests for
:mod:`volumential.fmm.adaptive_native_fmm`.

Exercises the full ``(dim, kernel, tree, dtype, mode)`` Cartesian surface:

- ``dim in (2, 3)``
- ``kernel in ("laplace", "yukawa", "helmholtz")`` (real and complex ``k``,
  including 3D low/mid-``kD`` and moderate/high-``kD`` wideband regimes)
- Uniform, strongly adaptive/clustered, shifted, and scaled point clouds
- ``dtype in (float64, float32)`` and ``(complex128, complex64)`` for Helmholtz
- Self-evaluation (``sources == targets``) and distinct targets, ``pg in {1, 2}``,
  charges/dipoles/multi-density, ``green``/``raw`` normalizations
- Edge cases: ``N = 0``, ``N = 1``, ``N = 10`` (including large-``kappa*D``
  single-leaf Yukawa), coincident points, and ``N = 2000`` clustered clouds
"""

from __future__ import annotations

import numpy as np
import pytest

from volumential.fmm.adaptive_native_fmm import (
    AdaptiveNativeFMM,
    AdaptiveTreeConfig,
    adaptive_direct_eval,
    adaptive_fmm_eval,
    adaptive_native_c_available,
    build_adaptive_tree,
)


def _uniform_points(dim: int, n: int, *, seed: int = 0) -> np.ndarray:
    """Return uniform point cloud of shape ``(dim, n)`` on ``[-1, 1]^dim``."""
    rng = np.random.default_rng(seed)
    return np.ascontiguousarray(rng.uniform(-1.0, 1.0, (dim, n)), dtype=np.float64)


def _clustered_points(dim: int, n: int, *, seed: int = 0) -> np.ndarray:
    """Return strongly clustered multi-Gaussian point cloud ``(dim, n)``."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-0.8, 0.8, (dim, 4))
    sigmas = (0.015, 0.035, 0.08, 0.18)
    chunks: list[np.ndarray] = []
    for k in range(4):
        cnt = n // 4 if k < 3 else n - 3 * (n // 4)
        chunks.append(centers[:, k : k + 1] + rng.normal(0.0, sigmas[k], (dim, cnt)))
    return np.ascontiguousarray(np.hstack(chunks), dtype=np.float64)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Return zero-safe relative L2 error ``||a - b||_2 / max(||b||_2, 1e-30)``."""
    denom = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b)) / max(denom, 1.0e-30)


def _make_densities(
    dim: int,
    n_src: int,
    *,
    is_complex: bool,
    dtype: np.dtype[object] | type,
    seed: int = 0,
    nd: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic charge and dipole arrays in requested dtype."""
    rng = np.random.default_rng(seed)
    dt = np.dtype(dtype)
    q_shape = (n_src,) if nd is None else (nd, n_src)
    d_shape = (dim, n_src) if nd is None else (nd, dim, n_src)
    if is_complex:
        q = (
            rng.standard_normal(q_shape) + 1j * rng.standard_normal(q_shape)
        ).astype(dt)
        dip = (
            rng.standard_normal(d_shape) + 1j * rng.standard_normal(d_shape)
        ).astype(dt)
    else:
        q = rng.standard_normal(q_shape).astype(dt)
        dip = rng.standard_normal(d_shape).astype(dt)
    return np.ascontiguousarray(q), np.ascontiguousarray(dip)


# ---------------------------------------------------------------------------
# 1. Full (dim x kernel x tree x dtype x mode) Matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(
    ("kernel", "kparams"),
    [
        ("laplace", {}),
        ("yukawa", {"kappa": 1.6}),
        ("helmholtz", {"helmholtz_k": 2.2}),
        ("helmholtz", {"helmholtz_k": 1.7 + 0.35j}),
    ],
)
@pytest.mark.parametrize("tree_kind", ["uniform", "clustered"])
@pytest.mark.parametrize("precision", ["fp64", "fp32"])
def test_full_dim_kernel_tree_dtype_matrix(
    dim: int,
    kernel: str,
    kparams: dict[str, object],
    tree_kind: str,
    precision: str,
) -> None:
    """Verify all ``(dim, kernel, tree, dtype)`` cells against direct sum.

    Checks both potential and gradient (``pg = 2``), charges + dipoles, and
    output dtype preservation for ``float64``/``float32`` and
    ``complex128``/``complex64``.
    """
    n_src = 100
    n_tgt = 80
    src_f64 = (
        _uniform_points(dim, n_src, seed=10 + dim)
        if tree_kind == "uniform"
        else _clustered_points(dim, n_src, seed=20 + dim)
    )
    tgt_f64 = (
        _uniform_points(dim, n_tgt, seed=30 + dim)
        if tree_kind == "uniform"
        else _clustered_points(dim, n_tgt, seed=40 + dim)
    )

    is_cplx = kernel == "helmholtz"
    if precision == "fp32":
        coord_dt = np.float32
        exp_dt = np.dtype(np.complex64 if is_cplx else np.float32)
        tol = 1.0e-4
        pot_bound = 2.0e-3
        grad_bound = 5.0e-3
    else:
        coord_dt = np.float64
        exp_dt = np.dtype(np.complex128 if is_cplx else np.float64)
        tol = 1.0e-6
        pot_bound = 1.0e-5
        grad_bound = 3.0e-5

    src = src_f64.astype(coord_dt)
    tgt = tgt_f64.astype(coord_dt)
    q, dip = _make_densities(
        dim, n_src, is_complex=is_cplx, dtype=exp_dt, seed=50 + dim
    )

    # Compare against FP64 direct reference evaluated on the exact input coords
    p_ref, g_ref = adaptive_direct_eval(
        src.astype(np.float64),
        targets=tgt.astype(np.float64),
        charges=q.astype(np.complex128 if is_cplx else np.float64),
        dipoles=dip.astype(np.complex128 if is_cplx else np.float64),
        kernel=kernel,  # type: ignore[arg-type]
        pg=2,
        backend="numpy",
        **kparams,  # type: ignore[arg-type]
    )
    assert g_ref is not None

    cfg = AdaptiveTreeConfig(max_leaf_size=14, max_level=10)
    fmm = AdaptiveNativeFMM(
        src,
        tgt,
        kernel=kernel,  # type: ignore[arg-type]
        tol=tol,
        config=cfg,
        **kparams,  # type: ignore[arg-type]
    )
    res = fmm.evaluate(charges=q, dipoles=dip, pg=2)
    assert res.grad is not None
    assert res.pot.dtype == exp_dt
    assert res.grad.dtype == exp_dt
    assert res.pot.shape == (n_tgt,)
    assert res.grad.shape == (dim, n_tgt)
    assert np.all(np.isfinite(res.pot))
    assert np.all(np.isfinite(res.grad))
    assert _rel_l2(res.pot.astype(p_ref.dtype), p_ref) < pot_bound
    assert _rel_l2(res.grad.astype(g_ref.dtype), g_ref) < grad_bound

    # Verify direct eval also preserves input dtype and matches FP64 reference
    p_dir, g_dir = adaptive_direct_eval(
        src,
        targets=tgt,
        charges=q,
        dipoles=dip,
        kernel=kernel,  # type: ignore[arg-type]
        pg=2,
        **kparams,  # type: ignore[arg-type]
    )
    assert g_dir is not None
    assert p_dir.dtype == exp_dt
    assert g_dir.dtype == exp_dt
    dir_bound = 2.0e-5 if precision == "fp32" else 1.0e-12
    assert _rel_l2(p_dir.astype(p_ref.dtype), p_ref) < dir_bound
    assert _rel_l2(g_dir.astype(g_ref.dtype), g_ref) < dir_bound


# ---------------------------------------------------------------------------
# 2. 3D Helmholtz Deep Verification (Low-k, Mid-k, Moderate/High-k Wideband,
#    Self/Distinct, C vs NumPy, Vertical z-axis, Normalizations, nd=2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("helm_k", "tol", "same_src_tgt"),
    [
        (0.05, 1.0e-6, True),  # deep sub-wavelength low-frequency (self)
        (2.4, 1.0e-6, False),  # mid-frequency real k (distinct targets)
        (1.9 + 0.45j, 1.0e-9, True),  # damped complex k at high accuracy
        (14.0, 1.0e-6, True),  # moderate/high k*D=28 wideband (self)
        (14.0, 1.0e-6, False),  # moderate/high k*D=28 wideband (distinct)
    ],
)
def test_3d_helmholtz_regimes_and_c_numpy_parity(
    helm_k: complex, tol: float, same_src_tgt: bool
) -> None:
    """Verify 3D Helmholtz across low, mid, complex-damped, and wideband ``k*D``."""
    n_src = 120
    src = _clustered_points(3, n_src, seed=61)
    tgt = None if same_src_tgt else _clustered_points(3, 90, seed=62)
    q, dip = _make_densities(
        3, n_src, is_complex=True, dtype=np.complex128, seed=63, nd=2
    )

    p_ref, g_ref = adaptive_direct_eval(
        src,
        targets=tgt,
        charges=q,
        dipoles=dip,
        kernel="helmholtz",
        helmholtz_k=helm_k,
        pg=2,
        backend="numpy",
    )
    assert g_ref is not None

    cfg = AdaptiveTreeConfig(max_leaf_size=14, max_level=10)
    res = AdaptiveNativeFMM(
        src,
        tgt,
        kernel="helmholtz",
        tol=tol,
        helmholtz_k=helm_k,
        config=cfg,
    ).evaluate(
        charges=q,
        dipoles=dip,
        pg=2,
        list3_p2p_threshold=0,
        list4_p2p_threshold=0,
    )
    assert res.grad is not None
    assert res.pot.dtype == np.complex128
    assert res.grad.dtype == np.complex128
    assert _rel_l2(res.pot, p_ref) < 10.0 * tol
    assert _rel_l2(res.grad, g_ref) < 25.0 * tol

    # Also verify exact C vs pure-NumPy parity on low-k regime (single density)
    if abs(helm_k) <= 1.0 and same_src_tgt:
        q1_np, dip1_np = q[0], dip[0]
        cfg_np = AdaptiveTreeConfig(
            max_leaf_size=24, max_level=10, backend="numpy"
        )
        res_np = AdaptiveNativeFMM(
            src[:, :72],
            None,
            kernel="helmholtz",
            tol=tol,
            helmholtz_k=helm_k,
            config=cfg_np,
        ).evaluate(
            charges=q1_np[:72],
            dipoles=dip1_np[:, :72],
            pg=2,
            list3_p2p_threshold=0,
            list4_p2p_threshold=0,
        )
        assert res_np.grad is not None
        if adaptive_native_c_available():
            cfg_c = AdaptiveTreeConfig(
                max_leaf_size=24, max_level=10, backend="c"
            )
            res_c = AdaptiveNativeFMM(
                src[:, :72],
                None,
                kernel="helmholtz",
                tol=tol,
                helmholtz_k=helm_k,
                config=cfg_c,
            ).evaluate(
                charges=q1_np[:72],
                dipoles=dip1_np[:, :72],
                pg=2,
                list3_p2p_threshold=0,
                list4_p2p_threshold=0,
            )
            assert res_c.grad is not None
            assert _rel_l2(res_c.pot, res_np.pot) < 10.0 * tol
            assert _rel_l2(res_c.grad, res_np.grad) < 25.0 * tol


def test_3d_helmholtz_normalization_and_z_axis_immunity() -> None:
    """Verify 3D Helmholtz ``raw`` vs ``green`` and vertical z-axis targets."""
    src = _clustered_points(3, 140, seed=71)
    base_tree = build_adaptive_tree(src, max_leaf_size=18, max_level=8)
    c_leaves = base_tree.centers[base_tree.leaf_boxes[:10]]
    tgt = np.ascontiguousarray(
        np.asarray(
            [[c[0], c[1], c[2] + dz] for c in c_leaves for dz in (0.0, 0.05, -0.2)],
            dtype=np.float64,
        ).T
    )
    q, dip = _make_densities(
        3, src.shape[1], is_complex=True, dtype=np.complex128, seed=72
    )

    for norm in ("green", "raw"):
        p_ref, g_ref = adaptive_direct_eval(
            src,
            targets=tgt,
            charges=q,
            dipoles=dip,
            kernel="helmholtz",
            helmholtz_k=2.1 + 0.1j,
            normalization=norm,  # type: ignore[arg-type]
            pg=2,
        )
        res = adaptive_fmm_eval(
            src,
            targets=tgt,
            charges=q,
            dipoles=dip,
            kernel="helmholtz",
            tol=1.0e-6,
            helmholtz_k=2.1 + 0.1j,
            normalization=norm,  # type: ignore[arg-type]
            pg=2,
            config=AdaptiveTreeConfig(max_leaf_size=18, max_level=8),
        )
        assert res.grad is not None and g_ref is not None
        assert np.all(np.isfinite(res.pot))
        assert np.all(np.isfinite(res.grad))
        assert _rel_l2(res.pot, p_ref) < 2.0e-5
        assert _rel_l2(res.grad, g_ref) < 5.0e-5


# ---------------------------------------------------------------------------
# 3. Shifted & Scaled Domain Invariance (2D & 3D, All 3 Kernels)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("kernel", ["laplace", "yukawa", "helmholtz"])
@pytest.mark.parametrize(
    ("shift_scale", "domain_scale"),
    [
        (1.0e3, 1.0),  # large translation
        (0.0, 1.0e-3),  # small domain scale
        (0.0, 1.0e3),  # large domain scale
    ],
)
def test_shifted_and_scaled_domains_all_kernels(
    dim: int, kernel: str, shift_scale: float, domain_scale: float
) -> None:
    """Verify translation and scale invariance across all 2D/3D kernels."""
    n = 160
    shift = (
        np.array([1.2, -2.1, 0.7][:dim], dtype=np.float64)[:, None] * shift_scale
    )
    src = _clustered_points(dim, n, seed=81 + dim) * domain_scale + shift
    is_cplx = kernel == "helmholtz"
    q, _ = _make_densities(
        dim,
        n,
        is_complex=is_cplx,
        dtype=np.complex128 if is_cplx else np.float64,
        seed=82 + dim,
    )
    kparams: dict[str, object] = {}
    if kernel == "yukawa":
        kparams["kappa"] = 1.5 / domain_scale
    elif kernel == "helmholtz":
        kparams["helmholtz_k"] = (1.8 + 0.2j) / domain_scale

    p_ref, g_ref = adaptive_direct_eval(
        src,
        charges=q,
        kernel=kernel,  # type: ignore[arg-type]
        pg=2,
        backend="numpy",
        **kparams,  # type: ignore[arg-type]
    )
    res = adaptive_fmm_eval(
        src,
        charges=q,
        kernel=kernel,  # type: ignore[arg-type]
        tol=1.0e-6,
        pg=2,
        config=AdaptiveTreeConfig(max_leaf_size=18, max_level=10),
        **kparams,  # type: ignore[arg-type]
    )
    assert res.grad is not None and g_ref is not None
    assert np.all(np.isfinite(res.pot))
    assert np.all(np.isfinite(res.grad))
    assert _rel_l2(res.pot, p_ref) < 1.0e-5
    assert _rel_l2(res.grad, g_ref) < 3.0e-5


# ---------------------------------------------------------------------------
# 4. Particle Count Edge Cases: N=0, N=1, N=10, Coincident, N=2000
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(
    ("kernel", "kparams"),
    [
        ("laplace", {}),
        ("yukawa", {"kappa": 1.5}),
        ("helmholtz", {"helmholtz_k": 2.0}),
    ],
)
def test_edge_case_n0_empty_sources_and_targets(
    dim: int, kernel: str, kparams: dict[str, object]
) -> None:
    """Verify ``N = 0`` sources, targets, or both return exact zero arrays."""
    is_cplx = kernel == "helmholtz"
    out_dt = np.dtype(np.complex64 if is_cplx else np.float32)

    empty_src = np.zeros((dim, 0), dtype=np.float32)
    empty_q = np.zeros(0, dtype=out_dt)
    nonempty_pts = np.ones((dim, 4), dtype=np.float32)
    nonempty_q = np.ones(4, dtype=out_dt)

    # 1. N_src = 0, targets = None
    tree0 = build_adaptive_tree(empty_src)
    assert tree0.n_src == 0 and tree0.n_tgt == 0 and tree0.n_boxes == 0
    r0 = adaptive_fmm_eval(
        empty_src,
        charges=empty_q,
        kernel=kernel,  # type: ignore[arg-type]
        pg=2,
        **kparams,  # type: ignore[arg-type]
    )
    assert r0.pot.shape == (0,) and r0.pot.dtype == out_dt
    assert r0.grad is not None and r0.grad.shape == (dim, 0)
    assert r0.grad.dtype == out_dt

    # 2. N_src = 0, N_tgt = 4 (targets non-empty -> exact zeros of length 4)
    r_es = adaptive_fmm_eval(
        empty_src,
        targets=nonempty_pts,
        charges=empty_q,
        kernel=kernel,  # type: ignore[arg-type]
        pg=2,
        **kparams,  # type: ignore[arg-type]
    )
    assert r_es.pot.shape == (4,) and r_es.pot.dtype == out_dt
    assert np.all(r_es.pot == 0)
    assert r_es.grad is not None and r_es.grad.shape == (dim, 4)
    assert np.all(r_es.grad == 0)

    # 3. N_src = 4, N_tgt = 0 (multi-density nd = 2)
    q_nd = np.vstack([nonempty_q, nonempty_q])
    r_et = adaptive_fmm_eval(
        nonempty_pts,
        targets=empty_src,
        charges=q_nd,
        kernel=kernel,  # type: ignore[arg-type]
        pg=2,
        **kparams,  # type: ignore[arg-type]
    )
    assert r_et.pot.shape == (2, 0) and r_et.pot.dtype == out_dt
    assert r_et.grad is not None and r_et.grad.shape == (2, dim, 0)

    # 4. Direct eval also handles N = 0 and empty target_indices cleanly
    p_d, g_d = adaptive_direct_eval(
        nonempty_pts,
        charges=nonempty_q,
        kernel=kernel,  # type: ignore[arg-type]
        pg=2,
        target_indices=np.zeros(0, dtype=np.int64),
        **kparams,  # type: ignore[arg-type]
    )
    assert p_d.shape == (0,) and p_d.dtype == out_dt
    assert g_d is not None and g_d.shape == (dim, 0)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(
    ("kernel", "kparams"),
    [
        ("laplace", {}),
        ("yukawa", {"kappa": 1.5}),
        ("helmholtz", {"helmholtz_k": 2.0 + 0.1j}),
    ],
)
def test_edge_case_n1_and_n10_and_coincident(
    dim: int, kernel: str, kparams: dict[str, object]
) -> None:
    """Verify ``N = 1``, ``N = 10`` (single-leaf), and coincident points."""
    is_cplx = kernel == "helmholtz"
    dt = np.complex128 if is_cplx else np.float64

    # N = 1 self-eval -> exact 0; distinct target -> matches direct
    src1 = np.full((dim, 1), 2.5, dtype=np.float64)
    tgt1 = src1 + 0.75
    q1 = np.array([1.3 + 0.4j] if is_cplx else [1.3], dtype=dt)
    for bk in ("numpy", "c") if adaptive_native_c_available() else ("numpy",):
        cfg = AdaptiveTreeConfig(backend=bk)  # type: ignore[arg-type]
        r_self = adaptive_fmm_eval(
            src1,
            charges=q1,
            kernel=kernel,  # type: ignore[arg-type]
            pg=2,
            config=cfg,
            **kparams,  # type: ignore[arg-type]
        )
        assert r_self.grad is not None
        assert np.all(r_self.pot == 0)
        assert np.all(r_self.grad == 0)

        p_ref, g_ref = adaptive_direct_eval(
            src1,
            targets=tgt1,
            charges=q1,
            kernel=kernel,  # type: ignore[arg-type]
            pg=2,
            backend="numpy",
            **kparams,  # type: ignore[arg-type]
        )
        r_dist = adaptive_fmm_eval(
            src1,
            targets=tgt1,
            charges=q1,
            kernel=kernel,  # type: ignore[arg-type]
            pg=2,
            config=cfg,
            **kparams,  # type: ignore[arg-type]
        )
        assert r_dist.grad is not None and g_ref is not None
        assert _rel_l2(r_dist.pot, p_ref) < 1.0e-12
        assert _rel_l2(r_dist.grad, g_ref) < 1.0e-12

    # N = 10 single-leaf & coincident pair (exact List-1 only)
    src10 = _uniform_points(dim, 10, seed=91 + dim)
    src10[:, 1] = src10[:, 0]  # coincident pair
    q10, dip10 = _make_densities(dim, 10, is_complex=is_cplx, dtype=dt, seed=92)
    p_ref10, g_ref10 = adaptive_direct_eval(
        src10,
        charges=q10,
        dipoles=dip10,
        kernel=kernel,  # type: ignore[arg-type]
        pg=2,
        backend="numpy",
        **kparams,  # type: ignore[arg-type]
    )
    r10 = adaptive_fmm_eval(
        src10,
        charges=q10,
        dipoles=dip10,
        kernel=kernel,  # type: ignore[arg-type]
        pg=2,
        **kparams,  # type: ignore[arg-type]
    )
    assert r10.grad is not None and g_ref10 is not None
    assert np.all(np.isfinite(r10.pot)) and np.all(np.isfinite(r10.grad))
    assert _rel_l2(r10.pot, p_ref10) < 1.0e-11
    assert _rel_l2(r10.grad, g_ref10) < 1.0e-11


def test_single_leaf_large_kappa_yukawa_no_nan() -> None:
    """Regression: large ``kappa * D`` on a single-leaf tree must not NaN."""
    src = _uniform_points(3, 10, seed=105) * 1.0e3
    q = np.ones(10, dtype=np.float64)
    p_ref, g_ref = adaptive_direct_eval(
        src, charges=q, kernel="yukawa", kappa=2.0, pg=2, backend="numpy"
    )
    for bk in ("numpy", "c") if adaptive_native_c_available() else ("numpy",):
        res = adaptive_fmm_eval(
            src,
            charges=q,
            kernel="yukawa",
            kappa=2.0,
            pg=2,
            config=AdaptiveTreeConfig(max_leaf_size=64, backend=bk),  # type: ignore[arg-type]
        )
        assert res.grad is not None and g_ref is not None
        assert np.all(np.isfinite(res.pot))
        assert np.all(np.isfinite(res.grad))
        assert np.allclose(res.pot, p_ref, rtol=1.0e-12, atol=1.0e-30)
        assert np.allclose(res.grad, g_ref, rtol=1.0e-12, atol=1.0e-30)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(
    ("kernel", "kparams"),
    [
        ("laplace", {}),
        ("yukawa", {"kappa": 1.2}),
        ("helmholtz", {"helmholtz_k": 2.5}),
    ],
)
def test_n2000_clustered_subset_verification(
    dim: int, kernel: str, kparams: dict[str, object]
) -> None:
    """Verify ``N = 2000`` strongly clustered clouds on a target subset."""
    n = 2000
    src = _clustered_points(dim, n, seed=110 + dim)
    is_cplx = kernel == "helmholtz"
    q, _ = _make_densities(
        dim,
        n,
        is_complex=is_cplx,
        dtype=np.complex128 if is_cplx else np.float64,
        seed=115 + dim,
    )
    res = adaptive_fmm_eval(
        src,
        charges=q,
        kernel=kernel,  # type: ignore[arg-type]
        tol=1.0e-6,
        pg=2,
        config=AdaptiveTreeConfig(max_leaf_size=40, max_level=12),
        **kparams,  # type: ignore[arg-type]
    )
    assert res.grad is not None
    assert res.timing.max_depth >= 3

    # Verify both integer indexing and boolean mask target_indices on direct eval
    mask = np.zeros(n, dtype=bool)
    mask[::50] = True
    p_ref, g_ref = adaptive_direct_eval(
        src,
        charges=q,
        kernel=kernel,  # type: ignore[arg-type]
        pg=2,
        target_indices=mask,
        **kparams,  # type: ignore[arg-type]
    )
    assert g_ref is not None
    assert _rel_l2(res.pot[mask], p_ref) < 1.0e-5
    assert _rel_l2(res.grad[:, mask], g_ref) < 3.0e-5


# ---------------------------------------------------------------------------
# 5. Explicit dtype & Validity-Regime Guard Checks
# ---------------------------------------------------------------------------


def test_explicit_dtype_and_regime_validation() -> None:
    """Verify explicit ``dtype`` handling and out-of-regime 2D Helmholtz guard."""
    src2 = _uniform_points(2, 120, seed=121)
    q2 = np.ones(120, dtype=np.float64)

    # Explicit float32 / complex64 overrides on float64 inputs
    r_f32 = adaptive_fmm_eval(
        src2, charges=q2, kernel="laplace", tol=1.0e-4, dtype=np.float32
    )
    assert r_f32.pot.dtype == np.float32
    r_c64 = adaptive_fmm_eval(
        src2,
        charges=q2,
        kernel="helmholtz",
        helmholtz_k=2.0,
        tol=1.0e-4,
        dtype=np.complex64,
    )
    assert r_c64.pot.dtype == np.complex64

    # Invalid explicit dtypes rejected cleanly
    with pytest.raises(ValueError, match="dtype"):
        AdaptiveNativeFMM(src2, kernel="laplace", dtype=np.complex128)
    with pytest.raises(ValueError, match="dtype"):
        AdaptiveNativeFMM(src2, kernel="laplace", dtype=np.int32)
    with pytest.raises(ValueError, match="dtype"):
        AdaptiveNativeFMM(
            src2, kernel="helmholtz", helmholtz_k=1.0, dtype=np.int64
        )

    # 2D Helmholtz far beyond low/mid-kH Graf limit raises instead of silent error
    with pytest.raises(ValueError, match="WidebandHelmholtz2DFMM"):
        AdaptiveNativeFMM(
            src2,
            kernel="helmholtz",
            helmholtz_k=200.0,
            tol=1.0e-9,
            config=AdaptiveTreeConfig(max_leaf_size=16),
        ).evaluate(charges=q2)

    # Direct eval rejects unknown kernel and bad parameters cleanly
    with pytest.raises(ValueError, match="unknown kernel"):
        adaptive_direct_eval(src2, charges=q2, kernel="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="kappa"):
        adaptive_direct_eval(src2, charges=q2, kernel="yukawa", kappa=-1.0)
    with pytest.raises(ValueError, match="helmholtz"):
        adaptive_direct_eval(src2, charges=q2, kernel="helmholtz", helmholtz_k=0.0)
