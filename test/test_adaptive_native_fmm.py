# SPDX-License-Identifier: MIT
"""Deterministic unit, accuracy, and C-vs-NumPy parity tests for
:mod:`volumential.fmm.adaptive_native_fmm`.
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


def _clustered_points(dim: int, n: int, *, seed: int = 0) -> np.ndarray:
    """Generate a sharply clustered multi-Gaussian point cloud ``(dim, n)``."""
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-1.0, 1.0, (dim, 5))
    sigmas = (0.01, 0.025, 0.05, 0.12, 0.25)
    chunks: list[np.ndarray] = []
    for k in range(5):
        cnt = n // 5 if k < 4 else n - 4 * (n // 5)
        chunks.append(centers[:, k : k + 1] + rng.normal(0.0, sigmas[k], (dim, cnt)))
    return np.ascontiguousarray(np.hstack(chunks), dtype=np.float64)


def _curved_surface_3d(n: int, *, seed: int = 0) -> np.ndarray:
    """Generate points on a wavy torus surface (empty interior, deeply adaptive)."""
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.0, 2.0 * np.pi, n)
    v = rng.uniform(0.0, 2.0 * np.pi, n)
    r_minor = 0.32 + 0.06 * np.sin(3.0 * u) * np.cos(2.0 * v)
    r_major = 1.0 + r_minor * np.cos(v)
    x = r_major * np.cos(u)
    y = r_major * np.sin(u)
    z = r_minor * np.sin(v)
    return np.ascontiguousarray(np.vstack((x, y, z)), dtype=np.float64)


def _rel_linf(a: np.ndarray, b: np.ndarray) -> float:
    """Return relative L-infinity error ``||a - b||_inf / max(||b||_inf, 1e-30)``."""
    denom = float(np.max(np.abs(b)))
    return float(np.max(np.abs(a - b))) / max(denom, 1.0e-30)


def _rel_l2(a: np.ndarray, b: np.ndarray) -> float:
    """Return relative L2 error ``||a - b||_2 / max(||b||_2, 1e-30)``."""
    denom = float(np.linalg.norm(b))
    return float(np.linalg.norm(a - b)) / max(denom, 1.0e-30)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("same_src_tgt", [True, False])
@pytest.mark.parametrize("backend", ["c", "numpy"])
def test_adaptive_list1234_exact_completeness(
    dim: int, same_src_tgt: bool, backend: str
) -> None:
    """Every ``(target, source)`` pair is covered exactly once by Lists 1--4."""
    if backend == "c" and not adaptive_native_c_available():
        pytest.skip("C99 compiler unavailable")

    src = _clustered_points(dim, 260, seed=100 + dim)
    tgt = None if same_src_tgt else _clustered_points(dim, 210, seed=200 + dim)
    tree = build_adaptive_tree(
        src,
        tgt,
        max_leaf_size=10,
        max_level=12,
        backend=backend,  # type: ignore[arg-type]
    )
    assert tree.max_depth >= 4
    assert tree.list1_boxes.size > 0
    assert tree.list2_boxes.size > 0
    assert tree.list3_boxes.size > 0
    assert tree.list4_boxes.size > 0

    covered = np.zeros((tree.n_tgt, tree.n_src), dtype=np.int32)
    for b in range(tree.n_boxes):
        t0, t1 = int(tree.tgt_start[b]), int(tree.tgt_end[b])
        if t1 <= t0:
            continue
        for offs, boxes in (
            (tree.list1_offsets, tree.list1_boxes),
            (tree.list2_offsets, tree.list2_boxes),
            (tree.list3_offsets, tree.list3_boxes),
            (tree.list4_offsets, tree.list4_boxes),
        ):
            for k in range(int(offs[b]), int(offs[b + 1])):
                sb = int(boxes[k])
                s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                covered[t0:t1, s0:s1] += 1

    assert int(covered.min()) == 1
    assert int(covered.max()) == 1


@pytest.mark.parametrize(
    ("kernel", "kappa", "helm_k", "tol"),
    [
        ("laplace", 0.0, 0.0, 1.0e-9),
        ("yukawa", 2.2, 0.0, 1.0e-9),
        ("helmholtz", 0.0, 2.8 + 0.15j, 1.0e-9),
        ("helmholtz", 0.0, 4.0, 1.0e-6),
    ],
)
def test_2d_adaptive_kernels_chg_dip_nd_pg2_c_vs_numpy(
    kernel: str, kappa: float, helm_k: complex, tol: float
) -> None:
    """Verify 2D Laplace, Yukawa, and Helmholtz (charges+dipoles, nd=2, pg=2,
    ``sources != targets``, pure M2P/P2L, and C vs NumPy parity).
    """
    rng = np.random.default_rng(77)
    src = _clustered_points(2, 180, seed=11)
    tgt = _clustered_points(2, 140, seed=12)
    if kernel == "helmholtz":
        q = rng.normal(size=(2, 180)) + 1j * rng.normal(size=(2, 180))
        dip = rng.normal(size=(2, 2, 180)) + 1j * rng.normal(size=(2, 2, 180))
    else:
        q = rng.normal(size=(2, 180))
        dip = rng.normal(size=(2, 2, 180))

    p_ref, g_ref = adaptive_direct_eval(
        src,
        targets=tgt,
        charges=q,
        dipoles=dip,
        kernel=kernel,  # type: ignore[arg-type]
        kappa=kappa,
        helmholtz_k=helm_k,
        pg=2,
        backend="numpy",
    )
    assert g_ref is not None

    cfg_np = AdaptiveTreeConfig(max_leaf_size=14, max_level=10, backend="numpy")
    res_np = AdaptiveNativeFMM(
        src,
        tgt,
        kernel=kernel,  # type: ignore[arg-type]
        tol=tol,
        kappa=kappa,
        helmholtz_k=helm_k,
        config=cfg_np,
    ).evaluate(
        charges=q, dipoles=dip, pg=2, list3_p2p_threshold=0, list4_p2p_threshold=0
    )
    assert res_np.grad is not None
    assert res_np.pot.shape == (2, 140)
    assert res_np.grad.shape == (2, 2, 140)
    assert _rel_linf(res_np.pot, p_ref) < 10.0 * tol
    assert _rel_linf(res_np.grad, g_ref) < 20.0 * tol

    if adaptive_native_c_available():
        p_ref_c, g_ref_c = adaptive_direct_eval(
            src,
            targets=tgt,
            charges=q,
            dipoles=dip,
            kernel=kernel,  # type: ignore[arg-type]
            kappa=kappa,
            helmholtz_k=helm_k,
            pg=2,
            backend="c",
        )
        assert g_ref_c is not None
        assert _rel_linf(p_ref_c, p_ref) < 1.0e-12
        assert _rel_linf(g_ref_c, g_ref) < 1.0e-12

        cfg_c = AdaptiveTreeConfig(max_leaf_size=14, max_level=10, backend="c")
        res_c = AdaptiveNativeFMM(
            src,
            tgt,
            kernel=kernel,  # type: ignore[arg-type]
            tol=tol,
            kappa=kappa,
            helmholtz_k=helm_k,
            config=cfg_c,
        ).evaluate(
            charges=q,
            dipoles=dip,
            pg=2,
            list3_p2p_threshold=0,
            list4_p2p_threshold=0,
        )
        assert res_c.grad is not None
        assert _rel_linf(res_c.pot, res_np.pot) < 1.0e-12
        assert _rel_linf(res_c.grad, res_np.grad) < 1.0e-12


@pytest.mark.parametrize(
    ("kernel", "kappa", "tol"),
    [
        ("laplace", 0.0, 1.0e-6),
        ("laplace", 0.0, 1.0e-9),
        ("yukawa", 1.7, 1.0e-6),
    ],
)
def test_3d_adaptive_kernels_chg_dip_nd_pg2_c_vs_numpy(
    kernel: str, kappa: float, tol: float
) -> None:
    """Verify 3D Laplace & Yukawa on clustered point clouds with charges +
    dipoles, ``nd = 2``, ``pg = 2``, ``sources != targets``, pure List-3/4,
    and C vs NumPy parity.
    """
    rng = np.random.default_rng(91)
    src = _clustered_points(3, 180, seed=31)
    tgt = _clustered_points(3, 140, seed=32)
    q = rng.normal(size=(2, 180))
    dip = rng.normal(size=(2, 3, 180))

    p_ref, g_ref = adaptive_direct_eval(
        src,
        targets=tgt,
        charges=q,
        dipoles=dip,
        kernel=kernel,  # type: ignore[arg-type]
        kappa=kappa,
        pg=2,
        backend="numpy",
    )
    assert g_ref is not None

    if tol >= 1.0e-6 or not adaptive_native_c_available():
        cfg_np = AdaptiveTreeConfig(max_leaf_size=16, max_level=10, backend="numpy")
        res_np = AdaptiveNativeFMM(
            src,
            tgt,
            kernel=kernel,  # type: ignore[arg-type]
            tol=tol,
            kappa=kappa,
            config=cfg_np,
        ).evaluate(
            charges=q,
            dipoles=dip,
            pg=2,
            list3_p2p_threshold=0,
            list4_p2p_threshold=0,
        )
        assert res_np.grad is not None
        assert _rel_l2(res_np.pot, p_ref) < 5.0 * tol
        assert _rel_l2(res_np.grad, g_ref) < 10.0 * tol
    else:
        res_np = None

    if adaptive_native_c_available():
        cfg_c = AdaptiveTreeConfig(max_leaf_size=16, max_level=10, backend="c")
        res_c = AdaptiveNativeFMM(
            src,
            tgt,
            kernel=kernel,  # type: ignore[arg-type]
            tol=tol,
            kappa=kappa,
            config=cfg_c,
        ).evaluate(
            charges=q,
            dipoles=dip,
            pg=2,
            list3_p2p_threshold=0,
            list4_p2p_threshold=0,
        )
        assert res_c.grad is not None
        assert _rel_l2(res_c.pot, p_ref) < 5.0 * tol
        assert _rel_l2(res_c.grad, g_ref) < 10.0 * tol
        if res_np is not None:
            assert res_np.grad is not None
            assert _rel_linf(res_c.pot, res_np.pot) < 1.0e-12
            assert _rel_linf(res_c.grad, res_np.grad) < 1.0e-12


@pytest.mark.parametrize("kernel,kappa", [("laplace", 0.0), ("yukawa", 1.5)])
@pytest.mark.parametrize("pg", [1, 2])
def test_3d_z_axis_vertical_line_targets_immune(
    kernel: str, kappa: float, pg: int
) -> None:
    """Targets placed directly on vertical z-lines through box centers
    (``x == cx, y == cy``) must evaluate cleanly with zero NaN or accuracy loss
    for both ``pg = 1`` and ``pg = 2`` (immune to spherical-coordinate
    ``sin(theta) == 0`` defects).
    """
    rng = np.random.default_rng(55)
    src = _clustered_points(3, 360, seed=56)
    base_tree = build_adaptive_tree(src, max_leaf_size=20, max_level=8)

    # Construct targets directly on vertical z-lines through leaf box centers,
    # including exact box centers (r == 0) and shifted +/-dz along the z-axis!
    c_leaves = base_tree.centers[base_tree.leaf_boxes[:24]]
    dz_offsets = np.array([0.0, 0.02, -0.02, 0.15, -0.15, 0.45, -0.45])
    tgt_list = []
    for c in c_leaves:
        for dz in dz_offsets:
            tgt_list.append([c[0], c[1], c[2] + dz])
    tgt = np.ascontiguousarray(np.asarray(tgt_list, dtype=np.float64).T)

    q = rng.normal(size=src.shape[1])
    dip = rng.normal(size=src.shape)

    p_ref, g_ref = adaptive_direct_eval(
        src,
        targets=tgt,
        charges=q,
        dipoles=dip,
        kernel=kernel,
        kappa=kappa,
        pg=pg,  # type: ignore[arg-type]
    )
    res = adaptive_fmm_eval(
        src,
        targets=tgt,
        charges=q,
        dipoles=dip,
        kernel=kernel,  # type: ignore[arg-type]
        tol=1.0e-9,
        kappa=kappa,
        pg=pg,
        config=AdaptiveTreeConfig(max_leaf_size=20, max_level=8),
    )
    assert np.all(np.isfinite(res.pot))
    assert _rel_linf(res.pot, p_ref) < 5.0e-8
    if pg == 2:
        assert res.grad is not None and g_ref is not None
        assert np.all(np.isfinite(res.grad))
        assert _rel_linf(res.grad, g_ref) < 5.0e-8


def test_3d_curved_surface_self_interaction_and_layouts() -> None:
    """Verify curved surface empty-interior adaptive octree, ``sources == targets``,
    both ``green`` and ``raw`` normalizations, and ``Nxd`` layout handling.
    """
    rng = np.random.default_rng(303)
    src = _curved_surface_3d(420, seed=304)
    q = rng.normal(size=420)

    for norm in ("green", "raw"):
        p_ref, _ = adaptive_direct_eval(
            src,
            charges=q,
            kernel="laplace",
            normalization=norm,  # type: ignore[arg-type]
        )
        res = adaptive_fmm_eval(
            src.T,
            charges=q,
            kernel="laplace",
            tol=1.0e-6,
            normalization=norm,  # type: ignore[arg-type]
            layout="Nxd",
            config=AdaptiveTreeConfig(max_leaf_size=24),
        )
        assert res.pot.shape == (420,)
        assert res.grad is None
        assert res.timing.max_depth >= 3
        assert _rel_linf(res.pot, p_ref) < 5.0e-6


def test_charges_only_and_dipoles_only_modes() -> None:
    """Verify charges-only and dipoles-only evaluations in 2D and 3D."""
    rng = np.random.default_rng(404)
    for dim in (2, 3):
        src = _clustered_points(dim, 200, seed=400 + dim)
        q = rng.normal(size=200)
        dip = rng.normal(size=(dim, 200))
        fmm = AdaptiveNativeFMM(
            src,
            kernel="laplace",
            tol=1.0e-6,
            config=AdaptiveTreeConfig(max_leaf_size=16),
        )
        # Charges only
        p_q, g_q = adaptive_direct_eval(src, charges=q, pg=2)
        r_q = fmm.evaluate(charges=q, pg=2)
        assert r_q.grad is not None and g_q is not None
        assert _rel_l2(r_q.pot, p_q) < 5.0e-6
        assert _rel_l2(r_q.grad, g_q) < 1.0e-5
        # Dipoles only (reusing same AdaptiveNativeFMM tree!)
        p_d, g_d = adaptive_direct_eval(src, dipoles=dip, pg=2)
        r_d = fmm.evaluate(dipoles=dip, pg=2)
        assert r_d.grad is not None and g_d is not None
        assert _rel_l2(r_d.pot, p_d) < 5.0e-6
        assert _rel_l2(r_d.grad, g_d) < 1.0e-5


def test_flat_arena_memory_budget_and_validation() -> None:
    """Verify explicit flat C arena memory budget raises ``MemoryError`` and
    invalid inputs raise clear ``ValueError`` exceptions.
    """
    src = _clustered_points(3, 500, seed=505)
    if adaptive_native_c_available():
        with pytest.raises(MemoryError):
            build_adaptive_tree(
                src, max_leaf_size=8, max_memory_bytes=1024, backend="c"
            )

    with pytest.raises(ValueError, match="at least one of charges or dipoles"):
        adaptive_fmm_eval(src)
    with pytest.raises(ValueError, match="helmholtz"):
        AdaptiveNativeFMM(src, kernel="helmholtz", helmholtz_k=1.0)
    with pytest.raises(ValueError, match="kappa"):
        AdaptiveNativeFMM(src, kernel="yukawa", kappa=0.0)
    with pytest.raises(ValueError, match="pg"):
        AdaptiveNativeFMM(src).evaluate(charges=np.ones(500), pg=3)
