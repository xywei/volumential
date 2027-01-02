# SPDX-License-Identifier: MIT
"""Verification tests for Wave G1 (Native DMK Parity) and Wave G3 (SOG/Pareto)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from volumential.dmk import (
    DMKBoxTreeSolver,
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    YukawaDMKKernel,
    make_box_dmk_solver,
    select_dmk_parameters,
)
from volumential.fmm.fast_volume_pareto import (
    FastSOGList1Engine,
    FastSOGVolumeFMM,
    VolumeOctree3D,
    pareto_native_c_available,
)
from volumential.fmm.list1_sog_table import (
    List1SOGConfig,
    build_list1_sog_table,
)
from volumential.fmm.near_field_selection import select_near_field_method
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info


def _manufactured_gaussian(
    pts: np.ndarray, *, kernel: str, param: float = 0.0, s: float = 0.14
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(f, u_exact, grad_exact)`` for a compactly supported Gaussian."""
    dim = pts.shape[0]
    r2 = np.sum(pts * pts, axis=0)
    u = np.exp(-0.5 * r2 / (s * s))
    lap_u = ((r2 / (s**4)) - (dim / (s * s))) * u
    if kernel == "laplace":
        f = -lap_u
    elif kernel == "yukawa":
        f = -lap_u + (param * param) * u
    elif kernel == "helmholtz":
        f = (-lap_u - (param * param) * u).astype(np.complex128)
        u = u.astype(np.complex128)
    else:
        raise ValueError(f"unsupported kernel {kernel!r}")
    grad = (-pts / (s * s)) * u[None, :]
    return f, u, grad


def _manufactured_periodic(
    pts: np.ndarray, *, extent: float, kernel: str, param: float = 0.0
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(f, u_exact, grad_exact)`` for a zero-mean periodic eigenmode."""
    dim = pts.shape[0]
    k_vec = np.zeros(dim, dtype=np.float64)
    k_vec[0] = 2.0 * math.pi / extent
    k_vec[1] = 2.0 * math.pi / extent
    k2 = float(np.dot(k_vec, k_vec))
    phase = k_vec @ pts
    u = np.cos(phase) + 0.5 * np.sin(phase)
    du_dphase = -np.sin(phase) + 0.5 * np.cos(phase)
    grad = k_vec[:, None] * du_dphase[None, :]
    if kernel == "laplace":
        f = k2 * u
    elif kernel == "yukawa":
        f = (k2 + param * param) * u
    elif kernel == "helmholtz":
        f = ((k2 - param * param) * u).astype(np.complex128)
        u = u.astype(np.complex128)
        grad = grad.astype(np.complex128)
    else:
        raise ValueError(f"unsupported kernel {kernel!r}")
    return f, u, grad


def _build_boxtree(queue, dim: int, q: int, level: int, *, adaptive: bool = False):
    """Build a uniform or 2:1-graded adaptive GL boxtree on ``[-1, 1]^dim``."""
    ctx = queue.context
    a, b = -1.0, 1.0
    mesh = (
        MeshGen2D(q, level, a=a, b=b, queue=queue)
        if dim == 2
        else MeshGen3D(q, level, a=a, b=b, queue=queue)
    )
    if adaptive:
        centers = mesh.get_cell_centers()
        dist = np.linalg.norm(centers, axis=1)
        mesh.update_mesh(
            -dist, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
        )
    pts_user = np.ascontiguousarray(mesh.get_q_points().T, dtype=np.float64)
    _, _, tree, trav = build_geometry_info(ctx, queue, dim, q, mesh, a=a, b=b)
    return tree, trav, pts_user


def _rel_inf(actual: np.ndarray, expected: np.ndarray) -> float:
    """Compute relative ``L_inf`` error."""
    denom = max(float(np.max(np.abs(expected))), 1e-30)
    return float(np.max(np.abs(actual - expected)) / denom)


# ---------------------------------------------------------------------------
# Wave G1: Native DMK Parity (gradient, periodic BCs, Helmholtz Box-DMK)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "level", "q", "s"), [(2, 3, 8, 0.16), (3, 3, 8, 0.18)]
)
@pytest.mark.parametrize(
    ("kernel_name", "param"), [("laplace", 0.0), ("yukawa", 2.5)]
)
def test_g1_box_dmk_native_gradient_uniform(
    fp64_queue,
    dim: int,
    level: int,
    q: int,
    s: float,
    kernel_name: str,
    param: float,
) -> None:
    """Native Box-DMK ``return_grad=True`` and ``evaluate_with_grad``."""
    tree, trav, pts = _build_boxtree(fp64_queue, dim, q, level)
    kern = (
        LaplaceDMKKernel(dim)
        if kernel_name == "laplace"
        else YukawaDMKKernel(dim, param)
    )
    f, u_ref, g_ref = _manufactured_gaussian(
        pts, kernel=kernel_name, param=param, s=s
    )

    solver = make_box_dmk_solver(
        fp64_queue, tree, kern, trav=trav, eps=1e-8, q_order=q, use_native_c=True
    )
    u, grad = solver.evaluate(f, return_grad=True)
    u2, grad2 = solver.evaluate_with_grad(f)

    assert grad.shape == (dim, f.size)
    np.testing.assert_allclose(u, u2, rtol=1e-13, atol=1e-14)
    np.testing.assert_allclose(grad, grad2, rtol=1e-13, atol=1e-14)
    assert _rel_inf(u, u_ref) < 5e-5
    assert _rel_inf(grad, g_ref) < 3e-4


def test_g1_box_dmk_native_gradient_adaptive_2d(fp64_queue) -> None:
    """Adaptive 2:1-graded 2D Box-DMK computes accurate potential and gradient."""
    tree, trav, pts = _build_boxtree(fp64_queue, 2, 6, 3, adaptive=True)
    f, u_ref, g_ref = _manufactured_gaussian(
        pts, kernel="yukawa", param=2.0, s=0.18
    )

    solver = make_box_dmk_solver(
        fp64_queue,
        tree,
        YukawaDMKKernel(2, 2.0),
        trav=trav,
        eps=1e-7,
        q_order=6,
        use_native_c=True,
    )
    u, grad = solver.evaluate_with_grad(f)
    assert _rel_inf(u, u_ref) < 5e-5
    assert _rel_inf(grad, g_ref) < 5e-4


@pytest.mark.parametrize("dim", [2, 3])
def test_g1_point_dmk_native_gradient(fp64_queue, dim: int) -> None:
    """Point-source ``DMKBoxTreeSolver.evaluate_with_grad`` matches direct sum."""
    q = 4 if dim == 2 else 3
    tree, trav, pts = _build_boxtree(fp64_queue, dim, q, 2)
    rng = np.random.default_rng(100 + dim)
    n_pts = pts.shape[1]
    charges = rng.standard_normal(n_pts).astype(np.float64)

    kern = YukawaDMKKernel(dim, 1.5)
    n_levs = int(np.max(tree.box_levels.get(fp64_queue))) + 1
    plan = select_dmk_parameters(
        dim, kern, float(tree.root_extent), n_levs, eps=1e-8
    )
    solver = DMKBoxTreeSolver(
        fp64_queue, tree, kern, plan, trav=trav, q_order=q, use_native_c=True
    )
    u, grad = solver.evaluate_with_grad(charges)

    u_ref = np.zeros(n_pts, dtype=np.float64)
    g_ref = np.zeros((dim, n_pts), dtype=np.float64)
    h_fd = 1e-6
    for i in range(n_pts):
        mask = np.arange(n_pts) != i
        dx = pts[:, i : i + 1] - pts[:, mask]
        q_m = charges[mask]
        u_ref[i] = float(np.dot(kern.eval_free_space(dx), q_m))
        for ax in range(dim):
            dx_p, dx_m = dx.copy(), dx.copy()
            dx_p[ax] += h_fd
            dx_m[ax] -= h_fd
            d_g = kern.eval_free_space(dx_p) - kern.eval_free_space(dx_m)
            g_ref[ax, i] = float(np.dot(d_g, q_m) / (2.0 * h_fd))
    assert _rel_inf(u, u_ref) < 1e-6
    assert _rel_inf(grad, g_ref) < 5e-5


@pytest.mark.parametrize(("dim", "level", "q"), [(2, 3, 6), (3, 2, 8)])
@pytest.mark.parametrize(
    ("kernel_name", "param"),
    [("laplace", 0.0), ("yukawa", 1.8), ("helmholtz", 1.3)],
)
def test_g1_periodic_box_dmk_pot_and_grad(
    fp64_queue, dim: int, level: int, q: int, kernel_name: str, param: float
) -> None:
    """Periodic Box-DMK (2D/3D, Laplace/Yukawa/Helmholtz) matches eigenmode."""
    tree, trav, pts = _build_boxtree(fp64_queue, dim, q, level)
    kern = (
        LaplaceDMKKernel(dim)
        if kernel_name == "laplace"
        else (
            YukawaDMKKernel(dim, param)
            if kernel_name == "yukawa"
            else HelmholtzDMKKernel(dim, param)
        )
    )
    f, u_ref, g_ref = _manufactured_periodic(
        pts, extent=2.0, kernel=kernel_name, param=param
    )

    solver = make_box_dmk_solver(
        fp64_queue,
        tree,
        kern,
        trav=trav,
        eps=1e-7,
        q_order=q,
        periodic=True,
        use_native_c=True,
    )
    u, grad = solver.evaluate_with_grad(f)
    assert _rel_inf(u, u_ref) < 5e-5
    assert _rel_inf(grad, g_ref) < 3e-4


@pytest.mark.parametrize(
    ("dim", "level", "q", "k", "s"), [(2, 3, 8, 3.0, 0.16), (3, 3, 8, 2.0, 0.18)]
)
def test_g1_helmholtz_free_space_box_dmk(
    fp64_queue, dim: int, level: int, q: int, k: float, s: float
) -> None:
    """Free-space Helmholtz Box-DMK (``kh <= 8``) matches Gaussian + grad."""
    tree, trav, pts = _build_boxtree(fp64_queue, dim, q, level)
    f, u_ref, g_ref = _manufactured_gaussian(
        pts, kernel="helmholtz", param=k, s=s
    )
    kern = HelmholtzDMKKernel(dim, k)
    solver = make_box_dmk_solver(
        fp64_queue, tree, kern, trav=trav, eps=1e-6, q_order=q, use_native_c=True
    )
    u, grad = solver.evaluate_with_grad(f)
    assert np.iscomplexobj(u) and np.iscomplexobj(grad)
    assert _rel_inf(u, u_ref) < 5e-5
    assert _rel_inf(grad, g_ref) < 5e-4


def test_g1_helmholtz_kh_guard(fp64_queue) -> None:
    """Helmholtz Box-DMK rejects ``k * h_leaf > 8.0`` with ValueError."""
    tree, trav, _ = _build_boxtree(fp64_queue, 2, 4, 1)  # h_leaf = 1.0
    with pytest.raises(ValueError, match=r"k \* h_leaf <= 8"):
        make_box_dmk_solver(
            fp64_queue,
            tree,
            HelmholtzDMKKernel(2, 9.5),
            trav=trav,
            eps=1e-6,
            q_order=4,
            use_native_c=True,
        )


# ---------------------------------------------------------------------------
# Wave G3: Yukawa Width Reuse, Helmholtz/2D Pareto FMM, Adaptive SOG
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
def test_g3_yukawa_parameter_independent_width_reuse(dim: int) -> None:
    """Yukawa SOG tables reuse unit-box Laplace ``alpha_k`` grid & 1D factors."""
    cfg_l = List1SOGConfig(
        quad_order=6, kernel="laplace", param=0.0, box_extent=1.0, tol=1e-8, dim=dim
    )
    cfg_1 = List1SOGConfig(
        quad_order=6, kernel="yukawa", param=1.5, box_extent=1.0, tol=1e-8, dim=dim
    )
    cfg_2 = List1SOGConfig(
        quad_order=6, kernel="yukawa", param=5.0, box_extent=1.0, tol=1e-8, dim=dim
    )
    t_lap = build_list1_sog_table(cfg_l)
    t_yk1 = build_list1_sog_table(cfg_1)
    t_yk2 = build_list1_sog_table(cfg_2)

    np.testing.assert_array_equal(
        t_lap.expansion.real_alphas, t_yk1.expansion.real_alphas
    )
    np.testing.assert_array_equal(
        t_yk1.expansion.real_alphas, t_yk2.expansion.real_alphas
    )
    assert t_yk1._real_group.e_blocks is t_lap._real_group.e_blocks
    assert t_yk2._real_group.e_blocks is t_lap._real_group.e_blocks
    assert t_yk1._real_group.o_blocks is t_lap._real_group.o_blocks
    pos = t_yk1.expansion.real_alphas > 0.0
    ratio = t_yk2.expansion.real_weights[pos] / t_yk1.expansion.real_weights[pos]
    expected = np.exp(
        -((5.0**2 - 1.5**2) / (4.0 * t_yk1.expansion.real_alphas[pos]))
    )
    np.testing.assert_allclose(ratio, expected, rtol=1e-13, atol=1e-15)

    e1 = FastSOGList1Engine(
        6, kernel="yukawa", kappa=1.5, box_extent=0.5, tol=1e-8, dim=dim
    )
    e2 = FastSOGList1Engine(
        6, kernel="yukawa", kappa=4.0, box_extent=0.5, tol=1e-8, dim=dim
    )
    np.testing.assert_array_equal(
        e1.unit_expansion.real_alphas, e2.unit_expansion.real_alphas
    )


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize(
    ("kernel_name", "param"),
    [("laplace", 0.0), ("yukawa", 2.2), ("helmholtz", 2.0)],
)
def test_g3_pareto_sog_fmm_2d_3d_and_helmholtz(
    dim: int, kernel_name: str, param: float
) -> None:
    """``FastSOGVolumeFMM`` supports 2D & 3D Laplace, Yukawa, and Helmholtz."""
    level, q = (2, 8) if dim == 2 else (2, 6)
    tree = VolumeOctree3D.uniform(level, domain=(-1.0, 1.0), dim=dim)
    pts, _ = tree.leaf_points_and_weights(q)
    f, u_ref, _ = _manufactured_gaussian(
        pts, kernel=kernel_name, param=param, s=0.18
    )

    backend = "c" if pareto_native_c_available() else "numpy"
    solver = FastSOGVolumeFMM(
        tree,
        quad_order=q,
        kernel=kernel_name,
        kappa=param,
        tol=1e-6,
        backend=backend,
    )
    u = solver.solve(f)
    assert u.shape == u_ref.shape
    assert _rel_inf(u, u_ref) < (5e-4 if dim == 3 else 5e-5)


@pytest.mark.parametrize("dim", [2, 3])
def test_g3_adaptive_sog_near_field_selection_and_accuracy(dim: int) -> None:
    """Adaptive 2:1 ``near_field='sog'`` selection & SOG adaptive accuracy."""
    choice = select_near_field_method(
        "yukawa",
        quad_order=6,
        dim=3,
        adaptive=False,
        solver="uniform",
        execution="c",
        near_field="sog",
    )
    assert choice.method == "sog"

    q = 8
    ctr_v = 0.20 if dim == 2 else 0.45
    ctr = np.full((dim, 1), ctr_v, dtype=np.float64)
    s_ref = 0.09 if dim == 2 else 0.07
    tree = VolumeOctree3D.adaptive_from_function(
        lambda x: np.exp(-np.sum((x - ctr) ** 2, axis=0) / (2.0 * s_ref**2)),
        quad_order=q,
        tol=1e-4 if dim == 2 else 1e-3,
        min_level=1,
        max_level=3 if dim == 2 else 2,
        domain=(-1.0, 1.0),
        dim=dim,
    )
    assert not tree.is_uniform
    pts, _ = tree.leaf_points_and_weights(q)
    f, u_ref, _ = _manufactured_gaussian(
        pts - ctr, kernel="yukawa", param=2.0, s=0.14 if dim == 2 else 0.11
    )

    backend = "c" if pareto_native_c_available() else "numpy"
    solver = FastSOGVolumeFMM(
        tree,
        quad_order=q,
        kernel="yukawa",
        kappa=2.0,
        tol=1e-6,
        backend=backend,
    )
    u = solver.solve(f)
    assert _rel_inf(u, u_ref) < (5e-4 if dim == 3 else 1e-4)

    cfg = List1SOGConfig(
        quad_order=q,
        kernel="yukawa",
        param=2.0,
        box_extent=1.0,
        tol=1e-6,
        dim=dim,
    )
    tbl = build_list1_sog_table(cfg)
    near_out = tbl.apply_adaptive_tree(
        tree, f.reshape(tree.n_leaves, q**dim), backend=backend
    )
    assert near_out.shape == (tree.n_leaves, q**dim)
    assert np.all(np.isfinite(near_out))
    assert float(np.max(np.abs(near_out))) > 0.0
    if dim == 2:
        # Exercise 2D Laplace non-unit adaptive cross-level log(h) scaling
        t2 = VolumeOctree3D.from_leaves(
            np.asarray([2, 2, 2, 2, 1, 1, 1], dtype=np.int32),
            np.asarray(
                [(0, 0), (0, 1), (1, 0), (1, 1), (0, 1), (1, 0), (1, 1)],
                dtype=np.int64,
            ),
            domain=(-0.5, 0.5),
            dim=2,
        )
        f2 = np.ones((t2.n_leaves, 36), dtype=np.float64)
        tbl_lap = build_list1_sog_table(
            List1SOGConfig(6, "laplace", 0.0, 1.0, 1e-8, dim=2)
        )
        u_sog = tbl_lap.apply_adaptive_tree(t2, f2, backend=backend)
        # Compare adaptive 2D Laplace (non-unit coarse h=0.5, fine h=0.25)
        # against a uniform level-2 reference on the same [-0.5, 0.5]^2 domain
        # (exercises exact cross-level log(h)/(2*pi) correction!).
        t2_uni = VolumeOctree3D.uniform(2, domain=(-0.5, 0.5), dim=2)
        f2_uni = np.ones((t2_uni.n_leaves, 36), dtype=np.float64)
        u_uni = FastSOGVolumeFMM(
            t2_uni, quad_order=6, kernel="laplace", tol=1e-8, backend=backend
        ).solve(f2_uni)
        slv_lap = FastSOGVolumeFMM(
            t2, quad_order=6, kernel="laplace", tol=1e-8, backend=backend
        )
        u_full = slv_lap.solve(f2)
        assert float(np.max(np.abs(u_sog))) > 0.0
        # Level-2 leaf (1, 1) (idx 6 in level-sorted t2, idx 5 in t2_uni)
        # touches all 6 other leaves of t2 (3 fine + 3 coarse), so List-1 == full
        assert _rel_inf(u_full[6], u_uni[5]) < 1e-6
        assert _rel_inf(u_sog[6], u_uni[5]) < 1e-6
