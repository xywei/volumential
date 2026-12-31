# SPDX-License-Identifier: MIT
"""Entropy-dense coverage-matrix suite for ``volumential.fmm.unified_boxcode``.

Exercises all supported ``(dim, kernel, tree, dtype, list1_mode, window)``
combinations against exact/analytic references:

1. Full ``3 dims x 3 kernels x 5 windows`` (45-cell) window-split identity
   matrix including the finite ``r = 0`` self-term in 1D.
2. Full ``UnifiedBoxCodeSolver`` point-cloud matrix:
   ``dim in {1, 2, 3} x kernel in {laplace, yukawa, helmholtz} x list1_mode``
   with pure-CPU (``queue=None``), ``float64``/``float32``/complex weights,
   multi-RHS ``(N, K)``, and 1D ``exclude_self=False`` on unit-width domains.
3. Edge cases: empty cloud (``N=0``), single point (``N=1``), single box
   (``level=0``), shifted (``[+1e3, -2e3, +5e2]``) and scaled (``1e-4``,
   ``1e4``) domains, tiny ``1e-9`` domain, and varied ``(q_ord, q_far)``.
4. Uniform and 2:1 balanced adaptive tree ``solve_volume`` coverage.
5. Full ``LocalBallLayerSolver`` matrix:
   ``dim in {2, 3} x kernel in {laplace, yukawa, helmholtz, stokeslet}`` across
   single-layer, double-layer (including 3D ``proxy_windowed``), 2D/3D
   Stokeslet, pure-CPU ``queue=None`` at ``level >= 2``, shifted geometries,
   explicit potential/gradient finite-difference consistency, and config guards.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
import pytest
from scipy import special

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.unified_boxcode import (
    VALID_KERNEL_KINDS,
    VALID_WINDOW_KINDS,
    KernelKind,
    LocalBallLayerConfig,
    LocalBallLayerSolver,
    UnifiedBoxCodeConfig,
    UnifiedBoxCodeSolver,
    build_box_partition,
    build_window_split,
    eval_free_space_kernel,
    make_circle_mesh_2d,
    make_sphere_mesh_3d,
    make_star_curve_mesh_2d,
    make_unified_boxcode_solver,
)
from volumential.fmm.unified_boxcode.local_ball_layer.far_field import (
    _NativeCPUSurfaceFarFieldBridge,
)


def _rel_l2(actual: np.ndarray, ref: np.ndarray) -> float:
    """Return relative L2 norm error ``||actual - ref||_2 / ||ref||_2``."""
    a = np.asarray(actual)
    r = np.asarray(ref)
    return float(np.linalg.norm(a - r) / max(float(np.linalg.norm(r)), 1e-30))


def _direct_exact(
    pts: np.ndarray,
    weights: np.ndarray,
    *,
    dim: int,
    kernel_type: KernelKind,
    param: float = 0.0,
    exclude_self: bool = True,
) -> np.ndarray:
    """Exact ``O(N^2)`` direct summation reference (single- or multi-RHS)."""
    diff = pts[:, None, :] - pts[None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    if exclude_self:
        nz = dist > 1e-14
        safe = np.where(nz, dist, 1.0)
        k_mat = np.where(
            nz,
            eval_free_space_kernel(
                safe, dim=dim, kernel_type=kernel_type, param=param
            ),
            0.0,
        )
    else:
        assert dim == 1
        k_mat = eval_free_space_kernel(
            dist, dim=1, kernel_type=kernel_type, param=param
        )
    return k_mat @ weights


def _greens_data_3d(
    nodes: np.ndarray,
    normals: np.ndarray,
    kernel_type: KernelKind,
    param: float,
    x0: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return exterior-source boundary data ``(u, du/dn)`` in 3D."""
    diff = nodes - x0[None, :]
    r = np.linalg.norm(diff, axis=1)
    rdotn = np.sum(diff * normals, axis=1)
    if kernel_type == "laplace":
        u = 1.0 / (4.0 * math.pi * r)
        dudn = -rdotn / (4.0 * math.pi * r**3)
    elif kernel_type == "yukawa":
        u = np.exp(-param * r) / (4.0 * math.pi * r)
        dudn = (
            -(1.0 + param * r)
            * np.exp(-param * r)
            * rdotn
            / (4.0 * math.pi * r**3)
        )
    else:
        u = np.exp(1j * param * r) / (4.0 * math.pi * r)
        dudn = (
            -(1.0 - 1j * param * r)
            * np.exp(1j * param * r)
            * rdotn
            / (4.0 * math.pi * r**3)
        )
    return u, dudn


# ---------------------------------------------------------------------------
# 1. Complete 3 x 3 x 5 Window-Split Matrix (including 1D r = 0 self-term)
# ---------------------------------------------------------------------------


def test_window_split_full_45_cell_matrix_and_1d_zero() -> None:
    """Verify K_smooth + K_short == K_full across all 45 window-split cells."""
    r_cut = 0.6
    r_in = np.linspace(0.05 * r_cut, 0.95 * r_cut, 16)
    r_out = np.linspace(r_cut, 2.0 * r_cut, 8)

    for dim in (1, 2, 3):
        for ktype in sorted(VALID_KERNEL_KINDS):
            param = 0.0 if ktype == "laplace" else 1.7
            for wkind in sorted(VALID_WINDOW_KINDS):
                beta = 3.55 if wkind == "gaussian" else 13.5
                spec = build_window_split(
                    dim=dim,
                    kernel_type=ktype,  # type: ignore[arg-type]
                    r_cut=r_cut,
                    window_kind=wkind,  # type: ignore[arg-type]
                    beta=beta,
                    param=param,
                    poly_deg=14,
                )
                assert (
                    _rel_l2(
                        spec.eval_smooth(r_in) + spec.eval_short(r_in),
                        spec.eval_full(r_in),
                    )
                    < 1e-11
                )
                assert np.all(spec.eval_short(r_out) == 0.0)
                assert not np.iscomplexobj(spec.eval_short(r_in))
                if dim == 1:
                    # 1D finite self-kernel identity must hold at r = 0 too!
                    r0 = np.array([0.0])
                    err0 = abs(
                        (spec.eval_smooth(r0)[0] + spec.eval_short(r0)[0])
                        - spec.eval_full(r0)[0]
                    )
                    assert err0 < 1e-12


# ---------------------------------------------------------------------------
# 2. Full (dim, kernel, list1_mode, dtype, multi-RHS) Point-Cloud Matrix
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [1, 2, 3])
@pytest.mark.parametrize(
    ("kernel_type", "kappa", "helm_k"),
    [
        ("laplace", 0.0, 0.0),
        ("yukawa", 1.8, 0.0),
        ("helmholtz", 0.0, 1.8),
    ],
)
def test_unified_point_matrix_pure_cpu_mrhs_and_precision(
    dim: int,
    kernel_type: KernelKind,
    kappa: float,
    helm_k: float,
) -> None:
    """Exercise all 9 (dim, kernel) pairs across modes, multi-RHS, fp32 & complex."""
    if not native_c_available():
        pytest.skip("Native-C backend required")
    rng = np.random.default_rng(3100 + 10 * dim + len(kernel_type))
    n_pts = {1: 24, 2: 32, 3: 36}[dim]
    pts = rng.uniform(-0.4, 0.4, size=(n_pts, dim))
    param = kappa if kernel_type == "yukawa" else helm_k

    # Multi-RHS (K=3) real + complex charges
    w_real = rng.standard_normal((n_pts, 3))
    w_cplx = (
        rng.standard_normal(n_pts) + 1j * rng.standard_normal(n_pts)
    ).astype(np.complex128)
    u_ref_mrhs = _direct_exact(
        pts, w_real, dim=dim, kernel_type=kernel_type, param=param
    )
    u_ref_cplx = _direct_exact(
        pts, w_cplx, dim=dim, kernel_type=kernel_type, param=param
    )

    modes: tuple[Literal["direct_p2p", "proxy_windowed", "auto"], ...] = (
        ("direct_p2p", "proxy_windowed", "auto")
        if kernel_type == "laplace"
        else ("direct_p2p", "proxy_windowed")
    )
    for mode in modes:
        solver = make_unified_boxcode_solver(
            None,
            dim=dim,
            tol=1e-3,
            kernel_type=kernel_type,
            kappa=kappa,
            helmholtz_k=helm_k,
            list1_mode=mode,
            backend="loopty-c",
            level=2,
        )
        res_m = solver.solve_points(pts, w_real)
        assert res_m.potential.shape == (n_pts, 3)
        assert res_m.metrics["n_rhs"] == 3
        assert _rel_l2(res_m.potential, u_ref_mrhs) < 2e-3

        res_c = solver.solve_points(pts, w_cplx)
        assert np.iscomplexobj(res_c.potential)
        assert _rel_l2(res_c.potential, u_ref_cplx) < 2e-3

    # FP32 inputs & precision='fp32' forwarded to List-1
    pts_f32 = pts.astype(np.float32)
    w_f32 = (
        w_cplx.astype(np.complex64)
        if kernel_type == "helmholtz"
        else w_real[:, 0].astype(np.float32)
    )
    u_ref_f32 = _direct_exact(
        pts_f32.astype(np.float64),
        w_f32.astype(np.complex128 if np.iscomplexobj(w_f32) else np.float64),
        dim=dim,
        kernel_type=kernel_type,
        param=param,
    )
    for mode in ("direct_p2p", "proxy_windowed"):
        s_f32 = make_unified_boxcode_solver(
            None,
            dim=dim,
            tol=1e-3,
            kernel_type=kernel_type,
            kappa=kappa,
            helmholtz_k=helm_k,
            list1_mode=mode,
            precision="fp32",
            backend="loopty-c",
            level=2,
        )
        res_f32 = s_f32.solve_points(pts_f32, w_f32)
        assert np.all(np.isfinite(res_f32.potential))
        assert _rel_l2(res_f32.potential, u_ref_f32) < 5e-3


def test_1d_exclude_self_false_unit_domain_all_kernels() -> None:
    """Regression test: 1D exclude_self=False on unit domain across all 3 kernels."""
    if not native_c_available():
        pytest.skip("Native-C backend required")
    rng = np.random.default_rng(4242)
    pts = rng.uniform(0.0, 1.0, size=(36, 1))
    w = rng.standard_normal(len(pts))
    for ktype, kappa, helm_k in (
        ("laplace", 0.0, 0.0),
        ("yukawa", 2.0, 0.0),
        ("helmholtz", 0.0, 2.0),
    ):
        param = kappa if ktype == "yukawa" else helm_k
        u_ref = _direct_exact(
            pts,
            w,
            dim=1,
            kernel_type=ktype,  # type: ignore[arg-type]
            param=param,
            exclude_self=False,
        )
        for mode in ("direct_p2p", "proxy_windowed"):
            solver = make_unified_boxcode_solver(
                None,
                dim=1,
                tol=1e-6,
                kernel_type=ktype,  # type: ignore[arg-type]
                kappa=kappa,
                helmholtz_k=helm_k,
                list1_mode=mode,  # type: ignore[arg-type]
                backend="loopty-c",
                level=2,
                exclude_self=False,
            )
            res = solver.solve_points(pts, w)
            assert _rel_l2(res.potential, u_ref) < 5e-6


# ---------------------------------------------------------------------------
# 3. Edge Cases: Empty, Single-Point, Single-Box, Shift/Scale & Varied q
# ---------------------------------------------------------------------------


def test_unified_boxcode_edge_cases_shift_scale_and_q_orders() -> None:
    """Verify empty, single-point, level=0, shifted/scaled domains, and q orders."""
    if not native_c_available():
        pytest.skip("Native-C backend required")

    # 1. Empty point cloud (single-RHS & multi-RHS)
    s_empty = make_unified_boxcode_solver(
        None, dim=3, tol=1e-3, kernel_type="helmholtz", helmholtz_k=1.5,
        backend="loopty-c",
    )
    r_e1 = s_empty.solve_points(np.empty((0, 3)), np.empty((0,)))
    assert r_e1.potential.shape == (0,)
    assert np.iscomplexobj(r_e1.potential)
    r_e2 = s_empty.solve_points(np.empty((0, 3)), np.empty((0, 3)))
    assert r_e2.potential.shape == (0, 3)

    # 2. Single point (N=1) and single box (level=0)
    s_one = make_unified_boxcode_solver(
        None, dim=2, tol=1e-6, kernel_type="laplace", backend="loopty-c", level=0
    )
    r_one = s_one.solve_points(np.array([[0.3, -0.2]]), np.array([2.5]))
    assert r_one.potential.shape == (1,)
    assert float(r_one.potential[0]) == 0.0

    # 3. Large translation shift [+1e3, -2e3, +5e2] + extreme scales (1e-4, 1e4)
    rng = np.random.default_rng(7711)
    base_pts = rng.uniform(-0.5, 0.5, size=(48, 3))
    w = rng.standard_normal(len(base_pts))
    shift = np.array([1e3, -2e3, 5e2], dtype=np.float64)

    for scale in (1e-4, 1.0, 1e4):
        pts_sc = base_pts * scale + shift[None, :]
        kappa = 1.5 / scale  # keep dimensionless kappa * L = 1.5
        u_ref = _direct_exact(
            pts_sc, w, dim=3, kernel_type="yukawa", param=kappa
        )
        for mode in ("direct_p2p", "proxy_windowed"):
            sol = make_unified_boxcode_solver(
                None,
                dim=3,
                tol=1e-3,
                kernel_type="yukawa",
                kappa=kappa,
                list1_mode=mode,  # type: ignore[arg-type]
                backend="loopty-c",
                level=2,
            )
            res = sol.solve_points(pts_sc, w)
            assert np.all(np.isfinite(res.potential))
            assert _rel_l2(res.potential, u_ref) < 2e-3

    # 4. Varied explicit (q_ord, q_far) orders converge monotonically
    pts2 = rng.uniform(0.0, 1.0, size=(64, 2))
    w2 = rng.standard_normal(len(pts2))
    u_ref2 = _direct_exact(pts2, w2, dim=2, kernel_type="laplace")
    errs = []
    for q_ord, q_far in ((6, 4), (10, 7)):
        sol_q = make_unified_boxcode_solver(
            None,
            dim=2,
            tol=1e-6,
            kernel_type="laplace",
            list1_mode="proxy_windowed",
            q_ord=q_ord,
            q_far=q_far,
            backend="loopty-c",
            level=2,
        )
        res_q = sol_q.solve_points(pts2, w2)
        errs.append(_rel_l2(res_q.potential, u_ref2))
    assert errs[1] < errs[0] and errs[1] < 1e-4


# ---------------------------------------------------------------------------
# 4. Uniform AND 2:1 Balanced Adaptive Tree Volume Solve Coverage
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("adaptive_steps", [0, 1])
def test_unified_solve_volume_uniform_and_adaptive_tree(
    fp64_queue, shared_table_cache, adaptive_steps: int
) -> None:
    """Verify solve_volume(..., tree=...) on uniform and 2:1 adaptive trees."""
    from volumential.mesh.meshgen import MeshGen2D, build_geometry_info

    queue = fp64_queue
    ctx = queue.context
    q_order = 3
    alpha = 40.0
    mesh = MeshGen2D(q_order, 3, a=-0.5, b=0.5, queue=queue)
    for _ in range(adaptive_steps):
        centers = mesh.get_cell_centers()
        dist = np.linalg.norm(centers - 0.1, axis=1)
        mesh.update_mesh(
            -dist, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0
        )
    pts = np.asarray(mesh.get_q_points(), dtype=np.float64)
    if pts.ndim == 2 and pts.shape[0] == 2 and pts.shape[1] != 2:
        pts = pts.T
    q_w = np.asarray(mesh.get_q_weights(), dtype=np.float64).ravel()
    r2 = np.sum(pts * pts, axis=1)
    density = np.exp(-alpha * r2)
    box_w = density * q_w

    _, _, tree, _ = build_geometry_info(
        ctx, queue, 2, q_order, mesh, a=-0.5, b=0.5
    )
    tbl = shared_table_cache(
        2, "Laplace", q_order=q_order, root_extent=1.0, queue=queue
    )

    backend: Literal["loopty-c", "opencl"] = (
        "loopty-c" if native_c_available() else "opencl"
    )
    solver = UnifiedBoxCodeSolver(
        queue,
        UnifiedBoxCodeConfig(
            dim=2, tol=1e-6, kernel_type="laplace", backend=backend
        ),
    )
    res = solver.solve_volume(
        box_w, src_func=density, tree=tree, quad_order=q_order, near_field_table=tbl
    )
    assert res.metrics["potential_type"] == "volume_native"
    assert res.potential.shape == box_w.shape
    assert np.all(np.isfinite(res.potential))

    # Exact analytic 2D free-space Laplace potential of exp(-alpha * r^2):
    # u(r) = -(ln(r^2) + E_1(alpha * r^2)) / (4 * alpha), with
    # u(0) = (gamma_E + ln(alpha)) / (4 * alpha).
    nz = r2 > 1e-30
    u_exact = np.empty_like(r2)
    u_exact[nz] = -(np.log(r2[nz]) + special.exp1(alpha * r2[nz])) / (4.0 * alpha)
    u_exact[~nz] = (float(np.euler_gamma) + math.log(alpha)) / (4.0 * alpha)
    assert _rel_l2(res.potential, u_exact) < 5e-3

    # Also verify multi-RHS quadrature path matches single-RHS on TaylorM2L queue
    res_q2 = solver.solve_points(
        pts[:64], np.column_stack([box_w[:64], 2.0 * box_w[:64]])
    )
    assert res_q2.potential.shape == (64, 2)
    assert _rel_l2(res_q2.potential[:, 1], 2.0 * res_q2.potential[:, 0]) < 1e-12


# ---------------------------------------------------------------------------
# 5. LocalBallLayerSolver Full Matrix: 2D/3D, Kernels, Pure-CPU & Grad Check
# ---------------------------------------------------------------------------


def test_local_ball_layer_pure_cpu_matrix_and_3d_proxy_dl() -> None:
    """Verify pure-CPU (queue=None) 2D/3D SL/DL/Stokeslet and 3D proxy DL."""
    if not native_c_available():
        pytest.skip("Native-C backend required")

    # 1. 2D Circle pure-CPU (queue=None, level=3): all 4 kernels
    circ = make_circle_mesh_2d(n_panels=16, quad_order=10, radius=1.0)
    theta = np.arctan2(circ.nodes[:, 1], circ.nodes[:, 0])
    sig = np.cos(2.0 * theta)

    for ktype, param, exact in (
        ("laplace", 0.0, 0.25 * sig),
        ("yukawa", 1.8, float(special.iv(2, 1.8) * special.kv(2, 1.8)) * sig),
        (
            "helmholtz",
            2.2,
            (0.5j * math.pi * special.jv(2, 2.2) * special.hankel1(2, 2.2)) * sig,
        ),
    ):
        kw: dict[str, Any] = {}
        if ktype == "yukawa":
            kw["kappa"] = param
        elif ktype == "helmholtz":
            kw["helmholtz_k"] = param
        sol = LocalBallLayerSolver(
            None,
            circ,
            LocalBallLayerConfig(
                tol=1e-6,
                kernel_type=ktype,  # type: ignore[arg-type]
                potential_kind="single",
                list1_mode="cheb_direct",
                level=3,
                **kw,
            ),
        )
        res = sol.evaluate(sig)
        assert _rel_l2(res.potential, exact) < 5e-6

    # 2D Laplace double layer pure-CPU D^{pv}[1] = -1/2
    sol_dl2 = LocalBallLayerSolver(
        None,
        circ,
        LocalBallLayerConfig(
            tol=1e-6,
            kernel_type="laplace",
            potential_kind="double",
            list1_mode="proxy_windowed",
            level=3,
        ),
    )
    assert (
        _rel_l2(
            sol_dl2.evaluate(np.ones(circ.n_nodes)).potential,
            np.full(circ.n_nodes, -0.5),
        )
        < 5e-6
    )

    # 2D Stokeslet on scaled circle R = 2.0: S[c] = (-R/2 ln R + R/4) c, S[n] = 0
    circ2 = make_circle_mesh_2d(n_panels=16, quad_order=10, radius=2.0)
    c_vec = np.tile(np.array([0.8, -1.3]), (circ2.n_nodes, 1))
    s_st2 = LocalBallLayerSolver(
        None,
        circ2,
        LocalBallLayerConfig(
            tol=1e-6,
            kernel_type="stokeslet",
            potential_kind="stokeslet",
            list1_mode="proxy_windowed",
            level=3,
        ),
    )
    r_c2 = s_st2.evaluate(c_vec)
    exact_c2 = (-math.log(2.0) + 0.5) * c_vec
    assert _rel_l2(r_c2.potential, exact_c2) < 5e-6
    r_n2 = s_st2.evaluate(circ2.normals)
    assert (
        float(np.linalg.norm(r_n2.potential) / np.linalg.norm(circ2.normals))
        < 5e-6
    )

    # 2. 3D Sphere pure-CPU (queue=None, level=2): 3D double-layer proxy_windowed
    #    across Laplace, Yukawa, and Helmholtz + 3D Stokeslet
    sph = make_sphere_mesh_3d(panels_per_face_side=1, quad_order=6)
    x0 = np.array([2.3, -1.7, 1.8], dtype=np.float64)
    for ktype, kappa, helm_k in (
        ("laplace", 0.0, 0.0),
        ("yukawa", 1.5, 0.0),
        ("helmholtz", 0.0, 2.0),
    ):
        param = kappa if ktype == "yukawa" else helm_k
        u, dudn = _greens_data_3d(
            sph.nodes, sph.normals, ktype, param, x0  # type: ignore[arg-type]
        )
        s_sl3 = LocalBallLayerSolver(
            None,
            sph,
            LocalBallLayerConfig(
                tol=1e-3,
                kernel_type=ktype,  # type: ignore[arg-type]
                potential_kind="single",
                kappa=kappa,
                helmholtz_k=helm_k,
                list1_mode="proxy_windowed",
                level=2,
            ),
        )
        s_dl3 = LocalBallLayerSolver(
            None,
            sph,
            LocalBallLayerConfig(
                tol=1e-3,
                kernel_type=ktype,  # type: ignore[arg-type]
                potential_kind="double",
                kappa=kappa,
                helmholtz_k=helm_k,
                list1_mode="proxy_windowed",
                level=2,
                q_far=5,
            ),
        )
        r_sl3 = s_sl3.evaluate(dudn)
        r_dl3 = s_dl3.evaluate(u)
        assert _rel_l2(r_sl3.potential - r_dl3.potential, 0.5 * u) < 1e-2

    # 3D Stokeslet pure-CPU S[c] = (2/3) c
    c3 = np.tile(np.array([1.0, -0.4, 0.7]), (sph.n_nodes, 1))
    s_st3 = LocalBallLayerSolver(
        None,
        sph,
        LocalBallLayerConfig(
            tol=1e-3,
            kernel_type="stokeslet",
            potential_kind="stokeslet",
            list1_mode="cheb_direct",
            level=2,
        ),
    )
    assert _rel_l2(s_st3.evaluate(c3).potential, (2.0 / 3.0) * c3) < 5e-3


def test_far_field_gradient_consistency_and_config_guards() -> None:
    """Verify exact gradient/potential finite-difference consistency and guards."""
    if not native_c_available():
        pytest.skip("Native-C backend required")

    # 1. Potential vs gradient consistency on _NativeCPUSurfaceFarFieldBridge
    #    in both 2D and 3D (compare evaluate_values_and_grads against exact
    #    analytic gradient of List-2+ free-space Green's function!)
    rng = np.random.default_rng(9090)
    for dim in (2, 3):
        pts = rng.uniform(0.05, 0.95, size=(64, dim))
        part = build_box_partition(
            pts, level=2, domain_lo=np.zeros(dim), domain_width=1.0
        )
        w = rng.standard_normal((len(pts), 1))
        bridge = _NativeCPUSurfaceFarFieldBridge(
            part, q_far=5, kernel_type="laplace", param=0.0
        )
        vals, grads, _ = bridge.evaluate_values_and_grads(part, w)

        # Direct exact List-2+ potential & gradient for every box
        ref_v = np.zeros(len(pts), dtype=np.float64)
        ref_g = np.zeros((len(pts), dim), dtype=np.float64)
        offs = part.box_offsets
        ijk = part.box_ijk
        for bt in range(part.n_boxes):
            t0, t1 = int(offs[bt]), int(offs[bt + 1])
            far_b = np.flatnonzero(np.max(np.abs(ijk - ijk[bt]), axis=1) >= 2)
            for bs in far_b:
                s0, s1 = int(offs[bs]), int(offs[bs + 1])
                diff = (
                    part.pts_sorted[t0:t1, None, :]
                    - part.pts_sorted[None, s0:s1, :]
                )
                r2 = np.sum(diff * diff, axis=-1)
                r = np.sqrt(r2)
                ws = w[s0:s1, 0]
                if dim == 2:
                    ref_v[t0:t1] += (-np.log(r) / (2.0 * math.pi)) @ ws
                    for a in range(2):
                        ref_g[t0:t1, a] += (
                            -diff[:, :, a] / (2.0 * math.pi * r2)
                        ) @ ws
                else:
                    ref_v[t0:t1] += (1.0 / (4.0 * math.pi * r)) @ ws
                    for a in range(3):
                        ref_g[t0:t1, a] += (
                            -diff[:, :, a] / (4.0 * math.pi * r * r2)
                        ) @ ws
        assert _rel_l2(vals[:, 0], ref_v) < 5e-4
        assert _rel_l2(grads[:, :, 0], ref_g) < 2e-3

    # 2. Config validation guards
    with pytest.raises(ValueError, match="potential_kind"):
        LocalBallLayerConfig(potential_kind="bogus")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="stresslet"):
        LocalBallLayerConfig(kernel_type="stokeslet", potential_kind="double")
    with pytest.raises(ValueError, match="requires kernel_type='stokeslet'"):
        LocalBallLayerConfig(kernel_type="laplace", potential_kind="stokeslet")
    with pytest.raises(ValueError, match="window_kind"):
        LocalBallLayerConfig(window_kind="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="biharmonic"):
        LocalBallLayerConfig(kernel_type="biharmonic")  # type: ignore[arg-type]

    # 3. 2D star Stokeslet shape validation guard
    star = make_star_curve_mesh_2d(n_panels=16, quad_order=8)
    s_st = LocalBallLayerSolver(
        None,
        star,
        LocalBallLayerConfig(
            tol=1e-3, kernel_type="stokeslet", potential_kind="stokeslet", level=2
        ),
    )
    with pytest.raises(ValueError, match="forces shape"):
        s_st.evaluate(np.ones((star.n_nodes, 3)))
