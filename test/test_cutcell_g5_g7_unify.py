# SPDX-License-Identifier: MIT
"""G5/G7 and C6 tests: Yukawa/Helmholtz, Neumann/Mixed BCs, gradients,
adaptive panel refinement, and general parametric surfaces.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from volumential.fmm import cutcell_high_order_bvp as chob, cutcell_local_fit as clf
from volumential.fmm._cutcell_core import (
    basis as core_basis,
    closest_point as core_cp,
)
from volumential.fmm.cutcell_local_fit.panels import FaceJumpIndex


def _make_wave_problem(
    k_vec: np.ndarray,
    *,
    phase: float = 0.3,
    kernel: str = "laplace",
    k_or_kappa: float = 0.0,
):
    """Manufactured wave solving ``(-Lap +/- param^2) u = f`` with exact grad."""
    kv = np.asarray(k_vec, dtype=np.float64)
    k2 = float(np.dot(kv, kv))
    if kernel == "laplace":
        scale = k2
    elif kernel == "yukawa":
        scale = k2 + float(k_or_kappa) ** 2
    elif kernel == "helmholtz":
        scale = k2 - float(k_or_kappa) ** 2
    else:
        raise ValueError(kernel)

    def u_fn(x: np.ndarray) -> np.ndarray:
        return np.cos(np.asarray(x, dtype=np.float64) @ kv + phase)

    def grad_fn(x: np.ndarray) -> np.ndarray:
        s = -np.sin(np.asarray(x, dtype=np.float64) @ kv + phase)
        return s[:, None] * kv[None, :]

    def rhs_fn(x: np.ndarray) -> np.ndarray:
        return scale * u_fn(x)

    return u_fn, grad_fn, rhs_fn


@pytest.fixture(scope="module")
def offset_ball_ext() -> tuple[clf.ParametricSurface3D, clf.LocalCutCellExtension]:
    """Shared coarse offset-ball extension for fast G5/G7 BVP tests."""
    surf = clf.make_benchmark_body("offset_ball")
    ext = clf.LocalCutCellExtension(surf, n_per_axis=4, tol=1.0e-9)
    return surf, ext


def _ball_interior_targets(surf: clf.ParametricSurface3D) -> np.ndarray:
    c = surf.center
    return c[None, :] + np.array(
        [
            [0.05, -0.10, 0.15],
            [-0.25, 0.30, -0.20],
            [0.45, 0.10, -0.35],
            [-0.15, -0.45, 0.25],
            [0.30, -0.25, 0.40],
            [-0.40, 0.15, 0.30],
        ],
        dtype=np.float64,
    )


def _ball_outward_normal(
    surf: clf.ParametricSurface3D, x: np.ndarray
) -> np.ndarray:
    d = np.asarray(x, dtype=np.float64) - surf.center[None, :]
    return d / np.linalg.norm(d, axis=1, keepdims=True)


def test_shared_cutcell_core_identity() -> None:
    """Confirm C6 facades share the unified ``_cutcell_core`` implementations."""
    assert (
        clf.eval_legendre_product_basis
        is core_basis.eval_legendre_product_basis
    )
    assert chob.validate_closest_points is core_cp.validate_closest_points


@pytest.mark.parametrize(
    ("kernel", "param", "tol_u", "tol_g"),
    [
        ("laplace", 0.0, 1.0e-8, 1.0e-7),
        ("yukawa", 2.0, 1.0e-7, 1.0e-6),
        ("helmholtz", 1.7, 1.0e-7, 1.0e-6),
    ],
)
def test_cutcell_dirichlet_and_gradient_all_kernels(
    offset_ball_ext: tuple[clf.ParametricSurface3D, clf.LocalCutCellExtension],
    kernel: str,
    param: float,
    tol_u: float,
    tol_g: float,
) -> None:
    """Verify Laplace, Yukawa, and Helmholtz Dirichlet BVPs + gradients."""
    surf, ext = offset_ball_ext
    tgts = _ball_interior_targets(surf)
    u_fn, grad_fn, rhs_fn = _make_wave_problem(
        np.array([1.2, -0.9, 1.1]), kernel=kernel, k_or_kappa=param
    )
    res = clf.solve_cutcell_laplace_bvp(
        ext, rhs_fn, u_fn, tgts, exact_fn=u_fn,
        panel_order=8, bie_order=6, use_panel_rule=(kernel == "laplace"),
        kernel=kernel, k_or_kappa=param,  # type: ignore[arg-type]
        return_gradient=True,
    )
    assert res.rel_error is not None and res.rel_error < tol_u
    assert res.grad_targets is not None
    g_ex = grad_fn(tgts)
    g_err = float(
        np.max(np.abs(res.grad_targets - g_ex)) / np.max(np.abs(g_ex))
    )
    assert g_err < tol_g


@pytest.mark.parametrize(
    ("kernel", "param"),
    [("laplace", 0.0), ("yukawa", 1.8)],
)
def test_cutcell_neumann_bvp_and_gradient(
    offset_ball_ext: tuple[clf.ParametricSurface3D, clf.LocalCutCellExtension],
    kernel: str,
    param: float,
) -> None:
    """Verify interior Neumann BVP + gradient for Laplace and Yukawa."""
    surf, ext = offset_ball_ext
    tgts = _ball_interior_targets(surf)
    u_fn, grad_fn, rhs_fn = _make_wave_problem(
        np.array([1.1, -0.8, 0.9]), kernel=kernel, k_or_kappa=param
    )

    def neu_bc(x: np.ndarray) -> np.ndarray:
        return np.sum(grad_fn(x) * _ball_outward_normal(surf, x), axis=1)

    res = clf.solve_cutcell_laplace_bvp(
        ext, rhs_fn, neu_bc, tgts, exact_fn=u_fn,
        panel_order=8, bie_order=6, use_panel_rule=False,
        kernel=kernel, k_or_kappa=param,  # type: ignore[arg-type]
        bc_type="neumann", return_gradient=True,
    )
    assert res.rel_error is not None and res.rel_error < 1.0e-6
    assert res.grad_targets is not None
    g_ex = grad_fn(tgts)
    g_err = float(
        np.max(np.abs(res.grad_targets - g_ex)) / np.max(np.abs(g_ex))
    )
    assert g_err < 1.0e-5


def test_cutcell_mixed_robin_bvp_and_gradient(
    offset_ball_ext: tuple[clf.ParametricSurface3D, clf.LocalCutCellExtension],
) -> None:
    """Verify spatially varying Mixed/Robin BC ``alpha u + beta du/dn = g``."""
    surf, ext = offset_ball_ext
    tgts = _ball_interior_targets(surf)
    u_fn, grad_fn, rhs_fn = _make_wave_problem(np.array([1.0, 0.8, -1.1]))

    def alpha_fn(x: np.ndarray) -> np.ndarray:
        return 1.2 + 0.3 * np.asarray(x, dtype=np.float64)[:, 0]

    beta_val = 0.7

    def robin_bc(x: np.ndarray) -> np.ndarray:
        du_dn = np.sum(grad_fn(x) * _ball_outward_normal(surf, x), axis=1)
        return alpha_fn(x) * u_fn(x) + beta_val * du_dn

    res = clf.solve_cutcell_laplace_bvp(
        ext, rhs_fn, robin_bc, tgts, exact_fn=u_fn,
        panel_order=8, bie_order=6, use_panel_rule=False,
        bc_type="mixed", bc_alpha=alpha_fn, bc_beta=beta_val,
        return_gradient=True,
    )
    assert res.rel_error is not None and res.rel_error < 1.0e-6
    assert res.grad_targets is not None
    g_ex = grad_fn(tgts)
    g_err = float(
        np.max(np.abs(res.grad_targets - g_ex)) / np.max(np.abs(g_ex))
    )
    assert g_err < 1.0e-5


def test_adaptive_cutcell_bvp_with_panel_rule() -> None:
    """Verify jump-driven ``use_panel_rule=True`` on a 2:1 balanced octree."""
    surf = clf.make_benchmark_body("offset_ball")
    u_fn, grad_fn, rhs_fn = _make_wave_problem(np.array([1.1, -0.7, 0.9]))
    ext_ad = clf.AdaptiveCutCellExtension(surf, base_level=2, max_level=3)
    res_ad = ext_ad.fit_and_extend(
        rhs_fn,
        tau_eta=1.0e-6,
        max_passes=2,
        initial_refine_fn=lambda tr: tr.centers[:, 0] > 0.0,
    )
    assert res_ad.is_balanced
    assert len(np.unique(res_ad.leaf_levels)) >= 2

    faces = FaceJumpIndex.from_adaptive_leaves(
        res_ad.leaf_lower, res_ad.leaf_h
    )
    assert len(faces.axis) > 0

    tgts = _ball_interior_targets(surf)
    phi_tgt, grad_tgt, iters = clf.solve_adaptive_cutcell_laplace_bvp(
        surf, res_ad, u_fn, tgts, panel_order=8, bie_order=6,
        use_panel_rule=True, return_gradient=True,
    )
    assert iters > 0
    u_ex = u_fn(tgts)
    g_ex = grad_fn(tgts)
    assert float(np.max(np.abs(phi_tgt - u_ex)) / np.max(np.abs(u_ex))) < 1e-6
    assert float(np.max(np.abs(grad_tgt - g_ex)) / np.max(np.abs(g_ex))) < 1e-5


def test_general_parametric_ellipsoid_bie_in_cutcell_high_order_bvp() -> None:
    """Verify general parametric surfaces work in ``cutcell_high_order_bvp``."""
    axes = np.array([0.80, 0.60, 0.45], dtype=np.float64)
    surf = clf.ParametricSurface3D.from_star(
        [(0, 0, 0)], [1.0], (0.0, 0.0, 0.0),
        linear_map=np.diag(axes), name="triaxial_ellipsoid",
    )

    def phi_ell(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        return np.sum((p / axes[None, :]) ** 2, axis=1) - 1.0

    def gphi_ell(pts: np.ndarray) -> np.ndarray:
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        return 2.0 * p / (axes[None, :] ** 2)

    dom = chob.make_parametric_domain(
        surf, phi=phi_ell, grad_phi=gphi_ell, name="triaxial_ellipsoid",
    )
    op = chob.build_intrinsic_bie_operator(dom, kernel="laplace", bie_order=8)
    assert op.gauss_identity_error < 1.0e-10

    pole = np.array([2.2, -1.7, 1.5], dtype=np.float64)

    def u_harm(pts: np.ndarray) -> np.ndarray:
        return 1.0 / np.linalg.norm(pts - pole[None, :], axis=1)

    tgts = np.array(
        [[0.1, -0.05, 0.08], [-0.3, 0.2, -0.1], [0.4, -0.15, 0.05]],
        dtype=np.float64,
    )
    u_sol, _ = op.solve_and_evaluate(u_harm(op.boundary_points), tgts)
    u_ex = u_harm(tgts)
    assert float(np.max(np.abs(u_sol - u_ex)) / np.max(np.abs(u_ex))) < 1e-9

    # Also verify Yukawa BIE on the same general parametric ellipsoid
    kappa = 1.5
    op_y = chob.build_intrinsic_bie_operator(
        dom, kernel="yukawa", k_or_kappa=kappa, bie_order=6
    )

    def u_yuk(pts: np.ndarray) -> np.ndarray:
        r = np.linalg.norm(pts - pole[None, :], axis=1)
        return np.exp(-kappa * r) / r

    uy_sol, _ = op_y.solve_and_evaluate(u_yuk(op_y.boundary_points), tgts)
    uy_ex = u_yuk(tgts)
    assert float(np.max(np.abs(uy_sol - uy_ex)) / np.max(np.abs(uy_ex))) < 1e-7

    # Unparametrized custom SmoothDomain3D must still raise ValueError cleanly
    raw_dom = chob.SmoothDomain3D(
        name="custom_implicit", phi=phi_ell, grad_phi=gphi_ell,
        bbox_min=-axes, bbox_max=axes, geometry_kind="general",
    )
    with pytest.raises(ValueError, match="parametric"):
        chob.build_intrinsic_bie_operator(raw_dom)
    assert math.isfinite(op.gauss_identity_error)
