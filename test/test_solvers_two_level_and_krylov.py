# SPDX-License-Identifier: MIT
"""Tests for unified Krylov core (gmres/fgmres/PrecisionBudget) and two-level LS."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss
from scipy.sparse.linalg import LinearOperator
from scipy.special import hankel1, j0, j1, k0, k1

import volumential
from volumential._runtime.precision import (
    BoxCodePrecisionModel,
    PrecisionPolicy,
    resolve_precision,
)
from volumential.solvers import (
    BoxTransferOperators,
    KrylovSolveResult,
    MixedPrecisionSolveResult,
    TwoLevelPreconditioner,
    TwoLevelSolveResult,
    build_box_transfer_operators,
    build_lippmann_schwinger_operator,
    fgmres,
    gmres,
    resolve_solver_precision_budget,
    two_level_lippmann_schwinger_solve,
)


def _make_box_gl_grid(
    dim: int, n_boxes_per_axis: int, q_order: int, *, extent: float = 1.0
) -> tuple[np.ndarray, np.ndarray, float]:
    """Build tensor GL points ``(N, dim)`` and weights on ``[-L/2, L/2]^d``."""
    xi, wi = leggauss(q_order)
    h = float(extent) / n_boxes_per_axis
    starts = -0.5 * extent + h * np.arange(n_boxes_per_axis, dtype=np.float64)
    x1 = starts[:, None] + 0.5 * h * (xi[None, :] + 1.0)
    w1 = 0.5 * h * wi
    if dim == 1:
        return x1.reshape(-1, 1), np.tile(w1, n_boxes_per_axis), h
    if dim == 2:
        bx, by = np.meshgrid(
            np.arange(n_boxes_per_axis),
            np.arange(n_boxes_per_axis),
            indexing="ij",
        )
        qx, qy = np.meshgrid(
            np.arange(q_order), np.arange(q_order), indexing="ij"
        )
        px = x1[bx.ravel()[:, None], qx.ravel()[None, :]]
        py = x1[by.ravel()[:, None], qy.ravel()[None, :]]
        pts = np.stack([px.ravel(), py.ravel()], axis=1)
        wbox = (w1[:, None] * w1[None, :]).ravel()
        return pts, np.tile(wbox, n_boxes_per_axis**2), h
    bx, by, bz = np.meshgrid(
        np.arange(n_boxes_per_axis),
        np.arange(n_boxes_per_axis),
        np.arange(n_boxes_per_axis),
        indexing="ij",
    )
    qx, qy, qz = np.meshgrid(
        np.arange(q_order),
        np.arange(q_order),
        np.arange(q_order),
        indexing="ij",
    )
    px = x1[bx.ravel()[:, None], qx.ravel()[None, :]]
    py = x1[by.ravel()[:, None], qy.ravel()[None, :]]
    pz = x1[bz.ravel()[:, None], qz.ravel()[None, :]]
    pts = np.stack([px.ravel(), py.ravel(), pz.ravel()], axis=1)
    wbox = (w1[:, None, None] * w1[None, :, None] * w1[None, None, :]).ravel()
    return pts, np.tile(wbox, n_boxes_per_axis**3), h


def _build_vico_volume_potential_op(
    pts: np.ndarray,
    wts: np.ndarray,
    *,
    dim: int,
    kernel: str,
    param: float,
    n_modes: int,
):
    """Build exact continuum Vico-Greengard-Ferrando free-space volume operator.

    Uses the analytical Fourier transform of the truncated free-space Helmholtz
    or Yukawa Green's function on ``[-0.5, 0.5]^d`` (Vico, Greengard &
    Ferrando, JCP 2016) so fine and coarse box discretizations approximate the
    exact same smooth volume integral operator without singular point spikes.
    """
    rad = math.sqrt(dim) + 0.05
    period = 2.0 * rad
    m1 = np.arange(-n_modes, n_modes + 1, dtype=np.float64)
    xi1 = (2.0 * np.pi / period) * m1
    grids = np.meshgrid(*([xi1] * dim), indexing="ij")
    xi = np.stack([g.ravel() for g in grids], axis=1)
    s = np.linalg.norm(xi, axis=1)
    if kernel == "helmholtz":
        if dim == 2:
            num = 1.0 + 0.5j * np.pi * (
                s * rad * j1(s * rad) * hankel1(0, param * rad)
                - param * rad * j0(s * rad) * hankel1(1, param * rad)
            )
            den = s * s - param * param
            safe = np.where(np.abs(den) > 1e-10, den, 1.0)
            ghat = np.where(np.abs(den) > 1e-10, num / safe, 0.0)
        else:
            sinc_sr = np.sinc(s * rad / np.pi)
            num = 1.0 - np.exp(1j * param * rad) * (
                np.cos(s * rad) - 1j * param * rad * sinc_sr
            )
            den = s * s - param * param
            lim = (
                0.5
                * (rad / param)
                * np.exp(1j * param * rad)
                * (
                    np.sin(param * rad)
                    + 1j
                    * (param * rad * np.cos(param * rad) - np.sin(param * rad))
                )
            )
            safe = np.where(np.abs(den) > 1e-8, den, 1.0)
            ghat = np.where(np.abs(den) > 1e-8, num / safe, lim)
    elif kernel == "yukawa":
        if dim == 2:
            num = 1.0 - (
                param * rad * j0(s * rad) * k1(param * rad)
                - s * rad * j1(s * rad) * k0(param * rad)
            )
            ghat = num / (s * s + param * param)
        else:
            sinc_sr = np.sinc(s * rad / np.pi)
            num = 1.0 - np.exp(-param * rad) * (
                np.cos(s * rad) + param * rad * sinc_sr
            )
            ghat = num / (s * s + param * param)
    else:
        raise ValueError(f"Unsupported kernel {kernel!r}")

    ghat = ghat / (period**dim)
    e_mat = np.exp(1j * (pts @ xi.T))
    ew_mat = (e_mat.conj().T) * wts[None, :]
    is_real = kernel == "yukawa"

    def _apply(u: np.ndarray) -> np.ndarray:
        out = e_mat @ (ghat * (ew_mat @ u))
        return np.real(out) if (is_real and not np.iscomplexobj(u)) else out

    return _apply


# ---------------------------------------------------------------------------
# 1. Unified Krylov core (gmres, fgmres, PrecisionBudget, lazy exports)
# ---------------------------------------------------------------------------


def test_solvers_public_exports_and_identity() -> None:
    """New Krylov and two-level APIs resolve lazily with exact identities."""
    assert volumential.solvers.fgmres is volumential.fgmres
    assert KrylovSolveResult is MixedPrecisionSolveResult
    assert TwoLevelSolveResult is MixedPrecisionSolveResult
    for sym_name in (
        "BoxTransferOperators",
        "KrylovSolveResult",
        "TwoLevelPreconditioner",
        "TwoLevelSolveResult",
        "build_box_transfer_operators",
        "build_lippmann_schwinger_operator",
        "fgmres",
        "gmres",
        "resolve_solver_precision_budget",
        "two_level_lippmann_schwinger_solve",
    ):
        assert sym_name in volumential.solvers.__all__
        assert hasattr(volumential.solvers, sym_name)


@pytest.mark.parametrize("is_complex", [False, True])
@pytest.mark.parametrize("precond_side", ["none", "right", "left", "split"])
def test_gmres_real_complex_and_preconditioning_sides(
    is_complex: bool, precond_side: str
) -> None:
    """``gmres`` handles real/complex systems and none/right/left/split M."""
    rng = np.random.default_rng(101 + int(is_complex))
    n = 36
    if is_complex:
        g = (
            rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        ) / math.sqrt(2 * n)
        diag = 2.5 + 0.6j * np.linspace(-1.0, 1.0, n)
        x_true = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    else:
        g = rng.standard_normal((n, n)) / math.sqrt(n)
        diag = np.linspace(1.5, 3.0, n)
        x_true = rng.standard_normal(n)
    mat = np.diag(diag) + 0.8 * g
    b = mat @ x_true
    linop = LinearOperator(mat.shape, matvec=lambda v: mat @ v, dtype=mat.dtype)

    inv_diag = 1.0 / diag
    m_right = (
        (lambda v: inv_diag * v) if precond_side in ("right", "split") else None
    )
    m_left = (
        (lambda v: inv_diag * v) if precond_side in ("left", "split") else None
    )

    res = gmres(
        linop,
        b,
        M=m_right,
        left_preconditioner=m_left,
        rtol=1e-11,
        maxiter=80,
        restart=20,
        verify_true_residual=True,
    )
    assert isinstance(res, KrylovSolveResult)
    assert res.converged is True
    assert res.speedup_breakdown["method"] == "gmres"
    assert res.speedup_breakdown["preconditioning"] == precond_side
    assert res.true_rel_residual is not None
    assert res.true_rel_residual < 1e-10
    rel_err = float(np.linalg.norm(res.x - x_true) / np.linalg.norm(x_true))
    assert rel_err < 1e-9
    assert '"converged": true' in json.dumps(res.to_dict())


def test_precision_budget_integration_in_gmres_and_fgmres() -> None:
    """``gmres`` and ``fgmres`` honor PrecisionPolicy, Report, Model & loopty."""
    rng = np.random.default_rng(2026)
    n = 28
    mat = 3.0 * np.eye(n) + rng.standard_normal((n, n)) / math.sqrt(n)
    x_true = rng.standard_normal(n)
    b = mat @ x_true

    pol = PrecisionPolicy()
    res_32 = gmres(
        mat.__matmul__,
        b,
        rtol=1e-4,
        precision_budget=pol,
        verify_true_residual=True,
    )
    assert res_32.converged is True
    assert res_32.x.dtype == np.float32
    assert res_32.speedup_breakdown["precision_budget"]["tier"] == "fp32"

    res_64 = fgmres(
        mat.__matmul__,
        b,
        rtol=1e-10,
        precision_budget=pol,
        verify_true_residual=True,
    )
    assert res_64.converged is True
    assert res_64.x.dtype == np.float64
    assert res_64.speedup_breakdown["precision_budget"]["tier"] == "fp64"

    rep = resolve_precision("fp32", eps=1e-4)
    dt_rep, info_rep = resolve_solver_precision_budget(rep, b, rtol=1e-4)
    assert dt_rep == np.dtype(np.float32)
    assert info_rep is not None and info_rep["tier"] == "fp32"

    dt_mod, info_mod = resolve_solver_precision_budget(
        BoxCodePrecisionModel(), b, rtol=1e-10
    )
    assert dt_mod == np.dtype(np.float64)
    assert info_mod is not None and info_mod["tier"] == "fp64"

    dt_str, _ = resolve_solver_precision_budget("fp32", b.astype(np.complex128))
    assert dt_str == np.dtype(np.complex64)

    loopty_pb = BoxCodePrecisionModel().to_loopty_budget("fp32", target_tol=1e-4)
    assert loopty_pb is not None
    res_lb = gmres(mat.__matmul__, b, rtol=1e-4, precision_budget=loopty_pb)
    assert res_lb.converged is True
    assert res_lb.speedup_breakdown["precision_budget"]["loopty_budget"] is True
    assert res_lb.x.dtype == np.float32

    with pytest.raises(TypeError, match="precision_budget"):
        resolve_solver_precision_budget(12345, b)


# ---------------------------------------------------------------------------
# 2. BoxTransferOperators (1D / 2D / 3D, p / h / hp coarsening & permutations)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "fn", "cn", "fq", "cq"),
    [
        (1, 4, 2, 5, 3),
        (2, 4, 4, 6, 3),
        (2, 4, 2, 4, 4),
        (2, 4, 2, 5, 3),
        (3, 2, 2, 4, 2),
        (3, 2, 1, 3, 2),
    ],
)
def test_box_transfer_projection_identity_and_poly_reproduction(
    dim: int, fn: int, cn: int, fq: int, cq: int
) -> None:
    """``R @ P == I_c`` and polynomials of degree ``< cq`` reproduce to ``1e-13``."""
    rng = np.random.default_rng(77 + dim * 10 + fq)
    f_perm = rng.permutation(fn**dim)
    c_perm = rng.permutation(cn**dim)
    tr = build_box_transfer_operators(
        dim,
        fq,
        cq,
        fine_n_boxes_per_axis=fn,
        coarse_n_boxes_per_axis=cn,
        fine_box_perm=f_perm,
        coarse_box_perm=c_perm,
    )
    assert isinstance(tr, BoxTransferOperators)
    assert tr.n_fine == (fn**dim) * (fq**dim)
    assert tr.n_coarse == (cn**dim) * (cq**dim)

    for is_c in (False, True):
        u_c = rng.standard_normal(tr.n_coarse)
        if is_c:
            u_c = u_c + 1j * rng.standard_normal(tr.n_coarse)
        rt = tr.restrict(tr.prolong(u_c))
        rel = float(np.linalg.norm(rt - u_c) / np.linalg.norm(u_c))
        assert rel < 1e-13, f"R(P(u_c)) mismatch: {rel:.3e}"

    tr_id = build_box_transfer_operators(
        dim, fq, cq, fine_n_boxes_per_axis=fn, coarse_n_boxes_per_axis=cn
    )
    pts_f, _, _ = _make_box_gl_grid(dim, fn, fq)
    pts_c, _, _ = _make_box_gl_grid(dim, cn, cq)

    def poly(p: np.ndarray) -> np.ndarray:
        deg = cq - 1
        val = np.ones(p.shape[0], dtype=np.float64)
        for ax in range(dim):
            val = val + (ax + 1.5) * (p[:, ax] ** deg)
        return val

    p_c = poly(pts_c)
    p_f = poly(pts_f)
    err = float(np.linalg.norm(tr_id.prolong(p_c) - p_f) / np.linalg.norm(p_f))
    assert err < 1e-13, f"Polynomial reproduction error: {err:.3e}"


# ---------------------------------------------------------------------------
# 3. Manufactured 2D & 3D Helmholtz & Yukawa Lippmann-Schwinger Scattering
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "fn", "cn", "fq", "cq", "k_wave", "q_amp", "n_modes", "min_speedup"),
    [
        # 2D dielectric Helmholtz LS: p-coarsening (576 -> 256)
        (2, 4, 4, 6, 4, 12.0, 2.2, 10, 3.0),
        # 2D dielectric Helmholtz LS: hp-coarsening (256 -> 144)
        (2, 4, 2, 4, 6, 12.0, 2.2, 10, 3.0),
        # 3D dielectric Helmholtz LS: p-coarsening (1000 -> 512)
        (3, 2, 2, 5, 4, 8.0, 4.5, 4, 2.0),
        # 3D dielectric Helmholtz LS: hp-coarsening (1000 -> 216)
        (3, 2, 1, 5, 6, 7.0, 5.0, 4, 1.7),
    ],
)
def test_two_level_helmholtz_lippmann_schwinger_2d_and_3d(
    dim: int,
    fn: int,
    cn: int,
    fq: int,
    cq: int,
    k_wave: float,
    q_amp: float,
    n_modes: int,
    min_speedup: float,
) -> None:
    """2D & 3D Helmholtz dielectric LS two-level FGMRES strongly beats GMRES."""
    pts_f, wts_f, _ = _make_box_gl_grid(dim, fn, fq)
    pts_c, wts_c, _ = _make_box_gl_grid(dim, cn, cq)

    def contrast_fn(p: np.ndarray) -> np.ndarray:
        r2 = np.sum(p * p, axis=1)
        return q_amp * (1.0 + 0.2 * np.cos(2.0 * p[:, 0])) * np.exp(-3.5 * r2)

    q_f = contrast_fn(pts_f)
    q_c = contrast_fn(pts_c)
    v_f = _build_vico_volume_potential_op(
        pts_f, wts_f, dim=dim, kernel="helmholtz", param=k_wave, n_modes=n_modes
    )
    v_c = _build_vico_volume_potential_op(
        pts_c, wts_c, dim=dim, kernel="helmholtz", param=k_wave, n_modes=n_modes
    )
    # Dielectric scatterer: (I - k^2 q V_k) u = u_inc
    a_f = build_lippmann_schwinger_operator(
        v_f, q_f, wavenumber=k_wave, sign=-1.0, contrast_side="left"
    )
    a_c = build_lippmann_schwinger_operator(
        v_c, q_c, wavenumber=k_wave, sign=-1.0, contrast_side="left"
    )

    u_exact = np.exp(1j * k_wave * pts_f[:, 0]).astype(np.complex128)
    rhs = a_f(u_exact)

    ref = gmres(a_f, rhs, rtol=1e-10, maxiter=250, verify_true_residual=True)
    assert ref.converged is True
    assert ref.iterations >= 15

    transfer = build_box_transfer_operators(
        dim, fq, cq, fine_n_boxes_per_axis=fn, coarse_n_boxes_per_axis=cn
    )
    res_2l = two_level_lippmann_schwinger_solve(
        a_f,
        rhs,
        coarse_matvec=a_c,
        transfer=transfer,
        outer_solver="fgmres",
        rtol=1e-10,
        coarse_rtol=1e-3,
        coarse_tol_schedule="adaptive",
        maxiter=60,
        verify_true_residual=True,
    )
    assert res_2l.converged is True
    assert res_2l.true_rel_residual is not None
    assert res_2l.true_rel_residual < 1e-10
    rel_err = float(
        np.linalg.norm(res_2l.x - u_exact) / np.linalg.norm(u_exact)
    )
    assert rel_err < 1e-8, f"Manufactured solution error {rel_err:.3e}"
    speedup = ref.iterations / max(1, res_2l.iterations)
    assert speedup >= min_speedup, (
        f"Expected >= {min_speedup:.1f}x reduction: 2L={res_2l.iterations} "
        f"vs unprecond={ref.iterations} ({speedup:.2f}x)"
    )
    assert res_2l.speedup_breakdown["preconditioner_mode"] == "fredholm"
    assert res_2l.speedup_breakdown["coarse_solves"] == res_2l.iterations
    assert res_2l.inner_low_matvecs > 0


@pytest.mark.parametrize(
    ("dim", "fn", "cn", "fq", "cq", "lam", "q_amp", "n_modes", "min_speedup"),
    [
        # 2D Yukawa LS: p-coarsening (576 -> 256)
        (2, 4, 4, 6, 4, 2.0, 65.0, 10, 2.5),
        # 2D Yukawa LS: hp-coarsening (256 -> 144)
        (2, 4, 2, 4, 6, 2.0, 65.0, 10, 2.5),
        # 3D Yukawa LS: p-coarsening (1000 -> 512)
        (3, 2, 2, 5, 4, 2.0, 180.0, 4, 1.8),
    ],
)
def test_two_level_yukawa_lippmann_schwinger_2d_and_3d(
    dim: int,
    fn: int,
    cn: int,
    fq: int,
    cq: int,
    lam: float,
    q_amp: float,
    n_modes: int,
    min_speedup: float,
) -> None:
    """2D & 3D real Yukawa LS two-level FGMRES with FP32 coarse beats GMRES."""
    pts_f, wts_f, _ = _make_box_gl_grid(dim, fn, fq)
    pts_c, wts_c, _ = _make_box_gl_grid(dim, cn, cq)

    def contrast_fn(p: np.ndarray) -> np.ndarray:
        r2 = np.sum(p * p, axis=1)
        return q_amp * (1.0 + 0.2 * np.cos(2.0 * p[:, 0])) * np.exp(-3.5 * r2)

    q_f = contrast_fn(pts_f)
    q_c = contrast_fn(pts_c)
    v_f = _build_vico_volume_potential_op(
        pts_f, wts_f, dim=dim, kernel="yukawa", param=lam, n_modes=n_modes
    )
    v_c = _build_vico_volume_potential_op(
        pts_c, wts_c, dim=dim, kernel="yukawa", param=lam, n_modes=n_modes
    )
    a_f = build_lippmann_schwinger_operator(
        v_f, q_f, wavenumber=lam, sign=-1.0, contrast_side="right"
    )
    a_c = build_lippmann_schwinger_operator(
        v_c, q_c, wavenumber=lam, sign=-1.0, contrast_side="right"
    )

    u_exact = np.exp(-5.0 * np.sum(pts_f * pts_f, axis=1))
    rhs = a_f(u_exact)

    ref = gmres(a_f, rhs, rtol=1e-10, maxiter=250, verify_true_residual=True)
    assert ref.converged is True
    assert ref.iterations >= 12

    transfer = build_box_transfer_operators(
        dim, fq, cq, fine_n_boxes_per_axis=fn, coarse_n_boxes_per_axis=cn
    )
    res_2l = two_level_lippmann_schwinger_solve(
        a_f,
        rhs,
        coarse_matvec=a_c,
        transfer=transfer,
        coarse_precision_budget="fp32",
        rtol=1e-10,
        coarse_rtol=1e-3,
        maxiter=60,
        verify_true_residual=True,
    )
    assert res_2l.converged is True
    assert res_2l.true_rel_residual is not None
    assert res_2l.true_rel_residual < 1e-10
    rel_err = float(
        np.linalg.norm(res_2l.x - u_exact) / np.linalg.norm(u_exact)
    )
    assert rel_err < 1e-7
    speedup = ref.iterations / max(1, res_2l.iterations)
    assert speedup >= min_speedup, (
        f"Expected >= {min_speedup:.1f}x reduction: 2L={res_2l.iterations} "
        f"vs unprecond={ref.iterations} ({speedup:.2f}x)"
    )
    assert res_2l.speedup_breakdown["coarse_dtype"] == "float32"


def test_two_level_modes_direct_coarse_solve_and_gmres_outer() -> None:
    """Verify coarse_solve callback, additive/multiplicative/coarse_only modes."""
    pts_f, wts_f, _ = _make_box_gl_grid(2, 3, 5)
    pts_c, wts_c, _ = _make_box_gl_grid(2, 3, 4)
    k_wave = 9.0
    q_f = 2.2 * np.exp(-3.5 * np.sum(pts_f * pts_f, axis=1))
    q_c = 2.2 * np.exp(-3.5 * np.sum(pts_c * pts_c, axis=1))
    v_f = _build_vico_volume_potential_op(
        pts_f, wts_f, dim=2, kernel="helmholtz", param=k_wave, n_modes=8
    )
    v_c = _build_vico_volume_potential_op(
        pts_c, wts_c, dim=2, kernel="helmholtz", param=k_wave, n_modes=8
    )
    n_f, n_c = pts_f.shape[0], pts_c.shape[0]
    a_f = build_lippmann_schwinger_operator(
        v_f, q_f, wavenumber=k_wave, sign=-1.0
    )
    a_c = build_lippmann_schwinger_operator(
        v_c, q_c, wavenumber=k_wave, sign=-1.0
    )
    mat_c = np.column_stack([a_c(e) for e in np.eye(n_c, dtype=np.complex128)])
    mat_f = np.column_stack([a_f(e) for e in np.eye(n_f, dtype=np.complex128)])
    u_exact = np.exp(1j * k_wave * pts_f[:, 0]).astype(np.complex128)
    rhs = mat_f @ u_exact
    tr = build_box_transfer_operators(
        2, 5, 4, fine_n_boxes_per_axis=3, coarse_n_boxes_per_axis=3
    )

    ref = gmres(mat_f.__matmul__, rhs, rtol=1e-10, maxiter=200)
    assert ref.iterations >= 15

    # 1) Direct LU coarse_solve callback with outer_solver="gmres"
    res_dir = two_level_lippmann_schwinger_solve(
        mat_f.__matmul__,
        rhs,
        coarse_solve=lambda rc: np.linalg.solve(mat_c, rc),
        transfer=tr,
        outer_solver="gmres",
        rtol=1e-10,
    )
    assert res_dir.converged is True
    assert res_dir.iterations <= ref.iterations // 2
    err_dir = float(
        np.linalg.norm(res_dir.x - u_exact) / np.linalg.norm(u_exact)
    )
    assert err_dir < 1e-8

    # 2) Same-grid coarse_only mode (FP32 matrix preconditioner)
    mat_f32 = mat_f.astype(np.complex64)
    res_same = two_level_lippmann_schwinger_solve(
        mat_f.__matmul__,
        rhs,
        coarse_matvec=lambda v: mat_f32 @ v.astype(np.complex64),
        preconditioner_mode="coarse_only",
        coarse_dtype=np.complex64,
        coarse_tol_schedule="eisenstat_walker",
        rtol=1e-10,
    )
    assert res_same.converged is True
    assert res_same.iterations <= 7
    assert res_same.iterations < ref.iterations // 2
    assert res_same.speedup_breakdown["preconditioner_mode"] == "coarse_only"

    # 3) Additive & multiplicative V-cycle with diagonal smoother
    inv_diag = 1.0 / np.diag(mat_f)
    for mode in ("additive", "multiplicative"):
        pre = TwoLevelPreconditioner(
            coarse_solve=lambda rc: np.linalg.solve(mat_c, rc),
            transfer=tr,
            fine_matvec=mat_f.__matmul__,
            smoother=lambda v: 0.7 * inv_diag * v,
            mode=mode,  # type: ignore[arg-type]
        )
        res_m = two_level_lippmann_schwinger_solve(
            mat_f.__matmul__, rhs, preconditioner=pre, rtol=1e-10
        )
        assert res_m.converged is True
        assert res_m.speedup_breakdown["preconditioner_mode"] == mode
        assert res_m.speedup_breakdown["smoother_calls"] > 0
        assert (
            float(np.linalg.norm(res_m.x - u_exact) / np.linalg.norm(u_exact))
            < 1e-8
        )
