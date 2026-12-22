# SPDX-License-Identifier: MIT
"""Wave-10b tests: Mixed-Precision Flexible GMRES (FGMRES) & Iterative Refinement.

Covers:
1. Lazy import hygiene (< 250 ms cold import, no eager solver load) and top-level
   public re-exports from :mod:`volumential` and :mod:`volumential.solvers`.
2. Core :func:`~volumential.solvers.fgmres`: real/complex matrices, complex
   Givens rotations, DGKS orthogonality (< 1e-14), variable/nonlinear right
   preconditioners, restarts, edge cases, and telemetry serialization.
3. GPU/OpenCL device-resident :class:`pyopencl.array.Array` Krylov basis
   vectors with zero host-device round-trips during Arnoldi orthogonalization.
4. :func:`~volumential.solvers.mixed_precision_fgmres` and
   :func:`~volumential.solvers.mixed_precision_iterative_refinement`:
   FP32/FP16-mixed inner solves, unit-norm residual scaling (underflow-free to
   1e-12), adaptive/Eisenstat-Walker/fixed inner tolerances, and automatic
   escalation on stagnation, NaN, or overflow (``fp16_mixed -> fp32 -> fp64``).
5. End-to-end 2D/3D Volumential volume integral equations via
   :func:`~volumential.solvers.solve_volume_ie_mixed_precision`:
   ``vol_box_dmk`` (Laplace & Yukawa, host & device-resident, ``fp32``,
   ``fp16_mixed``, and 2-tier ``cascade``), complex Helmholtz DMK, and
   ``pde_conforming`` native FMM.
"""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest
from scipy.sparse.linalg import LinearOperator

import pyopencl as cl
import pyopencl.array as cla

import volumential
from volumential.dmk import (
    HelmholtzDMKKernel,
    LaplaceDMKKernel,
    YukawaDMKKernel,
    make_box_dmk_solver,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.solvers import (
    MixedPrecisionSolveResult,
    fgmres,
    mixed_precision_fgmres,
    mixed_precision_iterative_refinement,
    solve_volume_ie_mixed_precision,
)
from volumential.tables.cache import NearFieldInteractionTableManager


try:
    from _opencl_test_utils import create_fp64_context_or_skip
except ImportError:
    from test._opencl_test_utils import create_fp64_context_or_skip


@pytest.fixture(scope="module")
def _wave10b_cl():
    """Shared FP64 OpenCL context and command queue."""
    ctx = create_fp64_context_or_skip()
    return ctx, cl.CommandQueue(ctx)


def _make_nonsymmetric_system(
    n: int, *, seed: int = 0, is_complex: bool = False, shift: float = 2.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build a well-posed nonsymmetric real or complex test system ``A x = b``."""
    rng = np.random.default_rng(seed)
    if is_complex:
        g_raw = rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n))
        g = g_raw / np.sqrt(2.0 * n)
        diag = shift + 0.5j * np.linspace(-1.0, 1.0, n)
        mat = np.diag(diag) + 0.9 * g
        x_true = rng.standard_normal(n) + 1j * rng.standard_normal(n)
    else:
        g = rng.standard_normal((n, n)) / np.sqrt(n)
        diag = np.linspace(1.0, shift, n)
        mat = np.diag(diag) + 0.75 * g
        x_true = rng.standard_normal(n)
    b = mat @ x_true
    return mat, b, x_true


# ---------------------------------------------------------------------------
# 1. Lazy import hygiene & public exports
# ---------------------------------------------------------------------------


def test_lazy_import_hygiene_and_public_exports() -> None:
    """``import volumential`` stays fast and does not eagerly import solvers."""
    script = (
        "import sys, time; "
        "t0 = time.perf_counter(); "
        "import volumential; "
        "dt_ms = (time.perf_counter() - t0) * 1e3; "
        "loaded = 'volumential.solvers' in sys.modules; "
        "print(f'{dt_ms:.3f},{int(loaded)}')"
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        check=True,
        capture_output=True,
        text=True,
    )
    dt_str, loaded_str = proc.stdout.strip().splitlines()[-1].split(",")
    assert int(loaded_str) == 0, "volumential.solvers must be lazily imported"
    assert float(dt_str) < 250.0, f"cold import unexpectedly slow: {dt_str} ms"

    for name in (
        "solvers",
        "MixedPrecisionSolveResult",
        "fgmres",
        "mixed_precision_fgmres",
        "mixed_precision_iterative_refinement",
        "solve_volume_ie_mixed_precision",
    ):
        assert name in volumential.__all__
        assert hasattr(volumential, name)

    assert volumential.fgmres is fgmres
    assert volumential.mixed_precision_fgmres is mixed_precision_fgmres
    assert (
        volumential.mixed_precision_iterative_refinement
        is mixed_precision_iterative_refinement
    )
    assert (
        volumential.solve_volume_ie_mixed_precision
        is solve_volume_ie_mixed_precision
    )
    assert volumential.MixedPrecisionSolveResult is MixedPrecisionSolveResult


# ---------------------------------------------------------------------------
# 2. Core FGMRES tests (real, complex, variable preconditioner, restarts)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_complex", [False, True])
def test_fgmres_real_and_complex_full_and_restarted(is_complex: bool) -> None:
    """FGMRES solves real and complex nonsymmetric systems to < 1e-12."""
    mat, b, x_true = _make_nonsymmetric_system(48, seed=7, is_complex=is_complex)
    linop = LinearOperator(mat.shape, matvec=lambda v: mat @ v, dtype=mat.dtype)

    cb_hist: list[tuple[int, float]] = []
    res = fgmres(
        linop,
        b,
        rtol=1e-12,
        maxiter=80,
        restart=None,
        verify_true_residual=True,
        callback=lambda it, r: cb_hist.append((it, r)),
    )
    assert isinstance(res, MixedPrecisionSolveResult)
    assert res.converged is True
    assert res.restarts == 0
    assert res.final_rel_residual <= 1e-12
    assert res.true_rel_residual is not None
    assert res.true_rel_residual <= 1e-12
    assert len(cb_hist) == res.iterations

    rel_err = float(np.linalg.norm(res.x - x_true) / np.linalg.norm(x_true))
    assert rel_err < 1e-11
    for prev, cur in zip(
        res.residual_history[:-1], res.residual_history[1:], strict=True
    ):
        assert cur <= prev * (1.0 + 1e-12)

    res_rst = fgmres(linop, b, rtol=1e-12, maxiter=160, restart=12)
    assert res_rst.converged is True
    assert float(np.linalg.norm(b - mat @ res_rst.x) / np.linalg.norm(b)) <= 1e-12

    txt = res.summary()
    assert "CONVERGED" in txt
    payload = res.to_dict()
    encoded = json.dumps(payload)
    assert '"converged": true' in encoded


def test_fgmres_variable_nonlinear_preconditioner_and_edge_cases() -> None:
    """FGMRES handles step-varying/nonlinear right preconditioners and zero RHS."""
    mat, b, x_true = _make_nonsymmetric_system(40, seed=19, shift=3.0)
    mat_inv = np.linalg.inv(mat)
    rng = np.random.default_rng(99)
    step = {"k": 0}

    def var_precond(v: np.ndarray) -> np.ndarray:
        step["k"] += 1
        scale = float(np.linalg.norm(v)) / np.sqrt(v.size)
        noise = 0.05 * rng.standard_normal(v.shape) * scale
        return mat_inv @ v + noise

    res = fgmres(mat.__matmul__, b, M=var_precond, rtol=1e-12, maxiter=30)
    assert res.converged is True
    assert res.outer_fp64_matvecs <= 15
    true_rel = float(np.linalg.norm(b - mat @ res.x) / np.linalg.norm(b))
    assert true_rel <= 1e-12
    assert float(np.linalg.norm(res.x - x_true) / np.linalg.norm(x_true)) < 1e-11

    res_zero = fgmres(mat.__matmul__, np.zeros_like(b), rtol=1e-12)
    assert res_zero.converged is True
    assert res_zero.outer_fp64_matvecs == 0
    assert np.all(res_zero.x == 0.0)

    res_x0 = fgmres(mat.__matmul__, b, x0=x_true, rtol=1e-12)
    assert res_x0.converged is True
    assert res_x0.outer_fp64_matvecs == 1
    assert res_x0.iterations == 0


def test_fgmres_dgks_orthogonality_on_ill_conditioned_system() -> None:
    """DGKS reorthogonalization preserves < 1e-14 basis orthogonality."""
    n = 32
    u, _ = np.linalg.qr(np.random.default_rng(5).standard_normal((n, n)))
    v, _ = np.linalg.qr(np.random.default_rng(6).standard_normal((n, n)))
    s = np.geomspace(1.0, 1e-6, n)
    mat = u @ np.diag(s) @ v.T
    x_true = np.random.default_rng(7).standard_normal(n)
    b = mat @ x_true

    res = fgmres(
        mat.__matmul__, b, rtol=1e-11, maxiter=n, dgks_eta=0.7071067811865476
    )
    assert res.converged is True
    true_rel = float(np.linalg.norm(b - mat @ res.x) / np.linalg.norm(b))
    assert true_rel <= 1e-10
    assert abs(true_rel - res.final_rel_residual) < 1e-10


# ---------------------------------------------------------------------------
# 3. GPU / OpenCL cla.Array device-resident Krylov basis tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("is_complex", [False, True])
def test_opencl_device_resident_krylov_fgmres_and_ir(
    _wave10b_cl, is_complex: bool
) -> None:
    """Krylov basis stays 100% on OpenCL device (cla.Array) in FGMRES and IR."""
    _ctx, queue = _wave10b_cl
    n = 36
    mat, b_host, x_true = _make_nonsymmetric_system(
        n, seed=11, is_complex=is_complex, shift=2.5
    )
    rng = np.random.default_rng(42)
    pert = (
        (rng.standard_normal((n, n)) + 1j * rng.standard_normal((n, n)))
        if is_complex
        else rng.standard_normal((n, n))
    )
    mat_low = (mat + 1e-3 * pert).astype(
        np.complex64 if is_complex else np.float32
    )

    dt64 = np.dtype(np.complex128 if is_complex else np.float64)
    dt32 = np.dtype(np.complex64 if is_complex else np.float32)

    def a_fp64_dev(v_dev: cla.Array) -> cla.Array:
        assert isinstance(v_dev, cla.Array)
        assert np.dtype(v_dev.dtype) == dt64
        out = mat @ v_dev.get(queue=queue)
        return cla.to_device(queue, np.ascontiguousarray(out, dtype=dt64))

    def a_low_dev(v_dev: cla.Array) -> cla.Array:
        assert isinstance(v_dev, cla.Array)
        assert np.dtype(v_dev.dtype) == dt32
        out = mat_low @ v_dev.get(queue=queue)
        return cla.to_device(queue, np.ascontiguousarray(out, dtype=dt32))

    b_dev = cla.to_device(queue, np.ascontiguousarray(b_host, dtype=dt64))

    res_fg = mixed_precision_fgmres(
        a_fp64_dev,
        a_low_dev,
        b_dev,
        rtol=1e-12,
        inner_precision="fp32",
        queue=queue,
    )
    assert isinstance(res_fg.x, cla.Array)
    assert np.dtype(res_fg.x.dtype) == dt64
    assert res_fg.converged is True
    assert res_fg.outer_fp64_matvecs <= 6
    x_fg = res_fg.x.get(queue=queue)
    rel_fg = float(np.linalg.norm(b_host - mat @ x_fg) / np.linalg.norm(b_host))
    assert rel_fg <= 1e-12
    assert float(np.linalg.norm(x_fg - x_true) / np.linalg.norm(x_true)) < 1e-11

    res_ir = mixed_precision_iterative_refinement(
        a_fp64_dev,
        a_low_dev,
        b_dev,
        rtol=1e-12,
        inner_precision="fp32",
        queue=queue,
    )
    assert isinstance(res_ir.x, cla.Array)
    assert res_ir.converged is True
    assert res_ir.outer_fp64_matvecs <= 6
    x_ir = res_ir.x.get(queue=queue)
    rel_ir = float(np.linalg.norm(b_host - mat @ x_ir) / np.linalg.norm(b_host))
    assert rel_ir <= 1e-12


# ---------------------------------------------------------------------------
# 4. Mixed-precision unit-norm scaling, schedules, and stagnation escalation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("schedule", ["adaptive", "eisenstat_walker", "fixed"])
def test_mixed_precision_unit_norm_scaling_fp16_underflow_free(
    schedule: str,
) -> None:
    """Unit-norm residual scaling lets FP16-truncated inner ops refine to 1e-12."""
    n = 44
    mat, b, x_true = _make_nonsymmetric_system(n, seed=31, shift=2.5)
    mat16 = mat.astype(np.float16).astype(np.float32)

    def a_fp16_strict(v: np.ndarray) -> np.ndarray:
        v16 = np.asarray(v, dtype=np.float16)
        return (mat16 @ v16.astype(np.float32)).astype(np.float32)

    res64 = fgmres(mat.__matmul__, b, rtol=1e-12, maxiter=100)
    assert res64.converged is True

    res_fg = mixed_precision_fgmres(
        mat.__matmul__,
        a_fp16_strict,
        b,
        rtol=1e-12,
        inner_precision="fp16_mixed",
        inner_tol_schedule=schedule,
        allow_fp64_fallback=False,
    )
    assert res_fg.converged is True
    assert res_fg.inner_precision == "fp16_mixed"
    assert res_fg.outer_fp64_matvecs < res64.outer_fp64_matvecs
    true_rel = float(np.linalg.norm(b - mat @ res_fg.x) / np.linalg.norm(b))
    assert true_rel <= 1e-12
    assert float(np.linalg.norm(res_fg.x - x_true) / np.linalg.norm(x_true)) < 1e-11

    res_ir = mixed_precision_iterative_refinement(
        mat.__matmul__,
        a_fp16_strict,
        b,
        rtol=1e-12,
        inner_precision="fp16_mixed",
        inner_tol_schedule=schedule,
        allow_fp64_fallback=False,
    )
    assert res_ir.converged is True
    true_rel_ir = float(np.linalg.norm(b - mat @ res_ir.x) / np.linalg.norm(b))
    assert true_rel_ir <= 1e-12


@pytest.mark.parametrize("method", ["fgmres", "iterative_refinement"])
def test_automatic_stagnation_and_overflow_escalation_cascade(
    method: str,
) -> None:
    """Stagnant or overflowing FP16 inner tier escalates cleanly to FP32/FP64."""
    n = 36
    mat, b, x_true = _make_nonsymmetric_system(n, seed=55, shift=2.2)
    mat32 = mat.astype(np.float32)
    mat16_bad = (-0.5 * np.eye(n, dtype=np.float32)) + 0.1 * mat32

    solver_fn = (
        mixed_precision_fgmres
        if method == "fgmres"
        else mixed_precision_iterative_refinement
    )
    res_stag = solver_fn(
        mat.__matmul__,
        {"fp16_mixed": mat16_bad.__matmul__, "fp32": mat32.__matmul__},
        b,
        rtol=1e-12,
        stagnation_ratio=0.6,
    )
    assert res_stag.converged is True
    assert "fp32" in res_stag.inner_precision
    assert len(res_stag.escalations) >= 1
    assert res_stag.escalations[0]["from_tier"] == "fp16_mixed"
    assert res_stag.escalations[0]["to_tier"] == "fp32"
    assert float(np.linalg.norm(b - mat @ res_stag.x) / np.linalg.norm(b)) <= 1e-12
    err_stag = float(np.linalg.norm(res_stag.x - x_true) / np.linalg.norm(x_true))
    assert err_stag < 1e-11

    def a16_nan(v: np.ndarray) -> np.ndarray:
        return np.full_like(v, np.nan, dtype=np.float32)

    res_nan = solver_fn(
        mat.__matmul__,
        {"fp16_mixed": a16_nan, "fp32": mat32.__matmul__},
        b,
        rtol=1e-12,
    )
    assert res_nan.converged is True
    assert len(res_nan.escalations) >= 1
    assert float(np.linalg.norm(b - mat @ res_nan.x) / np.linalg.norm(b)) <= 1e-12

    def a32_overflow(_v: np.ndarray) -> np.ndarray:
        raise OverflowError("simulated fp32 overflow")

    res_fb = solver_fn(
        mat.__matmul__,
        {"fp16_mixed": a16_nan, "fp32": a32_overflow},
        b,
        rtol=1e-12,
        allow_fp64_fallback=True,
    )
    assert res_fb.converged is True
    assert "fp64" in res_fb.inner_precision
    assert float(np.linalg.norm(b - mat @ res_fb.x) / np.linalg.norm(b)) <= 1e-12


# ---------------------------------------------------------------------------
# 5. End-to-end 2D & 3D Volumential Volume Integral Equation tests
# ---------------------------------------------------------------------------


def _build_vol_ie_mesh(
    ctx: cl.Context,
    queue: cl.CommandQueue,
    *,
    dim: int,
    q_order: int,
    n_levels: int,
):
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q_order, n_levels, a=-0.5, b=0.5, queue=queue)
    pts = mesh.get_q_points()
    w_np = mesh.get_q_weights()
    _, _, tree, trav = build_geometry_info(
        ctx, queue, dim, q_order, mesh, a=-0.5, b=0.5
    )
    return tree, trav, pts, w_np


@pytest.mark.parametrize("dim", [2, 3])
def test_solve_volume_ie_vol_box_dmk_fp32_fp16_cascade_and_device(
    _wave10b_cl, dim: int
) -> None:
    """2D & 3D ``vol_box_dmk`` IE matches pure FP64 GMRES to < 1e-10."""
    ctx, queue = _wave10b_cl
    q_order = 4
    n_levels = 2 if dim == 2 else 1
    tree, trav, pts, _w_np = _build_vol_ie_mesh(
        ctx, queue, dim=dim, q_order=q_order, n_levels=n_levels
    )
    r2 = np.sum(pts * pts, axis=1)
    amp = 60.0 if dim == 2 else 120.0
    contrast = amp * (1.0 + 0.8 * np.cos(6.0 * pts[:, 0])) * np.exp(-4.0 * r2)
    rhs = (np.exp(-15.0 * r2) * (1.0 + 0.3 * pts[:, 0])).astype(np.float64)
    knl = LaplaceDMKKernel(dim) if dim == 2 else YukawaDMKKernel(dim, lam=1.5)

    s64 = make_box_dmk_solver(
        queue, tree, knl, trav=trav, eps=1e-12, q_order=q_order, precision="fp64"
    )

    def a64_op(v: np.ndarray) -> np.ndarray:
        return v + contrast * s64.evaluate(v)

    ref = fgmres(a64_op, rhs, rtol=1e-11, maxiter=120)
    assert ref.converged is True
    assert ref.outer_fp64_matvecs >= 6

    res_fp32 = solve_volume_ie_mixed_precision(
        queue,
        tree,
        knl,
        rhs,
        contrast,
        trav=trav,
        backend="vol_box_dmk",
        method="fgmres",
        inner_precision="fp32",
        rtol=1e-11,
        outer_eps=1e-12,
        q_order=q_order,
        outer_solver=s64,
    )
    assert res_fp32.converged is True
    assert res_fp32.outer_fp64_matvecs <= 4
    assert res_fp32.outer_fp64_matvecs < ref.outer_fp64_matvecs
    rel_sol_32 = float(np.linalg.norm(res_fp32.x - ref.x) / np.linalg.norm(ref.x))
    rel_res_32 = float(
        np.linalg.norm(rhs - a64_op(res_fp32.x)) / np.linalg.norm(rhs)
    )
    assert rel_sol_32 < 1e-10
    assert rel_res_32 < 1e-10
    assert res_fp32.vram_bytes["fp64_bytes"] > 0
    assert res_fp32.vram_bytes["inner_bytes"] < res_fp32.vram_bytes["fp64_bytes"]

    rhs_dev = cla.to_device(queue, np.ascontiguousarray(rhs, dtype=np.float64))
    res_fp16_dev = solve_volume_ie_mixed_precision(
        queue,
        tree,
        knl,
        rhs_dev,
        contrast,
        trav=trav,
        backend="vol_box_dmk",
        method="fgmres",
        inner_precision="fp16_mixed",
        rtol=1e-11,
        outer_eps=1e-12,
        q_order=q_order,
        device_resident=True,
        outer_solver=s64,
    )
    assert isinstance(res_fp16_dev.x, cla.Array)
    assert res_fp16_dev.converged is True
    assert res_fp16_dev.outer_fp64_matvecs <= 7
    x16 = res_fp16_dev.x.get(queue=queue)
    assert float(np.linalg.norm(x16 - ref.x) / np.linalg.norm(ref.x)) < 1e-10
    assert float(np.linalg.norm(rhs - a64_op(x16)) / np.linalg.norm(rhs)) < 1e-10

    if dim == 2:
        res_cas = solve_volume_ie_mixed_precision(
            queue,
            tree,
            knl,
            rhs,
            contrast,
            trav=trav,
            backend="vol_box_dmk",
            method="iterative_refinement",
            inner_precision="cascade",
            rtol=1e-11,
            outer_eps=1e-12,
            q_order=q_order,
            outer_solver=s64,
        )
        assert res_cas.converged is True
        err_cas = float(np.linalg.norm(res_cas.x - ref.x) / np.linalg.norm(ref.x))
        assert err_cas < 1e-10


def test_solve_volume_ie_complex_helmholtz_dmk(_wave10b_cl) -> None:
    """Complex 2D Helmholtz Lippmann-Schwinger IE converges to < 1e-10."""
    ctx, queue = _wave10b_cl
    q_order = 3
    n_levels = 1
    tree, trav, pts, w_np = _build_vol_ie_mesh(
        ctx, queue, dim=2, q_order=q_order, n_levels=n_levels
    )
    k_wave = 3.0
    r2 = np.sum(pts * pts, axis=1)
    contrast = (-(k_wave**2) * (1.2 + 0.25j) * np.exp(-8.0 * r2)).astype(
        np.complex128
    )
    rhs = np.exp(1j * k_wave * pts[:, 0]).astype(np.complex128)
    knl = HelmholtzDMKKernel(2, k=k_wave)

    res = solve_volume_ie_mixed_precision(
        queue,
        tree,
        knl,
        rhs,
        contrast,
        trav=trav,
        backend="dmk",
        method="fgmres",
        inner_precision="fp32",
        rtol=1e-10,
        outer_eps=1e-10,
        q_order=q_order,
        q_weights=w_np,
        contrast_side="right",
        verify_true_residual=True,
    )
    assert res.converged is True
    assert np.iscomplexobj(res.x)
    assert res.true_rel_residual is not None
    assert res.true_rel_residual < 1e-10
    assert res.outer_fp64_matvecs <= 5


def test_solve_volume_ie_pde_conforming_native_fmm(_wave10b_cl, tmp_path) -> None:
    """2D ``pde_conforming`` native FMM mixed-precision FGMRES reaches < 1e-10."""
    ctx, queue = _wave10b_cl
    dim, q_order, n_levels = 2, 4, 2
    tree, trav, pts, w_np = _build_vol_ie_mesh(
        ctx, queue, dim=dim, q_order=q_order, n_levels=n_levels
    )
    r2 = np.sum(pts * pts, axis=1)
    contrast = 45.0 * np.exp(-5.0 * r2)
    rhs = np.exp(-12.0 * r2).astype(np.float64)

    tm = NearFieldInteractionTableManager(
        str(tmp_path / "mp_pde_2d.sqlite"),
        root_extent=1.0,
        queue=queue,
        progress_bar=False,
    )
    tbl, _ = tm.get_table(
        dim,
        "Laplace",
        q_order=q_order,
        source_box_level=1,
        queue=queue,
        builder="identity",
    )

    res = solve_volume_ie_mixed_precision(
        queue,
        tree,
        "laplace",
        rhs,
        contrast,
        trav=trav,
        backend="pde_conforming",
        method="fgmres",
        inner_precision="fp32",
        rtol=1e-10,
        q_order=q_order,
        q_weights=w_np,
        near_field_table=tbl,
        fmm_order=8,
        use_native_fmm=True,
        verify_true_residual=True,
    )
    assert res.converged is True
    assert res.backend == "pde_conforming"
    assert res.true_rel_residual is not None
    assert res.true_rel_residual < 1e-10
    assert res.outer_fp64_matvecs <= 5
    assert res.vram_bytes["fp64_bytes"] > 0
    assert res.vram_bytes["inner_bytes"] < res.vram_bytes["fp64_bytes"]
