# SPDX-License-Identifier: MIT
"""GMRES driver, smooth torus helper, and surface BIE benchmark harnesses."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse.linalg import LinearOperator, gmres

from volumential.fmm.compressed_bbq import (
    BBQKernelSpec,
    CompressedBBQConfig,
    CompressedBBQOperator,
    IntrinsicPatchSurface,
    KernelFamily,
    PolarDuffyQuadratureReference,
    eval_windowed_kernel,
    greens_boundary_data_3d,
    make_wavy_torus_patch_surface,
)
from volumential.fmm.fast_surface_bie._backend import NearBackendMode
from volumential.fmm.fast_surface_bie.far_field import (
    CompiledFarFieldDirect,
    CompiledSurfaceBIEOperator,
)
from volumential.fmm.fast_surface_bie.near_field import (
    CompiledDenseNearField,
    CompiledHybridNearField,
)
from volumential.fmm.fast_surface_bie.preconditioner import (
    TwoLevelCoarseBIEPreconditioner,
)


def make_smooth_torus_patch_surface(
    n_u: int = 20,
    n_v: int = 10,
    quad_order: int = 12,
    *,
    major_radius: float = 1.0,
    minor_radius: float = 0.5,
) -> IntrinsicPatchSurface:
    """Build a smooth circular-cross-section torus patch surface.

    Parameters
    ----------
    n_u:
        Number of patches around the toroidal direction.
    n_v:
        Number of patches around the poloidal direction.
    quad_order:
        Per-axis Gauss--Legendre quadrature order ``q`` per patch.
    major_radius:
        Major torus radius :math:`R`.
    minor_radius:
        Minor tube radius :math:`r < R`.
    """
    surf = make_wavy_torus_patch_surface(
        n_u=n_u,
        n_v=n_v,
        quad_order=quad_order,
        major_radius=major_radius,
        minor_radius=minor_radius,
        wave_amp=0.0,
        wave_m=1,
        wave_n=1,
    )
    return IntrinsicPatchSurface(
        name=(
            f"smooth_torus_R{major_radius:g}_r{minor_radius:g}"
            f"_{n_u}x{n_v}_q{quad_order}"
        ),
        n_panels=surf.n_panels,
        quad_order=surf.quad_order,
        gl_x=surf.gl_x,
        gl_w=surf.gl_w,
        panel_nodes=surf.panel_nodes,
        panel_normals=surf.panel_normals,
        panel_jacobians=surf.panel_jacobians,
        panel_weights=surf.panel_weights,
        panel_corners=surf.panel_corners,
        panel_centers=surf.panel_centers,
        panel_radii=surf.panel_radii,
        panel_widths=surf.panel_widths,
        touching_neighbors=surf.touching_neighbors,
        metric_anisotropy=surf.metric_anisotropy,
    )


@dataclass(frozen=True)
class SurfaceBIEGMRESResult:
    """Result and wall-time breakdown from :func:`solve_surface_bie_gmres`."""

    converged: bool
    n_iterations: int
    final_rel_residual: float
    precond_setup_ms: float
    gmres_solve_ms: float
    total_ms: float
    near_apply_ms: float
    far_apply_ms: float
    precond_apply_ms: float
    n_matvecs: int
    residual_history: tuple[float, ...]
    solution: np.ndarray


def solve_surface_bie_gmres(
    bie_op: CompiledSurfaceBIEOperator,
    rhs: np.ndarray,
    *,
    preconditioner: TwoLevelCoarseBIEPreconditioner | None = None,
    tol: float = 1e-10,
    restart: int = 50,
    maxiter: int = 200,
) -> SurfaceBIEGMRESResult:
    """Solve a second-kind surface BIE via right-preconditioned GMRES.

    Monitors the true unpreconditioned relative residual
    :math:`\\|b - A x\\|_2 / \\|b\\|_2` identically for both unpreconditioned
    and right-preconditioned solves.
    """
    n = bie_op.surface.n_nodes
    is_cplx = bie_op.is_complex or bool(np.iscomplexobj(rhs))
    dt = np.dtype(np.complex128 if is_cplx else np.float64)
    b = np.ascontiguousarray(rhs, dtype=dt).reshape(n)
    b_norm = max(float(np.linalg.norm(b)), 1e-30)

    bie_op.reset_timers()
    if preconditioner is not None:
        preconditioner.reset_timers()

    def _matvec(v: np.ndarray) -> np.ndarray:
        if preconditioner is not None:
            v_p = preconditioner.apply(v)
            return bie_op.matvec(v_p)
        return bie_op.matvec(v)

    linop = LinearOperator((n, n), matvec=_matvec, dtype=dt)  # pyright: ignore[reportCallIssue]
    history: list[float] = []

    def _cb(pr_norm: float) -> None:
        history.append(float(pr_norm))

    t0 = time.perf_counter()
    y_sol, info = gmres(
        linop,
        b,
        rtol=float(tol),
        atol=0.0,
        restart=int(restart),
        maxiter=int(maxiter),
        callback=_cb,
        callback_type="pr_norm",
    )
    if preconditioner is not None:
        x_sol = preconditioner.apply(y_sol)
    else:
        x_sol = np.asarray(y_sol, dtype=dt)
    gmres_ms = (time.perf_counter() - t0) * 1e3

    # Verify true unpreconditioned residual without distorting solve timers
    near_ms = bie_op.total_near_ms
    far_ms = bie_op.total_far_ms
    n_mv = bie_op.n_matvecs
    precond_apply_ms = (
        preconditioner.total_apply_ms if preconditioner is not None else 0.0
    )
    precond_setup_ms = (
        preconditioner.stats.total_setup_ms if preconditioner is not None else 0.0
    )

    r_true = b - bie_op.matvec(x_sol)
    final_rel_res = float(np.linalg.norm(r_true) / b_norm)
    return SurfaceBIEGMRESResult(
        converged=(int(info) == 0 and final_rel_res <= max(10.0 * tol, 1e-13)),
        n_iterations=len(history),
        final_rel_residual=final_rel_res,
        precond_setup_ms=float(precond_setup_ms),
        gmres_solve_ms=float(gmres_ms),
        total_ms=float(precond_setup_ms + gmres_ms),
        near_apply_ms=float(near_ms),
        far_apply_ms=float(far_ms),
        precond_apply_ms=float(precond_apply_ms),
        n_matvecs=int(n_mv),
        residual_history=tuple(history),
        solution=x_sol,
    )


def _eval_direct_potential_at_targets(
    surface: IntrinsicPatchSurface,
    targets: np.ndarray,
    density: np.ndarray,
    *,
    kernel_family: KernelFamily,
    param: float,
    beta_dl: complex | float,
    gamma_sl: complex | float,
) -> np.ndarray:
    """Evaluate smooth off-surface layer potential at well-separated targets."""
    sw = density * surface.quad_weights
    diff = targets[:, None, :] - surface.nodes[None, :, :]
    is_cplx = (
        kernel_family == "helmholtz"
        or complex(beta_dl).imag != 0.0
        or complex(gamma_sl).imag != 0.0
        or bool(np.iscomplexobj(density))
    )
    dt = np.complex128 if is_cplx else np.float64
    out = np.zeros(len(targets), dtype=dt)
    if abs(beta_dl) > 0.0:
        spec_dl = BBQKernelSpec(kernel_family, "double", param)
        k_dl = eval_windowed_kernel(
            diff, surface.normals[None, :, :], spec_dl, part="full"
        )
        b_val: Any = complex(beta_dl) if is_cplx else float(complex(beta_dl).real)
        out = out + b_val * (k_dl @ sw)
    if abs(gamma_sl) > 0.0:
        spec_sl = BBQKernelSpec(kernel_family, "single", param)
        k_sl = eval_windowed_kernel(diff, None, spec_sl, part="full")
        g_val: Any = complex(gamma_sl) if is_cplx else float(complex(gamma_sl).real)
        out = out + g_val * (k_sl @ sw)
    return out


@dataclass(frozen=True)
class CompiledNearFieldBenchmark:
    """Honest compiled C99+OpenMP comparison of dense vs hybrid near-field apply."""

    geometry: str
    kernel_family: str
    layer_kind: str
    param: float
    quad_order: int
    n_panels: int
    n_nodes: int
    tol: float
    n_applies: int
    n_threads: int
    setup_ms: float
    dense_pack_ms: float
    hybrid_row_id_pack_ms: float
    hybrid_uv_pack_ms: float
    python_near_apply_ms_20: float
    compiled_dense_apply_ms_20: float
    compiled_hybrid_row_id_apply_ms_20: float
    compiled_hybrid_uv_apply_ms_20: float
    dense_storage_scalars: int
    hybrid_row_id_storage_scalars: int
    hybrid_uv_storage_scalars: int
    dense_apply_flops: int
    hybrid_row_id_apply_flops: int
    hybrid_uv_apply_flops: int
    hybrid_row_id_dense_blocks: int
    hybrid_row_id_lr_blocks: int
    hybrid_uv_dense_blocks: int
    hybrid_uv_lr_blocks: int
    parity_dense_vs_python: float
    parity_hybrid_row_id_vs_python: float
    parity_hybrid_uv_vs_python: float
    pde_accuracy_err: float
    polar_duffy_setup_flops: int
    compressed_setup_flops: int
    speedup_hybrid_row_id_vs_dense: float
    speedup_hybrid_uv_vs_dense: float
    speedup_hybrid_row_id_vs_python: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize benchmark record into a JSON-compatible dictionary."""
        return {
            "geometry": self.geometry,
            "kernel_family": self.kernel_family,
            "layer_kind": self.layer_kind,
            "param": self.param,
            "quad_order": self.quad_order,
            "n_panels": self.n_panels,
            "n_nodes": self.n_nodes,
            "tol": self.tol,
            "n_applies": self.n_applies,
            "n_threads": self.n_threads,
            "setup_ms": self.setup_ms,
            "dense_pack_ms": self.dense_pack_ms,
            "hybrid_row_id_pack_ms": self.hybrid_row_id_pack_ms,
            "hybrid_uv_pack_ms": self.hybrid_uv_pack_ms,
            "python_near_apply_ms_20": self.python_near_apply_ms_20,
            "compiled_dense_apply_ms_20": self.compiled_dense_apply_ms_20,
            "compiled_hybrid_row_id_apply_ms_20": (
                self.compiled_hybrid_row_id_apply_ms_20
            ),
            "compiled_hybrid_uv_apply_ms_20": self.compiled_hybrid_uv_apply_ms_20,
            "dense_storage_scalars": self.dense_storage_scalars,
            "hybrid_row_id_storage_scalars": self.hybrid_row_id_storage_scalars,
            "hybrid_uv_storage_scalars": self.hybrid_uv_storage_scalars,
            "dense_apply_flops": self.dense_apply_flops,
            "hybrid_row_id_apply_flops": self.hybrid_row_id_apply_flops,
            "hybrid_uv_apply_flops": self.hybrid_uv_apply_flops,
            "hybrid_row_id_dense_blocks": self.hybrid_row_id_dense_blocks,
            "hybrid_row_id_lr_blocks": self.hybrid_row_id_lr_blocks,
            "hybrid_uv_dense_blocks": self.hybrid_uv_dense_blocks,
            "hybrid_uv_lr_blocks": self.hybrid_uv_lr_blocks,
            "parity_dense_vs_python": self.parity_dense_vs_python,
            "parity_hybrid_row_id_vs_python": self.parity_hybrid_row_id_vs_python,
            "parity_hybrid_uv_vs_python": self.parity_hybrid_uv_vs_python,
            "pde_accuracy_err": self.pde_accuracy_err,
            "polar_duffy_setup_flops": self.polar_duffy_setup_flops,
            "compressed_setup_flops": self.compressed_setup_flops,
            "speedup_hybrid_row_id_vs_dense": self.speedup_hybrid_row_id_vs_dense,
            "speedup_hybrid_uv_vs_dense": self.speedup_hybrid_uv_vs_dense,
            "speedup_hybrid_row_id_vs_python": self.speedup_hybrid_row_id_vs_python,
        }


def benchmark_compiled_near_field(
    op: CompressedBBQOperator,
    *,
    op_sl_for_greens: CompressedBBQOperator | None = None,
    n_applies: int = 20,
    n_threads: int = 0,
    dense_breakeven: float = 0.85,
    reference_sample_panels: int = 8,
) -> CompiledNearFieldBenchmark:
    """Benchmark compiled dense CSR vs compiled hybrid near-field apply on ``op``."""
    surface = op.surface
    spec = op.spec
    max_rad = float(np.max(np.linalg.norm(surface.nodes, axis=-1)))
    x0 = np.array(
        [1.8 * max_rad, -1.3 * max_rad, 1.5 * max_rad], dtype=np.float64
    )
    u_bd, dudn_bd = greens_boundary_data_3d(
        surface.nodes, surface.normals, spec, x0
    )
    vec = u_bd

    dense_nf = CompiledDenseNearField.from_operator(op)
    hyb_id = CompiledHybridNearField.from_operator(
        op, low_rank_format="row_id", dense_breakeven=dense_breakeven
    )
    hyb_uv = CompiledHybridNearField.from_operator(
        op, low_rank_format="uv", dense_breakeven=dense_breakeven
    )

    # Exact parity checks against Python CompressedBBQOperator.apply_near
    y_py = op.apply_near(vec)
    y_den = dense_nf.apply(vec, n_threads=n_threads)
    y_id = hyb_id.apply(vec, n_threads=n_threads)
    y_uv = hyb_uv.apply(vec, n_threads=n_threads)
    ref_nrm = max(float(np.linalg.norm(y_py)), 1e-30)
    par_den = float(np.linalg.norm(y_den - y_py) / ref_nrm)
    par_id = float(np.linalg.norm(y_id - y_py) / ref_nrm)
    par_uv = float(np.linalg.norm(y_uv - y_py) / ref_nrm)

    # PDE / Green's accuracy check via compiled far-field
    far_dl = CompiledFarFieldDirect.from_operator(op)
    if spec.family == "laplace" and spec.is_double and op_sl_for_greens is None:
        ones = np.ones(surface.n_nodes, dtype=np.float64)
        d_ones = hyb_id.apply(ones, n_threads=n_threads) + far_dl.apply(
            ones, n_threads=n_threads
        )
        pde_err = float(
            np.linalg.norm(d_ones + 0.5) / math.sqrt(surface.n_nodes) / 0.5
        )
    elif op_sl_for_greens is not None and spec.is_double:
        sl_nf = CompiledHybridNearField.from_operator(
            op_sl_for_greens,
            low_rank_format="row_id",
            dense_breakeven=dense_breakeven,
        )
        sl_far = CompiledFarFieldDirect.from_operator(op_sl_for_greens)
        s_val = sl_nf.apply(dudn_bd, n_threads=n_threads) + sl_far.apply(
            dudn_bd, n_threads=n_threads
        )
        d_val = y_id + far_dl.apply(u_bd, n_threads=n_threads)
        pde_err = float(
            np.linalg.norm((s_val - d_val) - 0.5 * u_bd)
            / max(float(np.linalg.norm(0.5 * u_bd)), 1e-30)
        )
    else:
        pde_err = float(par_id)

    # Timed 20-apply runs (scale cleanly if n_applies != 20)
    scale_20 = 20.0 / float(max(1, n_applies))
    t_py0 = time.perf_counter()
    for _ in range(max(1, min(n_applies, 5))):
        _ = op.apply_near(vec)
    py_ms_20 = (
        (time.perf_counter() - t_py0)
        * 1e3
        * (20.0 / float(max(1, min(n_applies, 5))))
    )

    den_ms_20 = (
        dense_nf.benchmark_applies(vec, n_applies=n_applies, n_threads=n_threads)
        * scale_20
    )
    id_ms_20 = (
        hyb_id.benchmark_applies(vec, n_applies=n_applies, n_threads=n_threads)
        * scale_20
    )
    uv_ms_20 = (
        hyb_uv.benchmark_applies(vec, n_applies=n_applies, n_threads=n_threads)
        * scale_20
    )

    polar_ref = PolarDuffyQuadratureReference(
        surface, spec, op.config.tol, sample_panels=reference_sample_panels
    )
    return CompiledNearFieldBenchmark(
        geometry=surface.name,
        kernel_family=spec.family,
        layer_kind=spec.layer_kind,
        param=float(spec.param),
        quad_order=surface.quad_order,
        n_panels=surface.n_panels,
        n_nodes=surface.n_nodes,
        tol=float(op.config.tol),
        n_applies=int(n_applies),
        n_threads=int(n_threads),
        setup_ms=float(op.cost_metrics.setup_ms),
        dense_pack_ms=float(dense_nf.stats.pack_ms),
        hybrid_row_id_pack_ms=float(hyb_id.stats.pack_ms),
        hybrid_uv_pack_ms=float(hyb_uv.stats.pack_ms),
        python_near_apply_ms_20=float(py_ms_20),
        compiled_dense_apply_ms_20=float(den_ms_20),
        compiled_hybrid_row_id_apply_ms_20=float(id_ms_20),
        compiled_hybrid_uv_apply_ms_20=float(uv_ms_20),
        dense_storage_scalars=dense_nf.stats.storage_scalars,
        hybrid_row_id_storage_scalars=hyb_id.stats.storage_scalars,
        hybrid_uv_storage_scalars=hyb_uv.stats.storage_scalars,
        dense_apply_flops=dense_nf.stats.apply_flops,
        hybrid_row_id_apply_flops=hyb_id.stats.apply_flops,
        hybrid_uv_apply_flops=hyb_uv.stats.apply_flops,
        hybrid_row_id_dense_blocks=hyb_id.stats.n_dense_blocks,
        hybrid_row_id_lr_blocks=(
            hyb_id.stats.n_row_id_blocks + hyb_id.stats.n_uv_blocks
        ),
        hybrid_uv_dense_blocks=hyb_uv.stats.n_dense_blocks,
        hybrid_uv_lr_blocks=hyb_uv.stats.n_uv_blocks,
        parity_dense_vs_python=par_den,
        parity_hybrid_row_id_vs_python=par_id,
        parity_hybrid_uv_vs_python=par_uv,
        pde_accuracy_err=pde_err,
        polar_duffy_setup_flops=int(polar_ref.near_setup_flops),
        compressed_setup_flops=int(
            op.cost_metrics.self_setup_flops + op.cost_metrics.nbr_setup_flops
        ),
        speedup_hybrid_row_id_vs_dense=float(den_ms_20 / max(id_ms_20, 1e-9)),
        speedup_hybrid_uv_vs_dense=float(den_ms_20 / max(uv_ms_20, 1e-9)),
        speedup_hybrid_row_id_vs_python=float(py_ms_20 / max(id_ms_20, 1e-9)),
    )


@dataclass(frozen=True)
class PreconditionedGMRESBenchmark:
    """Head-to-head unpreconditioned vs two-level coarse-preconditioned GMRES."""

    geometry: str
    kernel_family: str
    bie_formulation: str
    param: float
    quad_order: int
    q_coarse: int
    n_panels: int
    n_fine_dofs: int
    n_coarse_dofs: int
    tol: float
    n_threads: int
    unprecond_iters: int
    unprecond_converged: bool
    unprecond_rel_residual: float
    unprecond_solve_ms: float
    unprecond_near_ms: float
    unprecond_far_ms: float
    unprecond_pde_err: float
    precond_iters: int
    precond_converged: bool
    precond_rel_residual: float
    precond_setup_ms: float
    precond_coarse_far_ms: float
    precond_coarse_near_ms: float
    precond_coarse_lu_ms: float
    precond_self_inv_ms: float
    precond_solve_ms: float
    precond_near_ms: float
    precond_far_ms: float
    precond_apply_ms: float
    precond_total_ms: float
    precond_pde_err: float
    iter_reduction_factor: float
    total_wall_speedup: float
    solve_only_speedup: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize GMRES comparison record to a JSON-compatible dictionary."""
        return {
            "geometry": self.geometry,
            "kernel_family": self.kernel_family,
            "bie_formulation": self.bie_formulation,
            "param": self.param,
            "quad_order": self.quad_order,
            "q_coarse": self.q_coarse,
            "n_panels": self.n_panels,
            "n_fine_dofs": self.n_fine_dofs,
            "n_coarse_dofs": self.n_coarse_dofs,
            "tol": self.tol,
            "n_threads": self.n_threads,
            "unprecond_iters": self.unprecond_iters,
            "unprecond_converged": self.unprecond_converged,
            "unprecond_rel_residual": self.unprecond_rel_residual,
            "unprecond_solve_ms": self.unprecond_solve_ms,
            "unprecond_near_ms": self.unprecond_near_ms,
            "unprecond_far_ms": self.unprecond_far_ms,
            "unprecond_pde_err": self.unprecond_pde_err,
            "precond_iters": self.precond_iters,
            "precond_converged": self.precond_converged,
            "precond_rel_residual": self.precond_rel_residual,
            "precond_setup_ms": self.precond_setup_ms,
            "precond_coarse_far_ms": self.precond_coarse_far_ms,
            "precond_coarse_near_ms": self.precond_coarse_near_ms,
            "precond_coarse_lu_ms": self.precond_coarse_lu_ms,
            "precond_self_inv_ms": self.precond_self_inv_ms,
            "precond_solve_ms": self.precond_solve_ms,
            "precond_near_ms": self.precond_near_ms,
            "precond_far_ms": self.precond_far_ms,
            "precond_apply_ms": self.precond_apply_ms,
            "precond_total_ms": self.precond_total_ms,
            "precond_pde_err": self.precond_pde_err,
            "iter_reduction_factor": self.iter_reduction_factor,
            "total_wall_speedup": self.total_wall_speedup,
            "solve_only_speedup": self.solve_only_speedup,
        }


def _default_source_and_test_points(
    surface: IntrinsicPatchSurface, *, exterior_bvp: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Select well-separated source and verification points for ``surface``."""
    nodes = surface.nodes
    max_rad = float(np.max(np.linalg.norm(nodes, axis=-1)))
    if not exterior_bvp:
        # Interior Dirichlet BVP: exterior source, deep well-separated interior
        # verification points (so smooth direct evaluation is exact to ~tol)
        src = np.array(
            [2.1 * max_rad, -1.6 * max_rad, 1.9 * max_rad], dtype=np.float64
        )
        d_orig = float(np.min(np.linalg.norm(nodes, axis=-1)))
        if "torus" in surface.name:
            rho_mean = float(np.mean(np.hypot(nodes[:, 0], nodes[:, 1])))
            thetas = np.array([0.2, 1.8, 3.5, 5.1], dtype=np.float64)
            t_pts = np.stack(
                [
                    rho_mean * np.cos(thetas),
                    rho_mean * np.sin(thetas),
                    np.zeros_like(thetas),
                ],
                axis=-1,
            )
        elif d_orig > 0.25 * max_rad:
            s = 0.15 * d_orig
            t_pts = np.array(
                [
                    [0.0, 0.0, 0.0],
                    [s, -0.5 * s, 0.3 * s],
                    [-0.6 * s, 0.8 * s, -0.4 * s],
                    [0.3 * s, 0.4 * s, 0.9 * s],
                ],
                dtype=np.float64,
            )
        else:
            step = min(0.35 * surface.mean_panel_h, 0.12 * max_rad)
            idxs = np.linspace(0, surface.n_panels - 1, 4, dtype=int)
            mid = surface.n_b // 2
            t_pts = np.stack(
                [
                    surface.panel_nodes[p, mid]
                    - step * surface.panel_normals[p, mid]
                    for p in idxs
                ],
                axis=0,
            )
        return src, t_pts

    # Exterior Dirichlet BVP (CFIE): interior source, exterior test points
    d_orig = float(np.min(np.linalg.norm(nodes, axis=-1)))
    if "torus" in surface.name:
        p0 = surface.panel_nodes[0, surface.n_b // 2]
        n0 = surface.panel_normals[0, surface.n_b // 2]
        th0 = math.atan2(float(p0[1]), float(p0[0]))
        rho_mean = float(np.mean(np.hypot(nodes[:, 0], nodes[:, 1])))
        src = np.array(
            [rho_mean * math.cos(th0), rho_mean * math.sin(th0), 0.0],
            dtype=np.float64,
        )
        d_src = float(np.min(np.linalg.norm(nodes - src[None, :], axis=-1)))
        if d_src < 0.08 * max_rad:
            src = p0 - 0.15 * max_rad * n0
    elif d_orig > 0.25 * max_rad:
        src = np.array(
            [0.12 * d_orig, -0.09 * d_orig, 0.11 * d_orig], dtype=np.float64
        )
    else:
        src = surface.panel_nodes[0, surface.n_b // 2] - 0.1 * max_rad * (
            surface.panel_normals[0, surface.n_b // 2]
        )

    t_pts = np.array(
        [
            [2.2 * max_rad, 0.3 * max_rad, -0.4 * max_rad],
            [-1.9 * max_rad, 1.5 * max_rad, 0.6 * max_rad],
            [0.5 * max_rad, -2.1 * max_rad, 1.2 * max_rad],
            [-0.8 * max_rad, -0.9 * max_rad, -2.0 * max_rad],
        ],
        dtype=np.float64,
    )
    return src, t_pts


def benchmark_two_level_gmres(
    surface: IntrinsicPatchSurface,
    *,
    kernel_family: KernelFamily = "laplace",
    param: float = 0.0,
    tol: float = 1e-10,
    q_coarse: int = 4,
    use_self_smoother: bool = True,
    op_dl: CompressedBBQOperator | None = None,
    op_sl: CompressedBBQOperator | None = None,
    near_mode: NearBackendMode = "hybrid",
    n_threads: int = 0,
    maxiter: int = 100,
) -> PreconditionedGMRESBenchmark:
    """Benchmark unpreconditioned vs two-level coarse-preconditioned GMRES.

    Uses interior Dirichlet double-layer ``(-1/2 I + D) mu = g`` for Laplace
    and Yukawa, and resonance-free exterior Dirichlet CFIE
    ``(+1/2 I + D - i * k * S) mu = g`` for Helmholtz.
    """
    is_cfie = kernel_family == "helmholtz"
    if is_cfie:
        alpha: complex | float = 0.5
        beta: complex | float = 1.0
        eta = max(float(param), 1.0)
        gamma: complex | float = -1j * eta
        form_name = "exterior_dirichlet_cfie"
    else:
        alpha = -0.5
        beta = 1.0
        gamma = 0.0
        form_name = "interior_dirichlet_dl"

    if op_dl is None:
        op_dl = CompressedBBQOperator(
            surface,
            CompressedBBQConfig(
                kernel=BBQKernelSpec(kernel_family, "double", param),
                tol=tol,
                windowed_dmk=False,
            ),
        )
    if is_cfie and op_sl is None:
        op_sl = CompressedBBQOperator(
            surface,
            CompressedBBQConfig(
                kernel=BBQKernelSpec(kernel_family, "single", param),
                tol=tol,
                windowed_dmk=False,
            ),
        )

    src_pt, test_pts = _default_source_and_test_points(
        surface, exterior_bvp=is_cfie
    )
    spec_eval = BBQKernelSpec(kernel_family, "single", param)
    rhs_u, _ = greens_boundary_data_3d(
        surface.nodes, surface.normals, spec_eval, src_pt
    )
    u_exact, _ = greens_boundary_data_3d(
        test_pts, np.zeros_like(test_pts), spec_eval, src_pt
    )

    bie_op = CompiledSurfaceBIEOperator(
        alpha=alpha,
        op_dl=op_dl,
        beta=beta,
        op_sl=op_sl if is_cfie else None,
        gamma=gamma,
        near_mode=near_mode,
        n_threads=n_threads,
    )

    res_unp = solve_surface_bie_gmres(
        bie_op, rhs_u, preconditioner=None, tol=tol, maxiter=maxiter
    )
    u_unp = _eval_direct_potential_at_targets(
        surface,
        test_pts,
        res_unp.solution,
        kernel_family=kernel_family,
        param=param,
        beta_dl=beta,
        gamma_sl=gamma,
    )
    err_unp = float(
        np.linalg.norm(u_unp - u_exact)
        / max(float(np.linalg.norm(u_exact)), 1e-30)
    )

    precond = TwoLevelCoarseBIEPreconditioner(
        alpha=alpha,
        op_dl=op_dl,
        beta=beta,
        op_sl=op_sl if is_cfie else None,
        gamma=gamma,
        q_coarse=q_coarse,
        use_self_smoother=use_self_smoother,
        n_threads=n_threads,
    )
    res_pre = solve_surface_bie_gmres(
        bie_op, rhs_u, preconditioner=precond, tol=tol, maxiter=maxiter
    )
    u_pre = _eval_direct_potential_at_targets(
        surface,
        test_pts,
        res_pre.solution,
        kernel_family=kernel_family,
        param=param,
        beta_dl=beta,
        gamma_sl=gamma,
    )
    err_pre = float(
        np.linalg.norm(u_pre - u_exact)
        / max(float(np.linalg.norm(u_exact)), 1e-30)
    )

    return PreconditionedGMRESBenchmark(
        geometry=surface.name,
        kernel_family=kernel_family,
        bie_formulation=form_name,
        param=float(param),
        quad_order=surface.quad_order,
        q_coarse=int(q_coarse),
        n_panels=surface.n_panels,
        n_fine_dofs=surface.n_nodes,
        n_coarse_dofs=precond.n_coarse_dofs,
        tol=float(tol),
        n_threads=int(n_threads),
        unprecond_iters=res_unp.n_iterations,
        unprecond_converged=res_unp.converged,
        unprecond_rel_residual=res_unp.final_rel_residual,
        unprecond_solve_ms=res_unp.gmres_solve_ms,
        unprecond_near_ms=res_unp.near_apply_ms,
        unprecond_far_ms=res_unp.far_apply_ms,
        unprecond_pde_err=err_unp,
        precond_iters=res_pre.n_iterations,
        precond_converged=res_pre.converged,
        precond_rel_residual=res_pre.final_rel_residual,
        precond_setup_ms=precond.stats.total_setup_ms,
        precond_coarse_far_ms=precond.stats.coarse_far_eval_ms,
        precond_coarse_near_ms=precond.stats.coarse_near_project_ms,
        precond_coarse_lu_ms=precond.stats.coarse_lu_ms,
        precond_self_inv_ms=precond.stats.self_inv_ms,
        precond_solve_ms=res_pre.gmres_solve_ms,
        precond_near_ms=res_pre.near_apply_ms,
        precond_far_ms=res_pre.far_apply_ms,
        precond_apply_ms=res_pre.precond_apply_ms,
        precond_total_ms=res_pre.total_ms,
        precond_pde_err=err_pre,
        iter_reduction_factor=float(res_unp.n_iterations)
        / float(max(res_pre.n_iterations, 1)),
        total_wall_speedup=float(res_unp.gmres_solve_ms)
        / float(max(res_pre.total_ms, 1e-9)),
        solve_only_speedup=float(res_unp.gmres_solve_ms)
        / float(max(res_pre.gmres_solve_ms, 1e-9)),
    )

