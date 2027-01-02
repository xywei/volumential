# SPDX-License-Identifier: MIT
"""GMRES driver, smooth torus helper, and surface BIE benchmark harnesses."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, replace
from typing import Any

import numpy as np

from volumential.fmm._bie_common.solvers import (
    precond_timings,
    run_right_precond_gmres,
)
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
    n_u: int = 20, n_v: int = 10, quad_order: int = 12, *,
    major_radius: float = 1.0, minor_radius: float = 0.5,
) -> IntrinsicPatchSurface:
    """Build a smooth circular-cross-section torus patch surface."""
    surf = make_wavy_torus_patch_surface(
        n_u=n_u, n_v=n_v, quad_order=quad_order, major_radius=major_radius,
        minor_radius=minor_radius, wave_amp=0.0, wave_m=1, wave_n=1,
    )
    nm = f"smooth_torus_R{major_radius:g}_r{minor_radius:g}"
    return replace(surf, name=f"{nm}_{n_u}x{n_v}_q{quad_order}")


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


def _run_right_precond_gmres(
    n: int, is_complex: bool, apply_fn: Any, rhs: np.ndarray, *,
    preconditioner: Any = None, tol: float = 1e-10, restart: int = 50,
    maxiter: int = 200,
) -> tuple[int, float, list[float], np.ndarray, np.ndarray, float]:
    """Run right-preconditioned GMRES returning ``(info, ms, hist, x, b, bn)``."""
    info, ms, hist, x, b, bn, _ = run_right_precond_gmres(
        n, is_complex, apply_fn, rhs, preconditioner=preconditioner,
        tol=tol, restart=restart, maxiter=maxiter,
    )
    return info, ms, hist, x, b, bn


def solve_surface_bie_gmres(
    bie_op: CompiledSurfaceBIEOperator, rhs: np.ndarray, *,
    preconditioner: TwoLevelCoarseBIEPreconditioner | None = None,
    tol: float = 1e-10, restart: int = 50, maxiter: int = 200,
) -> SurfaceBIEGMRESResult:
    """Solve a second-kind surface BIE via right-preconditioned GMRES."""
    bie_op.reset_timers()
    info, ms, hist, x_sol, b, b_norm = _run_right_precond_gmres(
        bie_op.surface.n_nodes, bie_op.is_complex, bie_op.matvec, rhs,
        preconditioner=preconditioner, tol=tol, restart=restart, maxiter=maxiter,
    )
    p_set, p_app = precond_timings(preconditioner)
    near_ms, far_ms, n_mv = (
        bie_op.total_near_ms, bie_op.total_far_ms, bie_op.n_matvecs
    )
    final_res = float(np.linalg.norm(b - bie_op.matvec(x_sol)) / b_norm)
    return SurfaceBIEGMRESResult(
        info == 0 and final_res <= max(10.0 * tol, 1e-13), len(hist), final_res,
        p_set, ms, p_set + ms, float(near_ms), float(far_ms), p_app, int(n_mv),
        tuple(hist), x_sol,
    )


def _eval_direct_potential_at_targets(
    surface: IntrinsicPatchSurface, targets: np.ndarray, density: np.ndarray, *,
    kernel_family: KernelFamily, param: float,
    beta_dl: complex | float, gamma_sl: complex | float,
) -> np.ndarray:
    """Evaluate smooth off-surface layer potential at well-separated targets."""
    sw = density * surface.quad_weights
    diff = targets[:, None, :] - surface.nodes[None, :, :]
    is_c = (
        kernel_family == "helmholtz" or complex(beta_dl).imag != 0.0
        or complex(gamma_sl).imag != 0.0 or bool(np.iscomplexobj(density))
    )
    out = np.zeros(len(targets), dtype=np.complex128 if is_c else np.float64)
    for coeff, kind, nrm in (
        (beta_dl, "double", surface.normals[None, :, :]),
        (gamma_sl, "single", None),
    ):
        if abs(coeff) > 0.0:
            cv: Any = complex(coeff) if is_c else float(complex(coeff).real)
            spec_k: Any = BBQKernelSpec(kernel_family, kind, param)  # pyright: ignore[reportArgumentType]
            out = out + cv * (
                eval_windowed_kernel(diff, nrm, spec_k, part="full") @ sw
            )
    return out


@dataclass(frozen=True)
class CompiledNearFieldBenchmark:
    """Honest compiled Loopty comparison of dense vs hybrid near-field apply."""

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
        return asdict(self)


def benchmark_compiled_near_field(
    op: CompressedBBQOperator, *,
    op_sl_for_greens: CompressedBBQOperator | None = None,
    n_applies: int = 20, n_threads: int = 0, dense_breakeven: float = 0.85,
    reference_sample_panels: int = 8,
) -> CompiledNearFieldBenchmark:
    """Benchmark compiled dense CSR vs compiled hybrid near-field apply."""
    surface, spec = op.surface, op.spec
    mr = float(np.max(np.linalg.norm(surface.nodes, axis=-1)))
    u_bd, dudn_bd = greens_boundary_data_3d(
        surface.nodes, surface.normals, spec,
        np.array([1.8 * mr, -1.3 * mr, 1.5 * mr]),
    )
    den = CompiledDenseNearField.from_operator(op)
    hid = CompiledHybridNearField.from_operator(
        op, low_rank_format="row_id", dense_breakeven=dense_breakeven
    )
    huv = CompiledHybridNearField.from_operator(
        op, low_rank_format="uv", dense_breakeven=dense_breakeven
    )
    y_py = op.apply_near(u_bd)
    y_d, y_id, y_uv = (e.apply(u_bd, n_threads=n_threads) for e in (den, hid, huv))
    rn = max(float(np.linalg.norm(y_py)), 1e-30)
    p_d, p_id, p_uv = (
        float(np.linalg.norm(y - y_py) / rn) for y in (y_d, y_id, y_uv)
    )

    far_dl = CompiledFarFieldDirect.from_operator(op)
    if spec.family == "laplace" and spec.is_double and op_sl_for_greens is None:
        ones = np.ones(surface.n_nodes)
        d1 = (
            hid.apply(ones, n_threads=n_threads)
            + far_dl.apply(ones, n_threads=n_threads)
        )
        pde_err = float(np.linalg.norm(d1 + 0.5) / math.sqrt(surface.n_nodes) / 0.5)
    elif op_sl_for_greens is not None and spec.is_double:
        sl_nf = CompiledHybridNearField.from_operator(
            op_sl_for_greens, low_rank_format="row_id",
            dense_breakeven=dense_breakeven,
        )
        sl_far = CompiledFarFieldDirect.from_operator(op_sl_for_greens)
        s_val = (
            sl_nf.apply(dudn_bd, n_threads=n_threads)
            + sl_far.apply(dudn_bd, n_threads=n_threads)
        )
        d_val = y_id + far_dl.apply(u_bd, n_threads=n_threads)
        pde_err = float(
            np.linalg.norm((s_val - d_val) - 0.5 * u_bd)
            / max(float(np.linalg.norm(0.5 * u_bd)), 1e-30)
        )
    else:
        pde_err = p_id

    n_py = max(1, min(n_applies, 5))
    t0 = time.perf_counter()
    for _ in range(n_py):
        op.apply_near(u_bd)
    py_20 = (time.perf_counter() - t0) * 1e3 * (20.0 / float(n_py))
    s20 = 20.0 / float(max(1, n_applies))
    d20, id20, uv20 = (
        e.benchmark_applies(u_bd, n_applies=n_applies, n_threads=n_threads) * s20
        for e in (den, hid, huv)
    )
    pref = PolarDuffyQuadratureReference(
        surface, spec, op.config.tol, sample_panels=reference_sample_panels
    )
    cm = op.cost_metrics
    return CompiledNearFieldBenchmark(
        surface.name, spec.family, spec.layer_kind, float(spec.param),
        surface.quad_order, surface.n_panels, surface.n_nodes, float(op.config.tol),
        int(n_applies), int(n_threads), float(cm.setup_ms), den.stats.pack_ms,
        hid.stats.pack_ms, huv.stats.pack_ms, py_20, d20, id20, uv20,
        den.stats.storage_scalars, hid.stats.storage_scalars,
        huv.stats.storage_scalars, den.stats.apply_flops, hid.stats.apply_flops,
        huv.stats.apply_flops, hid.stats.n_dense_blocks,
        hid.stats.n_row_id_blocks + hid.stats.n_uv_blocks,
        huv.stats.n_dense_blocks, huv.stats.n_uv_blocks, p_d, p_id, p_uv, pde_err,
        int(pref.near_setup_flops), int(cm.self_setup_flops + cm.nbr_setup_flops),
        float(d20 / max(id20, 1e-9)), float(d20 / max(uv20, 1e-9)),
        float(py_20 / max(id20, 1e-9)),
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
        return asdict(self)


def _default_source_and_test_points(
    surface: IntrinsicPatchSurface, *, exterior_bvp: bool
) -> tuple[np.ndarray, np.ndarray]:
    """Select well-separated source and verification points for ``surface``."""
    nodes = surface.nodes
    mr = float(np.max(np.linalg.norm(nodes, axis=-1)))
    d0 = float(np.min(np.linalg.norm(nodes, axis=-1)))
    mid = surface.n_b // 2
    if not exterior_bvp:
        src = np.array([2.1 * mr, -1.6 * mr, 1.9 * mr])
        if "torus" in surface.name:
            rm = float(np.mean(np.hypot(nodes[:, 0], nodes[:, 1])))
            th = np.array([0.2, 1.8, 3.5, 5.1])
            return src, np.stack(
                [rm * np.cos(th), rm * np.sin(th), np.zeros_like(th)], axis=-1
            )
        if d0 > 0.25 * mr:
            s = 0.15 * d0
            return src, np.array([
                [0.0, 0.0, 0.0], [s, -0.5 * s, 0.3 * s],
                [-0.6 * s, 0.8 * s, -0.4 * s], [0.3 * s, 0.4 * s, 0.9 * s],
            ])
        st = min(0.35 * surface.mean_panel_h, 0.12 * mr)
        return src, np.stack([
            surface.panel_nodes[p, mid] - st * surface.panel_normals[p, mid]
            for p in np.linspace(0, surface.n_panels - 1, 4, dtype=int)
        ])
    p0, n0 = surface.panel_nodes[0, mid], surface.panel_normals[0, mid]
    if "torus" in surface.name:
        th0 = math.atan2(float(p0[1]), float(p0[0]))
        rm = float(np.mean(np.hypot(nodes[:, 0], nodes[:, 1])))
        src = np.array([rm * math.cos(th0), rm * math.sin(th0), 0.0])
        if float(np.min(np.linalg.norm(nodes - src[None, :], axis=-1))) < 0.08 * mr:
            src = p0 - 0.15 * mr * n0
    elif d0 > 0.25 * mr:
        src = np.array([0.12 * d0, -0.09 * d0, 0.11 * d0])
    else:
        src = p0 - 0.1 * mr * n0
    t_pts = mr * np.array([
        [2.2, 0.3, -0.4], [-1.9, 1.5, 0.6], [0.5, -2.1, 1.2], [-0.8, -0.9, -2.0]
    ])
    return src, t_pts


def benchmark_two_level_gmres(
    surface: IntrinsicPatchSurface, *, kernel_family: KernelFamily = "laplace",
    param: float = 0.0, tol: float = 1e-10, q_coarse: int = 4,
    use_self_smoother: bool = True, op_dl: CompressedBBQOperator | None = None,
    op_sl: CompressedBBQOperator | None = None,
    near_mode: NearBackendMode = "hybrid", n_threads: int = 0, maxiter: int = 100,
) -> PreconditionedGMRESBenchmark:
    """Benchmark unpreconditioned vs two-level coarse-preconditioned GMRES."""
    is_cfie = kernel_family == "helmholtz"
    alpha: complex | float = 0.5 if is_cfie else -0.5
    beta: complex | float = 1.0
    gamma: complex | float = -1j * max(float(param), 1.0) if is_cfie else 0.0
    if op_dl is None:
        cfg_d = CompressedBBQConfig(
            kernel=BBQKernelSpec(kernel_family, "double", param),
            tol=tol, windowed_dmk=False,
        )
        op_dl = CompressedBBQOperator(surface, cfg_d)
    if is_cfie and op_sl is None:
        cfg_s = CompressedBBQConfig(
            kernel=BBQKernelSpec(kernel_family, "single", param),
            tol=tol, windowed_dmk=False,
        )
        op_sl = CompressedBBQOperator(surface, cfg_s)
    src_pt, test_pts = _default_source_and_test_points(surface, exterior_bvp=is_cfie)
    se = BBQKernelSpec(kernel_family, "single", param)
    rhs_u, _ = greens_boundary_data_3d(surface.nodes, surface.normals, se, src_pt)
    u_ex, _ = greens_boundary_data_3d(test_pts, np.zeros_like(test_pts), se, src_pt)

    bie_op = CompiledSurfaceBIEOperator(
        alpha=alpha, op_dl=op_dl, beta=beta, op_sl=op_sl if is_cfie else None,
        gamma=gamma, near_mode=near_mode, n_threads=n_threads,
    )
    ru = solve_surface_bie_gmres(
        bie_op, rhs_u, preconditioner=None, tol=tol, maxiter=maxiter
    )
    pc = TwoLevelCoarseBIEPreconditioner(
        alpha=alpha, op_dl=op_dl, beta=beta, op_sl=op_sl if is_cfie else None,
        gamma=gamma, q_coarse=q_coarse, use_self_smoother=use_self_smoother,
        n_threads=n_threads,
    )
    rp = solve_surface_bie_gmres(
        bie_op, rhs_u, preconditioner=pc, tol=tol, maxiter=maxiter
    )

    def _err(sol: np.ndarray) -> float:
        u_ev = _eval_direct_potential_at_targets(
            surface, test_pts, sol, kernel_family=kernel_family,
            param=param, beta_dl=beta, gamma_sl=gamma,
        )
        return float(
            np.linalg.norm(u_ev - u_ex) / max(float(np.linalg.norm(u_ex)), 1e-30)
        )

    ps = pc.stats
    return PreconditionedGMRESBenchmark(
        surface.name, kernel_family,
        "exterior_dirichlet_cfie" if is_cfie else "interior_dirichlet_dl",
        float(param), surface.quad_order, int(q_coarse), surface.n_panels,
        surface.n_nodes, pc.n_coarse_dofs, float(tol), int(n_threads),
        ru.n_iterations, ru.converged, ru.final_rel_residual, ru.gmres_solve_ms,
        ru.near_apply_ms, ru.far_apply_ms, _err(ru.solution), rp.n_iterations,
        rp.converged, rp.final_rel_residual, ps.total_setup_ms,
        ps.coarse_far_eval_ms, ps.coarse_near_project_ms, ps.coarse_lu_ms,
        ps.self_inv_ms, rp.gmres_solve_ms, rp.near_apply_ms, rp.far_apply_ms,
        rp.precond_apply_ms, rp.total_ms, _err(rp.solution),
        float(ru.n_iterations) / float(max(rp.n_iterations, 1)),
        float(ru.gmres_solve_ms) / float(max(rp.total_ms, 1e-9)),
        float(ru.gmres_solve_ms) / float(max(rp.gmres_solve_ms, 1e-9)),
    )
