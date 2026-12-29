# SPDX-License-Identifier: MIT
"""Multilevel volume potential and uniform/adaptive Laplace BVP drivers.

Evaluates the 3D Laplace volume potential on uniform and adaptive octree
leaf grids and couples extended sources with jump-adapted surface panel
meshes and the double-layer BIE solver to solve the interior Dirichlet
problem.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.classical_kernels_native import (
    AdaptiveClassicalFMM,
    classical_direct_eval,
)
from volumential.fmm.cutcell_local_fit.adaptive import AdaptiveExtensionResult
from volumential.fmm.cutcell_local_fit.basis import (
    _DEFAULT_PANEL_C,
    _DEFAULT_PANEL_EPS,
    _LEG_VANDER_8_INV,
    _LENDER_SEARCH_LIMIT,
    _cached_leggauss,
)
from volumential.fmm.cutcell_local_fit.extension import (
    LocalCutCellExtension,
    LocalExtensionResult,
)
from volumential.fmm.cutcell_local_fit.panels import (
    FaceJumpIndex,
    PanelRefinementResult,
    adapt_panels_by_face_jumps,
    compute_panel_jump_indicator,
)
from volumential.fmm.cutcell_local_fit.surface import ParametricSurface3D
from volumential.fmm.cutcell_local_fit.surface_bie import (
    _eval_double_layer_interior,
    _solve_surface_double_layer_bie,
)
from volumential.mesh._uniform_boxes import (
    BOX_NODES as _BOX_NODES,
    NODES_PER_BOX as _NODES_PER_BOX,
    Q as _Q,
    W as _W8,
    tensor_points as _tensor_points,
)
from volumential.tables.identity import identity_cardinal_rows


def _resample_box_density_3d(
    f_boxes: np.ndarray, target_nodes_1d: np.ndarray
) -> np.ndarray:
    """Resample ``(n_box, 512)`` degree-7 leaf polynomials onto ``m^3`` 1D nodes."""
    mat = legvander(target_nodes_1d, _Q - 1) @ _LEG_VANDER_8_INV  # (m, 8)
    arr = f_boxes.reshape(-1, _Q, _Q, _Q)
    arr = np.tensordot(arr, mat, axes=([1], [1]))  # (n, 8, 8, m)
    arr = np.tensordot(arr, mat, axes=([1], [1]))  # (n, 8, m, m)
    arr = np.tensordot(arr, mat, axes=([1], [1]))  # (n, m, m, m)
    return arr.reshape(len(f_boxes), -1)


def _eval_volume_potential_multilevel(
    leaf_lower: np.ndarray,
    leaf_h: np.ndarray,
    density: np.ndarray,
    targets: np.ndarray,
    *,
    fmm_tol: float = 1.0e-12,
    workers: int = 1,
) -> np.ndarray:
    """Evaluate 3D Laplace volume potential ``V[F]`` for uniform or adaptive leaves.

    Uses :class:`~volumential.fmm.classical_kernels_native.AdaptiveClassicalFMM`
    for the global far sum, then replaces near leaves (Chebyshev gap below
    ``2.0 h_leaf``) with exact integrals via
    :func:`~volumential.tables.identity.identity_cardinal_rows` (gap ``< 0.35 h``)
    and box-grouped upsampled 20-, 16-, 12-, and 10-point tensor Gauss rules.
    """
    lo = np.asarray(leaf_lower, dtype=np.float64).reshape(-1, 3)
    hs = np.asarray(leaf_h, dtype=np.float64).reshape(-1)
    f_arr = np.asarray(density, dtype=np.float64).reshape(-1, _NODES_PER_BOX)
    tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    n_tgt = len(tgt)
    out = np.zeros(n_tgt, dtype=np.float64)
    if n_tgt == 0 or len(lo) == 0:
        return out

    # Filter non-zero leaves
    used = np.flatnonzero(np.any(f_arr != 0.0, axis=1))
    if len(used) == 0:
        return out
    lo = lo[used]
    hs = hs[used]
    f_arr = f_arr[used]

    # 1. Global 8-point Gauss sum via AdaptiveClassicalFMM (or direct for tiny sizes)
    w8_3d = np.einsum("i,j,k->ijk", _W8, _W8, _W8).ravel() / 8.0
    src_pts = (lo[:, None, :] + hs[:, None, None] * _BOX_NODES[None, :, :]).reshape(
        -1, 3
    )
    charges = (f_arr * (hs**3)[:, None] * w8_3d[None, :]).reshape(-1)

    if len(src_pts) * n_tgt <= 1_500_000:
        pot_all, _, _ = classical_direct_eval(
            src_pts.T,
            targets=tgt.T,
            charges=charges,
            kernel="laplace",
            normalization="green",
            pg=1,
        )
        out[:] = pot_all
    else:
        fmm = AdaptiveClassicalFMM(
            src_pts.T,
            tgt.T,
            kernel="laplace",
            tol=fmm_tol,
            normalization="green",
        )
        out[:] = fmm.evaluate(charges=charges, pg=1).pot
        del fmm
    del src_pts, charges

    # 2. Box-grouped near-field correction using a spatial tree on targets
    tgt_tree = cKDTree(tgt)
    centers = lo + 0.5 * hs[:, None]
    w8_unit = w8_3d / (4.0 * math.pi)
    pts8_sq = np.einsum("ij,ij->i", _BOX_NODES, _BOX_NODES)
    neg2_pts8_t = -2.0 * _BOX_NODES.T

    # Precompute upsampled tensor Gauss rules for [0.35, 0.5), [0.5, 1.0),
    # [1.0, 1.5), [1.5, 2.0)
    ring_rules: list[
        tuple[float, float, np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ] = []
    for order_q, lo_g, hi_g in (
        (20, 0.35, 0.5),
        (16, 0.5, 1.0),
        (12, 1.0, 1.5),
        (10, 1.5, 2.0),
    ):
        g_q, w_q = _cached_leggauss(order_q)
        pts_q = _tensor_points(0.5 * (g_q + 1.0))
        pts_q_sq = np.einsum("ij,ij->i", pts_q, pts_q)
        w_q3 = np.einsum("i,j,k->ijk", w_q, w_q, w_q).ravel() / (32.0 * math.pi)
        ring_rules.append((lo_g, hi_g, g_q, pts_q_sq, -2.0 * pts_q.T, w_q3))

    exact_ti_parts: list[np.ndarray] = []
    exact_bi_parts: list[np.ndarray] = []

    for b in range(len(lo)):
        hb = float(hs[b])
        cand = tgt_tree.query_ball_point(centers[b], math.sqrt(3.0) * 2.55 * hb)
        if not cand:
            continue
        ti = np.asarray(cand, dtype=np.int64)
        u_rel = (tgt[ti] - lo[b][None, :]) / hb
        gap = np.max(np.maximum(np.maximum(-u_rel, u_rel - 1.0), 0.0), axis=1)
        near_m = gap < 2.0
        if not near_m.any():
            continue
        ti = ti[near_m]
        u_rel = u_rel[near_m]
        gap = gap[near_m]
        hb2 = hb * hb

        # Subtract naive 8-point Gauss sum for all near targets of box b
        u_sq = np.einsum("ij,ij->i", u_rel, u_rel)
        r2_8 = u_rel @ neg2_pts8_t + u_sq[:, None] + pts8_sq[None, :]
        with np.errstate(divide="ignore", invalid="ignore"):
            inv_r8 = np.where(
                r2_8 > 1.0e-28, 1.0 / np.sqrt(np.maximum(r2_8, 1.0e-300)), 0.0
            )
        out[ti] -= hb2 * (inv_r8 @ (f_arr[b] * w8_unit))

        # Collect exact (gap < 0.35) pairs for large-batch identity_cardinal_rows
        m_ex = gap < 0.35
        if m_ex.any():
            exact_ti_parts.append(ti[m_ex])
            exact_bi_parts.append(np.full(int(np.sum(m_ex)), b, dtype=np.int64))

        # Add upsampled Gauss rings (resample box b once, multiply via BLAS GEMM)
        for lo_g, hi_g, g_q, pts_q_sq, neg2_pts_q_t, w_q3 in ring_rules:
            m_q = (gap >= lo_g) & (gap < hi_g)
            if not m_q.any():
                continue
            fb_q = _resample_box_density_3d(f_arr[b : b + 1], g_q)[0] * w_q3
            ur_q = u_rel[m_q]
            r2 = ur_q @ neg2_pts_q_t + u_sq[m_q][:, None] + pts_q_sq[None, :]
            np.sqrt(np.maximum(r2, 1.0e-300), out=r2)
            np.reciprocal(r2, out=r2)
            out[ti[m_q]] += hb2 * (r2 @ fb_q)

    # 3. Batched exact integrals for gap < 0.35 h_b (2048 rows per chunk)
    if exact_ti_parts:
        ex_ti = np.concatenate(exact_ti_parts)
        ex_bi = np.concatenate(exact_bi_parts)
        starts = list(range(0, len(ex_ti), 2048))

        def _eval_exact_chunk(start: int) -> tuple[np.ndarray, np.ndarray]:
            sl = slice(start, start + 2048)
            ti_c = ex_ti[sl]
            bi_c = ex_bi[sl]
            u_rel_c = (tgt[ti_c] - lo[bi_c]) / hs[bi_c, None]
            rows = identity_cardinal_rows(u_rel_c, _Q)
            vals = (hs[bi_c] ** 2) * np.einsum("ij,ij->i", rows, f_arr[bi_c])
            return ti_c, vals

        if int(workers) > 1 and len(starts) > 1:
            with ThreadPoolExecutor(max_workers=int(workers)) as pool:
                for ti_c, vals in pool.map(_eval_exact_chunk, starts):
                    np.add.at(out, ti_c, vals)
        else:
            for start in starts:
                ti_c, vals = _eval_exact_chunk(start)
                np.add.at(out, ti_c, vals)

    return out


@dataclass(frozen=True)
class CutCellBVPResult:
    """Result of an end-to-end 3D cut-cell Laplace Dirichlet BVP solve."""

    phi_targets: np.ndarray
    v_targets: np.ndarray
    d_targets: np.ndarray
    rel_error: float | None
    max_abs_error: float | None
    potential_scale_m: float
    extension: LocalExtensionResult
    panel_refinement: PanelRefinementResult
    gmres_iters: int


def solve_cutcell_laplace_bvp(
    extension: LocalCutCellExtension,
    rhs_fn: Callable[[np.ndarray], np.ndarray],
    boundary_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    exact_fn: Callable[[np.ndarray], np.ndarray] | None = None,
    lender_mode: Literal[
        "lender", "none", "largest_neighbor_fixed_degree"
    ] = "lender",
    noise_eps: float = 0.0,
    noise_seed: int = 79,
    exact_on_tiny: bool = False,
    legacy_limit: float = _LENDER_SEARCH_LIMIT,
    use_panel_rule: bool = True,
    panel_weight_mode: Literal["sin", "two_sin2", "unit"] = "sin",
    edge_only_uncrossed: bool = False,
    panel_order: int = 16,
    panel_eps: float = _DEFAULT_PANEL_EPS,
    panel_c_eta: float = _DEFAULT_PANEL_C,
    bie_order: int | None = None,
    gmres_tol: float = 1.0e-11,
    workers: int = 1,
) -> CutCellBVPResult:
    """Solve ``-Lap phi = f`` in ``Omega``, ``phi = b`` on ``dOmega`` end to end.

    Combines :class:`~volumential.fmm.cutcell_local_fit.LocalCutCellExtension`
    (local fit + tiny-leaf lender rule), optional jump-driven panel refinement
    (:func:`~volumential.fmm.cutcell_local_fit.adapt_panels_by_face_jumps`),
    exact/high-order volume potential evaluation ``V[F]``, and a density-subtracted
    surface double-layer BIE solve ``(-1/2 + K) mu = b - V[F]``.
    """
    base_mesh = extension.surface.build_base_panels(
        2.0 * extension.h, order=panel_order
    )
    b_base = np.asarray(
        boundary_fn(base_mesh.nodes.reshape(-1, 3)), dtype=np.float64
    )
    b_max = max(float(np.max(np.abs(b_base))), 1.0e-30)

    ext_res = extension.extend(
        rhs_fn,
        lender_mode=lender_mode,
        noise_eps=noise_eps,
        noise_seed=noise_seed,
        exact_on_tiny=exact_on_tiny,
        legacy_limit=legacy_limit,
        potential_scale_m=b_max,
    )

    faces = FaceJumpIndex(ext_res.leaf_grid_ijk, ext_res.leaf_lower, extension.h)
    if use_panel_rule:
        pan_res = adapt_panels_by_face_jumps(
            base_mesh,
            faces,
            ext_res.density_filled,
            b_max=b_max,
            eta_abs=ext_res.eta_abs,
            eps=panel_eps,
            c_eta=panel_c_eta,
            weight_mode=panel_weight_mode,
            edge_only_uncrossed=edge_only_uncrossed,
        )
    else:
        th_base, _, _ = compute_panel_jump_indicator(
            base_mesh, faces, ext_res.density_filled, weight_mode=panel_weight_mode
        )
        pan_res = PanelRefinementResult(
            mesh=base_mesh,
            theta=th_base,
            limit=max(panel_eps * b_max, panel_c_eta * ext_res.eta_abs),
            n_base_panels=base_mesh.n_panels,
            n_final_panels=base_mesh.n_panels,
            max_level_reached=0,
            panel_flag=bool(float(th_base.max()) > 1.0e-8 * b_max)
            if len(th_base)
            else False,
        )

    solve_mesh = pan_res.mesh
    if bie_order is not None and int(bie_order) != solve_mesh.order:
        solve_mesh = extension.surface.build_panel_mesh(
            solve_mesh.charts,
            solve_mesh.boxes,
            order=int(bie_order),
            levels=solve_mesh.levels,
        )

    # Evaluate V[F] on surface nodes and targets
    surf_pts = solve_mesh.nodes.reshape(-1, 3)
    tgt_pts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    all_eval = np.concatenate([surf_pts, tgt_pts], axis=0)
    v_all = _eval_volume_potential_multilevel(
        ext_res.leaf_lower,
        ext_res.leaf_h,
        ext_res.density_filled,
        all_eval,
        workers=workers,
    )
    del all_eval
    v_surf = v_all[: len(surf_pts)].copy()
    v_tgt = v_all[len(surf_pts) :].copy()
    del v_all

    b_surf = np.asarray(boundary_fn(surf_pts), dtype=np.float64).reshape(-1)
    g_rhs = b_surf - v_surf
    mu, gmres_iters = _solve_surface_double_layer_bie(
        solve_mesh, g_rhs, gmres_tol=gmres_tol
    )
    d_tgt = _eval_double_layer_interior(solve_mesh, mu, tgt_pts)
    phi_tgt = v_tgt + d_tgt

    rel_err: float | None = None
    max_abs: float | None = None
    m_scale = max(float(np.max(np.abs(phi_tgt))) if len(phi_tgt) else b_max, 1.0e-30)
    if exact_fn is not None:
        u_ex = np.asarray(exact_fn(tgt_pts), dtype=np.float64).reshape(-1)
        m_scale = max(float(np.max(np.abs(u_ex))), b_max, 1.0e-30)
        max_abs = float(np.max(np.abs(phi_tgt - u_ex)))
        rel_err = max_abs / m_scale

    return CutCellBVPResult(
        phi_targets=phi_tgt,
        v_targets=v_tgt,
        d_targets=d_tgt,
        rel_error=rel_err,
        max_abs_error=max_abs,
        potential_scale_m=m_scale,
        extension=ext_res,
        panel_refinement=pan_res,
        gmres_iters=gmres_iters,
    )


def adaptive_volume_potential_at_points(
    result: AdaptiveExtensionResult | LocalExtensionResult,
    targets: np.ndarray,
    *,
    fmm_tol: float = 1.0e-12,
    workers: int = 1,
) -> np.ndarray:
    """Evaluate 3D Laplace volume potential ``V[F]`` on adaptive or uniform
    extensions.
    """
    return _eval_volume_potential_multilevel(
        result.leaf_lower,
        result.leaf_h,
        result.density_filled,
        targets,
        fmm_tol=fmm_tol,
        workers=workers,
    )


def solve_adaptive_cutcell_laplace_bvp(
    surface: ParametricSurface3D,
    extension_result: AdaptiveExtensionResult,
    boundary_fn: Callable[[np.ndarray], np.ndarray],
    targets: np.ndarray,
    *,
    panel_side: float | None = None,
    bie_order: int = 10,
    gmres_tol: float = 1.0e-11,
    workers: int = 1,
) -> tuple[np.ndarray, int]:
    """Solve ``-Lap phi = f`` on an adaptive 2:1 balanced extension.

    Evaluates the multi-level volume potential ``V[F]`` on the boundary panel
    mesh and targets, solves the surface double-layer BIE
    ``(-1/2 + K) mu = b - V[F]`` to cancel the harmonic exterior-layer
    potential, and returns ``(phi_targets, gmres_iters)``.
    """
    side = (
        2.0 * float(np.min(extension_result.leaf_h))
        if panel_side is None
        else float(panel_side)
    )
    mesh = surface.build_base_panels(side, order=int(bie_order))
    surf_pts = mesh.nodes.reshape(-1, 3)
    tgt_pts = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    all_pts = np.concatenate([surf_pts, tgt_pts], axis=0)
    v_all = adaptive_volume_potential_at_points(
        extension_result, all_pts, workers=workers
    )
    v_surf = v_all[: len(surf_pts)]
    v_tgt = v_all[len(surf_pts) :]
    b_surf = np.asarray(boundary_fn(surf_pts), dtype=np.float64).reshape(-1)
    mu, iters = _solve_surface_double_layer_bie(
        mesh, b_surf - v_surf, gmres_tol=gmres_tol
    )
    d_tgt = _eval_double_layer_interior(mesh, mu, tgt_pts)
    return v_tgt + d_tgt, iters
