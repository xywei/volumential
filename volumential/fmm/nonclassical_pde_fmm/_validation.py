# SPDX-License-Identifier: MIT
"""Convergence verification, test distributions, and comparisons."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import numpy as np

from volumential.fmm.nonclassical_pde_fmm._b3_svd import _build_m2l_dict_for_basis
from volumential.fmm.nonclassical_pde_fmm._basis import build_orthonormal_pde_basis
from volumential.fmm.nonclassical_pde_fmm._kifmm import (
    ProxySurfaceKIFMM3D,
    _eval_kernel_block_matrix,
)
from volumential.fmm.nonclassical_pde_fmm._octree import (
    build_uniform_octree_3d,
    direct_evaluate_3d,
)
from volumential.fmm.nonclassical_pde_fmm._orthonormal import OrthonormalPDEFMM3D
from volumential.fmm.nonclassical_pde_fmm._specs import (
    NonClassicalPDESpec,
    a_priori_error_bound,
    basis_dimension_comparison,
)


def compute_potential_errors(
    approx: np.ndarray,
    exact: np.ndarray,
) -> dict[str, float]:
    """Compute relative :math:`L_2` and max-relative potential errors."""
    a = np.asarray(approx, dtype=np.float64)
    e = np.asarray(exact, dtype=np.float64)
    diff = a - e
    if e.ndim == 2:
        diff_n = np.linalg.norm(diff, axis=1)
        exact_n = np.linalg.norm(e, axis=1)
    else:
        diff_n = np.abs(diff)
        exact_n = np.abs(e)
    rel_l2 = float(np.linalg.norm(diff) / max(float(np.linalg.norm(e)), 1e-300))
    max_rel = float(np.max(diff_n) / max(float(np.max(exact_n)), 1e-300))
    return {"rel_l2_err": rel_l2, "max_rel_err": max_rel}

def verify_geometric_convergence(
    pde: NonClassicalPDESpec,
    orders: Sequence[int] = (4, 6, 8, 10, 12),
    *,
    offset: Sequence[float] | None = None,
    box_extent: float = 0.25,
    seed: int = 2026,
) -> dict[str, Any]:
    """Verify empirical error against the independent Cauchy analytic bound.

    Evaluates single-pair orthonormal M2L approximation error across *orders*
    on both interior points and worst-case cube-boundary/corner points (per the
    maximum / Green representation principle) at a worst-case admissible List-2
    offset, checks ``empirical_err(p) <= analytic_bound(p)`` strictly against
    the independent closed-form :func:`a_priori_error_bound`, and reports the
    log-linear empirical fit strictly as ``measured_decay_rate``.
    """
    off_arr = (
        pde.tightest_admissible_offset()
        if offset is None
        else np.asarray(offset, dtype=np.float64)
    )

    rng = np.random.default_rng(int(seed))
    # Combine interior points AND worst-case box boundary/corner points
    corners = np.array(
        [
            (sx, sy, sz)
            for sx in (-0.5, 0.5)
            for sy in (-0.5, 0.5)
            for sz in (-0.5, 0.5)
        ],
        dtype=np.float64,
    )
    face_centers = np.array(
        [
            (0.5, 0.0, 0.0),
            (-0.5, 0.0, 0.0),
            (0.0, 0.5, 0.0),
            (0.0, -0.5, 0.0),
            (0.0, 0.0, 0.5),
            (0.0, 0.0, -0.5),
        ],
        dtype=np.float64,
    )
    u_src = np.vstack(
        [corners, face_centers, rng.uniform(-0.48, 0.48, size=(24, 3))]
    )
    v_tgt = np.vstack(
        [corners, face_centers, rng.uniform(-0.48, 0.48, size=(24, 3))]
    )
    b_ext = float(box_extent)
    g_exact = _eval_kernel_block_matrix(
        pde, b_ext * (off_arr[None, :] + v_tgt), b_ext * u_src
    )
    dc = pde.n_components

    records: list[dict[str, Any]] = []
    off_key = (
        round(float(off_arr[0])),
        round(float(off_arr[1])),
        round(float(off_arr[2])),
    )
    d_sing, d_sing_lower = pde.analytic_singularity_distance(off_arr)
    rho_analytic = d_sing / max(pde.box_circumradius_metric(), 1e-300)

    for p_val in orders:
        p = int(p_val)
        bas = build_orthonormal_pde_basis(pde, p, box_extent=b_ext)
        t_dict, _ = _build_m2l_dict_for_basis(
            pde, bas, [off_key], box_extent=b_ext, use_b3_orbits=False
        )
        t_mat = t_dict[off_key]
        b_u = bas.eval_source(u_src)
        b_v = bas.eval_target(v_tgt)
        if dc == 1:
            g_app = (b_v @ t_mat) @ b_u.T
        else:
            bv_2d = b_v.reshape(-1, bas.n_modes)
            bu_2d = b_u.reshape(-1, bas.n_source_modes)
            g_app = (bv_2d @ t_mat) @ bu_2d.T
        rel_err = float(
            np.linalg.norm(g_app - g_exact)
            / max(float(np.linalg.norm(g_exact)), 1e-300)
        )
        # Also evaluate worst-case pointwise max relative error on boundary
        max_abs_err = float(np.max(np.abs(g_app - g_exact)))
        bound_rec = a_priori_error_bound(
            pde, p, offset=off_arr, box_extent=b_ext
        )
        analytic_bound = float(bound_rec["analytic_bound"])
        records.append(
            {
                "order": p,
                "n_modes": bas.n_modes,
                "rel_err": rel_err,
                "max_abs_err": max_abs_err,
                "analytic_bound": analytic_bound,
                "bound": analytic_bound,
                "bound_satisfied": bool(rel_err <= analytic_bound),
            }
        )

    ps = np.array([r["order"] for r in records], dtype=np.float64)
    log_e = np.log(np.maximum([r["rel_err"] for r in records], 1e-16))
    slope = float(np.polyfit(ps, log_e, 1)[0]) if len(records) >= 2 else 0.0
    measured_decay_rate = math.exp(slope)
    return {
        "pde_name": pde.name,
        "offset": [float(v) for v in off_arr],
        "box_extent": b_ext,
        "d_sing": d_sing,
        "d_sing_metric_lower": d_sing_lower,
        "rho_analytic": rho_analytic,
        "analytic_decay_factor": 1.0 / rho_analytic,
        "measured_decay_rate": measured_decay_rate,
        "all_bounds_satisfied": all(bool(r["bound_satisfied"]) for r in records),
        "records": records,
    }

def make_smooth_test_distribution(
    n_points: int,
    pde: NonClassicalPDESpec,
    *,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic 3D points in :math:`[-0.5, 0.5]^3` and charges."""
    rng = np.random.default_rng(int(seed))
    pts = rng.uniform(-0.495, 0.495, size=(int(n_points), 3))
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    q0 = 1.0 + 0.5 * np.sin(4.0 * x - 3.0 * y + 2.0 * z)
    if pde.n_components == 1:
        return np.ascontiguousarray(pts), np.ascontiguousarray(q0)
    q1 = 0.7 + 0.4 * np.cos(3.0 * x + 2.0 * y - 4.0 * z)
    q2 = -0.5 + 0.6 * np.sin(2.0 * x + 5.0 * y + 3.0 * z)
    q_vec = np.column_stack([q0, q1, q2])
    return np.ascontiguousarray(pts), np.ascontiguousarray(q_vec)

def run_nonclassical_pde_comparison(
    pde: NonClassicalPDESpec,
    *,
    n_points: int = 4096,
    nlevels: int = 3,
    tol: float = 1e-9,
    order_ortho: int | None = None,
    p_ki: int | None = None,
    n_ref_targets: int = 256,
    seed: int = 42,
    include_kifmm: bool = True,
    include_dense_ortho: bool = False,
) -> dict[str, Any]:
    """Run an end-to-end apples-to-apples benchmark for one PDE and tolerance.

    Constructs ONE shared :class:`UniformOctree3D`, evaluates exact
    :func:`direct_evaluate_3d` reference on *n_ref_targets* stratified targets
    (or all targets when ``n_ref_targets >= n_points``), and runs both
    :class:`ProxySurfaceKIFMM3D` and :class:`OrthonormalPDEFMM3D` on the exact
    same points, charges, and octree.
    """
    pts, chg = make_smooth_test_distribution(n_points, pde, seed=seed)
    tree = build_uniform_octree_3d(
        pts, pde, nlevels=nlevels, root_center=(0.0, 0.0, 0.0), root_extent=1.0
    )

    if n_ref_targets >= n_points:
        ref_idx = np.arange(n_points, dtype=np.int64)
    else:
        step = max(1, n_points // int(n_ref_targets))
        ref_idx = np.arange(0, n_points, step, dtype=np.int64)[: int(n_ref_targets)]

    direct_res = direct_evaluate_3d(
        pts, chg, pde, target_indices=ref_idx, exclude_self=True
    )

    ortho_svd = OrthonormalPDEFMM3D(
        tree, pde, order=order_ortho, tol=tol, m2l_compression="svd"
    )
    res_ortho_svd = ortho_svd.evaluate(chg, exclude_self=True)
    err_ortho_svd = compute_potential_errors(
        res_ortho_svd.potential[ref_idx], direct_res.potential
    )

    out: dict[str, Any] = {
        "pde_name": pde.name,
        "n_points": int(n_points),
        "nlevels": int(nlevels),
        "tol": float(tol),
        "n_ref_targets": int(ref_idx.size),
        "direct": {
            "measured_subset_s": direct_res.elapsed_s,
            "estimated_full_n_s": direct_res.estimated_full_n_s,
        },
        "orthonormal_pde_svd": {
            "order": res_ortho_svd.order,
            "n_basis": res_ortho_svd.n_basis,
            "avg_svd_rank": ortho_svd.average_svd_rank(),
            "used_b3_orbits": ortho_svd.used_b3_orbits,
            "used_proxy_shell": ortho_svd.used_proxy_shell,
            "n_canonical_m2l_builds": ortho_svd.n_canonical_m2l_builds,
            "setup_s": res_ortho_svd.setup_s,
            "near_s": res_ortho_svd.near_s,
            "far_s": res_ortho_svd.far_s,
            "total_s": res_ortho_svd.total_s,
            "m2l_flops": res_ortho_svd.m2l_flops,
            **err_ortho_svd,
        },
    }

    if include_dense_ortho:
        ortho_dense = OrthonormalPDEFMM3D(
            tree, pde, order=ortho_svd.order, tol=tol, m2l_compression="dense"
        )
        res_ortho_d = ortho_dense.evaluate(chg, exclude_self=True)
        err_ortho_d = compute_potential_errors(
            res_ortho_d.potential[ref_idx], direct_res.potential
        )
        out["orthonormal_pde_dense"] = {
            "order": res_ortho_d.order,
            "n_basis": res_ortho_d.n_basis,
            "setup_s": res_ortho_d.setup_s,
            "near_s": res_ortho_d.near_s,
            "far_s": res_ortho_d.far_s,
            "total_s": res_ortho_d.total_s,
            "m2l_flops": res_ortho_d.m2l_flops,
            **err_ortho_d,
        }

    if include_kifmm:
        kifmm = ProxySurfaceKIFMM3D(tree, pde, p_ki=p_ki, tol=tol)
        res_ki = kifmm.evaluate(chg, exclude_self=True)
        err_ki = compute_potential_errors(
            res_ki.potential[ref_idx], direct_res.potential
        )
        out["kifmm"] = {
            "baseline_kind": "internal_ybz_kifmm",
            "p_ki": kifmm.p_ki,
            "n_basis": res_ki.n_basis,
            "setup_s": res_ki.setup_s,
            "near_s": res_ki.near_s,
            "far_s": res_ki.far_s,
            "total_s": res_ki.total_s,
            "m2l_flops": res_ki.m2l_flops,
            **err_ki,
        }
        out["basis_comparison"] = basis_dimension_comparison(
            pde, res_ortho_svd.order, kifmm.p_ki
        )
        out["speedups_vs_kifmm"] = {
            "far_speedup": float(res_ki.far_s / max(res_ortho_svd.far_s, 1e-12)),
            "total_speedup": float(
                res_ki.total_s / max(res_ortho_svd.total_s, 1e-12)
            ),
            "m2l_flop_reduction": float(
                res_ki.m2l_flops / max(float(res_ortho_svd.m2l_flops), 1.0)
            ),
            "basis_reduction": float(
                res_ki.n_basis / max(float(res_ortho_svd.n_basis), 1.0)
            ),
        }

    return out
