# SPDX-License-Identifier: MIT
"""Hardened 3D vertex RCIP multi-source solver and matched-vs-unmatched driver."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy.linalg import lu_solve
from scipy.sparse.linalg import LinearOperator, gmres

from volumential.fmm.recursive_3d_rcip import VertexCluster3D, free_space_green_3d
from volumential.fmm.vertex_rcip_hardening.cluster_compression import (
    _compress_cluster_hardened,
    _HardenedClusterCompression,
    _reconstruct_cluster_fine_shells,
)
from volumential.fmm.vertex_rcip_hardening.cost import (
    HardenedVertexSolveResult,
    compute_equivalent_fine_matvecs,
)
from volumential.fmm.vertex_rcip_hardening.domains import (
    make_skewed_tetrahedron_domain,
    make_unseen_asymmetric_4face_pyramid_domain,
    make_unseen_oblique_triangular_prism_domain,
)
from volumential.fmm.vertex_rcip_hardening.geometry import HardenedVertexDomain3D
from volumential.fmm.vertex_rcip_hardening.quadrature import (
    _eval_face_quad_nodes_fast,
    _quad_n_dof,
    eval_face_quad_block_hardened,
)
from volumential.fmm.vertex_rcip_hardening.sampling import (
    TARGET_DISTANCE_BANDS,
    make_five_exterior_sources,
    sample_stratified_interior_targets,
)
from volumential.fmm.vertex_rcip_hardening.two_stage_compression import (
    _compress_two_stage_clusters,
)
from volumential.fmm.vertex_rcip_hardening.two_stage_eval import (
    _evaluate_two_stage_potentials,
    _resolve_face,
)


def _solve_two_stage_vertex_rcip(
    hdom: HardenedVertexDomain3D,
    *,
    pde: str,
    param: float,
    p_shell: int,
    p_core: int,
    n_sub: int,
    n_edge_deep: int,
    use_doubling: bool,
    reuse_congruent_clusters: bool,
    l_top_nonlaplace: int,
    l_top_curved: int,
    adaptive_depth: bool,
    sources: Sequence[dict[str, Any]] | None,
    n_targets_per_band: int,
    target_seed: int,
    rtol: float,
    p_edge: int | None = None,
    l_rhs_exact: int = 4,
) -> HardenedVertexSolveResult:
    """Two-stage 2D-wedge residual-corrected 3D vertex/edge RCIP solver.

    Supports both orthogonal-kite convex polyhedra (skewed tetrahedron, unseen
    asymmetric 4-face pyramid, unseen oblique triangular prism) and standard
    parametric vertex/edge domains (cube, Fichera corner, curved ball octant,
    multipatch box) with active anisotropic across-edge compression inside
    every L-shell and exact multilevel boundary-data Schur RHS compression.
    """
    domain = hdom.domain
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    p = p_shell
    pe = (
        int(p_edge)
        if p_edge is not None
        else (min(12, max(p + 2, 2 * p - 2)) if p >= 4 else p)
    )
    pc = p_core
    c_edge = 0.5
    base_edge_depth = min(n_edge_deep, max(n_sub, 4))
    l_rhs_req = max(0, int(l_rhs_exact))
    t0 = time.perf_counter()

    comps, unique_work = _compress_two_stage_clusters(
        hdom,
        pde=pde,
        param=param,
        dtype=dtype,
        p=p,
        pe=pe,
        pc=pc,
        n_sub=n_sub,
        base_edge_depth=base_edge_depth,
        c_edge=c_edge,
        use_doubling=use_doubling,
        reuse_congruent_clusters=reuse_congruent_clusters,
        l_top_nonlaplace=l_top_nonlaplace,
        l_top_curved=l_top_curved,
        adaptive_depth=adaptive_depth,
        l_rhs_req=l_rhs_req,
    )
    local_setup_time = time.perf_counter() - t0

    # Enumerate outer nodes and bounding boxes per cluster
    offsets: list[int] = []
    cluster_pts: list[np.ndarray] = []
    cluster_bbox_lo: list[np.ndarray] = []
    cluster_bbox_hi: list[np.ndarray] = []
    cluster_diam: list[float] = []
    quad_offsets: list[int] = []
    quad_sizes: list[int] = []
    quad_planes: list[int] = []
    quad_cluster_id: list[int] = []
    cur_off = 0
    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        offsets.append(cur_off)
        pts_list: list[np.ndarray] = []
        for f_ref, ua, ub, va, vb, qo in comp["outer_quads"]:
            f_obj = _resolve_face(cl, f_ref)
            pts_list.append(_eval_face_quad_nodes_fast(f_obj, ua, ub, va, vb, qo)[0])
            nq_o = _quad_n_dof(qo)
            quad_offsets.append(cur_off)
            quad_sizes.append(nq_o)
            quad_planes.append(f_obj.plane_id)
            quad_cluster_id.append(cid)
            cur_off += nq_o
        cluster_pts.append(np.vstack(pts_list))
        corner_u = np.array([0.0, 1.0, 0.0, 1.0, 0.5])
        corner_v = np.array([0.0, 0.0, 1.0, 1.0, 0.5])
        bb_pts = np.vstack([f.eval_fn(corner_u, corner_v)[0] for f in cl.faces])
        b_lo = np.min(bb_pts, axis=0)
        b_hi = np.max(bb_pts, axis=0)
        cluster_bbox_lo.append(b_lo)
        cluster_bbox_hi.append(b_hi)
        cluster_diam.append(max(float(np.linalg.norm(b_hi - b_lo)), 1e-12))

    n_outer_shell = cur_off
    n_coarse_smooth = sum(cp.p_coarse * cp.p_coarse for cp in domain.coarse_patches)
    n_fine = sum(int(c["n_fine"]) for c in comps)

    # Assemble off-cluster coupling K_circ
    all_pts = np.vstack(cluster_pts)
    n_quads_tot = len(quad_planes)
    k_circ = np.zeros((n_outer_shell, n_outer_shell), dtype=dtype)
    for cj, (cl_s, comp_s) in enumerate(zip(domain.clusters, comps, strict=True)):
        col_cur = offsets[cj]
        for f_ref, ua, ub, va, vb, qo_s in comp_s["outer_quads"]:
            face_s = _resolve_face(cl_s, f_ref)
            n_col = _quad_n_dof(qo_s)
            col_sl = slice(col_cur, col_cur + n_col)
            col_cur += n_col
            active_q = [
                qi
                for qi in range(n_quads_tot)
                if quad_cluster_id[qi] != cj
                and not (face_s.plane_id >= 0 and quad_planes[qi] == face_s.plane_id)
            ]
            if not active_q:
                continue
            idx_rows = np.concatenate(
                [
                    np.arange(quad_offsets[qi], quad_offsets[qi] + quad_sizes[qi])
                    for qi in active_q
                ]
            )
            blk = eval_face_quad_block_hardened(
                all_pts[idx_rows],
                face_s,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=False,
                high_accuracy_close=False,
            )
            k_circ[idx_rows, col_sl] = -2.0 * blk

    total_setup_time = time.perf_counter() - t0

    def _matvec(v: np.ndarray) -> np.ndarray:
        v_r = np.empty_like(v)
        for cid_m, comp_m in enumerate(comps):
            sl = slice(offsets[cid_m], offsets[cid_m] + int(comp_m["n_per"]))
            v_r[sl] = comp_m["r_loc"] @ v[sl]
        return v + k_circ @ v_r

    linop_cls: Any = LinearOperator
    linop = linop_cls(
        (n_outer_shell, n_outer_shell), matvec=_matvec, dtype=dtype
    )

    src_list = make_five_exterior_sources(hdom) if sources is None else list(sources)
    rand_targets, _rand_dists, band_labels = sample_stratified_interior_targets(
        hdom, n_per_band=n_targets_per_band, seed=target_seed
    )
    n_rand = len(rand_targets)
    all_targets = np.vstack(
        [
            domain.interior_target[None, :],
            domain.near_vertex_target[None, :],
            rand_targets,
        ]
    )

    # Solve all sources sharing the assembled operator, with exact multilevel
    # bottom-up Schur RHS compression on the top l_rhs_exact dyadic vertex levels!
    t_solve_0 = time.perf_counter()
    n_src = len(src_list)
    g_outer_all = np.column_stack(
        [
            -2.0
            * free_space_green_3d(all_pts, src["coord"], pde=pde, param=param)
            for src in src_list
        ]
    ).astype(dtype, copy=False)

    def _eval_g_quads(
        cl_ref: VertexCluster3D,
        qs_ref: Sequence[tuple[Any, ...]],
        is_kite_q: bool,
    ) -> np.ndarray:
        if is_kite_q:
            pts_q = np.vstack(
                [
                    _eval_face_quad_nodes_fast(q[1], q[2], q[3], q[4], q[5], q[6])[0]
                    if len(q) == 7
                    else _eval_face_quad_nodes_fast(
                        q[0], q[1], q[2], q[3], q[4], q[5]
                    )[0]
                    for q in qs_ref
                ]
            )
        else:
            pts_q = np.vstack(
                [
                    _eval_face_quad_nodes_fast(
                        cl_ref.faces[q[0]], q[1], q[2], q[3], q[4], q[5]
                    )[0]
                    for q in qs_ref
                ]
            )
        return np.column_stack(
            [
                -2.0
                * free_space_green_3d(pts_q, src["coord"], pde=pde, param=param)
                for src in src_list
            ]
        ).astype(dtype, copy=False)

    sig0_outer_mats: list[np.ndarray] = []
    vertex_unforced_stacks: list[list[tuple[np.ndarray, np.ndarray]] | None] = []
    vertex_g_bases: list[np.ndarray | None] = []
    any_exact_rhs = False

    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        sl_c = slice(offsets[cid], offsets[cid] + int(comp["n_per"]))
        rhs_lvls = comp.get("rhs_schur_levels", [])
        if not rhs_lvls:
            sig0_outer_mats.append(comp["r_loc"] @ g_outer_all[sl_c, :])
            vertex_unforced_stacks.append(None)
            vertex_g_bases.append(None)
            continue
        any_exact_rhs = True
        is_k = comp["kind"] == "kite_vertex"
        r_b = float(comp["r_rhs_rad"])
        if is_k:
            q_cb_b: list[tuple[Any, ...]] = [
                (fc, 0.0, 1.0, 0.0, 1.0, pc) for fc in comp["core_fn"](0.5 * r_b)
            ] + list(comp["shell_fn"](0.5 * r_b, r_b))
        else:
            q_cb_b = list(comp["core_fn"](0.5 * r_b)) + list(
                comp["shell_fn"](0.5 * r_b, r_b)
            )
        g_b = _eval_g_quads(cl, q_cb_b, is_k)
        sig_in_0 = comp["r_rhs_base"] @ g_b
        l_use = len(rhs_lvls)
        unforced: list[tuple[np.ndarray, np.ndarray]] = [
            (np.empty(0), np.empty(0))
        ] * l_use
        pw_s = comp["pw_step"]
        for k in range(l_use - 1, -1, -1):
            _r_k, r_in_a_k, b_k, _a_k, s_lu_k, r_in_s, r_out_s = rhs_lvls[k]
            q_ok = list(comp["shell_fn"](r_in_s, r_out_s))
            g_ok = _eval_g_quads(cl, q_ok, is_k)
            sig_ok = lu_solve(s_lu_k, g_ok - b_k @ sig_in_0)
            sig_c_parent = pw_s @ (sig_in_0 - r_in_a_k @ sig_ok)
            unforced[k] = (sig_c_parent, sig_ok)
            sig_in_0 = np.vstack([sig_c_parent, sig_ok])
        sig0_outer_mats.append(sig_in_0)
        vertex_unforced_stacks.append(unforced)
        vertex_g_bases.append(g_b)

    tildes: list[np.ndarray] = []
    tilde_corrs: list[np.ndarray] = []
    sig_outers: list[list[np.ndarray]] = []
    gmres_iters_list: list[int] = []
    sig0_all_mat = np.vstack(sig0_outer_mats)

    for s_i, src in enumerate(src_list):
        iters = [0]

        def _cb(_: float, _it: list[int] = iters) -> None:
            _it[0] += 1

        if any_exact_rhs:
            rhs_corr = -(k_circ @ sig0_all_mat[:, s_i])
            if float(np.linalg.norm(rhs_corr)) == 0.0:
                tilde_c = np.zeros(n_outer_shell, dtype=dtype)
                info = 0
            else:
                tilde_c, info = gmres(
                    linop,
                    rhs_corr,
                    rtol=rtol,
                    atol=0.0,
                    restart=min(60, n_outer_shell),
                    callback=_cb,
                    callback_type="pr_norm",
                )
            if info != 0:
                raise RuntimeError(
                    f"Two-stage 3D vertex RCIP GMRES failed on {domain.name} "
                    f"for source {src['name']} (info={info})"
                )
            tilde_corrs.append(tilde_c)
            tildes.append(g_outer_all[:, s_i] + tilde_c)
            sig_outers.append(
                [
                    sig0_outer_mats[cid_s][:, s_i]
                    + comp["r_loc"]
                    @ tilde_c[offsets[cid_s] : offsets[cid_s] + int(comp["n_per"])]
                    for cid_s, comp in enumerate(comps)
                ]
            )
        else:
            rhs = g_outer_all[:, s_i]
            tilde, info = gmres(
                linop,
                rhs,
                rtol=rtol,
                atol=0.0,
                restart=min(60, n_outer_shell),
                callback=_cb,
                callback_type="pr_norm",
            )
            if info != 0:
                raise RuntimeError(
                    f"Two-stage 3D vertex RCIP GMRES failed on {domain.name} "
                    f"for source {src['name']} (info={info})"
                )
            tildes.append(tilde)
            tilde_corrs.append(tilde - rhs)
            sig_outers.append(
                [
                    comp["r_loc"]
                    @ tilde[offsets[cid_s] : offsets[cid_s] + int(comp["n_per"])]
                    for cid_s, comp in enumerate(comps)
                ]
            )
        gmres_iters_list.append(iters[0])
    total_solve_time = time.perf_counter() - t_solve_0

    # Evaluate potentials with full two-stage downward unwinding + close eval
    t_eval_0 = time.perf_counter()
    u_num = _evaluate_two_stage_potentials(
        domain,
        comps,
        offsets,
        cluster_bbox_lo,
        cluster_bbox_hi,
        cluster_diam,
        all_targets,
        sig_outers,
        tildes,
        tilde_corrs,
        vertex_unforced_stacks,
        vertex_g_bases,
        p=p,
        pe=pe,
        pc=pc,
        pde=pde,
        param=param,
        dtype=dtype,
    )
    eval_time = time.perf_counter() - t_eval_0

    # Compute exact errors across all sources x targets
    errs_int = np.empty(n_src, dtype=float)
    errs_nv = np.empty(n_src, dtype=float)
    errs_rand = np.empty((n_src, n_rand), dtype=float)
    per_source_summary: list[dict[str, Any]] = []

    for s_i, src in enumerate(src_list):
        u_ex = free_space_green_3d(all_targets, src["coord"], pde=pde, param=param)
        rel = np.abs(u_num[s_i] - u_ex) / np.abs(u_ex)
        errs_int[s_i] = float(rel[0])
        errs_nv[s_i] = float(rel[1])
        errs_rand[s_i] = rel[2:]
        per_source_summary.append(
            {
                "name": src["name"],
                "coord": [float(c) for c in src["coord"]],
                "dist_to_boundary": float(src["dist_to_boundary"]),
                "dist_over_h": float(src["dist_over_h"]),
                "gmres_iters": int(gmres_iters_list[s_i]),
                "err_interior": float(rel[0]),
                "err_near_vertex": float(rel[1]),
                "median_err": float(np.median(rel[2:])),
                "p95_err": float(np.percentile(rel[2:], 95.0)),
                "max_err": float(np.max(rel[2:])),
            }
        )

    def _band_stats(err_2d: np.ndarray) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        band_arr = np.asarray(band_labels)
        for b_name, _, _ in TARGET_DISTANCE_BANDS:
            mask = band_arr == b_name
            vals = err_2d[:, mask].ravel()
            out[b_name] = {
                "count": float(len(vals)),
                "median": float(np.median(vals)),
                "p95": float(np.percentile(vals, 95.0)),
                "max": float(np.max(vals)),
            }
        return out

    cost = compute_equivalent_fine_matvecs(
        pde=pde,
        n_fine=n_fine,
        n_outer_shell=n_outer_shell,
        n_coarse_smooth=n_coarse_smooth,
        unique_cluster_work=unique_work,
        all_cluster_n_per=[int(c["n_per"]) for c in comps],
        gmres_iters_per_rhs=gmres_iters_list,
    )
    all_rand_flat = errs_rand.ravel()
    meta_out = dict(hdom.metadata)
    meta_out["two_stage_edge_rcip"] = True
    meta_out["adaptive_depth"] = adaptive_depth
    meta_out["p_edge"] = pe
    meta_out["l_rhs_exact"] = l_rhs_req
    return HardenedVertexSolveResult(
        geometry=domain.name,
        pde=pde,
        param=float(param),
        p_shell=p_shell,
        p_core=pc,
        n_sub=n_sub,
        n_sources=n_src,
        n_random_targets=n_rand,
        err_interior_mean=float(np.mean(errs_int)),
        err_near_vertex_mean=float(np.mean(errs_nv)),
        err_near_vertex_max=float(np.max(errs_nv)),
        overall_median_err=float(np.median(all_rand_flat)),
        overall_p95_err=float(np.percentile(all_rand_flat, 95.0)),
        overall_max_err=float(np.max(all_rand_flat)),
        near_0_5h_source_median_err=float(np.median(errs_rand[0])),
        near_0_5h_source_max_err=float(np.max(errs_rand[0])),
        per_source_summary=tuple(per_source_summary),
        distance_band_summary=_band_stats(errs_rand),
        near_0_5h_band_summary=_band_stats(errs_rand[0:1]),
        cost=cost,
        local_setup_time_s=local_setup_time,
        total_setup_time_s=total_setup_time,
        total_solve_time_s=total_solve_time,
        eval_time_s=eval_time,
        n_doubled_levels=max(int(c["n_doubled"]) for c in comps),
        metadata=meta_out,
    )


def solve_hardened_3d_vertex_rcip(
    hdom: HardenedVertexDomain3D,
    pde: str = "laplace",
    param: float = 0.0,
    p_shell: int = 5,
    p_core: int | None = None,
    n_sub: int = 20,
    use_doubling: bool = True,
    reuse_congruent_clusters: bool = True,
    sources: Sequence[dict[str, Any]] | None = None,
    n_targets_per_band: int = 30,
    target_seed: int = 20261226,
    rtol: float = 1e-13,
    *,
    use_two_stage_edge_rcip: bool = True,
    n_edge_deep: int = 20,
    l_top_nonlaplace: int = 12,
    l_top_curved: int = 20,
    adaptive_depth: bool = True,
    p_edge: int | None = None,
    l_rhs_exact: int = 4,
) -> HardenedVertexSolveResult:
    """Solve a 3D vertex/edge BIE with hardened close eval and multi-source rigor.

    Assembles local compressed RCIP blocks and off-cluster coupling ``K_circ``
    once, solves all exterior sources (default: 5 distinct sources including
    one at ``0.5 h`` from the boundary), reconstructs fine shells on every
    vertex and edge cluster near any target, and evaluates potentials with
    metric-isotropic
    :func:`~volumential.fmm.vertex_rcip_hardening.composite_polar_sinh_quad`.

    When ``use_two_stage_edge_rcip=True`` (the default), keeps two-stage
    2D-wedge residual-corrected across-edge compression active inside every
    vertex L-shell and edge strip (with orthogonal-kite vertex partitions on
    skewed polyhedra, adaptive recursion depth from the sharpest incident
    dihedral angle, and hybrid top-``L_top`` + Redheffer binary doubling).

    Parameters:
        hdom:
            :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexDomain3D`
            specification.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        p_shell: Gauss-Legendre order per recursive shell sub-quad.
        p_core: Optional inner core order (defaults to ``p_shell``).
        n_sub: Dyadic recursive refinement depth (``>= 2``; ``>= 20`` resolves
            targets down to ``1e-6 h``).
        use_doubling: Enable Redheffer binary doubling on scale-invariant
            vertices.
        reuse_congruent_clusters: Deduplicate compression across congruent
            clusters.
        sources: Optional explicit list of source dicts (defaults to
            :func:`~volumential.fmm.vertex_rcip_hardening.make_five_exterior_sources`
        ).
        n_targets_per_band: Random interior targets per log-distance band
            (default ``30`` -> ``120`` random targets total).
        target_seed: Deterministic seed for stratified target sampling.
        rtol: GMRES relative convergence tolerance.
        use_two_stage_edge_rcip: Enable two-stage 2D-wedge residual-corrected
            edge compression inside all vertex L-shells (default ``True``).
        n_edge_deep: Base across-edge dyadic refinement depth inside every
            L-shell and edge strip (default ``20``).
        l_top_nonlaplace: Top explicit perturbation-split Schur levels before
            Redheffer doubling for Yukawa and Helmholtz (default ``12``).
        l_top_curved: Top explicit curved Schur levels before tangent-cone
            Redheffer doubling on non-scale-invariant curved vertices
            (default ``20``).
        adaptive_depth: Automatically adapt vertex/edge depth from the sharpest
            incident dihedral angle (default ``True``).
        p_edge: Optional across-edge Gauss-Legendre order for 2D-wedge edge
            strips inside vertex L-shells and edge clusters (defaults to
            ``min(12, max(p_shell + 2, 2 * p_shell - 2))`` when ``p_shell >= 4``
            else ``p_shell``).
        l_rhs_exact: Number of top dyadic vertex levels using exact multilevel
            boundary-data Schur RHS compression before handing off to smooth
            coarse prolongation (default ``4``).

    Returns:
        :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexSolveResult`
        with complete multi-source and multi-target accuracy statistics plus
        explicit FLOP cost accounting.
    """
    pc_eff = (
        (max(p_shell + 4, 10) if p_shell >= 4 else p_shell)
        if p_core is None
        else p_core
    )
    if use_two_stage_edge_rcip or hdom.kite_cluster_specs is not None:
        return _solve_two_stage_vertex_rcip(
            hdom,
            pde=pde,
            param=param,
            p_shell=p_shell,
            p_core=pc_eff,
            n_sub=n_sub,
            n_edge_deep=n_edge_deep,
            use_doubling=use_doubling,
            reuse_congruent_clusters=reuse_congruent_clusters,
            l_top_nonlaplace=l_top_nonlaplace,
            l_top_curved=l_top_curved,
            adaptive_depth=adaptive_depth,
            sources=sources,
            n_targets_per_band=n_targets_per_band,
            target_seed=target_seed,
            rtol=rtol,
            p_edge=p_edge,
            l_rhs_exact=l_rhs_exact,
        )
    domain = hdom.domain
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    t0 = time.perf_counter()

    cache: dict[str, _HardenedClusterCompression] = {}
    comps: list[_HardenedClusterCompression] = []
    unique_work: list[dict[str, int]] = []
    for cid, cl in enumerate(domain.clusters):
        if cl.kind == "vertex":
            cl_pc = pc_eff
        elif cl.kind == "smooth":
            cl_pc = max(p_shell + 3, 9)
        else:
            cl_pc = p_shell
        override = (
            None if hdom.cluster_face_cuts is None else hdom.cluster_face_cuts[cid]
        )
        if reuse_congruent_clusters and cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
        else:
            comp = _compress_cluster_hardened(
                cl,
                p_shell=p_shell,
                p_core=cl_pc,
                n_sub=n_sub,
                default_edge_cuts=domain.edge_cuts,
                face_cuts_override=override,
                pde=pde,
                param=param,
                use_doubling=use_doubling,
            )
            comps.append(comp)
            unique_work.append(comp.work_record)
            if reuse_congruent_clusters:
                cache[cl.congruence_key] = comp
    local_setup_time = time.perf_counter() - t0

    # Enumerate outer buffered-shell nodes and bounding boxes per cluster
    offsets: list[int] = []
    cluster_pts: list[np.ndarray] = []
    cluster_bbox_lo: list[np.ndarray] = []
    cluster_bbox_hi: list[np.ndarray] = []
    cluster_diam: list[float] = []
    quad_offsets: list[int] = []
    quad_sizes: list[int] = []
    quad_planes: list[int] = []
    quad_cluster_id: list[int] = []
    cur_off = 0
    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        offsets.append(cur_off)
        pts_list: list[np.ndarray] = []
        for fi, ua, ub, va, vb, qo in comp.outer_quads:
            pts_list.append(
                _eval_face_quad_nodes_fast(cl.faces[fi], ua, ub, va, vb, qo)[0]
            )
            quad_offsets.append(cur_off)
            quad_sizes.append(qo * qo)
            quad_planes.append(cl.faces[fi].plane_id)
            quad_cluster_id.append(cid)
            cur_off += qo * qo
        c_pts = np.vstack(pts_list)
        cluster_pts.append(c_pts)
        # Compute conservative bounding box over full [0, 1]^2 face corners
        corner_u = np.array([0.0, 1.0, 0.0, 1.0, 0.5])
        corner_v = np.array([0.0, 0.0, 1.0, 1.0, 0.5])
        bb_pts = np.vstack([f.eval_fn(corner_u, corner_v)[0] for f in cl.faces])
        b_lo = np.min(bb_pts, axis=0)
        b_hi = np.max(bb_pts, axis=0)
        cluster_bbox_lo.append(b_lo)
        cluster_bbox_hi.append(b_hi)
        cluster_diam.append(max(float(np.linalg.norm(b_hi - b_lo)), 1e-12))

    n_outer_shell = cur_off
    n_coarse_smooth = sum(cp.p_coarse * cp.p_coarse for cp in domain.coarse_patches)
    n_fine = sum(c.n_fine_cluster for c in comps)

    # Assemble off-cluster complementary coupling K_circ once for all sources
    all_pts = np.vstack(cluster_pts)
    n_quads_tot = len(quad_planes)
    k_circ = np.zeros((n_outer_shell, n_outer_shell), dtype=dtype)

    for cj, (cl_s, comp_s) in enumerate(zip(domain.clusters, comps, strict=True)):
        col_cur = offsets[cj]
        for fs, ua, ub, va, vb, qo_s in comp_s.outer_quads:
            face_s = cl_s.faces[fs]
            n_col = qo_s * qo_s
            col_sl = slice(col_cur, col_cur + n_col)
            col_cur += n_col
            active_q = [
                qi
                for qi in range(n_quads_tot)
                if quad_cluster_id[qi] != cj
                and not (face_s.plane_id >= 0 and quad_planes[qi] == face_s.plane_id)
            ]
            if not active_q:
                continue
            idx_rows = np.concatenate(
                [
                    np.arange(quad_offsets[qi], quad_offsets[qi] + quad_sizes[qi])
                    for qi in active_q
                ]
            )
            blk = eval_face_quad_block_hardened(
                all_pts[idx_rows],
                face_s,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=False,
                high_accuracy_close=False,
            )
            k_circ[idx_rows, col_sl] = -2.0 * blk

    total_setup_time = time.perf_counter() - t0

    def _matvec(v: np.ndarray) -> np.ndarray:
        v_r = np.empty_like(v)
        for cid, comp in enumerate(comps):
            sl = slice(offsets[cid], offsets[cid] + comp.n_per)
            v_r[sl] = comp.r_loc @ v[sl]
        return v + k_circ @ v_r

    linop_cls: Any = LinearOperator
    linop = linop_cls(
        (n_outer_shell, n_outer_shell), matvec=_matvec, dtype=dtype
    )

    src_list = make_five_exterior_sources(hdom) if sources is None else list(sources)
    rand_targets, _rand_dists, band_labels = sample_stratified_interior_targets(
        hdom, n_per_band=n_targets_per_band, seed=target_seed
    )
    n_rand = len(rand_targets)
    all_targets = np.vstack(
        [
            domain.interior_target[None, :],
            domain.near_vertex_target[None, :],
            rand_targets,
        ]
    )
    n_tot_targets = len(all_targets)

    # Solve all sources sharing the assembled operator
    t_solve_0 = time.perf_counter()
    tildes: list[np.ndarray] = []
    sig_outers: list[list[np.ndarray]] = []
    gmres_iters_list: list[int] = []
    for src in src_list:
        rhs = -2.0 * free_space_green_3d(all_pts, src["coord"], pde=pde, param=param)
        iters = [0]

        def _cb(_: float, _it: list[int] = iters) -> None:
            _it[0] += 1

        tilde, info = gmres(
            linop,
            rhs,
            rtol=rtol,
            atol=0.0,
            restart=min(60, n_outer_shell),
            callback=_cb,
            callback_type="pr_norm",
        )
        if info != 0:
            raise RuntimeError(
                f"Hardened 3D vertex RCIP GMRES failed on {domain.name} "
                f"for source {src['name']} (info={info})"
            )
        tildes.append(tilde)
        sig_outers.append(
            [
                comp.r_loc @ tilde[offsets[cid] : offsets[cid] + comp.n_per]
                for cid, comp in enumerate(comps)
            ]
        )
        gmres_iters_list.append(iters[0])
    total_solve_time = time.perf_counter() - t_solve_0

    # Evaluate potentials across all sources simultaneously per quad block!
    # Every cluster evaluates far targets with its compressed outer density and
    # close targets (within 0.75 * cluster_diam of the cluster bbox) with its
    # full fine-shell reconstruction + composite polar-sinh close quadrature!
    t_eval_0 = time.perf_counter()
    n_src = len(src_list)
    u_num = np.zeros((n_src, n_tot_targets), dtype=dtype)
    r_level_caches: dict[int, dict[int, np.ndarray]] = {}

    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        # Distance from each target to cluster axis-aligned bounding box
        d_box = np.linalg.norm(
            np.maximum(
                np.maximum(
                    cluster_bbox_lo[cid][None, :] - all_targets,
                    all_targets - cluster_bbox_hi[cid][None, :],
                ),
                0.0,
            ),
            axis=-1,
        )
        need_fine = (comp.kind != "smooth") & (d_box < 0.75 * cluster_diam[cid])
        far_mask = ~need_fine

        if np.any(far_mask):
            far_idx = np.where(far_mask)[0]
            sig_far_mat = np.column_stack([sig_outers[s][cid] for s in range(n_src)])
            off_s = 0
            for fs, ua, ub, va, vb, qo in comp.outer_quads:
                n_q = qo * qo
                blk = eval_face_quad_block_hardened(
                    all_targets[far_idx],
                    cl.faces[fs],
                    ua,
                    ub,
                    va,
                    vb,
                    qo,
                    pde,
                    param,
                    high_accuracy_close=True,
                )
                # (n_far, n_q) @ (n_q, n_src) -> (n_src, n_far)
                u_num[:, far_idx] += (blk @ sig_far_mat[off_s : off_s + n_q, :]).T
                off_s += n_q

        if np.any(need_fine):
            fine_idx = np.where(need_fine)[0]
            # Reconstruct fine shells for all sources at once, reusing Redheffer
            # level matrices across congruent clusters!
            sl_c = slice(offsets[cid], offsets[cid] + comp.n_per)
            t_mat = np.column_stack([tildes[s][sl_c] for s in range(n_src)])
            lvl_cache = r_level_caches.setdefault(id(comp), {})
            recon_shells = _reconstruct_cluster_fine_shells(
                cl, comp, t_mat, r_level_cache=lvl_cache
            )
            for qs_sh, sig_sh_mat in recon_shells:
                off_s = 0
                for fs, ua, ub, va, vb, qo in qs_sh:
                    n_q = qo * qo
                    blk = eval_face_quad_block_hardened(
                        all_targets[fine_idx],
                        cl.faces[fs],
                        ua,
                        ub,
                        va,
                        vb,
                        qo,
                        pde,
                        param,
                        high_accuracy_close=True,
                    )
                    u_num[:, fine_idx] += (
                        blk @ sig_sh_mat[off_s : off_s + n_q, :]
                    ).T
                    off_s += n_q

    eval_time = time.perf_counter() - t_eval_0

    # Compute exact errors across all sources x targets
    errs_int = np.empty(n_src, dtype=float)
    errs_nv = np.empty(n_src, dtype=float)
    errs_rand = np.empty((n_src, n_rand), dtype=float)
    per_source_summary: list[dict[str, Any]] = []

    for s_i, src in enumerate(src_list):
        u_ex = free_space_green_3d(all_targets, src["coord"], pde=pde, param=param)
        rel = np.abs(u_num[s_i] - u_ex) / np.abs(u_ex)
        errs_int[s_i] = float(rel[0])
        errs_nv[s_i] = float(rel[1])
        errs_rand[s_i] = rel[2:]
        per_source_summary.append(
            {
                "name": src["name"],
                "coord": [float(c) for c in src["coord"]],
                "dist_to_boundary": float(src["dist_to_boundary"]),
                "dist_over_h": float(src["dist_over_h"]),
                "gmres_iters": int(gmres_iters_list[s_i]),
                "err_interior": float(rel[0]),
                "err_near_vertex": float(rel[1]),
                "median_err": float(np.median(rel[2:])),
                "p95_err": float(np.percentile(rel[2:], 95.0)),
                "max_err": float(np.max(rel[2:])),
            }
        )

    def _band_stats(err_2d: np.ndarray) -> dict[str, dict[str, float]]:
        out: dict[str, dict[str, float]] = {}
        band_arr = np.asarray(band_labels)
        for b_name, _, _ in TARGET_DISTANCE_BANDS:
            mask = band_arr == b_name
            vals = err_2d[:, mask].ravel()
            out[b_name] = {
                "count": float(len(vals)),
                "median": float(np.median(vals)),
                "p95": float(np.percentile(vals, 95.0)),
                "max": float(np.max(vals)),
            }
        return out

    cost = compute_equivalent_fine_matvecs(
        pde=pde,
        n_fine=n_fine,
        n_outer_shell=n_outer_shell,
        n_coarse_smooth=n_coarse_smooth,
        unique_cluster_work=unique_work,
        all_cluster_n_per=[c.n_per for c in comps],
        gmres_iters_per_rhs=gmres_iters_list,
    )
    all_rand_flat = errs_rand.ravel()
    return HardenedVertexSolveResult(
        geometry=domain.name,
        pde=pde,
        param=float(param),
        p_shell=p_shell,
        p_core=pc_eff,
        n_sub=n_sub,
        n_sources=n_src,
        n_random_targets=n_rand,
        err_interior_mean=float(np.mean(errs_int)),
        err_near_vertex_mean=float(np.mean(errs_nv)),
        err_near_vertex_max=float(np.max(errs_nv)),
        overall_median_err=float(np.median(all_rand_flat)),
        overall_p95_err=float(np.percentile(all_rand_flat, 95.0)),
        overall_max_err=float(np.max(all_rand_flat)),
        near_0_5h_source_median_err=float(np.median(errs_rand[0])),
        near_0_5h_source_max_err=float(np.max(errs_rand[0])),
        per_source_summary=tuple(per_source_summary),
        distance_band_summary=_band_stats(errs_rand),
        near_0_5h_band_summary=_band_stats(errs_rand[0:1]),
        cost=cost,
        local_setup_time_s=local_setup_time,
        total_setup_time_s=total_setup_time,
        total_solve_time_s=total_solve_time,
        eval_time_s=eval_time,
        n_doubled_levels=max(c.n_doubled for c in comps),
        metadata=dict(hdom.metadata),
    )


def compare_unmatched_vs_matched_skewed_vertex(
    geometry: str = "skewed_tetrahedron",
    pde: str = "laplace",
    param: float = 0.0,
    p_shell: int = 4,
    p_core: int | None = None,
    n_sub: int = 18,
    base_cuts: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0),
    n_targets_per_band: int = 30,
    target_seed: int = 20261226,
    *,
    sources: Sequence[dict[str, Any]] | None = None,
    adaptive_depth: bool = True,
) -> dict[str, Any]:
    """Compare unmatched vs midpoint-strip-width-matched RCIP on a skewed vertex.

    Parameters:
        geometry: ``"skewed_tetrahedron"``, ``"unseen_4face_pyramid"``, or
            ``"unseen_oblique_prism"``.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: PDE screening parameter or wavenumber.
        p_shell: Shell Gauss-Legendre order.
        p_core: Optional inner core order.
        n_sub: Dyadic refinement depth.
        base_cuts: Base across-edge cut ladder.
        n_targets_per_band: Stratified random targets per log-distance band.
        target_seed: Deterministic target sampling seed.
        sources: Optional explicit sequence of exterior source dicts (defaults
            to
            :func:`~volumential.fmm.vertex_rcip_hardening.make_five_exterior_sources`
        ).
        adaptive_depth: Enable angle-adaptive recursion depth on the two-stage
            matched solve (default ``True``).

    Returns:
        Dictionary containing ``unmatched`` and ``matched``
        :class:`~volumential.fmm.vertex_rcip_hardening.HardenedVertexSolveResult`
        instances plus reduction factors.
    """
    if geometry == "skewed_tetrahedron":
        dom_u = make_skewed_tetrahedron_domain(matched=False, base_cuts=base_cuts)
        dom_m = make_skewed_tetrahedron_domain(matched=True, base_cuts=base_cuts)
    elif geometry == "unseen_4face_pyramid":
        dom_u = make_unseen_asymmetric_4face_pyramid_domain(
            matched=False, base_cuts=base_cuts
        )
        dom_m = make_unseen_asymmetric_4face_pyramid_domain(
            matched=True, base_cuts=base_cuts
        )
    elif geometry == "unseen_oblique_prism":
        dom_u = make_unseen_oblique_triangular_prism_domain(
            matched=False, base_cuts=base_cuts
        )
        dom_m = make_unseen_oblique_triangular_prism_domain(
            matched=True, base_cuts=base_cuts
        )
    else:
        raise ValueError(f"Unsupported skewed vertex geometry: {geometry!r}")

    res_u = solve_hardened_3d_vertex_rcip(
        dom_u,
        pde=pde,
        param=param,
        p_shell=p_shell,
        p_core=p_core,
        n_sub=n_sub,
        sources=sources,
        n_targets_per_band=n_targets_per_band,
        target_seed=target_seed,
        use_two_stage_edge_rcip=False,
    )
    res_m = solve_hardened_3d_vertex_rcip(
        dom_m,
        pde=pde,
        param=param,
        p_shell=p_shell,
        p_core=p_core,
        n_sub=n_sub,
        sources=sources,
        n_targets_per_band=n_targets_per_band,
        target_seed=target_seed,
        use_two_stage_edge_rcip=True,
        adaptive_depth=adaptive_depth,
    )
    return {
        "geometry": geometry,
        "pde": pde,
        "param": float(param),
        "unmatched": res_u,
        "matched": res_m,
        "median_error_reduction": res_u.overall_median_err
        / max(res_m.overall_median_err, 1e-30),
        "max_error_reduction": res_u.overall_max_err
        / max(res_m.overall_max_err, 1e-30),
        "near_0_5h_max_error_reduction": res_u.near_0_5h_source_max_err
        / max(res_m.near_0_5h_source_max_err, 1e-30),
    }
