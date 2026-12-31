# SPDX-License-Identifier: MIT
"""Unified 3D vertex-domain recursive RCIP solver, FLOP cost model, and scaling."""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import lu_solve
from scipy.sparse.linalg import LinearOperator

from volumential.fmm.recursive_3d_rcip._vertex_compress import (
    _Cluster3DCompression,
    _compress_cluster_3d,
    _compress_cluster_hardened,
    _reconstruct_cluster_fine_shells,
)
from volumential.fmm.recursive_3d_rcip._vertex_polyhedra import (
    TARGET_DISTANCE_BANDS,
    make_five_exterior_sources,
    make_skewed_tetrahedron_domain,
    make_unseen_asymmetric_4face_pyramid_domain,
    make_unseen_oblique_triangular_prism_domain,
    sample_stratified_interior_targets,
)
from volumential.fmm.recursive_3d_rcip._vertex_quad import (
    _cluster_at_origin,
    _cluster_shell_quads,
    _eval_face_quad_block,
    _eval_face_quad_nodes,
    _quad_n_dof,
)
from volumential.fmm.recursive_3d_rcip._vertex_two_stage import (
    _bbox_dist,
    _compress_two_stage_clusters,
    _evaluate_two_stage_potentials,
    _resolve_face,
)
from volumential.fmm.recursive_3d_rcip.primitives import (
    _run_gmres_rhs,
    free_space_green_3d,
)
from volumential.fmm.recursive_3d_rcip.redheffer import redheffer_apply_level
from volumential.fmm.recursive_3d_rcip.vertex_domains import (
    HardenedVertexDomain3D,
    RecursiveRCIP3DVertexResult,
    RecursiveVertexDomain3D,
    VertexCluster3D,
    VertexConfig,
    make_recursive_cube_domain,
)


@dataclass(frozen=True)
class EquivalentFineMatvecCost:
    """Explicit FLOP breakdown in equivalent uncompressed fine-mesh matvecs."""

    pde: str
    flops_per_fma: float
    fine_matvec_unit: str
    n_fine: int
    n_outer_shell: int
    n_coarse_smooth: int
    n_unique_clusters_compressed: int
    n_rhs: int
    gmres_iters_total: int
    gmres_iters_mean: float
    local_setup_flops: float
    compressed_solve_flops_per_rhs: float
    compressed_solve_flops_total: float
    total_flops_single_rhs: float
    total_flops_multi_rhs: float
    fine_dense_matvec_flops: float
    equiv_fine_matvecs_setup_only: float
    equiv_fine_matvecs_solve_per_rhs: float
    equiv_fine_matvecs_single_rhs: float
    equiv_fine_matvecs_amortized_per_rhs: float
    uncompressed_fine_solve_equiv_matvecs: float


def compute_equivalent_fine_matvecs(
    pde: str,
    n_fine: int,
    n_outer_shell: int,
    n_coarse_smooth: int,
    unique_cluster_work: Sequence[dict[str, int]],
    all_cluster_n_per: Sequence[int],
    gmres_iters_per_rhs: Sequence[int],
) -> EquivalentFineMatvecCost:
    """Compute exact local-setup and GMRES-solve FLOPs in fine-matvec units."""
    if n_fine <= 0 or n_outer_shell <= 0:
        raise ValueError("n_fine and n_outer_shell must be positive")
    if not gmres_iters_per_rhs:
        raise ValueError("gmres_iters_per_rhs must be non-empty")
    c_fma = 8.0 if pde == "helmholtz" else 2.0
    local_flops = 0.0
    for rec in unique_cluster_work:
        nc, ns = int(rec["n_c"]), int(rec["n_s"])
        n_per = nc + ns
        if ns == 0:
            continue
        local_flops += c_fma * float(n_per**3)
        n_schur = int(rec.get("n_schur_steps", 0))
        if n_schur > 0:
            local_flops += (
                n_schur
                * c_fma
                * (
                    (ns**3) / 3.0
                    + 2.0 * (ns**2) * n_per
                    + ns * n_per * nc
                    + 2.0 * (n_per**2) * (ns + nc)
                )
            )
        if int(rec.get("used_redheffer", 0)):
            n_stars = int(rec.get("n_redheffer_stars", 0))
            build_f = c_fma * (
                (ns**3) / 3.0 + (ns**2) * (ns + 2 * n_per) + (n_per**2) * ns
            )
            local_flops += build_f + c_fma * (
                n_stars * (28.0 / 3.0) + 10.0 / 3.0
            ) * float(n_per**3)
        n_so = int(rec.get("n_seam_outer", 0))
        if n_so > 0:
            local_flops += c_fma * (
                nc * n_per * (n_per + nc)
                + (n_so**3) / 3.0
                + (n_so**2) * (3 * nc + n_so)
                + 2.0 * (nc**2) * n_so
            )
        n_w = int(rec.get("n_2d_wedges", 0))
        if n_w > 0:
            p_w = int(rec.get("n_2d_wedge_p", 6))
            steps_w = int(rec.get("n_2d_wedge_steps", 20))
            nw_per, nw_c = 4 * p_w, 2 * p_w
            schur_w = (
                (nw_c**3) / 3.0
                + 2.0 * (nw_c**2) * nw_per
                + nw_c * nw_per * nw_c
                + 4.0 * (nw_per**2) * nw_c
            )
            local_flops += (
                2.0 * float(n_w) * (2.0 * float(nw_per**3) + steps_w * schur_w)
            )

    one_mv = c_fma * (
        float(n_outer_shell) ** 2
        + float(sum(int(m) * int(m) for m in all_cluster_n_per))
    )
    n_rhs = len(gmres_iters_per_rhs)
    iters_tot = int(sum(int(it) for it in gmres_iters_per_rhs))
    iters_mean = float(iters_tot) / float(n_rhs)
    solve_one, solve_tot = iters_mean * one_mv, float(iters_tot) * one_mv
    fine_mv = c_fma * float(n_fine) ** 2
    tot_single, tot_multi = local_flops + solve_one, local_flops + solve_tot
    return EquivalentFineMatvecCost(
        pde=pde,
        flops_per_fma=c_fma,
        fine_matvec_unit="dense_n_fine_squared",
        n_fine=int(n_fine),
        n_outer_shell=int(n_outer_shell),
        n_coarse_smooth=int(n_coarse_smooth),
        n_unique_clusters_compressed=len(unique_cluster_work),
        n_rhs=n_rhs,
        gmres_iters_total=iters_tot,
        gmres_iters_mean=iters_mean,
        local_setup_flops=local_flops,
        compressed_solve_flops_per_rhs=solve_one,
        compressed_solve_flops_total=solve_tot,
        total_flops_single_rhs=tot_single,
        total_flops_multi_rhs=tot_multi,
        fine_dense_matvec_flops=fine_mv,
        equiv_fine_matvecs_setup_only=local_flops / fine_mv,
        equiv_fine_matvecs_solve_per_rhs=solve_one / fine_mv,
        equiv_fine_matvecs_single_rhs=tot_single / fine_mv,
        equiv_fine_matvecs_amortized_per_rhs=(tot_multi / float(n_rhs)) / fine_mv,
        uncompressed_fine_solve_equiv_matvecs=iters_mean,
    )


@dataclass(frozen=True)
class HardenedVertexSolveResult:
    """Comprehensive hardened 3D vertex RCIP solve summary."""

    geometry: str
    pde: str
    param: float
    p_shell: int
    p_core: int
    n_sub: int
    n_sources: int
    n_random_targets: int
    err_interior_mean: float
    err_near_vertex_mean: float
    err_near_vertex_max: float
    overall_median_err: float
    overall_p95_err: float
    overall_max_err: float
    near_0_5h_source_median_err: float
    near_0_5h_source_max_err: float
    per_source_summary: tuple[dict[str, Any], ...]
    distance_band_summary: dict[str, dict[str, float]]
    near_0_5h_band_summary: dict[str, dict[str, float]]
    cost: EquivalentFineMatvecCost
    local_setup_time_s: float
    total_setup_time_s: float
    total_solve_time_s: float
    eval_time_s: float
    n_doubled_levels: int
    metadata: dict[str, Any]


def _assemble_outer_k_circ(
    domain: RecursiveVertexDomain3D,
    outer_quads_per_cluster: Sequence[Sequence[tuple[Any, ...]]],
    pde: str,
    param: float,
    dtype: Any,
    *,
    hardened: bool = False,
) -> tuple[
    list[int],
    np.ndarray,
    np.ndarray,
    list[np.ndarray],
    list[np.ndarray],
    list[float],
]:
    """Enumerate outer buffered-shell nodes, bounding boxes, and ``K_circ``."""
    offsets, cluster_pts, bbox_lo, bbox_hi, diam = [], [], [], [], []
    q_offs, q_sizes, q_planes, q_cid = [], [], [], []
    cur_off = 0
    cu5 = np.array([0.0, 1.0, 0.0, 1.0, 0.5])
    cv5 = np.array([0.0, 0.0, 1.0, 1.0, 0.5])

    for cid, (cl, oqs) in enumerate(
        zip(domain.clusters, outer_quads_per_cluster, strict=True)
    ):
        offsets.append(cur_off)
        pts_l = []
        for f_ref, ua, ub, va, vb, qo in oqs:
            f_obj = _resolve_face(cl, f_ref)
            pts_l.append(_eval_face_quad_nodes(f_obj, ua, ub, va, vb, qo)[0])
            nq = _quad_n_dof(qo)
            q_offs.append(cur_off)
            q_sizes.append(nq)
            q_planes.append(f_obj.plane_id)
            q_cid.append(cid)
            cur_off += nq
        cluster_pts.append(np.vstack(pts_l))
        bb = np.vstack([f.eval_fn(cu5, cv5)[0] for f in cl.faces])
        lo, hi = np.min(bb, axis=0), np.max(bb, axis=0)
        bbox_lo.append(lo)
        bbox_hi.append(hi)
        diam.append(max(float(np.linalg.norm(hi - lo)), 1e-12))

    all_pts = np.vstack(cluster_pts)
    n_tot_q = len(q_planes)
    k_circ = np.zeros((cur_off, cur_off), dtype=dtype)
    for cj, (cl_s, oqs_s) in enumerate(
        zip(domain.clusters, outer_quads_per_cluster, strict=True)
    ):
        col_cur = offsets[cj]
        for f_ref, ua, ub, va, vb, qo_s in oqs_s:
            face_s = _resolve_face(cl_s, f_ref)
            n_col = _quad_n_dof(qo_s)
            col_sl = slice(col_cur, col_cur + n_col)
            col_cur += n_col
            active = [
                qi
                for qi in range(n_tot_q)
                if q_cid[qi] != cj
                and not (face_s.plane_id >= 0 and q_planes[qi] == face_s.plane_id)
            ]
            if not active:
                continue
            idx_r = np.concatenate(
                [np.arange(q_offs[qi], q_offs[qi] + q_sizes[qi]) for qi in active]
            )
            k_circ[idx_r, col_sl] = -2.0 * _eval_face_quad_block(
                all_pts[idx_r],
                face_s,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=False,
                hardened=hardened,
                high_accuracy_close=False,
            )
    return offsets, all_pts, k_circ, bbox_lo, bbox_hi, diam


def _accum_face_quads(
    u_out: np.ndarray,
    targets: np.ndarray,
    cl: VertexCluster3D,
    quads: Sequence[tuple[int, float, float, float, float, int]],
    sig: np.ndarray,
    pde: str,
    param: float,
    *,
    nq_hi: int = 32,
    hardened: bool = False,
    high_accuracy_close: bool = False,
    t_idx: np.ndarray | None = None,
) -> None:
    """Accumulate DLP potential from indexed face quads onto ``u_out``."""
    pts = targets if t_idx is None else targets[t_idx]
    off = 0
    for fs, ua, ub, va, vb, qo in quads:
        nq = qo * qo
        blk = _eval_face_quad_block(
            pts,
            cl.faces[fs],
            ua,
            ub,
            va,
            vb,
            qo,
            pde,
            param,
            nq_hi=nq_hi,
            hardened=hardened,
            high_accuracy_close=high_accuracy_close,
        )
        contrib = blk @ sig[off : off + nq]
        if t_idx is None:
            u_out[:] += contrib
        else:
            u_out[:, t_idx] += contrib.T
        off += nq


def _solve_outer_gmres(
    domain: RecursiveVertexDomain3D,
    r_locs: Sequence[np.ndarray],
    offsets: Sequence[int],
    all_pts: np.ndarray,
    k_circ: np.ndarray,
    src_coords: Sequence[np.ndarray],
    src_labels: Sequence[str],
    pde: str,
    param: float,
    dtype: Any,
    rtol: float,
    rhs_specs: Sequence[dict[str, Any] | None],
) -> tuple[
    list[np.ndarray],
    list[np.ndarray],
    list[list[np.ndarray]],
    list[int],
    list[list[tuple[np.ndarray, np.ndarray]] | None],
    list[np.ndarray | None],
]:
    """Run exact-RHS Schur sweeps (if any) and block-preconditioned GMRES."""
    n_outer = len(all_pts)

    def _matvec(v: np.ndarray) -> np.ndarray:
        v_r = np.empty_like(v)
        for cid, r_loc in enumerate(r_locs):
            sl = slice(offsets[cid], offsets[cid] + r_loc.shape[0])
            v_r[sl] = r_loc @ v[sl]
        return v + k_circ @ v_r

    linop_cls: Any = LinearOperator
    linop = linop_cls((n_outer, n_outer), matvec=_matvec, dtype=dtype)
    g_outer_all = np.column_stack(
        [
            -2.0 * free_space_green_3d(all_pts, sc, pde=pde, param=param)
            for sc in src_coords
        ]
    ).astype(dtype, copy=False)

    def _eval_g_quads(
        cl_ref: VertexCluster3D, qs_ref: Sequence[tuple[Any, ...]]
    ) -> np.ndarray:
        pts_q = np.vstack(
            [
                _eval_face_quad_nodes(
                    q[1] if len(q) == 7 else _resolve_face(cl_ref, q[0]),
                    *(q[2:7] if len(q) == 7 else q[1:6]),
                )[0]
                for q in qs_ref
            ]
        )
        return np.column_stack(
            [
                -2.0 * free_space_green_3d(pts_q, sc, pde=pde, param=param)
                for sc in src_coords
            ]
        ).astype(dtype, copy=False)

    sig0_mats: list[np.ndarray] = []
    unforced_stacks: list[list[tuple[np.ndarray, np.ndarray]] | None] = []
    g_bases: list[np.ndarray | None] = []
    any_exact = False
    for cid, (cl, r_loc, spec) in enumerate(
        zip(domain.clusters, r_locs, rhs_specs, strict=True)
    ):
        sl_c = slice(offsets[cid], offsets[cid] + r_loc.shape[0])
        if spec is None or not spec["levels"]:
            sig0_mats.append(r_loc @ g_outer_all[sl_c, :])
            unforced_stacks.append(None)
            g_bases.append(None)
            continue
        any_exact = True
        r_b = float(spec["r_rad"])
        g_b = _eval_g_quads(cl, spec["base_quads"](r_b))
        sig_in = spec["r_base"] @ g_b
        lvls = spec["levels"]
        unf: list[tuple[np.ndarray, np.ndarray]] = [
            (np.empty(0), np.empty(0))
        ] * len(lvls)
        for k_r in range(len(lvls) - 1, -1, -1):
            _, r_in_a, b_k, _, s_lu, r_in_s, r_out_s = lvls[k_r]
            g_ok = _eval_g_quads(cl, spec["shell_quads"](r_in_s, r_out_s))
            sig_ok = lu_solve(s_lu, g_ok - b_k @ sig_in)
            sig_cp = spec["pw_step"] @ (sig_in - r_in_a @ sig_ok)
            unf[k_r] = (sig_cp, sig_ok)
            sig_in = np.vstack([sig_cp, sig_ok])
        sig0_mats.append(sig_in)
        unforced_stacks.append(unf)
        g_bases.append(g_b)

    tildes, tilde_corrs, sig_outers, iters_list = [], [], [], []
    sig0_all = np.vstack(sig0_mats)
    for s_i, lbl in enumerate(src_labels):
        rhs_i = -(k_circ @ sig0_all[:, s_i]) if any_exact else g_outer_all[:, s_i]
        sol_i, n_it = _run_gmres_rhs(linop, rhs_i, rtol, 60, lbl)
        if any_exact:
            tc, t_s = sol_i, g_outer_all[:, s_i] + sol_i
            sigs = [
                sig0_mats[c_i][:, s_i]
                + r_locs[c_i]
                @ tc[offsets[c_i] : offsets[c_i] + r_locs[c_i].shape[0]]
                for c_i in range(len(r_locs))
            ]
        else:
            t_s, tc = sol_i, sol_i - g_outer_all[:, s_i]
            sigs = [
                r_locs[c_i] @ t_s[offsets[c_i] : offsets[c_i] + r_locs[c_i].shape[0]]
                for c_i in range(len(r_locs))
            ]
        tildes.append(t_s)
        tilde_corrs.append(tc)
        sig_outers.append(sigs)
        iters_list.append(n_it)
    return tildes, tilde_corrs, sig_outers, iters_list, unforced_stacks, g_bases


def _summarize_hardened_result(
    hdom: HardenedVertexDomain3D,
    *,
    pde: str,
    param: float,
    p_shell: int,
    pc: int,
    n_sub: int,
    src_list: Sequence[dict[str, Any]],
    all_targets: np.ndarray,
    band_labels: Sequence[str],
    u_num: np.ndarray,
    gmres_iters_list: Sequence[int],
    n_fine: int,
    n_outer_shell: int,
    n_coarse_smooth: int,
    unique_work: Sequence[dict[str, int]],
    all_n_per: Sequence[int],
    local_setup_time: float,
    total_setup_time: float,
    total_solve_time: float,
    eval_time: float,
    n_doubled: int,
    meta_out: dict[str, Any],
) -> HardenedVertexSolveResult:
    """Compute per-source, per-band, and FLOP-cost summaries for a hardened solve."""
    n_src, n_rand = len(src_list), len(all_targets) - 2
    errs_int, errs_nv = np.empty(n_src), np.empty(n_src)
    errs_rand = np.empty((n_src, n_rand))
    per_src: list[dict[str, Any]] = []
    for s_i, src in enumerate(src_list):
        u_ex = free_space_green_3d(all_targets, src["coord"], pde=pde, param=param)
        rel = np.abs(u_num[s_i] - u_ex) / np.abs(u_ex)
        errs_int[s_i], errs_nv[s_i], errs_rand[s_i] = (
            float(rel[0]),
            float(rel[1]),
            rel[2:],
        )
        per_src.append(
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
    band_arr = np.asarray(band_labels)

    def _bands(err_2d: np.ndarray) -> dict[str, dict[str, float]]:
        return {
            bn: {
                "count": float(len(v := err_2d[:, band_arr == bn].ravel())),
                "median": float(np.median(v)),
                "p95": float(np.percentile(v, 95.0)),
                "max": float(np.max(v)),
            }
            for bn, _, _ in TARGET_DISTANCE_BANDS
        }

    cost = compute_equivalent_fine_matvecs(
        pde=pde,
        n_fine=n_fine,
        n_outer_shell=n_outer_shell,
        n_coarse_smooth=n_coarse_smooth,
        unique_cluster_work=unique_work,
        all_cluster_n_per=all_n_per,
        gmres_iters_per_rhs=gmres_iters_list,
    )
    flat = errs_rand.ravel()
    return HardenedVertexSolveResult(
        geometry=hdom.domain.name,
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
        overall_median_err=float(np.median(flat)),
        overall_p95_err=float(np.percentile(flat, 95.0)),
        overall_max_err=float(np.max(flat)),
        near_0_5h_source_median_err=float(np.median(errs_rand[0])),
        near_0_5h_source_max_err=float(np.max(errs_rand[0])),
        per_source_summary=tuple(per_src),
        distance_band_summary=_bands(errs_rand),
        near_0_5h_band_summary=_bands(errs_rand[0:1]),
        cost=cost,
        local_setup_time_s=local_setup_time,
        total_setup_time_s=total_setup_time,
        total_solve_time_s=total_solve_time,
        eval_time_s=eval_time,
        n_doubled_levels=n_doubled,
        metadata=meta_out,
    )


def _std_rhs_spec(
    cl: VertexCluster3D,
    comp: _Cluster3DCompression,
    edge_cuts: tuple[float, ...],
) -> dict[str, Any] | None:
    """Build exact-RHS upward-sweep descriptor for a standard compressed cluster."""
    if not comp.rhs_schur_levels:
        return None
    n_f = len(cl.faces)

    def _sh(r_a: float, r_b: float, mode: str) -> list[Any]:
        return _cluster_shell_quads(
            cl.kind, n_f, r_a, r_b, mode, edge_cuts, comp.p_shell, comp.p_core
        )

    return {
        "levels": comp.rhs_schur_levels,
        "r_base": comp.r_rhs_base,
        "pw_step": comp.pw_step,
        "r_rad": comp.r_rhs_rad,
        "base_quads": lambda r_b: (
            _sh(0.0, 0.5 * r_b, "core") + _sh(0.5 * r_b, r_b, "shell")
        ),
        "shell_quads": lambda r_a, r_b: _sh(r_a, r_b, "shell"),
    }


def _two_stage_rhs_spec(comp: dict[str, Any], pc: int) -> dict[str, Any] | None:
    """Build exact-RHS upward-sweep descriptor for a two-stage compressed cluster."""
    lvls = comp.get("rhs_schur_levels", [])
    if not lvls:
        return None
    is_k = comp["kind"] == "kite_vertex"
    core_fn: Callable[[float], Any] = comp["core_fn"]
    shell_fn: Callable[[float, float], Any] = comp["shell_fn"]
    return {
        "levels": lvls,
        "r_base": comp["r_rhs_base"],
        "pw_step": comp["pw_step"],
        "r_rad": comp["r_rhs_rad"],
        "base_quads": lambda r_b: (
            (
                [(fc, 0.0, 1.0, 0.0, 1.0, pc) for fc in core_fn(0.5 * r_b)]
                if is_k
                else list(core_fn(0.5 * r_b))
            )
            + list(shell_fn(0.5 * r_b, r_b))
        ),
        "shell_quads": lambda r_a, r_b: list(shell_fn(r_a, r_b)),
    }


def solve_3d_vertex_recursive_rcip(
    domain: RecursiveVertexDomain3D,
    pde: str = "laplace",
    param: float = 0.0,
    p_shell: int = 6,
    p_core: int | None = None,
    n_sub: int = 16,
    use_doubling: bool = True,
    reuse_congruent_clusters: bool = True,
    near_vertex_target: np.ndarray | None = None,
    rtol: float = 1e-13,
    *,
    l_rhs_exact: int = 4,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.25, 25.0),
    power_tol: float = 1e-6,
    power_outer_shells: int = 2,
    hardened: bool = False,
    config: VertexConfig | None = None,
) -> RecursiveRCIP3DVertexResult:
    """Solve a 3D vertex/edge Dirichlet BIE via level-by-level recursive RCIP."""
    if config is not None:
        p_shell, p_core, n_sub = config.p_shell, config.p_core, config.n_sub
        use_doubling = config.use_doubling
        reuse_congruent_clusters = config.reuse_congruent_clusters
        rtol, l_rhs_exact, hardened = (
            config.rtol,
            config.l_rhs_exact,
            config.hardened,
        )
        basis, power_band = config.basis, config.power_band
        power_tol, power_outer_shells = config.power_tol, config.power_outer_shells

    dtype = np.complex128 if pde == "helmholtz" else np.float64
    pc_eff = p_shell if p_core is None else p_core
    t0 = time.perf_counter()

    cache: dict[str, _Cluster3DCompression] = {}
    comps: list[_Cluster3DCompression] = []
    for cl in domain.clusters:
        cl_pc = (
            pc_eff
            if cl.kind == "vertex"
            else (max(p_shell + 3, 9) if cl.kind == "smooth" else p_shell)
        )
        if reuse_congruent_clusters and cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
        else:
            comp = _compress_cluster_3d(
                cl,
                p_shell=p_shell,
                n_sub=n_sub,
                edge_cuts=domain.edge_cuts,
                pde=pde,
                param=param,
                use_doubling=use_doubling,
                p_core=cl_pc,
                l_rhs_exact=l_rhs_exact,
                basis=basis,
                power_band=power_band,
                power_tol=power_tol,
                power_outer_shells=power_outer_shells,
                hardened=hardened,
            )
            comps.append(comp)
            if reuse_congruent_clusters:
                cache[cl.congruence_key] = comp
    local_setup_time = time.perf_counter() - t0

    offsets, all_pts, k_circ, _, _, _ = _assemble_outer_k_circ(
        domain, [c.outer_quads for c in comps], pde, param, dtype, hardened=hardened
    )
    n_outer_shell = len(all_pts)
    n_coarse = sum(cp.p_coarse * cp.p_coarse for cp in domain.coarse_patches)
    n_fine = sum(c.n_fine_cluster for c in comps)
    setup_time = time.perf_counter() - t0

    t1 = time.perf_counter()
    tildes, tilde_corrs, sig_outers, iters, unforced_stacks, g_bases = (
        _solve_outer_gmres(
            domain,
            [c.r_loc for c in comps],
            offsets,
            all_pts,
            k_circ,
            [domain.exterior_source],
            [domain.name],
            pde,
            param,
            dtype,
            rtol,
            [
                _std_rhs_spec(cl, c, domain.edge_cuts)
                for cl, c in zip(domain.clusters, comps, strict=True)
            ],
        )
    )
    solve_time = time.perf_counter() - t1
    tilde, tilde_corr, sig_outer, n_it = (
        tildes[0],
        tilde_corrs[0],
        sig_outers[0],
        iters[0],
    )

    x_near = (
        domain.near_vertex_target
        if near_vertex_target is None
        else np.asarray(near_vertex_target, dtype=float)
    )
    targets = np.vstack([domain.interior_target, x_near])
    v_idx = domain.near_vertex_cluster_idx
    near_dist = float(np.linalg.norm(x_near - domain.clusters[v_idx].anchor))

    u_num = np.zeros(2, dtype=dtype)
    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        if cid != v_idx:
            _accum_face_quads(
                u_num,
                targets,
                cl,
                comp.outer_quads,
                sig_outer[cid],
                pde,
                param,
                nq_hi=28,
                hardened=hardened,
                high_accuracy_close=hardened,
            )

    cl_v, comp_v = domain.clusters[v_idx], comps[v_idx]
    targets_v = targets
    if comp_v.pb_vertex_expand is not None:
        cl_o = _cluster_at_origin(cl_v)
        if cl_o is not cl_v:
            targets_v, cl_v = targets - cl_v.anchor, cl_o
    n_f_v = len(cl_v.faces)
    sl_v = slice(offsets[v_idx], offsets[v_idx] + comp_v.n_per)

    def _sh_v(r_a: float, r_b: float, mode: str) -> list[Any]:
        return _cluster_shell_quads(
            cl_v.kind,
            n_f_v,
            r_a,
            r_b,
            mode,
            domain.edge_cuts,
            comp_v.p_shell,
            comp_v.p_core,
        )

    def _acc(qs: Sequence[Any], sig_s: np.ndarray) -> None:
        _accum_face_quads(
            u_num,
            targets_v,
            cl_v,
            qs,
            sig_s,
            pde,
            param,
            nq_hi=32,
            hardened=hardened,
            high_accuracy_close=hardened,
        )

    unforced_v, g_base_v = unforced_stacks[v_idx], g_bases[v_idx]
    l_rhs_v = len(comp_v.rhs_schur_levels) if unforced_v is not None else 0
    n_rec_v = len(comp_v.recon_steps)

    if l_rhs_v > 0:
        assert unforced_v is not None and g_base_v is not None
        t_extra = tilde_corr[sl_v].copy()
        for k_r in range(l_rhs_v):
            r_k, _, _, a_k, _, r_in_s, r_out_s = comp_v.rhs_schur_levels[k_r]
            sig_o = unforced_v[k_r][1][:, 0] + (r_k @ t_extra)[comp_v.n_c :]
            _acc(_sh_v(r_in_s, r_out_s, "shell"), sig_o)
            t_extra = comp_v.p_step @ t_extra[: comp_v.n_c] - a_k @ sig_o
        t_cur = g_base_v[:, 0] + t_extra
    else:
        t_cur = tilde[sl_v].copy()

    if l_rhs_v < n_rec_v:
        for x2, a_k, r_in, r_out in reversed(
            comp_v.recon_steps[: n_rec_v - l_rhs_v]
        ):
            sig_o = x2 @ t_cur
            _acc(_sh_v(r_in, r_out, "shell"), sig_o)
            t_cur = comp_v.p_step @ t_cur[: comp_v.n_c] - a_k @ sig_o

    deep_rem_v = max(0, comp_v.n_deep - max(0, l_rhs_v - n_rec_v))
    if comp_v.n_deep > 0:
        assert comp_v.a_lap is not None
        rad = 0.25 * (2.0 ** (-max(n_rec_v, l_rhs_v)))
        for step_i in range(deep_rem_v):
            sig_o = (
                redheffer_apply_level(
                    deep_rem_v - step_i, comp_v.r_base, comp_v.q_pows
                )
                @ t_cur
            )[comp_v.n_c :]
            _acc(_sh_v(2.0 * rad, 4.0 * rad, "shell"), sig_o)
            t_cur = comp_v.p_step @ t_cur[: comp_v.n_c] - comp_v.a_lap @ sig_o
            rad *= 0.5
        sig_base = comp_v.r_base @ t_cur
        _acc(_sh_v(2.0 * rad, 4.0 * rad, "shell"), sig_base[comp_v.n_c :])
        _acc(_sh_v(0.0, 2.0 * rad, "core"), sig_base[: comp_v.n_c])
    elif comp_v.pb_vertex_expand is not None:
        lu_s, p_full_v, n_in_v, n_in_f_v, fine_q_1f_v, e_q_v, q_o_v = (
            comp_v.pb_vertex_expand
        )
        sol_pb = lu_solve(lu_s, p_full_v @ t_cur)
        _acc(q_o_v, sol_pb[n_in_v:])
        for fs in range(n_f_v):
            y_face = sol_pb[fs * n_in_f_v : (fs + 1) * n_in_f_v]
            for (ua, ub, va, vb, qo), e_q in zip(fine_q_1f_v, e_q_v, strict=True):
                _acc([(fs, ua, ub, va, vb, qo)], e_q @ y_face)
    else:
        h0 = 2.0 ** (-n_sub)
        sig_base = np.linalg.solve(comp_v.m_base, t_cur)
        _acc(_sh_v(h0, 2.0 * h0, "shell"), sig_base[comp_v.n_c :])
        _acc(_sh_v(0.0, h0, "core"), sig_base[: comp_v.n_c])

    u_ex = free_space_green_3d(targets, domain.exterior_source, pde=pde, param=param)
    comp_ratio = float(n_fine) / float(n_coarse)
    return RecursiveRCIP3DVertexResult(
        geometry=domain.name,
        pde=pde,
        param=float(param),
        p_shell=p_shell,
        n_sub=n_sub,
        n_coarse=n_coarse,
        n_outer_shell=n_outer_shell,
        n_fine=n_fine,
        compression_ratio=comp_ratio,
        flops_reduction=comp_ratio * comp_ratio,
        n_unique_clusters_compressed=len(cache)
        if reuse_congruent_clusters
        else len(domain.clusters),
        n_doubled_levels=max(c.n_doubled for c in comps),
        gmres_iters=n_it,
        local_setup_time_s=local_setup_time,
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(abs(u_num[0] - u_ex[0]) / abs(u_ex[0])),
        err_near_vertex=float(abs(u_num[1] - u_ex[1]) / abs(u_ex[1])),
        near_vertex_distance=near_dist,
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
    """Solve a 3D vertex/edge BIE with hardened close eval and multi-source rigor."""
    domain = hdom.domain
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    pc_eff = (
        (max(p_shell + 4, 10) if p_shell >= 4 else p_shell)
        if p_core is None
        else p_core
    )
    two_stage = use_two_stage_edge_rcip or hdom.kite_cluster_specs is not None
    pe = (
        int(p_edge)
        if p_edge is not None
        else (
            min(12, max(p_shell + 2, 2 * p_shell - 2)) if p_shell >= 4 else p_shell
        )
    )
    l_rhs_req = max(0, int(l_rhs_exact))
    t0 = time.perf_counter()

    ts_comps: list[dict[str, Any]] = []
    std_comps: list[_Cluster3DCompression] = []
    if two_stage:
        ts_comps, unique_work = _compress_two_stage_clusters(
            hdom,
            pde=pde,
            param=param,
            dtype=dtype,
            p=p_shell,
            pe=pe,
            pc=pc_eff,
            n_sub=n_sub,
            base_edge_depth=min(n_edge_deep, max(n_sub, 4)),
            c_edge=0.5,
            use_doubling=use_doubling,
            reuse_congruent_clusters=reuse_congruent_clusters,
            l_top_nonlaplace=l_top_nonlaplace,
            l_top_curved=l_top_curved,
            adaptive_depth=adaptive_depth,
            l_rhs_req=l_rhs_req,
        )
        outer_quads_all = [c["outer_quads"] for c in ts_comps]
        r_locs = [c["r_loc"] for c in ts_comps]
        rhs_specs = [_two_stage_rhs_spec(c, pc_eff) for c in ts_comps]
    else:
        cache: dict[str, _Cluster3DCompression] = {}
        unique_work = []
        for cid, cl in enumerate(domain.clusters):
            cl_pc = (
                pc_eff
                if cl.kind == "vertex"
                else (max(p_shell + 3, 9) if cl.kind == "smooth" else p_shell)
            )
            if reuse_congruent_clusters and cl.congruence_key in cache:
                std_comps.append(cache[cl.congruence_key])
            else:
                ov = (
                    None
                    if hdom.cluster_face_cuts is None
                    else hdom.cluster_face_cuts[cid]
                )
                comp = _compress_cluster_hardened(
                    cl,
                    p_shell,
                    cl_pc,
                    n_sub,
                    domain.edge_cuts,
                    ov,
                    pde,
                    param,
                    use_doubling=use_doubling,
                )
                std_comps.append(comp)
                unique_work.append(comp.work_record)
                if reuse_congruent_clusters:
                    cache[cl.congruence_key] = comp
        outer_quads_all = [c.outer_quads for c in std_comps]
        r_locs = [c.r_loc for c in std_comps]
        rhs_specs = [None] * len(std_comps)

    local_setup_time = time.perf_counter() - t0
    offsets, all_pts, k_circ, bbox_lo, bbox_hi, diam = _assemble_outer_k_circ(
        domain, outer_quads_all, pde, param, dtype, hardened=True
    )
    n_outer_shell = len(all_pts)
    total_setup_time = time.perf_counter() - t0

    src_list = make_five_exterior_sources(hdom) if sources is None else list(sources)
    rand_targets, _, band_labels = sample_stratified_interior_targets(
        hdom, n_per_band=n_targets_per_band, seed=target_seed
    )
    all_targets = np.vstack(
        [
            domain.interior_target[None, :],
            domain.near_vertex_target[None, :],
            rand_targets,
        ]
    )

    t_solve_0 = time.perf_counter()
    tildes, tilde_corrs, sig_outers, iters_list, unforced_stacks, g_bases = (
        _solve_outer_gmres(
            domain,
            r_locs,
            offsets,
            all_pts,
            k_circ,
            [src["coord"] for src in src_list],
            [f"{domain.name}/{src['name']}" for src in src_list],
            pde,
            param,
            dtype,
            rtol,
            rhs_specs,
        )
    )
    total_solve_time = time.perf_counter() - t_solve_0

    t_eval_0 = time.perf_counter()
    if two_stage:
        u_num = _evaluate_two_stage_potentials(
            domain,
            ts_comps,
            offsets,
            bbox_lo,
            bbox_hi,
            diam,
            all_targets,
            sig_outers,
            tildes,
            tilde_corrs,
            unforced_stacks,
            g_bases,
            p=p_shell,
            pe=pe,
            pc=pc_eff,
            pde=pde,
            param=param,
            dtype=dtype,
        )
        n_fine = sum(int(c["n_fine"]) for c in ts_comps)
        all_n_per = [int(c["n_per"]) for c in ts_comps]
        n_doubled = max(int(c["n_doubled"]) for c in ts_comps)
        meta_out = {
            **hdom.metadata,
            "two_stage_edge_rcip": True,
            "adaptive_depth": adaptive_depth,
            "p_edge": pe,
            "l_rhs_exact": l_rhs_req,
        }
    else:
        n_src = len(src_list)
        u_num = np.zeros((n_src, len(all_targets)), dtype=dtype)
        r_level_caches: dict[str, dict[int, np.ndarray]] = {}
        for cid, (cl, comp) in enumerate(
            zip(domain.clusters, std_comps, strict=True)
        ):
            need_fine = (comp.kind != "smooth") & (
                _bbox_dist(all_targets, bbox_lo[cid], bbox_hi[cid])
                < 0.75 * diam[cid]
            )
            if np.any(~need_fine):
                sig_far = np.column_stack([sig_outers[s][cid] for s in range(n_src)])
                _accum_face_quads(
                    u_num,
                    all_targets,
                    cl,
                    comp.outer_quads,
                    sig_far,
                    pde,
                    param,
                    hardened=True,
                    high_accuracy_close=True,
                    t_idx=np.where(~need_fine)[0],
                )
            if np.any(need_fine):
                fine_idx = np.where(need_fine)[0]
                sl_c = slice(offsets[cid], offsets[cid] + comp.n_per)
                t_mat = np.column_stack([tildes[s][sl_c] for s in range(n_src)])
                lvl_cache = r_level_caches.setdefault(cl.congruence_key, {})
                for qs_sh, sig_sh in _reconstruct_cluster_fine_shells(
                    cl, comp, t_mat, r_level_cache=lvl_cache
                ):
                    _accum_face_quads(
                        u_num,
                        all_targets,
                        cl,
                        qs_sh,
                        sig_sh,
                        pde,
                        param,
                        hardened=True,
                        high_accuracy_close=True,
                        t_idx=fine_idx,
                    )
        n_fine = sum(c.n_fine_cluster for c in std_comps)
        all_n_per = [c.n_per for c in std_comps]
        n_doubled = max(c.n_doubled for c in std_comps)
        meta_out = dict(hdom.metadata)
    eval_time = time.perf_counter() - t_eval_0

    return _summarize_hardened_result(
        hdom,
        pde=pde,
        param=param,
        p_shell=p_shell,
        pc=pc_eff,
        n_sub=n_sub,
        src_list=src_list,
        all_targets=all_targets,
        band_labels=band_labels,
        u_num=u_num,
        gmres_iters_list=iters_list,
        n_fine=n_fine,
        n_outer_shell=n_outer_shell,
        n_coarse_smooth=sum(
            cp.p_coarse * cp.p_coarse for cp in domain.coarse_patches
        ),
        unique_work=unique_work,
        all_n_per=all_n_per,
        local_setup_time=local_setup_time,
        total_setup_time=total_setup_time,
        total_solve_time=total_solve_time,
        eval_time=eval_time,
        n_doubled=n_doubled,
        meta_out=meta_out,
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
    """Two-stage 2D-wedge residual-corrected 3D vertex/edge RCIP solver."""
    return solve_hardened_3d_vertex_rcip(
        hdom,
        pde=pde,
        param=param,
        p_shell=p_shell,
        p_core=p_core,
        n_sub=n_sub,
        use_doubling=use_doubling,
        reuse_congruent_clusters=reuse_congruent_clusters,
        sources=sources,
        n_targets_per_band=n_targets_per_band,
        target_seed=target_seed,
        rtol=rtol,
        use_two_stage_edge_rcip=True,
        n_edge_deep=n_edge_deep,
        l_top_nonlaplace=l_top_nonlaplace,
        l_top_curved=l_top_curved,
        adaptive_depth=adaptive_depth,
        p_edge=p_edge,
        l_rhs_exact=l_rhs_exact,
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
    """Compare unmatched vs midpoint-strip-width-matched RCIP on a skewed vertex."""
    builders = {
        "skewed_tetrahedron": make_skewed_tetrahedron_domain,
        "unseen_4face_pyramid": make_unseen_asymmetric_4face_pyramid_domain,
        "unseen_oblique_prism": make_unseen_oblique_triangular_prism_domain,
    }
    if geometry not in builders:
        raise ValueError(f"Unsupported skewed vertex geometry: {geometry!r}")
    fn = builders[geometry]
    common: dict[str, Any] = {
        "pde": pde,
        "param": param,
        "p_shell": p_shell,
        "p_core": p_core,
        "n_sub": n_sub,
        "sources": sources,
        "n_targets_per_band": n_targets_per_band,
        "target_seed": target_seed,
    }
    res_u = solve_hardened_3d_vertex_rcip(
        fn(matched=False, base_cuts=base_cuts),
        use_two_stage_edge_rcip=False,
        **common,
    )
    res_m = solve_hardened_3d_vertex_rcip(
        fn(matched=True, base_cuts=base_cuts),
        use_two_stage_edge_rcip=True,
        adaptive_depth=adaptive_depth,
        **common,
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


def measure_3d_vertex_setup_scaling(
    n_sub_values: Sequence[int] = (4, 8, 16, 24),
    p_shell: int = 5,
    pde: str = "laplace",
    param: float = 0.0,
    use_doubling: bool = False,
) -> list[dict[str, float]]:
    """Measure local recursive 3D cube-vertex setup time vs refinement depth."""
    cluster = make_recursive_cube_domain().clusters[0]
    rows: list[dict[str, float]] = []
    for ns in n_sub_values:
        t0 = time.perf_counter()
        comp = _compress_cluster_3d(
            cluster,
            p_shell=p_shell,
            n_sub=int(ns),
            edge_cuts=(0.0, 0.2, 1.0),
            pde=pde,
            param=param,
            use_doubling=use_doubling,
        )
        rows.append(
            {
                "n_sub": float(ns),
                "n_fine_cluster": float(comp.n_fine_cluster),
                "time_s": time.perf_counter() - t0,
                "n_doubled": float(comp.n_doubled),
            }
        )
    return rows


def compute_localized_window_sparsity(
    domain: RecursiveVertexDomain3D,
    p_shell: int = 6,
    p_core: int | None = None,
) -> dict[str, float]:
    """Measure exact localized-RCIP and Gaussian-window sparsity on a 3D domain."""
    pc = p_shell if p_core is None else p_core
    pts_all: list[np.ndarray] = []
    block_nnz = n_cluster_dofs = n_smooth_dofs = 0
    for cl in domain.clusters:
        n_f = len(cl.faces)
        if cl.kind == "smooth":
            outer_qs = [(0, 0.0, 1.0, 0.0, 1.0, max(p_shell + 3, 9))]
        elif cl.kind == "edge" and len(domain.edge_cuts) > 2:
            sc = [0.5 * c for c in domain.edge_cuts] + [1.0]
            outer_qs = [(fi, 0.0, sc[1], 0.0, 1.0, p_shell) for fi in range(n_f)] + [
                (fi, sc[ic], sc[ic + 1], 0.0, 1.0, p_shell)
                for fi in range(n_f)
                for ic in range(1, len(sc) - 1)
            ]
        else:
            outer_qs = _cluster_shell_quads(
                cl.kind, n_f, 0.0, 0.5, "core", domain.edge_cuts, p_shell, pc
            ) + _cluster_shell_quads(
                cl.kind, n_f, 0.5, 1.0, "shell", domain.edge_cuts, p_shell, pc
            )
        n_per = 0
        for fi, ua, ub, va, vb, qo in outer_qs:
            pos = _eval_face_quad_nodes(cl.faces[fi], ua, ub, va, vb, qo)[0]
            pts_all.append(pos)
            n_per += len(pos)
        if cl.kind == "smooth":
            n_smooth_dofs += n_per
        else:
            block_nnz += n_per * n_per
            n_cluster_dofs += n_per

    all_pts = np.vstack(pts_all)
    n_tot, rad_sq, win_nnz = len(all_pts), (2.0 * domain.window_rho) ** 2, 0
    for i0 in range(0, n_tot, 512):
        diff = all_pts[i0 : i0 + 512, None, :] - all_pts[None, :, :]
        win_nnz += int(np.sum(np.sum(diff * diff, axis=-1) <= rad_sq))
    return {
        "n_coarse_dof": float(n_tot),
        "n_cluster_dofs": float(n_cluster_dofs),
        "n_smooth_dofs": float(n_smooth_dofs),
        "n_clusters": float(len(domain.clusters)),
        "n_smooth_patches": float(len(domain.coarse_patches)),
        "rcip_block_nnz_fraction": float(block_nnz / max(n_tot * n_tot, 1)),
        "window_support_nnz_fraction": float(win_nnz / max(n_tot * n_tot, 1)),
    }
