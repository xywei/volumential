# SPDX-License-Identifier: MIT
"""Unified 3D vertex-domain recursive RCIP solver, FLOP cost model, and scaling."""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.linalg import lu_solve
from scipy.sparse.linalg import LinearOperator

from . import (
    _precond as _pc,
    _vertex_compress as _vc,
    _vertex_polyhedra as _vp,
    _vertex_quad as _vq,
    _vertex_two_stage as _vt,
    primitives as _pr,
    vertex_domains as _vd,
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
    pde: str, n_fine: int, n_outer_shell: int, n_coarse_smooth: int,
    unique_cluster_work: Sequence[dict[str, int]],
    all_cluster_n_per: Sequence[int], gmres_iters_per_rhs: Sequence[int],
) -> EquivalentFineMatvecCost:
    """Compute exact local-setup and GMRES-solve FLOPs in fine-matvec units."""
    if n_fine <= 0 or n_outer_shell <= 0:
        raise ValueError("n_fine and n_outer_shell must be positive")
    if not gmres_iters_per_rhs:
        raise ValueError("gmres_iters_per_rhs must be non-empty")
    cfma, lf = (8.0 if pde == "helmholtz" else 2.0), 0.0
    for rec in unique_cluster_work:
        nc, ns = int(rec["n_c"]), int(rec["n_s"])
        np_ = nc + ns
        if ns == 0:
            continue
        lf += cfma * float(np_**3)
        if (nsc := int(rec.get("n_schur_steps", 0))) > 0:
            lf += nsc * cfma * (
                ns**3 / 3 + 2 * ns**2 * np_ + ns * np_ * nc + 2 * np_**2 * (ns + nc)
            )
        if int(rec.get("used_redheffer", 0)):
            nst = int(rec.get("n_redheffer_stars", 0))
            lf += cfma * (
                ns**3 / 3 + ns**2 * (ns + 2 * np_) + np_**2 * ns
                + (nst * 28.0 + 10.0) / 3.0 * float(np_**3)
            )
        if (nso := int(rec.get("n_seam_outer", 0))) > 0:
            lf += cfma * (
                nc * np_ * (np_ + nc) + nso**3 / 3.0
                + nso**2 * (3 * nc + nso) + 2 * nc**2 * nso
            )
        if (nw := int(rec.get("n_2d_wedges", 0))) > 0:
            pw = int(rec.get("n_2d_wedge_p", 6))
            sw = int(rec.get("n_2d_wedge_steps", 20))
            nwp, nwc = 4 * pw, 2 * pw
            lf += 2.0 * nw * (
                2 * nwp**3 + sw * (nwc**3 / 3 + 3 * nwc**2 * nwp + 4 * nwp**2 * nwc)
            )
    s_np2 = float(sum(int(m) ** 2 for m in all_cluster_n_per))
    mv1 = cfma * (float(n_outer_shell) ** 2 + s_np2)
    nr = len(gmres_iters_per_rhs)
    it_t = int(sum(int(i) for i in gmres_iters_per_rhs))
    it_m = float(it_t) / float(nr)
    s1, st, fmv = it_m * mv1, float(it_t) * mv1, cfma * float(n_fine) ** 2
    t1, tm = lf + s1, lf + st
    return EquivalentFineMatvecCost(
        pde, cfma, "dense_n_fine_squared", int(n_fine), int(n_outer_shell),
        int(n_coarse_smooth), len(unique_cluster_work), nr, it_t, it_m, lf, s1,
        st, t1, tm, fmv, lf / fmv, s1 / fmv, t1 / fmv, (tm / float(nr)) / fmv, it_m,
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
    domain, outer_quads_per_cluster, pde, param, dtype, *, hardened=False,
):
    offs, cpts, blo, bhi, diam = [], [], [], [], []
    qoff, qsz, qpl, qcid, cur = [], [], [], [], 0
    cu5, cv5 = np.array([0, 1, 0, 1, 0.5]), np.array([0, 0, 1, 1, 0.5])
    for cid, (cl, oqs) in enumerate(
        zip(domain.clusters, outer_quads_per_cluster, strict=True),
    ):
        offs.append(cur)
        pl = []
        for fref, ua, ub, va, vb, qo in oqs:
            fo = _vt._resolve_face(cl, fref)
            pl.append(_vq._eval_face_quad_nodes(fo, ua, ub, va, vb, qo)[0])
            nq = _vq._quad_n_dof(qo)
            qoff.append(cur)
            qsz.append(nq)
            qpl.append(fo.plane_id)
            qcid.append(cid)
            cur += nq
        cpts.append(np.vstack(pl))
        bb = np.vstack([f.eval_fn(cu5, cv5)[0] for f in cl.faces])
        lo, hi = np.min(bb, axis=0), np.max(bb, axis=0)
        blo.append(lo)
        bhi.append(hi)
        diam.append(max(float(np.linalg.norm(hi - lo)), 1e-12))
    apts, ntq, kc = np.vstack(cpts), len(qpl), np.zeros((cur, cur), dtype=dtype)
    row_cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for cj, (cls, oqs) in enumerate(
        zip(domain.clusters, outer_quads_per_cluster, strict=True),
    ):
        cc = offs[cj]
        for fref, ua, ub, va, vb, qos in oqs:
            fs, ncol = _vt._resolve_face(cls, fref), _vq._quad_n_dof(qos)
            csl = slice(cc, cc + ncol)
            cc += ncol
            rkey = (cj, fs.plane_id)
            if rkey not in row_cache:
                act = [
                    qi for qi in range(ntq)
                    if qcid[qi] != cj and not (
                        fs.plane_id >= 0 and qpl[qi] == fs.plane_id
                    )
                ]
                if act:
                    ir_c = np.concatenate(
                        [np.arange(qoff[qi], qoff[qi] + qsz[qi]) for qi in act],
                    )
                    row_cache[rkey] = (ir_c, apts[ir_c])
                else:
                    row_cache[rkey] = (np.empty(0, dtype=np.intp), np.empty((0, 3)))
            ir, pts_ir = row_cache[rkey]
            if len(ir) > 0:
                kc[ir, csl] = -2.0 * _vq._eval_face_quad_block(
                    pts_ir, fs, ua, ub, va, vb, qos, pde, param,
                    same_quad=False, hardened=hardened, high_accuracy_close=False,
                )
    return offs, apts, kc, blo, bhi, diam

def _accum_face_quads(
    u_out, targets, cl, quads, sig, pde, param, *,
    nq_hi=32, hardened=False, high_accuracy_close=False, t_idx=None,
):
    pts, off = (targets if t_idx is None else targets[t_idx]), 0
    for fs, ua, ub, va, vb, qo in quads:
        nq = qo * qo
        blk = _vq._eval_face_quad_block(
            pts, cl.faces[fs], ua, ub, va, vb, qo, pde, param,
            nq_hi=nq_hi, hardened=hardened, high_accuracy_close=high_accuracy_close,
        )
        c = blk @ sig[off : off + nq]
        if t_idx is None:
            u_out[:] += c
        else:
            u_out[:, t_idx] += c.T
        off += nq

def _solve_outer_gmres(
    domain, r_locs, offsets, all_pts, k_circ, src_coords, src_labels,
    pde, param, dtype, rtol, rhs_specs,
):
    no = len(all_pts)

    def _mv(v):
        vr = np.empty_like(v)
        for cid, rl in enumerate(r_locs):
            sl = slice(offsets[cid], offsets[cid] + rl.shape[0])
            vr[sl] = rl @ v[sl]
        return v + k_circ @ vr

    lo_cls: Any = LinearOperator
    linop = lo_cls((no, no), matvec=_mv, dtype=dtype)
    g_out = np.column_stack([
        -2.0 * _pr.free_space_green_3d(all_pts, sc, pde=pde, param=param)
        for sc in src_coords
    ]).astype(dtype, copy=False)

    def _egq(cl, qs):
        pq = np.vstack([
            _vq._eval_face_quad_nodes(
                q[1] if len(q) == 7 else _vt._resolve_face(cl, q[0]),
                *(q[2:7] if len(q) == 7 else q[1:6]),
            )[0]
            for q in qs
        ])
        return np.column_stack([
            -2.0 * _pr.free_space_green_3d(pq, sc, pde=pde, param=param)
            for sc in src_coords
        ]).astype(dtype, copy=False)

    s0m, unfs, gbs, any_ex = [], [], [], False
    for cid, (cl, rl, sp) in enumerate(
        zip(domain.clusters, r_locs, rhs_specs, strict=True),
    ):
        sl = slice(offsets[cid], offsets[cid] + rl.shape[0])
        if sp is None or not sp["levels"]:
            s0m.append(rl @ g_out[sl, :])
            unfs.append(None)
            gbs.append(None)
            continue
        any_ex = True
        gb = _egq(cl, sp["base_quads"](float(sp["r_rad"])))
        si, lvls = sp["r_base"] @ gb, sp["levels"]
        unf: list[tuple[np.ndarray, np.ndarray]] = [
            (np.empty(0), np.empty(0))
        ] * len(lvls)
        for kr in range(len(lvls) - 1, -1, -1):
            _, ria, bk, _, slu, r0, r1 = lvls[kr]
            sok = lu_solve(slu, _egq(cl, sp["shell_quads"](r0, r1)) - bk @ si)
            scp = sp["pw_step"] @ (si - ria @ sok)
            unf[kr], si = (scp, sok), np.vstack([scp, sok])
        s0m.append(si)
        unfs.append(unf)
        gbs.append(gb)
    tildes, tcorrs, souts, iters, s0a = [], [], [], [], np.vstack(s0m)
    for si, lbl in enumerate(src_labels):
        rhs_i = -(k_circ @ s0a[:, si]) if any_ex else g_out[:, si]
        sol, nit = _pr._run_gmres_rhs(linop, rhs_i, rtol, 60, lbl)
        if any_ex:
            tc, ts = sol, g_out[:, si] + sol
            sigs = [
                s0m[c][:, si] + rl @ tc[offsets[c] : offsets[c] + rl.shape[0]]
                for c, rl in enumerate(r_locs)
            ]
        else:
            ts, tc = sol, sol - g_out[:, si]
            sigs = [
                rl @ ts[offsets[c] : offsets[c] + rl.shape[0]]
                for c, rl in enumerate(r_locs)
            ]
        tildes.append(ts)
        tcorrs.append(tc)
        souts.append(sigs)
        iters.append(nit)
    return tildes, tcorrs, souts, iters, unfs, gbs

def _summarize_hardened_result(
    hdom, *, pde, param, p_shell, pc, n_sub, src_list, all_targets, band_labels,
    u_num, gmres_iters_list, n_fine, n_outer_shell, n_coarse_smooth, unique_work,
    all_n_per, local_setup_time, total_setup_time, total_solve_time, eval_time,
    n_doubled, meta_out,
):
    ns, nr = len(src_list), len(all_targets) - 2
    ei, env, er, psrc = np.empty(ns), np.empty(ns), np.empty((ns, nr)), []
    for si, src in enumerate(src_list):
        uex = _pr.free_space_green_3d(
            all_targets, src["coord"], pde=pde, param=param,
        )
        rel = np.abs(u_num[si] - uex) / np.abs(uex)
        ei[si], env[si], er[si] = float(rel[0]), float(rel[1]), rel[2:]
        psrc.append({
            "name": src["name"], "coord": [float(c) for c in src["coord"]],
            "dist_to_boundary": float(src["dist_to_boundary"]),
            "dist_over_h": float(src["dist_over_h"]),
            "gmres_iters": int(gmres_iters_list[si]),
            "err_interior": float(rel[0]), "err_near_vertex": float(rel[1]),
            "median_err": float(np.median(rel[2:])),
            "p95_err": float(np.percentile(rel[2:], 95.0)),
            "max_err": float(np.max(rel[2:])),
        })
    ba = np.asarray(band_labels)

    def _bands(e2):
        return {
            bn: {
                "count": float(len(v := e2[:, ba == bn].ravel())),
                "median": float(np.median(v)),
                "p95": float(np.percentile(v, 95.0)), "max": float(np.max(v)),
            }
            for bn, _, _ in _vp.TARGET_DISTANCE_BANDS
        }

    cost = compute_equivalent_fine_matvecs(
        pde, n_fine, n_outer_shell, n_coarse_smooth,
        unique_work, all_n_per, gmres_iters_list,
    )
    fl = er.ravel()
    return HardenedVertexSolveResult(
        hdom.domain.name, pde, float(param), p_shell, pc, n_sub, ns, nr,
        float(np.mean(ei)), float(np.mean(env)), float(np.max(env)),
        float(np.median(fl)), float(np.percentile(fl, 95.0)), float(np.max(fl)),
        float(np.median(er[0])), float(np.max(er[0])), tuple(psrc),
        _bands(er), _bands(er[0:1]), cost, local_setup_time, total_setup_time,
        total_solve_time, eval_time, n_doubled, meta_out,
    )

def _std_rhs_spec(cl, comp, edge_cuts):
    if not comp.rhs_schur_levels:
        return None
    nf = len(cl.faces)

    def _sh(ra, rb, m):
        return _vq._cluster_shell_quads(
            cl.kind, nf, ra, rb, m, edge_cuts, comp.p_shell, comp.p_core,
        )

    return {
        "levels": comp.rhs_schur_levels, "r_base": comp.r_rhs_base,
        "pw_step": comp.pw_step, "r_rad": comp.r_rhs_rad,
        "base_quads": lambda rb: (
            _sh(0, 0.5 * rb, "core") + _sh(0.5 * rb, rb, "shell")
        ),
        "shell_quads": lambda ra, rb: _sh(ra, rb, "shell"),
    }

def _two_stage_rhs_spec(comp, pc):
    if not (lvls := comp.get("rhs_schur_levels", [])):
        return None
    isk, cf, sf = comp["kind"] == "kite_vertex", comp["core_fn"], comp["shell_fn"]

    def _bq(rb):
        core = (
            [(f, 0, 1, 0, 1, pc) for f in cf(0.5 * rb)]
            if isk else list(cf(0.5 * rb))
        )
        return core + list(sf(0.5 * rb, rb))

    return {
        "levels": lvls, "r_base": comp["r_rhs_base"], "pw_step": comp["pw_step"],
        "r_rad": comp["r_rhs_rad"], "base_quads": _bq,
        "shell_quads": lambda ra, rb: list(sf(ra, rb)),
    }

def _compress_clusters_cached(clusters, p_shell, pc_eff, reuse, build_fn):
    cache, comps, uwork = {}, [], []
    for cid, cl in enumerate(clusters):
        cpc = (
            pc_eff if cl.kind == "vertex"
            else (max(p_shell + 3, 9) if cl.kind == "smooth" else p_shell)
        )
        if reuse and cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
        else:
            c = build_fn(cid, cl, cpc)
            comps.append(c)
            uwork.append(c.work_record)
            if reuse:
                cache[cl.congruence_key] = c
    return comps, uwork, len(cache) if reuse else len(clusters)

def solve_3d_vertex_recursive_rcip(
    domain: _vd.RecursiveVertexDomain3D, pde: str = "laplace", param: float = 0.0,
    p_shell: int = 6, p_core: int | None = None, n_sub: int = 16,
    use_doubling: bool = True, reuse_congruent_clusters: bool = True,
    near_vertex_target: np.ndarray | None = None, rtol: float = 1e-13, *,
    l_rhs_exact: int = 4, basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.25, 25.0), power_tol: float = 1e-6,
    power_outer_shells: int = 2, hardened: bool = False,
    config: _vd.VertexConfig | None = None, matrix_free: bool = False,
) -> _vd.RecursiveRCIP3DVertexResult:
    """Solve a 3D vertex/edge Dirichlet BIE via level-by-level recursive RCIP."""
    if config is not None:
        p_shell, p_core, n_sub = config.p_shell, config.p_core, config.n_sub
        use_doubling = config.use_doubling
        reuse_congruent_clusters = config.reuse_congruent_clusters
        rtol, l_rhs_exact = config.rtol, config.l_rhs_exact
        hardened, basis = config.hardened, config.basis
        power_band = config.power_band
        power_tol, power_outer_shells = config.power_tol, config.power_outer_shells
    dt, t0 = _pr._pde_dtype(pde), time.perf_counter()
    pc_eff = p_shell if p_core is None else p_core
    comps, _, n_uniq = _compress_clusters_cached(
        domain.clusters, p_shell, pc_eff, reuse_congruent_clusters,
        lambda _, cl, cpc: _vc._compress_cluster_3d(
            cl, p_shell=p_shell, n_sub=n_sub, edge_cuts=domain.edge_cuts,
            pde=pde, param=param, use_doubling=use_doubling, p_core=cpc,
            l_rhs_exact=l_rhs_exact, basis=basis, power_band=power_band,
            power_tol=power_tol, power_outer_shells=power_outer_shells,
            hardened=hardened,
        ),
    )
    loc_t = time.perf_counter() - t0
    if matrix_free:
        kc_op, apts, offs_t = _pc._build_vertex_k_off_operator(
            domain, [c.outer_quads for c in comps], pde, param, dt,
            hardened=hardened,
        )
        offs, kc = list(offs_t), kc_op
    else:
        offs, apts, kc, _, _, _ = _assemble_outer_k_circ(
            domain, [c.outer_quads for c in comps], pde, param, dt,
            hardened=hardened,
        )
    no = len(apts)
    nc = sum(cp.p_coarse**2 for cp in domain.coarse_patches)
    nf = sum(c.n_fine_cluster for c in comps)
    setup_t, t1 = time.perf_counter() - t0, time.perf_counter()
    rspecs = [
        _std_rhs_spec(cl, c, domain.edge_cuts)
        for cl, c in zip(domain.clusters, comps, strict=True)
    ]
    tildes, tcorrs, souts, iters, unfs, gbs = _solve_outer_gmres(
        domain, [c.r_loc for c in comps], offs, apts, kc,
        [domain.exterior_source], [domain.name], pde, param, dt, rtol, rspecs,
    )
    solve_t = time.perf_counter() - t1
    tilde, tcorr, sout, nit = tildes[0], tcorrs[0], souts[0], iters[0]
    xn = (
        domain.near_vertex_target if near_vertex_target is None
        else np.asarray(near_vertex_target, float)
    )
    tgts = np.vstack([domain.interior_target, xn])
    vi = domain.near_vertex_cluster_idx
    ndist = float(np.linalg.norm(xn - domain.clusters[vi].anchor))
    u_num = np.zeros(2, dtype=dt)
    for cid, (cl, c) in enumerate(zip(domain.clusters, comps, strict=True)):
        if cid != vi:
            _accum_face_quads(
                u_num, tgts, cl, c.outer_quads, sout[cid], pde, param,
                nq_hi=28, hardened=hardened, high_accuracy_close=hardened,
            )
    clv, cv, tv = domain.clusters[vi], comps[vi], tgts
    if (
        cv.pb_vertex_expand is not None
        and (clo := _vq._cluster_at_origin(clv)) is not clv
    ):
        tv, clv = tgts - clv.anchor, clo
    nfv, slv = len(clv.faces), slice(offs[vi], offs[vi] + cv.n_per)

    def _shv(ra, rb, m):
        return _vq._cluster_shell_quads(
            clv.kind, nfv, ra, rb, m, domain.edge_cuts, cv.p_shell, cv.p_core,
        )

    def _acc(qs, sg):
        _accum_face_quads(
            u_num, tv, clv, qs, sg, pde, param,
            nq_hi=32, hardened=hardened, high_accuracy_close=hardened,
        )

    def _on_sh(r0, r1, _sc, so):
        _acc(_shv(r0, r1, "shell"), so)
        return False

    unfv = None if unfs[vi] is None else [(a[:, 0], b[:, 0]) for a, b in unfs[vi]]
    gbv = None if gbs[vi] is None else gbs[vi][:, 0]
    rb, tc = _vc._unwind_dyadic_vertex(
        nc=cv.n_c, p_step=cv.p_step, recon_steps=cv.recon_steps,
        rhs_levels=cv.rhs_schur_levels, n_deep=cv.n_deep, r_base=cv.r_base,
        q_pows=cv.q_pows, a_lap=cv.a_lap, h0=2.0 ** (-n_sub),
        tilde=tilde[slv], tcorr=tcorr[slv], unfv=unfv, gbv=gbv, on_shell=_on_sh,
    )
    assert rb is not None and tc is not None
    if cv.n_deep > 0:
        sb = cv.r_base @ tc
        _acc(_shv(rb, 2 * rb, "shell"), sb[cv.n_c :])
        _acc(_shv(0.0, rb, "core"), sb[: cv.n_c])
    elif cv.pb_vertex_expand is not None:
        lus, pfv, ninv, ninfv, fq1, eqv, qov = cv.pb_vertex_expand
        spb = lu_solve(lus, pfv @ tc)
        _acc(qov, spb[ninv:])
        for fs in range(nfv):
            yf = spb[fs * ninfv : (fs + 1) * ninfv]
            for (ua, ub, va, vb, qo), eq in zip(fq1, eqv, strict=True):
                _acc([(fs, ua, ub, va, vb, qo)], eq @ yf)
    else:
        sb = np.linalg.solve(cv.m_base, tc)
        _acc(_shv(rb, 2 * rb, "shell"), sb[cv.n_c :])
        _acc(_shv(0.0, rb, "core"), sb[: cv.n_c])
    uex = _pr.free_space_green_3d(tgts, domain.exterior_source, pde=pde, param=param)
    cr = float(nf) / float(nc)
    return _vd.RecursiveRCIP3DVertexResult(
        domain.name, pde, float(param), p_shell, n_sub, nc, no, nf, cr, cr * cr,
        n_uniq, max(c.n_doubled for c in comps), nit, loc_t, setup_t, solve_t,
        float(abs(u_num[0] - uex[0]) / abs(uex[0])),
        float(abs(u_num[1] - uex[1]) / abs(uex[1])), ndist,
    )

def solve_hardened_3d_vertex_rcip(
    hdom: _vd.HardenedVertexDomain3D, pde: str = "laplace", param: float = 0.0,
    p_shell: int = 5, p_core: int | None = None, n_sub: int = 20,
    use_doubling: bool = True, reuse_congruent_clusters: bool = True,
    sources: Sequence[dict[str, Any]] | None = None, n_targets_per_band: int = 30,
    target_seed: int = 20261226, rtol: float = 1e-13, *,
    use_two_stage_edge_rcip: bool = True, n_edge_deep: int = 20,
    l_top_nonlaplace: int = 12, l_top_curved: int = 20, adaptive_depth: bool = True,
    p_edge: int | None = None, l_rhs_exact: int = 4,
) -> HardenedVertexSolveResult:
    """Solve a 3D vertex/edge BIE with hardened close eval and multi-source rigor."""
    dom, dt = hdom.domain, _pr._pde_dtype(pde)
    pc_eff = (
        (max(p_shell + 4, 10) if p_shell >= 4 else p_shell)
        if p_core is None else p_core
    )
    two_s = use_two_stage_edge_rcip or hdom.kite_cluster_specs is not None
    pe = (
        int(p_edge) if p_edge is not None
        else (min(12, max(p_shell + 2, 2 * p_shell - 2)) if p_shell >= 4
              else p_shell)
    )
    lrq, t0 = max(0, int(l_rhs_exact)), time.perf_counter()
    tsc, stc = [], []
    if two_s:
        tsc, uwork = _vt._compress_two_stage_clusters(
            hdom, pde=pde, param=param, dtype=dt, p=p_shell, pe=pe, pc=pc_eff,
            n_sub=n_sub, base_edge_depth=min(n_edge_deep, max(n_sub, 4)),
            c_edge=0.5, use_doubling=use_doubling,
            reuse_congruent_clusters=reuse_congruent_clusters,
            l_top_nonlaplace=l_top_nonlaplace, l_top_curved=l_top_curved,
            adaptive_depth=adaptive_depth, l_rhs_req=lrq,
        )
        oqs = [c["outer_quads"] for c in tsc]
        rlocs = [c["r_loc"] for c in tsc]
        rspecs = [_two_stage_rhs_spec(c, pc_eff) for c in tsc]
    else:
        fcuts = hdom.cluster_face_cuts
        stc, uwork, _ = _compress_clusters_cached(
            dom.clusters, p_shell, pc_eff, reuse_congruent_clusters,
            lambda cid, cl, cpc: _vc._compress_cluster_hardened(
                cl, p_shell, cpc, n_sub, dom.edge_cuts,
                None if fcuts is None else fcuts[cid],
                pde, param, use_doubling=use_doubling,
            ),
        )
        oqs, rlocs = [c.outer_quads for c in stc], [c.r_loc for c in stc]
        rspecs = [None] * len(stc)
    loc_t = time.perf_counter() - t0
    offs, apts, kc, blo, bhi, diam = _assemble_outer_k_circ(
        dom, oqs, pde, param, dt, hardened=True,
    )
    tot_set_t = time.perf_counter() - t0
    srcs = _vp.make_five_exterior_sources(hdom) if sources is None else list(sources)
    rtgts, _, blabs = _vp.sample_stratified_interior_targets(
        hdom, n_per_band=n_targets_per_band, seed=target_seed,
    )
    atgts = np.vstack([
        dom.interior_target[None, :], dom.near_vertex_target[None, :], rtgts,
    ])
    ts0 = time.perf_counter()
    tildes, tcorrs, souts, iters, unfs, gbs = _solve_outer_gmres(
        dom, rlocs, offs, apts, kc, [s["coord"] for s in srcs],
        [f"{dom.name}/{s['name']}" for s in srcs], pde, param, dt, rtol, rspecs,
    )
    tot_sol_t, te0 = time.perf_counter() - ts0, time.perf_counter()
    if two_s:
        u_num = _vt._evaluate_two_stage_potentials(
            dom, tsc, offs, blo, bhi, diam, atgts, souts, tildes, tcorrs, unfs, gbs,
            p=p_shell, pe=pe, pc=pc_eff, pde=pde, param=param, dtype=dt,
        )
        nf = sum(int(c["n_fine"]) for c in tsc)
        anp = [int(c["n_per"]) for c in tsc]
        ndbl = max(int(c["n_doubled"]) for c in tsc)
        mout = {
            **hdom.metadata, "two_stage_edge_rcip": True,
            "adaptive_depth": adaptive_depth, "p_edge": pe, "l_rhs_exact": lrq,
        }
    else:
        ns = len(srcs)
        u_num, rlc = np.zeros((ns, len(atgts)), dtype=dt), {}
        for cid, (cl, c) in enumerate(zip(dom.clusters, stc, strict=True)):
            nfn = (c.kind != "smooth") & (
                _vt._bbox_dist(atgts, blo[cid], bhi[cid]) < 0.75 * diam[cid]
            )
            if np.any(~nfn):
                sm = np.column_stack([souts[s][cid] for s in range(ns)])
                _accum_face_quads(
                    u_num, atgts, cl, c.outer_quads, sm, pde, param,
                    hardened=True, high_accuracy_close=True, t_idx=np.where(~nfn)[0],
                )
            if np.any(nfn):
                fi, sl = np.where(nfn)[0], slice(offs[cid], offs[cid] + c.n_per)
                tm = np.column_stack([tildes[s][sl] for s in range(ns)])
                lc = rlc.setdefault(cl.congruence_key, {})
                for qs, sg in _vc._reconstruct_cluster_fine_shells(cl, c, tm, lc):
                    _accum_face_quads(
                        u_num, atgts, cl, qs, sg, pde, param,
                        hardened=True, high_accuracy_close=True, t_idx=fi,
                    )
        nf = sum(c.n_fine_cluster for c in stc)
        anp = [c.n_per for c in stc]
        ndbl, mout = max(c.n_doubled for c in stc), dict(hdom.metadata)
    return _summarize_hardened_result(
        hdom, pde=pde, param=param, p_shell=p_shell, pc=pc_eff, n_sub=n_sub,
        src_list=srcs, all_targets=atgts, band_labels=blabs, u_num=u_num,
        gmres_iters_list=iters, n_fine=nf, n_outer_shell=len(apts),
        n_coarse_smooth=sum(cp.p_coarse**2 for cp in dom.coarse_patches),
        unique_work=uwork, all_n_per=anp, local_setup_time=loc_t,
        total_setup_time=tot_set_t, total_solve_time=tot_sol_t,
        eval_time=time.perf_counter() - te0, n_doubled=ndbl, meta_out=mout,
    )

def _solve_two_stage_vertex_rcip(hdom, **kw):
    return solve_hardened_3d_vertex_rcip(hdom, use_two_stage_edge_rcip=True, **kw)

def compare_unmatched_vs_matched_skewed_vertex(
    geometry: str = "skewed_tetrahedron", pde: str = "laplace",
    param: float = 0.0, p_shell: int = 4, p_core: int | None = None,
    n_sub: int = 18, base_cuts: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0),
    n_targets_per_band: int = 30, target_seed: int = 20261226, *,
    sources: Sequence[dict[str, Any]] | None = None, adaptive_depth: bool = True,
) -> dict[str, Any]:
    """Compare unmatched vs midpoint-strip-width-matched RCIP on a skewed vertex."""
    blds = {
        "skewed_tetrahedron": _vp.make_skewed_tetrahedron_domain,
        "unseen_4face_pyramid": _vp.make_unseen_asymmetric_4face_pyramid_domain,
        "unseen_oblique_prism": _vp.make_unseen_oblique_triangular_prism_domain,
    }
    if geometry not in blds:
        raise ValueError(f"Unsupported skewed vertex geometry: {geometry!r}")
    fn = blds[geometry]
    cmn: dict[str, Any] = {
        "pde": pde, "param": param, "p_shell": p_shell, "p_core": p_core,
        "n_sub": n_sub, "sources": sources,
        "n_targets_per_band": n_targets_per_band, "target_seed": target_seed,
    }
    ru = solve_hardened_3d_vertex_rcip(
        fn(matched=False, base_cuts=base_cuts), use_two_stage_edge_rcip=False, **cmn,
    )
    rm = solve_hardened_3d_vertex_rcip(
        fn(matched=True, base_cuts=base_cuts), use_two_stage_edge_rcip=True,
        adaptive_depth=adaptive_depth, **cmn,
    )
    return {
        "geometry": geometry, "pde": pde, "param": float(param),
        "unmatched": ru, "matched": rm,
        "median_error_reduction": (
            ru.overall_median_err / max(rm.overall_median_err, 1e-30)
        ),
        "max_error_reduction": ru.overall_max_err / max(rm.overall_max_err, 1e-30),
        "near_0_5h_max_error_reduction": (
            ru.near_0_5h_source_max_err / max(rm.near_0_5h_source_max_err, 1e-30)
        ),
    }

def measure_3d_vertex_setup_scaling(
    n_sub_values: Sequence[int] = (4, 8, 16, 24), p_shell: int = 5,
    pde: str = "laplace", param: float = 0.0, use_doubling: bool = False,
) -> list[dict[str, float]]:
    """Measure local recursive 3D cube-vertex setup time vs refinement depth."""
    cl, rows = _vd.make_recursive_cube_domain().clusters[0], []
    for ns in n_sub_values:
        t0 = time.perf_counter()
        c = _vc._compress_cluster_3d(
            cl, p_shell=p_shell, n_sub=int(ns), edge_cuts=(0.0, 0.2, 1.0),
            pde=pde, param=param, use_doubling=use_doubling,
        )
        rows.append({
            "n_sub": float(ns), "n_fine_cluster": float(c.n_fine_cluster),
            "time_s": time.perf_counter() - t0, "n_doubled": float(c.n_doubled),
        })
    return rows

def compute_localized_window_sparsity(
    domain: _vd.RecursiveVertexDomain3D, p_shell: int = 6,
    p_core: int | None = None,
) -> dict[str, float]:
    """Measure exact localized-RCIP and Gaussian-window sparsity on a 3D domain."""
    pc = p_shell if p_core is None else p_core
    pts_a, bnnz, ncd, nsd = [], 0, 0, 0
    for cl in domain.clusters:
        nf = len(cl.faces)
        if cl.kind == "smooth":
            oqs = [(0, 0.0, 1.0, 0.0, 1.0, max(p_shell + 3, 9))]
        elif cl.kind == "edge" and len(domain.edge_cuts) > 2:
            sc = [0.5 * c for c in domain.edge_cuts] + [1.0]
            oqs = [(fi, 0.0, sc[1], 0.0, 1.0, p_shell) for fi in range(nf)] + [
                (fi, sc[ic], sc[ic + 1], 0.0, 1.0, p_shell)
                for fi in range(nf) for ic in range(1, len(sc) - 1)
            ]
        else:
            oqs = (
                _vq._cluster_shell_quads(
                    cl.kind, nf, 0, 0.5, "core", domain.edge_cuts, p_shell, pc,
                )
                + _vq._cluster_shell_quads(
                    cl.kind, nf, 0.5, 1, "shell", domain.edge_cuts, p_shell, pc,
                )
            )
        np_ = 0
        for fi, ua, ub, va, vb, qo in oqs:
            pos = _vq._eval_face_quad_nodes(cl.faces[fi], ua, ub, va, vb, qo)[0]
            pts_a.append(pos)
            np_ += len(pos)
        if cl.kind == "smooth":
            nsd += np_
        else:
            bnnz += np_ * np_
            ncd += np_
    apts = np.vstack(pts_a)
    nt, r2, wnnz = len(apts), (2.0 * domain.window_rho) ** 2, 0
    for i0 in range(0, nt, 512):
        d = apts[i0 : i0 + 512, None, :] - apts[None, :, :]
        wnnz += int(np.sum(np.sum(d * d, axis=-1) <= r2))
    return {
        "n_coarse_dof": float(nt), "n_cluster_dofs": float(ncd),
        "n_smooth_dofs": float(nsd), "n_clusters": float(len(domain.clusters)),
        "n_smooth_patches": float(len(domain.coarse_patches)),
        "rcip_block_nnz_fraction": float(bnnz / max(nt * nt, 1)),
        "window_support_nnz_fraction": float(wnnz / max(nt * nt, 1)),
    }
