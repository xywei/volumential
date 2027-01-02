# SPDX-License-Identifier: MIT
"""Two-stage 2D-wedge residual-corrected 3D vertex/edge compression & close eval."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import pairwise
from typing import Any

import numpy as np

from . import (
    _vertex_compress as _vc,
    _vertex_quad as _vq,
    primitives as _pr,
    vertex_domains as _vd,
    wedge_table as _wt,
)


@dataclass(frozen=True)
class _TSCtx:
    pde: str
    param: float
    dtype: Any
    p: int
    pe: int
    pc: int
    use_doubling: bool = True
    l_top_nonlaplace: int = 12
    l_top_curved: int = 20
    l_rhs_req: int = 4

def _dihedral_angle(n_a, n_b, inward_b) -> float:
    ang = math.acos(float(np.clip(-(n_a @ n_b), -1.0, 1.0)))
    return (2.0 * math.pi - ang) if float(inward_b @ n_a) > 0.0 else ang

def _kite_strip_face(fd, wi: int, r_in: float, r_out: float, h0: float, h1: float):
    plo = fd["v_pt"] + (r_in * fd["r_v"]) * fd[f"t{wi}"]
    phi = fd["v_pt"] + (r_out * fd["r_v"]) * fd[f"t{wi}"]
    mv = fd[f"m{wi}"]
    return _vd._make_flat_bilinear_face(
        plo + h0 * mv, plo + h1 * mv, phi + h0 * mv, phi + h1 * mv,
        fd["n_out"], fd["pid"],
    )

@lru_cache(maxsize=256)
def _get_2d_wedge_defect_cached(theta_q: float, gamma_q: float, p_u: int, n_deep):
    wb = _wt.build_2d_wedge_rcip_block(
        theta_q, gamma=gamma_q, p_u=p_u, n_deep=n_deep,
        include_unwind=True, use_doubling=True,
    )
    ri = np.linalg.inv(wb.r_cb)
    return wb, ri, ri - (np.eye(4 * p_u) + wb.k_2d_coarse)

def _edge_station_indices(side_a: str, side_b: str, p_across: int, p_along=None):
    pal = p_across if p_along is None else p_along
    nq, ar = p_across * pal, np.arange(p_across)
    return [
        np.concatenate([
            (ia := ar * pal + q if side_a == "u0" else q * p_across + ar),
            nq + (ib := ar * pal + q if side_b == "u0" else q * p_across + ar),
            2 * nq + ia, 3 * nq + ib,
        ])
        for q in range(pal)
    ]

def _add_edge_defects(mat, bo, defects, idx_sets, ebs):
    for ei, (dm, iqs) in enumerate(zip(defects, idx_sets, strict=True)):
        for iq in iqs:
            gi = bo + ei * ebs + iq
            mat[np.ix_(gi, gi)] += dm

def _side_quad(fi, side, xi_a, xi_b, eta_a, eta_b, order):
    if side == "u0":
        return (fi, xi_a, xi_b, eta_a, eta_b, order)
    ot = (order[1], order[0]) if isinstance(order, tuple) else order
    return (fi, eta_a, eta_b, xi_a, xi_b, ot)

def _detect_vertex_edges_signed(faces):
    rays, eps = [], 1e-5
    for fi, face in enumerate(faces):
        p0 = face.eval_fn(np.array([0.0]), np.array([0.0]))[0][0]
        for sd, peu, pev, pmu, pmv, pfu, pfv in (
            ("u0", 0.0, eps, 0.0, 0.5, 1.0, 0.5),
            ("v0", eps, 0.0, 0.5, 0.0, 0.5, 1.0),
        ):
            tv = face.eval_fn(np.array([peu]), np.array([pev]))[0][0] - p0
            tv = tv / max(float(np.linalg.norm(tv)), 1e-15)
            pm, nm, _ = face.eval_fn(np.array([pmu]), np.array([pmv]))
            dp = face.eval_fn(np.array([pfu]), np.array([pfv]))[0][0] - pm[0]
            dp = dp - float(dp @ tv) * tv
            w = float(np.linalg.norm(dp))
            rays.append((fi, sd, tv, nm[0], w, dp / max(w, 1e-15)))
    used, epairs, unp = [False] * len(rays), [], []
    for i, (fi, si, ti, ni, wi, _) in enumerate(rays):
        if used[i]:
            continue
        bj, bd = -1, -1.0
        for j in range(i + 1, len(rays)):
            if (
                not used[j] and rays[j][0] != fi
                and (dv := float(ti @ rays[j][2])) > max(0.995, bd)
            ):
                bd, bj = dv, j
        used[i] = True
        if bj >= 0:
            fj, sj, _, nj, wj, inj = rays[bj]
            used[bj] = True
            same_p = (
                float(np.linalg.norm(ni - nj)) < 1e-5 and faces[fi].plane_id >= 0
                and faces[fi].plane_id == faces[fj].plane_id
            )
            if same_p:
                unp.extend([(fi, si), (fj, sj)])
            else:
                epairs.append((fi, si, fj, sj, _dihedral_angle(ni, nj, inj), wi, wj))
        else:
            unp.append((fi, si))
    return epairs, unp

def _eval_face_obj_quads_mat(
    quads_t, quads_s, pde, param, same_group=False, diff_only=False,
):
    return _vq._assemble_quad_group_mat(
        quads_t, quads_s, pde, param, same_group=same_group,
        diff_only=diff_only, hardened=True,
    )

def _build_kite_core_step_ops(core_faces, sub_core_faces, shell_quads, pc):
    nf, pc2 = len(core_faces), pc * pc
    nc, ns = nf * pc2, sum(_vq._quad_n_dof(q[6]) for q in shell_quads)
    ps, pws = np.zeros((nc + ns, nc)), np.zeros((nc, nc + ns))
    tc, wc = _pr.gl_panel(pc, 0.0, 1.0)
    uuc, vvc = np.meshgrid(tc, tc, indexing="ij")
    w2c = (wc[:, None] * wc[None, :]).ravel()
    pwp = [w2c * core_faces[fi].eval_fn(uuc, vvc)[2].ravel() for fi in range(nf)]

    def _inv_bi(face, pts):
        c4 = face.eval_fn(np.array([0, 1, 0, 1.0]), np.array([0, 0, 1, 1.0]))[0]
        c00, e1, e2 = c4[0], c4[1] - c4[0], c4[2] - c4[0]
        tw = c4[3] - c4[1] - c4[2] + c4[0]
        ex = e1 / float(np.linalg.norm(e1))
        ey = e2 - float(e2 @ ex) * ex
        ey = ey / float(np.linalg.norm(ey))
        rel = pts - c00[None, :]
        tx, ty = rel @ ex, rel @ ey
        a1x, a1y = float(e1 @ ex), float(e1 @ ey)
        a2x, a2y = float(e2 @ ex), float(e2 @ ey)
        twx, twy = float(tw @ ex), float(tw @ ey)
        d0 = a1x * a2y - a1y * a2x
        u = np.clip((a2y * tx - a2x * ty) / d0, 0.0, 1.0)
        v = np.clip((-a1y * tx + a1x * ty) / d0, 0.0, 1.0)
        for _ in range(8):
            rx = a1x * u + a2x * v + twx * u * v - tx
            ry = a1y * u + a2y * v + twy * u * v - ty
            j11, j12 = a1x + twx * v, a2x + twx * u
            j21, j22 = a1y + twy * v, a2y + twy * u
            det = j11 * j22 - j12 * j21
            du, dv = -(j22 * rx - j12 * ry) / det, -(-j21 * rx + j11 * ry) / det
            u, v = u + du, v + dv
            if float(np.max(np.abs(du) + np.abs(dv))) < 1e-14:
                break
        return u, v

    def _fill(fi, qt, slr):
        pts, _, wq = _vq._eval_face_quad_nodes(*qt)
        uq, vq = _inv_bi(core_faces[fi], pts)
        pb = (
            _pr._bary_matrix_quiet(tc, uq)[:, :, None]
            * _pr._bary_matrix_quiet(tc, vq)[:, None, :]
        ).reshape(_vq._quad_n_dof(qt[5]), pc2)
        slc = slice(fi * pc2, (fi + 1) * pc2)
        ps[slr, slc], pws[slc, slr] = pb, (pb.T * wq[None, :]) / pwp[fi][:, None]

    for fi in range(nf):
        sl = slice(fi * pc2, (fi + 1) * pc2)
        _fill(fi, (sub_core_faces[fi], 0, 1, 0, 1, pc), sl)
    off = nc
    for q in shell_quads:
        nq = _vq._quad_n_dof(q[6])
        _fill(q[0], q[1:7], slice(off, off + nq))
        off += nq
    for fi in range(nf):
        slc = slice(fi * pc2, (fi + 1) * pc2)
        pws[slc, :] = np.linalg.solve(pws[slc, :] @ ps[:, slc], pws[slc, :])
    return ps, pws

def _scatter_wedge_2p(arr_2p, side_a, side_b, pe, p_al, n_src):
    nq, ar = pe * p_al, np.arange(pe)
    out = np.empty((2 * nq, n_src), dtype=arr_2p.dtype)
    for q in range(p_al):
        ia = ar * p_al + q if side_a == "u0" else q * pe + ar
        ib = ar * p_al + q if side_b == "u0" else q * pe + ar
        bq = arr_2p[:, q * n_src : (q + 1) * n_src]
        out[ia, :], out[nq + ib, :] = bq[:pe, :], bq[pe:, :]
    return out

def _wedge_strip_init(wblk, r_cb_inv, sig_e, side_a, side_b, pe, p):
    iq = _edge_station_indices(side_a, side_b, pe, p)
    tc = r_cb_inv @ np.hstack([sig_e[iq[q], :] for q in range(p)])
    return tc, _pr._build_2side_step_ops(pe)[0], wblk.r_stack, wblk.a_lap

def _unwind_2d_wedge_strip_quads(
    wblk, r_cb_inv, sig_4p2, face_a, side_a, face_b, side_b,
    wa_end, wb_end, eta_a, eta_b, p,
):
    ns, nc2 = sig_4p2.shape[1], 2 * p
    tc, p2, rs, al = _wedge_strip_init(wblk, r_cb_inv, sig_4p2, side_a, side_b, p, p)

    def _pair(s0, s1, sg):
        qs = [
            (f, s0 * w, s1 * w, eta_a, eta_b, p)
            if sd == "u0" else (f, eta_a, eta_b, s0 * w, s1 * w, p)
            for f, sd, w in ((face_a, side_a, wa_end), (face_b, side_b, wb_end))
        ]
        return qs, _scatter_wedge_2p(sg, side_a, side_b, p, p, ns)

    shs, xhi = [], 1.0
    for si in range(len(rs) - 1):
        so, xlo = (rs[len(rs) - 1 - si] @ tc)[nc2:, :], 0.5 * xhi
        shs.append(_pair(xlo, xhi, so))
        tc, xhi = p2 @ tc[:nc2, :] - al @ so, xlo
    sb, xlo = rs[0] @ tc, 0.5 * xhi
    shs.extend([_pair(xlo, xhi, sb[nc2:, :]), _pair(0.0, xlo, sb[:nc2, :])])
    return shs

def _eval_2d_wedge_strip_early_stop(
    targets, wblk, r_cb_inv, sig_e, face_a, side_a, face_b, side_b,
    wa_end, wb_end, va, vb, p, pde, param, p_edge=None,
):
    nt, ns = len(targets), sig_e.shape[1]
    u_out = np.zeros((ns, nt), dtype=sig_e.dtype)
    if nt == 0:
        return u_out
    pe = p if p_edge is None else int(p_edge)
    nc2 = 2 * pe
    tc, p2, rs, al = _wedge_strip_init(wblk, r_cb_inv, sig_e, side_a, side_b, pe, p)
    ou0, ov0 = ((pe, p) if pe != p else p), ((p, pe) if pe != p else p)

    def _evp(ti, s0, s1, sg):
        qs = [
            (f, s0 * w, s1 * w, va, vb, ou0)
            if sd == "u0" else (f, va, vb, s0 * w, s1 * w, ov0)
            for f, sd, w in ((face_a, side_a, wa_end), (face_b, side_b, wb_end))
        ]
        smat = _scatter_wedge_2p(sg, side_a, side_b, pe, p, ns)
        _eval_quad_list_accum(u_out, targets, ti, qs, smat, pde, param, True)

    rem, xhi = np.arange(nt, dtype=int), 1.0
    for si in range(len(rs) - 1):
        full = rs[len(rs) - 1 - si] @ tc
        sc, so, xlo = full[:nc2, :], full[nc2:, :], 0.5 * xhi
        _evp(rem, xlo, xhi, so)
        ptsc, wmax = [], 0.0
        for f, s, we in ((face_a, side_a, wa_end), (face_b, side_b, wb_end)):
            aa = np.array([0.0, xlo * we, 0.0, xlo * we])
            ba = np.array([va, va, vb, vb])
            c4 = f.eval_fn(aa, ba)[0] if s == "u0" else f.eval_fn(ba, aa)[0]
            ptsc.append(c4)
            wmax = max(
                wmax, float(np.linalg.norm(c4[1] - c4[0])),
                float(np.linalg.norm(c4[3] - c4[2])),
            )
        ac = np.vstack(ptsc)
        done = _bbox_dist(targets[rem], np.min(ac, 0), np.max(ac, 0)) >= 1.5 * max(
            wmax, 1e-15,
        )
        if np.any(done):
            _evp(rem[done], 0.0, xlo, sc)
            rem = rem[~done]
            if len(rem) == 0:
                return u_out
        tc, xhi = p2 @ tc[:nc2, :] - al @ so, xlo
    sb, xlo = rs[0] @ tc, 0.5 * xhi
    _evp(rem, xlo, xhi, sb[nc2:, :])
    _evp(rem, 0.0, xlo, sb[:nc2, :])
    return u_out

def _build_kite_core_faces(r_scale, fdatas):
    return [
        _vd._make_flat_bilinear_face(
            f["v_pt"], f["v_pt"] + (r_scale * f["r_v"]) * f["t1"],
            f["v_pt"] + (r_scale * f["r_v"]) * f["t2"],
            f["v_pt"] + r_scale * (f["c_pt"] - f["v_pt"]),
            f["n_out"], f["pid"],
        )
        for f in fdatas
    ]

def _build_kite_shell_quads(
    r_in, r_out, fdatas, edge_pairs_k, p, p_edge=None, p_smooth=None,
):
    pe = p if p_edge is None else int(p_edge)
    psm = p if p_smooth is None else int(p_smooth)
    oe = (pe, p) if pe != p else p
    qe, qs = [], []
    for _, fa, wai, fb, wbi, _, hiu in edge_pairs_k:
        hi = hiu * r_in
        for h0, h1 in ((0.0, 0.5 * hi), (0.5 * hi, hi)):
            for fi, wi in ((fa, wai), (fb, wbi)):
                sf = _kite_strip_face(fdatas[fi], wi, r_in, r_out, h0, h1)
                qe.append((fi, sf, 0, 1, 0, 1, oe))
        for fi, wi in ((fa, wai), (fb, wbi)):
            fd = fdatas[fi]
            plo = fd["v_pt"] + (r_in * fd["r_v"]) * fd[f"t{wi}"]
            phi = fd["v_pt"] + (r_out * fd["r_v"]) * fd[f"t{wi}"]
            clo = fd["v_pt"] + r_in * (fd["c_pt"] - fd["v_pt"])
            chi = fd["v_pt"] + r_out * (fd["c_pt"] - fd["v_pt"])
            hf, ch = r_in * fd["h_k"], hi
            while ch < 0.45 * hf:
                nh = min(0.75 * hf, ch * 2.0)
                sf = _kite_strip_face(fd, wi, r_in, r_out, ch, nh)
                qs.append((fi, sf, 0, 1, 0, 1, psm))
                ch = nh
            f_end = _vd._make_flat_bilinear_face(
                plo + ch * fd[f"m{wi}"], clo, phi + ch * fd[f"m{wi}"], chi,
                fd["n_out"], fd["pid"],
            )
            qs.append((fi, f_end, 0.0, 1.0, 0.0, 1.0, psm))
    return qe + qs

def _build_param_shell_quads(
    r_in, r_out, edge_specs_p, unpaired_p, n_f, p, p_edge=None, p_smooth=None,
):
    pe = p if p_edge is None else int(p_edge)
    psm = p if p_smooth is None else int(p_smooth)
    oe = (pe, p) if pe != p else p
    qe, qs = [], []
    for fa, sa, fb, sb, ca, cb in edge_specs_p:
        qe.extend([
            _side_quad(fa, sa, 0.0, 0.5 * ca * r_in, r_in, r_out, oe),
            _side_quad(fb, sb, 0.0, 0.5 * cb * r_in, r_in, r_out, oe),
            _side_quad(fa, sa, 0.5 * ca * r_in, ca * r_in, r_in, r_out, oe),
            _side_quad(fb, sb, 0.5 * cb * r_in, cb * r_in, r_in, r_out, oe),
        ])
        for fi, sd, cs in ((fa, sa, ca), (fb, sb, cb)):
            cr = cs * r_in
            qs.extend(
                [_side_quad(fi, sd, cr, 2 * cr, r_in, r_out, psm),
                 _side_quad(fi, sd, 2 * cr, r_in, r_in, r_out, psm)]
                if cs < 0.45 else [_side_quad(fi, sd, cr, r_in, r_in, r_out, psm)]
            )
    for fu, su in unpaired_p:
        qs.extend([
            _side_quad(fu, su, 0.0, 0.5 * r_in, r_in, r_out, psm),
            _side_quad(fu, su, 0.5 * r_in, r_in, r_in, r_out, psm),
        ])
    qs.extend((fi, r_in, r_out, r_in, r_out, psm) for fi in range(n_f))
    return qe + qs

def _build_param_core_quads(r_out, n_f, pc):
    return [(fi, 0.0, r_out, 0.0, r_out, pc) for fi in range(n_f)]

def _bridge_unit(c_start: float):
    pts, cur = [c_start], c_start
    while cur < 1.0 - 1e-9:
        nxt = min(1.0, cur * 2.0)
        if 1.0 - nxt < 0.20 * nxt:
            nxt = 1.0
        pts.append(nxt)
        cur = nxt
    return list(pairwise(pts))

def _finalize_two_stage_vertex(
    ctx, kind, is_scale_inv, q_cb_fn, q_o_fn, add_dm,
    p_step, pw_step, counts, extra,
):
    nc, ns, nsm, ned, nnw, nse, nee = counts

    def _gm(qt, qs, p_, par_, same=False, diff=False):
        return _eval_face_obj_quads_mat(
            qt, qs, p_, par_, same_group=same, diff_only=diff,
        )

    rec = _vc._run_dyadic_vertex_recursion(
        is_scale_inv=is_scale_inv, q_cb_fn=q_cb_fn, q_o_fn=q_o_fn, gmat_fn=_gm,
        p_step=p_step, pw_step=pw_step, n_c=nc, n_s=ns, n_sub_eff=nse,
        pde=ctx.pde, param=ctx.param, dtype=ctx.dtype,
        use_doubling=ctx.use_doubling,
        n_outer_scale_inv=(
            0 if ctx.pde == "laplace" else max(2, min(nse - 1, ctx.l_top_nonlaplace))
        ),
        l_top_curved=ctx.l_top_curved, l_rhs_req=ctx.l_rhs_req,
        add_dm=add_dm, store_x1=True,
    )
    work = _vc._work_rec(
        nc, ns, rec["n_schur"], rec["n_stars"], rec["used_red"], 0,
        nw=nnw, pw=ctx.pe, nws=nee - 1,
    )
    nfine = nc + nse * (ned * 2 * (nee + 1) * ctx.pe * ctx.p + nsm)
    return {**rec, "kind": kind, "n_fine": nfine, "work": work, **extra}, work

def _compress_two_stage_clusters(
    hdom, *, pde, param, dtype, p, pe, pc, n_sub, base_edge_depth, c_edge,
    use_doubling, reuse_congruent_clusters, l_top_nonlaplace,
    l_top_curved, adaptive_depth, l_rhs_req,
):
    ctx = _TSCtx(
        pde, param, dtype, p, pe, pc, use_doubling,
        l_top_nonlaplace, l_top_curved, l_rhs_req,
    )
    dom, kspecs = hdom.domain, hdom.kite_cluster_specs
    cache, comps, uwork, seen = {}, [], [], set()
    pc2, ebs = pc * pc, 4 * pe * p

    def _acq(th, gam, ne):
        k = (round(float(th), 10), round(float(gam), 8), pe, ne)
        nw = 0 if k in seen else 1
        seen.add(k)
        return (*_get_2d_wedge_defect_cached(*k), nw)

    for cid, cl in enumerate(dom.clusters):
        if reuse_congruent_clusters and cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
            continue
        ks = None if kspecs is None else kspecs[cid]
        if cl.kind == "smooth":
            cpc = p + 2 if kspecs is not None else max(p + 3, 9)
            oq = [(fi, 0.0, 1.0, 0.0, 1.0, cpc) for fi in range(len(cl.faces))]
            nps = sum(q[5] * q[5] for q in oq)
            work = _vc._work_rec(nps, 0)
            comp = {
                "kind": "smooth", "r_loc": np.eye(nps, dtype=dtype),
                "n_per": nps, "n_fine": nps, "n_doubled": 0,
                "outer_quads": oq, "work": work,
            }
        elif (ks is not None and ks["kind"] == "kite_edge") or cl.kind == "edge":
            if ks is not None and ks["kind"] == "kite_edge":
                w0, w1 = float(ks["w0"]), float(ks["w1"])
                dih = _dihedral_angle(ks["n0"], ks["n1"], ks["m1"])
                wi = c_edge * min(w0, w1)
                c0, c1 = wi / w0, wi / w1
                pal, ve = (min(pc, p + 3) if p >= 4 else p), np.array([0.0, 1.0])
                sm0, sm1 = _bridge_unit(c0), _bridge_unit(c1)
            else:
                f0, f1 = cl.faces[0], cl.faces[1]
                p00, n0, _ = f0.eval_fn(np.array([0.0]), np.array([0.5]))
                te = f0.eval_fn(np.array([0.0]), np.array([0.5 + 1e-5]))[0][0]
                te = (te - p00[0]) / max(float(np.linalg.norm(te - p00[0])), 1e-15)
                p10, n1, _ = f1.eval_fn(np.array([0.0]), np.array([0.5]))
                d1 = f1.eval_fn(np.array([1.0]), np.array([0.5]))[0][0] - p10[0]
                d1 = d1 - float(d1 @ te) * te
                d1u = d1 / max(float(np.linalg.norm(d1)), 1e-15)
                dih, c0, c1, pal = _dihedral_angle(n0[0], n1[0], d1u), 0.25, 0.25, p
                el = float(np.linalg.norm(
                    f0.eval_fn(np.array([0.0]), np.array([1.0]))[0][0]
                    - f0.eval_fn(np.array([0.0]), np.array([0.0]))[0][0],
                ))
                nseg = max(2, math.ceil(el / max(0.90 * hdom.h_patch, 1e-12)))
                ve = np.linspace(0.0, 1.0, nseg + 1)
                sm0 = sm1 = [(0.25, 0.5), (0.5, 1.0)]
            nee = (
                _vc.compute_adaptive_vertex_depth(dih, n_sub, base_edge_depth)[1]
                if adaptive_depth else base_edge_depth
            )
            wb, rci, dme, nnw = _acq(dih, 1.0, nee)
            oe = (pe, pal) if pe != pal else pe
            oqi, sco, scod, dcur = [], [], [], 0
            for v0, v1 in pairwise(ve):
                sco.append(len(oqi))
                scod.append(dcur)
                oqi.extend([
                    (0, 0.0, 0.5 * c0, v0, v1, oe), (1, 0.0, 0.5 * c1, v0, v1, oe),
                    (0, 0.5 * c0, c0, v0, v1, oe), (1, 0.5 * c1, c1, v0, v1, oe),
                ])
                oqi.extend((0, a, b, v0, v1, pal) for a, b in sm0)
                oqi.extend((1, a, b, v0, v1, pal) for a, b in sm1)
                dcur += 4 * pe * pal + (len(sm0) + len(sm1)) * pal * pal
            oqf = [(cl.faces[q[0]], *q[1:6]) for q in oqi]
            ml = np.eye(dcur, dtype=dtype) - 2.0 * _eval_face_obj_quads_mat(
                oqf, oqf, pde, param, same_group=True,
            )
            iu0 = _edge_station_indices("u0", "u0", pe, pal)
            for doff in scod:
                _add_edge_defects(ml, doff, [dme], [iu0], 0)
            work = _vc._work_rec(0, dcur, 0, 0, 0, 0, nw=nnw, pw=pe, nws=nee - 1)
            nf_e = len(sco) * (
                2 * (nee + 1) * pe * pal + (len(sm0) + len(sm1)) * pal * pal
            )
            comp = {
                "kind": "edge_2d", "r_loc": np.linalg.inv(ml), "n_per": dcur,
                "n_fine": nf_e, "n_doubled": 0, "outer_quads": oqi, "wblk": wb,
                "r_cb_inv": rci, "c0": c0, "c1": c1, "p_along": pal, "v_edges": ve,
                "seg_comp_offs": sco, "seg_comp_dof_offs": scod, "work": work,
            }
        elif ks is not None and ks["kind"] == "kite_vertex":
            fds = ks["fdatas"]
            em: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for fi, fd in enumerate(fds):
                em.setdefault(fd["e1"], []).append((fi, 1))
                em.setdefault(fd["e2"], []).append((fi, 2))
            epk = [
                (
                    ek, fa, wa, fb, wb,
                    _dihedral_angle(
                        fds[fa]["n_out"], fds[fb]["n_out"], fds[fb][f"m{wb}"],
                    ),
                    c_edge * min(fds[fa]["h_k"], fds[fb]["h_k"]),
                )
                for ek, ((fa, wa), (fb, wb)) in sorted(em.items())
            ]
            nse, nee = (
                _vc.compute_adaptive_vertex_depth(
                    min(ep[5] for ep in epk), n_sub, base_edge_depth,
                )
                if adaptive_depth else (n_sub, base_edge_depth)
            )
            acq = [_acq(ep[5], 1.0, nee) for ep in epk]
            mkc = partial(_build_kite_core_faces, fdatas=fds)
            mks = partial(
                _build_kite_shell_quads, fdatas=fds, edge_pairs_k=epk,
                p=p, p_edge=pe, p_smooth=pc,
            )
            ch, sh = mkc(0.5), mks(0.5, 1.0)
            pst, pwst = _build_kite_core_step_ops(mkc(1.0), ch, sh, pc)
            iu0 = _edge_station_indices("u0", "u0", pe, p)
            dm_k, iq_k = tuple(a[2] for a in acq), tuple(iu0 for _ in acq)
            oq_k = [(f, 0, 1, 0, 1, pc) for f in ch] + [q[1:7] for q in sh]
            comp, work = _finalize_two_stage_vertex(
                ctx, "kite_vertex", True,
                lambda r, _c=mkc, _s=mks: (
                    [(f, 0, 1, 0, 1, pc) for f in _c(r)]
                    + [q[1:7] for q in _s(r, 2 * r)]
                ),
                lambda ra, rb, _s=mks: [q[1:7] for q in _s(ra, rb)],
                lambda m, b, _d=dm_k, _i=iq_k: _add_edge_defects(m, b, _d, _i, ebs),
                pst, pwst,
                (
                    len(fds) * pc2, sum(_vq._quad_n_dof(q[6]) for q in sh),
                    sum(_vq._quad_n_dof(q[6]) for q in sh[4 * len(epk) :]),
                    len(epk), sum(a[3] for a in acq), nse, nee,
                ),
                {
                    "outer_quads": oq_k, "core_fn": mkc, "shell_fn": mks,
                    "fdatas": fds, "edge_pairs": epk,
                    "wblks": [a[0] for a in acq], "rinvs": [a[1] for a in acq],
                },
            )
        else:
            ep, unp = _detect_vertex_edges_signed(cl.faces)
            nf, ncp = len(cl.faces), len(cl.faces) * pc2
            min_d = min(e[4] for e in ep) if ep else 0.5 * math.pi
            nse, nee = (
                _vc.compute_adaptive_vertex_depth(min_d, n_sub, base_edge_depth)
                if adaptive_depth else (n_sub, base_edge_depth)
            )
            cep = c_edge if cl.scale_invariant else 0.25
            acq = [
                _acq(dih, w2 / max(w1, 1e-15), nee)
                for _, _, _, _, dih, w1, w2 in ep
            ]
            esp = [(fa, sa, fb, sb, cep, cep) for fa, sa, fb, sb, *_ in ep]
            shp = partial(
                _build_param_shell_quads, edge_specs_p=esp, unpaired_p=unp,
                n_f=nf, p=p, p_edge=pe, p_smooth=min(pc, p + 2),
            )
            crp = partial(_build_param_core_quads, n_f=nf, pc=pc)
            qo0 = shp(0.5, 1.0)
            nsp = sum(_vq._quad_n_dof(q[5]) for q in qo0)
            tc, wc = _pr.gl_panel(pc, 0.0, 1.0)
            plo, pwlo = _pr._bary_pw_1d(tc, wc, pc, 0.0, 0.5)
            pst, pwst = np.zeros((ncp + nsp, ncp)), np.zeros((ncp, ncp + nsp))
            for fi in range(nf):
                sl = slice(fi * pc2, (fi + 1) * pc2)
                pst[sl, sl], pwst[sl, sl] = np.kron(plo, plo), np.kron(pwlo, pwlo)
            op = ncp
            for fi, ua, ub, va, vb, qos in qo0:
                ou, ov = _vq._quad_orders(qos)
                nqs = ou * ov
                pu, pwu = _pr._bary_pw_1d(tc, wc, ou, ua, ub)
                pv, pwv = _pr._bary_pw_1d(tc, wc, ov, va, vb)
                sc, sb = slice(fi * pc2, (fi + 1) * pc2), slice(op, op + nqs)
                pst[sb, sc], pwst[sc, sb] = np.kron(pu, pv), np.kron(pwu, pwv)
                op += nqs
            dm_p = tuple(a[2] for a in acq)
            iq_p = tuple(
                _edge_station_indices(sa, sb, pe, p) for _, sa, _, sb, _, _ in esp
            )

            def _tf(qs, _f=cl.faces):
                return [(_f[q[0]], *q[1:6]) for q in qs]

            nsm_p = sum(_vq._quad_n_dof(q[5]) for q in qo0[4 * len(esp) :])
            comp, work = _finalize_two_stage_vertex(
                ctx, "vertex_2d", cl.scale_invariant,
                lambda r, _c=crp, _s=shp, _t=_tf: _t(_c(r) + _s(r, 2 * r)),
                lambda ra, rb, _s=shp, _t=_tf: _t(_s(ra, rb)),
                lambda m, b, _d=dm_p, _i=iq_p: _add_edge_defects(m, b, _d, _i, ebs),
                pst, pwst,
                (ncp, nsp, nsm_p, len(esp), sum(a[3] for a in acq), nse, nee),
                {
                    "outer_quads": crp(0.5) + qo0, "core_fn": crp, "shell_fn": shp,
                    "edge_specs": esp, "wblks": [a[0] for a in acq],
                    "rinvs": [a[1] for a in acq],
                },
            )
        comps.append(comp)
        uwork.append(work)
        if reuse_congruent_clusters:
            cache[cl.congruence_key] = comp
    return comps, uwork

def _resolve_face(cl_ref, f_ref):
    return cl_ref.faces[f_ref] if isinstance(f_ref, int) else f_ref

def _bbox_dist(pts, lo, hi):
    return np.linalg.norm(
        np.maximum(np.maximum(lo[None, :] - pts, pts - hi[None, :]), 0.0), axis=-1,
    )

def _quads_bbox_close(pts, quads, factor: float):
    ep = np.vstack([
        f.eval_fn(np.array([ua, ub, ua, ub]), np.array([v0, v0, v1, v1]))[0]
        for f, ua, ub, v0, v1, _ in quads
    ])
    lo, hi = np.min(ep, axis=0), np.max(ep, axis=0)
    return _bbox_dist(pts, lo, hi) < factor * max(
        float(np.linalg.norm(hi - lo)), 1e-15,
    )

def _eval_quad_list_accum(u_num, targets, t_idx, quads, sig_mat, pde, param, hi):
    pts, off = targets[t_idx], 0
    for fo, ua, ub, va, vb, qo in quads:
        nq = _vq._quad_n_dof(qo)
        blk = _vq.eval_face_quad_block_hardened(
            pts, fo, ua, ub, va, vb, qo, pde, param, high_accuracy_close=hi,
        )
        u_num[:, t_idx] += (blk @ sig_mat[off : off + nq, :]).T
        off += nq

def _eval_edge_strip(ctx, u_num, targets, t_idx, q_ec, sig_e, wblk, r_cb_inv, geom):
    ecl = _quads_bbox_close(targets[t_idx], q_ec, 1.2)
    if np.any(~ecl):
        _eval_quad_list_accum(
            u_num, targets, t_idx[~ecl], q_ec, sig_e, ctx.pde, ctx.param, True,
        )
    if np.any(ecl):
        eg = t_idx[ecl]
        fa, sa, fb, sb, wa, wb, va, vb, p = geom
        u_num[:, eg] += _eval_2d_wedge_strip_early_stop(
            targets[eg], wblk, r_cb_inv, sig_e, fa, sa, fb, sb, wa, wb,
            va, vb, p, ctx.pde, ctx.param, p_edge=ctx.pe,
        )

def _core_quads_for_comp(cl, comp, rad, pc):
    if comp["kind"] == "kite_vertex":
        return [(f, 0.0, 1.0, 0.0, 1.0, pc) for f in comp["core_fn"](rad)]
    return [(_resolve_face(cl, q[0]), *q[1:6]) for q in comp["core_fn"](rad)]

def _eval_two_stage_shell_and_retire(
    ctx, u_num, all_targets, cl, comp, rem_idx, r_in_s, r_out_s, sig_c, sig_o,
):
    is_k, ebs = comp["kind"] == "kite_vertex", 4 * ctx.pe * ctx.p
    qr = comp["shell_fn"](r_in_s, r_out_s)
    qsh = (
        [q[1:7] for q in qr] if is_k
        else [(_resolve_face(cl, q[0]), *q[1:6]) for q in qr]
    )
    nec = len(comp["edge_pairs"] if is_k else comp["edge_specs"])
    _eval_quad_list_accum(
        u_num, all_targets, rem_idx, qsh[4 * nec :], sig_o[nec * ebs :, :],
        ctx.pde, ctx.param, True,
    )
    for ei in range(nec):
        if is_k:
            _, fa, wa, fb, wb, _, hiu = comp["edge_pairs"][ei]
            hi = hiu * r_in_s
            fa_s = _kite_strip_face(comp["fdatas"][fa], wa, r_in_s, r_out_s, 0.0, hi)
            fb_s = _kite_strip_face(comp["fdatas"][fb], wb, r_in_s, r_out_s, 0.0, hi)
            geom = (fa_s, "u0", fb_s, "u0", 1.0, 1.0, 0.0, 1.0, ctx.p)
        else:
            fa, sa, fb, sb, ca, cb = comp["edge_specs"][ei]
            geom = (
                cl.faces[fa], sa, cl.faces[fb], sb,
                ca * r_in_s, cb * r_in_s, r_in_s, r_out_s, ctx.p,
            )
        _eval_edge_strip(
            ctx, u_num, all_targets, rem_idx, qsh[ei * 4 : (ei + 1) * 4],
            sig_o[ei * ebs : (ei + 1) * ebs, :], comp["wblks"][ei],
            comp["rinvs"][ei], geom,
        )
    if sig_c is None:
        return rem_idx
    cq = _core_quads_for_comp(cl, comp, r_in_s, ctx.pc)
    done = ~_quads_bbox_close(all_targets[rem_idx], cq, 1.5)
    if np.any(done):
        _eval_quad_list_accum(
            u_num, all_targets, rem_idx[done], cq, sig_c, ctx.pde, ctx.param, False,
        )
        return rem_idx[~done]
    return rem_idx

def _evaluate_two_stage_potentials(
    domain, comps, offsets, cluster_bbox_lo, cluster_bbox_hi, cluster_diam,
    all_targets, sig_outers, tildes, tilde_corrs, vertex_unforced_stacks,
    vertex_g_bases, *, p, pe, pc, pde, param, dtype,
):
    ctx = _TSCtx(pde, param, dtype, p, pe, pc)
    ns, nt = len(sig_outers), len(all_targets)
    u_num, rlc = np.zeros((ns, nt), dtype=dtype), {}
    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        slc = slice(offsets[cid], offsets[cid] + int(comp["n_per"]))
        smat = np.column_stack([sig_outers[s][cid] for s in range(ns)])
        of = [(_resolve_face(cl, q[0]), *q[1:6]) for q in comp["outer_quads"]]
        if comp["kind"] == "smooth":
            _eval_quad_list_accum(
                u_num, all_targets, np.arange(nt), of, smat, pde, param, True,
            )
            continue
        nf = _bbox_dist(
            all_targets, cluster_bbox_lo[cid], cluster_bbox_hi[cid],
        ) < 0.75 * cluster_diam[cid]
        if np.any(~nf):
            _eval_quad_list_accum(
                u_num, all_targets, np.where(~nf)[0], of, smat, pde, param, True,
            )
        if not np.any(nf):
            continue
        fidx = np.where(nf)[0]
        if comp["kind"] == "edge_2d":
            cset = {i for qo in comp["seg_comp_offs"] for i in range(qo, qo + 4)}
            os_ = 0
            for qi, qt in enumerate(of):
                nq = _vq._quad_n_dof(qt[5])
                if qi not in cset:
                    _eval_quad_list_accum(
                        u_num, all_targets, fidx, [qt], smat[os_ : os_ + nq, :],
                        pde, param, True,
                    )
                os_ += nq
            pal = int(comp.get("p_along", p))
            nqe = pe * pal
            for si, (vs0, vs1) in enumerate(pairwise(comp["v_edges"])):
                qo, do = comp["seg_comp_offs"][si], comp["seg_comp_dof_offs"][si]
                geom = (
                    cl.faces[0], "u0", cl.faces[1], "u0", float(comp["c0"]),
                    float(comp["c1"]), float(vs0), float(vs1), pal,
                )
                _eval_edge_strip(
                    ctx, u_num, all_targets, fidx, of[qo : qo + 4],
                    smat[do : do + 4 * nqe, :], comp["wblk"], comp["r_cb_inv"], geom,
                )
            continue
        ncv, rem = int(comp["n_c"]), fidx.copy()

        def _on_sh(r0, r1, sc, so, _c=cl, _co=comp):
            nonlocal rem
            rem = _eval_two_stage_shell_and_retire(
                ctx, u_num, all_targets, _c, _co, rem, r0, r1, sc, so,
            )
            return len(rem) == 0

        rbr, tc = _vc._unwind_dyadic_vertex(
            nc=ncv, p_step=comp["p_step"], recon_steps=comp["recon_steps"],
            rhs_levels=comp.get("rhs_schur_levels", []), n_deep=int(comp["n_deep"]),
            r_base=comp["r_base"], q_pows=comp["q_pows"], a_lap=comp["a_lap"],
            h0=float(comp["h0"]),
            tilde=np.column_stack([tildes[s][slc] for s in range(ns)]),
            tcorr=np.column_stack([tilde_corrs[s][slc] for s in range(ns)]),
            unfv=vertex_unforced_stacks[cid], gbv=vertex_g_bases[cid],
            on_shell=_on_sh, r_cache=rlc.setdefault(cl.congruence_key, {}),
            has_x1=True,
        )
        if rbr is not None and tc is not None and len(rem) > 0:
            sb = comp["r_base"] @ tc
            _eval_two_stage_shell_and_retire(
                ctx, u_num, all_targets, cl, comp, rem, rbr, 2 * rbr,
                None, sb[ncv:, :],
            )
            _eval_quad_list_accum(
                u_num, all_targets, rem, _core_quads_for_comp(cl, comp, rbr, pc),
                sb[:ncv, :], pde, param, True,
            )
    return u_num
