# SPDX-License-Identifier: MIT
"""Unified level-by-level 3D vertex/edge RCIP compression and reconstruction."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from . import _vertex_quad as _vq, primitives as _pr, redheffer as _rh


def _work_rec(nc, ns, nsc=0, nst=0, ured=0, nso=0, *, nw=None, pw=None, nws=None):
    d = {
        "n_c": nc, "n_s": ns, "n_schur_steps": nsc,
        "n_redheffer_stars": nst, "used_redheffer": ured, "n_seam_outer": nso,
    }
    if nw is not None:
        d.update({"n_2d_wedges": nw, "n_2d_wedge_p": pw, "n_2d_wedge_steps": nws})
    return d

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

def compute_adaptive_vertex_depth(
    min_dihedral_rad: float, base_n_sub: int = 22,
    base_n_edge: int = 20, max_extra_levels: int = 12,
) -> tuple[int, int]:
    """Choose adaptive vertex and across-edge dyadic depth from sharpest dihedral."""
    if not (0.0 < min_dihedral_rad < 2.0 * math.pi):
        raise ValueError(
            f"min_dihedral_rad must lie in (0, 2*pi), got {min_dihedral_rad}",
        )
    if base_n_sub < 2 or base_n_edge < 2:
        raise ValueError("base_n_sub and base_n_edge must be >= 2")
    th = min(min_dihedral_rad, 2.0 * math.pi - min_dihedral_rad, 0.5 * math.pi)
    extra = min(
        max_extra_levels,
        max(0, math.ceil(2 * math.log2(1.0 / max(math.sin(th), 0.12)))),
    )
    return int(base_n_sub + extra), int(base_n_edge + extra)

def _build_rhs_schur_levels(
    r_base_m, q_pows_m, a_lap_m, b_lap_m, d_lap_m,
    recon_full_m, n_deep_m, n_sub_m, l_rhs_req,
):
    l_use = (
        min(l_rhs_req, len(recon_full_m) + n_deep_m)
        if (l_rhs_req > 0 and n_sub_m >= 3) else 0
    )
    if l_use <= 0:
        return [], None, 1.0
    lvls, r_out, n_rec = [], None, len(recon_full_m)
    for k in range(l_use):
        if k < n_rec:
            rik, rk, ak, bk, dk, r0, r1 = recon_full_m[n_rec - 1 - k]
        else:
            mr = n_deep_m - (k - n_rec)
            rk = _rh.redheffer_apply_level(mr, r_base_m, q_pows_m)
            rik = _rh.redheffer_apply_level(mr - 1, r_base_m, q_pows_m)
            ak, bk, dk = a_lap_m, b_lap_m, d_lap_m
            r0, r1 = 2.0 ** (-k - 1), 2.0 ** (-k)
        ria = rik @ ak
        lvls.append((rk, ria, bk, ak, lu_factor(dk - bk @ ria), r0, r1))
        r_out = rik
    return lvls, r_out, float(2.0 ** (-l_use))

def _run_dyadic_vertex_recursion(
    *, is_scale_inv, q_cb_fn, q_o_fn, gmat_fn, p_step, pw_step,
    n_c, n_s, n_sub_eff, pde, param, dtype, use_doubling,
    n_outer_scale_inv, l_top_curved, l_rhs_req, add_dm=None, store_x1=False,
):
    n_per, h0 = n_c + n_s, 2.0 ** (-n_sub_eff)
    rsteps, rfull, qpows = [], [], []
    a_lap = b_lap = d_lap = None
    n_stars = used_red = n_schur = n_doubled = 0

    def _lap_b(rr):
        qcb, qo = q_cb_fn(rr), q_o_fn(2.0 * rr, 4.0 * rr)
        dl = np.eye(n_s, dtype=dtype) - 2 * gmat_fn(qo, qo, "laplace", 0, same=True)
        mb = (
            np.eye(n_per, dtype=dtype)
            - 2 * gmat_fn(qcb, qcb, "laplace", 0, same=True)
        )
        if add_dm is not None:
            add_dm(dl, 0)
            add_dm(mb, n_c)
        al = (-2 * gmat_fn(qcb, qo, "laplace", 0.0)).astype(dtype)
        bl = (-2 * gmat_fn(qo, qcb, "laplace", 0.0)).astype(dtype)
        return mb, al, bl, dl

    def _step(rc, ak, bk, dk, rs):
        nonlocal n_schur
        rn, x2 = _rh.schur_rcip_step(rc, ak, bk, dk, p_step, pw_step)
        n_schur += 1
        r0, r1 = 2.0 * rs, 4.0 * rs
        rsteps.append(
            (rn[:n_c].copy(), x2, ak, r0, r1) if store_x1 else (x2, ak, r0, r1),
        )
        rfull.append((rc.copy(), rn.copy(), ak, bk, dk, r0, r1))
        return rn

    n_out = (
        n_outer_scale_inv if is_scale_inv else (
            min(n_sub_eff - 1, l_top_curved)
            if l_top_curved is not None else n_sub_eff - 1
        )
    )
    n_deep = (n_sub_eff - 1) - n_out
    can_dbl = (
        n_deep >= 4 and use_doubling and (is_scale_inv or l_top_curved is not None)
    )
    if is_scale_inv or can_dbl:
        m_base, a_lap, b_lap, d_lap = _lap_b(0.25 if is_scale_inv else h0)
        if is_scale_inv and pde != "laplace" and n_deep == 0:
            qcbh = q_cb_fn(h0)
            m_base = m_base - 2 * gmat_fn(
                qcbh, qcbh, pde, param, same=True, diff=True,
            )
        r_base = np.linalg.inv(m_base)
        if can_dbl:
            step = _rh.build_rcip_redheffer_step(
                a_lap, b_lap, d_lap, p_step, pw_step,
            )
            qpows, qacc, n_stars = _rh.redheffer_power_table(step, n_deep)
            r_cur, used_red, n_doubled = _rh.redheffer_apply(qacc, r_base), 1, n_deep
            rad = h0 * (2.0**n_deep)
        else:
            r_cur, rad = r_base.copy(), h0
            for _ in range(n_deep):
                r_cur, rad = _step(r_cur, a_lap, b_lap, d_lap, rad), 2.0 * rad
            n_deep = 0
    else:
        n_deep, n_out, q0 = 0, n_sub_eff - 1, q_cb_fn(h0)
        m_base = (
            np.eye(n_per, dtype=dtype) - 2 * gmat_fn(q0, q0, pde, param, same=True)
        )
        if add_dm is not None:
            add_dm(m_base, n_c)
        r_base = np.linalg.inv(m_base)
        r_cur, rad = r_base.copy(), h0
    for _ in range(n_out):
        qcb, qo = q_cb_fn(rad), q_o_fn(2.0 * rad, 4.0 * rad)
        if is_scale_inv:
            ak = a_lap - 2 * gmat_fn(qcb, qo, pde, param, diff=True)
            bk = b_lap - 2 * gmat_fn(qo, qcb, pde, param, diff=True)
            dk = d_lap - 2 * gmat_fn(qo, qo, pde, param, same=True, diff=True)
        else:
            ak = -2 * gmat_fn(qcb, qo, pde, param)
            bk = -2 * gmat_fn(qo, qcb, pde, param)
            dk = (
                np.eye(n_s, dtype=dtype) - 2 * gmat_fn(qo, qo, pde, param, same=True)
            )
            if add_dm is not None:
                add_dm(dk, 0)
        r_cur, rad = _step(r_cur, ak, bk, dk, rad), 2.0 * rad
    nde = n_deep if n_doubled > 0 else 0
    rlvls, rrb, rrr = _build_rhs_schur_levels(
        r_base, qpows, a_lap, b_lap, d_lap, rfull, nde, n_sub_eff, l_rhs_req,
    )
    return {
        "r_loc": r_cur, "m_base": m_base, "r_base": r_base, "p_step": p_step,
        "pw_step": pw_step, "a_lap": a_lap, "q_pows": qpows, "recon_steps": rsteps,
        "rhs_schur_levels": rlvls, "r_rhs_base": rrb, "r_rhs_rad": rrr,
        "n_deep": nde, "n_outer": n_out if n_doubled > 0 else (n_sub_eff - 1),
        "h0": h0, "n_c": n_c, "n_s": n_s, "n_per": n_per, "n_doubled": n_doubled,
        "n_schur": n_schur, "n_stars": n_stars, "used_red": used_red,
    }

def _unwind_dyadic_vertex(
    *, nc, p_step, recon_steps, rhs_levels, n_deep, r_base, q_pows, a_lap, h0,
    tilde, tcorr, unfv, gbv, on_shell, r_cache=None, has_x1=False,
):
    lrv, nrv = (len(rhs_levels) if unfv is not None else 0), len(recon_steps)
    if lrv > 0 and unfv is not None:
        tex = tcorr.copy()
        for kr in range(lrv):
            rk, _, _, ak, _, r0, r1 = rhs_levels[kr]
            sc0, so0 = unfv[kr]
            sex = rk @ tex
            sos = so0 + sex[nc:]
            if on_shell(r0, r1, sc0 + sex[:nc], sos):
                return None, None
            tex = p_step @ tex[:nc] - ak @ sos
        tc = gbv + tex
    else:
        tc = tilde.copy()
    if lrv < nrv:
        for stp in reversed(recon_steps[: nrv - lrv]):
            x1, x2, ak, r0, r1 = stp if has_x1 else (None, *stp)
            sos, sc = x2 @ tc, (None if x1 is None else (x1 @ tc))
            if on_shell(r0, r1, sc, sos):
                return None, None
            tc = p_step @ tc[:nc] - ak @ sos
    if n_deep > 0:
        drem = max(0, n_deep - max(0, lrv - nrv))
        lc = {} if r_cache is None else r_cache
        rad = 0.25 * (2.0 ** (-max(nrv, lrv)))
        for si in range(drem):
            mr = drem - si
            if (rm := lc.get(mr)) is None:
                rm = lc[mr] = _rh.redheffer_apply_level(mr, r_base, q_pows)
            sf = rm @ tc
            if on_shell(2 * rad, 4 * rad, sf[:nc], sf[nc:]):
                return None, None
            tc, rad = p_step @ tc[:nc] - a_lap @ sf[nc:], 0.5 * rad
        return 2.0 * rad, tc
    return h0, tc

@dataclass(frozen=True)
class _Cluster3DCompression:
    r_loc: np.ndarray
    m_base: np.ndarray
    r_base: np.ndarray
    p_step: np.ndarray
    p_shell: int
    p_core: int
    n_c: int
    n_s: int
    n_per: int
    n_fine_cluster: int
    n_doubled: int
    outer_quads: list[tuple[int, float, float, float, float, int]]
    recon_steps: list[tuple[np.ndarray, np.ndarray, float, float]] = field(
        default_factory=list,
    )
    q_pows: list[_rh.RedhefferScattering] = field(default_factory=list)
    a_lap: np.ndarray | None = None
    n_deep: int = 0
    n_outer: int = 0
    pw_step: np.ndarray | None = None
    rhs_schur_levels: tuple[tuple[Any, ...], ...] = ()
    r_rhs_base: np.ndarray | None = None
    r_rhs_rad: float = 1.0
    pb_tip_h0: float = 0.0
    pb_vertex_expand: tuple[Any, ...] | None = None
    kind: str = "vertex"
    face_cuts: tuple[Any, ...] = ()
    face_r_scales: tuple[float, ...] | None = None
    h0_base: float = 1.0
    edge_outer_quads_only: list[tuple[int, float, float, float, float, int]] = field(
        default_factory=list,
    )
    edge_a_ext: np.ndarray | None = None
    edge_x2_ext: np.ndarray | None = None
    work_record: dict[str, int] = field(default_factory=dict)

def _build_3d_vertex_power_band_base(
    cluster, p_shell, p_core, edge_cuts, r_tip, pde, param, *,
    power_band=(0.25, 25.0), power_tol=1e-6,
):
    from volumential.fmm.corner_power_band import build_power_band_basis

    dt, nf = _pr._pde_dtype(pde), len(cluster.faces)
    pb = build_power_band_basis(
        band=power_band, tol=power_tol, kind="dirichlet", n_coarse=p_core,
        include_constant=True, n_fine_per_panel=max(p_shell, 4), n_fine_levels=14,
    )
    nr = pb.num_nodes
    nfl = max(14, 2 + math.ceil(-math.log2(float(pb.nodes.min()))))
    pang, apan = max(2, min(p_shell, 4)), list(pairwise(edge_cuts))
    epans = [a + (b - a) * _pr.gl_panel(pang, 0.0, 1.0)[0] for a, b in apan]
    enodes = np.concatenate(epans)
    neta = len(enodes)
    ninf, nin = 2 * neta * nr, nf * 2 * neta * nr
    rrc = np.broadcast_to(pb.nodes[None], (neta, nr))
    eec = np.broadcast_to(enodes[:, None], (neta, nr))
    ucf = np.stack([r_tip * rrc, r_tip * rrc * eec], 0).ravel()
    vcf = np.stack([r_tip * rrc * eec, r_tip * rrc], 0).ravel()
    tgts = np.vstack([f.eval_fn(ucf, vcf)[0] for f in cluster.faces])
    hmin = r_tip * (2.0 ** (-nfl))
    fq1, rc = [(0.0, hmin, 0.0, hmin, p_shell)], hmin
    for _ in range(nfl):
        rn = 2.0 * rc
        for a, b in apan:
            fq1.extend([
                (rc * a, rc * b, rc, rn, p_shell),
                (rc, rn, rc * a, rc * b, p_shell),
            ])
        fq1.append((rc, rn, rc, rn, p_shell))
        rc = rn
    ugl, wgl = _pr.gl_panel(p_shell, 0.0, 1.0)
    nqf, nq1 = p_shell * p_shell, len(fq1)
    qbox = np.array([q[:4] for q in fq1], float)
    u_all = qbox[:, 0:1] + (qbox[:, 1:2] - qbox[:, 0:1]) * ugl[None]
    v_all = qbox[:, 2:3] + (qbox[:, 3:4] - qbox[:, 2:3]) * ugl[None]
    uf = np.broadcast_to(u_all[:, :, None], (nq1, p_shell, p_shell)).reshape(
        nq1, nqf,
    )
    vf = np.broadcast_to(v_all[:, None, :], (nq1, p_shell, p_shell)).reshape(
        nq1, nqf,
    )
    um = np.maximum(uf, vf)
    rfa = np.maximum(um / r_tip, 1e-30)
    efa, seca = np.minimum(uf, vf) / np.maximum(um, 1e-30), uf < vf
    rfu, rfi = np.unique(rfa.ravel(), return_inverse=True)
    erad = pb.interpolation_matrix(rfu)[rfi].reshape(nq1, nqf, nr)
    efl = efa.ravel()
    ipa = np.full(efl.shape, len(apan) - 1, int)
    for k in range(len(apan) - 2, -1, -1):
        ipa[efl <= apan[k][1] + 1e-14] = k
    lang = np.zeros((len(efl), pang))
    for k, ep in enumerate(epans):
        if np.any(m := ipa == k):
            lang[m] = _pr.barycentric_lagrange_matrix(ep, efl[m])
    ip2, la3 = ipa.reshape(nq1, nqf), lang.reshape(nq1, nqf, pang)
    q_idx, pa_off = np.arange(nqf)[:, None], np.arange(pang)[None, :]
    eqs = []
    for iq in range(nq1):
        em = np.zeros((nqf, 2, neta, nr))
        em[
            q_idx, seca[iq].astype(int)[:, None],
            ip2[iq, :, None] * pang + pa_off, :,
        ] = la3[iq, :, :, None] * erad[iq, :, None, :]
        eqs.append(em.reshape(nqf, ninf))
    qo = _vq._cluster_shell_quads(
        "vertex", nf, r_tip, 2 * r_tip, "shell", edge_cuts, p_shell, p_core,
    )
    ns = sum(q[5] * q[5] for q in qo)
    opts = np.vstack([
        _vq._eval_face_quad_nodes(cluster.faces[fi], ua, ub, va, vb, q_)[0]
        for fi, ua, ub, va, vb, q_ in qo
    ])
    ofid = np.array([fi for fi, _, _, _, _, q_ in qo for _ in range(q_ * q_)], int)
    fpids = np.array([f.plane_id for f in cluster.faces], int)

    def _act(fsi):
        ps = int(fpids[fsi])
        aft = np.nonzero((np.arange(nf) != fsi) & ~((ps >= 0) & (fpids == ps)))[0]
        iin = (
            np.concatenate([np.arange(ft * ninf, (ft + 1) * ninf) for ft in aft])
            if len(aft) else np.empty(0, int)
        )
        io = np.nonzero((ofid != fsi) & ~((ps >= 0) & (fpids[ofid] == ps)))[0]
        return iin, io

    aii, koi = np.eye(nin, dtype=dt), np.zeros((ns, nin), dt)
    for fs in range(nf):
        iin, io = _act(fs)
        if not len(iin) and not len(io):
            continue
        cmb = np.vstack([
            tgts[iin] if len(iin) else np.empty((0, 3)),
            opts[io] if len(io) else np.empty((0, 3)),
        ])
        acc = np.zeros((len(cmb), ninf), dt)
        for (ua, ub, va, vb, q_), eq in zip(fq1, eqs, strict=True):
            acc += (-2.0 * _vq._eval_face_quad_block(
                cmb, cluster.faces[fs], ua, ub, va, vb, q_, pde, param,
            )) @ eq
        csl = slice(fs * ninf, (fs + 1) * ninf)
        if len(iin):
            aii[iin, csl] = acc[: len(iin)]
        if len(io):
            koi[io, csl] = acc[len(iin) :]
    kio, koo, os_ = np.zeros((nin, ns), dt), np.zeros((ns, ns), dt), 0
    for fi, ua, ub, va, vb, q_ in qo:
        nq, (iin, io) = q_ * q_, _act(fi)
        csl = slice(os_, os_ + nq)
        if len(iin):
            kio[iin, csl] = -2 * _vq._eval_face_quad_block(
                tgts[iin], cluster.faces[fi], ua, ub, va, vb, q_, pde, param,
            )
        if len(io):
            koo[io, csl] = -2 * _vq._eval_face_quad_block(
                opts[io], cluster.faces[fi], ua, ub, va, vb, q_, pde, param,
            )
        os_ += nq
    uc, wc = _pr.gl_panel(p_core, 0.0, r_tip)
    ncf, nc, wc2 = p_core * p_core, nf * p_core * p_core, np.outer(wc, wc).ravel()
    p1f = (
        _pr.barycentric_lagrange_matrix(uc, ucf)[:, :, None]
        * _pr.barycentric_lagrange_matrix(uc, vcf)[:, None, :]
    ).reshape(ninf, ncf)
    lu_all = _pr.barycentric_lagrange_batch(uc, uf)
    lv_all = _pr.barycentric_lagrange_batch(uc, vf)
    du_dv = ((qbox[:, 1] - qbox[:, 0]) * (qbox[:, 3] - qbox[:, 2]))[:, None]
    wq_all = du_dv * np.outer(wgl, wgl).ravel()[None, :]
    l2_all = (lu_all[:, :, :, None] * lv_all[:, :, None, :]).reshape(nq1, nqf, ncf)
    wm1 = np.einsum("qkc,qk,qkj->cj", l2_all, wq_all, np.stack(eqs)) / wc2[:, None]
    lu_s = lu_factor(np.block([[aii, kio], [koi, np.eye(ns, dtype=dt) + koo]]))
    pf, wmf = np.zeros((nin + ns, nc + ns), dt), np.zeros((nc + ns, nin + ns), dt)
    for f in range(nf):
        pf[f * ninf : (f + 1) * ninf, f * ncf : (f + 1) * ncf] = p1f
        wmf[f * ncf : (f + 1) * ncf, f * ninf : (f + 1) * ninf] = wm1
    pf[nin:, nc:] = wmf[nc:, nin:] = np.eye(ns, dtype=dt)
    return wmf @ lu_solve(lu_s, pf), (lu_s, pf, nin, ninf, fq1, eqs, qo)

def _compress_cluster_3d(
    cluster, p_shell, n_sub, edge_cuts, pde, param,
    use_doubling=True, p_core=None, l_rhs_exact=0, *, basis="dyadic_rcip",
    power_band=(0.25, 25.0), power_tol=1e-6, power_outer_shells=2,
    hardened=False, face_cuts_override=None,
):
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}",
        )
    dt, nf = _pr._pde_dtype(pde), len(cluster.faces)
    pc = p_shell if p_core is None else p_core
    if cluster.kind == "smooth":
        qs = [(f, 0.0, 1.0, 0.0, 1.0, pc) for f in range(nf)]
        np_ = sum(q[5] * q[5] for q in qs)
        ey = np.eye(np_, dtype=dt)
        return _Cluster3DCompression(
            ey, ey, ey, ey, p_shell, pc, np_, 0, np_, np_, 0, qs,
            kind="smooth", work_record=_work_rec(np_, 0),
        )
    cuts_eff = (
        tuple((edge_cuts, edge_cuts) for _ in range(nf))
        if (cluster.kind == "vertex" and face_cuts_override is None)
        else (
            tuple(edge_cuts for _ in range(nf))
            if face_cuts_override is None else tuple(face_cuts_override)
        )
    )
    carg = cuts_eff if cluster.kind == "vertex" else edge_cuts
    p_st, pw_st, nc, ns = _vq._build_cluster_step_ops(
        cluster.kind, nf, p_shell, carg, pc,
    )
    n_per, n_fine = nc + ns, nc + n_sub * ns

    def _gm(qt, qs, p_, par_, same=False, diff=False):
        return _vq._assemble_quad_group_mat(
            qt, qs, p_, par_, faces=cluster.faces, same_group=same,
            diff_only=diff, hardened=hardened,
        )

    def _qsh(r0, r1, role="shell", ca=carg, rsc=None):
        return _vq._cluster_shell_quads(
            cluster.kind, nf, r0, r1, role, ca, p_shell, pc, rsc,
        )

    def _march(rc, rad0, steps, record=False, ca=carg, rsc=None):
        rec, rad = [], rad0
        for _ in range(steps):
            qcb = (
                _qsh(0.0, rad, "core", ca, rsc)
                + _qsh(rad, 2 * rad, "shell", ca, rsc)
            )
            qo = _qsh(2 * rad, 4 * rad, "shell", ca, rsc)
            ak, bk = -2 * _gm(qcb, qo, pde, param), -2 * _gm(qo, qcb, pde, param)
            dk = np.eye(ns, dtype=dt) - 2 * _gm(qo, qo, pde, param, same=True)
            rc, x2 = _rh.schur_rcip_step(rc, ak, bk, dk, p_st, pw_st)
            if record:
                rec.append((x2, ak, 2.0 * rad, 4.0 * rad))
            rad *= 2.0
        return rc, rec

    def _seam(rc, rsm, efc):
        rsc = pw_st @ rc @ p_st
        qin = [(f, 0.0, rsm[f], 0.0, 1.0, pc) for f in range(nf)]
        qout = [
            (f, ca, cb, 0.0, 1.0, p_shell)
            for f, fc in enumerate(efc)
            for ca, cb in pairwise(([0.5 * float(c) for c in fc] + [1.0])[1:])
        ]
        not_ = sum(q[5] * q[5] for q in qout)
        ae, be = -2 * _gm(qin, qout, pde, param), -2 * _gm(qout, qin, pde, param)
        de = np.eye(not_, dtype=dt) - 2 * _gm(qout, qout, pde, param, same=True)
        rae = rsc @ ae
        x2e = lu_solve(
            lu_factor(de - be @ rae),
            np.hstack([-(be @ rsc), np.eye(not_, dtype=dt)]),
        )
        rext = np.block([
            [rsc - rae @ x2e[:, :nc], -rae @ x2e[:, nc:]],
            [x2e[:, :nc], x2e[:, nc:]],
        ])
        return rext, qin + qout, qout, ae, x2e, not_

    if basis == "power_band" and not hardened:
        if cluster.kind == "edge" and nf == 2:
            dih, rat = _vq._edge_cluster_dihedral_and_ratio(cluster)
            pbe = _pr._pb_corner_op(
                dih, p_shell, (0.5, 50.0), max(power_tol, 1e-12), 2, rat,
            )
            rpb = np.kron(
                pbe.compressed_inverse.astype(dt), np.eye(p_shell, dtype=dt),
            )
            me, hsm = max(0, int(power_outer_shells)), len(edge_cuts) > 2
            rsm = 0.5 * edge_cuts[1] if hsm else 1.0
            rce, _ = _march(rpb.copy(), 0.5 * rsm * (2.0 ** (-me)), me)
            if hsm:
                rext, oqs, qos, ae, x2e, not_ = _seam(rce, (rsm, rsm), cuts_eff)
                return _Cluster3DCompression(
                    rext, np.eye(n_per, dtype=dt), rpb, p_st, p_shell, pc,
                    nc, not_, nc + not_, nc + (me + 2) * ns + not_, 0, oqs,
                    n_outer=me, kind="edge", edge_outer_quads_only=qos,
                    edge_a_ext=ae, edge_x2_ext=x2e,
                )
            return _Cluster3DCompression(
                rce, np.eye(n_per, dtype=dt), rpb, p_st, p_shell, pc,
                nc, ns, n_per, nc + (me + 1) * ns, 0,
                _qsh(0.0, 0.5, "core") + _qsh(0.5, 1.0), n_outer=me, kind="edge",
            )
        if cluster.kind == "vertex":
            cluster = _vq._cluster_at_origin(cluster)
            mv = max(0, int(power_outer_shells))
            h0p = 0.5 * (2.0 ** (-mv))
            rbpb, erec = _build_3d_vertex_power_band_base(
                cluster, p_shell, pc, edge_cuts, h0p, pde, param,
                power_band=power_band, power_tol=power_tol,
            )
            rcv, recv = _march(rbpb.copy(), h0p, mv, record=True)
            return _Cluster3DCompression(
                rcv, np.eye(n_per, dtype=dt), rbpb, p_st, p_shell, pc, nc, ns,
                n_per, int(erec[2]) + (mv + 1) * ns, 0,
                _qsh(0.0, 0.5, "core") + _qsh(0.5, 1.0), recv, n_outer=mv,
                pw_step=pw_st, pb_tip_h0=h0p, pb_vertex_expand=erec, kind="vertex",
            )
    if cluster.kind == "edge" and (hardened or len(edge_cuts) > 2):
        rsms = tuple(0.5 * float(fc[1]) for fc in cuts_eff)
        ned = max(2, n_sub - round(-math.log2(max(min(rsms), 1e-6))))
        h0e = (2.0 ** (-ned)) if hardened else (rsms[0] * (2.0 ** (-ned)))
        rsc = rsms if hardened else None
        q0 = (
            _qsh(0, h0e, "core", cuts_eff, rsc)
            + _qsh(h0e, 2 * h0e, "shell", cuts_eff, rsc)
        )
        mb = np.eye(n_per, dtype=dt) - 2 * _gm(q0, q0, pde, param, same=True)
        rb = np.linalg.inv(mb)
        rc, rece = _march(
            rb.copy(), h0e, ned - 1, record=hardened, ca=cuts_eff, rsc=rsc,
        )
        rext, oqs, qos, ae, x2e, not_ = _seam(rc, rsms, cuts_eff)
        return _Cluster3DCompression(
            rext, mb, rb, p_st, p_shell, pc, nc, not_, nc + not_,
            nc + ned * ns + not_, 0, oqs, rece, n_outer=ned - 1, pw_step=pw_st,
            kind="edge", face_cuts=cuts_eff, face_r_scales=rsms, h0_base=h0e,
            edge_outer_quads_only=qos, edge_a_ext=ae, edge_x2_ext=x2e,
            work_record=_work_rec(nc, ns, ned - 1, 0, 0, not_),
        )
    pls = [
        max(
            float(np.linalg.norm(f.flat_geom[1])),
            float(np.linalg.norm(f.flat_geom[2])),
        )
        for f in cluster.faces if f.flat_geom is not None
    ]
    kp_v = max(param * max(max(pls) if pls else 0.5, 1e-12), 1e-12)
    n_osi = (
        0 if pde == "laplace"
        else max(2, min(n_sub - 1, math.ceil(-math.log2(1e-6 / kp_v))))
    )
    rec = _run_dyadic_vertex_recursion(
        is_scale_inv=cluster.scale_invariant and cluster.kind == "vertex",
        q_cb_fn=lambda r: _qsh(0.0, r, "core") + _qsh(r, 2.0 * r),
        q_o_fn=_qsh, gmat_fn=_gm, p_step=p_st, pw_step=pw_st, n_c=nc, n_s=ns,
        n_sub_eff=n_sub, pde=pde, param=param, dtype=dt, use_doubling=use_doubling,
        n_outer_scale_inv=n_osi, l_top_curved=None,
        l_rhs_req=int(l_rhs_exact) if cluster.kind == "vertex" else 0,
    )
    return _Cluster3DCompression(
        rec["r_loc"], rec["m_base"], rec["r_base"], p_st, p_shell, pc, nc, ns,
        n_per, n_fine, rec["n_doubled"], _qsh(0.0, 0.5, "core") + _qsh(0.5, 1.0),
        rec["recon_steps"], rec["q_pows"], rec["a_lap"], rec["n_deep"],
        rec["n_outer"], pw_step=pw_st,
        rhs_schur_levels=tuple(rec["rhs_schur_levels"]),
        r_rhs_base=rec["r_rhs_base"], r_rhs_rad=rec["r_rhs_rad"],
        kind=cluster.kind, face_cuts=cuts_eff, h0_base=rec["h0"],
        work_record=_work_rec(
            nc, ns, rec["n_schur"], rec["n_stars"], rec["used_red"],
        ),
    )

def _compress_cluster_hardened(
    cluster, p_shell, p_core, n_sub, default_edge_cuts,
    face_cuts_override, pde, param, use_doubling=True,
):
    return _compress_cluster_3d(
        cluster, p_shell=p_shell, n_sub=n_sub, edge_cuts=default_edge_cuts,
        pde=pde, param=param, use_doubling=use_doubling, p_core=p_core,
        hardened=True, face_cuts_override=face_cuts_override,
    )

def _reconstruct_cluster_fine_shells(cl, comp, tilde_cluster, r_level_cache=None):
    if comp.kind == "smooth":
        return [(comp.outer_quads, comp.r_loc @ tilde_cluster)]
    nf = len(cl.faces)

    def _qsh(r0, r1, role="shell"):
        return _vq._cluster_shell_quads(
            comp.kind, nf, r0, r1, role, comp.face_cuts,
            comp.p_shell, comp.p_core, comp.face_r_scales,
        )

    shs, tc = [], tilde_cluster.copy()
    if comp.kind == "edge":
        so = comp.edge_x2_ext @ tc
        shs.append((comp.edge_outer_quads_only, so))
        tc = comp.p_step @ (tc[: comp.n_c] - comp.edge_a_ext @ so)

    def _on_sh(r0, r1, _sc, so):
        shs.append((_qsh(r0, r1), so))
        return False

    rb, tc = _unwind_dyadic_vertex(
        nc=comp.n_c, p_step=comp.p_step, recon_steps=comp.recon_steps,
        rhs_levels=(), n_deep=0 if comp.kind == "edge" else comp.n_deep,
        r_base=comp.r_base, q_pows=comp.q_pows, a_lap=comp.a_lap, h0=comp.h0_base,
        tilde=tc, tcorr=tc, unfv=None, gbv=None, on_shell=_on_sh,
        r_cache=r_level_cache, has_x1=False,
    )
    assert rb is not None and tc is not None
    sb = comp.r_base @ tc
    shs.extend([
        (_qsh(rb, 2 * rb), sb[comp.n_c :]), (_qsh(0.0, rb, "core"), sb[: comp.n_c]),
    ])
    return shs
