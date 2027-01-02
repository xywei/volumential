# SPDX-License-Identifier: MIT
"""Hardened polyhedral builders, domain wrappers, multi-source & target samplers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import replace
from itertools import pairwise
from typing import Any

import numpy as np

from . import vertex_domains as _vd


_FB = _vd._make_flat_bilinear_face
_FV = _vd._make_flat_vertex_face
_VC = _vd.VertexCluster3D

def _unit(v):
    a = np.asarray(v, float)
    return a / max(float(np.linalg.norm(a)), 1e-15)

def compute_midpoint_matched_edge_cuts(
    width_a: float, width_b: float,
    base_cuts: tuple[float, ...] = (0.0, 0.125, 0.5, 1.0),
) -> tuple[tuple[float, ...], tuple[float, ...]]:
    """Compute matched across-edge cuts across incident faces of a skewed edge."""
    if width_a <= 0.0 or width_b <= 0.0:
        raise ValueError("Incident face strip widths must be positive")
    if len(base_cuts) < 2 or base_cuts[0] != 0.0 or base_cuts[-1] != 1.0:
        raise ValueError("base_cuts must start at 0.0 and end at 1.0")
    rat, nar = min(width_a, width_b) / max(width_a, width_b), tuple(
        float(c) for c in base_cuts
    )
    if rat >= 0.92:
        return nar, nar
    wide = [0.0, *(float(rat * c) for c in base_cuts[1:])]
    cur = wide[-1]
    while cur < 0.72:
        nxt = min(1.0, max(cur * 2.0, cur + 0.18))
        if nxt < 0.90:
            wide.append(float(nxt))
        cur = nxt
    wide.append(1.0) if wide[-1] < 1.0 - 1e-12 else wide.__setitem__(-1, 1.0)
    wt = tuple(wide)
    return (nar, wt) if width_a <= width_b else (wt, nar)

def _convex_polyhedron_signed_distance(pts, planes):
    p = np.atleast_2d(np.asarray(pts, float))
    sd = np.stack([(p - fp[None, :]) @ fn for fp, fn in planes], axis=-1)
    msd = np.max(sd, axis=-1)
    out = np.maximum(msd, np.linalg.norm(np.maximum(sd, 0.0), axis=-1))
    return np.where(msd <= 0.0, msd, out)

def _polyhedron_exact_distance_to_faces(pts, triangles):
    p = np.atleast_2d(np.asarray(pts, float))
    bd2 = np.full(len(p), np.inf)
    for a, b, c in triangles:
        ab, ac, ap = b - a, c - a, p - a[None, :]
        d1, d2 = ap @ ab, ap @ ac
        g11, g12, g22 = float(ab @ ab), float(ab @ ac), float(ac @ ac)
        det = max(g11 * g22 - g12 * g12, 1e-30)
        u, v = (g22 * d1 - g12 * d2) / det, (-g12 * d1 + g11 * d2) / det
        ins = (u >= 0.0) & (v >= 0.0) & (u + v <= 1.0)
        pr = a[None, :] + u[:, None] * ab[None, :] + v[:, None] * ac[None, :]
        d2t = np.where(ins, np.sum((p - pr) ** 2, axis=-1), np.inf)
        for s0, s1 in ((a, b), (b, c), (c, a)):
            seg = s1 - s0
            t = np.clip(
                ((p - s0[None, :]) @ seg) / max(float(seg @ seg), 1e-30), 0.0, 1.0,
            )
            q = s0[None, :] + t[:, None] * seg[None, :]
            d2t = np.minimum(d2t, np.sum((p - q) ** 2, axis=-1))
        bd2 = np.minimum(bd2, d2t)
    return np.sqrt(bd2)

def _polyhedron_signed_distance_fn(face_planes, triangles):
    def _sd(pts):
        p = np.atleast_2d(np.asarray(pts, float))
        sd_all = np.stack([(p - fp[None, :]) @ fn for fp, fn in face_planes], -1)
        ud = _polyhedron_exact_distance_to_faces(p, triangles)
        return np.where(np.max(sd_all, -1) <= 0.0, -ud, ud)

    return _sd

def _box_signed_distance(pts, lo, hi):
    p = np.atleast_2d(np.asarray(pts, float))
    da = np.maximum(lo[None, :] - p, p - hi[None, :])
    return np.linalg.norm(np.maximum(da, 0.0), axis=-1) + np.minimum(
        np.max(da, axis=-1), 0.0,
    )

def _orient_polyhedron_faces(v_arr, face_lists, centroid, name):
    cycs, nrms, pls, tris = [], {}, [], []
    for pid, cr in enumerate(face_lists):
        cyc = tuple(int(i) for i in cr)
        if len(cyc) < 3:
            raise ValueError(f"Face {pid} must have >= 3 vertices")
        p0, p1, p2 = v_arr[cyc[0]], v_arr[cyc[1]], v_arr[cyc[2]]
        nv = np.cross(p1 - p0, p2 - p0)
        if (nn := float(np.linalg.norm(nv))) < 1e-14:
            raise ValueError(f"Degenerate face {pid} in {name}")
        nv = nv / nn
        if float(nv @ (centroid - p0)) > 0.0:
            nv, cyc = -nv, tuple(reversed(cyc))
        cycs.append(cyc)
        nrms[pid] = nv
        pls.append((v_arr[cyc[0]].copy(), nv.copy()))
        for k in range(1, len(cyc) - 1):
            c0, ck, ck1 = v_arr[cyc[0]], v_arr[cyc[k]], v_arr[cyc[k + 1]]
            tris.append((c0.copy(), ck.copy(), ck1.copy()))
    return cycs, nrms, pls, tris

def _edge_stats(ew, fn):
    dihs, rats = {}, {}
    for ek, ((w0, p0), (w1, p1)) in sorted(ew.items()):
        k = f"{ek[0]}-{ek[1]}"
        dihs[k] = math.degrees(math.acos(float(np.clip(-(fn[p0] @ fn[p1]), -1, 1))))
        rats[k] = max(w0, w1) / min(w0, w1)
    return dihs, rats

def _pack_polyhedron_domain(
    name, v_arr, centroid, clusters, smooth_faces, smooth_prefix,
    p_coarse, h_patch, near_v, base_cuts, ext_src, esegs, fpls, tris, meta, *,
    ccuts=None, kspecs=None,
):
    cp = []
    for si, (sf, anc) in enumerate(smooth_faces):
        clusters.append(_VC("smooth", (sf,), anc, f"{smooth_prefix}_{si}", True))
        if ccuts is not None:
            ccuts.append(None)
        if kspecs is not None:
            kspecs.append(None)
        cp.append(_vd.SmoothCoarsePatch3D(sf.eval_fn, p_coarse, sf.plane_id))
    inw = _unit(centroid - v_arr[0])
    dom = _vd.RecursiveVertexDomain3D(
        name, tuple(clusters), tuple(cp), centroid.copy(),
        v_arr[0] + float(near_v) * inw, 0, ext_src, 1.5 * h_patch, base_cuts,
    )
    return _vd.HardenedVertexDomain3D(
        dom, None if ccuts is None else tuple(ccuts), h_patch,
        _polyhedron_signed_distance_fn(fpls, tris), v_arr.copy(),
        tuple(esegs), tuple(fpls), meta, None if kspecs is None else tuple(kspecs),
    )

def _decompose_triangle_two_stage(v0, v1, v2, n_out, plane_id: int, alpha=0.25):
    vs, area = (v0, v1, v2), 0.5 * float(np.linalg.norm(np.cross(v1 - v0, v2 - v0)))
    vq, eq = [], []
    for li in range(3):
        j1, j2 = (li + 1) % 3, (li + 2) % 3
        va, vb, vc = vs[li], vs[j1], vs[j2]
        d1, d2 = vb - va, vc - va
        wv = alpha * (2.0 * area / float(np.linalg.norm(d1)))
        wu = alpha * (2.0 * area / float(np.linalg.norm(d2)))
        vq.append((li, _FV(va, alpha * d1, alpha * d2, n_out, plane_id), wu, wv))
        p00, p01 = (1 - alpha) * va + alpha * vb, alpha * va + (1 - alpha) * vb
        p10 = (1 - 2 * alpha) * va + alpha * (vb + vc)
        p11 = alpha * (va + vc) + (1 - 2 * alpha) * vb
        eq.append(((li, j1), _FB(p00, p10, p01, p11, n_out, plane_id), wv))
    ts = [
        (1 - 2 * alpha) * vs[k] + alpha * (vs[(k + 1) % 3] + vs[(k + 2) % 3])
        for k in range(3)
    ]
    ctr, mids = sum(ts) / 3.0, [0.5 * (ts[k] + ts[(k + 1) % 3]) for k in range(3)]
    sq = [
        _FB(ts[k], mids[k], mids[(k - 1) % 3], ctr, n_out, plane_id)
        for k in range(3)
    ]
    return vq, eq, sq

def _graded_edge_breaks(
    seg_len: float, r_start: float, r_end: float, seg_cap: float,
):
    if seg_len <= 1e-15:
        return np.array([0.0, 1.0])
    left, right = [0.0], [seg_len]
    s0, s1 = min(0.55 * r_start, 0.25 * seg_len), min(0.55 * r_end, 0.25 * seg_len)
    if s0 < 0.70 * seg_cap and s0 + s1 < 0.85 * seg_len:
        left.append(s0)
    if s1 < 0.70 * seg_cap and left[-1] + s1 < 0.92 * seg_len:
        right.append(seg_len - s1)
    right.reverse()
    gap = right[0] - left[-1]
    nm = max(1, math.ceil(gap / max(seg_cap, 1e-12)))
    mid = list(np.linspace(left[-1], right[0], nm + 1))[1:-1] if gap > 1e-12 else []
    pts = np.asarray(left + mid + right, float) / seg_len
    pts[0], pts[-1] = 0.0, 1.0
    return pts

def build_orthogonal_kite_polyhedron_domain(
    name: str, verts: np.ndarray, face_vertex_lists: Sequence[Sequence[int]], *,
    p_coarse: int = 8, near_vertex_distance: float = 1e-5,
    base_cuts: tuple[float, ...] = (0.0, 0.25, 0.5, 1.0),
    exterior_source: np.ndarray | None = None,
    edge_max_seg_len: float | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> _vd.HardenedVertexDomain3D:
    """Partition a convex 3D polyhedron into scale-invariant orthogonal kites."""
    va = np.asarray(verts, float)
    nv, ctr = len(va), np.mean(va, axis=0)
    fcycs, fnrms, fpls, tris = _orient_polyhedron_faces(
        va, face_vertex_lists, ctr, name,
    )
    finr, fang, eset = {}, {}, set()
    for pid, cyc in enumerate(fcycs):
        m, fc, md = len(cyc), np.mean(va[list(cyc)], axis=0), math.inf
        for loc in range(m):
            ga, gb, gp = cyc[loc], cyc[(loc + 1) % m], cyc[(loc - 1) % m]
            eset.add((min(ga, gb), max(ga, gb)))
            en, ep = _unit(va[gb] - va[ga]), _unit(va[gp] - va[ga])
            fang[(pid, ga)] = math.acos(float(np.clip(en @ ep, -1.0, 1.0)))
            rc = fc - va[ga]
            md = min(md, float(np.linalg.norm(rc - float(rc @ en) * en)))
        finr[pid] = md
    rv = np.full(nv, math.inf)
    for ea, eb in eset:
        el = 0.28 * float(np.linalg.norm(va[eb] - va[ea]))
        rv[ea], rv[eb] = min(rv[ea], el), min(rv[eb], el)
    for pid, cyc in enumerate(fcycs):
        for gv in cyc:
            rv[gv] = min(
                rv[gv],
                0.55 * finr[pid] / max(math.tan(0.5 * fang[(pid, gv)]), 1e-6),
            )
    esegs = [(va[ea].copy(), va[eb].copy()) for ea, eb in sorted(eset)]
    hp = float(0.25 * np.mean([float(np.linalg.norm(a - b)) for a, b in esegs]))
    seg_cap = 0.95 * hp if edge_max_seg_len is None else float(edge_max_seg_len)
    vfd: dict[int, list[dict[str, Any]]] = {i: [] for i in range(nv)}
    efd: dict[tuple[int, int], list[dict[str, Any]]] = {}
    sfaces, ew = [], {}
    for pid, cyc in enumerate(fcycs):
        m, no, fc = len(cyc), fnrms[pid], np.mean(va[list(cyc)], axis=0)
        cpts, hks, apts, minw = {}, {}, {}, {}
        for loc in range(m):
            gv, gn, gp = cyc[loc], cyc[(loc + 1) % m], cyc[(loc - 1) % m]
            t1, t2 = _unit(va[gn] - va[gv]), _unit(va[gp] - va[gv])
            m1, m2 = np.cross(no, t1), np.cross(no, t2)
            m1 = -m1 if float(m1 @ (fc - va[gv])) < 0 else m1
            m2 = -m2 if float(m2 @ (fc - va[gv])) < 0 else m2
            rvg = float(rv[gv])
            hk = rvg * math.tan(0.5 * fang[(pid, gv)])
            a1, a2 = va[gv] + rvg * t1, va[gv] + rvg * t2
            cp = a1 + hk * m1
            cpts[loc], hks[loc] = cp, hk
            apts[(loc, (loc + 1) % m)], apts[(loc, (loc - 1) % m)] = a1, a2
            minw[(loc, (loc + 1) % m)], minw[(loc, (loc - 1) % m)] = m1, m2
            vfd[gv].append({
                "pid": pid, "n_out": no.copy(), "v_pt": va[gv].copy(),
                "r_v": rvg, "h_k": hk, "e1": (min(gv, gn), max(gv, gn)),
                "t1": t1.copy(), "m1": m1.copy(), "e2": (min(gv, gp), max(gv, gp)),
                "t2": t2.copy(), "m2": m2.copy(), "c_pt": cp.copy(),
            })
        for la in range(m):
            lb = (la + 1) % m
            ga, gb = cyc[la], cyc[lb]
            ek = (min(ga, gb), max(ga, gb))
            lac, lbc = (la, lb) if ga < gb else (lb, la)
            pa, pb, mi = apts[(lac, lbc)], apts[(lbc, lac)], minw[(lac, lbc)]
            wr = 0.70 * min(hks[lac], hks[lbc])
            qa, qb = pa + wr * mi, pb + wr * mi
            efd.setdefault(ek, []).append({
                "pid": pid, "n_out": no.copy(), "pa": pa.copy(),
                "pb": pb.copy(), "m_in": mi.copy(), "w_rect": wr,
            })
            ew.setdefault(ek, []).append((wr, pid))
            el = float(np.linalg.norm(pb - pa))
            nbr = max(1, math.ceil(el / max(1.15 * seg_cap, 1e-12)))
            for v0, v1 in pairwise(np.linspace(0.0, 1.0, nbr + 1)):
                q00, q01 = (1 - v0) * qa + v0 * qb, (1 - v1) * qa + v1 * qb
                q10 = (1 - v0) * cpts[lac] + v0 * cpts[lbc]
                q11 = (1 - v1) * cpts[lac] + v1 * cpts[lbc]
                sfaces.append((
                    _FB(q00, q10, q01, q11, no, pid),
                    0.25 * (q00 + q10 + q01 + q11),
                ))
        cl = [cpts[i] for i in range(m)]
        cc = np.mean(np.vstack(cl), 0)
        mids = [0.5 * (cl[i] + cl[(i + 1) % m]) for i in range(m)]
        for loc in range(m):
            p00, p10, p01, p11 = cl[loc], mids[loc], mids[(loc - 1) % m], cc
            fr = _FB(p00, p10, p01, p11, no, pid)
            ms = max(
                float(np.linalg.norm(a - b))
                for a, b in ((p10, p00), (p11, p01), (p01, p00), (p11, p10))
            )
            if ms > 0.90 * hp:
                sp = np.linspace(0.0, 1.0, (3 if ms > 1.80 * hp else 2) + 1)
                for u0, u1 in pairwise(sp):
                    for v0, v1 in pairwise(sp):
                        b4 = fr.eval_fn(
                            np.array([u0, u1, u0, u1]), np.array([v0, v0, v1, v1]),
                        )[0]
                        sfaces.append((
                            _FB(b4[0], b4[1], b4[2], b4[3], no, pid),
                            np.mean(b4, 0),
                        ))
            else:
                sfaces.append((fr, 0.25 * (p00 + p10 + p01 + p11)))
    edih, erat = _edge_stats(ew, fnrms)
    clusters, kspecs = [], []
    for vi in range(nv):
        fds = vfd[vi]
        kf = tuple(
            _FB(f["v_pt"], f["v_pt"] + f["r_v"] * f["t1"],
                f["v_pt"] + f["r_v"] * f["t2"], f["c_pt"], f["n_out"], f["pid"])
            for f in fds
        )
        clusters.append(_VC("vertex", kf, va[vi].copy(), f"{name}_kite_v{vi}", True))
        kspecs.append({"kind": "kite_vertex", "fdatas": tuple(fds)})
    for ek, (e0, e1) in sorted(efd.items()):
        pa, pb = e0["pa"], e0["pb"]
        brks = _graded_edge_breaks(
            float(np.linalg.norm(pb - pa)), float(rv[ek[0]]),
            float(rv[ek[1]]), seg_cap,
        )
        for v0, v1 in pairwise(brks):
            pas, pbs = (1 - v0) * pa + v0 * pb, (1 - v1) * pa + v1 * pb
            ef = tuple(
                _FB(pas, pas + ed["w_rect"] * ed["m_in"],
                    pbs, pbs + ed["w_rect"] * ed["m_in"], ed["n_out"], ed["pid"])
                for ed in (e0, e1)
            )
            slr = round(float(np.linalg.norm(pbs - pas)), 8)
            clusters.append(_VC(
                "edge", ef, 0.5 * (pas + pbs),
                f"{name}_kite_e{ek[0]}_{ek[1]}_L{slr}", False,
            ))
            kspecs.append({
                "kind": "kite_edge", "w0": float(e0["w_rect"]),
                "w1": float(e1["w_rect"]), "n0": e0["n_out"].copy(),
                "n1": e1["n_out"].copy(), "m0": e0["m_in"].copy(),
                "m1": e1["m_in"].copy(),
            })
    ext = (
        ctr + np.array([-0.55, -0.45, -0.50]) if exterior_source is None
        else np.asarray(exterior_source, float)
    )
    meta = {
        "matched": True, "partition_mode": "orthogonal_kite_two_stage",
        "vertex_truncation_radii": [float(r) for r in rv],
        "edge_dihedrals_deg": edih, "edge_width_ratios": erat,
        "max_width_ratio": max(erat.values()),
        "min_dihedral_deg": min(edih.values()),
        "max_dihedral_deg": max(edih.values()),
        "n_vertices": nv, "n_edges": len(esegs), "n_faces": len(fcycs),
        **(extra_metadata or {}),
    }
    return _pack_polyhedron_domain(
        name, va, ctr, clusters, sfaces, f"{name}_kite_smooth", p_coarse, hp,
        near_vertex_distance, base_cuts, ext, esegs, fpls, tris, meta, kspecs=kspecs,
    )

def _build_barycentric_polyhedron_domain(
    name, key_prefix, verts, tri_faces, quad_base, *, matched, base_cuts,
    p_coarse, near_v, ext_src, extra_metadata=None,
):
    al, nv, ctr = 0.25, len(verts), np.mean(verts, axis=0)
    flist = list(tri_faces) + ([] if quad_base is None else [quad_base])
    _, fnrms, fpls, tris = _orient_polyhedron_faces(verts, flist, ctr, name)
    vent: dict[int, list[Any]] = {i: [] for i in range(nv)}
    eent, sfaces = {}, []
    for pid, (i0, i1, i2) in enumerate(tri_faces):
        n_v = fnrms[pid]
        vq, eq, sq = _decompose_triangle_two_stage(
            verts[i0], verts[i1], verts[i2], n_v, pid, al,
        )
        gi = (i0, i1, i2)
        for li, fo, wu, wv in vq:
            gv, gu, gvn = gi[li], gi[(li + 1) % 3], gi[(li + 2) % 3]
            ek1, ek2 = (min(gv, gvn), max(gv, gvn)), (min(gv, gu), max(gv, gu))
            vent[gv].append((fo, ek1, ek2, wu, wv))
        for (la, lb), fo, wp in eq:
            ga, gb, ef = gi[la], gi[lb], fo
            if ga > gb:
                c4 = fo.eval_fn(np.array([0, 1, 0, 1]), np.array([1, 1, 0, 0]))[0]
                ef = _FB(c4[0], c4[1], c4[2], c4[3], n_v, pid)
            eent.setdefault((min(ga, gb), max(ga, gb)), []).append((ef, wp, pid))
        sfaces.extend(
            (sf, sf.eval_fn(np.array([0.5]), np.array([0.5]))[0][0]) for sf in sq
        )
    if quad_base is not None:
        bpid = len(tri_faces)
        bpts, nb = [verts[k] for k in quad_base], fnrms[bpid]

        def _bp(s, t):
            return (
                (1 - s) * (1 - t) * bpts[0] + s * (1 - t) * bpts[1]
                + s * t * bpts[2] + (1 - s) * t * bpts[3]
            )

        def _pw(sa, sb, pt):
            eh = _unit(sb - sa)
            return float(np.linalg.norm((pt - sa) - float((pt - sa) @ eh) * eh))

        uvc = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)]
        for k in range(4):
            gv, gu = quad_base[k], quad_base[(k + 1) % 4]
            gvn = quad_base[(k - 1) % 4]
            c0, c1, c2 = (np.array(uvc[(k + d) % 4]) for d in (0, 1, -1))
            du, dv = al * (c1 - c0), al * (c2 - c0)
            q4 = (_bp(*c0), _bp(*(c0 + du)), _bp(*(c0 + dv)), _bp(*(c0 + du + dv)))
            vent[gv].append((
                _FB(*q4, nb, bpid), (min(gv, gvn), max(gv, gvn)),
                (min(gv, gu), max(gv, gu)),
                _pw(verts[gv], verts[gvn], q4[3]), _pw(verts[gv], verts[gu], q4[3]),
            ))
            e00, e01 = _bp(*(c0 + du)), _bp(*(c1 - du))
            e10, e11 = _bp(*(c0 + du + dv)), _bp(*(c1 - du + dv))
            if gv > gu:
                e00, e01, e10, e11 = e01, e00, e11, e10
            eent.setdefault((min(gv, gu), max(gv, gu)), []).append((
                _FB(e00, e10, e01, e11, nb, bpid),
                _pw(verts[gv], verts[gu], 0.5 * (e10 + e11)), bpid,
            ))
        sfq = _FB(
            _bp(al, al), _bp(1 - al, al), _bp(al, 1 - al), _bp(1 - al, 1 - al),
            nb, bpid,
        )
        sfaces.append((sfq, _bp(0.5, 0.5)))
    edih, erat = _edge_stats(
        {
            ek: [(w0, p0), (w1, p1)]
            for ek, ((_, w0, p0), (_, w1, p1)) in eent.items()
        },
        fnrms,
    )
    bct = tuple(float(c) for c in base_cuts)
    ecmap = {
        ek: dict(zip(
            (p0, p1),
            compute_midpoint_matched_edge_cuts(w0, w1, base_cuts) if matched
            else (bct, bct),
            strict=True,
        ))
        for ek, ((_, w0, p0), (_, w1, p1)) in eent.items()
    }
    tag, clusters, ccuts = ("m" if matched else "u"), [], []
    for vi in range(nv):
        fv = tuple(e[0] for e in vent[vi])
        si = all(f.flat_geom is not None for f in fv)
        vkey = f"{key_prefix}_v{vi}_{tag}"
        clusters.append(_VC("vertex", fv, verts[vi].copy(), vkey, si))
        ccuts.append(tuple(
            (ecmap[e[1]][e[0].plane_id], ecmap[e[2]][e[0].plane_id])
            for e in vent[vi]
        ))
    esegs = []
    for ek, ((f0, _, p0), (f1, _, p1)) in sorted(eent.items()):
        esegs.append((verts[ek[0]].copy(), verts[ek[1]].copy()))
        mid = 0.5 * (verts[ek[0]] + verts[ek[1]])
        ekey = f"{key_prefix}_e{ek[0]}_{ek[1]}_{tag}"
        clusters.append(_VC("edge", (f0, f1), mid, ekey, False))
        ccuts.append((ecmap[ek][p0], ecmap[ek][p1]))
    hp = float(al * np.mean([np.linalg.norm(a - b) for a, b in esegs]))
    meta = {
        "matched": matched, "edge_dihedrals_deg": edih, "edge_width_ratios": erat,
        "max_width_ratio": max(erat.values()),
        "min_dihedral_deg": min(edih.values()),
        "max_dihedral_deg": max(edih.values()), **(extra_metadata or {}),
    }
    return _pack_polyhedron_domain(
        name, verts, ctr, clusters, sfaces, f"{key_prefix}_smooth", p_coarse, hp,
        near_v, base_cuts, ext_src, esegs, fpls, tris, meta, ccuts=ccuts,
    )

def make_skewed_tetrahedron_domain(
    matched: bool = True, base_cuts: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0),
    p_coarse: int = 8, near_vertex_distance: float = 1e-5,
) -> _vd.HardenedVertexDomain3D:
    """Build a skewed 3D tetrahedron with optional midpoint strip-width matching."""
    v = np.array(
        [[0, 0, 0], [1.30, 0, 0], [0.24, 0.60, 0], [0.18, 0.14, 0.38]], float,
    )
    tr = [(0, 2, 1), (0, 1, 3), (1, 2, 3), (2, 0, 3)]
    es = np.mean(v, axis=0) + np.array([-0.55, -0.45, -0.50])
    nm = f"3d_skewed_tetrahedron_{'matched' if matched else 'unmatched'}"
    if matched:
        return build_orthogonal_kite_polyhedron_domain(
            nm, v, tr, p_coarse=p_coarse, near_vertex_distance=near_vertex_distance,
            base_cuts=base_cuts, exterior_source=es,
        )
    return _build_barycentric_polyhedron_domain(
        nm, "skew_tet", v, tr, None, matched=False, base_cuts=base_cuts,
        p_coarse=p_coarse, near_v=near_vertex_distance, ext_src=es,
    )

def make_unseen_asymmetric_4face_pyramid_domain(
    matched: bool = True, base_cuts: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0),
    p_coarse: int = 8, near_vertex_distance: float = 1e-5,
) -> _vd.HardenedVertexDomain3D:
    """Build an independently specified unseen asymmetric 4-face skewed pyramid."""
    v = np.array([
        [0.25, 0.18, 0.52], [0, 0, 0], [1.1, 0, 0], [0.85, 0.75, 0], [0.15, 0.55, 0],
    ], float)
    lat = [(0, 1, 2), (0, 2, 3), (0, 3, 4), (0, 4, 1)]
    es = np.array([-0.45, -0.40, 0.85])
    ex = {"is_blind_unseen_test": True, "apex_n_faces": 4}
    nm = f"3d_unseen_4face_pyramid_{'matched' if matched else 'unmatched'}"
    if matched:
        return build_orthogonal_kite_polyhedron_domain(
            nm, v, [*lat, (1, 4, 3, 2)], p_coarse=p_coarse,
            near_vertex_distance=near_vertex_distance, base_cuts=base_cuts,
            exterior_source=es, extra_metadata=ex,
        )
    return _build_barycentric_polyhedron_domain(
        nm, "unseen_pyr", v, lat, (1, 2, 3, 4), matched=False, base_cuts=base_cuts,
        p_coarse=p_coarse, near_v=near_vertex_distance, ext_src=es,
        extra_metadata=ex,
    )

def make_unseen_oblique_triangular_prism_domain(
    matched: bool = True, base_cuts: tuple[float, ...] = (0.0, 0.15, 0.5, 1.0),
    p_coarse: int = 8, near_vertex_distance: float = 1e-5,
) -> _vd.HardenedVertexDomain3D:
    """Build a second blind unseen non-orthogonal sheared oblique prism domain."""
    bt = np.array([[0.0, 0.0, 0.0], [1.05, 0.0, 0.0], [0.22, 0.68, 0.0]])
    sd, pn, pr = np.array([0.34, 0.21, 0.56]), np.array([0.18, -0.14, 1.0]), 0.58
    tt = np.vstack([v + ((pr - float(pn @ v)) / float(pn @ sd)) * sd for v in bt])
    faces = [(0, 2, 1), (3, 4, 5), (0, 1, 4, 3), (1, 2, 5, 4), (2, 0, 3, 5)]
    ex = {
        "is_blind_unseen_test": True, "is_second_blind_unseen_test": True,
        "topology": "oblique_sheared_triangular_prism",
    }
    return build_orthogonal_kite_polyhedron_domain(
        f"3d_unseen_oblique_prism_{'matched' if matched else 'unmatched'}",
        np.vstack([bt, tt]), faces, p_coarse=p_coarse,
        near_vertex_distance=near_vertex_distance, base_cuts=base_cuts,
        exterior_source=np.array([-0.42, -0.38, -0.35]), extra_metadata=ex,
    )

def _wrap_box_domain(base, side: float, edge_cuts, metadata):
    lo, hi, e3 = np.zeros(3), np.full(3, side), np.eye(3)
    vs = np.array(
        [[x, y, z] for x in (0, side) for y in (0, side) for z in (0, side)], float,
    )
    es = tuple(
        (vs[i].copy(), vs[j].copy()) for i in range(8) for j in range(i + 1, 8)
        if abs(float(np.linalg.norm(vs[i] - vs[j])) - side) < 1e-12
    )
    pls = tuple(
        p for i in range(3) for p in ((np.zeros(3), -e3[i]), (side * e3[i], e3[i]))
    )
    return _vd.HardenedVertexDomain3D(
        replace(base, edge_cuts=edge_cuts), None, 0.5,
        lambda pts: _box_signed_distance(pts, lo, hi), vs, es, pls, metadata,
    )

def wrap_cube_hardened_domain(
    p_coarse: int = 10,
    edge_cuts: tuple[float, ...] = (0.0, 0.04, 0.20, 0.55, 1.0),
    near_vertex_distance: float = 1e-5,
) -> _vd.HardenedVertexDomain3D:
    """Wrap the 3D unit cube ``[0, 1]^3`` with exact signed-distance metadata."""
    return _wrap_box_domain(
        _vd.make_recursive_cube_domain(p_coarse, near_vertex_distance), 1.0,
        edge_cuts, {"geometry": "3d_cube_vertex", "side": 1.0},
    )

def wrap_ball_octant_hardened_domain(
    p_coarse: int = 10,
    edge_cuts: tuple[float, ...] = (0.0, 0.04, 0.20, 0.55, 1.0),
    near_vertex_distance: float = 1e-5,
) -> _vd.HardenedVertexDomain3D:
    """Wrap the 3D curved unit ball octant with exact signed-distance metadata."""
    dom = replace(
        _vd.make_recursive_ball_octant_domain(p_coarse, near_vertex_distance),
        edge_cuts=edge_cuts,
    )

    def _osd(pts):
        p = np.atleast_2d(np.asarray(pts, float))
        dpl, dsp = np.max(-p, -1), np.linalg.norm(p, axis=-1) - 1.0
        pp = np.maximum(p, 0.0)
        rp = np.linalg.norm(pp, axis=-1, keepdims=True)
        proj = np.where(rp > 1.0, pp / np.maximum(rp, 1e-30), pp)
        d_out = np.linalg.norm(p - proj, axis=-1)
        return np.where((dpl <= 0) & (dsp <= 0), np.maximum(dpl, dsp), d_out)

    vs = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float)
    es = tuple((vs[0].copy(), vs[i].copy()) for i in (1, 2, 3))
    return _vd.HardenedVertexDomain3D(
        dom, None, 0.5, _osd, vs, es,
        tuple((np.zeros(3), -np.eye(3)[i]) for i in range(3)),
        {"geometry": "3d_ball_octant", "radius": 1.0},
    )

def wrap_fichera_hardened_domain(
    p_coarse_small: int = 8, p_coarse_large: int = 10,
    edge_cuts: tuple[float, ...] = (0.0, 0.04, 0.20, 0.55, 1.0),
    near_vertex_distance: float = 1e-5,
) -> _vd.HardenedVertexDomain3D:
    """Wrap the 3D Fichera corner ``[-0.5, 0.5]^3 \\ [0, 0.5]^3`` with distance."""
    dom = replace(
        _vd.make_recursive_fichera_domain(
            p_coarse_small, p_coarse_large, near_vertex_distance,
        ),
        edge_cuts=edge_cuts,
    )
    lb, hb, lc, hc = np.full(3, -0.5), np.full(3, 0.5), np.zeros(3), np.full(3, 0.5)
    slos = [
        np.array([-0.5 + 0.5 * i, -0.5 + 0.5 * j, -0.5 + 0.5 * k])
        for i in (0, 1) for j in (0, 1) for k in (0, 1) if i + j + k < 3
    ]

    def _fsd(pts):
        p = np.atleast_2d(np.asarray(pts, float))
        sb, sc = _box_signed_distance(p, lb, hb), _box_signed_distance(p, lc, hc)
        ds = [np.maximum(_box_signed_distance(p, s, s + 0.5), 0.0) for s in slos]
        return np.where(
            (sb <= 0.0) & (sc >= 0.0), np.maximum(sb, -sc), np.min(ds, 0),
        )

    e3 = np.eye(3)
    rv = np.array([
        [0, 0, 0], [0.5, 0, 0], [0, 0.5, 0], [0, 0, 0.5], [-0.5, -0.5, -0.5],
    ], float)
    es = (
        tuple((np.zeros(3), 0.5 * e3[i]) for i in range(3))
        + tuple(
            (np.full(3, -0.5), np.full(3, -0.5) + e3[i]) for i in range(3)
        )
    )
    pls = (
        tuple((np.zeros(3), e3[i]) for i in range(3))
        + tuple((-0.5 * e3[i], -e3[i]) for i in range(3))
    )
    return _vd.HardenedVertexDomain3D(
        dom, None, 0.25, _fsd, rv, es, pls, {"geometry": "3d_fichera_corner"},
    )

def wrap_multipatch_box_hardened_domain(
    n_edge_segs: int = 1, p_coarse: int = 6,
    edge_cuts: tuple[float, ...] = (0.0, 0.125, 0.5, 1.0),
    near_vertex_distance: float = 1e-5,
) -> _vd.HardenedVertexDomain3D:
    """Wrap the sparse multi-patch 3D box ``[0, L]^3`` with exact distance."""
    from .vertex_solver import compute_localized_window_sparsity

    base = _vd.make_recursive_multipatch_box_domain(
        n_edge_segs, p_coarse, near_vertex_distance,
    )
    dom = replace(base, edge_cuts=edge_cuts)
    side = 1.0 + 0.5 * n_edge_segs
    meta = {
        "geometry": dom.name, "n_edge_segs": n_edge_segs, "box_side": side,
        "sparsity_p5": compute_localized_window_sparsity(dom, p_shell=5),
    }
    return _wrap_box_domain(base, side, edge_cuts, meta)

TARGET_DISTANCE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("1e-6h_to_1e-5h", 1e-6, 1e-5), ("1e-5h_to_1e-4h", 1e-5, 1e-4),
    ("1e-4h_to_1e-2h", 1e-4, 1e-2), ("1e-2h_to_1h", 1e-2, 1.0),
)

def _place_exterior_source_at_distance(hdom, base_pt, direction, target_dist: float):
    dh = _unit(direction)

    def _sd(t):
        return float(hdom.signed_distance_fn((base_pt + t * dh)[None, :])[0])

    t0, t1 = 0.0, max(target_dist * 1.5, 1e-3)
    while _sd(t1) < target_dist and t1 <= 1e4:
        t1 *= 2.0
    for _ in range(52):
        tm = 0.5 * (t0 + t1)
        t0, t1 = (tm, t1) if _sd(tm) < target_dist else (t0, tm)
    return base_pt + 0.5 * (t0 + t1) * dh

def make_five_exterior_sources(
    hdom: _vd.HardenedVertexDomain3D,
) -> list[dict[str, Any]]:
    """Construct 5 distinct exterior point sources including one at ``0.5 h``."""
    h, ctr, v0 = hdom.h_patch, hdom.domain.interior_target, hdom.anchor_vertices[0]
    ov0 = v0 - ctr if float(np.linalg.norm(v0 - ctr)) >= 1e-12 else np.ones(3)
    if "fichera" in hdom.domain.name:
        specs = [
            ("near_0.5h_reentrant", [0, 0, 0], [1, 0.9, 1.1], 0.5 * h),
            ("near_0.9h_face", [-0.5, -0.1, 0.1], [-1, 0.15, -0.1], 0.9 * h),
            ("mid_1.3h_edge", [0.25, 0, 0], [0.2, 1, 0.85], 1.3 * h),
            ("mid_2.0h_corner", [-0.5, -0.5, -0.5], [-1, -0.8, -0.9], 2.0 * h),
            ("far_3.5h_diag", [0.5, -0.2, -0.2], [1, 0.6, -0.7], 3.5 * h),
        ]
    elif "ball_octant" in hdom.domain.name:
        specs = [
            ("near_0.5h_origin", [0, 0, 0], [-1, -0.85, -0.95], 0.5 * h),
            ("near_0.9h_curved", [0.58, 0.58, 0.58], [0.6, 0.55, 0.58], 0.9 * h),
            ("mid_1.3h_edge", [0.5, 0, 0], [0.1, -1, -0.8], 1.3 * h),
            ("mid_2.0h_axis", [1, 0, 0], [1, -0.4, 0.35], 2.0 * h),
            ("far_3.5h_diag", [0, 0, 0], [-0.7, 0.4, -1], 3.5 * h),
        ]
    else:
        em = 0.5 * (hdom.edge_segments[0][0] + hdom.edge_segments[0][1])
        pf0, nf0 = hdom.face_planes[0]
        pf1, nf1 = hdom.face_planes[min(1, len(hdom.face_planes) - 1)]
        _, nf2 = hdom.face_planes[min(2, len(hdom.face_planes) - 1)]
        vl = hdom.anchor_vertices[-1]
        specs = [
            ("near_0.5h_vertex", v0, ov0, 0.5 * h),
            ("near_0.9h_face", 0.5 * (pf0 + ctr), nf0, 0.9 * h),
            ("mid_1.3h_edge", em, em - ctr, 1.3 * h),
            ("mid_2.0h_face2", 0.5 * (pf1 + ctr), nf1 + 0.3 * nf2, 2.0 * h),
            ("far_3.5h_opp", vl, vl - ctr, 3.5 * h),
        ]
    out = []
    for name, bp, dv, td in specs:
        c = _place_exterior_source_at_distance(
            hdom, np.asarray(bp, float), np.asarray(dv, float), float(td),
        )
        ad = float(hdom.signed_distance_fn(c[None, :])[0])
        out.append({
            "name": name, "coord": c, "dist_to_boundary": ad, "dist_over_h": ad / h,
        })
    return out

def sample_stratified_interior_targets(
    hdom: _vd.HardenedVertexDomain3D, n_per_band: int = 30, seed: int = 20261226,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Sample deterministic random interior targets stratified across log bands."""
    rng, h = np.random.default_rng(seed), hdom.h_patch
    ctr, vs, es = (
        hdom.domain.interior_target.copy(), hdom.anchor_vertices, hdom.edge_segments,
    )
    ug, vg = np.meshgrid(
        np.linspace(0.08, 0.92, 5), np.linspace(0.08, 0.92, 5), indexing="ij",
    )
    evs = [f.eval_fn(ug, vg) for cl in hdom.domain.clusters for f in cl.faces]
    bpts = np.vstack([e[0].reshape(-1, 3) for e in evs])
    bnrms = np.vstack([e[1].reshape(-1, 3) for e in evs])

    def _ref(anc, idir, dg):
        dh = _unit(idir)

        def _sd(t):
            return float(hdom.signed_distance_fn((anc + t * dh)[None, :])[0])

        tp = max(1e-10 * h, 0.25 * dg)
        if (sdp := _sd(tp)) >= 0.0:
            return None
        t0, t1, pd = 0.0, max(dg, tp), -sdp
        for _ in range(24):
            if (sh := _sd(t1)) >= 0.0:
                return None
            if -sh >= dg:
                break
            if -sh <= pd * 1.02 and t1 > 4.0 * dg:
                return None
            pd, t1 = -sh, t1 * 1.8
        else:
            if -_sd(t1) < dg:
                return None
        for _ in range(44):
            tm = 0.5 * (t0 + t1)
            if (sm := _sd(tm)) >= 0.0:
                return None
            t0, t1 = (tm, t1) if -sm < dg else (t0, tm)
        pt = anc + 0.5 * (t0 + t1) * dh
        sf = float(hdom.signed_distance_fn(pt[None, :])[0])
        return (pt, -sf) if sf < 0.0 else None

    apts, adists, abands = [], [], []
    mcd = -float(hdom.signed_distance_fn(ctr[None, :])[0])
    for bn, lf, hf in TARGET_DISTANCE_BANDS:
        d0, d1 = lf * h, min(hf * h, 0.96 * mcd)
        d1 = max(d0 * 1.2, 0.95 * mcd) if d1 <= d0 * 1.05 else d1
        cnt = att = 0
        while cnt < n_per_band and att < n_per_band * 80:
            att += 1
            dg = math.exp(rng.uniform(math.log(d0), math.log(d1)))
            if (mode := cnt % 3) == 0:
                anc = vs[int(rng.integers(0, len(vs)))]
                inw = (ctr - anc) + rng.standard_normal(3) * (
                    0.25 * float(np.linalg.norm(ctr - anc))
                )
            elif mode == 1:
                ea, eb = es[int(rng.integers(0, len(es)))]
                se = float(rng.uniform(0.08, 0.92))
                anc = (1.0 - se) * ea + se * eb
                inw = (ctr - anc) + rng.standard_normal(3) * (
                    0.20 * float(np.linalg.norm(ctr - anc))
                )
            else:
                bi = int(rng.integers(0, len(bpts)))
                anc, inw = bpts[bi], -bnrms[bi] + 0.15 * rng.standard_normal(3)
            res = _ref(anc, inw, dg)
            if res is not None and d0 * 0.85 <= res[1] <= hf * h * 1.05:
                apts.append(res[0])
                adists.append(res[1])
                abands.append(bn)
                cnt += 1
        while cnt < n_per_band:
            anc = vs[cnt % len(vs)]
            dg = math.exp(rng.uniform(math.log(d0), math.log(d1)))
            res = _ref(anc, ctr - anc, dg)
            apts.append(res[0] if res is not None else ctr.copy())
            adists.append(res[1] if res is not None else mcd)
            abands.append(bn)
            cnt += 1
    return np.vstack(apts), np.array(adists, float), abands
