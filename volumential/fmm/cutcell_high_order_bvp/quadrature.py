# SPDX-License-Identifier: MIT
"""3D cut-cell clipped-face, near-singular plain-face, and curved-cap quadrature."""

from __future__ import annotations

import itertools
import math
import warnings
from dataclasses import dataclass

import numpy as np

from volumential.fmm._cutcell_core import basis as _cb, sinh_duffy as _sd
from volumential.fmm.cutcell_high_order_bvp._quad_2d import _quad_2d_implicit_domain
from volumential.fmm.cutcell_high_order_bvp.closest_point import (
    _closest_point_on_surface,
)
from volumential.fmm.cutcell_high_order_bvp.domains import SmoothDomain3D


def _empty_pnw() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.empty((0, 3)), np.empty((0, 3)), np.empty(0)

def _stack_pnw(ps, ns, ws) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return (np.vstack(ps), np.vstack(ns), np.concatenate(ws)) if ws else _empty_pnw()

def _face_pnw(axis: int, fc: float, side: int, uq, vq, wq):
    if len(wq) == 0:
        return _empty_pnw()
    pts = _sd._assemble_3d_points(axis, fc, uq, vq)
    nrm = np.zeros_like(pts)
    nrm[:, axis] = float(side)
    return pts, nrm, wq

def _face_quadrature(
    box_min: np.ndarray, box_max: np.ndarray, axis: int, side: int,
    domain: SmoothDomain3D, region_sign: float, ng: int, *,
    target: np.ndarray | None = None, sinh_n_per: int = 14,
    max_depth_2d: int = 6, hit_max_depth: list[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    oth = [d for d in range(3) if d != axis]
    fc = float(box_min[axis] if side < 0 else box_max[axis])
    u0, u1 = float(box_min[oth[0]]), float(box_max[oth[0]])
    v0, v1 = float(box_min[oth[1]]), float(box_max[oth[1]])
    sc: tuple[float, float, float] | None = None
    if target is not None:
        ut, vt = float(target[oth[0]]), float(target[oth[1]])
        dp = abs(float(target[axis]) - fc)
        du, dv = max(u0 - ut, 0.0, ut - u1), max(v0 - vt, 0.0, vt - v1)
        if math.sqrt(du * du + dv * dv + dp * dp) < (
            1.6 * math.hypot(u1 - u0, v1 - v0)
        ):
            sc = (ut, vt, dp)
    def _psi(u, v):
        return region_sign * domain.phi(_sd._assemble_3d_points(axis, fc, u, v))
    def _gpsi(u, v):
        g = region_sign * domain.grad_phi(_sd._assemble_3d_points(axis, fc, u, v))
        return g[:, oth[0]], g[:, oth[1]]
    uq, vq, wq = _quad_2d_implicit_domain(
        [(_psi, _gpsi)], u0, u1, v0, v1, ng=ng, sinh_center=sc,
        sinh_n_per=sinh_n_per, max_depth=max_depth_2d, hit_max_depth=hit_max_depth,
    )
    return _face_pnw(axis, fc, side, uq, vq, wq)

def _plain_face_quadrature_near(
    target: np.ndarray, box_min: np.ndarray, box_max: np.ndarray,
    axis: int, side: int, ng: int, *, sinh_n_per: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    oth = [d for d in range(3) if d != axis]
    fc = float(box_min[axis] if side < 0 else box_max[axis])
    uq, vq, wq = _sd._unclipped_rect_quad(
        float(box_min[oth[0]]), float(box_max[oth[0]]),
        float(box_min[oth[1]]), float(box_max[oth[1]]), ng,
        (
            float(target[oth[0]]), float(target[oth[1]]),
            abs(float(target[axis]) - fc),
        ),
        sinh_n_per=sinh_n_per, far_mult=1.25,
    )
    return _face_pnw(axis, fc, side, uq, vq, wq)

def _curved_cap_quadrature(
    box_min: np.ndarray, box_max: np.ndarray, domain: SmoothDomain3D, ng: int, *,
    target: np.ndarray | None = None, sinh_n_per: int = 14, depth: int = 0,
    max_depth: int = 4, max_depth_2d: int = 6, root_max: np.ndarray | None = None,
    unresolved_out: list | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rmax = box_max if root_max is None else root_max
    g1 = [np.linspace(box_min[d], box_max[d], 4) for d in range(3)]
    spts = np.stack([a.ravel() for a in np.meshgrid(*g1, indexing="ij")], axis=1)
    vals, grads = domain.phi(spts), domain.grad_phi(spts)
    gmax = float(np.max(np.linalg.norm(grads, axis=1)))
    step = 0.5 * float(np.linalg.norm(box_max - box_min)) / 3.0
    mgn = 1.6 * gmax * step + 1e-14 * max(float(np.max(np.abs(vals))), gmax * step)
    if np.all(vals > mgn) or np.all(vals < -mgn):
        return _empty_pnw()
    bax, bsc = -1, -1.0
    for ax in range(3):
        ga = grads[:, ax]
        if (np.all(ga > 0.0) or np.all(ga < 0.0)) and (
            sc := float(np.min(np.abs(ga)) / (gmax + 1e-300))
        ) > bsc:
            bax, bsc = ax, sc
    needs = bax < 0 or bsc < 0.25
    if needs and depth < max_depth:
        mid, pa, na, wa = 0.5 * (box_min + box_max), [], [], []
        for bits in itertools.product((0, 1), repeat=3):
            lo = np.array([box_min[d] if bits[d] == 0 else mid[d] for d in range(3)])
            hi = np.array([mid[d] if bits[d] == 0 else box_max[d] for d in range(3)])
            pq, nq, wq = _curved_cap_quadrature(
                lo, hi, domain, ng, target=target, sinh_n_per=sinh_n_per,
                depth=depth + 1, max_depth=max_depth, max_depth_2d=max_depth_2d,
                root_max=rmax, unresolved_out=unresolved_out,
            )
            if len(wq):
                pa.append(pq)
                na.append(nq)
                wa.append(wq)
        return _stack_pnw(pa, na, wa)
    if bax < 0:
        bax = int(np.argmax(np.mean(np.abs(grads), axis=0)))
    inc, oth = float(np.mean(grads[:, bax])) > 0.0, [d for d in range(3) if d != bax]
    w0, w1 = float(box_min[bax]), float(box_max[bax])
    u0, u1 = float(box_min[oth[0]]), float(box_max[oth[0]])
    v0, v1 = float(box_min[oth[1]]), float(box_max[oth[1]])
    slo, shi, rmax_a = ((-1.0, 1.0) if inc else (1.0, -1.0)) + (float(rmax[bax]),)
    int_hi = w1 < rmax_a - 1e-14 * max(w1 - w0, abs(w1), abs(rmax_a))
    eps_hi = 1e-13 * (w1 - w0) if int_hi else 0.0
    def _pc(sgn: float, wv: float):
        return (
            lambda u, v: sgn * domain.phi(_sd._assemble_3d_points(bax, wv, u, v)),
            lambda u, v: (
                (g := sgn * domain.grad_phi(_sd._assemble_3d_points(bax, wv, u, v)))
                [:, oth[0]], g[:, oth[1]],
            ),
        )
    sc_c: tuple[float, float, float] | None = None
    if target is not None:
        dbox = float(_cb._box_dist(target, box_min, box_max))
        diam = float(np.linalg.norm(box_max - box_min))
        if dbox < 1.6 * diam:
            ys, ds = _closest_point_on_surface(target, domain, box_min, box_max)
            gy = domain.grad_phi(ys[None])[0]
            ct = max(
                abs(float(gy[bax])) / max(float(np.linalg.norm(gy)), 1e-30), 0.25
            )
            sc_c = (float(ys[oth[0]]), float(ys[oth[1]]),
                    max(ds * ct, 0.5 * dbox, 1e-12 * diam))
    uq, vq, wq = _quad_2d_implicit_domain(
        [_pc(slo, w0), _pc(shi, w1 - eps_hi)], u0, u1, v0, v1, ng=ng,
        sinh_center=sc_c, sinh_n_per=sinh_n_per, max_depth=max_depth_2d,
    )
    if len(wq) == 0:
        return _empty_pnw()
    wr = _sd._solve_1d_root_indexed(
        lambda i, ww: domain.phi(_sd._assemble_3d_points(bax, ww, uq[i], vq[i])),
        lambda i, ww: domain.grad_phi(
            _sd._assemble_3d_points(bax, ww, uq[i], vq[i])
        )[:, bax],
        np.full(len(uq), w0), np.full(len(uq), w1),
    )
    if int_hi:
        if not np.any(keep := wr < w1 - 1e-13 * (w1 - w0)):
            return _empty_pnw()
        uq, vq, wq, wr = uq[keep], vq[keep], wq[keep], wr[keep]
    pts = _sd._assemble_3d_points(bax, wr, uq, vq)
    gs = domain.grad_phi(pts)
    gm = np.linalg.norm(gs, axis=1)
    nrm = gs / np.maximum(gm[:, None], 1e-300)
    sw = wq * (gm / np.maximum(np.abs(gs[:, bax]), 1e-300))
    if needs and unresolved_out is not None:
        unresolved_out.append((box_min.copy(), box_max.copy(), pts, nrm, sw))
        return _empty_pnw()
    return pts, nrm, sw

@dataclass(frozen=True)
class CutCellBoundaryQuadrature:
    """High-order surface quadrature for ``partial K_in`` and ``partial K_ext``."""

    box_center: np.ndarray
    box_width: float
    in_face_points: np.ndarray
    in_face_normals: np.ndarray
    in_face_weights: np.ndarray
    ext_face_points: np.ndarray
    ext_face_normals: np.ndarray
    ext_face_weights: np.ndarray
    cap_points: np.ndarray
    cap_normals: np.ndarray
    cap_weights: np.ndarray
    volume_fraction: float
    interior_centroid: np.ndarray
    exterior_centroid: np.ndarray
    mean_normal: np.ndarray
    in_faces_by_side: tuple[
        tuple[int, int, np.ndarray, np.ndarray, np.ndarray], ...
    ] = ()
    ext_faces_by_side: tuple[
        tuple[int, int, np.ndarray, np.ndarray, np.ndarray], ...
    ] = ()
    divergence_defect: float = 0.0

def build_cutcell_boundary_quadrature(
    box_center: np.ndarray | tuple[float, float, float], box_width: float,
    domain: SmoothDomain3D, *, quad_order: int = 10,
    face_quad_order: int | None = None, cap_quad_order: int | None = None,
    warn_on_defect: bool = True,
) -> CutCellBoundaryQuadrature:
    """Build boundary quadrature for ``partial K_in`` and ``partial K_ext``."""
    c, h = np.asarray(box_center, float), float(box_width)
    bmin, bmax = c - 0.5 * h, c + 0.5 * h
    ngf = int(quad_order if face_quad_order is None else face_quad_order)
    ngc = int(quad_order if cap_quad_order is None else cap_quad_order)
    def _side(rsgn: float, nf: int, md2: int):
        ps, ns, ws, fl, hit = [], [], [], [], [False]
        for ax in range(3):
            for s in (-1, 1):
                p, n, w = _face_quadrature(
                    bmin, bmax, ax, s, domain, rsgn, nf, max_depth_2d=md2,
                    hit_max_depth=hit if rsgn < 0.0 else None,
                )
                if len(w):
                    ps.append(p)
                    ns.append(n)
                    ws.append(w)
                    fl.append((ax, s, p, n, w))
        return (*_stack_pnw(ps, ns, ws), fl, hit[0])
    def _ddef(iw, inn, cw, cn) -> float:
        s = (np.sum(iw[:, None] * inn, 0) if len(iw) else np.zeros(3)) + (
            np.sum(cw[:, None] * cn, 0) if len(cw) else np.zeros(3)
        )
        return float(np.linalg.norm(s) / max(h * h, 1e-300))
    ip, inn, iw, ifl, fhit = _side(-1.0, ngf, 6)
    ep, en, ew, efl, _ = _side(+1.0, ngf, 6)
    unres: list = []
    crp, crn, crw = _curved_cap_quadrature(
        bmin, bmax, domain, ngc, max_depth=4, max_depth_2d=6, unresolved_out=unres
    )
    bp, bn, bw = ([crp], [crn], [crw]) if len(crw) else ([], [], [])
    cp, cn, cw = _stack_pnw(
        bp + [x[2] for x in unres], bn + [x[3] for x in unres],
        bw + [x[4] for x in unres],
    ) if unres else (crp, crn, crw)
    ddef, ctol, p1 = _ddef(iw, inn, cw, cn), 1e-9, len(iw) + len(cw)
    if ddef > ctol and p1 <= 160_000 and len(unres) <= 24:
        if unres and ngc >= 16 and ngf >= 16 and not fhit:
            rp, rn, rw = list(bp), list(bn), list(bw)
            for lol, hil, _, _, _ in unres:
                pq, nq, wq = _curved_cap_quadrature(
                    lol, hil, domain, ngc, max_depth=1, max_depth_2d=8, root_max=bmax
                )
                if len(wq):
                    rp.append(pq)
                    rn.append(nq)
                    rw.append(wq)
            ccp, ccn, ccw = _stack_pnw(rp, rn, rw)
            if (cd := _ddef(iw, inn, ccw, ccn)) < ddef:
                cp, cn, cw, ddef = ccp, ccn, ccw, cd
        if ddef > ctol and (ngf < 16 or ngc < 16 or fhit or p1 <= 80_000):
            bump = ngf < 16 or ngc < 16 or p1 <= 80_000
            rnf = max(ngf + 8, 20) if bump else ngf
            rnc = max(ngc + 8, 20) if bump else ngc
            md2, md3 = (10 if (fhit or unres) else 6), (5 if unres else 4)
            needf = fhit or (rnf != ngf)
            cip, cin, ciw, cifl, _ = (
                _side(-1.0, rnf, md2) if needf else (ip, inn, iw, ifl, False)
            )
            ccp, ccn, ccw = _curved_cap_quadrature(
                bmin, bmax, domain, rnc, max_depth=md3, max_depth_2d=md2
            )
            if (cd := _ddef(ciw, cin, ccw, ccn)) < ddef:
                ip, inn, iw, ifl = cip, cin, ciw, cifl
                cp, cn, cw, ddef = ccp, ccn, ccw, cd
                if needf:
                    ep, en, ew, efl, _ = _side(+1.0, rnf, md2)
    if warn_on_defect and ddef > ctol:
        warnings.warn(
            f"Cut-cell closure defect divergence_defect={ddef:.2e} > {ctol:.1e} "
            f"on box {tuple(round(float(v), 4) for v in c)} (h={h:.4g}).",
            UserWarning, stacklevel=2,
        )
    vb = h**3
    if len(iw) + len(cw):
        bp_, bn_, bw_ = _stack_pnw(
            [a for a, w in ((ip, iw), (cp, cw)) if len(w)],
            [a for a, w in ((inn, iw), (cn, cw)) if len(w)],
            [w for w in (iw, cw) if len(w)],
        )
        p0 = np.mean(cp, axis=0) if len(cw) else c
        rel = bp_ - p0[None]
        vi = max(0.0, min(vb, float(np.sum(bw_ * np.sum(rel * bn_, 1)) / 3.0)))
        th = vi / vb
        ci = p0 + 0.5 * np.sum(bw_[:, None] * rel * rel * bn_, 0) / vi if (
            vi > 1e-18 * vb
        ) else p0.copy()
    else:
        vi, th, ci = 0.0, 0.0, c.copy()
    ve = max(0.0, vb - vi)
    ce = (vb * c - vi * ci) / ve if ve > 1e-18 * vb else c.copy()
    na = np.sum(cw[:, None] * cn, 0) if len(cw) else np.zeros(3)
    mn = (
        na / nm if (len(cw) and (nm := float(np.linalg.norm(na))) > 1e-15)
        else domain.outward_normal(c[None])[0]
    )
    return CutCellBoundaryQuadrature(
        c.copy(), h, ip, inn, iw, ep, en, ew, cp, cn, cw, float(th), ci, ce, mn,
        tuple(ifl), tuple(efl), ddef,
    )
