# SPDX-License-Identifier: MIT
"""Multi-constraint 2D implicit-domain quadrature with composite-sinh clustering."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm._cutcell_core import basis as _cb, sinh_duffy as _sd


if TYPE_CHECKING:
    from collections.abc import Callable

_UNIT_5_UF, _UNIT_5_VF = _cb._UNIT_5_UF, _cb._UNIT_5_VF

def _is_unimodal_axis(
    gu: np.ndarray, gv: np.ndarray, *, axis: int
) -> tuple[bool, float]:
    dgu, dgv = np.diff(gu.reshape(5, 5), axis=0), np.diff(gv.reshape(5, 5), axis=1)
    td = dgu if axis == 0 else dgv
    if not (np.all(td > 0.0) or np.all(td < 0.0)):
        return False, 0.0
    mnd, mxd = float(np.min(np.abs(td))), float(np.max(np.abs(td)))
    mxd2 = max(float(np.max(np.abs(dgu))), float(np.max(np.abs(dgv))), 1e-30)
    if (
        mxd <= 1e-12 * max(float(np.max(np.hypot(gu, gv))), 1e-300)
        or mnd <= 0.20 * mxd or mnd <= 0.15 * mxd2
    ):
        return False, 0.0
    return True, (1.0 if float(np.mean(td)) > 0.0 else -1.0)

def _make_v_ext_fn(g_loc, s2: float, vlo: float, vhi: float):
    cache: list[tuple[np.ndarray, np.ndarray]] = []
    def _v_ext(uu: np.ndarray) -> np.ndarray:
        if cache and np.array_equal(cache[0][0], uu):
            return cache[0][1]
        n, pos = len(uu), s2 > 0.0
        gv0, gv1 = g_loc(uu, np.full(n, vlo))[1], g_loc(uu, np.full(n, vhi))[1]
        ve = np.where(
            (gv0 >= 0) if pos else (gv0 <= 0), vlo,
            np.where((gv1 <= 0) if pos else (gv1 >= 0), vhi, 0.5 * (vlo + vhi)),
        )
        mid = ((gv0 < 0) & (gv1 > 0)) if pos else ((gv0 > 0) & (gv1 < 0))
        if np.any(mid):
            um = uu[mid]
            ve[mid] = _sd._solve_1d_root_secant_2d(
                lambda ua, vv, g=g_loc: g(ua, vv)[1], um,
                np.full(len(um), vlo), np.full(len(um), vhi), tol=1e-9, max_iter=16,
            )
        cache[:] = [(uu.copy(), ve)]
        return ve
    return _v_ext

def _root_along_v(fn, gfn, u_sub: np.ndarray, lo, hi) -> np.ndarray:
    la = np.full(len(u_sub), lo) if isinstance(lo, float) else lo
    ha = np.full(len(u_sub), hi) if isinstance(hi, float) else hi
    return _sd._solve_1d_root_indexed(
        lambda i, vv, uu=u_sub, f=fn: f(uu[i], vv),
        lambda i, vv, uu=u_sub, g=gfn: g(uu[i], vv)[1], la, ha,
    )

def _quad_2d_implicit_domain(
    psi_list: list[tuple[
        Callable[[np.ndarray, np.ndarray], np.ndarray],
        Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
    ]],
    u0: float, u1: float, v0: float, v1: float, *,
    ng: int = 10, sinh_center: tuple[float, float, float] | None = None,
    sinh_n_per: int = 14, depth: int = 0, max_depth: int = 6,
    hit_max_depth: list[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    uf, vf = u0 + (u1 - u0) * _UNIT_5_UF, v0 + (v1 - v0) * _UNIT_5_VF
    active, dstep, e0 = [], 0.5 * math.hypot(u1 - u0, v1 - v0) / 4.0, np.empty(0)
    for fn, gfn in psi_list:
        vals, (gu, gv) = fn(uf, vf), gfn(uf, vf)
        gmax, vmax = float(np.max(np.hypot(gu, gv))), float(np.max(np.abs(vals)))
        if gmax * dstep <= 1e-14 * max(vmax, 1e-300):
            if float(np.mean(vals)) < -1e-15 * max(vmax, 1e-300):
                return e0, e0, e0
            continue
        hc = all(bool(np.any(c)) for c in (gu > 0, gu < 0, gv > 0, gv < 0))
        mgn = (3.0 if hc else 1.6) * gmax * dstep + 1e-14 * max(vmax, gmax * dstep)
        if np.all(vals < -mgn):
            return e0, e0, e0
        if not np.all(vals > mgn):
            active.append((fn, gfn, vals, gu, gv))
    if not active:
        return _sd._unclipped_rect_quad(
            u0, u1, v0, v1, ng, sinh_center, sinh_n_per=sinh_n_per, far_mult=1.5
        )
    def _mono(g, gn) -> bool:
        return (bool(np.all(g > 0)) or bool(np.all(g < 0))) and (
            float(np.min(np.abs(g))) > 0.15 * float(np.max(gn) + 1e-30)
        )
    mvf = [_mono(gv, np.hypot(gu, gv)) for _, _, _, gu, gv in active]
    muf = [_mono(gu, np.hypot(gu, gv)) for _, _, _, gu, gv in active]
    mv, mu = all(mvf), all(muf)
    uv = [(True, 0.0) if m else _is_unimodal_axis(gu, gv, axis=1)
          for m, (_, _, _, gu, gv) in zip(mvf, active, strict=True)]
    uu = [(True, 0.0) if m else _is_unimodal_axis(gu, gv, axis=0)
          for m, (_, _, _, gu, gv) in zip(muf, active, strict=True)]
    au = (depth >= 1 or max_depth == 0) and not mv and not mu
    cuv, cuu = au and all(ok for ok, _ in uv), au and all(ok for ok, _ in uu)
    if not (mv or mu or cuv or cuu):
        if depth < max_depth:
            um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
            pts = [
                _quad_2d_implicit_domain(
                    psi_list, ua, ub, va, vb, ng=ng, sinh_center=sinh_center,
                    sinh_n_per=sinh_n_per, depth=depth + 1, max_depth=max_depth,
                    hit_max_depth=hit_max_depth,
                )
                for ua, ub in ((u0, um), (um, u1))
                for va, vb in ((v0, vm), (vm, v1))
            ]
            ne = [p for p in pts if len(p[2]) > 0]
            return tuple(  # type: ignore[return-value]
                np.concatenate([p[k] for p in ne]) for k in range(3)
            ) if ne else (e0, e0, e0)
        if hit_max_depth is not None:
            hit_max_depth[0] = True
    def _sc_m(i):
        return min(
            float(np.min(np.abs(a[3 + i])) / (np.max(np.hypot(a[3], a[4])) + 1e-30))
            for a in active
        )
    def _sc_u(i):
        return min(
            float(np.min(np.abs(np.diff(a[3 + i].reshape(5, 5), axis=i))))
            for a in active
        )
    swap = (
        ((not mv and mu) or (mv and mu and _sc_m(0) > _sc_m(1))) if (mv or mu)
        else (((not cuv and cuu) or (cuv and cuu and _sc_u(0) > _sc_u(1)))
              if (cuv or cuu) else False)
    )
    if swap:
        swp = [
            (
                lambda a, b, f=fn: f(b, a),
                lambda a, b, g=gfn: (g(b, a)[1], g(b, a)[0]),
            )
            for fn, gfn in psi_list
        ]
        sc = sinh_center
        scs = (sc[1], sc[0], sc[2]) if sc else None
        uq, vq, wq = _quad_2d_implicit_domain(
            swp, v0, v1, u0, u1, ng=ng, sinh_center=scs, sinh_n_per=sinh_n_per,
            depth=depth, max_depth=max_depth, hit_max_depth=hit_max_depth,
        )
        return vq, uq, wq
    s2l = [uv[i][1] if (cuv and uv[i][0]) else 0.0 for i in range(len(active))]
    bu, trs, vfns = [u0, u1], [], []
    for ic, (fn, gfn, _, _, _) in enumerate(active):
        for ve in (v0, v1):
            bu.extend(_sd._find_1d_roots_with_extrema_vec(
                lambda xs, f=fn, v=ve: f(xs, np.full_like(xs, v)),
                lambda xs, g=gfn, v=ve: g(xs, np.full_like(xs, v))[0], u0, u1,
            ))
        if (s2 := s2l[ic]) == 0.0:
            vfns.append(None)
            continue
        vfn, xsc = _make_v_ext_fn(gfn, s2, v0, v1), np.linspace(u0, u1, 13)
        vfns.append(vfn)
        for ve in (v0, v1):
            gve = gfn(xsc, np.full_like(xsc, ve))[1]
            if len(sce := np.nonzero(gve[:-1] * gve[1:] < 0.0)[0]):
                rc = _sd._solve_1d_root_secant_vec(
                    lambda u, g=gfn, v=ve: g(u, np.full_like(u, v))[1],
                    xsc[sce], xsc[sce + 1], tol=1e-9, max_iter=16,
                )
                bu.extend(float(r) for r in rc if u0 < r < u1)
        hr = fn(xsc, vfn(xsc))
        hsp = float(np.max(hr) - np.min(hr))
        if hsp > 1e-12 * max(float(np.max(np.abs(hr))), 1e-300) and (
            float(np.min(np.abs(hr))) <= 1.5 * hsp
            or bool(np.any(hr[:-1] * hr[1:] <= 0))
        ):
            rtan = _sd._find_1d_roots_with_extrema_vec(
                lambda u, f=fn, vf=vfn: f(u, vf(u)),
                lambda u, g=gfn, vf=vfn: g(u, vf(u))[0], u0, u1,
            )
            bu.extend(rtan)
            trs.extend(rtan)
            nl, nr = abs(float(hr[0])) <= 0.6 * hsp, abs(float(hr[-1])) <= 0.6 * hsp
            if nl or nr:
                dup, dvp = 0.2 * (u1 - u0), 0.25 * (v1 - v0)
                vfe = _make_v_ext_fn(gfn, s2, v0 - dvp, v1 + dvp)
                for uao, ubo in [
                    *((u0 - dup, u0) for _ in range(int(nl))),
                    *((u1, u1 + dup) for _ in range(int(nr))),
                ]:
                    fab = fn(np.array([uao, ubo]), vfe(np.array([uao, ubo])))
                    if float(fab[0]) * float(fab[1]) <= 0.0:
                        trs.append(float(_sd._solve_1d_root_secant_vec(
                            lambda u, f=fn, vf=vfe: f(u, vf(u)),
                            np.array([uao]), np.array([ubo]), tol=1e-10, max_iter=18,
                        )[0]))
    bu.sort()
    uniq = [bu[0]]
    for b in bu[1:]:
        if b - uniq[-1] > 1e-13 * (u1 - u0):
            uniq.append(b)
    uniq[-1] = u1
    tgl, wgl = _cb._cached_leggauss(ng)
    s01, ws01, ttol = 0.5 * (tgl + 1.0), 0.5 * wgl, 1e-11 * (u1 - u0)
    _sinh, usu, vsu, wsu = _sd._sinh_1d_composite_scalar, [], [], []
    for asub, bsub in itertools.pairwise(uniq):
        sp = bsub - asub
        hs = 0.5 * sp
        ltr = max((r for r in trs if asub - hs <= r <= asub + ttol), default=None)
        rtr = min((r for r in trs if bsub - ttol <= r <= bsub + hs), default=None)
        usinh, us, du = False, 0.0, 1.0
        if sinh_center is not None:
            us, vs, dp = sinh_center
            dus, dvs = max(asub - us, 0.0, us - bsub), max(v0 - vs, 0.0, vs - v1)
            dm = math.hypot(sp, v1 - v0)
            if math.sqrt(dus * dus + dvs * dvs + dp * dp) < 1.5 * dm:
                usinh, du = True, max(math.hypot(dvs, dp), 0.5 * dus, 1e-12 * dm)
        def _qs(a_s, b_s, ub, su, _sf=usinh, _us=us, _du=du):
            sa = math.sqrt(max(su * (a_s - ub), 0.0))
            sb = math.sqrt(max(su * (b_s - ub), 0.0))
            if _sf:
                db = su * (_us - ub)
                dm0 = max(db, 0.0)
                ss = math.sqrt(dm0)
                de = _du if db >= 0.0 else math.hypot(_du, -db)
                ds = max(math.sqrt(dm0 + de) - ss, 1e-12 * max(sb - sa, 1e-30))
                sg, wsg = _sinh(sa, sb, ss, ds, n_per=sinh_n_per)
            else:
                sg, wsg = sa + (sb - sa) * s01, (sb - sa) * ws01
            return ub + su * sg * sg, 2.0 * sg * wsg
        if ltr is not None and rtr is not None:
            md = 0.5 * (asub + bsub)
            (ul, wul), (ur, wur) = _qs(asub, md, ltr, 1.0), _qs(bsub, md, rtr, -1.0)
            ug, wu = np.concatenate([ul, ur]), np.concatenate([wul, wur])
        elif ltr is not None:
            ug, wu = _qs(asub, bsub, ltr, 1.0)
        elif rtr is not None:
            ug, wu = _qs(bsub, asub, rtr, -1.0)
        elif usinh:
            ug, wu = _sinh(asub, bsub, us, du, n_per=sinh_n_per)
        else:
            ug, wu = 0.5 * sp * tgl + 0.5 * (asub + bsub), 0.5 * sp * wgl
        nu, ivs = len(ug), [(np.full(len(ug), v0), np.full(len(ug), v1))]
        for ic, (fn, gfn, _, _, gv) in enumerate(active):
            s2, f0, f1 = s2l[ic], fn(ug, np.full(nu, v0)), fn(ug, np.full(nu, v1))
            if s2 == 0.0:
                clo, chi = np.full(nu, v0), np.full(nu, v1)
                if float(np.mean(gv)) > 0.0:
                    if np.any(nd := (f0 < 0) & (f1 > 0)):
                        clo[nd] = _root_along_v(fn, gfn, ug[nd], v0, v1)
                    clo = np.where(f1 <= 0, v1 + 1.0, clo)
                else:
                    if np.any(nd := (f0 > 0) & (f1 < 0)):
                        chi[nd] = _root_along_v(fn, gfn, ug[nd], v0, v1)
                    chi = np.where(f0 <= 0, v0 - 1.0, chi)
                ivs = [(np.maximum(a, clo), np.minimum(b, chi)) for a, b in ivs]
            else:
                vfc = vfns[ic]
                assert vfc is not None
                ve = vfc(ug)
                fe = fn(ug, ve)
                if s2 < 0.0:
                    clo, chi = np.full(nu, v0), np.full(nu, v1)
                    if np.any(nd := (fe > 0) & (f0 < 0)):
                        clo[nd] = _root_along_v(fn, gfn, ug[nd], v0, ve[nd])
                    if np.any(nd := (fe > 0) & (f1 < 0)):
                        chi[nd] = _root_along_v(fn, gfn, ug[nd], ve[nd], v1)
                    clo = np.where(fe <= 0, v1 + 1.0, clo)
                    ivs = [(np.maximum(a, clo), np.minimum(b, chi)) for a, b in ivs]
                elif not np.all(fe >= 0.0):
                    c1h = np.where(fe >= 0, ve, v0 - 1.0)
                    if np.any(nd := (fe < 0) & (f0 > 0)):
                        c1h[nd] = _root_along_v(fn, gfn, ug[nd], v0, ve[nd])
                    c2l = np.where(fe >= 0, ve, v1 + 1.0)
                    if np.any(nd := (fe < 0) & (f1 > 0)):
                        c2l[nd] = _root_along_v(fn, gfn, ug[nd], ve[nd], v1)
                    ev, nivs = 1e-15 * (v1 - v0), []
                    for a, b in ivs:
                        if np.any((h1 := np.minimum(b, c1h)) > a + ev):
                            nivs.append((a, h1))
                        if np.any(b > (l2 := np.maximum(a, c2l)) + ev):
                            nivs.append((l2, b))
                    ivs = nivs
                    if not ivs:
                        break
        for loa, hia in ivs:
            if not np.any(val := hia > loa + 1e-15 * (v1 - v0)):
                continue
            ugv, wuv, lov, hiv = ug[val], wu[val], loa[val], hia[val]
            if usinh and sinh_center is not None:
                us, vs, dp = sinh_center
                ri, vgf, wvf = _sd._sinh_1d_bucketed(
                    lov, hiv, vs, np.hypot(ugv - us, dp), n_per=sinh_n_per
                )
                usu.append(ugv[ri])
                vsu.append(vgf)
                wsu.append(wuv[ri] * wvf)
            else:
                hv = 0.5 * (hiv - lov)[:, None]
                vg2 = hv * tgl[None] + 0.5 * (lov + hiv)[:, None]
                usu.append(np.broadcast_to(ugv[:, None], vg2.shape).ravel())
                vsu.append(vg2.ravel())
                wsu.append((wuv[:, None] * (hv * wgl[None])).ravel())
    if not wsu:
        return e0, e0, e0
    return np.concatenate(usu), np.concatenate(vsu), np.concatenate(wsu)
