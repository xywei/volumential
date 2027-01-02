# SPDX-License-Identifier: MIT
"""Orthogonal Legendre host-box agglomerated polynomial extension fits."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy import array, asarray, concatenate as cat, full, maximum as mx, where
from numpy.linalg import norm

from . import basis as _cb
from .domains import SmoothDomain3D


_a = np.ndarray


nsum = np.sum
zeros = np.zeros
_REG_MODES = frozenset({"none", "tikhonov", "sobolev_h2", "adaptive_degree"})
_BOX_PROBE_27 = _cb._ro(_cb._grid_3d(array([-1.0, 0.0, 1.0])))

def _rel_err(pred, ref) -> float:
    return float(np.max(np.abs(pred - ref)) / max(float(np.max(np.abs(ref))), 1e-30))

@dataclass(frozen=True)
class AgglomeratedExtensionFit:
    """Output of orthogonal Legendre + host-box agglomerated cell extension."""

    monomial_coeffs: _a
    box_center: _a
    box_width: float
    degree: int
    condition_number: float
    n_samples: int
    fit_residual: float
    strategy: str
    host_center: _a
    extension_reg: str = "none"
    effective_degree: int | None = None
    reg_lambda: float = 0.0
    exterior_amplification_bound: float | None = None

    def evaluate(self, pts: _a) -> _a:
        """Evaluate the extended polynomial at physical coordinates ``pts``."""
        s = (np.atleast_2d(asarray(pts, float)) - self.box_center[None]) / (
            0.5 * self.box_width
        )
        return _cb._eval_monomial_3d(self.monomial_coeffs, s)

def _log10_bisect(fn, lo, hi, cap, pred, *, ret_hi):
    while pred(fn(10.0**hi)) and hi < cap:
        hi += 2.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if pred(fn(10.0**mid)) else (lo, mid)
    return 10.0 ** (hi if ret_hi else lo)

def _find_inscribed_host_cube(c, h, domain, int_ctrs):
    if int_ctrs is not None and len(int_ctrs):
        d2 = nsum((int_ctrs - c[None]) ** 2, 1)
        if d2[idx := int(np.argmin(d2))] <= (1.55 * h) ** 2:
            return int_ctrs[idx].copy(), 0.5 * h
    def _in(hc, s):
        pts = hc[None] + s * _BOX_PROBE_27
        g = mx(norm(domain.grad_phi(pts), axis=1), 1e-30)
        return bool(np.all(domain.phi(pts) < -1e-12 * h * g))
    nb = c[None] + h * _BOX_PROBE_27
    d2 = nsum((nb - c[None]) ** 2, 1)
    for oi in np.argsort(d2):
        if 1e-14 * h * h <= d2[oi] <= (1.55 * h) ** 2 and _in(nb[oi], 0.5 * h):
            return nb[oi], 0.5 * h
    cand = c[None] + _cb._grid_3d(np.linspace(-0.75 * h, 0.75 * h, 5))
    cur = cand[int(np.argmin(domain.phi(cand)))].copy()
    for _ in range(10):
        if (gn := float(norm(g := domain.grad_phi(cur[None])[0]))) < 1e-30:
            break
        nxt = cur - 0.14 * h * (g / gn)
        if float(domain.phi(nxt[None])[0]) >= float(domain.phi(cur[None])[0]):
            break
        cur = nxt
    for a in np.linspace(0.0, 1.0, 11):
        hc = (1.0 - a) * c + a * cur
        for sf in (0.5, 0.42, 0.34, 0.27, 0.20, 0.14):
            if _in(hc, sf * h):
                return hc, sf * h
    return cur, 0.14 * h

def _validate_extension_reg_args(ereg, nf, sob, rlam, max_amp):
    if ereg not in _REG_MODES:
        raise ValueError(f"unsupported extension_reg {ereg!r}")
    for nm, v in (("noise_floor", nf), ("sobolev_order", sob),
                  ("reg_lambda", 0.0 if rlam is None else rlam)):
        if v < 0.0 or not math.isfinite(v):
            raise ValueError(f"{nm} must be finite and non-negative")
    if max_amp is not None and (max_amp <= 0.0 or not math.isfinite(max_amp)):
        raise ValueError("max_ext_amp must be finite and positive")

def _solve_reg_lsq(a_mat, sw, rhs, pb, deg, rtol, ereg, nf, sob, rlam, m_amp):
    def _unreg():
        return (*_cb._solve_qr_svd_lsq(a_mat, rhs, rtol), deg, 0.0, None)
    if ereg == "none" or (nf <= 0.0 and rlam is None) or pb is None:
        return _unreg()
    exps, (n_pts, n_modes) = _cb._total_degree_exponents(deg), a_mat.shape
    dtot, dsq = nsum(exps, 1), nsum(exps * exps, 1).astype(float)
    rms_t = (float(m_amp) / 3.0) if m_amp is not None else None
    if ereg == "adaptive_degree":
        best = None
        for qt in range(1, deg + 1):
            m = dtot <= qt
            ul, _, vt, inv_s, cs = _cb._qr_svd_factor(a_mat[:, m], rtol)
            km = ul @ (inv_s[:, None] * (vt @ pb[:, m].T))
            rms_a = float(np.sqrt(np.max(nsum((sw[:, None] * km) ** 2, 0))))
            if rms_t is not None and qt > 1 and rms_a > rms_t:
                break
            best = (qt, cs, rms_a, m, ul, vt, inv_s)
        if best is None:
            return _unreg()
        qb, cond_b, amp_b, m, ul, vt, inv_s = best
        cb, eff_d, csv = zeros(n_modes), qb, vt.T @ (inv_s * (ul.T @ rhs))
        if nf > 0.0:
            lop = (vt.T * inv_s[None]) @ (ul.T * sw[None])
            vb, ds, eff_d = nsum(lop * lop, 1), dtot[m], 1
            for k in range(2, qb + 1):
                if np.any(sh := ds == k):
                    ek = float(nsum(csv[sh] ** 2))
                    wk = max(ek - nf * nf * float(nsum(vb[sh])), 0) / max(ek, 1e-300)
                    csv[sh] *= wk
                    eff_d = k if wk > 0.05 else eff_d
        cb[m] = csv
        return cb, cond_b, eff_d, 0.0, amp_b
    _, cond_raw = _cb._solve_qr_svd_lsq(a_mat, rhs, rtol)
    i0, i1 = np.nonzero(dtot <= 1)[0], np.nonzero(dtot >= 2)[0]
    if not len(i1) or n_pts < len(i0):
        return _unreg()
    d1 = mx(np.abs(pb).max(0), 1.0)[i1] * (
        1.0 if ereg == "tikhonov" else (1 + dsq[i1]) ** (0.5 * sob)
    )
    id1 = 1.0 / mx(d1, 1e-30)
    q0, r0 = np.linalg.qr(a_mat[:, i0], mode="reduced")
    s0 = np.linalg.svd(r0, compute_uv=False)
    if len(s0) < len(i0) or s0[0] <= 0 or s0[-1] <= 1e-12 * s0[0]:
        return _unreg()
    a1 = a_mat[:, i1]
    q0a1, q0r = q0.T @ a1, q0.T @ rhs
    rp = rhs - q0 @ q0r
    u1, s1, vt1, _, _ = _cb._qr_svd_factor((a1 - q0 @ q0a1) * id1[None], rtol)
    if not len(s1) or s1[0] <= 0.0:
        return _unreg()
    s2, utr, scut = s1 * s1, u1.T @ rp, rtol * float(s1[0])
    r0i = np.linalg.solve(r0.T, pb[:, i0].T)
    p0s, p1s = (r0i.T @ q0.T) * sw[None], u1.T * sw[None]
    e1e = ((pb[:, i1] - r0i.T @ q0a1) * id1[None]) @ vt1.T
    r0sq = max(float(np.dot(rp, rp) - np.dot(utr, utr)), 0.0)
    def _fl(lam):
        return where(s1 > scut, s1 / (s2 + lam), 0.0)
    def _rms(lam):
        ksw = p0s + (e1e * _fl(lam)[None]) @ p1s
        return float(np.sqrt(np.max(nsum(ksw * ksw, 1))))
    def _rsq(lam):
        rem = (lam / (s2 + lam)) * utr
        return r0sq if lam <= 0.0 else r0sq + float(np.dot(rem, rem))
    if rlam is not None:
        lam_u = float(rlam)
    else:
        lam_m = (
            _log10_bisect(_rms, -18.0, 2.0, 12.0, lambda v: v > rms_t, ret_hi=True)
            if (rms_t is not None and _rms(0.0) > rms_t) else 0.0
        )
        lam_u, rt = lam_m, r0sq + nf * nf * float(nsum(sw * sw))
        if nf > 0.0 and _rsq(lam_m) < rt:
            lm = math.log10(max(lam_m, 1e-24))
            lam_u = _log10_bisect(
                _rsq, lm, lm + 2.0, 10.0, lambda v: v < rt, ret_hi=False
            )
    c1, coeffs = id1 * (vt1.T @ (_fl(lam_u) * utr)), zeros(n_modes, float)
    coeffs[i0], coeffs[i1] = np.linalg.solve(r0, q0r - q0a1 @ c1), c1
    return coeffs, cond_raw, deg, lam_u, _rms(lam_u)

def fit_legendre_agglomerated_extension(
    box_center: _a | tuple[float, float, float], box_width: float,
    domain: SmoothDomain3D, source_fn: Callable[[_a], _a], degree: int, *,
    theta_est: float | None = None, agglomeration_threshold: float = 0.25,
    cond_target: float = 200.0, weight_scale: float = 0.35, reg_tol: float = 1e-13,
    interior_box_centers: _a | None = None, noise_floor: float = 0.0,
    extension_reg: str = "none", sobolev_order: float = 2.0,
    reg_lambda: float | None = None, max_ext_amp: float | None = 25.0,
    interior_only_reg: bool = False,
) -> AgglomeratedExtensionFit:
    """Fit a polynomial extension via Legendre host agglomeration."""
    _validate_extension_reg_args(
        extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp
    )
    c, h, q = asarray(box_center, float), float(box_width), int(degree)
    n_modes, leg = math.comb(q + 3, 3), _cb._eval_orthonormal_legendre_3d
    gl = _cb._cached_leggauss(max(q + 1, 8))[0]
    pts_all = c[None] + 0.5 * h * _cb._grid_3d(gl)
    in_k = domain.is_inside(pts_all)
    pts_k = pts_all[in_k]
    th_app = float(theta_est) if theta_est is not None else float(np.mean(in_k))
    gm = domain.grad_phi(pts_k).mean(0) if len(pts_k) else domain.grad_phi(c[None])[
        0]
    n_out = gm / gn if (gn := float(norm(gm))) >= 1e-30 else array([1.0, 0.0, 0.0])
    rot = _cb._orthonormal_frame_from_normal(n_out)
    probe_p = (
        pts_k[:: max(1, len(pts_k) // 27)] if (interior_only_reg and len(pts_k))
        else c[None] + 0.5 * h * _BOX_PROBE_27
    )
    best: list[AgglomeratedExtensionFit | None] = [None]
    def _fit_b(pu, wu, du, orig, rot_u, zm, zh, kind, radial=True):
        v_u = leg(((pu - orig[None]) @ rot_u - zm[None]) / zh[None], du)
        d_c = norm(pu - c[None], axis=1) / max(h, 1e-15)
        rad = np.exp(-0.5 * weight_scale * d_c * d_c) if (
            radial and weight_scale > 0
        ) else np.ones(len(pu))
        sw_u, vals_u = np.sqrt(wu * rad), source_fn(pu)
        pb = None if extension_reg == "none" else leg(
            ((probe_p - orig[None]) @ rot_u - zm[None]) / zh[None], du
        )
        lc, cond, ed, lu, eu = _solve_reg_lsq(
            v_u * sw_u[:, None], sw_u, vals_u * sw_u, pb, du, reg_tol,
            extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp,
        )
        if not math.isfinite(cond):
            return None
        cs, iv = _cb._cheb_grid_3d(du)
        cxi = (((c[None] + 0.5 * h * cs) - orig[None]) @ rot_u - zm[None]) / zh[None]
        mr = _cb._cheb_vals_to_monomial_3d(leg(cxi, du) @ lc, iv, du)
        mono = mr
        if du < q:
            mono = zeros((q + 1,) * 3)
            mono[: du + 1, : du + 1, : du + 1] = mr
        return AgglomeratedExtensionFit(
            mono, c.copy(), h, q, cond, len(pu), _rel_err(v_u @ lc, vals_u), kind,
            orig + zm @ rot_u.T, extension_reg, ed, lu, eu,
        )
    def _fit_rot(pu, wu, du, kind, track=True):
        zu = (pu - c[None]) @ rot
        fit = _fit_b(
            pu, wu, du, c, rot, 0.5 * (zu.min(0) + zu.max(0)),
            mx(0.5 * np.ptp(zu, axis=0), 1e-14 * h), kind,
        )
        if track and fit is not None:
            if best[0] is None or fit.condition_number < best[0].condition_number:
                best[0] = fit
            return fit if fit.condition_number <= cond_target else None
        return fit
    def _unif_fit(pts, du, kind, track=True):
        nm = math.comb(du + 3, 3)
        return None if len(pts) < max(nm + 16, int(1.4 * nm)) else _fit_rot(
            pts, full(len(pts), 1.0 / len(pts)), du, kind, track
        )
    def _pdg(p):
        return float(domain.phi(p[None])[0]), float(
            np.dot(domain.grad_phi(p[None])[0], n_out)
        )
    if len(pts_k):
        zk = (pts_k - c[None]) @ rot
        im = int(np.argmax(zk[:, 0]))
        w_max, w_min = float(zk[im, 0]), float(zk[:, 0].min())
        ulo, uhi = float(zk[:, 1].min()), float(zk[:, 1].max())
        vlo, vhi = float(zk[:, 2].min()), float(zk[:, 2].max())
        pp, wc = pts_k[im].copy(), w_max
        for _ in range(5):
            pv, dg = _pdg(pp)
            if dg <= 1e-30 or pv >= -1e-13 * h * dg:
                break
            st = float(np.clip(-pv / dg, 0.0, 0.25 * h))
            if np.any(np.abs((pn := pp + st * n_out) - c) > (0.5 + 1e-12) * h):
                break
            wc, pp = wc + st, pn
            if st <= 1e-13 * h:
                break
        w_max = max(w_max, wc)
    else:
        sw_v = 0.0
        for _ in range(8):
            pv, dg = _pdg(c + sw_v * n_out)
            if abs(dg) < 1e-30:
                break
            sw_v -= float(np.clip(pv / dg, -0.5 * h, 0.5 * h))
            if abs(pv) < 1e-14 * h * abs(dg):
                break
        w_max = w_min = sw_v
        ulo, uhi, vlo, vhi = -0.5 * h, 0.5 * h, -0.5 * h, 0.5 * h
        if interior_only_reg:
            probe_p = (c + sw_v * n_out)[None]
    ln, lt = max(h, w_max - w_min), max(h, uhi - ulo, vhi - vlo)
    um, vm = 0.5 * (ulo + uhi), 0.5 * (vlo + vhi)
    xi_g, wg_r = _cb._gl_cube_3d(q + 1)
    w_g = wg_r / 8.0
    cands = [(0.0, 1.0), (0.0, 0.60), (0.0, 0.45)]
    if th_app >= agglomeration_threshold:
        cands.insert(1, (0.2 * h, 0.78))
    for ds, st in cands:
        wlb = w_max - ln * st - ds
        zc = np.column_stack((
            0.5 * (w_max + wlb) + 0.5 * (w_max - wlb) * xi_g[:, 0],
            um + 0.5 * lt * st * xi_g[:, 1], vm + 0.5 * lt * st * xi_g[:, 2],
        ))
        m = domain.is_inside(pc := c[None] + zc @ rot.T)
        if int(m.sum()) < max(2 * n_modes, n_modes + 40) or float(m.mean()) < 0.55:
            continue
        pu = np.vstack((pc[m], pts_k)) if len(pts_k) else pc[m]
        wu = cat((w_g[m], full(len(pts_k), 0.25 / len(pts_k)))) if len(pts_k) else (
            w_g[m]
        )
        if (hit := _fit_rot(pu, wu, q, "host_brick")) is not None:
            return hit
    local_pts: _a | None = None
    xi_st = _cb._grid_3d(_cb._cached_leggauss(max(q + 3, 11))[0])
    for hs in (1.0 * h, 1.5 * h):
        pin = (pnb := c[None] + hs * xi_st)[domain.is_inside(pnb)]
        pcomb = np.vstack((pin, pts_k)) if len(pts_k) else pin
        if len(pcomb):
            local_pts = pcomb
        if (hit := _unif_fit(pcomb, q, "stencil_legendre")) is not None:
            return hit
    best_red: AgglomeratedExtensionFit | None = None
    if local_pts is not None and q >= 3:
        for qr in range(q - 1, max(1, q - 3), -1):
            rf = _unif_fit(local_pts, qr, "local_reduced_degree", False)
            if rf is not None and rf.condition_number <= cond_target:
                best_red = rf
                break
    hc, sh = _find_inscribed_host_cube(c, h, domain, interior_box_centers)
    pts_h = hc[None] + sh * xi_g
    if len(pts_k):
        rn2 = nsum(leg((pts_k - hc[None]) / sh, q) ** 2, 1)
        dk = norm(pts_k - c[None], axis=1) / max(0.75 * h, 1e-15)
        wk = np.exp(-0.5 * dk * dk) / mx(rn2, 1.0)
        if (tlev := float(nsum(wk * rn2))) > 20.0:
            wk *= 20.0 / tlev
        pa, wa = np.vstack((pts_h, pts_k)), cat((w_g, wk))
    else:
        pa, wa = pts_h, w_g
    agg = _fit_b(
        pa, wa, q, hc, np.eye(3), zeros(3), full(3, sh), "host_agglomeration", False
    )
    assert agg is not None
    if (bf := best[0]) is not None and bf.condition_number <= max(cond_target, 450):
        return bf
    hd = float(norm(hc - c) / max(h, 1e-30))
    if best_red and hd > 0.75 and best_red.fit_residual < agg.fit_residual:
        return best_red
    if hd > 0.75 and (agg.fit_residual > 1e-6 or agg.condition_number > cond_target):
        warnings.warn(
            f"fit_legendre_agglomerated_extension fell back to distant "
            f"host_agglomeration (dist={hd:.2f}h, res={agg.fit_residual:.2e}, "
            f"cond={agg.condition_number:.1f}).", UserWarning, stacklevel=2,
        )
    return agg

def fit_naive_monomial_extension(
    box_center: _a | tuple[float, float, float], box_width: float,
    domain: SmoothDomain3D, source_fn: Callable[[_a], _a], degree: int, *,
    nodes_per_axis: int | None = None,
) -> AgglomeratedExtensionFit:
    """Naive raw-monomial fit using ONLY interior samples inside ``K`` (baseline)."""
    c, h, q = asarray(box_center, float), float(box_width), int(degree)
    n_ax = max(q + 2, 8) if nodes_per_axis is None else int(nodes_per_axis)
    loc_s = _cb._grid_3d(_cb._cached_leggauss(n_ax)[0])
    m = domain.is_inside(pts_all := c[None] + 0.5 * h * loc_s)
    pts_in, s_in = pts_all[m], loc_s[m]
    if not len(pts_in):
        return AgglomeratedExtensionFit(
            zeros((q + 1,) * 3), c.copy(), h, q, float("inf"), 0, float("inf"),
            "naive_monomial", c.copy(),
        )
    exps, vals_in = _cb._total_degree_exponents(q), source_fn(pts_in)
    pv = [np.vander(s_in[:, a], N=q + 1, increasing=True) for a in range(3)]
    des = pv[0][:, exps[:, 0]] * pv[1][:, exps[:, 1]] * pv[2][:, exps[:, 2]]
    c_vec, cond = _cb._solve_qr_svd_lsq(des, vals_in, 1e-13)
    mono = zeros((q + 1,) * 3, float)
    mono[exps[:, 0], exps[:, 1], exps[:, 2]] = c_vec
    return AgglomeratedExtensionFit(
        mono, c.copy(), h, q, cond, len(pts_in), _rel_err(des @ c_vec, vals_in),
        "naive_monomial", c.copy(),
    )
