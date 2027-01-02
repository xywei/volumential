# SPDX-License-Identifier: MIT
"""Orthogonal Legendre host-box agglomerated polynomial extension fits."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm._cutcell_core import basis as _cb
from volumential.fmm.cutcell_high_order_bvp.domains import SmoothDomain3D


if TYPE_CHECKING:
    from collections.abc import Callable

_EXTENSION_REG_MODES = frozenset(
    {"none", "tikhonov", "sobolev_h2", "adaptive_degree"}
)
_BOX_PROBE_27 = _cb._ro(_cb._grid_3d(np.array([-1.0, 0.0, 1.0])))

@dataclass(frozen=True)
class AgglomeratedExtensionFit:
    """Output of orthogonal Legendre + host-box agglomerated cell extension."""

    monomial_coeffs: np.ndarray
    box_center: np.ndarray
    box_width: float
    degree: int
    condition_number: float
    n_samples: int
    fit_residual: float
    strategy: str
    host_center: np.ndarray
    extension_reg: str = "none"
    effective_degree: int | None = None
    reg_lambda: float = 0.0
    exterior_amplification_bound: float | None = None

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate the extended polynomial at physical coordinates ``pts``."""
        p = np.atleast_2d(np.asarray(pts, float))
        return _cb._eval_monomial_3d(
            self.monomial_coeffs,
            (p - self.box_center[None]) / (0.5 * self.box_width),
        )

def _legendre_to_box_monomials(
    leg_coeffs: np.ndarray, box_center: np.ndarray, box_width: float, degree: int,
    origin: np.ndarray, rotation: np.ndarray, z_mid: np.ndarray, z_half: np.ndarray,
) -> np.ndarray:
    cs, iv = _cb._cheb_grid_3d(degree)
    cxi = (
        ((box_center[None] + 0.5 * box_width * cs) - origin[None]) @ rotation
        - z_mid[None]
    ) / z_half[None]
    return _cb._cheb_vals_to_monomial_3d(
        _cb._eval_orthonormal_legendre_3d(cxi, degree) @ leg_coeffs, iv, degree
    )

def _qr_svd_factor(a_mat: np.ndarray, reg_tol: float):
    n_pts, n_cols = a_mat.shape
    if n_pts >= n_cols:
        qm, rm = np.linalg.qr(a_mat, mode="reduced")
        ur, sv, vt = np.linalg.svd(rm, full_matrices=False)
        ul = qm @ ur
        smin = float(sv[-1]) if len(sv) == n_cols else 0.0
        cond = float(sv[0] / smin) if (len(sv) and smin > 0.0) else float("inf")
    else:
        ul, sv, vt = np.linalg.svd(a_mat, full_matrices=False)
        cond = float("inf")
    smax = float(sv[0]) if len(sv) else 0.0
    inv_s = np.where(sv > reg_tol * smax, 1.0 / np.maximum(sv, 1e-300), 0.0)
    return ul, sv, vt, inv_s, cond

def _solve_qr_svd_lsq(
    a_mat: np.ndarray, rhs: np.ndarray, reg_tol: float
) -> tuple[np.ndarray, float]:
    ul, _, vt, inv_s, cond = _qr_svd_factor(a_mat, reg_tol)
    return vt.T @ (inv_s * (ul.T @ rhs)), cond

def _log10_bisect(
    fn: Callable[[float], float], lo: float, hi: float, hi_cap: float,
    pred_high: Callable[[float], bool], *, return_hi: bool,
) -> float:
    while pred_high(fn(10.0**hi)) and hi < hi_cap:
        hi += 2.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if pred_high(fn(10.0**mid)):
            lo = mid
        else:
            hi = mid
    return 10.0 ** (hi if return_hi else lo)

def _find_inscribed_host_cube(
    box_center: np.ndarray, box_width: float, domain: SmoothDomain3D,
    interior_box_centers: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    h, c = float(box_width), np.asarray(box_center, float)
    if interior_box_centers is not None and len(interior_box_centers):
        d2 = np.sum((interior_box_centers - c[None]) ** 2, axis=1)
        if d2[idx := int(np.argmin(d2))] <= (1.55 * h) ** 2:
            return interior_box_centers[idx].copy(), 0.5 * h
    def _in(hc: np.ndarray, s: float) -> bool:
        pts = hc[None] + s * _BOX_PROBE_27
        g = np.linalg.norm(domain.grad_phi(pts), axis=1)
        return bool(np.all(domain.phi(pts) < -1e-12 * h * np.maximum(g, 1e-30)))
    nb = c[None] + h * _BOX_PROBE_27
    d2_nb = np.sum((nb - c[None]) ** 2, axis=1)
    for oi in np.argsort(d2_nb):
        if 1e-14 * h * h <= d2_nb[oi] <= (1.55 * h) ** 2 and _in(nb[oi], 0.5 * h):
            return nb[oi], 0.5 * h
    cand = c[None] + _cb._grid_3d(np.linspace(-0.75 * h, 0.75 * h, 5))
    cur = cand[int(np.argmin(domain.phi(cand)))].copy()
    for _ in range(10):
        g = domain.grad_phi(cur[None])[0]
        if (gn := float(np.linalg.norm(g))) < 1e-30:
            break
        nxt = cur - 0.14 * h * (g / gn)
        if float(domain.phi(nxt[None])[0]) < float(domain.phi(cur[None])[0]):
            cur = nxt
        else:
            break
    for alpha in np.linspace(0.0, 1.0, 11):
        hc = (1.0 - alpha) * c + alpha * cur
        for sf in (0.5, 0.42, 0.34, 0.27, 0.20, 0.14):
            if _in(hc, sf * h):
                return hc, sf * h
    return cur, 0.14 * h

def _validate_extension_reg_args(
    extension_reg: str, noise_floor: float, sobolev_order: float,
    reg_lambda: float | None, max_ext_amp: float | None,
) -> None:
    if extension_reg not in _EXTENSION_REG_MODES:
        raise ValueError(f"unsupported extension_reg {extension_reg!r}")
    for nm, v in (("noise_floor", noise_floor), ("sobolev_order", sobolev_order)):
        if v < 0.0 or not math.isfinite(v):
            raise ValueError(f"{nm} must be finite and non-negative")
    if reg_lambda is not None and (
        reg_lambda < 0.0 or not math.isfinite(reg_lambda)
    ):
        raise ValueError("reg_lambda must be finite and non-negative")
    if max_ext_amp is not None and (
        max_ext_amp <= 0.0 or not math.isfinite(max_ext_amp)
    ):
        raise ValueError("max_ext_amp must be finite and positive")

def _solve_regularized_legendre_lsq(
    a_mat: np.ndarray, sw: np.ndarray, rhs: np.ndarray, probe_basis: np.ndarray,
    degree: int, reg_tol: float, *, extension_reg: str, noise_floor: float,
    sobolev_order: float, reg_lambda: float | None, max_ext_amp: float | None,
) -> tuple[np.ndarray, float, int, float, float | None]:
    def _unreg():
        c, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return c, cond, degree, 0.0, None
    if extension_reg == "none" or (noise_floor <= 0.0 and reg_lambda is None):
        return _unreg()
    exps, (n_pts, n_modes) = _cb._total_degree_exponents(degree), a_mat.shape
    dtot, dsq = np.sum(exps, axis=1), np.sum(exps * exps, axis=1).astype(float)
    w_tot = float(np.sum(sw * sw))
    rms_t = (float(max_ext_amp) / 3.0) if max_ext_amp is not None else None
    if extension_reg == "adaptive_degree":
        qb, cb, cond_b, amp_b, mask_b, var_b = (
            0, np.zeros(n_modes), 1.0, 1.0, None, None
        )
        for qt in range(1, degree + 1):
            m = dtot <= qt
            ul, _, vt, inv_s, cs = _qr_svd_factor(a_mat[:, m], reg_tol)
            km = ul @ (inv_s[:, None] * (vt @ probe_basis[:, m].T))
            rms_a = float(np.sqrt(np.max(np.sum((sw[:, None] * km) ** 2, axis=0))))
            if rms_t is not None and qt > 1 and rms_a > rms_t:
                break
            qb, cond_b, amp_b, mask_b, cb = qt, cs, rms_a, m, np.zeros(n_modes)
            cb[m] = vt.T @ (inv_s * (ul.T @ rhs))
            if noise_floor > 0.0:
                lop = (vt.T * inv_s[None]) @ (ul.T * sw[None])
                var_b = np.sum(lop * lop, axis=1)
        if qb == 0:
            return _unreg()
        eff_d = qb
        if noise_floor > 0.0 and mask_b is not None and var_b is not None:
            ds, csv, nf2, eff_d = dtot[mask_b], cb[mask_b].copy(), noise_floor**2, 1
            for k in range(2, qb + 1):
                if np.any(sh := ds == k):
                    ek = float(np.sum(csv[sh] ** 2))
                    wk = max(
                        ek - nf2 * float(np.sum(var_b[sh])), 0.0
                    ) / max(ek, 1e-300)
                    csv[sh] *= wk
                    if wk > 0.05:
                        eff_d = k
            cb[mask_b] = csv
        return cb, cond_b, eff_d, 0.0, amp_b
    _, cond_raw = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
    i0, i1 = np.nonzero(dtot <= 1)[0], np.nonzero(dtot >= 2)[0]
    if len(i1) == 0 or n_pts < len(i0):
        return _unreg()
    eg = np.maximum(np.max(np.abs(probe_basis), axis=0), 1.0)
    d1 = eg[i1] * (
        1.0 if extension_reg == "tikhonov"
        else (1.0 + dsq[i1]) ** (0.5 * sobolev_order)
    )
    id1 = 1.0 / np.maximum(d1, 1e-30)
    q0, r0 = np.linalg.qr(a_mat[:, i0], mode="reduced")
    s0 = np.linalg.svd(r0, compute_uv=False)
    if (
        len(s0) < len(i0) or float(s0[0]) <= 0
        or float(s0[-1]) <= 1e-12 * float(s0[0])
    ):
        return _unreg()
    a1 = a_mat[:, i1]
    q0a1, q0r = q0.T @ a1, q0.T @ rhs
    rp = rhs - q0 @ q0r
    u1, s1, vt1, _, _ = _qr_svd_factor((a1 - q0 @ q0a1) * id1[None], reg_tol)
    if len(s1) == 0 or float(s1[0]) <= 0.0:
        return _unreg()
    s2, utr = s1 * s1, u1.T @ rp
    r0i_e0 = np.linalg.solve(r0.T, probe_basis[:, i0].T)
    p0s, p1s = (r0i_e0.T @ q0.T) * sw[None], u1.T * sw[None]
    e1e = ((probe_basis[:, i1] - r0i_e0.T @ q0a1) * id1[None]) @ vt1.T
    r0sq, scut = max(float(np.dot(rp, rp)) - float(np.dot(utr, utr)), 0.0), (
        reg_tol * float(s1[0])
    )
    def _rms(lam: float) -> float:
        ksw = p0s + (e1e * np.where(s1 > scut, s1 / (s2 + lam), 0.0)[None]) @ p1s
        return float(np.sqrt(np.max(np.sum(ksw * ksw, axis=1))))
    def _rsq(lam: float) -> float:
        rem = (lam / (s2 + lam)) * utr
        return r0sq if lam <= 0.0 else (r0sq + float(np.dot(rem, rem)))
    if reg_lambda is not None:
        lam_u = float(reg_lambda)
    else:
        lam_m = (
            _log10_bisect(
                _rms, -18.0, 2.0, 12.0, lambda v: v > rms_t, return_hi=True
            )
            if (rms_t is not None and _rms(0.0) > rms_t) else 0.0
        )
        lam_u = lam_m
        if noise_floor > 0.0 and _rsq(lam_m) < (
            rt_sq := r0sq + noise_floor**2 * w_tot
        ):
            lm = math.log10(max(lam_m, 1e-24))
            lam_u = _log10_bisect(
                _rsq, lm, lm + 2.0, 10.0, lambda v: v < rt_sq, return_hi=False
            )
    c1 = id1 * (vt1.T @ (np.where(s1 > scut, s1 / (s2 + lam_u), 0.0) * utr))
    coeffs = np.zeros(n_modes, float)
    coeffs[i0], coeffs[i1] = np.linalg.solve(r0, q0r - q0a1 @ c1), c1
    return coeffs, cond_raw, degree, lam_u, _rms(lam_u)

def fit_legendre_agglomerated_extension(
    box_center: np.ndarray | tuple[float, float, float], box_width: float,
    domain: SmoothDomain3D, source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int, *, theta_est: float | None = None,
    agglomeration_threshold: float = 0.25,
    cond_target: float = 200.0, weight_scale: float = 0.35, reg_tol: float = 1e-13,
    interior_box_centers: np.ndarray | None = None, noise_floor: float = 0.0,
    extension_reg: str = "none", sobolev_order: float = 2.0,
    reg_lambda: float | None = None, max_ext_amp: float | None = 25.0,
    interior_only_reg: bool = False,
) -> AgglomeratedExtensionFit:
    """Fit a polynomial extension via Legendre host agglomeration."""
    _validate_extension_reg_args(
        extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp
    )
    c, h, q = np.asarray(box_center, float), float(box_width), int(degree)
    n_modes = math.comb(q + 3, 3)
    g1 = _cb._cached_leggauss(max(q + 1, 8))[0]
    pts_all = c[None] + 0.5 * h * _cb._grid_3d(g1)
    in_k = domain.is_inside(pts_all)
    pts_k = pts_all[in_k]
    th_app = float(theta_est) if theta_est is not None else float(np.mean(in_k))
    gm = (
        np.mean(domain.grad_phi(pts_k), 0) if len(pts_k)
        else domain.grad_phi(c[None])[0]
    )
    gn = float(np.linalg.norm(gm))
    n_out = gm / gn if gn >= 1e-30 else np.array([1.0, 0.0, 0.0])
    rot = _cb._orthonormal_frame_from_normal(n_out)
    probe_p = (
        pts_k[:: max(1, len(pts_k) // 27)] if (interior_only_reg and len(pts_k))
        else c[None] + 0.5 * h * _BOX_PROBE_27
    )
    def _fit_b(pu, wu, du, orig, rot_u, zm, zh, kind, *, radial: bool = True):
        xi_u = ((pu - orig[None]) @ rot_u - zm[None]) / zh[None]
        v_u = _cb._eval_orthonormal_legendre_3d(xi_u, du)
        rad = np.exp(-0.5 * weight_scale * (
            np.linalg.norm(pu - c[None], axis=1) / max(h, 1e-15)
        ) ** 2) if (radial and weight_scale > 0.0) else np.ones(len(pu))
        sw_u, vals_u = np.sqrt(wu * rad), source_fn(pu)
        a_u = v_u * sw_u[:, None]
        if extension_reg == "none":
            lc, cond = _solve_qr_svd_lsq(a_u, vals_u * sw_u, reg_tol)
            ed, lu, eu = du, 0.0, None
        else:
            xip = ((probe_p - orig[None]) @ rot_u - zm[None]) / zh[None]
            lc, cond, ed, lu, eu = _solve_regularized_legendre_lsq(
                a_u, sw_u, vals_u * sw_u, _cb._eval_orthonormal_legendre_3d(xip, du),
                du, reg_tol, extension_reg=extension_reg, noise_floor=noise_floor,
                sobolev_order=sobolev_order, reg_lambda=reg_lambda,
                max_ext_amp=max_ext_amp,
            )
        if not math.isfinite(cond):
            return None
        res_u = float(np.max(np.abs(v_u @ lc - vals_u)) / max(
            float(np.max(np.abs(vals_u))), 1e-30
        ))
        mr = _legendre_to_box_monomials(lc, c, h, du, orig, rot_u, zm, zh)
        mono = mr
        if du < q:
            mono = np.zeros((q + 1,) * 3)
            mono[: du + 1, : du + 1, : du + 1] = mr
        return AgglomeratedExtensionFit(
            mono, c.copy(), h, q, cond, len(pu), res_u, kind,
            orig + zm @ rot_u.T, extension_reg, ed, lu, eu,
        )
    best_fit: list[AgglomeratedExtensionFit | None] = [None]
    def _fit_rot(pu, wu, du, kind):
        zu = (pu - c[None]) @ rot
        return _fit_b(
            pu, wu, du, c, rot, 0.5 * (zu.min(0) + zu.max(0)),
            np.maximum(0.5 * np.ptp(zu, axis=0), 1e-14 * h), kind,
        )
    def _try_rot(pu, wu, kind):
        if (fit := _fit_rot(pu, wu, q, kind)) is not None:
            bf = best_fit[0]
            if bf is None or fit.condition_number < bf.condition_number:
                best_fit[0] = fit
            if fit.condition_number <= cond_target:
                return fit
        return None
    if len(pts_k):
        zk = (pts_k - c[None]) @ rot
        im = int(np.argmax(zk[:, 0]))
        w_max, w_min = float(zk[im, 0]), float(np.min(zk[:, 0]))
        ulo, uhi = float(zk[:, 1].min()), float(zk[:, 1].max())
        vlo, vhi = float(zk[:, 2].min()), float(zk[:, 2].max())
        pp, wc = pts_k[im].copy(), w_max
        for _ in range(5):
            pv = float(domain.phi(pp[None])[0])
            dg = float(np.dot(domain.grad_phi(pp[None])[0], n_out))
            if dg <= 1e-30 or pv >= -1e-13 * h * dg:
                break
            st = float(np.clip(-pv / dg, 0.0, 0.25 * h))
            pn = pp + st * n_out
            if np.any(np.abs(pn - c) > (0.5 + 1e-12) * h):
                break
            wc, pp = wc + st, pn
            if st <= 1e-13 * h:
                break
        w_max = max(w_max, wc)
    else:
        sw_v, cur = 0.0, c.copy()
        for _ in range(8):
            pv = float(domain.phi(cur[None])[0])
            dg = float(np.dot(domain.grad_phi(cur[None])[0], n_out))
            if abs(dg) < 1e-30:
                break
            sw_v -= float(np.clip(pv / dg, -0.5 * h, 0.5 * h))
            cur = c + sw_v * n_out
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
    cands = (
        [(0.0, 1.0), (0.2 * h, 0.78), (0.0, 0.60), (0.0, 0.45)]
        if th_app >= agglomeration_threshold
        else [(0.0, 1.0), (0.0, 0.60), (0.0, 0.45)]
    )
    for ds, st in cands:
        wlb = w_max - ln * st - ds
        zc = np.column_stack([
            0.5 * (w_max + wlb) + 0.5 * (w_max - wlb) * xi_g[:, 0],
            um + 0.5 * lt * st * xi_g[:, 1], vm + 0.5 * lt * st * xi_g[:, 2],
        ])
        pc = c[None] + zc @ rot.T
        m = domain.is_inside(pc)
        if int(m.sum()) < max(2 * n_modes, n_modes + 40) or float(m.mean()) < 0.55:
            continue
        pu = np.vstack([pc[m], pts_k]) if len(pts_k) else pc[m]
        wu = (
            np.concatenate([w_g[m], np.full(len(pts_k), 0.25 / len(pts_k))])
            if len(pts_k) else w_g[m]
        )
        if (hit := _try_rot(pu, wu, "host_brick")) is not None:
            return hit
    local_pts: np.ndarray | None = None
    xi_st = _cb._grid_3d(_cb._cached_leggauss(max(q + 3, 11))[0])
    for hs in (1.0 * h, 1.5 * h):
        pin = (pnb := c[None] + hs * xi_st)[domain.is_inside(pnb)]
        pcomb = np.vstack([pin, pts_k]) if len(pts_k) else pin
        if len(pcomb):
            local_pts = pcomb
        if (
            len(pcomb) >= max(n_modes + 16, int(1.4 * n_modes))
            and (hit := _try_rot(
                pcomb, np.full(len(pcomb), 1.0 / len(pcomb)), "stencil_legendre"
            )) is not None
        ):
            return hit
    best_red: AgglomeratedExtensionFit | None = None
    if local_pts is not None and q >= 3:
        for qr in range(q - 1, max(1, q - 3), -1):
            nmr = math.comb(qr + 3, 3)
            if len(local_pts) >= max(nmr + 16, int(1.4 * nmr)):
                rf = _fit_rot(
                    local_pts, np.full(len(local_pts), 1.0 / len(local_pts)),
                    qr, "local_reduced_degree",
                )
                if rf is not None and rf.condition_number <= cond_target:
                    best_red = rf
                    break
    hc, sh = _find_inscribed_host_cube(c, h, domain, interior_box_centers)
    pts_h = hc[None] + sh * xi_g
    if len(pts_k):
        vk = _cb._eval_orthonormal_legendre_3d((pts_k - hc[None]) / sh, q)
        rn2 = np.sum(vk * vk, axis=1)
        wk = np.exp(-0.5 * (
            np.linalg.norm(pts_k - c[None], axis=1) / max(0.75 * h, 1e-15)
        ) ** 2) / np.maximum(rn2, 1.0)
        if (tlev := float(np.sum(wk * rn2))) > 20.0:
            wk *= 20.0 / tlev
        pa, wa = np.vstack([pts_h, pts_k]), np.concatenate([w_g, wk])
    else:
        pa, wa = pts_h, w_g
    agg = _fit_b(
        pa, wa, q, hc, np.eye(3), np.zeros(3), np.full(3, sh),
        "host_agglomeration", radial=False,
    )
    assert agg is not None
    if best_fit[0] is not None and best_fit[0].condition_number <= max(
        cond_target, 450.0
    ):
        return best_fit[0]
    hd = float(np.linalg.norm(hc - c) / max(h, 1e-30))
    if (
        best_red is not None and hd > 0.75
        and best_red.fit_residual < agg.fit_residual
    ):
        return best_red
    if hd > 0.75 and (agg.fit_residual > 1e-6 or agg.condition_number > cond_target):
        warnings.warn(
            f"fit_legendre_agglomerated_extension fell back to distant "
            f"host_agglomeration (dist={hd:.2f}h, res={agg.fit_residual:.2e}, "
            f"cond={agg.condition_number:.1f}).",
            UserWarning, stacklevel=2,
        )
    return agg

def fit_naive_monomial_extension(
    box_center: np.ndarray | tuple[float, float, float], box_width: float,
    domain: SmoothDomain3D, source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int, *, nodes_per_axis: int | None = None,
) -> AgglomeratedExtensionFit:
    """Naive raw-monomial fit using ONLY interior samples inside ``K`` (baseline)."""
    c, h, q = np.asarray(box_center, float), float(box_width), int(degree)
    n_ax = max(q + 2, 8) if nodes_per_axis is None else int(nodes_per_axis)
    loc_s = _cb._grid_3d(_cb._cached_leggauss(n_ax)[0])
    m = domain.is_inside(pts_all := c[None] + 0.5 * h * loc_s)
    pts_in, s_in = pts_all[m], loc_s[m]
    if len(pts_in) == 0:
        return AgglomeratedExtensionFit(
            np.zeros((q + 1,) * 3), c.copy(), h, q, float("inf"), 0, float("inf"),
            "naive_monomial", c.copy(),
        )
    exps, vals_in = _cb._total_degree_exponents(q), source_fn(pts_in)
    pv = [np.vander(s_in[:, a], N=q + 1, increasing=True) for a in range(3)]
    des = pv[0][:, exps[:, 0]] * pv[1][:, exps[:, 1]] * pv[2][:, exps[:, 2]]
    c_vec, cond = _solve_qr_svd_lsq(des, vals_in, 1e-13)
    mono = np.zeros((q + 1,) * 3, float)
    mono[exps[:, 0], exps[:, 1], exps[:, 2]] = c_vec
    res = float(
        np.max(np.abs(des @ c_vec - vals_in))
        / max(float(np.max(np.abs(vals_in))), 1e-30)
    )
    return AgglomeratedExtensionFit(
        mono, c.copy(), h, q, cond, len(pts_in), res, "naive_monomial", c.copy()
    )
