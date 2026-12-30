# SPDX-License-Identifier: MIT
"""Orthogonal Legendre host-box agglomerated polynomial extension fits."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm._cutcell_core.basis import (
    _cached_leggauss,
    _cheb_grid_3d,
    _cheb_vals_to_monomial_3d,
    _eval_monomial_3d,
    _eval_orthonormal_legendre_3d,
    _orthonormal_frame_from_normal,
    _total_degree_exponents,
)
from volumential.fmm.cutcell_high_order_bvp.domains import SmoothDomain3D


if TYPE_CHECKING:
    from collections.abc import Callable


_EXTENSION_REG_MODES = frozenset({
    "none", "tikhonov", "sobolev_h2", "adaptive_degree"
})
_P3 = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
_BOX_PROBE_27 = np.stack(
    [g.ravel() for g in np.meshgrid(_P3, _P3, _P3, indexing="ij")], axis=1
)
_BOX_PROBE_27.setflags(write=False)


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
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        return _eval_monomial_3d(
            self.monomial_coeffs,
            (p - self.box_center[None, :]) / (0.5 * self.box_width),
        )


def _legendre_to_box_monomials(
    leg_coeffs: np.ndarray, box_center: np.ndarray, box_width: float, degree: int,
    origin: np.ndarray, rotation: np.ndarray, z_mid: np.ndarray, z_half: np.ndarray,
) -> np.ndarray:
    cheb_s, inv_v = _cheb_grid_3d(degree)
    cheb_phys = box_center[None, :] + (0.5 * box_width) * cheb_s
    cheb_xi = (
        (cheb_phys - origin[None, :]) @ rotation - z_mid[None, :]
    ) / z_half[None, :]
    return _cheb_vals_to_monomial_3d(
        _eval_orthonormal_legendre_3d(cheb_xi, degree) @ leg_coeffs, inv_v, degree
    )


def _qr_svd_factor(
    a_mat: np.ndarray, reg_tol: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    n_pts, n_cols = a_mat.shape
    if n_pts >= n_cols:
        q_m, r_m = np.linalg.qr(a_mat, mode="reduced")
        u_r, s_v, vt = np.linalg.svd(r_m, full_matrices=False)
        u_l = q_m @ u_r
        s_min = float(s_v[-1]) if len(s_v) == n_cols else 0.0
        cond = float(s_v[0] / s_min) if (len(s_v) and s_min > 0.0) else float("inf")
    else:
        u_l, s_v, vt = np.linalg.svd(a_mat, full_matrices=False)
        cond = float("inf")
    s_max = float(s_v[0]) if len(s_v) else 0.0
    inv_s = np.where(s_v > reg_tol * s_max, 1.0 / np.maximum(s_v, 1e-300), 0.0)
    return u_l, s_v, vt, inv_s, cond


def _solve_qr_svd_lsq(
    a_mat: np.ndarray, rhs: np.ndarray, reg_tol: float
) -> tuple[np.ndarray, float]:
    u_l, _, vt, inv_s, cond = _qr_svd_factor(a_mat, reg_tol)
    return vt.T @ (inv_s * (u_l.T @ rhs)), cond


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
    h, c = float(box_width), np.asarray(box_center, dtype=np.float64)
    if interior_box_centers is not None and len(interior_box_centers):
        d2 = np.sum((interior_box_centers - c[None, :]) ** 2, axis=1)
        idx = int(np.argmin(d2))
        if d2[idx] <= (1.55 * h) ** 2:
            return interior_box_centers[idx].copy(), 0.5 * h

    def _is_inside(hc: np.ndarray, s: float) -> bool:
        pts = hc[None, :] + s * _BOX_PROBE_27
        g = np.linalg.norm(domain.grad_phi(pts), axis=1)
        return bool(np.all(domain.phi(pts) < -1e-12 * h * np.maximum(g, 1e-30)))

    nb = c[None, :] + h * _BOX_PROBE_27
    d2_nb = np.sum((nb - c[None, :]) ** 2, axis=1)
    for oi in np.argsort(d2_nb):
        if 1e-14 * h * h <= d2_nb[oi] <= (1.55 * h) ** 2 and _is_inside(
            nb[oi], 0.5 * h
        ):
            return nb[oi], 0.5 * h

    t5 = np.linspace(-0.75 * h, 0.75 * h, 5)
    cand = c[None, :] + np.stack(
        [g.ravel() for g in np.meshgrid(t5, t5, t5, indexing="ij")], axis=1
    )
    cur = cand[int(np.argmin(domain.phi(cand)))].copy()
    for _ in range(10):
        g = domain.grad_phi(cur[None, :])[0]
        if (gn := float(np.linalg.norm(g))) < 1e-30:
            break
        nxt = cur - 0.14 * h * (g / gn)
        if float(domain.phi(nxt[None, :])[0]) < float(domain.phi(cur[None, :])[0]):
            cur = nxt
        else:
            break
    for alpha in np.linspace(0.0, 1.0, 11):
        hc = (1.0 - alpha) * c + alpha * cur
        for sf in (0.5, 0.42, 0.34, 0.27, 0.20, 0.14):
            if _is_inside(hc, sf * h):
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
    if extension_reg == "none" or (noise_floor <= 0.0 and reg_lambda is None):
        c, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return c, cond, degree, 0.0, None

    exps = _total_degree_exponents(degree)
    n_pts, n_modes = a_mat.shape
    deg_tot = np.sum(exps, axis=1)
    deg_sq = np.sum(exps * exps, axis=1).astype(np.float64)
    w_tot = float(np.sum(sw * sw))
    rms_target = (float(max_ext_amp) / 3.0) if max_ext_amp is not None else None

    if extension_reg == "adaptive_degree":
        qb, cb, cond_b, amp_b = 0, np.zeros(n_modes), 1.0, 1.0
        mask_b = var_b = None
        for qt in range(1, degree + 1):
            m = deg_tot <= qt
            ul, _, vt, inv_s, cond_s = _qr_svd_factor(a_mat[:, m], reg_tol)
            k_m = ul @ (inv_s[:, None] * (vt @ probe_basis[:, m].T))
            rms_a = float(np.sqrt(np.max(np.sum((sw[:, None] * k_m) ** 2, axis=0))))
            if rms_target is not None and qt > 1 and rms_a > rms_target:
                break
            qb, cond_b, amp_b, mask_b = qt, cond_s, rms_a, m
            cb = np.zeros(n_modes)
            cb[m] = vt.T @ (inv_s * (ul.T @ rhs))
            if noise_floor > 0.0:
                lop = (vt.T * inv_s[None, :]) @ (ul.T * sw[None, :])
                var_b = np.sum(lop * lop, axis=1)
        if qb == 0:
            c, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
            return c, cond, degree, 0.0, None
        eff_d = qb
        if noise_floor > 0.0 and mask_b is not None and var_b is not None:
            ds, cs, nf2, eff_d = (
                deg_tot[mask_b], cb[mask_b].copy(), noise_floor**2, 1
            )
            for k in range(2, qb + 1):
                if np.any(sh := ds == k):
                    ek = float(np.sum(cs[sh] ** 2))
                    wk = max(
                        ek - nf2 * float(np.sum(var_b[sh])), 0.0
                    ) / max(ek, 1e-300)
                    cs[sh] *= wk
                    if wk > 0.05:
                        eff_d = k
            cb[mask_b] = cs
        return cb, cond_b, eff_d, 0.0, amp_b

    _, cond_raw = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
    idx0, idx1 = np.nonzero(deg_tot <= 1)[0], np.nonzero(deg_tot >= 2)[0]
    if len(idx1) == 0 or n_pts < len(idx0):
        c, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return c, cond, degree, 0.0, None

    eg = np.maximum(np.max(np.abs(probe_basis), axis=0), 1.0)
    d1 = eg[idx1] * (
        1.0 if extension_reg == "tikhonov"
        else (1.0 + deg_sq[idx1]) ** (0.5 * sobolev_order)
    )
    inv_d1 = 1.0 / np.maximum(d1, 1e-30)
    q0, r0 = np.linalg.qr(a_mat[:, idx0], mode="reduced")
    s0 = np.linalg.svd(r0, compute_uv=False)
    if (
        len(s0) < len(idx0) or float(s0[0]) <= 0.0 or float(s0[-1]) <= 1e-12
        * float(s0[0])
    ):
        c, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return c, cond, degree, 0.0, None

    a1 = a_mat[:, idx1]
    q0_a1, q0_rhs = q0.T @ a1, q0.T @ rhs
    rhs_p = rhs - q0 @ q0_rhs
    u1_f, s1, vt1, _, _ = _qr_svd_factor(
        (a1 - q0 @ q0_a1) * inv_d1[None, :], reg_tol
    )
    if len(s1) == 0 or float(s1[0]) <= 0.0:
        c, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return c, cond, degree, 0.0, None

    s2, ut_r = s1 * s1, u1_f.T @ rhs_p
    r0i_e0 = np.linalg.solve(r0.T, probe_basis[:, idx0].T)
    p0_sw = (r0i_e0.T @ q0.T) * sw[None, :]
    e1_eff = ((probe_basis[:, idx1] - r0i_e0.T @ q0_a1) * inv_d1[None, :]) @ vt1.T
    p1_sw = u1_f.T * sw[None, :]
    res0_sq, s_cut = max(
        float(np.dot(rhs_p, rhs_p)) - float(np.dot(ut_r, ut_r)), 0.0
    ), reg_tol * float(s1[0])

    def _rms_amp(lam: float) -> float:
        flt = np.where(s1 > s_cut, s1 / (s2 + lam), 0.0)
        ksw = p0_sw + (e1_eff * flt[None, :]) @ p1_sw
        return float(np.sqrt(np.max(np.sum(ksw * ksw, axis=1))))

    def _res_sq(lam: float) -> float:
        if lam <= 0.0:
            return res0_sq
        rem = (lam / (s2 + lam)) * ut_r
        return res0_sq + float(np.dot(rem, rem))

    if reg_lambda is not None:
        lam_u = float(reg_lambda)
    else:
        lam_min = (
            _log10_bisect(
                _rms_amp, -18.0, 2.0, 12.0, lambda v: v > rms_target, return_hi=True
            )
            if (rms_target is not None and _rms_amp(0.0) > rms_target) else 0.0
        )
        lam_u = lam_min
        if noise_floor > 0.0:
            rt_sq = res0_sq + (noise_floor**2) * w_tot
            if _res_sq(lam_min) < rt_sq:
                lo_m = math.log10(max(lam_min, 1e-24))
                lam_u = _log10_bisect(
                    _res_sq, lo_m, lo_m + 2.0, 10.0, lambda v: v < rt_sq,
                    return_hi=False
                )

    flt = np.where(s1 > s_cut, s1 / (s2 + lam_u), 0.0)
    c1 = inv_d1 * (vt1.T @ (flt * ut_r))
    coeffs = np.zeros(n_modes, dtype=np.float64)
    coeffs[idx0], coeffs[idx1] = np.linalg.solve(r0, q0_rhs - q0_a1 @ c1), c1
    return coeffs, cond_raw, degree, lam_u, _rms_amp(lam_u)


def fit_legendre_agglomerated_extension(
    box_center: np.ndarray | tuple[
        float, float, float
    ], box_width: float, domain: SmoothDomain3D,
    source_fn: Callable[
        [np.ndarray], np.ndarray
    ], degree: int, *, theta_est: float | None = None,
    agglomeration_threshold: float = 0.25, cond_target: float = 200.0,
    weight_scale: float = 0.35,
    reg_tol: float = 1e-13, interior_box_centers: np.ndarray | None = None,
    noise_floor: float = 0.0,
    extension_reg: str = "none", sobolev_order: float = 2.0,
    reg_lambda: float | None = None,
    max_ext_amp: float | None = 25.0, interior_only_reg: bool = False,
) -> AgglomeratedExtensionFit:
    """Fit a well-conditioned polynomial extension via Legendre host agglomeration.
    """
    _validate_extension_reg_args(
        extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp
    )
    c, h, q = np.asarray(box_center, dtype=np.float64), float(box_width), int(degree)
    n_modes = math.comb(q + 3, 3)

    tk, _ = _cached_leggauss(max(q + 1, 8))
    pts_k_all = c[None, :] + (0.5 * h) * np.stack(
        [g.ravel() for g in np.meshgrid(tk, tk, tk, indexing="ij")], axis=1
    )
    in_k = domain.is_inside(pts_k_all)
    pts_k = pts_k_all[in_k]
    th_app = float(theta_est) if theta_est is not None else float(np.mean(in_k))

    gm = np.mean(
        domain.grad_phi(pts_k), axis=0
    ) if len(pts_k) else domain.grad_phi(c[None, :])[0]
    n_out = (
        gm / float(np.linalg.norm(gm)) if float(np.linalg.norm(gm)) >= 1e-30
        else np.array([1.0, 0.0, 0.0])
    )
    rot = _orthonormal_frame_from_normal(n_out)
    probe_phys = pts_k[:: max(1, len(pts_k) // 27)] if (
        interior_only_reg and len(pts_k)
    ) else c[None, :] + (0.5 * h) * _BOX_PROBE_27

    def _fit_brick(
        pts_u, w_u, deg_u, orig, rot_u, zm, zh, strategy, *, radial: bool = True
    ):
        xi_u = ((pts_u - orig[None, :]) @ rot_u - zm[None, :]) / zh[None, :]
        v_u = _eval_orthonormal_legendre_3d(xi_u, deg_u)
        rad = np.exp(
            -0.5 * weight_scale
            * (np.linalg.norm(pts_u - c[None, :], axis=1) / max(h, 1e-15)) ** 2
        ) if (radial and weight_scale > 0.0) else np.ones(len(pts_u))
        sw_u, vals_u = np.sqrt(w_u * rad), source_fn(pts_u)
        a_u = v_u * sw_u[:, None]
        if extension_reg == "none":
            lc, cond = _solve_qr_svd_lsq(a_u, vals_u * sw_u, reg_tol)
            ed, lu, eu = deg_u, 0.0, None
        else:
            xi_p = ((probe_phys - orig[None, :]) @ rot_u - zm[None, :]) / zh[None, :]
            lc, cond, ed, lu, eu = _solve_regularized_legendre_lsq(
                a_u, sw_u, vals_u * sw_u, _eval_orthonormal_legendre_3d(
                    xi_p, deg_u
                ), deg_u, reg_tol,
                extension_reg=extension_reg, noise_floor=noise_floor,
                sobolev_order=sobolev_order,
                reg_lambda=reg_lambda, max_ext_amp=max_ext_amp,
            )
        if not math.isfinite(cond):
            return None
        res_u = float(np.max(np.abs(v_u @ lc - vals_u)) / max(
            float(np.max(np.abs(vals_u))), 1e-30
        ))
        mr = _legendre_to_box_monomials(lc, c, h, deg_u, orig, rot_u, zm, zh)
        mono = mr
        if deg_u < q:
            mono = np.zeros((q + 1,) * 3)
            mono[: deg_u + 1, : deg_u + 1, : deg_u + 1] = mr
        return AgglomeratedExtensionFit(
            mono, c.copy(), h, q, cond, len(pts_u), res_u, strategy,
            orig + zm @ rot_u.T, extension_reg, ed, lu, eu
        )

    best_fit: AgglomeratedExtensionFit | None = None
    if len(pts_k):
        zk = (pts_k - c[None, :]) @ rot
        im = int(np.argmax(zk[:, 0]))
        w_max, w_min = float(zk[im, 0]), float(np.min(zk[:, 0]))
        u_lo, u_hi, v_lo, v_hi = (
            float(zk[:, 1].min()), float(zk[:, 1].max()), float(zk[:, 2].min()),
            float(zk[:, 2].max())
        )
        pp, wc = pts_k[im].copy(), w_max
        for _ in range(5):
            pv, dg = float(domain.phi(pp[None, :])[0]), float(np.dot(
                domain.grad_phi(pp[None, :])[0], n_out
            ))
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
            pv, dg = float(domain.phi(cur[None, :])[0]), float(np.dot(
                domain.grad_phi(cur[None, :])[0], n_out
            ))
            if abs(dg) < 1e-30:
                break
            sw_v -= float(np.clip(pv / dg, -0.5 * h, 0.5 * h))
            cur = c + sw_v * n_out
            if abs(pv) < 1e-14 * h * abs(dg):
                break
        w_max = w_min = sw_v
        u_lo = v_lo = -0.5 * h
        u_hi = v_hi = 0.5 * h
        if interior_only_reg:
            probe_phys = (c + sw_v * n_out)[None, :]

    ln, lt = max(h, w_max - w_min), max(h, u_hi - u_lo, v_hi - v_lo)
    um, vm = 0.5 * (u_lo + u_hi), 0.5 * (v_lo + v_hi)
    ts, ws = _cached_leggauss(q + 1)
    xi_g = np.stack(
        [g.ravel() for g in np.meshgrid(ts, ts, ts, indexing="ij")], axis=1
    )
    w_g = (ws[:, None, None] * ws[None, :, None] * ws[None, None, :]).ravel() / 8.0

    cands = (
        [(0.0, 1.0), (0.2 * h, 0.78), (0.0, 0.60), (0.0, 0.45)] if th_app
        >= agglomeration_threshold else [(0.0, 1.0), (0.0, 0.60), (0.0, 0.45)]
    )
    for ds, st in cands:
        wlb = w_max - ln * st - ds
        zc = np.column_stack([
            0.5 * (w_max + wlb) + 0.5 * (w_max - wlb) * xi_g[:, 0],
            um + 0.5 * lt * st * xi_g[:, 1], vm + 0.5 * lt * st * xi_g[:, 2]
        ])
        pc = c[None, :] + zc @ rot.T
        m = domain.is_inside(pc)
        if int(m.sum()) < max(2 * n_modes, n_modes + 40) or float(m.mean()) < 0.55:
            continue
        pu = np.vstack([pc[m], pts_k]) if len(pts_k) else pc[m]
        wu = np.concatenate([
            w_g[m], np.full(len(pts_k), 0.25 / len(pts_k))
        ]) if len(pts_k) else w_g[m]
        zu = (pu - c[None, :]) @ rot
        fit = _fit_brick(
            pu, wu, q, c, rot, 0.5 * (zu.min(0) + zu.max(0)),
            np.maximum(0.5 * np.ptp(zu, axis=0), 1e-14 * h), "host_brick"
        )
        if fit is not None:
            if best_fit is None or fit.condition_number < best_fit.condition_number:
                best_fit = fit
            if fit.condition_number <= cond_target:
                return fit

    local_pts: np.ndarray | None = None
    tst, _ = _cached_leggauss(max(q + 3, 11))
    xi_st = np.stack(
        [g.ravel() for g in np.meshgrid(tst, tst, tst, indexing="ij")], axis=1
    )
    for hs in (1.0 * h, 1.5 * h):
        pnb = c[None, :] + hs * xi_st
        pin = pnb[domain.is_inside(pnb)]
        pcomb = np.vstack([pin, pts_k]) if len(pts_k) else pin
        if len(pcomb):
            local_pts = pcomb
        if len(pcomb) >= max(n_modes + 16, int(1.4 * n_modes)):
            zu = (pcomb - c[None, :]) @ rot
            fit = _fit_brick(
                pcomb, np.full(len(pcomb), 1.0 / len(pcomb)), q, c, rot,
                0.5 * (zu.min(0) + zu.max(0)),
                np.maximum(0.5 * np.ptp(zu, axis=0), 1e-14 * h), "stencil_legendre"
            )
            if fit is not None:
                if (
                    best_fit is None
                    or fit.condition_number < best_fit.condition_number
                ):
                    best_fit = fit
                if fit.condition_number <= cond_target:
                    return fit

    best_red: AgglomeratedExtensionFit | None = None
    if local_pts is not None and q >= 3:
        for qr in range(q - 1, max(1, q - 3), -1):
            nmr = math.comb(qr + 3, 3)
            if len(local_pts) >= max(nmr + 16, int(1.4 * nmr)):
                zu = (local_pts - c[None, :]) @ rot
                rf = _fit_brick(
                    local_pts, np.full(len(local_pts), 1.0 / len(local_pts)), qr, c,
                    rot, 0.5 * (zu.min(0) + zu.max(0)),
                    np.maximum(0.5 * np.ptp(zu, axis=0), 1e-14 * h),
                    "local_reduced_degree"
                )
                if rf is not None and rf.condition_number <= cond_target:
                    best_red = rf
                    break

    hc, sh = _find_inscribed_host_cube(c, h, domain, interior_box_centers)
    pts_h = hc[None, :] + sh * xi_g
    if len(pts_k):
        vk = _eval_orthonormal_legendre_3d((pts_k - hc[None, :]) / sh, q)
        rn2 = np.sum(vk * vk, axis=1)
        wk = np.exp(-0.5 * (np.linalg.norm(
            pts_k - c[None, :], axis=1
        ) / max(0.75 * h, 1e-15)) ** 2) / np.maximum(rn2, 1.0)
        if (tlev := float(np.sum(wk * rn2))) > 20.0:
            wk *= 20.0 / tlev
        pa, wa = np.vstack([pts_h, pts_k]), np.concatenate([w_g, wk])
    else:
        pa, wa = pts_h, w_g
    agg = _fit_brick(
        pa, wa, q, hc, np.eye(3), np.zeros(3), np.full(3, sh), "host_agglomeration",
        radial=False
    )
    assert agg is not None

    if best_fit is not None and best_fit.condition_number <= max(cond_target, 450.0):
        return best_fit
    hd = float(np.linalg.norm(hc - c) / max(h, 1e-30))
    if (
        best_red is not None and hd > 0.75
        and best_red.fit_residual < agg.fit_residual
    ):
        return best_red
    if hd > 0.75 and (agg.fit_residual > 1e-6 or agg.condition_number > cond_target):
        warnings.warn(
            f"fit_legendre_agglomerated_extension fell back to distant "
            f"host_agglomeration "
            f"(host distance {hd:.2f} h, fit_residual={agg.fit_residual:.2e}, "
            f"cond={agg.condition_number:.1f}).",
            UserWarning, stacklevel=2,
        )
    return agg


def fit_naive_monomial_extension(
    box_center: np.ndarray | tuple[
        float, float, float
    ], box_width: float, domain: SmoothDomain3D,
    source_fn: Callable[
        [np.ndarray], np.ndarray
    ], degree: int, *, nodes_per_axis: int | None = None,
) -> AgglomeratedExtensionFit:
    """Naive raw-monomial fit using ONLY interior samples inside ``K`` (baseline)."""
    c, h, q = np.asarray(box_center, dtype=np.float64), float(box_width), int(degree)
    t1, _ = _cached_leggauss(
        int(nodes_per_axis) if nodes_per_axis is not None else max(q + 2, 8)
    )
    loc_s = np.stack(
        [g.ravel() for g in np.meshgrid(t1, t1, t1, indexing="ij")], axis=1
    )
    pts_all = c[None, :] + (0.5 * h) * loc_s
    m = domain.is_inside(pts_all)
    pts_in, s_in = pts_all[m], loc_s[m]
    exps = _total_degree_exponents(q)
    if len(pts_in) == 0:
        return AgglomeratedExtensionFit(
            np.zeros((q + 1,) * 3), c.copy(), h, q, float("inf"), 0, float("inf"),
            "naive_monomial", c.copy()
        )
    vals_in = source_fn(pts_in)
    pv = [np.vander(s_in[:, a], N=q + 1, increasing=True) for a in range(3)]
    des = pv[0][:, exps[:, 0]] * pv[1][:, exps[:, 1]] * pv[2][:, exps[:, 2]]
    c_vec, cond = _solve_qr_svd_lsq(des, vals_in, 1e-13)
    mono = np.zeros((q + 1,) * 3, dtype=np.float64)
    mono[exps[:, 0], exps[:, 1], exps[:, 2]] = c_vec
    res = float(np.max(np.abs(des @ c_vec - vals_in)) / max(
        float(np.max(np.abs(vals_in))), 1e-30
    ))
    return AgglomeratedExtensionFit(
        mono, c.copy(), h, q, cond, len(pts_in), res, "naive_monomial", c.copy()
    )
