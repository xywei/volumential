# SPDX-License-Identifier: MIT
"""Analytic local-ball PDE expansions and off-surface BBQ evaluation helpers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import special

from volumential.fmm._bie_common.quadrature import (
    eval_intrinsic_patch_chart,
    eval_patch_tensor_grid,
    sinh_1d_rule,
)
from volumential.fmm.compressed_bbq.geometry import closest_point_on_patch_batch
from volumential.fmm.compressed_bbq.kernels import (
    BBQKernelSpec,
    KernelFamily,
    eval_windowed_kernel,
)


def eval_solid_harmonics_and_grad(
    xyz: np.ndarray, radius: float, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate pole-free Cartesian regular solid harmonics and gradients."""
    pts, ir = np.asarray(xyz, float), 1.0 / float(radius)
    x, y, z = pts[:, 0] * ir, pts[:, 1] * ir, pts[:, 2] * ir
    r2, n_p, n_m = x * x + y * y + z * z, len(x), (order + 1) ** 2
    val, g = np.empty((n_p, n_m)), np.empty((n_p, n_m, 3))
    s2, zxy = math.sqrt(2.0), x + 1j * y

    def _st(ell: int, m: int, f: np.ndarray, dfs: tuple[np.ndarray, ...]) -> None:
        b, sc = ell * ell + ell, (1.0 if m == 0 else s2)
        val[:, b + m] = sc * np.real(f)
        for ax, df in enumerate(dfs):
            g[:, b + m, ax] = sc * np.real(df) * ir
        if m != 0:
            val[:, b - m] = s2 * np.imag(f)
            for ax, df in enumerate(dfs):
                g[:, b - m, ax] = s2 * np.imag(df) * ir

    zm = np.full(n_p, 1.0 / math.sqrt(4.0 * math.pi) + 0j, np.complex128)
    dxm, dym, dzm = (np.zeros(n_p, np.complex128) for _ in range(3))
    for m in range(order + 1):
        if m > 0:
            fac = math.sqrt((2 * m + 1) / (2.0 * m))
            oz, ox, oy, oz_ = zm, dxm, dym, dzm
            zm, dxm = fac * zxy * oz, fac * (oz + zxy * ox)
            dym, dzm = fac * (1j * oz + zxy * oy), fac * (zxy * oz_)
        _st(m, m, zm, (dxm, dym, dzm))
        p2, x2, y2, z2 = zm, dxm, dym, dzm
        if m + 1 <= order:
            f1 = math.sqrt(2 * m + 3)
            p1, x1, y1, z1 = f1 * z * p2, f1 * z * x2, f1 * z * y2, f1 * (
                p2 + z * z2
            )
            _st(m + 1, m, p1, (x1, y1, z1))
            for ell in range(m + 2, order + 1):
                den = ell * ell - m * m
                c1 = math.sqrt((4 * ell * ell - 1) / den)
                num2 = (2 * ell + 1) * ((ell - 1) ** 2 - m * m)
                c2 = math.sqrt(num2 / ((2 * ell - 3) * den))
                pl = c1 * z * p1 - c2 * r2 * p2
                xl = c1 * z * x1 - c2 * (2.0 * x * p2 + r2 * x2)
                yl = c1 * z * y1 - c2 * (2.0 * y * p2 + r2 * y2)
                zl = c1 * (p1 + z * z1) - c2 * (2.0 * z * p2 + r2 * z2)
                _st(ell, m, pl, (xl, yl, zl))
                p2, x2, y2, z2, p1, x1, y1, z1 = p1, x1, y1, z1, pl, xl, yl, zl
    return val, g


def eval_bbq_regular_basis(
    xyz: np.ndarray, radius: float, order: int,
    *, family: KernelFamily = "laplace", param: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate regular local-ball PDE basis inside ``B(c, radius)``."""
    fv, fg = eval_solid_harmonics_and_grad(xyz, radius, order)
    if family in ("laplace", "stokeslet"):
        return fv, fg
    r = np.linalg.norm(np.asarray(xyz, float), axis=-1)
    sr = np.where(r > 1e-30, r, 1.0)
    rho, z, zr = sr / float(radius), param * sr, param * float(radius)
    out, iy, df, pz, rp = np.empty_like(fv), family == "yukawa", 1.0, 1.0, np.ones(
        len(r)
    )
    for ell in range(order + 1):
        if ell > 0:
            df, pz, rp = df * (2 * ell + 1), pz * zr, rp * rho
        sc = float(special.spherical_in(ell, zr)) if iy else (pz / df)
        bs = special.spherical_in(ell, z) if iy else special.spherical_jn(ell, z)
        l0 = (pz / df) / max(sc, 1e-300) if iy else 1.0
        rat = np.where(r > 1e-8 * radius, (bs / max(sc, 1e-300)) / rp, l0)
        out[:, ell * ell : (ell + 1) ** 2] = (
            rat[:, None] * fv[:, ell * ell : (ell + 1) ** 2]
        )
    return out, None


def eval_bbq_outgoing_and_grad(
    xyz: np.ndarray, radius: float, order: int,
    *, family: KernelFamily = "laplace", param: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate singular outgoing local-ball harmonics and exact gradients."""
    pts = np.asarray(xyz, float)
    fv, fg = eval_solid_harmonics_and_grad(pts, radius, order)
    r2 = np.sum(pts * pts, axis=-1)
    r, ir = np.sqrt(np.maximum(r2, 1e-30)), 1.0 / float(radius)
    if family in ("laplace", "stokeslet"):
        out, grd = np.empty_like(fv), np.empty_like(fg)
        rr, yr2 = float(radius) / r, pts / np.maximum(r2, 1e-30)[:, None]
        pb, rr2 = rr.copy(), rr * rr
        for ell in range(order + 1):
            i0, i1 = ell * ell, (ell + 1) ** 2
            sc = (pb * (ir / (2 * ell + 1)))[:, None]
            out[:, i0:i1] = sc * fv[:, i0:i1]
            grd[:, i0:i1] = sc[:, :, None] * (
                fg[:, i0:i1] - (2 * ell + 1) * fv[:, i0:i1, None] * yr2[:, None]
            )
            pb = pb * rr2
        return out, grd
    iy = family == "yukawa"
    dt = np.float64 if iy else np.complex128
    out, grd = np.empty(fv.shape, dt), np.empty(fg.shape, dt)
    ud, z, zr = pts / r[:, None], param * r, param * float(radius)
    rad = [
        special.spherical_kn(e, z) if iy
        else (special.spherical_jn(e, z) + 1j * special.spherical_yn(e, z))
        for e in range(order + 2)
    ]
    df, pz, irp, irh = 1.0, 1.0, np.ones_like(r), float(radius) / r
    for ell in range(order + 1):
        if ell > 0:
            df, pz, irp = df * (2 * ell + 1), pz * zr, irp * irh
        i0, i1 = ell * ell, (ell + 1) ** 2
        sc = (
            (2.0 * param / math.pi) * float(special.spherical_in(ell, zr))
            if iy else (1j * param * (pz / df))
        )
        ql, qpl = sc * rad[ell] * irp, -sc * param * rad[ell + 1] * irp
        out[:, i0:i1] = ql[:, None] * fv[:, i0:i1]
        grd[:, i0:i1] = (
            ql[:, None, None] * fg[:, i0:i1]
            + (qpl[:, None] * fv[:, i0:i1])[:, :, None] * ud[:, None]
        )
    return out, grd


@dataclass(frozen=True)
class LocalBallExpansion:
    """Precomputed local-ball PDE expansion for :math:`O(1)` target evaluation."""

    center: np.ndarray
    radius: float
    order: int
    spec: BBQKernelSpec
    coeffs: np.ndarray

    @property
    def n_modes(self) -> int:
        """Number of scalar spherical modes ``(order + 1) ** 2``."""
        return (self.order + 1) * (self.order + 1)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the local-ball potential at arbitrary targets inside the ball."""
        xmc = np.atleast_2d(np.asarray(targets, np.float64)) - self.center[None]
        if self.spec.is_stokeslet:
            bv, bg = eval_solid_harmonics_and_grad(xmc, self.radius, self.order)
            hg = np.einsum("mnd,nk->mdk", bg, self.coeffs)
            return 0.5 * (
                bv @ self.coeffs[:, :3] + hg[:, :, 3]
                - np.einsum("mb,mab->ma", xmc, hg[:, :, :3])
            )
        bv = eval_bbq_regular_basis(
            xmc, self.radius, self.order,
            family=self.spec.family, param=self.spec.param,
        )[0]
        return bv @ self.coeffs


def _apply_sym6_vec(k6: np.ndarray, fw: np.ndarray) -> np.ndarray:
    """Apply symmetric 6-channel Stokeslet kernel ``(6, M, N)`` to ``(N, 3)``."""
    f0, f1, f2 = fw[:, 0], fw[:, 1], fw[:, 2]
    return np.stack([
        k6[0] @ f0 + k6[1] @ f1 + k6[2] @ f2,
        k6[1] @ f0 + k6[3] @ f1 + k6[4] @ f2,
        k6[2] @ f0 + k6[4] @ f1 + k6[5] @ f2,
    ], axis=-1)


def _assemble_ball_quad_sources(
    op: Any, c_pt: np.ndarray, radius: float, densities: np.ndarray,
    *, order: int, multi_rhs: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble adaptive very-near/mid/far quadrature sources for one local ball."""
    s = op.surface
    n_p, nb, q, is_st = s.n_panels, s.n_b, s.quad_order, op.spec.is_stokeslet
    cd = np.linalg.norm(s.panel_centers - c_pt[None], axis=-1)
    if multi_rhs:
        nd = np.min(np.linalg.norm(s.panel_nodes - c_pt[None, None], axis=-1), 1)
        vn = nd <= max(2.2 * radius, 0.55 * s.mean_panel_h)
        mid = (~vn) & (
            (nd <= max(4.0 * radius, 1.2 * s.mean_panel_h))
            | (cd <= 1.8 * s.panel_radii + 2.5 * radius)
        )
        nsh = 20 if order >= 18 else (16 if op.config.tol <= 5e-8 else 14)
        pwb = 1.0 if order >= 18 else (1.1 if op.config.tol <= 5e-8 else 1.4)
        dfl = 0.12
    else:
        vn = cd <= (s.panel_radii + 2.8 * radius)
        mid = (~vn) & (cd <= (2.4 * s.panel_radii + 4.0 * radius))
        nsh, pwb, dfl = (20, 1.0, 0.15) if op.config.tol <= 5e-8 else (16, 1.4, 0.15)
    vni, midi, fari = (
        np.flatnonzero(vn), np.flatnonzero(mid), np.flatnonzero(~(vn | mid))
    )
    d3 = (
        densities.reshape(-1, n_p, nb) if multi_rhs else (
            np.transpose(densities.reshape(n_p, nb, 3), (2, 0, 1)) if is_st
            else densities.reshape(1, n_p, nb)
        )
    )
    nch, d4 = d3.shape[0], d3.reshape(-1, n_p, q, q)
    yp, np_, wp, dp = [], [], [], []
    for pid in map(int, vni):
        ptp = s.panel_nodes[pid]
        uc, vc, _, dc = closest_point_on_patch_batch(c_pt[None], ptp, s.gl_x)
        dr = max(float(dc[0]), dfl)
        uq, wuq = sinh_1d_rule(float(uc[0]), dr, n_pts=nsh, panel_width=pwb)
        vq, wvq = sinh_1d_rule(float(vc[0]), dr, n_pts=nsh, panel_width=pwb)
        y2, n2, jc, luq, lvq = eval_patch_tensor_grid(
            np.ascontiguousarray(ptp.reshape(q, q * 3)), s.gl_x, uq, vq
        )
        yp.append(y2.reshape(-1, 3))
        np_.append(n2.reshape(-1, 3))
        wp.append((jc * (wuq[:, None] * wvq[None])).ravel())
        dp.append(np.matmul(np.matmul(luq, d4[:, pid]), lvq.T).reshape(nch, -1).T)
    if len(midi) > 0:
        op._ensure_off_surface_upsampling()
        yp.append(op._bbq_up_nodes[midi].reshape(-1, 3))
        np_.append(op._bbq_up_normals[midi].reshape(-1, 3))
        wp.append(op._bbq_up_weights[midi].reshape(-1))
        if multi_rhs:
            dp.append(np.column_stack([
                op._upsample_density(densities[r])[midi].reshape(-1)
                for r in range(nch)
            ]))
        else:
            du = op._upsample_density(densities)[midi]
            dp.append(du.reshape(-1, 3) if is_st else du.reshape(-1, 1))
    if len(fari) > 0:
        yp.append(s.panel_nodes[fari].reshape(-1, 3))
        np_.append(s.panel_normals[fari].reshape(-1, 3))
        wp.append(s.panel_weights[fari].reshape(-1))
        dp.append(d3[:, fari].reshape(nch, -1).T)
    d_out = np.vstack(dp)
    if not (multi_rhs or is_st):
        d_out = d_out[:, 0]
    return np.vstack(yp), np.vstack(np_), np.concatenate(wp), d_out


def _build_local_ball_impl(
    op: Any, center: np.ndarray, radius: float, density: np.ndarray,
    *, order: int | None = None, multi_rhs: bool = False,
) -> LocalBallExpansion:
    """Build an analytic :class:`LocalBallExpansion` around ``center``."""
    cpt = np.asarray(center, float).reshape(3)
    p = op._bbq_order if order is None else int(order)
    ys, ns, ws, ds = _assemble_ball_quad_sources(
        op, cpt, float(radius), np.asarray(density), order=p, multi_rhs=multi_rhs
    )
    ymc = ys - cpt[None]
    ov, og = eval_bbq_outgoing_and_grad(
        ymc, radius, p, family=op.spec.family, param=op.spec.param
    )
    if op.spec.is_stokeslet:
        cf = np.column_stack([
            *(ov.T @ (ds[:, c] * ws) for c in range(3)),
            ov.T @ (np.sum(ymc * ds, axis=-1) * ws),
        ])
    else:
        bm = np.sum(og * ns[:, None], axis=-1) if op.spec.is_double else ov
        cf = bm.T @ (ds * (ws[:, None] if multi_rhs else ws))
    return LocalBallExpansion(
        cpt, float(radius), p, op.spec, np.ascontiguousarray(cf)
    )


def _safe_ball_radius_impl(
    op: Any, x_star: np.ndarray, normal: np.ndarray, side: float, h_local: float
) -> float:
    """Choose maximum safe ball radius ``R`` strictly non-crossing ``Gamma``."""
    rc = 0.38 * h_local
    op._ensure_off_surface_upsampling()
    np_ = np.argsort(
        np.linalg.norm(op.surface.panel_centers - x_star[None], axis=-1)
    )
    chk = op._bbq_up_nodes[np_[: min(12, op.surface.n_panels)]].reshape(-1, 3)
    for _ in range(8):
        d = np.linalg.norm(chk - (x_star + side * rc * normal)[None], axis=-1)
        if float(np.min(d)) >= 0.96 * rc:
            return rc
        rc *= 0.72
    return max(rc, 0.05 * h_local)


def _evaluate_off_surface_impl(
    op: Any, targets: np.ndarray, density: np.ndarray, *, order: int | None = None,
    return_ball_count: bool = False, ball_radius_scale: float | None = None,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Evaluate layer potential at arbitrary off-surface points (1 or many RHS)."""
    tp = np.atleast_2d(np.asarray(targets, float))
    if tp.ndim != 2 or tp.shape[1] != 3:
        raise ValueError(f"Expected targets of shape (M, 3), got {tp.shape}")
    mt, s = len(tp), op.surface
    np_, nb, dens = s.n_panels, s.n_b, np.asarray(density)
    multi = (not op.spec.is_stokeslet) and dens.ndim == 2
    is_c = op.spec.is_complex or bool(np.iscomplexobj(dens))
    dt = np.complex128 if is_c else np.float64
    out = (
        np.zeros((dens.shape[0], mt), dt) if multi
        else (np.zeros((mt, 3)) if op.spec.is_stokeslet else np.zeros(mt, dt))
    )
    if mt == 0:
        return (out, 0) if return_ball_count else out
    lb = (
        np.linalg.norm(tp[:, None] - s.panel_centers[None], axis=-1)
        - s.panel_radii[None]
    )
    thr = (
        (0.55 if s.quad_order >= 10 else 0.75)
        if (multi or ball_radius_scale is not None) else 0.85
    )
    icl = np.min(lb, axis=1) <= thr * s.max_panel_h
    fi, ci = np.flatnonzero(~icl), np.flatnonzero(icl)
    if len(fi) > 0:
        narg = s.normals[None] if op.spec.is_double else None
        kf = eval_windowed_kernel(tp[fi, None] - s.nodes[None], narg, op.spec)
        if op.spec.is_stokeslet:
            fw = dens.reshape(np_ * nb, 3).astype(float, copy=False)
            out[fi] = _apply_sym6_vec(kf, fw * s.quad_weights[:, None])
        elif multi:
            out[:, fi] = (dens.astype(dt, copy=False) * s.quad_weights[None]) @ kf.T
        else:
            out[fi] = kf @ (
                dens.reshape(np_ * nb).astype(dt, copy=False) * s.quad_weights
            )
    n_b = 0
    if len(ci) > 0:
        ncl, p = len(ci), (op._bbq_order if order is None else int(order))
        xsa, nsa = np.empty((ncl, 3)), np.empty((ncl, 3))
        da, sa, ha = np.full(ncl, float("inf")), np.ones(ncl), np.empty(ncl)
        nchk = 5 if (multi or ball_radius_scale is not None) else 4
        for li, tid in enumerate(ci):
            for pid in map(int, np.argsort(lb[tid])[: min(nchk, np_)]):
                us, vs, ds, _ = closest_point_on_patch_batch(
                    tp[tid : tid + 1], s.panel_nodes[pid], s.gl_x
                )
                if float(ds[0]) < da[li]:
                    ps, nrs, _ = eval_intrinsic_patch_chart(
                        s.panel_nodes[pid], s.gl_x, us, vs
                    )
                    da[li], xsa[li], nsa[li] = float(ds[0]), ps[0], nrs[0]
                    ha[li] = float(s.panel_widths[pid])
                    dot = float(np.dot(tp[tid] - ps[0], nrs[0]))
                    sa[li] = -1.0 if dot < 0.0 else 1.0
        unc = np.ones(ncl, bool)
        for sd in np.argsort(da):
            if not unc[sd]:
                continue
            xst, nst = xsa[sd], nsa[sd]
            side, hl, dsd = float(sa[sd]), float(ha[sd]), float(da[sd])
            sr = rad = op._safe_ball_radius(xst, nst, side, hl)
            if ball_radius_scale is not None:
                rad = max(
                    min(sr, max(float(ball_radius_scale) * hl, 0.65 * dsd)),
                    0.05 * hl,
                )
                if dsd > 1.85 * rad:
                    rad = min(sr, 0.65 * dsd)
            ctr, rem = xst + side * rad * nst, np.flatnonzero(unc)
            drem = np.linalg.norm(tp[ci[rem]] - ctr[None], axis=-1)
            cov = rem[(sa[rem] == side) & (drem <= 0.9999999 * rad)]
            if sd not in cov:
                cov = np.append(cov, sd)
            n_b += 1
            val = _build_local_ball_impl(
                op, ctr, rad, dens, order=p, multi_rhs=multi
            ).evaluate(tp[ci[cov]])
            if multi:
                out[:, ci[cov]] = val.T
            else:
                out[ci[cov]] = val
            unc[cov] = False
    return (out, n_b) if return_ball_count else out
