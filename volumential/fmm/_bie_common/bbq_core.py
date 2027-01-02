# SPDX-License-Identifier: MIT
"""Shared BBQ kernel, solid-harmonic basis, local-ball, and off-surface core."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from scipy import special

from volumential.fmm._bie_common.patch_surface import closest_point_on_patch_batch
from volumential.fmm._bie_common.quadrature import (
    eval_intrinsic_patch_chart,
    eval_patch_tensor_grid,
    sinh_1d_rule,
)
from volumential.fmm._bie_common.special_lir import MAX_ORDER, build_sh_tables
from volumential.kernels.greens import (
    eval_scalar_dl_grad_y,
    eval_scalar_sl_greens,
    eval_vector_sl_greens_3d,
)


_I4P, _I8P = 1.0 / (4.0 * math.pi), 1.0 / (8.0 * math.pi)
_SPI, _P32 = math.sqrt(math.pi), math.pi**1.5
_SYM6_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
_SH_TABLES = build_sh_tables()


def apply_sym6_vec(k6: np.ndarray, fw: np.ndarray) -> np.ndarray:
    """Apply symmetric 6-channel Stokeslet kernel ``(6, M, N)`` to ``(N, 3)``."""
    f0, f1, f2 = fw[:, 0], fw[:, 1], fw[:, 2]
    return np.stack([
        k6[0] @ f0 + k6[1] @ f1 + k6[2] @ f2,
        k6[1] @ f0 + k6[3] @ f1 + k6[4] @ f2,
        k6[2] @ f0 + k6[4] @ f1 + k6[5] @ f2,
    ], axis=-1)


def _eval_stokeslet_window(
    diff: np.ndarray, rt: np.ndarray, r: np.ndarray, sr2: np.ndarray,
    nz: np.ndarray, part: str, sig: float | None,
) -> np.ndarray:
    if part == "full":
        t = eval_vector_sl_greens_3d(diff, family="stokes")
        return np.stack([t[..., a, b] for a, b in _SYM6_PAIRS], axis=0)
    assert sig is not None
    dx, dy, dz = diff[..., 0], diff[..., 1], diff[..., 2]
    u = rt / sig
    act = (nz & (u < 6.5)) if part == "short" else (u < 6.5)
    if part == "short":
        ci, cd = np.zeros_like(r), np.zeros_like(r)
        if np.any(act):
            ua = u[act]
            ga = (2.0 / (_SPI * sig)) * np.exp(-(ua * ua))
            er = special.erfc(ua) / r[act]
            ci[act], cd[act] = _I8P * (er - ga), _I8P * (er + ga) / sr2[act]
    else:
        ci, cd = np.where(nz, _I8P / r, 0.0), np.where(nz, _I8P / (r * sr2), 0.0)
        if np.any(act):
            ua, sm = u[act], rt[act] < 1e-3 * sig
            u2 = np.where(sm, ua * ua, 0.0)
            cis = (1.0 - (2 / 3) * u2 + 0.3 * u2 * u2) / (2.0 * _P32 * sig)
            cds = (1.0 - 0.6 * u2 + (3 / 14) * u2 * u2) / (6.0 * _P32 * sig**3)
            ga = (2.0 / (_SPI * sig)) * np.exp(-(ua * ua))
            er = np.where(sm, 0.0, special.erf(ua) / r[act])
            ci[act] = np.where(sm, cis, _I8P * (er + ga))
            cd[act] = np.where(sm, cds, _I8P * (er - ga) / sr2[act])
    return np.stack([
        ci + cd * dx * dx, cd * dx * dy, cd * dx * dz,
        ci + cd * dy * dy, cd * dy * dz, ci + cd * dz * dz,
    ], axis=0)


def _eval_scalar_window(
    diff: np.ndarray, normals: np.ndarray | None, spec: Any,
    rt: np.ndarray, r: np.ndarray, r2: np.ndarray, sr2: np.ndarray,
    nz: np.ndarray, part: str, sig: float | None,
) -> np.ndarray:
    fam, par, dl = str(spec.family), float(spec.param), bool(spec.is_double)
    if part == "full":
        if not dl:
            return eval_scalar_sl_greens(diff, dim=3, family=fam, param=par)
        assert normals is not None
        g = eval_scalar_dl_grad_y(diff, dim=3, family=fam, param=par)
        return np.sum(g * normals, axis=-1)
    assert sig is not None
    ih, iy, ir3, u = fam == "helmholtz", fam == "yukawa", 1.0 / (r * sr2), rt / sig
    nd = np.sum(diff * normals, axis=-1) if (dl and normals is not None) else None
    if iy:
        ap, uc = 0.5 * par * sig, 6.5 + 0.5 * par * sig
        out = (
            np.zeros_like(r)
            if part == "short"
            else _eval_scalar_window(
                diff, normals, spec, rt, r, r2, sr2, nz, "full", None
            )
        )
        act = (nz & (u < uc)) if part == "short" else (u < uc)
        if np.any(act):
            ua, ra = u[act], r[act]
            env = np.exp(-(ua * ua + ap * ap))
            am, ap_ = env * special.erfcx(ua - ap), env * special.erfcx(ua + ap)
            eap = math.exp(-(ap * ap))
            l0 = eap / (2.0 * _P32 * sig) - _I4P * par * float(special.erfc(ap))
            d3 = eap / (_P32 * sig**3) - par * par * l0
            if not dl:
                gs = (0.5 * _I4P) * (am + ap_) / ra
                out[act] = (
                    gs
                    if part == "short"
                    else np.where(
                        rt[act] < 1e-3 * sig,
                        l0 - (d3 / 6.0) * r2[act],
                        out[act] - gs,
                    )
                )
            else:
                assert nd is not None
                nda = nd[act]
                fs = (am + ap_) + (par * ra) * (am - ap_) + (4.0 / _SPI) * ua * env
                ks = (0.5 * _I4P) * nda * fs * ir3[act]
                out[act] = (
                    ks
                    if part == "short"
                    else np.where(
                        rt[act] < 2e-3 * sig, nda * (d3 / 3.0), out[act] - ks
                    )
                )
        return out
    if part == "short":
        out, act = np.zeros_like(r), nz & (u < 6.5)
        if np.any(act):
            ua, ra = u[act], r[act]
            eu = special.erfc(ua)
            if not dl:
                v = _I4P * eu / ra
                out[act] = v * np.cos(par * ra) if ih else v
            else:
                assert nd is not None
                f0 = eu + (2.0 / _SPI) * ua * np.exp(-(ua * ua))
                fac = (
                    f0 * np.cos(par * ra) + (par * ra) * eu * np.sin(par * ra)
                    if ih
                    else f0
                )
                out[act] = _I4P * nd[act] * fac * ir3[act]
        return out
    if not dl:
        rv = np.where(nz, _I4P * (np.cos(par * r) if ih else 1.0) / r, 0.0)
        act = u < 6.5
        if np.any(act):
            ua, ra, sm = u[act], rt[act], rt[act] < 1e-3 * sig
            u2 = np.where(sm, ua * ua, 0.0)
            p6 = 0.0 if ih else (u2**3) / 42.0
            lim = (1.0 - u2 / 3.0 + 0.1 * u2 * u2 - p6) / (2.0 * _P32 * sig)
            ev = _I4P * special.erf(ua) / r[act]
            if ih:
                ck = np.cos(par * ra)
                lim, ev = lim * ck, ev * ck
            rv[act] = np.where(sm, lim, ev)
        if not ih:
            return rv
        return rv + 1j * (_I4P * par) * np.sinc((par / math.pi) * rt)
    assert nd is not None
    kr = par * rt
    ck, sk = (np.cos(kr), np.sin(kr)) if ih else (None, None)
    num: Any = (ck + kr * sk) if ih else 1.0  # type: ignore[operator]
    rv = np.where(nz, _I4P * nd * num * ir3, 0.0)
    act = u < 6.5
    if np.any(act):
        ua, nda, sm = u[act], nd[act], rt[act] < 2e-3 * sig
        eu = special.erf(ua)
        f0 = eu - (2.0 / _SPI) * ua * np.exp(-(ua * ua))
        if ih:
            assert ck is not None and sk is not None
            fl = f0 * ck[act] + kr[act] * eu * sk[act]
            c0 = 4.0 / (3.0 * _SPI * sig**3) + 2.0 * par * par / (_SPI * sig)
            lim = nda * _I4P * c0
        else:
            u2 = np.where(sm, ua * ua, 0.0)
            fl = f0
            lim = (nda / (3.0 * _P32 * sig**3)) * (
                1.0 - 0.6 * u2 + (3.0 / 14.0) * u2 * u2
            )
        rv[act] = np.where(sm, lim, _I4P * nda * fl * ir3[act])
    if not ih:
        return rv
    assert ck is not None and sk is not None
    iml = nd * _I4P * (par**3 / 3.0) * (1.0 - 0.1 * kr * kr + kr**4 / 280.0)
    imv = np.where(rt < 2e-3 * sig, iml, _I4P * nd * (sk - kr * ck) * ir3)
    return rv + 1j * imv


def eval_windowed_kernel(
    diff: np.ndarray,
    normals: np.ndarray | None,
    spec: Any,
    *,
    part: Literal["full", "short", "long"] = "full",
    sigma: float | None = None,
) -> np.ndarray:
    """Evaluate full, windowed short-range, or smooth long-range 3D kernel."""
    if part != "full" and (sigma is None or sigma <= 0.0):
        raise ValueError("sigma > 0 is required for part='short' or 'long'")
    r2 = np.sum(diff * diff, axis=-1)
    nz, rt = r2 > 1e-28, np.sqrt(r2)
    sr2, r = np.where(nz, r2, 1.0), np.where(nz, rt, 1.0)
    if spec.is_stokeslet:
        return _eval_stokeslet_window(diff, rt, r, sr2, nz, part, sigma)
    if spec.is_double and normals is None:
        raise ValueError("normals array is required for double-layer kernel")
    return _eval_scalar_window(diff, normals, spec, rt, r, r2, sr2, nz, part, sigma)


def greens_boundary_data_3d(
    nodes: np.ndarray, normals: np.ndarray, spec: Any, src: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return exact interior-regular PDE boundary data ``(u, du/dn)``."""
    if spec.family not in ("laplace", "yukawa", "helmholtz"):
        raise ValueError("greens_boundary_data_3d is for scalar PDEs only")
    df = nodes - src[None]
    u = eval_scalar_sl_greens(df, dim=3, family=spec.family, param=spec.param)
    g = eval_scalar_dl_grad_y(df, dim=3, family=spec.family, param=spec.param)
    return u, -np.sum(g * normals, axis=-1)


def eval_solid_harmonics_and_grad(
    xyz: np.ndarray, radius: float, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate pole-free Cartesian regular solid harmonics and gradients."""
    pts, ir = np.asarray(xyz, float), 1.0 / float(radius)
    x, y, z = pts[:, 0] * ir, pts[:, 1] * ir, pts[:, 2] * ir
    r2, n_p, n_m = x * x + y * y + z * z, len(x), (order + 1) ** 2
    val, g = np.empty((n_p, n_m)), np.empty((n_p, n_m, 3))
    s2, zxy, use_t = math.sqrt(2.0), x + 1j * y, order <= MAX_ORDER
    sh_fac, sh_f1, sh_c1, sh_c2 = _SH_TABLES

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
            fac = float(sh_fac[m]) if use_t else math.sqrt((2 * m + 1) / (2.0 * m))
            oz, ox, oy, oz_ = zm, dxm, dym, dzm
            zm, dxm = fac * zxy * oz, fac * (oz + zxy * ox)
            dym, dzm = fac * (1j * oz + zxy * oy), fac * (zxy * oz_)
        _st(m, m, zm, (dxm, dym, dzm))
        p2, x2, y2, z2 = zm, dxm, dym, dzm
        if m + 1 <= order:
            f1 = float(sh_f1[m]) if use_t else math.sqrt(2 * m + 3)
            p1, x1 = f1 * z * p2, f1 * z * x2
            y1, z1 = f1 * z * y2, f1 * (p2 + z * z2)
            _st(m + 1, m, p1, (x1, y1, z1))
            for ell in range(m + 2, order + 1):
                if use_t:
                    c1, c2 = float(sh_c1[ell, m]), float(sh_c2[ell, m])
                else:
                    den = ell * ell - m * m
                    c1 = math.sqrt((4 * ell * ell - 1) / den)
                    c2 = math.sqrt(
                        (2 * ell + 1) * ((ell - 1) ** 2 - m * m)
                        / ((2 * ell - 3) * den)
                    )
                pl = c1 * z * p1 - c2 * r2 * p2
                xl = c1 * z * x1 - c2 * (2.0 * x * p2 + r2 * x2)
                yl = c1 * z * y1 - c2 * (2.0 * y * p2 + r2 * y2)
                zl = c1 * (p1 + z * z1) - c2 * (2.0 * z * p2 + r2 * z2)
                _st(ell, m, pl, (xl, yl, zl))
                p2, x2, y2, z2, p1, x1, y1, z1 = p1, x1, y1, z1, pl, xl, yl, zl
    return val, g


def eval_bbq_regular_basis(
    xyz: np.ndarray,
    radius: float,
    order: int,
    *,
    family: str = "laplace",
    param: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate regular local-ball PDE basis inside ``B(c, radius)``."""
    fv, fg = eval_solid_harmonics_and_grad(xyz, radius, order)
    if family in ("laplace", "stokeslet"):
        return fv, fg
    r = np.linalg.norm(np.asarray(xyz, float), axis=-1)
    sr = np.where(r > 1e-30, r, 1.0)
    rho, z, zr = sr / float(radius), param * sr, param * float(radius)
    out, iy = np.empty_like(fv), family == "yukawa"
    df, pz, rp = 1.0, 1.0, np.ones(len(r))
    for ell in range(order + 1):
        if ell > 0:
            df, pz, rp = df * (2 * ell + 1), pz * zr, rp * rho
        sc = float(special.spherical_in(ell, zr)) if iy else (pz / df)
        bs = special.spherical_in(ell, z) if iy else special.spherical_jn(ell, z)
        l0 = (pz / df) / max(sc, 1e-300) if iy else 1.0
        rat = np.where(r > 1e-8 * radius, (bs / max(sc, 1e-300)) / rp, l0)
        sl = slice(ell * ell, (ell + 1) ** 2)
        out[:, sl] = rat[:, None] * fv[:, sl]
    return out, None


def eval_bbq_outgoing_and_grad(
    xyz: np.ndarray,
    radius: float,
    order: int,
    *,
    family: str = "laplace",
    param: float = 0.0,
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
            sl = slice(ell * ell, (ell + 1) ** 2)
            sc = (pb * (ir / (2 * ell + 1)))[:, None]
            out[:, sl] = sc * fv[:, sl]
            grd[:, sl] = sc[:, :, None] * (
                fg[:, sl] - (2 * ell + 1) * fv[:, sl, None] * yr2[:, None]
            )
            pb = pb * rr2
        return out, grd
    iy = family == "yukawa"
    dt = np.float64 if iy else np.complex128
    out, grd = np.empty(fv.shape, dt), np.empty(fg.shape, dt)
    ud, z, zr = pts / r[:, None], param * r, param * float(radius)
    rad = [
        special.spherical_kn(e, z)
        if iy
        else (special.spherical_jn(e, z) + 1j * special.spherical_yn(e, z))
        for e in range(order + 2)
    ]
    df, pz, irp, irh = 1.0, 1.0, np.ones_like(r), float(radius) / r
    for ell in range(order + 1):
        if ell > 0:
            df, pz, irp = df * (2 * ell + 1), pz * zr, irp * irh
        sl = slice(ell * ell, (ell + 1) ** 2)
        sc = (
            (2.0 * param / math.pi) * float(special.spherical_in(ell, zr))
            if iy
            else (1j * param * (pz / df))
        )
        ql, qpl = sc * rad[ell] * irp, -sc * param * rad[ell + 1] * irp
        out[:, sl] = ql[:, None] * fv[:, sl]
        grd[:, sl] = (
            ql[:, None, None] * fg[:, sl]
            + (qpl[:, None] * fv[:, sl])[:, :, None] * ud[:, None]
        )
    return out, grd


@dataclass(frozen=True)
class LocalBallExpansion:
    """Precomputed local-ball PDE expansion for :math:`O(1)` evaluation."""

    center: np.ndarray
    radius: float
    order: int
    spec: Any
    coeffs: np.ndarray

    @property
    def n_modes(self) -> int:
        """Number of scalar spherical modes ``(order + 1) ** 2``."""
        return (self.order + 1) * (self.order + 1)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the local-ball potential at targets inside the ball."""
        xmc = np.atleast_2d(np.asarray(targets, np.float64)) - self.center[None]
        if self.spec.is_stokeslet:
            bv, bg = eval_solid_harmonics_and_grad(xmc, self.radius, self.order)
            hg = np.einsum("mnd,nk->mdk", bg, self.coeffs)
            return 0.5 * (
                bv @ self.coeffs[:, :3]
                + hg[:, :, 3]
                - np.einsum("mb,mab->ma", xmc, hg[:, :, :3])
            )
        bv = eval_bbq_regular_basis(
            xmc, self.radius, self.order,
            family=self.spec.family, param=self.spec.param,
        )[0]
        return bv @ self.coeffs


def assemble_ball_quad_sources(
    op: Any,
    c_pt: np.ndarray,
    radius: float,
    densities: np.ndarray,
    *,
    order: int,
    multi_rhs: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Assemble adaptive very-near/mid/far quadrature sources for one ball."""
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
    vni, midi = np.flatnonzero(vn), np.flatnonzero(mid)
    fari = np.flatnonzero(~(vn | mid))
    d3 = (
        densities.reshape(-1, n_p, nb)
        if multi_rhs
        else (
            np.transpose(densities.reshape(n_p, nb, 3), (2, 0, 1))
            if is_st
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


def build_local_ball(
    op: Any,
    center: np.ndarray,
    radius: float,
    density: np.ndarray,
    *,
    order: int | None = None,
    multi_rhs: bool = False,
) -> LocalBallExpansion:
    """Build an analytic :class:`LocalBallExpansion` around ``center``."""
    cpt = np.asarray(center, float).reshape(3)
    p = op._bbq_order if order is None else int(order)
    ys, ns, ws, ds = assemble_ball_quad_sources(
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


def safe_ball_radius(
    op: Any, x_star: np.ndarray, normal: np.ndarray, side: float, h_local: float
) -> float:
    """Choose maximum safe ball radius ``R`` strictly non-crossing ``Gamma``."""
    rc = 0.38 * h_local
    op._ensure_off_surface_upsampling()
    idx = np.argsort(
        np.linalg.norm(op.surface.panel_centers - x_star[None], axis=-1)
    )
    chk = op._bbq_up_nodes[idx[: min(12, op.surface.n_panels)]].reshape(-1, 3)
    for _ in range(8):
        ctr = (x_star + side * rc * normal)[None]
        if float(np.min(np.linalg.norm(chk - ctr, axis=-1))) >= 0.96 * rc:
            return rc
        rc *= 0.72
    return max(rc, 0.05 * h_local)


def evaluate_off_surface_bbq(
    op: Any,
    targets: np.ndarray,
    density: np.ndarray,
    *,
    order: int | None = None,
    return_ball_count: bool = False,
    ball_radius_scale: float | None = None,
) -> np.ndarray | tuple[np.ndarray, int]:
    """Evaluate layer potential at arbitrary off-surface points."""
    tp = np.atleast_2d(np.asarray(targets, float))
    if tp.ndim != 2 or tp.shape[1] != 3:
        raise ValueError(f"Expected targets of shape (M, 3), got {tp.shape}")
    mt, s = len(tp), op.surface
    np_, nb, dens = s.n_panels, s.n_b, np.asarray(density)
    multi = (not op.spec.is_stokeslet) and dens.ndim == 2
    is_c = op.spec.is_complex or bool(np.iscomplexobj(dens))
    dt = np.complex128 if is_c else np.float64
    out = (
        np.zeros((dens.shape[0], mt), dt)
        if multi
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
        if (multi or ball_radius_scale is not None)
        else 0.85
    )
    icl = np.min(lb, axis=1) <= thr * s.max_panel_h
    fi, ci = np.flatnonzero(~icl), np.flatnonzero(icl)
    if len(fi) > 0:
        narg = s.normals[None] if op.spec.is_double else None
        kf = eval_windowed_kernel(tp[fi, None] - s.nodes[None], narg, op.spec)
        if op.spec.is_stokeslet:
            fw = dens.reshape(np_ * nb, 3).astype(float, copy=False)
            out[fi] = apply_sym6_vec(kf, fw * s.quad_weights[:, None])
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
                    sa[li] = (
                        -1.0
                        if float(np.dot(tp[tid] - ps[0], nrs[0])) < 0
                        else 1.0
                    )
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
            val = build_local_ball(
                op, ctr, rad, dens, order=p, multi_rhs=multi
            ).evaluate(tp[ci[cov]])
            if multi:
                out[:, ci[cov]] = val.T
            else:
                out[ci[cov]] = val
            unc[cov] = False
    return (out, n_b) if return_ball_count else out
