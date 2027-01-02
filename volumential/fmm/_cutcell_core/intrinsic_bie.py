# SPDX-License-Identifier: MIT
"""Intrinsic-chart BIE operators and toroidal symmetry block-diagonalization."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy import arange, array, asarray, concatenate as cat, empty, linspace, where
from numpy.linalg import norm
from scipy.linalg import lu_factor
from scipy.special import sph_harm_y, spherical_in, spherical_jn

from . import (
    basis as _cb,
    closest_point as _cp,
    domains as _cd,
    greens as _cg,
    quadrature as _cq,
    surface_bie as _sb,
)
from .geometry import ParametricSurface3D
from .surface_bie import _lu_apply_residual


def _torus_spectral_tail_ratio(arr_2d: np.ndarray, *, frac: float = 0.04) -> float:
    n1, n2 = arr_2d.shape
    if n1 < 4 or n2 < 4 or (den := float(np.max(np.abs(arr_2d)))) <= 1e-30:
        return 0.0
    k1, k2 = np.abs(np.fft.fftfreq(n1, 1 / n1)), np.abs(np.fft.fftfreq(n2, 1 / n2))
    c1 = max(1, n1 // 2 - int(frac * (n1 // 2)))
    c2 = max(1, n2 // 2 - int(frac * (n2 // 2)))
    tail = np.fft.ifft2(where((k1[:, None] >= c1) | (k2[None] >= c2),
                              np.fft.fft2(arr_2d), 0.0))
    return float(np.max(np.abs(tail)) / den)

def _split_mirror(arr: np.ndarray, axis: int) -> tuple[np.ndarray, np.ndarray]:
    n, h, s0 = arr.shape[axis], arr.shape[axis] // 2, (slice(None),) * axis
    eh, el = arr[(*s0, slice(1, h))], arr[(*s0, slice(n - 1, h, -1))]
    ev = cat((arr[(*s0, slice(0, 1))], 0.5 * (eh + el),
              arr[(*s0, slice(h, h + 1))]), axis)
    return ev, 0.5 * (eh - el)

def _merge_mirror(even: np.ndarray, odd: np.ndarray, axis: int) -> np.ndarray:
    h, s0 = even.shape[axis] - 1, (slice(None),) * axis
    mid = even[(*s0, slice(1, h))]
    return cat((even[(*s0, slice(0, 1))], mid + odd, even[(*s0, slice(h, h + 1))],
                (mid - odd)[(*s0, slice(None, None, -1))]), axis)

def _estimate_toroidal_bie_peak_gb(
    n_phi: int, n_theta: int, n_sym: int, *,
    is_real_kern: bool, use_th_mirror: bool, use_phi_mirror: bool,
) -> float:
    npu, nk = n_phi // n_sym, (n_sym // 2 + 1) if is_real_kern else n_sym
    ib, hp, ht = (8 if is_real_kern else 16), n_phi // 2, n_theta // 2
    ab = ((hp + 1) if use_phi_mirror else npu) * (
        (ht + 1) if use_th_mirror else n_theta
    ) * n_phi * n_theta * ib
    if use_phi_mirror:
        lb = sum((a * b) ** 2 for a in (hp + 1, hp - 1)
                 for b in (ht + 1, ht - 1)) * ib
    else:
        bsq = ((npu * (ht + 1)) ** 2 + (npu * (ht - 1)) ** 2
               if use_th_mirror else (npu * n_theta) ** 2)
        rc = int(is_real_kern) * (1 + int(n_sym % 2 == 0 and nk > n_sym // 2))
        lb = bsq * (8 * rc + 16 * (nk - rc))
    return float(ab + lb) / 1e9

def _build_toroidal_symmetry_solver(
    a_rel_4d: np.ndarray, n_phi: int, n_theta: int, n_sym: int, *,
    is_real_kern: bool, use_th_mirror: bool, use_phi_mirror: bool,
) -> Callable[[np.ndarray], tuple[np.ndarray, float]]:
    dt, n_dof, npu = a_rel_4d.dtype, n_phi * n_theta, n_phi // n_sym
    nu, nk = npu * n_theta, (n_sym // 2 + 1) if is_real_kern else n_sym
    ht, nte, nto = n_theta // 2, n_theta // 2 + 1, n_theta // 2 - 1
    nts = nte if (use_phi_mirror or use_th_mirror) else n_theta
    mte = (arange(n_theta)[None] - arange(nts)[:, None]) % n_theta
    iti = arange(nts)[:, None, None]
    def _fill_th(rjt, mev, mod, ri):
        mev[ri, :, :, 0], mev[ri, :, :, ht] = rjt[:, :, 0], rjt[:, :, ht]
        mev[ri, :, :, 1:ht] = rjt[:, :, 1:ht] + rjt[:, :, n_theta - 1 : ht : -1]
        mod[ri] = rjt[1:ht, :, 1:ht] - rjt[1:ht, :, n_theta - 1 : ht : -1]
    if use_phi_mirror:
        hp, npe, npo = n_phi // 2, n_phi // 2 + 1, n_phi // 2 - 1
        mee, meo = empty((npe, nte, npe, nte), dt), empty((npe, nto, npe, nto), dt)
        moe, moo = empty((npo, nte, npo, nte), dt), empty((npo, nto, npo, nto), dt)
        pi, oi = arange(npe)[None, :, None], arange(npo)[None, :, None]
        for ip in range(npe):
            rjp = a_rel_4d[ip][:, (arange(n_phi) - ip) % n_phi, :]
            rpe = empty((nte, npe, n_theta), dt)
            rpe[:, 0, :], rpe[:, hp, :] = rjp[:, 0, :], rjp[:, hp, :]
            rpe[:, 1:hp, :] = rjp[:, 1:hp, :] + rjp[:, n_phi - 1 : hp : -1, :]
            _fill_th(rpe[iti, pi, mte[:, None]], mee, meo, ip)
            if 1 <= ip < hp:
                rpo = rjp[:, 1:hp, :] - rjp[:, n_phi - 1 : hp : -1, :]
                _fill_th(rpo[iti, oi, mte[:, None]], moe, moo, ip - 1)
        lus = tuple(lu_factor(m.reshape(r * c, r * c), overwrite_a=True)
                    for m, r, c in ((mee, npe, nte), (meo, npe, nto),
                                    (moe, npo, nte), (moo, npo, nto)))
        del mee, meo, moe, moo
        def _solve_pm(g_vec):
            gpe, gpo = _split_mirror(g_vec.reshape(n_phi, n_theta), 0)
            blks = (*_split_mirror(gpe, 1), *_split_mirror(gpo, 1))
            res = [_sb._lu_solve_res(lu, b.ravel())
                   for lu, b in zip(lus, blks, strict=True)]
            sols = [s.reshape(b.shape) for (s, _), b in zip(res, blks, strict=True)]
            sig = _merge_mirror(_merge_mirror(sols[0], sols[1], 1),
                                _merge_mirror(sols[2], sols[3], 1), 0)
            den = max(float(np.max(np.abs(g_vec))), 1e-30)
            return sig.reshape(n_dof), float(max(r for _, r in res) / den)
        return _solve_pm
    cu_v = arange(npu)
    cu_i, a5 = cu_v[None, :, None], a_rel_4d.reshape(npu, nts, n_sym, npu, n_theta)
    lu_a, lu_b, rflags = [], [], []
    for ks in range(nk):
        half = n_sym % 2 == 0 and ks == n_sym // 2
        mr = is_real_kern and (ks == 0 or half)
        bdt = np.float64 if mr else np.complex128
        ang = 2 * math.pi * ks / n_sym
        pk = (np.ones(n_sym) if ks == 0 else where(arange(n_sym) % 2 == 0, 1.0, -1.0)
              if half else np.exp(1j * ang * arange(n_sym)))
        omk = 1.0 if ks == 0 else (-1.0 if half else complex(math.cos(ang),
                                                             math.sin(ang)))
        rflags.append(mr)
        if use_th_mirror:
            mev = empty((npu, nte, npu, nte), bdt)
            mod = empty((npu, nto, npu, nto), bdt)
            for ru in range(npu):
                cru = np.tensordot(a5[ru], pk, ([1], [0]))
                fac = where(cu_v >= ru, 1.0, omk)[None, :, None]
                _fill_th((cru[:, (cu_v - ru) % npu, :] * fac)[
                    iti, cu_i, mte[:, None]], mev, mod, ru)
            lu_a.append(lu_factor(mev.reshape(npu * nte, -1), overwrite_a=True))
            lu_b.append(lu_factor(mod.reshape(npu * nto, -1), overwrite_a=True))
        else:
            mb = empty((npu, n_theta, npu, n_theta), bdt)
            for ru in range(npu):
                cru = np.tensordot(a5[ru], pk, ([1], [0]))
                fac = where(cu_v >= ru, 1.0, omk)[None, :, None]
                mb[ru] = (cru[:, (cu_v - ru) % npu, :] * fac)[
                    iti, cu_i, mte[:, None]]
            lu_a.append(lu_factor(mb.reshape(nu, nu), overwrite_a=True))
    def _solve_fft(g_vec):
        gb = g_vec.reshape((n_sym, npu, n_theta) if use_th_mirror else (n_sym, nu))
        gh = np.fft.rfft(gb, axis=0) if is_real_kern else np.fft.fft(gb, axis=0)
        sh, rmax = np.empty_like(gh), 0.0
        for ks in range(nk):
            gk = np.real(gh[ks]) if rflags[ks] else gh[ks]
            if use_th_mirror:
                gev, god = _split_mirror(gk, 1)
                sev, r1 = _sb._lu_solve_res(lu_a[ks], gev.ravel())
                sod, r2 = _sb._lu_solve_res(lu_b[ks], god.ravel())
                rk = max(r1, r2)
                sh[ks] = _merge_mirror(sev.reshape(gev.shape),
                                       sod.reshape(god.shape), 1)
            else:
                sh[ks], rk = _sb._lu_solve_res(lu_a[ks], gk)
            rmax = max(rmax, rk / n_sym)
        sout = (np.fft.irfft(sh, n=n_sym, axis=0)
                if is_real_kern else np.fft.ifft(sh, axis=0)).reshape(n_dof)
        return sout, float(rmax / max(float(np.max(np.abs(g_vec))), 1e-30))
    return _solve_fft

def _trig_1d(angles, ng: int) -> np.ndarray:
    out = np.exp(1j * angles[:, None] * np.fft.fftfreq(ng, 1.0 / ng)[None])
    if ng % 2 == 0:
        out[:, ng // 2] = np.cos(0.5 * ng * angles)
    return out

def _periodic_interp_weights(deltas, n_grid: int) -> np.ndarray:
    return np.real(np.fft.fft(_trig_1d(deltas, n_grid), axis=1)) / float(n_grid)

def _toroidal_duffy_config(
    duffy_order: int | str, r_maj: float, r_min: float, amp: float,
    m_mode: int = 0, n_mode: int = 0,
) -> tuple[int, list[float], list[float], list[float], float]:
    asp = r_min / max(r_maj, 1e-30)
    mw = max(abs(int(m_mode)), abs(int(n_mode))) if amp != 0.0 else 0
    curv = max(abs(int(m_mode)) ** 2 * abs(amp) / max(r_maj, 1e-30),
               abs(int(n_mode)) ** 2 * abs(amp) / max(r_min, 1e-30)) if amp else 0.0
    is_a = isinstance(duffy_order, str)
    hi_w = is_a and amp != 0.0 and (mw >= 7 or curv > 2.0)
    if is_a:
        if duffy_order != "auto":
            raise ValueError(f"bad duffy_order {duffy_order!r}; expected int/'auto'")
        qo = 32 if asp <= 0.10 else 24
        if hi_w:
            qo = max(qo, 44)
        elif amp != 0.0 and (mw > 4 or curv > 0.8):
            qo = max(qo, min(48, 4 * math.ceil((16 + 1.5 * mw + 11 * curv) / 4)))
    elif isinstance(duffy_order, int) and not isinstance(duffy_order, bool):
        if duffy_order < 4:
            raise ValueError(f"duffy_order must be >= 4; got {duffy_order}")
        qo = int(duffy_order)
    else:
        raise ValueError(f"duffy_order must be int or 'auto'; got {duffy_order!r}")
    bi = max(min(0.6 * asp, 0.20), 0.02) if asp < 0.22 else None
    apb, rb, ss = (([-1.0, -0.5, 0.0, 0.5, 1.0], [0.0, 0.25, 0.6, 1.0], 1.35)
                   if hi_w else ([-1.0, 0.0, 1.0], [0.0, 0.35, 1.0], 1.8))
    mid = [-bi, bi] if bi else []
    atb = ([-1.0, -0.5, -0.25, *mid, 0.25, 0.5, 1.0] if hi_w
           else [-1.0, -0.25, *mid, 0.25, 1.0])
    return qo, atb, apb, rb, ss

@dataclass(frozen=True)
class IntrinsicBIEOperator:
    """Precomputed homogeneous Dirichlet BIE solver for smooth 3D domains."""

    domain_name: str
    kernel: str
    k_or_kappa: float
    boundary_points: np.ndarray
    n_dof: int
    gauss_identity_error: float
    _solve_fn: Callable[[np.ndarray, np.ndarray, float | None],
                        tuple[np.ndarray, float]]
    offnode_boundary_points: np.ndarray = field(
        default_factory=lambda: empty((0, 3), dtype=np.float64)
    )
    _offnode_fn: Callable[[np.ndarray, np.ndarray | None], float] | None = None

    def solve_and_evaluate(
        self, boundary_data: np.ndarray, targets: np.ndarray, *,
        warn_tol: float | None = 1e-8,
    ) -> tuple[np.ndarray, float]:
        """Solve ``L u_bie = 0`` with ``u_bie|_{dOmega} = boundary_data``."""
        return self._solve_fn(boundary_data, np.atleast_2d(asarray(targets, float)),
                              warn_tol)

    def evaluate_offnode_residual(
        self, boundary_data: np.ndarray, offnode_data: np.ndarray | None = None, *,
        warn_tol: float | None = 1e-8,
    ) -> float:
        """Evaluate relative Dirichlet residual at off-node boundary midpoints."""
        if self._offnode_fn is None:
            return 0.0
        res = float(self._offnode_fn(boundary_data, offnode_data))
        if warn_tol is not None and res > warn_tol:
            warnings.warn(
                f"BIE off-node residual bie_offnode_residual={res:.2e} > "
                f"{warn_tol:.1e}; increase bie_order or duffy_order.",
                UserWarning, stacklevel=2,
            )
        return res

def _warn_tail(tr: float, warn_tol: float | None) -> None:
    if warn_tol is not None and tr > warn_tol:
        warnings.warn(f"BIE spectral tail bie_spectral_tail={tr:.2e} > "
                      f"{warn_tol:.1e}; increase bie_order.", UserWarning, 4)

def _build_ball_bie_operator(domain, kernel, k_or_kappa, *, n_theta=24, n_phi=48):
    kern, param, _ = _cg.normalize_kernel_spec(kernel, k_or_kappa)
    pd = domain.geometry_params
    rad = (float(r) if isinstance(r := pd.get("radius"), int | float)
           else float(0.5 * (domain.bbox_max[0] - domain.bbox_min[0])))
    ctr = (asarray(pd["center"], float) if "center" in pd
           else 0.5 * (domain.bbox_min + domain.bbox_max))
    def _sph(th_a, ph_a):
        st = np.sin(th_a)
        return ctr[None] + rad * np.stack(
            (st * np.cos(ph_a), st * np.sin(ph_a), np.cos(th_a)), -1
        )
    tmu, wmu = _cb._cached_leggauss(n_theta)
    th, wph = np.arccos(tmu), 2 * math.pi / float(n_phi)
    tt, pp = np.meshgrid(th, linspace(0, 2 * math.pi, n_phi, endpoint=False),
                         indexing="ij")
    ttf, ppf = tt.ravel(), pp.ravel()
    spts, w2d = _sph(ttf, ppf), np.broadcast_to(wmu[:, None] * wph, tt.shape).ravel()
    tm = 0.5 * (th[:-1] + th[1:]) if n_theta > 1 else array([0.5 * math.pi])
    tof, pof = (g.ravel() for g in np.meshgrid(
        tm[linspace(0, len(tm) - 1, min(4, len(tm)), dtype=int)],
        (linspace(0, n_phi - 1, min(4, n_phi), dtype=int) + 0.5) * wph,
        indexing="ij",
    ))
    opts = _sph(tof, pof)
    _cd._validate_bie_boundary_points(domain, np.vstack((spts, opts)))
    lmax = min(n_theta - 1, n_phi // 2 - 1)
    lms = [(el, m) for el in range(lmax + 1) for m in range(-el, el + 1)]
    ys = array([sph_harm_y(e, m, ttf, ppf) for e, m in lms], np.complex128)
    yo = array([sph_harm_y(e, m, tof, pof) for e, m in lms], np.complex128)
    ycw = np.conj(ys) * w2d[None]
    lt = max(1, lmax - lmax // 12) if lmax >= 12 else lmax
    lsh = array([el >= lt for el, _ in lms], bool)
    yst = ys[lsh]
    def _tail(cs, gv):
        return float(np.max(np.abs(cs[lsh] @ yst)) / max(float(np.max(np.abs(gv))),
                                                         1e-30))
    def _solve(gv, tgts, warn_tol: float | None = 1e-8):
        cs, den = ycw @ gv, max(float(np.max(np.abs(gv))), 1e-30)
        bres = float(np.max(np.abs(cs @ ys - gv)) / den)
        _warn_tail(_tail(cs, gv), warn_tol)
        rel = tgts - ctr[None]
        rt = norm(rel, axis=1)
        tht = np.arccos(np.clip(rel[:, 2] / np.maximum(rt, 1e-30), -1.0, 1.0))
        pht, ut, idx = np.arctan2(rel[:, 1], rel[:, 0]), np.zeros(
            len(rel), np.complex128), 0
        bfn = spherical_in if kern == "yukawa" else spherical_jn
        for el in range(lmax + 1):
            rr = ((rt / rad) ** el if (kern == "laplace" or param == 0.0)
                  else bfn(el, param * rt) / bfn(el, param * rad))
            for mo in range(-el, el + 1):
                ut += cs[idx] * rr * sph_harm_y(el, mo, tht, pht)
                idx += 1
        return (ut if kern == "helmholtz" else np.real(ut)), bres
    def _off(gv, od):
        cs = ycw @ gv
        tr = _tail(cs, gv)
        if od is None:
            return tr
        uo, ref = (cs @ yo if kern == "helmholtz" else np.real(cs @ yo)), asarray(od)
        den = max(float(np.max(np.abs(gv))), float(np.max(np.abs(ref))), 1e-30)
        return max(float(np.max(np.abs(uo - ref)) / den), tr)
    return IntrinsicBIEOperator("ball", kern, param, spts, len(spts), 0.0,
                                _solve, opts, _off)

def _eval_dl_sub_sum(xt, qp, qn, wj, sq, ss, kern, param):
    _, _, dgl, dgr = _cg.eval_sl_dl_kernels(xt[None] - qp, qn, kern, param, sign=-1)
    assert dgl is not None and dgr is not None
    if kern == "laplace":
        return float(np.sum(wj * dgl * (sq - ss)))
    v = np.sum(wj * (dgl * (sq - ss) + dgr * sq))
    return complex(v) if kern == "helmholtz" else float(v)

def _build_toroidal_bie_operator(
    domain, kernel, k_or_kappa, *, n_phi=None, n_theta=None,
    duffy_order: int | str = "auto", validate_foot_points=True,
):
    kern, param, dt = _cg.normalize_kernel_spec(kernel, k_or_kappa)
    pd = domain.geometry_params
    rm, r0 = float(pd.get("major_radius", 1.0)), float(pd.get("minor_radius", 0.35))
    amp = float(pd.get("wave_amp", 0.0))
    mm, nm = int(pd.get("m", 0)), int(pd.get("n", 0))
    ctr = asarray(pd.get("center", (0.0, 0.0, 0.0)), float)
    dord, atb, apb, rb, sstep = _toroidal_duffy_config(
        duffy_order, rm, r0, amp, mm, nm)
    hr = r0 / max(rm - r0 - abs(amp), 1e-6 * rm)
    hs = min(2.0, 0.85 * math.sqrt(hr)) if hr > 1.5 else 1.0
    ramp, ma, npa = abs(amp) / max(r0, 1e-30), abs(mm), n_phi is None
    if n_phi is None:
        bp = 48 if amp == 0 else max(
            60, math.ceil(ma * (13.5 + 52 * ramp)) if ma else 60)
        n_phi = max(bp, 2 * round(0.5 * bp * hs))
    if n_theta is None:
        bt = (32 if amp == 0 else max(
            40, 2 * math.ceil(0.5 * abs(nm) * (13.5 + 52 * ramp)) if nm else 40))
        n_theta = max(bt, 2 * round(0.5 * bt * hs))
    if amp != 0.0 and ma > 1 and (n_phi % ma) != 0:
        n_phi = math.ceil(n_phi / ma) * ma
    if npa and n_phi % 2 != 0 and (amp == 0.0 or ma <= 1):
        n_phi += 1
    nsym = n_phi if (amp == 0.0 or ma == 0) else (ma if n_phi % ma == 0 else 1)
    npu, ireal = n_phi // nsym, kern != "helmholtz"
    uth = (n_theta % 2 == 0) and (n_theta >= 4)
    uph = (nsym == 1) and uth and (n_phi % 2 == 0) and (n_phi >= 4)
    hph, hth, ndof = 2 * math.pi / n_phi, 2 * math.pi / n_theta, n_phi * n_theta
    phf, thf = (g.ravel() for g in np.meshgrid(arange(n_phi) * hph,
                                               arange(n_theta) * hth, indexing="ij"))
    def _evs(pa, ta):
        return _cd._eval_torus_surface(pa, ta, rm, r0, amp, mm, nm, ctr)
    pts = _evs(phf, thf)[0]
    oph, oth = (g.ravel() for g in np.meshgrid(
        (linspace(0, n_phi - 1, min(4, n_phi), dtype=int) + 0.5) * hph,
        (linspace(0, n_theta - 1, min(4, n_theta), dtype=int) + 0.5) * hth,
        indexing="ij",
    ))
    opts = _evs(oph, oth)[0]
    _cd._validate_bie_boundary_points(domain, np.vstack((pts, opts)))
    nps = (n_phi // 2 + 1) if uph else npu
    nts = (n_theta // 2 + 1) if uth else n_theta
    nsrc = nps * nts
    egb = _estimate_toroidal_bie_peak_gb(
        n_phi, n_theta, nsym, is_real_kern=ireal, use_th_mirror=uth,
        use_phi_mirror=uph)
    if egb > 2.0:
        warnings.warn(f"Toroidal BIE (n_dof={ndof}) est. {egb:.2f} GB > 2.0 GB.",
                      UserWarning, stacklevel=2)
    rq, wrq = _cb._composite_gl(rb, dord)
    apq, wapq = _cb._composite_gl(apb, dord)
    atq, watq = _cb._composite_gl(atb, dord)
    dphq, dthq, wq = _cq._build_periodic_duffy_rule(
        dord, dord, a_th_breaks=atb, a_phi_breaks=apb, r_breaks=rb
    )
    def _dl(sp, pc, tc, wr):
        qp, qn, qj, _, _ = _evs(pc, tc)
        dg = _cg.eval_sl_dl_kernels(sp[:, None] - qp, qn, kern, param, sign=-1.0)[1]
        assert dg is not None
        return dg * qj * wr[None]
    nr, wrr = len(rq), (math.pi * math.pi) * wrq * rq
    def _pw(s, ng):
        return np.ascontiguousarray(_periodic_interp_weights(s * math.pi * rq, ng).T)
    wpp, wpm = _pw(1, n_phi), _pw(-1, n_phi)
    wtp, wtm = _pw(1, n_theta), _pw(-1, n_theta)
    wt1l = [_periodic_interp_weights(math.pi * float(r) * apq, n_theta) for r in rq]
    wp2l = [_periodic_interp_weights(math.pi * float(r) * atq, n_phi) for r in rq]
    spf, stf = (g.ravel() for g in np.meshgrid(arange(nps) * hph,
                                               arange(nts) * hth, indexing="ij"))
    spta = pts.reshape(n_phi, n_theta, 3)[:nps, :nts, :].reshape(nsrc, 3)
    arel = empty((nsrc, n_phi, n_theta), dt)
    for s0 in range(0, nsrc, 64):
        s1 = min(nsrc, s0 + 64)
        ms, ps, ts, pss = s1 - s0, spf[s0:s1, None], stf[s0:s1, None], spta[s0:s1]
        b1p, b1m = empty((nr, ms * n_theta), dt), empty((nr, ms * n_theta), dt)
        b2p, b2m = empty((nr, ms * n_phi), dt), empty((nr, ms * n_phi), dt)
        for ir in range(nr):
            dp = math.pi * float(rq[ir])
            dt1, w1, wt1 = dp * apq, float(wrr[ir]) * wapq, wt1l[ir]
            b1p[ir] = (_dl(pss, ps + dp, ts + dt1[None], w1) @ wt1).ravel()
            b1m[ir] = (_dl(pss, ps - dp, ts + dt1[None], w1) @ wt1).ravel()
            dp2, w2, wp2 = dp * atq, float(wrr[ir]) * watq, wp2l[ir]
            b2p[ir] = (_dl(pss, ps + dp2[None], ts + dp, w2) @ wp2).ravel()
            b2m[ir] = (_dl(pss, ps + dp2[None], ts - dp, w2) @ wp2).ravel()
        arel[s0:s1] = (wpp @ b1p + wpm @ b1m).reshape(n_phi, ms, n_theta).transpose(
            1, 0, 2) + (wtp @ b2p + wtm @ b2m).reshape(n_theta, ms, n_phi).transpose(
                1, 2, 0)
    a4 = arel.reshape(nps, nts, n_phi, n_theta)
    gerr = float(np.max(np.abs(np.sum(a4, (2, 3)) - 0.5))) if (
        kern == "laplace") else 0.0
    a4[:, :, 0, 0] += 0.5
    scirc = _build_toroidal_symmetry_solver(
        a4, n_phi, n_theta, nsym, is_real_kern=ireal,
        use_th_mirror=uth, use_phi_mirror=uph,
    )
    del arel, a4
    def _trig(ch, pq, tq):
        ov, ct = empty(len(pq), np.complex128), ch.T
        for q0 in range(0, len(pq), 8192):
            q1 = min(len(pq), q0 + 8192)
            ov[q0:q1] = np.sum(_trig_1d(pq[q0:q1], n_phi) * (
                _trig_1d(tq[q0:q1], n_theta) @ ct), 1)
        return ov if kern == "helmholtz" else np.real(ov)
    def _esinh(sh, xt, ps, ts_, dw, spm, stm, s_st, qd):
        a1, wa1 = _cb._composite_gl(apb, qd)
        a2, wa2 = _cb._composite_gl(atb, qd)
        dr = max(dw / max(math.pi * min(spm, stm), 1e-12), 1e-10)
        sm = math.asinh(1.0 / dr)
        sq, wsq = _cb._composite_gl(
            linspace(0, sm, max(2, math.ceil(sm / sstep)) + 1), qd)
        rq_ = np.clip(dr * np.sinh(sq), 0.0, 1.0)
        dpq, dtq, w4 = _cq._duffy_4quad(rq_, wsq * dr * np.cosh(sq) * rq_,
                                        a1, wa1, a2, wa2)
        pq, tq = ps + dpq, ts_ + dtq
        qp, qn, qj, _, _ = _evs(pq, tq)
        return s_st + _eval_dl_sub_sum(xt, qp, qn, w4 * qj, _trig(sh, pq, tq),
                                       s_st, kern, param)
    def _solve_fft_tail(gv):
        ga = asarray(gv, dt)
        sig, bres = scirc(ga)
        g2, s2 = ga.reshape(n_phi, n_theta), sig.reshape(n_phi, n_theta)
        return ga, np.fft.fft2(s2) / ndof, bres, max(
            _torus_spectral_tail_ratio(g2), _torus_spectral_tail_ratio(s2))
    spha = math.hypot(rm + r0 + abs(amp), abs(mm) * abs(amp))
    stha = r0 + (1.0 + abs(nm)) * abs(amp)
    def _solve(gv, tgts, warn_tol: float | None = 1e-8):
        _, sh, bres, tail = _solve_fft_tail(gv)
        _warn_tail(tail, warn_tol)
        nt_ = len(tgts)
        fp_, fn_, psa, tsa = _cp._project_torus_closest_point_batch(
            tgts, rm, r0, amp, mm, nm, ctr,
            seed_pts=pts, seed_phi=phf, seed_theta=thf,
        )
        if validate_foot_points and nt_:
            uvf = (np.column_stack((psa / (2 * math.pi), tsa / (2 * math.pi)))
                   if domain.surface_parametrization is not None else None)
            _cp.validate_closest_points(tgts, fp_, domain, normals=fn_,
                                        surface_nodes=pts, parametric_uv=uvf,
                                        raise_on_failure=True)
        out = np.zeros(nt_, dt)
        if nt_ == 0:
            return out, bres
        p0_a, _, _, tp0_a, tt0_a = _evs(psa, tsa)
        dw_a, sst_a = norm(p0_a - tgts, axis=1), _trig(sh, psa, tsa)
        spm_a, stm_a = norm(tp0_a, axis=1), norm(tt0_a, axis=1)
        for ti, xt in enumerate(tgts):
            ps, ts_, dw = float(psa[ti]), float(tsa[ti]), float(dw_a[ti])
            sst = sst_a[ti]
            if dw >= 0.15 * r0:
                npe = max(2 * n_phi, math.ceil(34.0 * spha / dw))
                nte = max(2 * n_theta, math.ceil(34.0 * stha / dw))
                pge = linspace(0, 2 * math.pi, npe, endpoint=False)
                tge = linspace(0, 2 * math.pi, nte, endpoint=False)
                sg = (_trig_1d(pge, n_phi) @ sh) @ _trig_1d(tge, n_theta).T
                if kern != "helmholtz":
                    sg = np.real(sg)
                acc: complex | float = 0.0j if kern == "helmholtz" else 0.0
                for p0i in range(0, npe, 128):
                    p1i = min(npe, p0i + 128)
                    ppc, ttc = np.meshgrid(pge[p0i:p1i], tge, indexing="ij")
                    qp, qn, qj, _, _ = _evs(ppc.ravel(), ttc.ravel())
                    acc += _eval_dl_sub_sum(xt, qp, qn, qj, sg[p0i:p1i].ravel(),
                                            sst, kern, param)
                out[ti] = sst + (4 * math.pi * math.pi / (npe * nte)) * acc
            else:
                out[ti] = _esinh(sh, xt, ps, ts_, dw, float(spm_a[ti]),
                                 float(stm_a[ti]), sst, dord)
        return out, bres
    def _off(gv, od):
        ga, sh, _, tail = _solve_fft_tail(gv)
        umid = empty(len(oph), dt)
        for ki in range(len(oph)):
            pm, tm = float(oph[ki]), float(oth[ki])
            sm, pq, tq = _trig(sh, array([pm]), array([tm]))[0], pm + dphq, tm + dthq
            qp, qn, qj, _, _ = _evs(pq, tq)
            umid[ki] = sm + _eval_dl_sub_sum(opts[ki], qp, qn, wq * qj,
                                             _trig(sh, pq, tq), sm, kern, param)
        rmid = asarray(od, dt) if od is not None else _trig(
            np.fft.fft2(ga.reshape(n_phi, n_theta)) / ndof, oph, oth)
        den = max(float(np.max(np.abs(ga))), float(np.max(np.abs(rmid))), 1e-30)
        bres = float(np.max(np.abs(umid - rmid)) / den)
        dp, dref, nres = 1e-3 * max(r0 - abs(amp), 0.1 * r0), min(
            max(dord + 16, round(1.5 * dord)), 72), 0.0
        for ki in linspace(0, len(oph) - 1, min(6, len(oph)), dtype=int):
            pm, tm = float(oph[ki]), float(oth[ki])
            p0, n0, _, tp0, tt0 = _evs(array([pm]), array([tm]))
            xp, sm = p0[0] - dp * n0[0], _trig(sh, array([pm]), array([tm]))[0]
            spm, stm = float(norm(tp0[0])), float(norm(tt0[0]))
            v0, v1 = (_esinh(sh, xp, pm, tm, dp, spm, stm, sm, qd)
                      for qd in (dord, dref))
            nres = max(nres, float(abs(v0 - v1) / den))
        return max(bres, nres, tail)
    return IntrinsicBIEOperator(domain.geometry_kind, kern, param, pts, ndof,
                                gerr, _solve, opts, _off)

def _build_parametric_panel_bie_operator(
    domain, kernel, k_or_kappa, *, bie_order=None, duffy_order: int | str = "auto"
):
    kern, param, dt = _cg.normalize_kernel_spec(kernel, k_or_kappa)
    if (surf := domain.parametric_surface) is None:
        if (sp := domain.surface_parametrization) is None:
            raise ValueError("parametric BIE requires parametric_surface/param")
        eps, tc = 1e-5, array([0.17, 0.41, 0.63, 0.89], float)
        zc, oc = np.zeros_like(tc), np.ones_like(tc)
        sd = max(float((domain.bbox_max - domain.bbox_min).max()), 1.0)
        pu = 1.0 if np.max(np.abs(sp(zc, tc)[0] - sp(oc, tc)[0])) <= 1e-8 * sd else (
            None)
        pv = 1.0 if np.max(np.abs(sp(tc, zc)[0] - sp(tc, oc)[0])) <= 1e-8 * sd else (
            None)
        per = domain.geometry_params.get("param_periods", (pu, pv))
        def _jet(_ch, u, v):
            p0 = sp(u, v)[0]
            pup, pum = sp(u + eps, v)[0], sp(u - eps, v)[0]
            pvp, pvm = sp(u, v + eps)[0], sp(u, v - eps)[0]
            j = empty((len(u), 6, 3), float)
            j[:, 0], j[:, 1] = p0, (pup - pum) / (2 * eps)
            j[:, 2] = (pvp - pvm) / (2 * eps)
            j[:, 3] = (pup - 2 * p0 + pum) / eps**2
            j[:, 5] = (pvp - 2 * p0 + pvm) / eps**2
            j[:, 4] = (sp(u + eps, v + eps)[0] - sp(u + eps, v - eps)[0]
                       - sp(u - eps, v + eps)[0] + sp(u - eps, v - eps)[0]) / (
                           4 * eps**2)
            return j
        surf = ParametricSurface3D.from_callable(
            _jet, n_charts=1, param_domain=(0.0, 1.0),
            param_periods=per, name=domain.name,  # type: ignore[arg-type]
        )
    po = 8 if bie_order is None else int(bie_order)
    do = max(10, po) if duffy_order == "auto" else int(duffy_order)
    span = float((domain.bbox_max - domain.bbox_min).max())
    pside = max(0.08 * span, 0.45 * span / max(po / 4.0, 1.0))
    mesh = surf.build_base_panels(panel_side=pside, order=min(max(po, 6), 12))
    spts = mesh.nodes.reshape(-1, 3)
    _cd._validate_bie_boundary_points(domain, spts)
    ntot, st = mesh.n_nodes, max(1, mesh.n_nodes // 32)
    prb = spts[::st] - (1e-2 * pside) * mesh.normals.reshape(ntot, 3)[::st]
    d1 = _sb._eval_double_layer_interior(
        mesh, -np.ones(ntot, float), prb, kernel="laplace", duffy_order=max(16, do)
    )
    assert isinstance(d1, np.ndarray)
    gerr = float(np.max(np.abs(d1 - 1.0)))
    def _solve(gv, tgts, warn_tol: float | None = 1e-8):
        mu, _, bres = _sb._solve_surface_double_layer_bie(
            mesh, asarray(gv, dt), kernel=kern, k_or_kappa=param,
            duffy_order=do, return_residual=True,
        )
        if warn_tol is not None and bres > warn_tol:
            warnings.warn(f"Parametric BIE residual {bres:.2e} > {warn_tol:.1e}.",
                          UserWarning, stacklevel=3)
        ut = _sb._eval_double_layer_interior(
            mesh, mu, tgts, kernel=kern, k_or_kappa=param, duffy_order=max(16, do)
        )
        assert isinstance(ut, np.ndarray)
        return ut, float(bres)
    return IntrinsicBIEOperator(domain.geometry_kind, kern, param, spts.copy(),
                                len(spts), gerr, _solve)

def build_intrinsic_bie_operator(
    domain: _cd.SmoothDomain3D, kernel: str = "laplace", k_or_kappa: float = 0.0, *,
    bie_order: int | None = None, duffy_order: int | str = "auto",
    validate_foot_points: bool = True,
) -> IntrinsicBIEOperator:
    """Build and factor a homogeneous Dirichlet BIE operator for *domain*."""
    ver = _cd._verify_analytic_geometry(domain)
    if ver == "ball":
        nth = 24 if bie_order is None else int(bie_order)
        return _build_ball_bie_operator(domain, kernel, k_or_kappa,
                                        n_theta=nth, n_phi=2 * nth)
    if ver in {"torus", "wavy_torus"}:
        nph = None if bie_order is None else int(bie_order)
        nth = max(24, round(0.67 * nph)) if nph is not None else None
        return _build_toroidal_bie_operator(
            domain, kernel, k_or_kappa, n_phi=nph, n_theta=nth,
            duffy_order=duffy_order, validate_foot_points=validate_foot_points,
        )
    if domain.geometry_kind in {"parametric", "general"} and (
        domain.parametric_surface is not None
        or domain.surface_parametrization is not None
    ):
        return _build_parametric_panel_bie_operator(
            domain, kernel, k_or_kappa, bie_order=bie_order, duffy_order=duffy_order
        )
    raise ValueError(
        f"intrinsic BIE requires verified analytic or parametric domain "
        f"(got geometry_kind={domain.geometry_kind!r}, name={domain.name!r})"
    )


__all__ = [
    "IntrinsicBIEOperator", "_build_toroidal_symmetry_solver",
    "_estimate_toroidal_bie_peak_gb", "_lu_apply_residual", "_merge_mirror",
    "_split_mirror", "_toroidal_duffy_config", "_torus_spectral_tail_ratio",
    "build_intrinsic_bie_operator",
]
