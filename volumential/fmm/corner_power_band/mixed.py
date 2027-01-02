# SPDX-License-Identifier: MIT
"""Mixed Dirichlet/Neumann 2D polygon Laplace/Yukawa/Helmholtz power-band solver."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve
from scipy.linalg.lapack import get_lapack_funcs

from . import (
    _dd_linalg as _dd,
    basis as _bs,
    eval as _ev,
    geometry as _g,
    operator as _op,
    solver as _so,
)


_Pan = tuple[_g._BoundaryPanel, np.ndarray]
_mixed_ds_kernel_matrix = _g._mixed_ds_kernel_matrix

def _eval_mixed_harmonic_basis(v_mix, z):
    za, mc = np.asarray(z, complex), len(v_mix)
    phi, dphi = np.ones((len(za), mc), float), np.zeros((len(za), mc), complex)
    if mc == 1:
        return phi, dphi
    for i in range(mc):
        den, li = 1.0 + 0.0j, np.ones(len(za), complex)
        dli = np.zeros(len(za), complex)
        for j in range(mc):
            if j != i:
                den *= complex(v_mix[i] - v_mix[j])
                dz = za - v_mix[j]
                dli, li = dli * dz + li, li * dz
        phi[:, i], dphi[:, i] = np.real(li / den), dli / den
    return phi, dphi

def _eval_mixed_pde_basis(domain, v_mix, z, pde, param):
    if pde == "laplace":
        phi, dp = _eval_mixed_harmonic_basis(v_mix, z)
        return phi, np.real(dp), -np.imag(dp)
    za, mc = np.asarray(z, complex), len(v_mix)
    ctr = complex(np.mean(domain.vertices))
    rmax = float(np.max(np.abs(domain.vertices - ctr)))
    rext, angs = 2.0 * max(rmax, 0.5 * domain.diameter), np.angle(v_mix - ctr)
    if mc > 1:
        sa = np.sort(angs)
        if float(np.min(np.diff(np.concatenate([sa, [sa[0] + 2 * math.pi]])))) < 0.2:
            angs = 2.0 * math.pi * np.arange(mc) / mc + 0.37
    wext = ctr + rext * np.exp(1j * angs)
    g2 = _g._free_space_green_2d
    cinv = np.linalg.inv(g2(np.abs(v_mix[:, None] - wext[None, :]), pde, param))
    dp = za[:, None] - wext[None, :]
    ra = np.abs(dp)
    fac = -_g._kernel_alpha_beta(ra, pde, param)[0] / (2.0 * math.pi * ra * ra)
    return g2(ra, pde, param) @ cinv, (fac * dp.real) @ cinv, (fac * dp.imag) @ cinv

def _slp_diff_from_tip(d0, dz, pde, param):
    r0s = np.real(d0 * np.conj(d0))
    if pde == "laplace":
        num = 2.0 * np.real(np.conj(d0) * dz) + np.real(dz * np.conj(dz))
        return 0.5 * np.log1p(num / r0s) / math.pi
    r0, dm, g2 = np.sqrt(r0s), d0 + 0.5 * dz, _g._free_space_green_2d
    rm = np.abs(dm)
    am = _g._kernel_alpha_beta(rm, pde, param)[0]
    tay = (am / (math.pi * rm * rm)) * np.real(np.conj(dm) * dz)
    g1, g0 = g2(np.abs(d0 + dz), pde, param), g2(r0, pde, param)
    return np.where(np.abs(dz) < 1e-5 * np.maximum(r0, 1e-300), tay, -2 * (g1 - g0))

def _solve_equilibrated_lu(a_sys, rhs):
    cn = np.where((c0 := np.linalg.norm(a_sys, axis=0)) > 0.0, c0, 1.0)
    ae = a_sys / cn[None, :]
    lu, piv = lu_factor(ae)
    gecon: Any = get_lapack_funcs("gecon", (lu,))
    rc = float(gecon(lu, float(np.linalg.norm(ae, 1)))[0])
    sol = (
        np.linalg.lstsq(ae, rhs, rcond=None)[0] if rc < 1e-16
        else lu_solve((lu, piv), rhs)
    ) / cn
    den = max(float(np.linalg.norm(rhs)), 1e-300)
    res = float(np.linalg.norm(a_sys @ sol - rhs) / den)
    return sol, (1.0 / rc) if rc > 0.0 else math.inf, res

def _analytic_wedge_dlp_const(dom, ci, hj, tz, c_idx, c_off):
    za, vj = np.asarray(tz, complex), dom.vertices[ci]
    dz = (
        np.where(np.asarray(c_idx, int) == ci, np.asarray(c_off, complex), za - vj)
        if (c_idx is not None and c_off is not None) else (za - vj)
    )
    o0 = _g.BoundaryPoints2D(dom, ci, 0, np.array([hj])).offset[0]
    o1 = _g.BoundaryPoints2D(dom, ci, 1, np.array([hj])).offset[0]
    w0, w1, wv = o0 - dz, o1 - dz, -dz
    fp = (1.0 / w0 - 1.0 / w1) / (2j * math.pi)
    pot = -(np.angle(wv / w1) + np.angle(w0 / wv)) / (2.0 * math.pi)
    return pot, np.column_stack([np.real(fp), -np.imag(fp)])

def _eval_mixed_far_on_points(dom, fd, fn, xp, xid, pde, param):
    out = np.zeros(len(xp), dtype=_g._pde_dtype(pde))
    for is_d, plist in ((True, fd), (False, fn)):
        for npo, grp in _g._group_by_panel_order(plist).items():
            for st in range(0, len(grp), 64):
                ch = grp[st : st + 64]
                yg, wg = _g._panel_points(dom, [p for p, _ in ch], npo)
                vg = np.concatenate([v for _, v in ch])
                yd = np.full(len(yg), is_d, bool)
                km = _mixed_ds_kernel_matrix(xp, yg, xid, yd, pde=pde, param=param)
                out += km @ (wg * vg)
    return out

def _eval_mixed_far_on_arm_interp(dom, fd, fn, ci, br, isd, hj, rt, pde, param):
    out, nf = np.zeros(len(rt), dtype=_g._pde_dtype(pde)), 20
    gx, _, _ = _dd._gauss_legendre_rule(nf)
    bd = np.full(nf, isd, bool)
    for ra, rb in ((0.0, 0.25 * hj), (0.25 * hj, 0.6 * hj), (0.6 * hj, hj)):
        if np.any(m := (rt >= ra) & (rt <= rb * (1.0 + 1e-12))):
            rn = 0.5 * (ra + rb) + 0.5 * (rb - ra) * gx
            xn = _g.BoundaryPoints2D(dom, ci, br, rn)
            fnv = _eval_mixed_far_on_points(dom, fd, fn, xn, bd, pde, param)
            xi = (2.0 * rt[m] - (ra + rb)) / (rb - ra)
            out[m] = _dd._legendre_interp_matrix(nf, xi) @ fnv
    return out

def _dyadic_arm_panels(ci: int, hj: float, n_lvl: int, include_tip=True):
    ed = ([0.0] if include_tip else []) + [
        hj * (2.0 ** (-k)) for k in range(n_lvl, -1, -1)
    ]
    segs = list(pairwise(ed))
    return [
        _g._BoundaryPanel(ci, br, a, b)
        for br in (1, 0) for a, b in (list(reversed(segs)) if br == 1 else segs)
    ]

class MixedCornerBVPSolution:
    """Solved 2D mixed Dirichlet/Neumann BIE solution (Laplace/Yukawa/Helmholtz)."""

    def __init__(
        self, domain: _g.PolygonDomain2D, side_kinds: tuple[str, ...],
        dirichlet_panels: list[_Pan], neumann_panels: list[_Pan],
        mixed_corners: tuple[int, ...], harmonic_coeffs: np.ndarray,
        options: _op.CornerOptions, *, corner_radii: np.ndarray | None = None,
        dirichlet_data: Callable[[_g.BoundaryPoints2D], np.ndarray] | None = None,
        neumann_data: Callable[[_g.BoundaryPoints2D], np.ndarray] | None = None,
    ) -> None:
        self.domain, self.side_kinds = domain, side_kinds
        self.dirichlet_panels, self.neumann_panels = dirichlet_panels, neumann_panels
        self.mixed_corners, self.options = mixed_corners, options
        self.harmonic_coeffs = np.asarray(
            harmonic_coeffs, dtype=np.result_type(harmonic_coeffs, float),
        )
        self.corner_radii = (
            0.5 * domain.shorter_side if corner_radii is None
            else np.asarray(corner_radii, float)
        )
        self.dirichlet_data, self.neumann_data = dirichlet_data, neumann_data

    def split_corner_density(
        self, corner_idx: int, *,
        exact_data_diff: Callable[[int, np.ndarray], np.ndarray] | None = None,
        drop_constant_in_split: bool = True,
    ) -> tuple[float | complex, list[_Pan], list[_Pan], float]:
        """Stabilize near-corner densities at pure-D, pure-N, or mixed corner."""
        dom, nv, bp = self.domain, self.domain.num_vertices, _g.BoundaryPoints2D
        pn, pv = _g._validate_pde(self.options.pde, self.options.param)
        dt, hj = _g._pde_dtype(pn), float(self.corner_radii[corner_idx])
        d0 = self.side_kinds[corner_idx] == "dirichlet"
        d1 = self.side_kinds[(corner_idx - 1) % nv] == "dirichlet"
        vm, hc = dom.vertices[list(self.mixed_corners)], self.harmonic_coeffs
        _, fd = _ev._split_far_panels(self.dirichlet_panels, corner_idx, hj)
        _, fn = _ev._split_far_panels(self.neumann_panels, corner_idx, hj)
        noop = (0.0, list(self.dirichlet_panels), list(self.neumann_panels), 0.0)

        def _ad(x):
            return np.asarray(x, dt)

        def _pb(z):
            return _eval_mixed_pde_basis(dom, vm, z, pn, pv)

        def _dn(x):
            _, gx, gy = _pb(x.z)
            return gx * x.normal.real[:, None] + gy * x.normal.imag[:, None]

        def _far(x, xd):
            return _eval_mixed_far_on_points(dom, fd, fn, x, xd, pn, pv)

        if not d0 and not d1:
            if self.neumann_data is None:
                return noop
            nc = self.options.n_coarse
            xs, _ = _g._panel_points(dom, _dyadic_arm_panels(corner_idx, hj, 1), nc)
            rs = 2.0 * (_ad(self.neumann_data(xs)) - _dn(xs) @ hc)
            rs = rs - _far(xs, np.zeros(len(xs), bool))
            loc_n, tr = _ev._solve_neumann_corner_dyadic(
                dom, corner_idx, hj, nc, rs, pn, pv,
            )
            return 0.0, list(self.dirichlet_panels), fn + loc_n, tr
        if d0 != d1:
            if self.dirichlet_data is None or self.neumann_data is None:
                return noop
            ncl, lp = 10, _dyadic_arm_panels(corner_idx, hj, 40)
            xl, wl = _g._panel_points(dom, lp, ncl)
            sw, nl = np.sqrt(wl), len(wl)
            ld = np.array([self.side_kinds[int(s)] == "dirichlet" for s in xl.side])
            di, ni = np.nonzero(ld)[0], np.nonzero(~ld)[0]
            xn = bp(dom, xl.corner[ni], xl.branch[ni], xl.r[ni])
            if dom.is_straight:
                kl = np.zeros((nl, nl), dt)
                xd = bp(dom, xl.corner[di], xl.branch[di], xl.r[di])
                knd = _mixed_ds_kernel_matrix(
                    xn, xd, np.zeros(len(ni), bool), np.ones(len(di), bool),
                    pde=pn, param=pv,
                )
                kl[np.ix_(ni, di)] = knd * wl[None, di]
            else:
                kl = _mixed_ds_kernel_matrix(xl, xl, ld, ld, pde=pn, param=pv)
                kl = kl * wl[None, :]
            kdn = _slp_diff_from_tip(
                -xl.offset[None, ni], xl.offset[di, None], pn, pv,
            )
            kl[np.ix_(di, ni)] = kdn * wl[None, ni]
            rs_v = np.where(ld, xl.r, 1.0)
            rsc, csc, mp = sw / rs_v, rs_v / sw, self.mixed_corners.index(corner_idx)
            al = np.zeros((nl + 1, nl + 1), dt)
            al[:nl, :nl] = np.eye(nl, dtype=dt) + rsc[:, None] * kl * csc[None, :]
            dbr, nbr = (0, 1) if d0 else (1, 0)
            ruf, _ = _dd._gauss_unit_interval(40)
            xf = bp(dom, corner_idx, dbr, hj * ruf)
            pf = _pb(xf.z)[0]
            gdf = -2.0 * (_ad(self.dirichlet_data(xf)) - pf @ hc)
            gdf = gdf - _far(xf, np.ones(len(xf), bool))
            dfit = _g.ShiftedChebyshevSideFit(ruf, gdf)
            pmf = _g.ShiftedChebyshevSideFit(ruf, pf[:, mp])
            rds, dnn = xl.r[di] / hj, _dn(xn)
            al[di, nl] = -2.0 * _ad(pmf.difference_from_tip(rds)) * rsc[di]
            al[ni, nl] = 2.0 * dnn[:, mp] * rsc[ni]
            fna = _eval_mixed_far_on_arm_interp(
                dom, fd, fn, corner_idx, nbr, False, hj, xl.r[ni], pn, pv,
            )
            xv = bp(dom, corner_idx, dbr, np.array([0.0]))
            gni = _g._free_space_green_2d(np.abs(xl.offset[ni]), pn, pv)
            al[nl, ni], al[nl, nl] = -2.0 * gni * sw[ni], -2.0
            rl = np.empty(nl + 1, dt)
            rl[di] = _ad(dfit.difference_from_tip(rds)) * rsc[di]
            rl[ni] = (2.0 * (_ad(self.neumann_data(xn)) - dnn @ hc) - fna) * rsc[ni]
            dv0 = self.dirichlet_data(xv)[0] - (_pb(xv.z)[0] @ hc)[0]
            rl[nl] = -2.0 * dv0 - _far(xv, np.array([True]))[0]
            sloc = _solve_equilibrated_lu(al, rl)[0]
            dl, nlp = _split_gauss_panels_by_kind(
                lp, sloc[:nl] * csc, ncl, self.side_kinds, nv,
            )
            da = complex(sloc[nl]) if pn == "helmholtz" else float(sloc[nl])
            return da, fd + dl, fn + nlp, _ev._tip_residual(dl)
        if (dd_fn := self.dirichlet_data) is None:
            return noop
        omj, vj = float(dom.opening_angles[corner_idx]), dom.vertices[corner_idx]
        xv = bp(dom, corner_idx, 0, np.array([0.0]))
        dv0 = dd_fn(xv)[0] - (_pb(np.array([vj]))[0] @ hc)[0]
        brv = (-2.0 * dv0 - _far(xv, np.array([True]))[0]) / (2.0 - omj / math.pi)
        bc = complex(brv) if pn == "helmholtz" else float(brv)
        fits = _ev._fit_sides(
            dom, corner_idx, hj,
            lambda _b, pf: (
                -(_pb(pf.z)[0] @ hc) if exact_data_diff is not None
                else (_ad(dd_fn(pf)) - _pb(pf.z)[0] @ hc)
            ),
        )
        fdg = _ev._group_panels_by_order(dom, fd)
        fng = _ev._group_panels_by_order(dom, fn)
        lopp = (
            _ev._build_loc_opp_quad(dom, corner_idx, hj, self.options)
            if pn != "laplace" else None
        )

        def _lrhs(br, rv):
            df = _ad(fits[br].difference_from_tip(rv / hj))
            if exact_data_diff is not None:
                df = _ad(exact_data_diff(br, rv)) + df
            r_v = -2.0 * df - _ev._far_dirichlet_diff_action(
                dom, corner_idx, br, rv, fdg, 0.0, pn, pv, lopp, bc,
            )
            dz = bp(dom, corner_idx, br, rv).offset[:, None]
            for yg, wg, vg in fng:
                sd = _slp_diff_from_tip((vj - yg.z)[None, :], dz, pn, pv)
                r_v -= sd @ (wg * vg)
            ang = -np.arctan2(rv * math.sin(omj), hj - rv * math.cos(omj)) / math.pi
            return r_v - bc * ang

        ldp, tr = _ev._solve_split_pb_local(
            dom, corner_idx, hj, self.options, drop_constant_in_split, _lrhs,
        )
        return bc, fd + ldp, list(self.neumann_panels), tr

    def evaluate_field(
        self, targets_z: np.ndarray, *, corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the interior potential ``u(z)`` at targets."""
        pn, pv = _g._validate_pde(self.options.pde, self.options.param)
        za = np.asarray(targets_z, complex)
        vm = self.domain.vertices[list(self.mixed_corners)]
        phi = _eval_mixed_pde_basis(self.domain, vm, za, pn, pv)[0]
        pot = phi @ self.harmonic_coeffs
        for kk, pl in (
            ("dirichlet", self.dirichlet_panels), ("neumann", self.neumann_panels),
        ):
            if pl:
                pot = pot + _ev._evaluate_panel_potential_and_grad(
                    self.domain, pl, kk, za, corner_indices=corner_indices,
                    corner_offsets=corner_offsets, compute_gradient=False,
                    pde=pn, param=pv,
                )[0]
        return pot

    def evaluate_field_and_gradient(
        self, targets_z: np.ndarray, *, corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None, split_corner: int | None = None,
        exact_data_diff: Callable[[int, np.ndarray], np.ndarray] | None = None,
        drop_constant_in_split: bool = True,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``u(z)`` and ``grad u(z)`` with optional corner stabilization."""
        pn, pv = _g._validate_pde(self.options.pde, self.options.param)
        za = np.asarray(targets_z, complex)
        vm = self.domain.vertices[list(self.mixed_corners)]
        phi, gxp, gyp = _eval_mixed_pde_basis(self.domain, vm, za, pn, pv)
        hc = self.harmonic_coeffs
        pot, grad = phi @ hc, np.column_stack([gxp @ hc, gyp @ hc])

        def _evp(pl, kk, pk=pn, par=pv, dl=False):
            return _ev._eval_pg(
                self.domain, pl, kk, za, corner_indices, corner_offsets, pk, par, dl,
            )

        dp, npl, bc, is_ms = self.dirichlet_panels, self.neumann_panels, 0.0, False
        if split_corner is not None:
            bc, dp, npl, _ = self.split_corner_density(
                split_corner, exact_data_diff=exact_data_diff,
                drop_constant_in_split=drop_constant_in_split,
            )
            if split_corner in self.mixed_corners:
                is_ms, mp = True, self.mixed_corners.index(split_corner)
                pot = pot + bc * phi[:, mp]
                grad = grad + bc * np.column_stack([gxp[:, mp], gyp[:, mp]])
        if dp:
            if split_corner is not None and not is_ms and bc != 0.0:
                hj = float(self.corner_radii[split_corner])
                ld, fd = _ev._split_far_panels(dp, split_corner, hj)
                p0, g0 = _evp(ld, "dirichlet", "laplace", 0.0)
                pu, gu = _analytic_wedge_dlp_const(
                    self.domain, split_corner, hj, za,
                    corner_indices, corner_offsets,
                )
                pot, grad = pot + p0 + bc * pu, grad + g0 + bc * gu
                if pn != "laplace":
                    p1, g1 = _evp([(p, v + bc) for p, v in ld], "dirichlet", dl=True)
                    pot, grad = pot + p1, grad + g1
                if fd:
                    pf, gf = _evp(fd, "dirichlet")
                    pot, grad = pot + pf, grad + gf
            else:
                pd, gd = _evp(dp, "dirichlet")
                pot, grad = pot + pd, grad + gd
        if npl:
            p_nv, gn_v = _evp(npl, "neumann")
            pot, grad = pot + p_nv, grad + gn_v
        return pot, grad

def _split_gauss_panels_by_kind(panels, rho, nc, side_kinds, nv):
    dp, npl = [], []
    for i, pan in enumerate(panels):
        sp = pan.corner if pan.branch == 0 else (pan.corner - 1) % nv
        (dp if side_kinds[sp] == "dirichlet" else npl).append(
            (pan, rho[i * nc : (i + 1) * nc].copy()),
        )
    return dp, npl

def solve_polygon_laplace_mixed(
    domain: _g.PolygonDomain2D, side_kinds: Sequence[str],
    dirichlet_data: Callable[[_g.BoundaryPoints2D], np.ndarray],
    neumann_data: Callable[[_g.BoundaryPoints2D], np.ndarray], *,
    options: _op.CornerOptions | None = None, panels_per_shortest_side: int = 4,
    mixed_band: tuple[float, float] = (0.25, 25.0), deep_rcip_levels: int = 24,
) -> tuple[MixedCornerBVPSolution, dict[str, Any]]:
    """Solve a 2D interior mixed Dirichlet/Neumann BVP (Laplace/Yukawa/Helmholtz)."""
    nv, sk = domain.num_vertices, tuple(k.lower() for k in side_kinds)
    if len(sk) != nv:
        raise ValueError(f"side_kinds length {len(sk)} must equal {nv}")
    if any(k not in ("dirichlet", "neumann") for k in sk) or len(set(sk)) < 2:
        raise ValueError(
            "side_kinds must contain at least one 'dirichlet' and one 'neumann'"
        )
    opts = _op.CornerOptions() if options is None else options
    if opts.basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {opts.basis!r}"
        )
    pn, pv = _g._validate_pde(opts.pde, opts.param)
    dt, nc, bp = _g._pde_dtype(pn), opts.n_coarse, _g.BoundaryPoints2D
    cp, star_s, hc = _g._coarse_polygon_mesh(domain, panels_per_shortest_side)
    cr = 2.0 * hc
    mcor = tuple(c for c in range(nv) if sk[(c - 1) % nv] != sk[c])
    mset, vm, mcnt = set(mcor), domain.vertices[list(mcor)], len(mcor)
    sset = {idx for s in star_s for idx in range(s, s + 4)}
    gpan = [p for i, p in enumerate(cp) if i not in sset]

    def _is_ds(c, br):
        return sk[c if br == 0 else (c - 1) % nv] == "dirichlet"

    def _km(x, y, xd, yd):
        return _mixed_ds_kernel_matrix(x, y, xd, yd, pde=pn, param=pv)

    def _aug(pts, is_db):
        pbv, gxb, gyb = _eval_mixed_pde_basis(domain, vm, pts.z, pn, pv)
        dn = gxb * pts.normal.real[:, None] + gyb * pts.normal.imag[:, None]
        return np.where(is_db[:, None], -2.0 * pbv, 2.0 * dn)

    if opts.basis == "dyadic_rcip":
        ms = max(int(deep_rcip_levels), 2)
        nbr, tip_r, br_d, pbs, mode = 0, cr, [], [], "mixed_dyadic_rcip"
    else:
        ms, tolp = max(0, int(opts.outer_shells)), float(opts.power_tol)
        tip_r, dp_pr = cr * (2.0 ** (-ms)), (75 if tolp <= 1e-13 else 65)
        pb_map = {
            (im, isd): _bs.build_power_band_basis(
                band=mixed_band if im else opts.band, tol=tolp,
                kind="dirichlet" if isd else "neumann", n_coarse=nc,
                include_constant=(isd and not im), decimal_prec=dp_pr,
            )
            for im in (False, True) for isd in (True, False)
        }
        nbr = 2 * nv
        br_d = [_is_ds(i // 2, i % 2) for i in range(nbr)]
        pbs = [pb_map[((i // 2) in mset, br_d[i])] for i in range(nbr)]
        mode = "mixed_hybrid_power_band_rcip" if ms > 0 else "mixed_power_band"
    if ms > 0:
        inc_t = opts.basis == "dyadic_rcip"
        for c in range(nv):
            gpan.extend(_dyadic_arm_panels(c, float(cr[c]), ms, inc_t))
    slb, off = [], 0
    for pbi in pbs:
        slb.append(slice(off, off + pbi.num_nodes))
        off += pbi.num_nodes
    ng = len(gpan) * nc
    slg, sla = slice(off, off + ng), slice(off + ng, off + ng + mcnt)
    ntot = off + ng + mcnt
    bpts = [
        bp(domain, i // 2, i % 2, float(tip_r[i // 2]) * pbs[i].nodes)
        for i in range(nbr)
    ]
    a_sys, rhs = np.zeros((ntot, ntot), dt), np.zeros(ntot, dt)
    gd = (
        np.array([_is_ds(p.corner, p.branch) for p in gpan for _ in range(nc)])
        if ng > 0 else np.empty(0, bool)
    )
    xg, swg, get_f = _so._assemble_pb_system_blocks(
        domain, pbs, bpts, slb, br_d, tip_r, gpan, slg, nc, gd, a_sys, _km,
        pde=pn, near_gauss_fine=True, use_straight_memo=False,
    )
    if xg is not None:
        a_sys[slg, sla] = _aug(xg, gd) * swg[:, None]
        dg_v = -2.0 * np.asarray(dirichlet_data(xg), dt)
        ng_v = 2.0 * np.asarray(neumann_data(xg), dt)
        rhs[slg] = np.where(gd, dg_v, ng_v) * swg
    for i in range(nbr):
        sxi = pbs[i].nodes**pbs[i].weight_exponent
        bd = np.full(len(bpts[i]), br_d[i], bool)
        a_sys[slb[i], sla] = _aug(bpts[i], bd) * sxi[:, None]
        fn_b, s_v = (dirichlet_data, -2.0) if br_d[i] else (neumann_data, 2.0)
        rhs[slb[i]] = s_v * np.asarray(fn_b(bpts[i]), dt) * sxi
    for mi, cm in enumerate(mcor):
        row = sla.start + mi
        xv = bp(domain, cm, 0 if sk[cm] == "dirichlet" else 1, np.array([0.0]))
        rhs[row], a_sys[row, row] = -2.0 * dirichlet_data(xv)[0], -2.0
        xvd = np.array([True])
        if xg is not None:
            kvg = _km(xv, xg, xvd, gd)[0]
            if np.any(inc := (xg.corner == cm) & (~gd)):
                kvg[inc] = -2.0 * _g._free_space_green_2d(
                    np.abs(xg.offset[inc]), pn, pv,
                )
            a_sys[row, slg] = kvg * swg
        for i in range(nbr):
            ci, bi = divmod(i, 2)
            pbi, hi = pbs[i], float(tip_r[ci])
            if ci == cm:
                if br_d[i] and domain.curvatures[int(bpts[i].side[0])] == 0.0:
                    continue
                yf, wf, em = get_f(i)
                ay = np.abs(yf.offset)
                kv = (
                    (yf.curvature / (2 * math.pi))
                    * _g._kernel_alpha(ay, pn, pv) * wf
                    if br_d[i] else -2.0 * _g._free_space_green_2d(ay, pn, pv) * wf
                )
                a_sys[row, slb[i]] = kv @ em
            else:
                yq = bp(domain, ci, bi, hi * pbi.far_nodes)
                km = _km(xv, yq, xvd, np.full(len(yq), br_d[i], bool))[0] * hi
                a_sys[row, slb[i]] = km @ pbi.far_matrix
    a_sys[np.arange(sla.start), np.arange(sla.start)] += 1.0
    sol_v, cond, res = _solve_equilibrated_lu(a_sys, rhs)
    dp, npl = [], []
    for i in range(nbr):
        ci, bi = divmod(i, 2)
        (dp if br_d[i] else npl).extend(_ev._expand_pb_branch_panels(
            ci, bi, float(tip_r[ci]), pbs[i], sol_v[slb[i]],
        ))
    if ng > 0:
        dg, ngp = _split_gauss_panels_by_kind(gpan, sol_v[slg] / swg, nc, sk, nv)
        dp.extend(dg)
        npl.extend(ngp)
    return (
        MixedCornerBVPSolution(
            domain, sk, dp, npl, mcor, sol_v[sla], opts, corner_radii=cr,
            dirichlet_data=dirichlet_data, neumann_data=neumann_data,
        ),
        {
            "basis": opts.basis, "pde": pn, "param": pv, "mode": mode,
            "unknowns": ntot, "mixed_corners": mcor, "condition_number": cond,
            "residual": res, "outer_shells": ms,
        },
    )
