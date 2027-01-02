# SPDX-License-Identifier: MIT
"""Near-corner potential/gradient evaluation and GMRES linear solver."""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
from scipy.linalg import lu_solve

from ..recursive_3d_rcip import _loopty_bundle as _lb
from . import _dd_linalg as _dd, basis as _bs, geometry as _g, operator as _op


_Pan = tuple[_g._BoundaryPanel, np.ndarray]

def _mgs_gmres(matvec, rhs, *, tol: float = 1e-15, maxiter: int = 250):
    dt = np.result_type(rhs, float)
    ra = np.asarray(rhs, dt)
    n, beta = len(ra), float(np.linalg.norm(ra))
    if beta == 0.0:
        return np.zeros(n, dt), 0, 0.0
    mc = min(maxiter, n)
    qb, hm = np.empty((mc + 1, n), dt), np.zeros((mc + 1, mc), dt)
    qb[0], old, res, lk, ys = ra / beta, 1.0, 1.0, 0, np.zeros(1, dt)
    for k in range(mc):
        lk, v = k, matvec(qb[k])
        for _ in range(2):
            for j in range(k + 1):
                c = np.vdot(qb[j], v)
                hm[j, k] += c
                v = v - c * qb[j]
        hm[k + 1, k] = (hn := float(np.linalg.norm(v)))
        e1 = np.zeros(k + 2, dt)
        e1[0] = beta
        ys = np.linalg.lstsq(hm[: k + 2, : k + 1], e1, rcond=None)[0]
        res = float(np.linalg.norm(hm[: k + 2, : k + 1] @ ys - e1) / beta)
        if res < tol or hn < 1e-300 or (res < 1e-13 and res > 0.5 * old):
            break
        old, qb[k + 1] = res, v / hn
    return qb[: lk + 1].T @ ys, lk + 1, res

def _split_far_panels(panels, corner_idx: int, h_j: float):
    lim, loc, far = h_j * (1.0 + 1e-9), [], []
    for p, v in panels:
        (loc if (p.corner == corner_idx and p.r_hi <= lim) else far).append((p, v))
    return loc, far

def _group_panels_by_order(domain, panels):
    out = []
    for n_p, g in _g._group_by_panel_order(panels).items():
        pts, wts = _g._panel_points(domain, [p for p, _ in g], n_p)
        out.append((pts, wts, np.concatenate([v for _, v in g])))
    return out

def _expand_pb_branch_panels(ci: int, br: int, hi: float, pb, yb):
    nf, ed, rf = pb.n_fine_per_panel, pb.fine_edges, pb.fine_interp @ yb
    return [
        (
            _g._BoundaryPanel(ci, br, hi * float(ed[q]), hi * float(ed[q + 1])),
            sl if br == 0 else sl[::-1],
        )
        for q in range(len(ed) - 1) for sl in (rf[q * nf : (q + 1) * nf],)
    ]

def _pb_fine_quad_and_interp(dom, ci: int, br: int, hi: float, pb):
    nf, ed, npb = pb.n_fine_per_panel, pb.fine_edges, pb.num_nodes
    fp = [
        _g._BoundaryPanel(ci, br, hi * float(ed[q]), hi * float(ed[q + 1]))
        for q in range(len(ed) - 1)
    ]
    yf, wf = _g._panel_points(dom, fp, nf)
    em = (
        pb.fine_interp if br == 0
        else pb.fine_interp.reshape(-1, nf, npb)[:, ::-1, :].reshape(-1, npb)
    )
    return yf, wf, em

def _tip_residual(panels) -> float:
    return float(max(
        (abs(v[0] if p.branch == 0 else v[-1]) for p, v in panels if p.r_lo == 0.0),
        default=0.0,
    ))

def _fit_sides(dom, ci, hj, val_fn):
    ru, _ = _dd._gauss_unit_interval(60)
    bp = _g.BoundaryPoints2D
    return {
        br: _g.ShiftedChebyshevSideFit(ru, val_fn(br, bp(dom, ci, br, hj * ru)))
        for br in (0, 1)
    }

def _solve_split_pb_local(dom, ci, hj, opts, drop_c, rhs_fn):
    pn, pv = _g._validate_pde(opts.pde, opts.param)
    blk = _op.build_power_band_corner_operator(
        float(dom.opening_angles[ci]),
        _op._pb_opts(opts, pn, pv, kind="dirichlet", outer_shells=0,
                     include_constant=not drop_c),
        corner_radius=2.0 * hj,
    )
    assert blk.power_basis is not None and blk.inner_lu is not None
    pb, rn = blk.power_basis, hj * blk.power_basis.nodes
    yb = lu_solve(blk.inner_lu, np.concatenate([rhs_fn(1, rn), rhs_fn(0, rn)]))
    nb = pb.num_nodes
    p1 = _expand_pb_branch_panels(ci, 1, hj, pb, yb[:nb])
    p0 = _expand_pb_branch_panels(ci, 0, hj, pb, yb[nb:])
    out = [it for pr in zip(p1, p0, strict=True) for it in pr]
    return out, _tip_residual(out)

def _build_loc_opp_quad(dom, ci, hj, opts):
    pb = _bs.build_power_band_basis(
        band=opts.band, tol=opts.power_tol, kind="dirichlet", n_coarse=opts.n_coarse,
    )
    bp = _g.BoundaryPoints2D
    return {
        br: (bp(dom, ci, br, hj * pb.fine_nodes), hj * pb.fine_weights)
        for br in (0, 1)
    }

def _eval_kernel_block(
    disp, ny, kind, pde, param, *, compute_gradient, delta_laplace=False,
):
    r2 = np.real(disp * np.conj(disp))
    ra = np.sqrt(r2)
    if kind == "dirichlet":
        dot = np.real(disp * np.conj(ny))
        alp, beta = _g._kernel_alpha_beta(ra, pde, param)
        fac = (
            _g._kernel_alpha_m1_over_r2(ra, pde, param)
            if delta_laplace else alp / r2
        ) / (2.0 * math.pi)
        kp = fac * dot
        if not compute_gradient:
            return kp, None, None
        ur2 = dot / r2
        return (
            kp,
            fac * (ny.real - 2 * ur2 * disp.real) + beta * ur2 * disp.real,
            fac * (ny.imag - 2 * ur2 * disp.imag) + beta * ur2 * disp.imag,
        )
    kp = _g._free_space_green_2d(ra, pde, param)
    if not compute_gradient:
        return kp, None, None
    fac = -_g._kernel_alpha_beta(ra, pde, param)[0] / (2.0 * math.pi * r2)
    return kp, fac * disp.real, fac * disp.imag

def _evaluate_panel_potential_and_grad(
    dom, panels, kind, targets_z, *, corner_indices=None, corner_offsets=None,
    compute_gradient=False, pde="laplace", param=0.0, delta_laplace=False,
):
    pn, pv = _g._validate_pde(pde, param)
    is_c = panels and np.iscomplexobj(panels[0][1])
    dt = np.complex128 if is_c else _g._pde_dtype(pn)
    za, bp = np.asarray(targets_z, complex), _g.BoundaryPoints2D
    nt, ci, co = len(za), corner_indices, corner_offsets
    ct = np.full(nt, -1, int) if ci is None else np.asarray(ci, int)
    ot = np.zeros(nt, complex) if co is None else np.asarray(co, complex)
    pot, gxo = np.zeros(nt, dt), (np.zeros(nt, dt) if compute_gradient else None)
    gyo = np.zeros(nt, dt) if compute_gradient else None

    def _disp(m, yp):
        return np.where(
            ct[m, None] == yp.corner[None, :],
            ot[m, None] - yp.offset[None, :], za[m, None] - yp.z[None, :],
        )

    def _acc(m, dp, ny, wv):
        kp, kx, ky = _eval_kernel_block(
            dp, ny, kind, pn, pv, compute_gradient=compute_gradient,
            delta_laplace=delta_laplace,
        )
        pot[m] += kp @ wv
        if gxo is not None and gyo is not None:
            gxo[m] += kx @ wv
            gyo[m] += ky @ wv

    use_lp = pn == "laplace" and not delta_laplace
    is_dir = kind == "dirichlet"

    def _acc_pts(m, yz, yc_a, yoff, ny, wv, dp_fallback=None):
        if use_lp and len(yz) > 0:
            res_lp = _lb.accum_panel_2d_laplace_loopty(
                za[m], ct[m], ot[m], yz, yc_a, yoff, ny, wv,
                is_dirichlet=is_dir, compute_grad=compute_gradient,
            )
            if res_lp is not None:
                p_add, gx_add, gy_add = res_lp
                pot[m] += p_add
                if gxo is not None and gyo is not None:
                    assert gx_add is not None and gy_add is not None
                    gxo[m] += gx_add
                    gyo[m] += gy_add
                return
        dp = (
            dp_fallback
            if dp_fallback is not None
            else np.where(
                ct[m, None] == yc_a[None, :],
                ot[m, None] - yoff[None, :],
                za[m, None] - yz[None, :],
            )
        )
        _acc(m, dp, ny[None, :], wv)

    sl_all = slice(None)
    for npo, grp in _g._group_by_panel_order(panels).items():
        gx, gw, _ = _dd._gauss_legendre_rule(npo)
        xe, we, _ = _dd._gauss_legendre_rule(max(npo, 20))
        for st in range(0, len(grp), 128):
            ch = grp[st : st + 128]
            cl, cp = len(ch), [p for p, _ in ch]
            lens = np.array([p.length for p in cp], float)
            cvals = np.concatenate([v for _, v in ch])
            yc, wc = _g._panel_points(dom, cp, npo)
            dq = _disp(sl_all, yc).reshape(nt, cl, npo)
            yep = bp(
                dom, np.repeat([p.corner for p in cp], 2),
                np.repeat([p.branch for p in cp], 2),
                np.array([r for p in cp for r in (p.r_lo, p.r_hi)], float),
            )
            dep = np.min(np.abs(_disp(sl_all, yep).reshape(nt, cl, 2)), axis=2)
            fm = np.minimum(np.min(np.abs(dq), axis=2), dep) >= lens[None, :]
            if np.any(af := np.all(fm, axis=0)):
                fc = np.nonzero(af)[0]
                ni = (fc[:, None] * npo + np.arange(npo)[None, :]).ravel()
                _acc_pts(
                    sl_all, yc.z[ni], yc.corner[ni], yc.offset[ni], yc.normal[ni],
                    cvals[ni] * wc[ni],
                    dp_fallback=dq[:, fc, :].reshape(nt, len(fc) * npo),
                )
            for col in np.nonzero(~af)[0]:
                pan, vals = ch[int(col)]
                far, lp = fm[:, int(col)], pan.length
                cp0, bp0 = pan.corner, pan.branch
                if np.any(far):
                    yf = bp(dom, cp0, bp0, pan.map_r(gx))
                    _acc_pts(
                        far, yf.z, yf.corner, yf.offset, yf.normal,
                        vals * gw * 0.5 * lp,
                    )
                stack = [(-1.0, 1.0, np.nonzero(~far)[0])]
                while stack:
                    ax, bx, ixs = stack.pop()
                    slen = 0.5 * (bx - ax) * lp
                    ych = bp(dom, cp0, bp0, pan.map_r(np.linspace(ax, bx, 9)))
                    ok = (
                        np.min(np.abs(_disp(ixs, ych)), axis=1) >= 0.999 * slen
                        if slen > 1e-14 * lp else np.ones(len(ixs), bool)
                    )
                    if np.any(ok):
                        xev = 0.5 * (ax + bx) + 0.5 * (bx - ax) * xe
                        yev = bp(dom, cp0, bp0, pan.map_r(xev))
                        wv = (_dd._legendre_interp_matrix(npo, xev) @ vals) * we
                        _acc_pts(
                            ixs[ok], yev.z, yev.corner, yev.offset, yev.normal,
                            wv * 0.5 * slen,
                        )
                    if np.any(~ok):
                        mx, rem = 0.5 * (ax + bx), ixs[~ok]
                        stack.extend(((ax, mx, rem), (mx, bx, rem)))
    if gxo is None or gyo is None:
        return pot, None
    return pot, np.column_stack([gxo, gyo])

def _eval_pg(dom, pl, kind, za, ci, co, pn, pv, dl=False):
    po, go = _evaluate_panel_potential_and_grad(
        dom, pl, kind, za, corner_indices=ci, corner_offsets=co,
        compute_gradient=True, pde=pn, param=pv, delta_laplace=dl,
    )
    assert go is not None
    return po, go

def _dirichlet_kernel_diff_from_corner(dom, ci, tbr, tr, sp, so):
    nv = dom.num_vertices
    ss = sp.corner if sp.branch == 0 else (sp.corner - 1) % nv
    ts = ci if tbr == 0 else (ci - 1) % nv
    if ss == ts:
        return np.zeros((len(tr), so), float)
    gx, gw, _ = _dd._gauss_legendre_rule(so)
    yp = _g.BoundaryPoints2D(dom, sp.corner, sp.branch, sp.map_r(gx))
    xp = _g.BoundaryPoints2D(dom, ci, tbr, tr)
    d0 = -yp.offset[None] if sp.corner == ci else (dom.vertices[ci] - yp.z)[None]
    dz = xp.offset[:, None]
    k = np.imag(yp.tangent[None, :] * dz / ((d0 + dz) * d0)) / math.pi
    return k * (0.5 * sp.length * gw)[None, :]

def _delta_dirichlet_kernel_diff(d0, dz, ny, pde, param):
    def _ev_k(d, cg):
        return _eval_kernel_block(
            d, ny, "dirichlet", pde, param, compute_gradient=cg, delta_laplace=True,
        )

    sm = np.abs(dz) < 1e-5 * np.maximum(np.abs(d0), 1e-300)
    _, gxm, gym = _ev_k(d0 + 0.5 * dz, True)
    kp1, kp0 = _ev_k(d0 + dz, False)[0], _ev_k(d0, False)[0]
    return np.where(sm, -2.0 * (gxm * dz.real + gym * dz.imag), -2.0 * (kp1 - kp0))

def _far_dirichlet_diff_action(
    dom, ci, br, r_vals, fgrps, b_shift, pde, param, lopp=None,
    b_loc: float | complex = 0.0,
):
    out = np.zeros(len(r_vals), dtype=_g._pde_dtype(pde))
    ts = ci if br == 0 else (ci - 1) % dom.num_vertices
    vj, xp = dom.vertices[ci], _g.BoundaryPoints2D(dom, ci, br, r_vals)
    dz = xp.offset[:, None]
    for yg, wg, vg in fgrps:
        if not np.any(ds := yg.side != ts):
            continue
        d0_1d = np.where(yg.corner == ci, -yg.offset, vj - yg.z)
        res_lp = _lb.eval_far_dirichlet_diff_2d_loopty(
            xp.offset, d0_1d[ds], yg.tangent[ds], (wg * (vg - b_shift))[ds],
        )
        if res_lp is not None:
            out += res_lp
        if res_lp is None or pde != "laplace":
            d0 = d0_1d[None, :]
            sd0 = np.where(ds[None], d0, 1.0)
            sd = np.where(ds[None], d0 + dz, 1.0)
            if res_lp is None:
                dk = np.where(
                    ds[None],
                    np.imag(yg.tangent[None] * dz / (sd * sd0)) / math.pi,
                    0.0,
                )
                out += dk @ (wg * (vg - b_shift))
            if pde != "laplace":
                dkp = _delta_dirichlet_kernel_diff(
                    sd0, dz, yg.normal[None], pde, param,
                )
                out += np.where(ds[None], dkp, 0.0) @ (wg * vg)
    if pde != "laplace" and lopp is not None and b_loc != 0.0:
        yo, wo = lopp[1 - br]
        dkl = _eval_kernel_block(
            xp.offset[:, None] - yo.offset[None], yo.normal[None], "dirichlet",
            pde, param, compute_gradient=False, delta_laplace=True,
        )[0]
        out += b_loc * ((-2.0 * dkl) @ wo)
    return out

def _eval_far_neumann_on_points(dom, far_panels, x_pts, pde, param):
    is_c = pde == "helmholtz" or (far_panels and np.iscomplexobj(far_panels[0][1]))
    out = np.zeros(len(x_pts), np.complex128 if is_c else np.float64)
    bp = _g.BoundaryPoints2D
    for npo, grp in _g._group_by_panel_order(far_panels).items():
        xe, we, _ = _dd._gauss_legendre_rule(max(npo, 24))
        cp = [p for p, _ in grp]
        ya, wa = _g._panel_points(dom, cp, npo)
        va = np.concatenate([v for _, v in grp])
        da = _g._boundary_displacements(x_pts, ya)[0]
        dm = np.min(np.abs(da).reshape(len(x_pts), len(grp), npo), axis=(0, 2))
        lens = np.array([p.length for p in cp], float)
        if len(fi := np.nonzero(dm >= 0.8 * lens)[0]) > 0:
            ni = (fi[:, None] * npo + np.arange(npo)[None, :]).ravel()
            yf = bp(dom, ya.corner[ni], ya.branch[ni], ya.r[ni])
            km = _g._bie_kernel_matrix(x_pts, yf, "neumann", pde=pde, param=param)
            out += km @ (wa[ni] * va[ni])
        for idx in np.nonzero(dm < 0.8 * lens)[0]:
            pan, vals = grp[int(idx)]
            for ax, bx in ((-1.0, 0.0), (0.0, 1.0)):
                xs = 0.5 * (ax + bx) + 0.5 * (bx - ax) * xe
                ys = bp(dom, pan.corner, pan.branch, pan.map_r(xs))
                km = _g._bie_kernel_matrix(
                    x_pts, ys, "neumann", pde=pde, param=param,
                )
                iv = _dd._legendre_interp_matrix(npo, xs) @ vals
                out += km @ (0.25 * pan.length * we * iv)
    return out

def _solve_neumann_corner_dyadic(dom, ci, hj, nc, rhs_star, pde, param):
    blk = _op.build_dyadic_rcip_corner_operator(
        float(dom.opening_angles[ci]), kind="neumann", n_coarse=nc,
        pde=pde, param=param, corner_radius=hj,
    )
    exp = blk.expand(rhs_star, corner_radius=hj, project_rings=False, deep_levels=45)
    loc = [(_g._BoundaryPanel(ci, br, r0, r1), v) for br, r0, r1, v in exp]
    return loc, _tip_residual(loc)

class CornerBVPSolution:
    """Solved 2D boundary integral density supporting field and gradient queries."""

    def __init__(
        self, domain: _g.PolygonDomain2D, kind: str, panels: list[_Pan],
        corner_radii: np.ndarray, options: _op.CornerOptions,
        boundary_data: Callable[[_g.BoundaryPoints2D], np.ndarray], *,
        corner_blocks: list[_op.CornerBlock] | None = None,
        coarse_star_rhs: list[np.ndarray] | None = None,
    ) -> None:
        self.domain, self.kind, self.panels = domain, kind, panels
        self.corner_radii = np.asarray(corner_radii, float)
        self.options, self.boundary_data = options, boundary_data
        self.corner_blocks, self.coarse_star_rhs = corner_blocks, coarse_star_rhs

    def evaluate_field(
        self, targets_z: np.ndarray, *, corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None,
    ) -> np.ndarray:
        """Evaluate the interior potential ``u(z)`` at targets."""
        pn, pv = _g._validate_pde(self.options.pde, self.options.param)
        return _evaluate_panel_potential_and_grad(
            self.domain, self.panels, self.kind, targets_z,
            corner_indices=corner_indices, corner_offsets=corner_offsets,
            compute_gradient=False, pde=pn, param=pv,
        )[0]

    def split_corner_density(
        self, corner_idx: int, *,
        exact_data_diff: Callable[[int, np.ndarray], np.ndarray] | None = None,
        drop_constant_in_split: bool = True, project_rings: bool | None = None,
    ) -> tuple[float | complex, list[_Pan], float]:
        """Compute stabilized near-corner density at corner ``j`` (D or N)."""
        dom, opts, bp = self.domain, self.options, _g.BoundaryPoints2D
        pn, pv = _g._validate_pde(opts.pde, opts.param)
        dt, hj = _g._pde_dtype(pn), float(self.corner_radii[corner_idx])
        _, far = _split_far_panels(self.panels, corner_idx, hj)
        star = _g._star_panels(corner_idx, 0.5 * hj)
        if self.kind == "neumann":
            nc = opts.n_coarse
            xs, _ = _g._panel_points(dom, star, nc)
            rs = (
                2.0 * np.asarray(self.boundary_data(xs), dt)
                - _eval_far_neumann_on_points(dom, far, xs, pn, pv)
            )
            if pn == "laplace":
                gl = _dd._gauss_legendre_rule
                rs = rs - sum(
                    float(np.dot(0.5 * p.length * gl(len(v))[1], v))
                    for p, v in self.panels
                )
            loc_n, tr = _solve_neumann_corner_dyadic(
                dom, corner_idx, hj, nc, rs, pn, pv,
            )
            return 0.0, far + loc_n, tr
        fgrps = _group_panels_by_order(dom, far)
        c0, c1, z0 = np.zeros(2, dt), np.zeros(2, float), np.array([0.0])
        for yg, wg, vg in fgrps:
            for br in (0, 1):
                ts = corner_idx if br == 0 else (corner_idx - 1) % dom.num_vertices
                if not np.any(vm := (yg.side != ts) & (yg.corner != corner_idx)):
                    continue
                xt = bp(dom, corner_idx, br, z0)
                kp = _g._bie_kernel_matrix(xt, yg, "dirichlet", pde=pn, param=pv)[0]
                k0 = _g._bie_kernel_matrix(xt, yg, "dirichlet")[0]
                c0[br] += np.where(vm, kp * wg, 0.0) @ vg
                c1[br] += float(np.sum(np.where(vm, k0 * wg, 0.0)))
        g0 = self.boundary_data(bp(dom, corner_idx, 0, z0))[0]
        br_v = np.mean((2.0 * g0 + c0) / (-2.0 + c1))
        bc = complex(br_v) if pn == "helmholtz" else float(br_v)
        fits = (
            _fit_sides(dom, corner_idx, hj, lambda _b, xp: self.boundary_data(xp))
            if exact_data_diff is None else {}
        )
        lopp = (
            _build_loc_opp_quad(dom, corner_idx, hj, opts)
            if pn != "laplace" else None
        )

        def _rhs(br, rv):
            gd = np.asarray(
                exact_data_diff(br, rv) if exact_data_diff is not None
                else fits[br].difference_from_tip(rv / hj),
                dtype=dt,
            )
            return -2.0 * gd - _far_dirichlet_diff_action(
                dom, corner_idx, br, rv, fgrps, bc, pn, pv, lopp, bc,
            )

        omj = float(dom.opening_angles[corner_idx])
        proj = opts.project_rings if project_rings is None else bool(project_rings)
        sh_far = [(p, v - bc) for p, v in far]
        if opts.basis == "power_band" and opts.outer_shells == 0:
            loc_p, tr = _solve_split_pb_local(
                dom, corner_idx, hj, opts, drop_constant_in_split, _rhs,
            )
            return bc, sh_far + loc_p, tr
        nc, gx = opts.n_coarse, _dd._gauss_legendre_rule(opts.n_coarse)[0]
        rs = np.concatenate([_rhs(p.branch, p.map_r(gx)) for p in star])
        blk = (
            _op.build_power_band_corner_operator(
                omj, _op._pb_opts(
                    opts, pn, pv, kind="dirichlet",
                    include_constant=not drop_constant_in_split,
                ), corner_radius=hj,
            )
            if opts.basis == "power_band"
            else _op.build_dyadic_rcip_corner_operator(
                omj, kind="dirichlet", n_coarse=nc, pde=pn, param=pv,
                corner_radius=hj,
            )
        )
        exp = blk.expand(rs, corner_radius=hj, project_rings=proj)
        loc_p = [(_g._BoundaryPanel(corner_idx, b, a, r), v) for b, a, r, v in exp]
        return bc, sh_far + loc_p, _tip_residual(loc_p)

    def evaluate_field_and_gradient(
        self, targets_z: np.ndarray, *, corner_indices: np.ndarray | None = None,
        corner_offsets: np.ndarray | None = None, split_corner: int | None = None,
        exact_data_diff: Callable[[int, np.ndarray], np.ndarray] | None = None,
        drop_constant_in_split: bool = True, project_rings: bool | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate ``u(z)`` and ``grad u(z)`` with optional stabilization."""
        pn, pv = _g._validate_pde(self.options.pde, self.options.param)
        kw = (self.domain, self.kind, targets_z, corner_indices, corner_offsets)
        if split_corner is None:
            return _eval_pg(kw[0], self.panels, *kw[1:], pn, pv)
        bc, up, _ = self.split_corner_density(
            split_corner, exact_data_diff=exact_data_diff,
            drop_constant_in_split=drop_constant_in_split,
            project_rings=project_rings,
        )
        if self.kind == "dirichlet" and pn != "laplace":
            p0, g0 = _eval_pg(kw[0], up, *kw[1:], "laplace", 0.0)
            dp, dg = _eval_pg(
                kw[0], [(p, v + bc) for p, v in up], *kw[1:], pn, pv, True,
            )
            return p0 - bc + dp, g0 + dg
        pot, grad = _eval_pg(kw[0], up, *kw[1:], pn, pv)
        return pot - bc, grad
