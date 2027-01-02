# SPDX-License-Identifier: MIT
"""Dirichlet and Neumann 2D polygon Laplace/Yukawa/Helmholtz power-band solvers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from . import (
    _precond as _pc,
    basis as _bs,
    eval as _ev,
    geometry as _g,
    operator as _op,
)


def _solve_gmres_or_lu(matvec, build_dense, rhs, gmres_tol):
    ys, its, res = _ev._mgs_gmres(matvec, rhs, tol=gmres_tol)
    if res <= 3e-14:
        return ys, its, "gmres", res
    ys = np.linalg.solve(build_dense(), rhs)
    den = max(float(np.linalg.norm(rhs)), 1e-300)
    return ys, 0, "lu", float(np.linalg.norm(matvec(ys) - rhs) / den)

def _assemble_pb_system_blocks(
    dom, pbs, br_pts, sl_br, br_d, tip_r, g_panels, sl_g, nc, gd, a_sys,
    kernel_fn, *, pde, near_gauss_fine=False, use_straight_memo=False,
):
    nbr, ng = len(pbs), len(g_panels) * nc
    sx = [p.nodes**p.weight_exponent for p in pbs]
    xd = [np.full(len(bp), d, bool) for bp, d in zip(br_pts, br_d, strict=True)]
    if ng > 0:
        xg, wg = _g._panel_points(dom, g_panels, nc)
        swg = np.sqrt(wg)
        kgg = kernel_fn(xg, xg, gd, gd) * wg[None, :]
        a_sys[sl_g, sl_g] = swg[:, None] * kgg / swg[None, :]
        for j in range(nbr):
            a_sys[sl_br[j], sl_g] = sx[j][:, None] * (
                kernel_fn(br_pts[j], xg, xd[j], gd) * swg[None, :]
            )
    else:
        xg, swg = None, np.empty(0, float)
    fc, memo = {}, {}

    def _get_f(ib):
        if ib not in fc:
            ci, bi = divmod(ib, 2)
            fc[ib] = _ev._pb_fine_quad_and_interp(
                dom, ci, bi, float(tip_r[ci]), pbs[ib],
            )
        return fc[ib]

    def _fblk(xp, xid, ib):
        yf, wf, em = _get_f(ib)
        yd = np.full(len(yf), br_d[ib], bool)
        return (kernel_fn(xp, yf, xid, yd) * wf[None, :]) @ em

    for i in range(nbr):
        ci, bri = divmod(i, 2)
        pbi, hi = pbs[i], float(tip_r[ci])
        yq = _g.BoundaryPoints2D(dom, ci, bri, hi * pbi.far_nodes)
        yid = np.full(len(yq), br_d[i], bool)
        for j in range(nbr):
            if j // 2 == ci:
                if j == i and dom.curvatures[int(br_pts[i].side[0])] == 0.0:
                    continue
                mk = (
                    (round(float(dom.opening_angles[ci]), 11),
                     0.0 if pde == "laplace" else round(hi, 11))
                    if (use_straight_memo and dom.is_straight) else None
                )
                if mk is None or mk not in memo:
                    blk = sx[j][:, None] * _fblk(br_pts[j], xd[j], i)
                    if mk is not None:
                        memo[mk] = blk
                else:
                    blk = memo[mk]
                a_sys[sl_br[j], sl_br[i]] = blk
            else:
                kf = kernel_fn(br_pts[j], yq, xd[j], yid) * hi
                a_sys[sl_br[j], sl_br[i]] = sx[j][:, None] * (kf @ pbi.far_matrix)
        if xg is not None:
            kg = (
                _fblk(xg, gd, i) if (near_gauss_fine and np.any(xg.corner == ci))
                else (kernel_fn(xg, yq, gd, yid) * hi) @ pbi.far_matrix
            )
            a_sys[sl_g, sl_br[i]] = swg[:, None] * kg
    return xg, swg, _get_f

def _advance_curved_shells_ccw(dom, ci, hc, r_init, n_shells, nc, kind, pde, param):
    dt = _g._pde_dtype(pde)
    inn, out = np.r_[nc : 5 * nc], np.r_[0:nc, 5 * nc : 6 * nc]

    def _blk(sf):
        pa, wa = _g._panel_points(dom, _g._star_panels(ci, hc * sf, True), nc)
        kf = _g._bie_kernel_matrix(pa, pa, kind, pde=pde, param=param) * wa[None, :]
        return (
            kf[np.ix_(inn, out)], kf[np.ix_(out, inn)],
            np.eye(2 * nc, dtype=dt) + kf[np.ix_(out, out)],
        )

    rc, lvls = _op._march_ccw_shells(np.asarray(r_init, dt), n_shells, nc, _blk)
    return rc, tuple(lvls)

def _build_curved_corner_operator_hybrid(dom, ci, hc, opts):
    nc, om = opts.n_coarse, float(dom.opening_angles[ci])
    pn, pv = _g._validate_pde(opts.pde, opts.param)
    ms = opts.outer_shells
    base = _op.build_power_band_corner_operator(
        om, _op._pb_opts(opts, pn, pv, outer_shells=0),
        corner_radius=2.0 * hc * (2.0 ** (-ms)),
    )
    if ms == 0:
        return base
    rc, lvls = _advance_curved_shells_ccw(
        dom, ci, hc, base.compressed_inverse, ms, nc, opts.kind.lower(), pn, pv,
    )
    return _op.CornerBlock(
        om, opts.kind.lower(), "hybrid_power_band_rcip", nc, "ccw", 1.0,
        base.prolongation, rc, base.inner_matrix, base.inner_lu,
        base.power_basis, ms, base.coupled_star_lu, lvls,
    )

def solve_polygon_laplace_power_band(
    domain: _g.PolygonDomain2D,
    boundary_data: Callable[[_g.BoundaryPoints2D], np.ndarray], *,
    options: _op.CornerOptions | None = None, panels_per_shortest_side: int = 4,
    use_compressed_coarse: bool = False, gmres_tol: float = 1e-15,
    deep_rcip_levels: int = 45, precondition: bool = False,
    matrix_free: bool = False,
) -> tuple[_ev.CornerBVPSolution, dict[str, Any]]:
    """Solve an interior 2D Laplace/Yukawa/Helmholtz BVP via power-band RCIP."""
    opts = _op.CornerOptions() if options is None else options
    kind = opts.kind.lower()
    if kind not in ("dirichlet", "neumann"):
        raise ValueError(f"Unsupported kind {opts.kind!r}")
    pn, pv = _g._validate_pde(opts.pde, opts.param)
    dt, nc = _g._pde_dtype(pn), opts.n_coarse
    cp, star_s, hc = _g._coarse_polygon_mesh(domain, panels_per_shortest_side)
    cr = 2.0 * hc
    if (
        opts.basis == "power_band" and opts.outer_shells == 0
        and not use_compressed_coarse
    ):
        return _solve_direct_power_band(
            domain, boundary_data, opts, cp, star_s, hc, cr,
            gmres_tol=gmres_tol, precondition=precondition,
            matrix_free=matrix_free,
            panels_per_shortest_side=panels_per_shortest_side,
        )
    if matrix_free:
        raise ValueError(
            "matrix_free=True requires direct power-band mode "
            "(basis='power_band', outer_shells=0, use_compressed_coarse=False)."
        )
    if opts.basis not in ("power_band", "dyadic_rcip"):
        raise ValueError(
            f"basis must be 'power_band' or 'dyadic_rcip', got {opts.basis!r}"
        )
    blocks, memo, nv = [], {}, domain.num_vertices
    for c in range(nv):
        om, hcr = float(domain.opening_angles[c]), float(cr[c])
        rk = 0.0 if pn == "laplace" else round(hcr, 11)
        if domain.curvatures[c] == 0.0 and domain.curvatures[(c - 1) % nv] == 0.0:
            km = (opts.basis, round(om, 11), opts.outer_shells, rk)
            if km not in memo:
                memo[km] = (
                    _op.build_power_band_corner_operator(om, opts, corner_radius=hcr)
                    if opts.basis == "power_band"
                    else _op.build_dyadic_rcip_corner_operator(
                        om, kind=kind, n_coarse=nc, pde=pn, param=pv,
                        corner_radius=hcr,
                    )
                )
            blocks.append(memo[km])
        elif opts.basis == "power_band":
            blocks.append(
                _build_curved_corner_operator_hybrid(domain, c, float(hc[c]), opts),
            )
        else:
            mc = max(opts.outer_shells, 24)
            br = _op.build_dyadic_rcip_corner_operator(om, kind=kind, n_coarse=nc)
            rc, lvls = _advance_curved_shells_ccw(
                domain, c, float(hc[c]), br.compressed_inverse, mc, nc, kind, pn, pv,
            )
            blocks.append(_op.CornerBlock(
                om, kind, "dyadic_rcip", nc, "ccw", 1.0,
                None, rc, None, None, None, mc, None, lvls,
            ))
    star_set = {idx for s in star_s for idx in range(s, s + 4)}
    pa, wa = _g._panel_points(domain, cp, nc)
    k_out = _g._bie_kernel_matrix(pa, pa, kind, pde=pn, param=pv) * wa[None, :]
    ssl = [slice(s * nc, (s + 4) * nc) for s in star_s]
    for sl in ssl:
        k_out[sl, sl] = 0.0
    if kind == "neumann" and pn == "laplace":
        k_out = k_out + wa[None, :]
    ntot, sgn = len(cp) * nc, (-1.0 if kind == "dirichlet" else 1.0)
    rhs = 2.0 * sgn * np.asarray(boundary_data(pa), dt)

    def _app_r(v):
        o = v.copy()
        for sl, blk in zip(ssl, blocks, strict=True):
            o[sl] = blk.compressed_inverse @ v[sl]
        return o

    def _dense():
        rm = np.eye(ntot, dtype=dt)
        for sl, blk in zip(ssl, blocks, strict=True):
            rm[sl, sl] = blk.compressed_inverse
        return np.eye(ntot, dtype=dt) + k_out @ rm

    ys, its, how, res = _solve_gmres_or_lu(
        lambda v: v + k_out @ _app_r(v), _dense, rhs, gmres_tol,
    )
    sol_p, srhs = [], []
    for c, (sl, blk) in enumerate(zip(ssl, blocks, strict=True)):
        yc = ys[sl].copy()
        srhs.append(yc)
        exp = blk.expand(
            yc, corner_radius=float(cr[c]), project_rings=False,
            deep_levels=deep_rcip_levels,
        )
        sol_p.extend((_g._BoundaryPanel(c, br, r0, r1), v) for br, r0, r1, v in exp)
    sol_p.extend(
        (p, ys[i * nc : (i + 1) * nc].copy())
        for i, p in enumerate(cp) if i not in star_set
    )
    mode = (
        "dyadic_rcip" if opts.basis != "power_band" else (
            "hybrid_power_band_rcip" if opts.outer_shells > 0
            else "compressed_power_band"
        )
    )
    return (
        _ev.CornerBVPSolution(
            domain, kind, sol_p, cr, opts, boundary_data,
            corner_blocks=blocks, coarse_star_rhs=srhs,
        ),
        {
            "basis": opts.basis, "pde": pn, "param": pv, "mode": mode,
            "unknowns": ntot, "gmres_iters": its if how == "gmres" else 0,
            "solver": how, "residual": res, "outer_shells": opts.outer_shells,
        },
    )

def _solve_direct_power_band(
    dom, bdata, opts, c_panels, star_s, hc, cr, *, gmres_tol=1e-15,
    precondition: bool = False, matrix_free: bool = False,
    panels_per_shortest_side: int = 4,
):
    del hc
    kind, (pn, pv) = opts.kind.lower(), _g._validate_pde(opts.pde, opts.param)
    dt, nc = _g._pde_dtype(pn), opts.n_coarse
    if matrix_free:
        linop, precond, meta = _pc.build_corner_bie_linear_operator(
            dom, options=opts,
            panels_per_shortest_side=panels_per_shortest_side,
            right_preconditioned=precondition,
        )
        pb, bpts, slb, slm = meta["pb"], meta["bpts"], meta["slb"], meta["slm"]
        mp, xm, sw, scx = meta["mp"], meta["xm"], meta["sw"], meta["scx"]
        nbr, npb, ntot = len(bpts), pb.num_nodes, meta["n_total"]
        sgn = -1.0 if kind == "dirichlet" else 1.0
        rhs = np.zeros(ntot, dt)
        if xm is not None:
            rhs[slm] = 2.0 * sgn * np.asarray(bdata(xm), dt) * sw
        for i in range(nbr):
            rhs[slb[i]] = 2.0 * sgn * np.asarray(bdata(bpts[i]), dt) * scx
        z, its, res = _ev._mgs_gmres(linop.matvec, rhs, tol=gmres_tol)
        if res > max(1e-11, 100.0 * gmres_tol):
            raise RuntimeError(
                f"Matrix-free GMRES failed to converge (residual={res:.3e})"
            )
        ys = precond.apply(z) if precondition else z
        how = "gmres"
        sol_p = [
            it for i in range(nbr) for it in _ev._expand_pb_branch_panels(
                i // 2, i % 2, float(cr[i // 2]), pb, ys[slb[i]],
            )
        ]
        if xm is not None:
            ym = ys[slm] / sw
            sol_p.extend((p, ym[i * nc : (i + 1) * nc]) for i, p in enumerate(mp))
        return (
            _ev.CornerBVPSolution(dom, kind, sol_p, cr, opts, bdata),
            {
                "basis": "power_band", "pde": pn, "param": pv,
                "mode": "direct_power_band", "unknowns": ntot,
                "nodes_per_side": npb, "gmres_iters": its, "solver": how,
                "residual": res, "lebesgue_norm": pb.lebesgue_norm,
                "outer_shells": 0, "preconditioned": precondition,
                "matrix_free": True,
            },
        )
    pb = _bs.build_power_band_basis(
        band=opts.band, tol=opts.power_tol, kind=kind, n_coarse=nc,
        include_constant=opts.include_constant,
    )
    npb, sset = pb.num_nodes, {idx for s in star_s for idx in range(s, s + 4)}
    mp = [p for i, p in enumerate(c_panels) if i not in sset]
    nm, nbr = len(mp) * nc, 2 * dom.num_vertices
    ntot = nbr * npb + nm
    bpts = [
        _g.BoundaryPoints2D(dom, c, br, float(cr[c]) * pb.nodes)
        for c in range(dom.num_vertices) for br in (0, 1)
    ]
    slb = [slice(i * npb, (i + 1) * npb) for i in range(nbr)]
    slm = slice(nbr * npb, ntot)
    scx, sgn = pb.nodes**pb.weight_exponent, (-1.0 if kind == "dirichlet" else 1.0)
    a_sys, rhs = np.zeros((ntot, ntot), dt), np.zeros(ntot, dt)
    ones, is_d = np.zeros(ntot, float), (kind == "dirichlet")
    xm, sw, _ = _assemble_pb_system_blocks(
        dom, [pb] * nbr, bpts, slb, [is_d] * nbr, cr, mp, slm, nc,
        np.full(nm, is_d, bool), a_sys,
        lambda x, y, _xd, _yd: _g._bie_kernel_matrix(x, y, kind, pde=pn, param=pv),
        pde=pn, near_gauss_fine=False, use_straight_memo=True,
    )
    if nm > 0:
        rhs[slm], ones[slm] = 2.0 * sgn * np.asarray(bdata(xm), dt) * sw, sw
    for i in range(nbr):
        rhs[slb[i]] = 2.0 * sgn * np.asarray(bdata(bpts[i]), dt) * scx
        ones[slb[i]] = float(cr[i // 2]) * np.sum(pb.far_matrix, axis=0)
    if kind == "neumann" and pn == "laplace":
        a_sys += np.concatenate([np.tile(scx, nbr), sw])[:, None] * ones[None, :]
    a_sys[np.diag_indices(ntot)] += 1.0
    if precondition:
        c_sls = [slice(2 * c * npb, 2 * (c + 1) * npb) for c in range(nbr // 2)]
        c_lus = [lu_factor(a_sys[sl, sl]) for sl in c_sls]

        def _apply_minv(v: np.ndarray) -> np.ndarray:
            o = v.copy()
            for sl, lu_c in zip(c_sls, c_lus, strict=True):
                o[sl] = lu_solve(lu_c, v[sl])
            return o

        z, its, how, res = _solve_gmres_or_lu(
            lambda v: a_sys @ _apply_minv(v), lambda: a_sys, rhs, gmres_tol,
        )
        if how == "gmres":
            ys = _apply_minv(z)
        else:
            ys = z
            den = max(float(np.linalg.norm(rhs)), 1e-300)
            res = float(np.linalg.norm(a_sys @ ys - rhs) / den)
    else:
        ys, its, how, res = _solve_gmres_or_lu(
            lambda v: a_sys @ v, lambda: a_sys, rhs, gmres_tol,
        )
    sol_p = [
        it for i in range(nbr) for it in _ev._expand_pb_branch_panels(
            i // 2, i % 2, float(cr[i // 2]), pb, ys[slb[i]],
        )
    ]
    if nm > 0:
        ym = ys[slm] / sw
        sol_p.extend((p, ym[i * nc : (i + 1) * nc]) for i, p in enumerate(mp))
    return (
        _ev.CornerBVPSolution(dom, kind, sol_p, cr, opts, bdata),
        {
            "basis": "power_band", "pde": pn, "param": pv,
            "mode": "direct_power_band", "unknowns": ntot, "nodes_per_side": npb,
            "gmres_iters": its if how == "gmres" else 0, "solver": how,
            "residual": res, "lebesgue_norm": pb.lebesgue_norm, "outer_shells": 0,
            "preconditioned": precondition, "matrix_free": False,
        },
    )
