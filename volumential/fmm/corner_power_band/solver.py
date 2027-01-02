# SPDX-License-Identifier: MIT
"""Dirichlet and Neumann 2D polygon Laplace/Yukawa/Helmholtz power-band solvers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from . import _precond as _pc, eval as _ev, geometry as _g, operator as _op


_advance_curved_shells_ccw = _op._advance_curved_shells_ccw
_build_curved_corner_operator_hybrid = _op._build_curved_corner_operator_hybrid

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
    if opts.basis not in ("power_band", "dyadic_rcip"):
        raise ValueError(
            f"basis must be 'power_band' or 'dyadic_rcip', got {opts.basis!r}",
        )
    blocks, _ = _op._build_compressed_corner_blocks(
        domain, opts, hc, cr, pn, pv, dt,
    )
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
    kind, (pn, pv) = opts.kind.lower(), _g._validate_pde(opts.pde, opts.param)
    dt, nc = _g._pde_dtype(pn), opts.n_coarse
    sgn = -1.0 if kind == "dirichlet" else 1.0
    if matrix_free:
        linop, precond, meta = _pc.build_corner_bie_linear_operator(
            dom, options=opts,
            panels_per_shortest_side=panels_per_shortest_side,
            right_preconditioned=precondition,
        )
        xm, sw = meta["xm"], meta["sw"]
    else:
        meta = _pc._direct_pb_setup(
            dom, opts, panels_per_shortest_side, cp=c_panels, star_s=star_s,
            hc=hc, cr=cr,
        )
    pb, bpts, slb, slm = meta["pb"], meta["bpts"], meta["slb"], meta["slm"]
    mp, scx, ntot = meta["mp"], meta["scx"], meta["n_total"]
    nm, nbr, npb = meta["nm"], meta["nbr"], pb.num_nodes
    rhs = np.zeros(ntot, dt)
    if matrix_free:
        if xm is not None:
            rhs[slm] = 2.0 * sgn * np.asarray(bdata(xm), dt) * sw
        for i in range(nbr):
            rhs[slb[i]] = 2.0 * sgn * np.asarray(bdata(bpts[i]), dt) * scx
        z, its, res = _ev._mgs_gmres(linop.matvec, rhs, tol=gmres_tol)
        ys, how = (precond.apply(z) if precondition else z), "gmres"
    else:
        a_sys, ones, is_d = (
            np.zeros((ntot, ntot), dt), np.zeros(ntot, float), kind == "dirichlet",
        )
        xm, sw, _ = _assemble_pb_system_blocks(
            dom, [pb] * nbr, bpts, slb, [is_d] * nbr, cr, mp, slm, nc,
            np.full(nm, is_d, bool), a_sys,
            lambda x, y, _xd, _yd: _g._bie_kernel_matrix(
                x, y, kind, pde=pn, param=pv,
            ),
            pde=pn, near_gauss_fine=False, use_straight_memo=True,
        )
        if nm > 0:
            rhs[slm], ones[slm] = 2.0 * sgn * np.asarray(bdata(xm), dt) * sw, sw
        for i in range(nbr):
            rhs[slb[i]] = 2.0 * sgn * np.asarray(bdata(bpts[i]), dt) * scx
            ones[slb[i]] = float(cr[i // 2]) * np.sum(pb.far_matrix, axis=0)
        if kind == "neumann" and pn == "laplace":
            a_sys += np.concatenate([np.tile(scx, nbr), sw])[:, None] * ones[None]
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
            ys = _apply_minv(z) if how == "gmres" else z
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
            "preconditioned": precondition, "matrix_free": matrix_free,
        },
    )
