# SPDX-License-Identifier: MIT
"""2D corner recursive RCIP, Redheffer doubling, and close-to-corner evaluation."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from . import primitives as _pr, redheffer as _rh


@dataclass(frozen=True)
class CornerArm2D:
    """Smooth parametric boundary arm emanating from a 2D corner on ``[0, 1]``."""

    eval_fn: Callable[
        [np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    ]

@dataclass(frozen=True)
class CornerCluster2D:
    """Two parametric boundary arms meeting at a 2D corner vertex."""

    vertex: np.ndarray
    arm_left: CornerArm2D
    arm_right: CornerArm2D

@dataclass(frozen=True)
class PolygonCurve2D:
    """Closed piecewise-smooth 2D boundary partitioned into corner clusters."""

    name: str
    corners: tuple[CornerCluster2D, ...]
    interior_target: np.ndarray
    near_corner_target: np.ndarray
    exterior_source: np.ndarray

@dataclass(frozen=True)
class RecursiveRCIP2DResult:
    """Result summary for a 2D recursive RCIP + Redheffer doubling solve."""

    geometry: str
    pde: str
    param: float
    order: int
    n_sub: int
    n_coarse: int
    n_fine: int
    compression_ratio: float
    n_doubled_levels: int
    gmres_iters: int
    setup_time_s: float
    solve_time_s: float
    err_interior: float
    err_near_corner: float
    near_corner_distance: float
    tilde_coarse: np.ndarray

def _make_straight_arm(start, end, outward_normal) -> CornerArm2D:
    v0 = np.asarray(start, dtype=float)
    dv = np.asarray(end, dtype=float) - v0
    length = float(np.linalg.norm(dv))
    nrm = np.asarray(outward_normal, dtype=float)
    nrm = nrm / float(np.linalg.norm(nrm))

    def _eval(s):
        pos = v0[None, :] + s[:, None] * dv[None, :]
        return (
            pos, np.broadcast_to(nrm[None, :], pos.shape).copy(),
            np.full(len(s), length), np.zeros(len(s)),
        )

    return CornerArm2D(_eval)  # type: ignore[arg-type]

def _make_arc_arm(center, radius: float, t0: float, t1: float, nsgn: float):
    ctr, dth = np.asarray(center, dtype=float), t1 - t0
    sp_v, cv_v = radius * abs(dth), nsgn / radius

    def _eval(s):
        th = t0 + s * dth
        ct, st = np.cos(th), np.sin(th)
        return (
            np.stack([ctr[0] + radius * ct, ctr[1] + radius * st], axis=-1),
            np.stack([nsgn * ct, nsgn * st], axis=-1),
            np.full(len(s), sp_v), np.full(len(s), cv_v),
        )

    return CornerArm2D(_eval)  # type: ignore[arg-type]

def _polygon_from_ccw_vertices(name: str, vertices, int_t, near_t, ext_s):
    verts = [np.array(v, dtype=float) for v in vertices]
    nv, corners = len(verts), []
    for i in range(nv):
        vp, vc, vn = verts[(i - 1) % nv], verts[i], verts[(i + 1) % nv]
        tp, tn = vc - vp, vn - vc
        corners.append(CornerCluster2D(
            vc,
            _make_straight_arm(vc, 0.5 * (vp + vc), np.array([tp[1], -tp[0]])),
            _make_straight_arm(vc, 0.5 * (vc + vn), np.array([tn[1], -tn[0]])),
        ))
    return PolygonCurve2D(
        name, tuple(corners), np.array(int_t, float),
        np.array(near_t, float), np.array(ext_s, float),
    )

def make_2d_lshape() -> PolygonCurve2D:
    """Construct the 2D L-shaped domain with a 270-degree re-entrant corner."""
    return _polygon_from_ccw_vertices(
        "2d_lshape_270deg",
        [(0, 0), (1, 0), (1, 1), (-1, 1), (-1, -1), (0, -1)],
        (-0.35, 0.40), (-1e-6, 1e-6), (0.45, -0.55),
    )

def make_2d_sharp_wedge(angle_deg: float = 20.0) -> PolygonCurve2D:
    """Construct a closed 2D isosceles wedge with a sharp apex at the origin."""
    h = math.radians(0.5 * angle_deg)
    ch, sh = math.cos(h), math.sin(h)
    return _polygon_from_ccw_vertices(
        f"2d_sharp_wedge_{round(angle_deg)}deg",
        [(0.0, 0.0), (ch, -sh), (ch, sh)],
        (0.55, 0.02), (1e-6, 0.0), (-0.35, 0.45),
    )

def make_2d_curved_corner() -> PolygonCurve2D:
    """Construct a closed 2D asymmetric curved lens with two curved corners."""
    a, ht, hb = 0.5, 0.30, 0.18
    rt, rb = (a * a + ht * ht) / (2.0 * ht), (a * a + hb * hb) / (2.0 * hb)
    yct, ycb = ht - rt, rb - hb
    ttr, tbr = math.atan2(-yct, a), math.atan2(-ycb, a)
    ct, cb = np.array([0.0, yct]), np.array([0.0, ycb])
    cr = CornerCluster2D(
        np.array([a, 0.0]), _make_arc_arm(cb, rb, tbr, -0.5 * math.pi, 1.0),
        _make_arc_arm(ct, rt, ttr, 0.5 * math.pi, 1.0),
    )
    cl = CornerCluster2D(
        np.array([-a, 0.0]),
        _make_arc_arm(ct, rt, math.pi - ttr, 0.5 * math.pi, 1.0),
        _make_arc_arm(cb, rb, -math.pi - tbr, -0.5 * math.pi, 1.0),
    )
    return PolygonCurve2D(
        "2d_curved_asymmetric_lens", (cr, cl),
        np.array([0.05, 0.04]), np.array([a - 1e-6, 0.0]), np.array([0.75, 0.65]),
    )

def _eval_corner_shell_2d(corner, s_a: float, s_b: float, order: int):
    sp, ws = _pr.gl_panel(order, s_a, s_b)
    pl, nl, spl, cl = corner.arm_left.eval_fn(sp)
    pr, nr, spr, cr = corner.arm_right.eval_fn(sp)
    return (
        np.vstack([pl, pr]), np.vstack([nl, nr]),
        np.concatenate([ws * spl, ws * spr]), np.concatenate([cl, cr]),
    )

def _eval_2d_self_shell_mat(corner, sa: float, sb: float, order: int, pde, param):
    pos, nrm, wts, curv = _eval_corner_shell_2d(corner, sa, sb, order)
    dm = _pr.dlp_kernel_2d(pos, pos, nrm, pde, param, curvature_diag=curv)
    dm = dm * wts[None, :]
    if pde == "laplace" or float(np.max(np.abs(curv))) < 1e-13:
        return dm
    sn, n_sp = _pr.gl_panel(order, sa, sb)[0], max(24, order + 8)
    for ai, arm in enumerate((corner.arm_left, corner.arm_right)):
        sl, pt = slice(ai * order, (ai + 1) * order), arm.eval_fn(sn)[0]
        blk = np.zeros((order, order), dtype=dm.dtype)
        for i, si in enumerate(sn):
            sl1, wl1 = _pr.gl_panel(n_sp, sa, float(si))
            sl2, wl2 = _pr.gl_panel(n_sp, float(si), sb)
            sq, wq = np.concatenate([sl1, sl2]), np.concatenate([wl1, wl2])
            pq, nq, spq, _ = arm.eval_fn(sq)
            kv = _pr.dlp_kernel_2d(pt[i : i + 1], pq, nq, pde, param)[0] * spq * wq
            blk[i] = kv @ _pr.barycentric_lagrange_matrix(sn, sq)
        dm[sl, sl] = blk
    return dm

@dataclass(frozen=True)
class _Corner2DCompression:
    r_cb: np.ndarray
    m_base: np.ndarray
    r_base: np.ndarray
    outer_steps: list[tuple[np.ndarray, np.ndarray, float, float]]
    q_pows: list[_rh.RedhefferScattering]
    a_lap: np.ndarray | None
    n_deep: int
    n_outer: int
    pb_block: Any | None = None
    pb_tip_radius: float = 0.0

def _corner_2d_opening_and_ratio(corner):
    sp = np.array([0.0, 1e-7], dtype=float)
    pl, _, spl, _ = corner.arm_left.eval_fn(sp)
    pr, _, spr, _ = corner.arm_right.eval_fn(sp)
    tl, tr = pl[1] - pl[0], pr[1] - pr[0]
    om = (
        math.atan2(float(tl[1]), float(tl[0]))
        - math.atan2(float(tr[1]), float(tr[0]))
    ) % (2.0 * math.pi)
    if om <= 0.0 or om >= 2.0 * math.pi:
        raise ValueError(f"Degenerate 2D corner opening angle {om}")
    return float(om), float(spl[0]) / max(float(spr[0]), 1e-300)

def _swap_lr_perm_2d(order: int) -> np.ndarray:
    return np.concatenate([
        np.arange(order, 2 * order), np.arange(0, order),
        np.arange(3 * order, 4 * order), np.arange(2 * order, 3 * order),
    ])

def _expand_power_band_vec(pb_block, vec, corner_radius: float):
    if not np.iscomplexobj(vec):
        return list(pb_block.expand(vec, corner_radius=corner_radius))
    return [
        (b0, a0, c0, v0 + 1j * v1)
        for (b0, a0, c0, v0), (_, _, _, v1) in zip(
            pb_block.expand(vec.real, corner_radius=corner_radius),
            pb_block.expand(vec.imag, corner_radius=corner_radius),
            strict=True,
        )
    ]

def _advance_2d_outer_shells(
    corner, r_cb, rad_start: float, n_steps: int,
    order: int, pde: str, param: float, p2, pw2,
):
    dtype, n_sh, steps, rad = r_cb.dtype, 2 * order, [], rad_start
    for _ in range(n_steps):
        pc, nc, wc, _ = _eval_corner_shell_2d(corner, 0.0, rad, order)
        pb, nb, wb, _ = _eval_corner_shell_2d(corner, rad, 2 * rad, order)
        po, no, wo, _ = _eval_corner_shell_2d(corner, 2 * rad, 4 * rad, order)
        pcb = np.vstack([pc, pb])
        ncb, wcb = np.vstack([nc, nb]), np.concatenate([wc, wb])
        k_co = -2.0 * (_pr.dlp_kernel_2d(pcb, po, no, pde, param) * wo[None, :])
        k_oc = -2.0 * (_pr.dlp_kernel_2d(po, pcb, ncb, pde, param) * wcb[None, :])
        doo = _eval_2d_self_shell_mat(corner, 2 * rad, 4 * rad, order, pde, param)
        r_cb, x2 = _rh.schur_rcip_step(
            r_cb, k_co, k_oc, np.eye(n_sh, dtype=dtype) - 2.0 * doo, p2, pw2,
        )
        steps.append((x2, k_co, 2.0 * rad, 4.0 * rad))
        rad *= 2.0
    return r_cb, steps

def _build_2d_base_operator(corner, rad: float, order: int, pde, param, dtype):
    n_sh = 2 * order
    pc, nc, wc, _ = _eval_corner_shell_2d(corner, 0.0, rad, order)
    pb, nb, wb, _ = _eval_corner_shell_2d(corner, rad, 2 * rad, order)
    dcc = _eval_2d_self_shell_mat(corner, 0.0, rad, order, pde, param)
    dbb = _eval_2d_self_shell_mat(corner, rad, 2 * rad, order, pde, param)
    dcb = _pr.dlp_kernel_2d(pc, pb, nb, pde, param) * wb[None, :]
    dbc = _pr.dlp_kernel_2d(pb, pc, nc, pde, param) * wc[None, :]
    mb = (np.eye(2 * n_sh) - 2.0 * np.block([[dcc, dcb], [dbc, dbb]])).astype(dtype)
    return (
        mb, np.linalg.inv(mb),
        np.vstack([pc, pb]), np.vstack([nc, nb]), np.concatenate([wc, wb]),
    )

def _compress_single_corner_2d_fast(
    corner, order: int, n_sub: int, pde: str, param: float,
    use_doubling: bool = True, *, basis: str = "dyadic_rcip",
    power_band=(0.5, 50.0), power_tol: float = 1e-15,
    outer_shells: int | None = None,
) -> _Corner2DCompression:
    if n_sub < 2:
        raise ValueError("n_sub must be >= 2 for buffered-shell RCIP")
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}"
        )
    dtype, n_sh = _pr._pde_dtype(pde), 2 * order
    p2, pw2 = _pr._build_2side_step_ops(order)
    is_str = float(np.max(np.abs(_eval_corner_shell_2d(corner, 0, 0.5, order)[3])))
    is_str = is_str < 1e-13
    nonlap = max(2, min(n_sub - 1, math.ceil(-math.log2(4e-7 / max(param, 1e-12)))))
    if basis == "power_band":
        om, rat = _corner_2d_opening_and_ratio(corner)
        pb_blk = _pr._pb_corner_op(om, order, power_band, power_tol, 0, rat)
        perm = _swap_lr_perm_2d(order)
        r_pb = pb_blk.compressed_inverse[np.ix_(perm, perm)].astype(dtype)
        m_out = (
            max(0, int(outer_shells)) if outer_shells is not None
            else (2 if (is_str and pde == "laplace")
                  else (nonlap if is_str else min(n_sub - 1, 22)))
        )
        tip_r = 2.0 ** (-m_out)
        r_cb, osteps = _advance_2d_outer_shells(
            corner, r_pb.copy(), 0.5 * tip_r, m_out, order, pde, param, p2, pw2,
        )
        return _Corner2DCompression(
            r_cb, np.eye(2 * n_sh, dtype=dtype), r_pb, osteps, [], None,
            0, m_out, pb_blk, tip_r,
        )
    n_out = (0 if pde == "laplace" else nonlap) if (use_doubling and is_str) else (
        n_sub - 1
    )
    n_deep, h0 = (n_sub - 1) - n_out, 2.0 ** (-n_sub)
    q_pows, a_lap = [], None
    if n_deep > 0:
        mb, rb, pcb, ncb, wcb = _build_2d_base_operator(
            corner, 0.25, order, "laplace", 0.0, dtype,
        )
        po, no, wo, _ = _eval_corner_shell_2d(corner, 0.5, 1.0, order)
        a_lap = (-2.0 * _pr.dlp_kernel_2d(pcb, po, no) * wo[None, :]).astype(dtype)
        b_lap = (-2.0 * _pr.dlp_kernel_2d(po, pcb, ncb) * wcb[None, :]).astype(dtype)
        doo = _eval_2d_self_shell_mat(corner, 0.5, 1.0, order, "laplace", 0.0)
        step = _rh.build_rcip_redheffer_step(
            a_lap, b_lap, (np.eye(n_sh) - 2.0 * doo).astype(dtype), p2, pw2,
        )
        q_pows, q_acc, _ = _rh.redheffer_power_table(step, n_deep)
        r_cb, rad = _rh.redheffer_apply(q_acc, rb), h0 * (2.0**n_deep)
    else:
        mb, rb = _build_2d_base_operator(corner, h0, order, pde, param, dtype)[:2]
        r_cb, rad = rb.copy(), h0
    r_cb, osteps = _advance_2d_outer_shells(
        corner, r_cb, rad, n_out, order, pde, param, p2, pw2,
    )
    return _Corner2DCompression(r_cb, mb, rb, osteps, q_pows, a_lap, n_deep, n_out)

def _eval_2d_shell_close(
    corner, sa: float, sb: float, sig_sh, order: int, targets, pde, param,
):
    u_out = np.zeros(len(targets), dtype=_pr._pde_dtype(pde))
    p_ord = len(sig_sh) // 2
    sn, ws = _pr.gl_panel(p_ord, sa, sb)
    du, scand = sb - sa, np.concatenate([[sa], sn, [sb]])
    for ai, arm in enumerate((corner.arm_left, corner.arm_right)):
        s_arm = sig_sh[ai * p_ord : (ai + 1) * p_ord]
        ps, ns, sps, _ = arm.eval_fn(sn)
        pend = arm.eval_fn(np.array([sa, sb]))[0]
        plen, midp = float(np.sum(ws * sps)), 0.5 * (pend[0] + pend[1])
        pcand = arm.eval_fn(scand)[0]
        for it, xt in enumerate(targets):
            if float(np.linalg.norm(xt - midp)) - 0.5 * plen > 1.5 * plen:
                kv = _pr.dlp_kernel_2d(xt[None, :], ps, ns, pde, param)[0]
                u_out[it] += np.sum(kv * sps * ws * s_arm)
                continue
            s0 = float(
                scand[int(np.argmin(np.linalg.norm(pcand - xt[None, :], axis=-1)))],
            )
            s_cl = _pr._newton_closest_1d(
                lambda s, _a=arm: _a.eval_fn(np.array([s]))[0][0], s0, sa, sb, xt,
            )
            pcl, _, spcl, _ = arm.eval_fn(np.array([s_cl]))
            d_ph = float(np.linalg.norm(xt - pcl[0]))
            delta = max(d_ph / max(float(spcl[0]), 1e-12), 1e-14 * du)
            sq, wq = _pr.sinh_quad_1d(
                sa, sb, s_cl, delta, 48 if d_ph < 0.15 * plen else 32,
            )
            pq, nqv, spq, _ = arm.eval_fn(sq)
            kv = _pr.dlp_kernel_2d(xt[None, :], pq, nqv, pde, param)[0]
            u_out[it] += np.sum(
                kv * spq * wq * (_pr.barycentric_lagrange_matrix(sn, sq) @ s_arm),
            )
    return u_out

def evaluate_2d_close_potential(
    curve: PolygonCurve2D,
    shell_densities: Sequence[Sequence[tuple[float, float, np.ndarray]]],
    order: int, targets: np.ndarray, pde: str = "laplace", param: float = 0.0,
) -> np.ndarray:
    """Evaluate a 2D double-layer potential at arbitrary close-to-corner targets."""
    pts = np.atleast_2d(np.asarray(targets, dtype=float))
    u_out = np.zeros(len(pts), dtype=_pr._pde_dtype(pde))
    for cor, shells in zip(curve.corners, shell_densities, strict=True):
        for sa, sb, sig in shells:
            u_out += _eval_2d_shell_close(cor, sa, sb, sig, order, pts, pde, param)
    return u_out

def solve_2d_corner_recursive_rcip(
    curve: PolygonCurve2D, pde: str = "laplace", param: float = 0.0,
    order: int = 16, n_sub: int = 64, use_doubling: bool = True,
    near_corner_target: np.ndarray | None = None, rtol: float = 1e-13, *,
    basis: str = "dyadic_rcip", power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-15, outer_shells: int | None = None,
) -> RecursiveRCIP2DResult:
    """Solve a 2D Dirichlet BIE via Redheffer-doubled or power-band RCIP."""
    dtype, n_cor, n_sh = _pr._pde_dtype(pde), len(curve.corners), 2 * order
    ncp = 2 * n_sh
    n_coarse, n_fine = n_cor * ncp, n_cor * (n_sub + 1) * n_sh
    p2, _ = _pr._build_2side_step_ops(order)
    t0 = time.perf_counter()
    comps, cpos, cnrm, cwts = [], [], [], []
    for cor in curve.corners:
        comps.append(_compress_single_corner_2d_fast(
            cor, order, n_sub, pde, param, use_doubling=use_doubling,
            basis=basis, power_band=power_band, power_tol=power_tol,
            outer_shells=outer_shells,
        ))
        pc, nc, wc, _ = _eval_corner_shell_2d(cor, 0.0, 0.5, order)
        pb, nb, wb, _ = _eval_corner_shell_2d(cor, 0.5, 1.0, order)
        cpos.append(np.vstack([pc, pb]))
        cnrm.append(np.vstack([nc, nb]))
        cwts.append(np.concatenate([wc, wb]))
    k_circ = np.zeros((n_coarse, n_coarse), dtype=dtype)
    for i in range(n_cor):
        si = slice(i * ncp, (i + 1) * ncp)
        for j in range(n_cor):
            if i != j:
                sj = slice(j * ncp, (j + 1) * ncp)
                k_circ[si, sj] = -2.0 * (
                    _pr.dlp_kernel_2d(cpos[i], cpos[j], cnrm[j], pde, param)
                    * cwts[j][None, :]
                )
    a_comp = np.eye(n_coarse, dtype=dtype)
    for j in range(n_cor):
        sj = slice(j * ncp, (j + 1) * ncp)
        a_comp[:, sj] += k_circ[:, sj] @ comps[j].r_cb
    setup_t = time.perf_counter() - t0
    rhs = -2.0 * _pr.free_space_green_2d(
        np.vstack(cpos), curve.exterior_source, pde=pde, param=param,
    )
    t1 = time.perf_counter()
    tilde_c, n_it = _pr._run_gmres_rhs(
        a_comp, rhs, rtol, 100, f"2D recursive RCIP ({curve.name})",
    )
    solve_t = time.perf_counter() - t1
    xn = (
        curve.near_corner_target if near_corner_target is None
        else np.asarray(near_corner_target, dtype=float)
    )
    tgts = np.vstack([curve.interior_target, xn])
    ndist = float(min(np.linalg.norm(xn - c.vertex) for c in curve.corners))
    max_unw = min(
        n_sub - 1,
        max(36, math.ceil(-math.log2(max(ndist * 1e-4, 2.0 ** (-n_sub))))),
    )
    all_sh: list[list[tuple[float, float, np.ndarray]]] = []
    for ic, comp in enumerate(comps):
        tc = tilde_c[ic * ncp : (ic + 1) * ncp].copy()
        shs: list[tuple[float, float, np.ndarray]] = []
        for x2, kco, sa, sb in reversed(comp.outer_steps):
            so = x2 @ tc
            shs.append((sa, sb, so))
            tc = p2 @ tc[:n_sh] - kco @ so
        if comp.pb_block is not None:
            exp_pb = _expand_power_band_vec(
                comp.pb_block, tc[_swap_lr_perm_2d(order)], comp.pb_tip_radius,
            )
            for k in range(0, len(exp_pb), 2):
                _, s0, s1, vr = exp_pb[k + 1]
                if s1 > 1e-16 * comp.pb_tip_radius:
                    shs.append((s0, s1, np.concatenate([exp_pb[k][3][::-1], vr])))
        elif comp.n_deep > 0:
            assert comp.a_lap is not None
            nu = min(comp.n_deep, max(0, max_unw - comp.n_outer))
            rad = 0.25 * (2.0 ** (-comp.n_outer))
            r_bot = _rh.redheffer_apply_level(
                comp.n_deep - nu, comp.r_base, comp.q_pows,
            )
            r_chain = [r_bot]
            q1 = comp.q_pows[0]
            for _ in range(nu):
                r_chain.append(_rh.redheffer_apply(q1, r_chain[-1]))
            for st in range(nu):
                rm = r_chain[nu - st]
                so = (rm @ tc)[n_sh:]
                shs.append((2.0 * rad, 4.0 * rad, so))
                tc = p2 @ tc[:n_sh] - comp.a_lap @ so
                rad *= 0.5
            sr = r_bot @ tc
            shs.extend([(2 * rad, 4 * rad, sr[n_sh:]), (0.0, 2 * rad, sr[:n_sh])])
        else:
            h0 = 2.0 ** (-n_sub)
            sb_v = np.linalg.solve(comp.m_base, tc)
            shs.extend([(h0, 2.0 * h0, sb_v[n_sh:]), (0.0, h0, sb_v[:n_sh])])
        all_sh.append(shs)
    u_num = evaluate_2d_close_potential(curve, all_sh, order, tgts, pde, param)
    u_ex = _pr.free_space_green_2d(tgts, curve.exterior_source, pde=pde, param=param)
    return RecursiveRCIP2DResult(
        curve.name, pde, float(param), order, n_sub, n_coarse, n_fine,
        float(n_fine) / float(n_coarse), max(c.n_deep for c in comps), n_it,
        setup_t, solve_t,
        float(abs(u_num[0] - u_ex[0]) / abs(u_ex[0])),
        float(abs(u_num[1] - u_ex[1]) / abs(u_ex[1])), ndist, tilde_c,
    )

def benchmark_redheffer_doubling_2d(
    curve: PolygonCurve2D | None = None, order: int = 16, n_sub: int = 64,
) -> dict[str, float]:
    """Compare Redheffer doubling against explicit level-by-level 2D RCIP."""
    cor = (make_2d_lshape() if curve is None else curve).corners[0]
    t0 = time.perf_counter()
    c_exp = _compress_single_corner_2d_fast(
        cor, order, n_sub, "laplace", 0.0, use_doubling=False,
    )
    t_exp = time.perf_counter() - t0
    t1 = time.perf_counter()
    c_dbl = _compress_single_corner_2d_fast(
        cor, order, n_sub, "laplace", 0.0, use_doubling=True,
    )
    t_dbl = time.perf_counter() - t1
    _, n_sq, fp_n = _rh.redheffer_fixed_point(
        c_dbl.q_pows[0], r_base=c_dbl.r_base, tol=1e-14,
    )
    rel = float(np.linalg.norm(c_dbl.r_cb - c_exp.r_cb) / np.linalg.norm(c_exp.r_cb))
    return {
        "order": float(order), "n_sub": float(n_sub), "rel_diff": rel,
        "t_explicit_s": t_exp, "t_doubling_s": t_dbl,
        "speedup": t_exp / max(t_dbl, 1e-12),
        "fixed_point_squarings": float(n_sq), "fixed_point_trans_norm": fp_n,
    }
