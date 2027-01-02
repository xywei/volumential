# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportGeneralTypeIssues=false
"""Loopty closest-point, singular-quadrature, and RRQR block kernels."""

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, Const, Fin, Int, Real, dims, kernel, local_scratch

from volumential.fmm._bbq_aot_helpers._sh_kernels import _INV_4PI, T_RC


MAX_Q: int = 20
MAX_SINH: int = 320

(
    n_pairs, n_panels, n_b, n_tris, n_lp, n_lpar, n_wtri, n_n_gl,
    n_panels_p1, n_tasks, q_mid_dim, m_mid_dim, n_blocks, max_k_dim,
    uv_stride_dim, n_v_p, n_v_b, n_sb_p, n_sb_b,
) = dims(
    "n_pairs n_panels n_b n_tris n_lp n_lpar n_wtri n_n_gl "
    "n_panels_p1 n_tasks q_mid_dim m_mid_dim n_blocks max_k_dim uv_stride_dim "
    "n_v_p n_v_b n_sb_p n_sb_b"
)

_A20 = Arr[Fin[20], Real]
_A20x20 = Arr[Fin[20], Fin[20], Real]
_A20x3 = Arr[Fin[20], Fin[3], Real]
_A320 = Arr[Fin[320], Real]
_PAN3 = Arr[Fin[n_panels], Fin[n_b], Fin[3], Real]
_PM3 = Arr[Fin[n_panels], Fin[m_mid_dim], Fin[3], Real]
_PR = Arr[Fin[n_pairs], Fin[n_b], Real]
_PI32 = Arr[Fin[n_pairs], np.int32]
_TI32 = Arr[Fin[n_tris], np.int32]
_TI64 = Arr[Fin[n_tris], Int]
_GL = Arr[Fin[n_n_gl], Real]
_TK = Arr[Fin[n_tasks], Real]


@kernel(non_polyhedral=True)
def bbq_lagrange_1d_eval_sub(
    q: Int, gl_x: _A20, bary_w: _A20, diff_mat: _A20x20,
    t: Real, need_deriv: Int, l_out: _A20, d_out: _A20,
) -> None:
    """Evaluate 1D barycentric Lagrange basis and cancellation-free deriv."""
    nm, md = 0, abs(t - gl_x[0])
    for j in range(1, q):
        ad = abs(t - gl_x[j])
        if ad < md:
            md, nm = ad, j
    if md < 1e-14:
        for j in range(q):
            l_out[j] = 1.0 if j == nm else 0.0
            if need_deriv != 0:
                d_out[j] = diff_mat[nm, j]
    else:
        dm, su = t - gl_x[nm], 0.0
        ut = local_scratch((20,), Real)
        for j in range(q):
            uj = bary_w[j] if j == nm else bary_w[j] * (dm / (t - gl_x[j]))
            ut[j] = uj
            su = su + uj
        inv_s = 1.0 / su
        for j in range(q):
            l_out[j] = ut[j] * inv_s
        if need_deriv != 0:
            if md < 0.05:
                for j in range(q):
                    da = 0.0
                    for k in range(q):
                        da = da + l_out[k] * diff_mat[k, j]
                    d_out[j] = da
            else:
                rat = 0.0
                for j in range(q):
                    rat = rat - l_out[j] / (t - gl_x[j])
                for j in range(q):
                    d_out[j] = l_out[j] * (-1.0 / (t - gl_x[j]) - rat)


@kernel(non_polyhedral=True)
def bbq_build_sinh_1d_sub(
    t0: Real, delta: Real, n_pts: Int, panel_width: Real,
    gl_n: _GL, gw_n: _GL, t_out: _A320, w_out: _A320, n_out: Arr[Fin[1], Int],
) -> None:
    """Build 1D composite sinh-graded Gauss-Legendre rule on ``[-1, 1]``."""
    s_b = local_scratch((2,), Real)
    for side in range(2):
        v = ((-1.0 if side == 0 else 1.0) - t0) / delta
        av = abs(v)
        if av < 1e-4:
            s_b[side] = v * (1.0 - av * av / 6.0)
        else:
            lv = math.log(av + math.sqrt(av * av + 1.0))
            s_b[side] = -lv if v < 0.0 else lv
    smin, smax = s_b[0], s_b[1]
    cuts = local_scratch((16,), Real)
    nseg = 0
    if smin < -0.25 and smax > 0.25:
        nlo = max(int(math.ceil(-smin / panel_width)), 1)  # noqa: RUF046
        nhi = max(int(math.ceil(smax / panel_width)), 1)  # noqa: RUF046
        if nlo + nhi > 15:
            nlo, nhi = 7, 7
        for k in range(nlo):
            cuts[k] = smin * (1.0 - float(k) / float(nlo))
        for k in range(nhi + 1):
            cuts[nlo + k] = smax * (float(k) / float(nhi))
        nseg = nlo + nhi
    else:
        na = min(max(int(math.ceil((smax - smin) / panel_width)), 1), 15)  # noqa: RUF046
        for k in range(na + 1):
            cuts[k] = smin + (smax - smin) * (float(k) / float(na))
        nseg = na
    pos = 0
    for seg in range(nseg):
        mid = 0.5 * (cuts[seg] + cuts[seg + 1])
        half = 0.5 * (cuts[seg + 1] - cuts[seg])
        for k in range(n_pts):
            if pos >= MAX_SINH:
                break
            s = mid + half * gl_n[k]
            t_out[pos] = min(max(t0 + delta * math.sinh(s), -1.0), 1.0)
            w_out[pos] = half * gw_n[k] * delta * math.cosh(s)
            pos = pos + 1
    n_out[0] = pos


@kernel(non_polyhedral=True)
def bbq_eval_kernel_sub(
    is_complex: Const[bool], dx: Real, dy: Real, dz: Real,
    nx: Real, ny: Real, nz: Real, kernel_code: Int, param: Real,
    beta_dl: T_RC, gamma_sl: T_RC, has_dl: Int, has_sl: Int,
    out_val: Arr[Fin[1], T_RC],
) -> None:
    """Evaluate Laplace, Yukawa, or Helmholtz SL+DL kernel at one offset."""
    r2 = dx * dx + dy * dy + dz * dz
    if r2 <= 1e-28:
        out_val[0] = 0.0
    else:
        ir, ir2, nd = 1.0 / math.sqrt(r2), 1.0 / r2, dx * nx + dy * ny + dz * nz
        val: T_RC = 0.0
        if is_complex:
            kr = param * (r2 * ir)
            cs, sn, sc = math.cos(kr), math.sin(kr), _INV_4PI * ir
            if has_sl != 0:
                val = val + gamma_sl * complex(sc * cs, sc * sn)
            if has_dl != 0:
                df = sc * nd * ir2
                val = val + beta_dl * complex(
                    df * (cs + kr * sn), df * (sn - kr * cs)
                )
        elif kernel_code == 0:
            if has_sl != 0:
                val = val + gamma_sl * _INV_4PI * ir
            if has_dl != 0:
                val = val + beta_dl * _INV_4PI * nd * ir * ir2
        else:
            kr = param * (r2 * ir)
            em = math.exp(-kr) * _INV_4PI * ir
            if has_sl != 0:
                val = val + gamma_sl * em
            if has_dl != 0:
                val = val + beta_dl * em * (1.0 + kr) * nd * ir2
        out_val[0] = val


eval_kernel_f64_sub = bbq_eval_kernel_sub.specialize(
    T_RC=np.float64, is_complex=False
)
eval_kernel_c128_sub = bbq_eval_kernel_sub.specialize(
    T_RC=np.complex128, is_complex=True
)


@kernel(non_polyhedral=True)
def bbq_panel_line_geom_sub(
    q: Int, jp: Int, is_u: Int, l_1d: _A20, d_1d: _A20,
    panel_nodes: _PAN3, g_l: _A20x3, g_d: _A20x3,
) -> None:
    """Contract 1D Lagrange basis/deriv along one panel axis into line buffers."""
    for b in range(q):
        for c in range(3):
            lv, dv = 0.0, 0.0
            for k in range(q):
                pc = panel_nodes[jp, (k * q + b) if is_u != 0 else (b * q + k), c]
                lv, dv = lv + l_1d[k] * pc, dv + d_1d[k] * pc
            g_l[b, c] = lv
            g_d[b, c] = dv


@kernel(non_polyhedral=True)
def bbq_panel_pt_jac_sub(
    q: Int, is_u: Int, l_1d: _A20, d_1d: _A20, g_l: _A20x3, g_d: _A20x3,
    pt_nrm_jac: Arr[Fin[7], Real],
) -> None:
    """Contract second panel axis into ``[yx, yy, yz, nx, ny, nz, jac]``."""
    d1 = local_scratch((3,), Real)
    d2 = local_scratch((3,), Real)
    for c in range(3):
        yc, a1, a2 = 0.0, 0.0, 0.0
        for b in range(q):
            lb, db = l_1d[b], d_1d[b]
            yc = yc + lb * g_l[b, c]
            a1, a2 = a1 + lb * g_d[b, c], a2 + db * g_l[b, c]
        pt_nrm_jac[c] = yc
        d1[c] = a1
        d2[c] = a2
    sgn = 1.0 if is_u != 0 else -1.0
    cx = sgn * (d1[1] * d2[2] - d1[2] * d2[1])
    cy = sgn * (d1[2] * d2[0] - d1[0] * d2[2])
    cz = sgn * (d1[0] * d2[1] - d1[1] * d2[0])
    jac = math.sqrt(cx * cx + cy * cy + cz * cz)
    ij = (1.0 / jac) if jac > 1e-30 else 0.0
    pt_nrm_jac[3] = cx * ij
    pt_nrm_jac[4] = cy * ij
    pt_nrm_jac[5] = cz * ij
    pt_nrm_jac[6] = jac


@kernel(non_polyhedral=True)
def bbq_eval_patch_pt_deriv_sub(
    q: Int, jp: Int, u: Real, v: Real, gl_x: _A20, bary_w: _A20,
    diff_mat: _A20x20, panel_nodes: _PAN3, out9: Arr[Fin[9], Real],
) -> None:
    """Evaluate patch position and tangents ``[y, du, dv]`` at ``(u, v)``."""
    lu = local_scratch((20,), Real)
    du = local_scratch((20,), Real)
    lv = local_scratch((20,), Real)
    dv = local_scratch((20,), Real)
    g_l = local_scratch((20, 3), Real)
    g_d = local_scratch((20, 3), Real)
    bbq_lagrange_1d_eval_sub(q, gl_x, bary_w, diff_mat, u, 1, lu, du)
    bbq_lagrange_1d_eval_sub(q, gl_x, bary_w, diff_mat, v, 1, lv, dv)
    bbq_panel_line_geom_sub(q, jp, 1, lu, du, panel_nodes, g_l, g_d)
    for c in range(3):
        yc, duc, dvc = 0.0, 0.0, 0.0
        for b in range(q):
            lb, db = lv[b], dv[b]
            yc = yc + lb * g_l[b, c]
            duc, dvc = duc + lb * g_d[b, c], dvc + db * g_l[b, c]
        out9[c] = yc
        out9[3 + c] = duc
        out9[6 + c] = dvc


@kernel(non_polyhedral=True)
def bbq_closest_point_pairs_kernel(
    q: Int, n_iter: Int, gl_x: _A20, bary_w: _A20, diff_mat: _A20x20,
    pair_tgt: _PI32, pair_src: _PI32, panel_nodes: _PAN3,
    u_out: _PR, v_out: _PR, dist_out: _PR, delta_out: _PR,
) -> None:
    """Compute projected Gauss-Newton closest point and metric per pair."""
    for p in Fin[n_pairs]:
        ip, jp = pair_tgt[p], pair_src[p]
        g9 = local_scratch((9,), Real)
        for a in Fin[n_b]:
            xa, ya = panel_nodes[ip, a, 0], panel_nodes[ip, a, 1]
            za = panel_nodes[ip, a, 2]
            best, bd2 = 0, 1e300
            for b in Fin[n_b]:
                dx = xa - panel_nodes[jp, b, 0]
                dy = ya - panel_nodes[jp, b, 1]
                dz = za - panel_nodes[jp, b, 2]
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < bd2:
                    bd2, best = d2, b
            u, v = gl_x[best // q], gl_x[best % q]
            for _it in range(n_iter):
                bbq_eval_patch_pt_deriv_sub(
                    q, jp, u, v, gl_x, bary_w, diff_mat, panel_nodes, g9
                )
                rx, ry, rz = g9[0] - xa, g9[1] - ya, g9[2] - za
                g11 = g9[3] * g9[3] + g9[4] * g9[4] + g9[5] * g9[5]
                g12 = g9[3] * g9[6] + g9[4] * g9[7] + g9[5] * g9[8]
                g22 = g9[6] * g9[6] + g9[7] * g9[7] + g9[8] * g9[8]
                r1 = -(g9[3] * rx + g9[4] * ry + g9[5] * rz)
                r2 = -(g9[6] * rx + g9[7] * ry + g9[8] * rz)
                uf = (u <= -1.0 + 1e-13 and r1 < 0.0) or (
                    u >= 1.0 - 1e-13 and r1 > 0.0
                )
                vf = (v <= -1.0 + 1e-13 and r2 < 0.0) or (
                    v >= 1.0 - 1e-13 and r2 > 0.0
                )
                det, su, sv = g11 * g22 - g12 * g12, 0.0, 0.0
                if uf and vf:
                    su, sv = 0.0, 0.0
                elif uf:
                    sv = (r2 / g22) if g22 > 1e-30 else 0.0
                elif vf:
                    su = (r1 / g11) if g11 > 1e-30 else 0.0
                elif det > 1e-30:
                    su = (g22 * r1 - g12 * r2) / det
                    sv = (-g12 * r1 + g11 * r2) / det
                un, vn = min(max(u + su, -1.0), 1.0), min(max(v + sv, -1.0), 1.0)
                stp = abs(un - u) + abs(vn - v)
                u, v = un, vn
                if stp < 1e-13:
                    break
            bbq_eval_patch_pt_deriv_sub(
                q, jp, u, v, gl_x, bary_w, diff_mat, panel_nodes, g9
            )
            rx, ry, rz = xa - g9[0], ya - g9[1], za - g9[2]
            dist = math.sqrt(rx * rx + ry * ry + rz * rz)
            g11 = g9[3] * g9[3] + g9[4] * g9[4] + g9[5] * g9[5]
            g12 = g9[3] * g9[6] + g9[4] * g9[7] + g9[5] * g9[8]
            g22 = g9[6] * g9[6] + g9[7] * g9[7] + g9[8] * g9[8]
            disc = max((g11 - g22) * (g11 - g22) + 4.0 * g12 * g12, 0.0)
            smax = math.sqrt(max(0.5 * (g11 + g22 + math.sqrt(disc)), 1e-30))
            u_out[p, a] = u
            v_out[p, a] = v
            dist_out[p, a] = dist
            delta_out[p, a] = dist / smax


@kernel(non_polyhedral=True)
def bbq_self_quad_kernel(
    is_complex: Const[bool], build_blocks: Const[bool], q: Int,
    kernel_code: Int, param: Real, beta_dl: T_RC, gamma_sl: T_RC,
    has_dl: Int, has_sl: Int, tri_tgt_node: _TI32, tri_is_u_perp: _TI32,
    tri_n_rad: _TI32, tri_n_psi: _TI32, tri_lp_off: _TI64,
    tri_lpar_off: _TI64, tri_w_off: _TI64,
    all_l_perp: Arr[Fin[n_lp], Real], all_d_perp: Arr[Fin[n_lp], Real],
    all_l_par: Arr[Fin[n_lpar], Real], all_d_par: Arr[Fin[n_lpar], Real],
    all_w_tri: Arr[Fin[n_wtri], Real], panel_nodes: _PAN3,
    density: Arr[Fin[n_v_p], Fin[n_v_b], T_RC] | None = None,
    out: Arr[Fin[n_v_p], Fin[n_v_b], T_RC] | None = None,
    self_blocks: Arr[Fin[n_sb_p], Fin[n_sb_b], Fin[n_sb_b], T_RC] | None = None,
) -> None:
    """Apply or assemble polar-triangle singular self-interaction per panel."""
    for p in Fin[n_panels]:
        if build_blocks and self_blocks is not None:
            for a0 in Fin[n_b]:
                for b0 in Fin[n_b]:
                    self_blocks[p, a0, b0] = 0.0
        lpb = local_scratch((20,), Real)
        dpb = local_scratch((20,), Real)
        lqb = local_scratch((20,), Real)
        dqb = local_scratch((20,), Real)
        g_l = local_scratch((20, 3), Real)
        g_d = local_scratch((20, 3), Real)
        lb = local_scratch((20,), T_RC)
        pnj = local_scratch((7,), Real)
        ko = local_scratch((1,), T_RC)
        for t in Fin[n_tris]:
            a, is_u = tri_tgt_node[t], tri_is_u_perp[t]
            nrad, npsi = tri_n_rad[t], tri_n_psi[t]
            lpo, laro, wo = tri_lp_off[t], tri_lpar_off[t], tri_w_off[t]
            xa, ya = panel_nodes[p, a, 0], panel_nodes[p, a, 1]
            za = panel_nodes[p, a, 2]
            acc: T_RC = 0.0
            for r in range(nrad):
                lrb = lpo + r * q
                for k in range(q):
                    lpb[k] = all_l_perp[lrb + k]
                    dpb[k] = all_d_perp[lrb + k]
                bbq_panel_line_geom_sub(q, p, is_u, lpb, dpb, panel_nodes, g_l, g_d)
                for b in range(q):
                    if build_blocks:
                        lb[b] = 0.0
                    elif density is not None:
                        slv: T_RC = 0.0
                        for k in range(q):
                            ci = (k * q + b) if is_u != 0 else (b * q + k)
                            slv = slv + lpb[k] * density[p, ci]
                        lb[b] = slv
                for s in range(npsi):
                    lqb0 = laro + (r * npsi + s) * q
                    for b in range(q):
                        lqb[b] = all_l_par[lqb0 + b]
                        dqb[b] = all_d_par[lqb0 + b]
                    bbq_panel_pt_jac_sub(q, is_u, lqb, dqb, g_l, g_d, pnj)
                    if is_complex:
                        eval_kernel_c128_sub(
                            xa - pnj[0], ya - pnj[1], za - pnj[2], pnj[3], pnj[4],
                            pnj[5], 2, param, beta_dl, gamma_sl, has_dl, has_sl, ko,
                        )
                    else:
                        eval_kernel_f64_sub(
                            xa - pnj[0], ya - pnj[1], za - pnj[2], pnj[3], pnj[4],
                            pnj[5], kernel_code, param, beta_dl, gamma_sl,
                            has_dl, has_sl, ko,
                        )
                    kw = ko[0] * (all_w_tri[wo + r * npsi + s] * pnj[6])
                    if build_blocks:
                        for b in range(q):
                            lb[b] = lb[b] + kw * all_l_par[lqb0 + b]
                    else:
                        sq: T_RC = 0.0
                        for b in range(q):
                            sq = sq + lqb[b] * lb[b]
                        acc = acc + kw * sq
                if build_blocks and self_blocks is not None:
                    for k in range(q):
                        lk = all_l_perp[lrb + k]
                        for b in range(q):
                            ci = (k * q + b) if is_u != 0 else (b * q + k)
                            self_blocks[p, a, ci] = (
                                self_blocks[p, a, ci] + lk * lb[b]
                            )
            if not build_blocks and out is not None:
                out[p, a] = out[p, a] + acc


@kernel(non_polyhedral=True)
def bbq_sinh_row_sub(
    is_complex: Const[bool], build_row: Const[bool], q: Int, n_sinh: Int,
    sinh_pw: Real, kernel_code: Int, param: Real, beta_dl: T_RC, gamma_sl: T_RC,
    has_dl: Int, has_sl: Int, gl_x: _A20, bary_w: _A20, diff_mat: _A20x20,
    gl_n: _GL, gw_n: _GL, jp: Int, xa: Real, ya: Real, za: Real,
    u0: Real, v0: Real, del_v: Real, panel_nodes: _PAN3,
    n_evals: Arr[Fin[1], Int],
    density: Arr[Fin[n_v_p], Fin[n_v_b], T_RC] | None = None,
    out_acc: Arr[Fin[1], T_RC] | None = None,
    out_row: Arr[Fin[n_b], T_RC] | None = None,
) -> None:
    """Apply or assemble one separable sinh-graded near-singular row."""
    uq = local_scratch((320,), Real)
    wu = local_scratch((320,), Real)
    vq = local_scratch((320,), Real)
    wv = local_scratch((320,), Real)
    nua = local_scratch((1,), Int)
    nva = local_scratch((1,), Int)
    lva = local_scratch((320, 20), Real)
    dva = local_scratch((320, 20), Real)
    lu = local_scratch((20,), Real)
    du = local_scratch((20,), Real)
    g_l = local_scratch((20, 3), Real)
    g_d = local_scratch((20, 3), Real)
    lv_b = local_scratch((20,), T_RC)
    pnj = local_scratch((7,), Real)
    ko = local_scratch((1,), T_RC)
    bbq_build_sinh_1d_sub(u0, del_v, n_sinh, sinh_pw, gl_n, gw_n, uq, wu, nua)
    bbq_build_sinh_1d_sub(v0, del_v, n_sinh, sinh_pw, gl_n, gw_n, vq, wv, nva)
    nu, nv = nua[0], nva[0]
    n_evals[0] = nu * nv
    for iv in range(nv):
        bbq_lagrange_1d_eval_sub(
            q, gl_x, bary_w, diff_mat, vq[iv], 1, lva[iv, :], dva[iv, :]
        )
    acc: T_RC = 0.0
    for iu in range(nu):
        bbq_lagrange_1d_eval_sub(q, gl_x, bary_w, diff_mat, uq[iu], 1, lu, du)
        bbq_panel_line_geom_sub(q, jp, 1, lu, du, panel_nodes, g_l, g_d)
        for b in range(q):
            if build_row:
                lv_b[b] = 0.0
            elif density is not None:
                slv: T_RC = 0.0
                for m in range(q):
                    slv = slv + lu[m] * density[jp, m * q + b]
                lv_b[b] = slv
        wiu = wu[iu]
        for iv in range(nv):
            bbq_panel_pt_jac_sub(q, 1, lva[iv, :], dva[iv, :], g_l, g_d, pnj)
            if is_complex:
                eval_kernel_c128_sub(
                    xa - pnj[0], ya - pnj[1], za - pnj[2], pnj[3], pnj[4],
                    pnj[5], 2, param, beta_dl, gamma_sl, has_dl, has_sl, ko,
                )
            else:
                eval_kernel_f64_sub(
                    xa - pnj[0], ya - pnj[1], za - pnj[2], pnj[3], pnj[4],
                    pnj[5], kernel_code, param, beta_dl, gamma_sl,
                    has_dl, has_sl, ko,
                )
            kw = ko[0] * (wiu * wv[iv] * pnj[6])
            if build_row:
                for b in range(q):
                    lv_b[b] = lv_b[b] + kw * lva[iv, b]
            else:
                sq: T_RC = 0.0
                for b in range(q):
                    sq = sq + lva[iv, b] * lv_b[b]
                acc = acc + kw * sq
        if build_row and out_row is not None:
            for m in range(q):
                lm = lu[m]
                for b in range(q):
                    out_row[m * q + b] = out_row[m * q + b] + lm * lv_b[b]
    if not build_row and out_acc is not None:
        out_acc[0] = acc


sinh_apply_f64_sub = bbq_sinh_row_sub.specialize(
    T_RC=np.float64, is_complex=False, build_row=False,
    density=True, out_acc=True, out_row=None,
)
sinh_apply_c128_sub = bbq_sinh_row_sub.specialize(
    T_RC=np.complex128, is_complex=True, build_row=False,
    density=True, out_acc=True, out_row=None,
)
sinh_row_f64_sub = bbq_sinh_row_sub.specialize(
    T_RC=np.float64, is_complex=False, build_row=True,
    density=None, out_acc=None, out_row=True,
)
sinh_row_c128_sub = bbq_sinh_row_sub.specialize(
    T_RC=np.complex128, is_complex=True, build_row=True,
    density=None, out_acc=None, out_row=True,
)


@kernel(non_polyhedral=True)
def bbq_touching_sinh_apply_kernel(
    is_complex: Const[bool], q: Int, n_sinh: Int, sinh_pw: Real,
    kernel_code: Int, param: Real, beta_dl: T_RC, gamma_sl: T_RC,
    has_dl: Int, has_sl: Int, gl_x: _A20, bary_w: _A20, diff_mat: _A20x20,
    gl_n: _GL, gw_n: _GL, task_ptr: Arr[Fin[n_panels_p1], np.int32],
    task_tgt_local: Arr[Fin[n_tasks], np.int32],
    task_src_panel: Arr[Fin[n_tasks], np.int32],
    task_u0: _TK, task_v0: _TK, task_delta: _TK, panel_nodes: _PAN3,
    density: Arr[Fin[n_panels], Fin[n_b], T_RC],
    out: Arr[Fin[n_panels], Fin[n_b], T_RC],
    kevals_panel: Arr[Fin[n_panels], Int],
) -> None:
    """Apply separable sinh-graded touching/near-singular quadrature tasks."""
    for i in Fin[n_panels]:
        ts, te, pev = task_ptr[i], task_ptr[i + 1], 0
        if ts < te:
            ao = local_scratch((1,), T_RC)
            nev = local_scratch((1,), Int)
            for k in range(ts, te):
                a, jp, dv = (
                    task_tgt_local[k], task_src_panel[k], max(task_delta[k], 1e-6)
                )
                xa, ya, za = (
                    panel_nodes[i, a, 0], panel_nodes[i, a, 1], panel_nodes[i, a, 2]
                )
                if is_complex:
                    sinh_apply_c128_sub(
                        q, n_sinh, sinh_pw, 2, param, beta_dl, gamma_sl,
                        has_dl, has_sl, gl_x, bary_w, diff_mat, gl_n, gw_n,
                        jp, xa, ya, za, task_u0[k], task_v0[k], dv,
                        panel_nodes, nev, density, ao,
                    )
                else:
                    sinh_apply_f64_sub(
                        q, n_sinh, sinh_pw, kernel_code, param, beta_dl, gamma_sl,
                        has_dl, has_sl, gl_x, bary_w, diff_mat, gl_n, gw_n,
                        jp, xa, ya, za, task_u0[k], task_v0[k], dv,
                        panel_nodes, nev, density, ao,
                    )
                out[i, a] = out[i, a] + ao[0]
                pev = pev + nev[0]
        kevals_panel[i] = pev


@kernel(non_polyhedral=True)
def bbq_build_pair_blocks_kernel(
    is_complex: Const[bool], q: Int, q_mid: Int, n_sinh: Int, sinh_pw: Real,
    delta_sinh_cut: Real, delta_mid_cut: Real, kernel_code: Int, param: Real,
    beta_dl: T_RC, gamma_sl: T_RC, has_dl: Int, has_sl: Int,
    gl_x: _A20, bary_w: _A20, diff_mat: _A20x20, gl_n: _GL, gw_n: _GL,
    pair_tgt: _PI32, pair_src: _PI32, pair_u0: _PR, pair_v0: _PR,
    pair_delta: _PR, panel_nodes: _PAN3, panel_normals: _PAN3,
    panel_weights: Arr[Fin[n_panels], Fin[n_b], Real],
    mid_nodes: _PM3, mid_normals: _PM3,
    mid_weights: Arr[Fin[n_panels], Fin[m_mid_dim], Real],
    mid_l1d: Arr[Fin[q_mid_dim], Fin[20], Real],
    blocks_out: Arr[Fin[n_pairs], Fin[n_b], Fin[n_b], T_RC],
) -> None:
    """Assemble dense 3-regime (smooth/mid/sinh) near-pair interaction blocks."""
    for p in Fin[n_pairs]:
        ip, jp = pair_tgt[p], pair_src[p]
        tm = local_scratch((20,), T_RC)
        ko = local_scratch((1,), T_RC)
        nev = local_scratch((1,), Int)
        for a in Fin[n_b]:
            xa, ya, za = (
                panel_nodes[ip, a, 0], panel_nodes[ip, a, 1], panel_nodes[ip, a, 2]
            )
            dv = pair_delta[p, a]
            if dv >= delta_mid_cut:
                for b in Fin[n_b]:
                    dx = xa - panel_nodes[jp, b, 0]
                    dy = ya - panel_nodes[jp, b, 1]
                    dz = za - panel_nodes[jp, b, 2]
                    nx, ny, nz = (
                        panel_normals[jp, b, 0], panel_normals[jp, b, 1],
                        panel_normals[jp, b, 2],
                    )
                    if is_complex:
                        eval_kernel_c128_sub(
                            dx, dy, dz, nx, ny, nz, 2, param,
                            beta_dl, gamma_sl, has_dl, has_sl, ko,
                        )
                    else:
                        eval_kernel_f64_sub(
                            dx, dy, dz, nx, ny, nz, kernel_code, param,
                            beta_dl, gamma_sl, has_dl, has_sl, ko,
                        )
                    blocks_out[p, a, b] = ko[0] * panel_weights[jp, b]
            elif dv >= delta_sinh_cut:
                for b in Fin[n_b]:
                    blocks_out[p, a, b] = 0.0
                for iu in range(q_mid):
                    for b in range(q):
                        tm[b] = 0.0
                    for iv in range(q_mid):
                        mi = iu * q_mid + iv
                        dx = xa - mid_nodes[jp, mi, 0]
                        dy = ya - mid_nodes[jp, mi, 1]
                        dz = za - mid_nodes[jp, mi, 2]
                        nx, ny, nz = (
                            mid_normals[jp, mi, 0], mid_normals[jp, mi, 1],
                            mid_normals[jp, mi, 2],
                        )
                        if is_complex:
                            eval_kernel_c128_sub(
                                dx, dy, dz, nx, ny, nz, 2, param,
                                beta_dl, gamma_sl, has_dl, has_sl, ko,
                            )
                        else:
                            eval_kernel_f64_sub(
                                dx, dy, dz, nx, ny, nz, kernel_code, param,
                                beta_dl, gamma_sl, has_dl, has_sl, ko,
                            )
                        kw = ko[0] * mid_weights[jp, mi]
                        for b in range(q):
                            tm[b] = tm[b] + kw * mid_l1d[iv, b]
                    for k in range(q):
                        lk = mid_l1d[iu, k]
                        for b in range(q):
                            idx = k * q + b
                            blocks_out[p, a, idx] = (
                                blocks_out[p, a, idx] + lk * tm[b]
                            )
            else:
                for b in Fin[n_b]:
                    blocks_out[p, a, b] = 0.0
                ds = max(dv, 1e-6)
                if is_complex:
                    sinh_row_c128_sub(
                        q, n_sinh, sinh_pw, 2, param, beta_dl, gamma_sl,
                        has_dl, has_sl, gl_x, bary_w, diff_mat, gl_n, gw_n,
                        jp, xa, ya, za, pair_u0[p, a], pair_v0[p, a], ds,
                        panel_nodes, nev, blocks_out[p, a, :],
                    )
                else:
                    sinh_row_f64_sub(
                        q, n_sinh, sinh_pw, kernel_code, param, beta_dl, gamma_sl,
                        has_dl, has_sl, gl_x, bary_w, diff_mat, gl_n, gw_n,
                        jp, xa, ya, za, pair_u0[p, a], pair_v0[p, a], ds,
                        panel_nodes, nev, blocks_out[p, a, :],
                    )


@kernel(non_polyhedral=True)
def bbq_rrqr_compress_blocks_kernel(
    tol: Real, do_compress: Arr[Fin[n_blocks], np.int32],
    ref_norms: Arr[Fin[n_blocks], Real],
    blocks: Arr[Fin[n_blocks], Fin[n_b], Fin[n_b], T_RC],
    out_ranks: Arr[Fin[n_blocks], np.int32],
    out_u: Arr[Fin[n_blocks], Fin[uv_stride_dim], T_RC],
    out_v: Arr[Fin[n_blocks], Fin[uv_stride_dim], T_RC],
    max_k: Int,
) -> None:
    """Compress near-pair blocks via column-pivoted orthonormal RRQR."""
    for p in Fin[n_blocks]:
        rb = local_scratch((n_b, n_b), T_RC)
        qb = local_scratch((max_k, n_b), T_RC)
        vb = local_scratch((max_k, n_b), T_RC)
        cn2 = local_scratch((n_b,), Real)
        qv = local_scratch((n_b,), T_RC)
        vr = local_scratch((n_b,), T_RC)
        if do_compress[p] == 0 or max_k <= 0:
            out_ranks[p] = -1
        else:
            t2 = (tol * ref_norms[p]) * (tol * ref_norms[p])
            for j in Fin[n_b]:
                cn2[j] = 0.0
            for r in Fin[n_b]:
                for j in Fin[n_b]:
                    v = blocks[p, r, j]
                    rb[r, j] = v
                    cn2[j] = cn2[j] + (v.real * v.real + v.imag * v.imag)
            f2 = 0.0
            for j in Fin[n_b]:
                f2 = f2 + cn2[j]
            if f2 <= t2:
                out_ranks[p] = 0
            else:
                kf = -1
                for k in range(max_k):
                    piv, mc = 0, cn2[0]
                    for j in Fin[n_b]:
                        if j > 0 and cn2[j] > mc:
                            mc, piv = cn2[j], j
                    if mc <= 1e-300:
                        kf = k
                        break
                    in_ = 1.0 / math.sqrt(mc)
                    for r in Fin[n_b]:
                        qv[r] = rb[r, piv] * in_
                    for s in range(k):
                        dot: T_RC = 0.0
                        for r in Fin[n_b]:
                            dot = dot + qb[s, r].conjugate() * qv[r]
                        for r in Fin[n_b]:
                            qv[r] = qv[r] - qb[s, r] * dot
                    qn2 = 0.0
                    for r in Fin[n_b]:
                        qvr = qv[r]
                        qn2 = qn2 + (qvr.real * qvr.real + qvr.imag * qvr.imag)
                    if qn2 <= 1e-300:
                        kf = k
                        break
                    iqn = 1.0 / math.sqrt(qn2)
                    for r in Fin[n_b]:
                        qvr = qv[r] * iqn
                        qv[r] = qvr
                        qb[k, r] = qvr
                    for j in Fin[n_b]:
                        vr[j] = 0.0
                    for r in Fin[n_b]:
                        qrc = qv[r].conjugate()
                        for j in Fin[n_b]:
                            vr[j] = vr[j] + qrc * rb[r, j]
                    for j in Fin[n_b]:
                        vb[k, j] = vr[j]
                        cn2[j] = 0.0
                    for r in Fin[n_b]:
                        qr = qv[r]
                        for j in Fin[n_b]:
                            nv = rb[r, j] - qr * vr[j]
                            rb[r, j] = nv
                            cn2[j] = cn2[j] + (nv.real * nv.real + nv.imag * nv.imag)
                    f2 = 0.0
                    for j in Fin[n_b]:
                        f2 = f2 + cn2[j]
                    if f2 <= t2:
                        kf = k + 1
                        break
                out_ranks[p] = -1 if kf < 0 else kf
                if kf > 0:
                    for r in Fin[n_b]:
                        for s in range(kf):
                            out_u[p, r * kf + s] = qb[s, r]
                    for s in range(kf):
                        for j in Fin[n_b]:
                            out_v[p, s * n_b + j] = vb[s, j]
