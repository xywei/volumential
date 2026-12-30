# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
"""Loopty v0.20.0 closest-point, singular-quadrature, and RRQR block kernels.

Replaces the retired raw C99 ``bbq_quad`` bundle with verified, thread-safe
Loopty ``@kernel(non_polyhedral=True)`` templates:

- Cancellation-free barycentric Lagrange evaluation using exact differentiation
  matrices from :func:`loopty.special.barycentric_weights_and_diff_matrix`
  (preserving ``#486`` ``~3.97e-15`` near-node derivative accuracy).
- Active-set projected Gauss-Newton closest-point projection with ``LIRBreak``.
- Generic ``Real | Complex`` polar-triangle self-interaction, sinh-graded
  touching/near-pair quadrature, and block-parallel RRQR compression.
"""

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, Const, Fin, Int, Real, dims, kernel, local_scratch

from volumential.fmm._bbq_aot_helpers._sh_primitives import _INV_4PI, T_RC


MAX_Q: int = 20
MAX_SINH: int = 320

(
    n_pairs,
    n_panels,
    n_b,
    n_tris,
    n_lp,
    n_lpar,
    n_wtri,
    n_n_gl,
    n_panels_p1,
    n_tasks,
    q_mid_dim,
    m_mid_dim,
    n_blocks,
    max_k_dim,
    uv_stride_dim,
) = dims(
    "n_pairs n_panels n_b n_tris n_lp n_lpar n_wtri n_n_gl n_panels_p1 "
    "n_tasks q_mid_dim m_mid_dim n_blocks max_k_dim uv_stride_dim"
)


@kernel(non_polyhedral=True)
def bbq_lagrange_1d_eval_sub(
    q: Int,
    gl_x: Arr[Fin[20], Real],
    bary_w: Arr[Fin[20], Real],
    diff_mat: Arr[Fin[20], Fin[20], Real],
    t: Real,
    need_deriv: Int,
    l_out: Arr[Fin[20], Real],
    d_out: Arr[Fin[20], Real],
) -> None:
    """Evaluate 1D barycentric Lagrange basis and cancellation-free deriv."""
    near_m = 0
    min_d = abs(t - gl_x[0])
    for j in range(1, q):
        ad = abs(t - gl_x[j])
        if ad < min_d:
            min_d = ad
            near_m = j

    if min_d < 1e-14:
        for j in range(q):
            l_out[j] = 1.0 if j == near_m else 0.0
        if need_deriv != 0:
            for j in range(q):
                d_out[j] = diff_mat[near_m, j]
    else:
        dm = t - gl_x[near_m]
        u_tmp = local_scratch((20,), Real)
        sum_u = 0.0
        for j in range(q):
            uj = (
                bary_w[j]
                if j == near_m
                else bary_w[j] * (dm / (t - gl_x[j]))
            )
            u_tmp[j] = uj
            sum_u = sum_u + uj
        inv_sum = 1.0 / sum_u
        for j in range(q):
            l_out[j] = u_tmp[j] * inv_sum

        if need_deriv != 0:
            if min_d < 0.05:
                for j in range(q):
                    d_acc = 0.0
                    for k in range(q):
                        d_acc = d_acc + l_out[k] * diff_mat[k, j]
                    d_out[j] = d_acc
            else:
                ratio = 0.0
                for j in range(q):
                    ratio = ratio - l_out[j] / (t - gl_x[j])
                for j in range(q):
                    d_out[j] = l_out[j] * (-1.0 / (t - gl_x[j]) - ratio)


@kernel(non_polyhedral=True)
def bbq_build_sinh_1d_sub(
    t0: Real,
    delta: Real,
    n_pts: Int,
    panel_width: Real,
    gl_n: Arr[Fin[n_n_gl], Real],
    gw_n: Arr[Fin[n_n_gl], Real],
    t_out: Arr[Fin[320], Real],
    w_out: Arr[Fin[320], Real],
    n_out: Arr[Fin[1], Int],
) -> None:
    """Build 1D composite sinh-graded Gauss-Legendre rule on ``[-1, 1]``."""
    v_lo = (-1.0 - t0) / delta
    ax_lo = abs(v_lo)
    if ax_lo < 1e-4:
        s_min = v_lo * (1.0 - ax_lo * ax_lo / 6.0)
    else:
        lv_lo = math.log(ax_lo + math.sqrt(ax_lo * ax_lo + 1.0))
        s_min = -lv_lo if v_lo < 0.0 else lv_lo

    v_hi = (1.0 - t0) / delta
    ax_hi = abs(v_hi)
    if ax_hi < 1e-4:
        s_max = v_hi * (1.0 - ax_hi * ax_hi / 6.0)
    else:
        lv_hi = math.log(ax_hi + math.sqrt(ax_hi * ax_hi + 1.0))
        s_max = -lv_hi if v_hi < 0.0 else lv_hi

    cuts = local_scratch((16,), Real)
    n_seg = 0
    if s_min < -0.25 and s_max > 0.25:
        n_lo = int(math.ceil(-s_min / panel_width))  # noqa: RUF046
        n_hi = int(math.ceil(s_max / panel_width))  # noqa: RUF046
        n_lo = max(n_lo, 1)
        n_hi = max(n_hi, 1)
        if n_lo + n_hi > 15:
            n_lo = 7
            n_hi = 7
        for k in range(n_lo):
            cuts[k] = s_min + (0.0 - s_min) * (float(k) / float(n_lo))
        for k in range(n_hi + 1):
            cuts[n_lo + k] = s_max * (float(k) / float(n_hi))
        n_seg = n_lo + n_hi
    else:
        n_a = int(math.ceil((s_max - s_min) / panel_width))  # noqa: RUF046
        n_a = max(n_a, 1)
        n_a = min(n_a, 15)
        for k in range(n_a + 1):
            cuts[k] = s_min + (s_max - s_min) * (float(k) / float(n_a))
        n_seg = n_a

    pos = 0
    for seg in range(n_seg):
        mid = 0.5 * (cuts[seg] + cuts[seg + 1])
        half = 0.5 * (cuts[seg + 1] - cuts[seg])
        for k in range(n_pts):
            if pos >= MAX_SINH:
                break
            s = mid + half * gl_n[k]
            t = t0 + delta * math.sinh(s)
            t = max(t, -1.0)
            t = min(t, 1.0)
            t_out[pos] = t
            w_out[pos] = half * gw_n[k] * delta * math.cosh(s)
            pos = pos + 1
    n_out[0] = pos


@kernel(non_polyhedral=True)
def bbq_eval_kernel_sub(
    is_complex: Const[bool],
    dx: Real,
    dy: Real,
    dz: Real,
    nx: Real,
    ny: Real,
    nz: Real,
    kernel_code: Int,
    param: Real,
    beta_dl: T_RC,
    gamma_sl: T_RC,
    has_dl: Int,
    has_sl: Int,
    out_val: Arr[Fin[1], T_RC],
) -> None:
    """Evaluate Laplace, Yukawa, or Helmholtz SL+DL kernel at one offset."""
    r2 = dx * dx + dy * dy + dz * dz
    if r2 <= 1e-28:
        out_val[0] = 0.0
    else:
        inv_r = 1.0 / math.sqrt(r2)
        inv_r2 = 1.0 / r2
        val: T_RC = 0.0
        if is_complex:
            r = r2 * inv_r
            kr = param * r
            cs = math.cos(kr)
            sn = math.sin(kr)
            sc = _INV_4PI * inv_r
            if has_sl != 0:
                s_c: T_RC = complex(sc * cs, sc * sn)
                val = val + gamma_sl * s_c
            if has_dl != 0:
                ndot = dx * nx + dy * ny + dz * nz
                df = sc * ndot * inv_r2
                d_c: T_RC = complex(df * (cs + kr * sn), df * (sn - kr * cs))
                val = val + beta_dl * d_c
        elif kernel_code == 0:
            if has_sl != 0:
                val = val + gamma_sl * _INV_4PI * inv_r
            if has_dl != 0:
                ndot = dx * nx + dy * ny + dz * nz
                val = val + beta_dl * _INV_4PI * ndot * inv_r * inv_r2
        else:
            r = r2 * inv_r
            kr = param * r
            em = math.exp(-kr) * _INV_4PI * inv_r
            if has_sl != 0:
                val = val + gamma_sl * em
            if has_dl != 0:
                ndot = dx * nx + dy * ny + dz * nz
                val = val + beta_dl * em * (1.0 + kr) * ndot * inv_r2
        out_val[0] = val


eval_kernel_f64_sub = bbq_eval_kernel_sub.specialize(
    T_RC=np.float64, is_complex=False
)
eval_kernel_c128_sub = bbq_eval_kernel_sub.specialize(
    T_RC=np.complex128, is_complex=True
)


@kernel(non_polyhedral=True)
def bbq_closest_point_pairs_kernel(
    q: Int,
    n_iter: Int,
    gl_x: Arr[Fin[20], Real],
    bary_w: Arr[Fin[20], Real],
    diff_mat: Arr[Fin[20], Fin[20], Real],
    pair_tgt: Arr[Fin[n_pairs], np.int32],
    pair_src: Arr[Fin[n_pairs], np.int32],
    panel_nodes: Arr[Fin[n_panels], Fin[n_b], Fin[3], Real],
    u_out: Arr[Fin[n_pairs], Fin[n_b], Real],
    v_out: Arr[Fin[n_pairs], Fin[n_b], Real],
    dist_out: Arr[Fin[n_pairs], Fin[n_b], Real],
    delta_out: Arr[Fin[n_pairs], Fin[n_b], Real],
) -> None:
    """Compute projected Gauss-Newton closest point and metric per pair."""
    for p in Fin[n_pairs]:
        ip = pair_tgt[p]
        jp = pair_src[p]
        lu = local_scratch((20,), Real)
        du = local_scratch((20,), Real)
        lv = local_scratch((20,), Real)
        dv = local_scratch((20,), Real)

        for a in Fin[n_b]:
            xa = panel_nodes[ip, a, 0]
            ya = panel_nodes[ip, a, 1]
            za = panel_nodes[ip, a, 2]
            best = 0
            best_d2 = 1e300
            for b in Fin[n_b]:
                dx = xa - panel_nodes[jp, b, 0]
                dy = ya - panel_nodes[jp, b, 1]
                dz = za - panel_nodes[jp, b, 2]
                d2 = dx * dx + dy * dy + dz * dz
                if d2 < best_d2:
                    best_d2 = d2
                    best = b
            u = gl_x[best // q]
            v = gl_x[best % q]

            for _it in range(n_iter):
                bbq_lagrange_1d_eval_sub(
                    q=q,
                    gl_x=gl_x,
                    bary_w=bary_w,
                    diff_mat=diff_mat,
                    t=u,
                    need_deriv=1,
                    l_out=lu,
                    d_out=du,
                )
                bbq_lagrange_1d_eval_sub(
                    q=q,
                    gl_x=gl_x,
                    bary_w=bary_w,
                    diff_mat=diff_mat,
                    t=v,
                    need_deriv=1,
                    l_out=lv,
                    d_out=dv,
                )
                yx = 0.0
                yy = 0.0
                yz = 0.0
                dux = 0.0
                duy = 0.0
                duz = 0.0
                dvx = 0.0
                dvy = 0.0
                dvz = 0.0
                for m in range(q):
                    lm = lu[m]
                    dm = du[m]
                    tx = 0.0
                    ty = 0.0
                    tz = 0.0
                    tdx = 0.0
                    tdy = 0.0
                    tdz = 0.0
                    for n_idx in range(q):
                        idx = m * q + n_idx
                        ln = lv[n_idx]
                        dn = dv[n_idx]
                        px = panel_nodes[jp, idx, 0]
                        py = panel_nodes[jp, idx, 1]
                        pz = panel_nodes[jp, idx, 2]
                        tx = tx + ln * px
                        ty = ty + ln * py
                        tz = tz + ln * pz
                        tdx = tdx + dn * px
                        tdy = tdy + dn * py
                        tdz = tdz + dn * pz
                    yx = yx + lm * tx
                    yy = yy + lm * ty
                    yz = yz + lm * tz
                    dux = dux + dm * tx
                    duy = duy + dm * ty
                    duz = duz + dm * tz
                    dvx = dvx + lm * tdx
                    dvy = dvy + lm * tdy
                    dvz = dvz + lm * tdz

                rx = yx - xa
                ry = yy - ya
                rz = yz - za
                g11 = dux * dux + duy * duy + duz * duz
                g12 = dux * dvx + duy * dvy + duz * dvz
                g22 = dvx * dvx + dvy * dvy + dvz * dvz
                rhs1 = -(dux * rx + duy * ry + duz * rz)
                rhs2 = -(dvx * rx + dvy * ry + dvz * rz)
                u_fix = (u <= -1.0 + 1e-13 and rhs1 < 0.0) or (
                    u >= 1.0 - 1e-13 and rhs1 > 0.0
                )
                v_fix = (v <= -1.0 + 1e-13 and rhs2 < 0.0) or (
                    v >= 1.0 - 1e-13 and rhs2 > 0.0
                )
                det = g11 * g22 - g12 * g12
                su = 0.0
                sv = 0.0
                if u_fix and v_fix:
                    su = 0.0
                    sv = 0.0
                elif u_fix:
                    sv = (rhs2 / g22) if g22 > 1e-30 else 0.0
                elif v_fix:
                    su = (rhs1 / g11) if g11 > 1e-30 else 0.0
                elif det > 1e-30:
                    su = (g22 * rhs1 - g12 * rhs2) / det
                    sv = (-g12 * rhs1 + g11 * rhs2) / det
                un = u + su
                vn = v + sv
                un = max(un, -1.0)
                un = min(un, 1.0)
                vn = max(vn, -1.0)
                vn = min(vn, 1.0)
                step = abs(un - u) + abs(vn - v)
                u = un
                v = vn
                if step < 1e-13:
                    break

            bbq_lagrange_1d_eval_sub(
                q=q,
                gl_x=gl_x,
                bary_w=bary_w,
                diff_mat=diff_mat,
                t=u,
                need_deriv=1,
                l_out=lu,
                d_out=du,
            )
            bbq_lagrange_1d_eval_sub(
                q=q,
                gl_x=gl_x,
                bary_w=bary_w,
                diff_mat=diff_mat,
                t=v,
                need_deriv=1,
                l_out=lv,
                d_out=dv,
            )
            yx = 0.0
            yy = 0.0
            yz = 0.0
            dux = 0.0
            duy = 0.0
            duz = 0.0
            dvx = 0.0
            dvy = 0.0
            dvz = 0.0
            for m in range(q):
                lm = lu[m]
                dm = du[m]
                tx = 0.0
                ty = 0.0
                tz = 0.0
                tdx = 0.0
                tdy = 0.0
                tdz = 0.0
                for n_idx in range(q):
                    idx = m * q + n_idx
                    ln = lv[n_idx]
                    dn = dv[n_idx]
                    px = panel_nodes[jp, idx, 0]
                    py = panel_nodes[jp, idx, 1]
                    pz = panel_nodes[jp, idx, 2]
                    tx = tx + ln * px
                    ty = ty + ln * py
                    tz = tz + ln * pz
                    tdx = tdx + dn * px
                    tdy = tdy + dn * py
                    tdz = tdz + dn * pz
                yx = yx + lm * tx
                yy = yy + lm * ty
                yz = yz + lm * tz
                dux = dux + dm * tx
                duy = duy + dm * ty
                duz = duz + dm * tz
                dvx = dvx + lm * tdx
                dvy = dvy + lm * tdy
                dvz = dvz + lm * tdz

            rx = xa - yx
            ry = ya - yy
            rz = za - yz
            dist = math.sqrt(rx * rx + ry * ry + rz * rz)
            g11 = dux * dux + duy * duy + duz * duz
            g12 = dux * dvx + duy * dvy + duz * dvz
            g22 = dvx * dvx + dvy * dvy + dvz * dvz
            disc = (g11 - g22) * (g11 - g22) + 4.0 * g12 * g12
            disc = max(disc, 0.0)
            lmax = 0.5 * (g11 + g22 + math.sqrt(disc))
            lmax = max(lmax, 1e-30)
            smax = math.sqrt(lmax)
            u_out[p, a] = u
            v_out[p, a] = v
            dist_out[p, a] = dist
            delta_out[p, a] = dist / smax


@kernel(non_polyhedral=True)
def bbq_self_apply_kernel(
    is_complex: Const[bool],
    q: Int,
    kernel_code: Int,
    param: Real,
    beta_dl: T_RC,
    gamma_sl: T_RC,
    has_dl: Int,
    has_sl: Int,
    tri_tgt_node: Arr[Fin[n_tris], np.int32],
    tri_is_u_perp: Arr[Fin[n_tris], np.int32],
    tri_n_rad: Arr[Fin[n_tris], np.int32],
    tri_n_psi: Arr[Fin[n_tris], np.int32],
    tri_lp_off: Arr[Fin[n_tris], Int],
    tri_lpar_off: Arr[Fin[n_tris], Int],
    tri_w_off: Arr[Fin[n_tris], Int],
    all_l_perp: Arr[Fin[n_lp], Real],
    all_d_perp: Arr[Fin[n_lp], Real],
    all_l_par: Arr[Fin[n_lpar], Real],
    all_d_par: Arr[Fin[n_lpar], Real],
    all_w_tri: Arr[Fin[n_wtri], Real],
    panel_nodes: Arr[Fin[n_panels], Fin[n_b], Fin[3], Real],
    density: Arr[Fin[n_panels], Fin[n_b], T_RC],
    out: Arr[Fin[n_panels], Fin[n_b], T_RC],
) -> None:
    """Apply polar-triangle singular self-interaction quadrature per panel."""
    for p in Fin[n_panels]:
        gx_l = local_scratch((20,), Real)
        gy_l = local_scratch((20,), Real)
        gz_l = local_scratch((20,), Real)
        gx_d = local_scratch((20,), Real)
        gy_d = local_scratch((20,), Real)
        gz_d = local_scratch((20,), Real)
        sig_l = local_scratch((20,), T_RC)
        k_out = local_scratch((1,), T_RC)

        for t in Fin[n_tris]:
            a = tri_tgt_node[t]
            is_u = tri_is_u_perp[t]
            n_rad = tri_n_rad[t]
            n_psi = tri_n_psi[t]
            lp_off = tri_lp_off[t]
            lpar_off = tri_lpar_off[t]
            w_off = tri_w_off[t]

            xa = panel_nodes[p, a, 0]
            ya = panel_nodes[p, a, 1]
            za = panel_nodes[p, a, 2]
            acc: T_RC = 0.0

            for r in range(n_rad):
                lr_base = lp_off + r * q
                for b in range(q):
                    lx = 0.0
                    ly = 0.0
                    lz = 0.0
                    dpx = 0.0
                    dpy = 0.0
                    dpz = 0.0
                    sl_val: T_RC = 0.0
                    for k in range(q):
                        idx = (k * q + b) if is_u != 0 else (b * q + k)
                        lk = all_l_perp[lr_base + k]
                        dk = all_d_perp[lr_base + k]
                        px = panel_nodes[p, idx, 0]
                        py = panel_nodes[p, idx, 1]
                        pz = panel_nodes[p, idx, 2]
                        lx = lx + lk * px
                        ly = ly + lk * py
                        lz = lz + lk * pz
                        dpx = dpx + dk * px
                        dpy = dpy + dk * py
                        dpz = dpz + dk * pz
                        sl_val = sl_val + lk * density[p, idx]
                    gx_l[b] = lx
                    gy_l[b] = ly
                    gz_l[b] = lz
                    gx_d[b] = dpx
                    gy_d[b] = dpy
                    gz_d[b] = dpz
                    sig_l[b] = sl_val

                for s in range(n_psi):
                    lq_base = lpar_off + (r * n_psi + s) * q
                    yx = 0.0
                    yy = 0.0
                    yz = 0.0
                    d1x = 0.0
                    d1y = 0.0
                    d1z = 0.0
                    d2x = 0.0
                    d2y = 0.0
                    d2z = 0.0
                    sig_q: T_RC = 0.0
                    for b in range(q):
                        lb = all_l_par[lq_base + b]
                        db = all_d_par[lq_base + b]
                        yx = yx + lb * gx_l[b]
                        yy = yy + lb * gy_l[b]
                        yz = yz + lb * gz_l[b]
                        d1x = d1x + lb * gx_d[b]
                        d1y = d1y + lb * gy_d[b]
                        d1z = d1z + lb * gz_d[b]
                        d2x = d2x + db * gx_l[b]
                        d2y = d2y + db * gy_l[b]
                        d2z = d2z + db * gz_l[b]
                        sig_q = sig_q + lb * sig_l[b]
                    if is_u != 0:
                        cx = d1y * d2z - d1z * d2y
                        cy = d1z * d2x - d1x * d2z
                        cz = d1x * d2y - d1y * d2x
                    else:
                        cx = d2y * d1z - d2z * d1y
                        cy = d2z * d1x - d2x * d1z
                        cz = d2x * d1y - d2y * d1x
                    jac = math.sqrt(cx * cx + cy * cy + cz * cz)
                    inv_j = (1.0 / jac) if jac > 1e-30 else 0.0
                    if is_complex:
                        eval_kernel_c128_sub(
                            dx=xa - yx,
                            dy=ya - yy,
                            dz=za - yz,
                            nx=cx * inv_j,
                            ny=cy * inv_j,
                            nz=cz * inv_j,
                            kernel_code=2,
                            param=param,
                            beta_dl=beta_dl,
                            gamma_sl=gamma_sl,
                            has_dl=has_dl,
                            has_sl=has_sl,
                            out_val=k_out,
                        )
                    else:
                        eval_kernel_f64_sub(
                            dx=xa - yx,
                            dy=ya - yy,
                            dz=za - yz,
                            nx=cx * inv_j,
                            ny=cy * inv_j,
                            nz=cz * inv_j,
                            kernel_code=kernel_code,
                            param=param,
                            beta_dl=beta_dl,
                            gamma_sl=gamma_sl,
                            has_dl=has_dl,
                            has_sl=has_sl,
                            out_val=k_out,
                        )
                    wt = all_w_tri[w_off + r * n_psi + s] * jac
                    acc = acc + wt * k_out[0] * sig_q
            out[p, a] = out[p, a] + acc


@kernel(non_polyhedral=True)
def bbq_build_self_blocks_kernel(
    is_complex: Const[bool],
    q: Int,
    kernel_code: Int,
    param: Real,
    beta_dl: T_RC,
    gamma_sl: T_RC,
    has_dl: Int,
    has_sl: Int,
    tri_tgt_node: Arr[Fin[n_tris], np.int32],
    tri_is_u_perp: Arr[Fin[n_tris], np.int32],
    tri_n_rad: Arr[Fin[n_tris], np.int32],
    tri_n_psi: Arr[Fin[n_tris], np.int32],
    tri_lp_off: Arr[Fin[n_tris], Int],
    tri_lpar_off: Arr[Fin[n_tris], Int],
    tri_w_off: Arr[Fin[n_tris], Int],
    all_l_perp: Arr[Fin[n_lp], Real],
    all_d_perp: Arr[Fin[n_lp], Real],
    all_l_par: Arr[Fin[n_lpar], Real],
    all_d_par: Arr[Fin[n_lpar], Real],
    all_w_tri: Arr[Fin[n_wtri], Real],
    panel_nodes: Arr[Fin[n_panels], Fin[n_b], Fin[3], Real],
    self_blocks: Arr[Fin[n_panels], Fin[n_b], Fin[n_b], T_RC],
) -> None:
    """Assemble dense polar-triangle self-interaction blocks per panel."""
    for p in Fin[n_panels]:
        for a0 in Fin[n_b]:
            for b0 in Fin[n_b]:
                self_blocks[p, a0, b0] = 0.0

        gx_l = local_scratch((20,), Real)
        gy_l = local_scratch((20,), Real)
        gz_l = local_scratch((20,), Real)
        gx_d = local_scratch((20,), Real)
        gy_d = local_scratch((20,), Real)
        gz_d = local_scratch((20,), Real)
        c_par = local_scratch((20,), T_RC)
        k_out = local_scratch((1,), T_RC)

        for t in Fin[n_tris]:
            a = tri_tgt_node[t]
            is_u = tri_is_u_perp[t]
            n_rad = tri_n_rad[t]
            n_psi = tri_n_psi[t]
            lp_off = tri_lp_off[t]
            lpar_off = tri_lpar_off[t]
            w_off = tri_w_off[t]

            xa = panel_nodes[p, a, 0]
            ya = panel_nodes[p, a, 1]
            za = panel_nodes[p, a, 2]

            for r in range(n_rad):
                lr_base = lp_off + r * q
                for b in range(q):
                    lx = 0.0
                    ly = 0.0
                    lz = 0.0
                    dpx = 0.0
                    dpy = 0.0
                    dpz = 0.0
                    for k in range(q):
                        idx = (k * q + b) if is_u != 0 else (b * q + k)
                        lk = all_l_perp[lr_base + k]
                        dk = all_d_perp[lr_base + k]
                        px = panel_nodes[p, idx, 0]
                        py = panel_nodes[p, idx, 1]
                        pz = panel_nodes[p, idx, 2]
                        lx = lx + lk * px
                        ly = ly + lk * py
                        lz = lz + lk * pz
                        dpx = dpx + dk * px
                        dpy = dpy + dk * py
                        dpz = dpz + dk * pz
                    gx_l[b] = lx
                    gy_l[b] = ly
                    gz_l[b] = lz
                    gx_d[b] = dpx
                    gy_d[b] = dpy
                    gz_d[b] = dpz

                for b in range(q):
                    c_par[b] = 0.0
                for s in range(n_psi):
                    lq_base = lpar_off + (r * n_psi + s) * q
                    yx = 0.0
                    yy = 0.0
                    yz = 0.0
                    d1x = 0.0
                    d1y = 0.0
                    d1z = 0.0
                    d2x = 0.0
                    d2y = 0.0
                    d2z = 0.0
                    for b in range(q):
                        lb = all_l_par[lq_base + b]
                        db = all_d_par[lq_base + b]
                        yx = yx + lb * gx_l[b]
                        yy = yy + lb * gy_l[b]
                        yz = yz + lb * gz_l[b]
                        d1x = d1x + lb * gx_d[b]
                        d1y = d1y + lb * gy_d[b]
                        d1z = d1z + lb * gz_d[b]
                        d2x = d2x + db * gx_l[b]
                        d2y = d2y + db * gy_l[b]
                        d2z = d2z + db * gz_l[b]
                    if is_u != 0:
                        cx = d1y * d2z - d1z * d2y
                        cy = d1z * d2x - d1x * d2z
                        cz = d1x * d2y - d1y * d2x
                    else:
                        cx = d2y * d1z - d2z * d1y
                        cy = d2z * d1x - d2x * d1z
                        cz = d2x * d1y - d2y * d1x
                    jac = math.sqrt(cx * cx + cy * cy + cz * cz)
                    inv_j = (1.0 / jac) if jac > 1e-30 else 0.0
                    if is_complex:
                        eval_kernel_c128_sub(
                            dx=xa - yx,
                            dy=ya - yy,
                            dz=za - yz,
                            nx=cx * inv_j,
                            ny=cy * inv_j,
                            nz=cz * inv_j,
                            kernel_code=2,
                            param=param,
                            beta_dl=beta_dl,
                            gamma_sl=gamma_sl,
                            has_dl=has_dl,
                            has_sl=has_sl,
                            out_val=k_out,
                        )
                    else:
                        eval_kernel_f64_sub(
                            dx=xa - yx,
                            dy=ya - yy,
                            dz=za - yz,
                            nx=cx * inv_j,
                            ny=cy * inv_j,
                            nz=cz * inv_j,
                            kernel_code=kernel_code,
                            param=param,
                            beta_dl=beta_dl,
                            gamma_sl=gamma_sl,
                            has_dl=has_dl,
                            has_sl=has_sl,
                            out_val=k_out,
                        )
                    kw = k_out[0] * (all_w_tri[w_off + r * n_psi + s] * jac)
                    for b in range(q):
                        c_par[b] = c_par[b] + kw * all_l_par[lq_base + b]

                if is_u != 0:
                    for k in range(q):
                        lk = all_l_perp[lr_base + k]
                        for b in range(q):
                            col_idx = k * q + b
                            self_blocks[p, a, col_idx] = (
                                self_blocks[p, a, col_idx] + lk * c_par[b]
                            )
                else:
                    for b in range(q):
                        cb = c_par[b]
                        for k in range(q):
                            col_idx = b * q + k
                            self_blocks[p, a, col_idx] = (
                                self_blocks[p, a, col_idx]
                                + all_l_perp[lr_base + k] * cb
                            )


@kernel(non_polyhedral=True)
def bbq_touching_sinh_apply_kernel(
    is_complex: Const[bool],
    q: Int,
    n_sinh: Int,
    sinh_pw: Real,
    kernel_code: Int,
    param: Real,
    beta_dl: T_RC,
    gamma_sl: T_RC,
    has_dl: Int,
    has_sl: Int,
    gl_x: Arr[Fin[20], Real],
    bary_w: Arr[Fin[20], Real],
    diff_mat: Arr[Fin[20], Fin[20], Real],
    gl_n: Arr[Fin[n_n_gl], Real],
    gw_n: Arr[Fin[n_n_gl], Real],
    task_ptr: Arr[Fin[n_panels_p1], np.int32],
    task_tgt_local: Arr[Fin[n_tasks], np.int32],
    task_src_panel: Arr[Fin[n_tasks], np.int32],
    task_u0: Arr[Fin[n_tasks], Real],
    task_v0: Arr[Fin[n_tasks], Real],
    task_delta: Arr[Fin[n_tasks], Real],
    panel_nodes: Arr[Fin[n_panels], Fin[n_b], Fin[3], Real],
    density: Arr[Fin[n_panels], Fin[n_b], T_RC],
    out: Arr[Fin[n_panels], Fin[n_b], T_RC],
    kevals_panel: Arr[Fin[n_panels], Int],
) -> None:
    """Apply separable sinh-graded touching/near-singular quadrature tasks."""
    for i in Fin[n_panels]:
        ts = task_ptr[i]
        te = task_ptr[i + 1]
        panel_evals = 0
        if ts < te:
            uq = local_scratch((320,), Real)
            wu = local_scratch((320,), Real)
            vq = local_scratch((320,), Real)
            wv = local_scratch((320,), Real)
            nu_arr = local_scratch((1,), Int)
            nv_arr = local_scratch((1,), Int)
            lv_all = local_scratch((320, 20), Real)
            dv_all = local_scratch((320, 20), Real)
            lu = local_scratch((20,), Real)
            du = local_scratch((20,), Real)
            gx_l = local_scratch((20,), Real)
            gy_l = local_scratch((20,), Real)
            gz_l = local_scratch((20,), Real)
            gx_d = local_scratch((20,), Real)
            gy_d = local_scratch((20,), Real)
            gz_d = local_scratch((20,), Real)
            sig_l = local_scratch((20,), T_RC)
            k_out = local_scratch((1,), T_RC)

            for k in range(ts, te):
                a = task_tgt_local[k]
                jp = task_src_panel[k]
                xa = panel_nodes[i, a, 0]
                ya = panel_nodes[i, a, 1]
                za = panel_nodes[i, a, 2]

                del_v = task_delta[k]
                del_v = max(del_v, 1e-6)
                bbq_build_sinh_1d_sub(
                    t0=task_u0[k],
                    delta=del_v,
                    n_pts=n_sinh,
                    panel_width=sinh_pw,
                    gl_n=gl_n,
                    gw_n=gw_n,
                    t_out=uq,
                    w_out=wu,
                    n_out=nu_arr,
                )
                bbq_build_sinh_1d_sub(
                    t0=task_v0[k],
                    delta=del_v,
                    n_pts=n_sinh,
                    panel_width=sinh_pw,
                    gl_n=gl_n,
                    gw_n=gw_n,
                    t_out=vq,
                    w_out=wv,
                    n_out=nv_arr,
                )
                nu = nu_arr[0]
                nv = nv_arr[0]
                panel_evals = panel_evals + nu * nv

                for iv in range(nv):
                    bbq_lagrange_1d_eval_sub(
                        q=q,
                        gl_x=gl_x,
                        bary_w=bary_w,
                        diff_mat=diff_mat,
                        t=vq[iv],
                        need_deriv=1,
                        l_out=lv_all[iv, :],
                        d_out=dv_all[iv, :],
                    )

                acc: T_RC = 0.0
                for iu in range(nu):
                    bbq_lagrange_1d_eval_sub(
                        q=q,
                        gl_x=gl_x,
                        bary_w=bary_w,
                        diff_mat=diff_mat,
                        t=uq[iu],
                        need_deriv=1,
                        l_out=lu,
                        d_out=du,
                    )
                    for b in range(q):
                        lx = 0.0
                        ly = 0.0
                        lz = 0.0
                        dpx = 0.0
                        dpy = 0.0
                        dpz = 0.0
                        sl_val: T_RC = 0.0
                        for m in range(q):
                            idx = m * q + b
                            lm = lu[m]
                            dm = du[m]
                            px = panel_nodes[jp, idx, 0]
                            py = panel_nodes[jp, idx, 1]
                            pz = panel_nodes[jp, idx, 2]
                            lx = lx + lm * px
                            ly = ly + lm * py
                            lz = lz + lm * pz
                            dpx = dpx + dm * px
                            dpy = dpy + dm * py
                            dpz = dpz + dm * pz
                            sl_val = sl_val + lm * density[jp, idx]
                        gx_l[b] = lx
                        gy_l[b] = ly
                        gz_l[b] = lz
                        gx_d[b] = dpx
                        gy_d[b] = dpy
                        gz_d[b] = dpz
                        sig_l[b] = sl_val

                    w_iu = wu[iu]
                    for iv in range(nv):
                        yx = 0.0
                        yy = 0.0
                        yz = 0.0
                        d1x = 0.0
                        d1y = 0.0
                        d1z = 0.0
                        d2x = 0.0
                        d2y = 0.0
                        d2z = 0.0
                        sig_q: T_RC = 0.0
                        for b in range(q):
                            lb = lv_all[iv, b]
                            db = dv_all[iv, b]
                            yx = yx + lb * gx_l[b]
                            yy = yy + lb * gy_l[b]
                            yz = yz + lb * gz_l[b]
                            d1x = d1x + lb * gx_d[b]
                            d1y = d1y + lb * gy_d[b]
                            d1z = d1z + lb * gz_d[b]
                            d2x = d2x + db * gx_l[b]
                            d2y = d2y + db * gy_l[b]
                            d2z = d2z + db * gz_l[b]
                            sig_q = sig_q + lb * sig_l[b]
                        cx = d1y * d2z - d1z * d2y
                        cy = d1z * d2x - d1x * d2z
                        cz = d1x * d2y - d1y * d2x
                        jac = math.sqrt(cx * cx + cy * cy + cz * cz)
                        inv_j = (1.0 / jac) if jac > 1e-30 else 0.0
                        if is_complex:
                            eval_kernel_c128_sub(
                                dx=xa - yx,
                                dy=ya - yy,
                                dz=za - yz,
                                nx=cx * inv_j,
                                ny=cy * inv_j,
                                nz=cz * inv_j,
                                kernel_code=2,
                                param=param,
                                beta_dl=beta_dl,
                                gamma_sl=gamma_sl,
                                has_dl=has_dl,
                                has_sl=has_sl,
                                out_val=k_out,
                            )
                        else:
                            eval_kernel_f64_sub(
                                dx=xa - yx,
                                dy=ya - yy,
                                dz=za - yz,
                                nx=cx * inv_j,
                                ny=cy * inv_j,
                                nz=cz * inv_j,
                                kernel_code=kernel_code,
                                param=param,
                                beta_dl=beta_dl,
                                gamma_sl=gamma_sl,
                                has_dl=has_dl,
                                has_sl=has_sl,
                                out_val=k_out,
                            )
                        wt = w_iu * wv[iv] * jac
                        acc = acc + wt * k_out[0] * sig_q
                out[i, a] = out[i, a] + acc
        kevals_panel[i] = panel_evals


@kernel(non_polyhedral=True)
def bbq_build_pair_blocks_kernel(
    is_complex: Const[bool],
    q: Int,
    q_mid: Int,
    n_sinh: Int,
    sinh_pw: Real,
    delta_sinh_cut: Real,
    delta_mid_cut: Real,
    kernel_code: Int,
    param: Real,
    beta_dl: T_RC,
    gamma_sl: T_RC,
    has_dl: Int,
    has_sl: Int,
    gl_x: Arr[Fin[20], Real],
    bary_w: Arr[Fin[20], Real],
    diff_mat: Arr[Fin[20], Fin[20], Real],
    gl_n: Arr[Fin[n_n_gl], Real],
    gw_n: Arr[Fin[n_n_gl], Real],
    pair_tgt: Arr[Fin[n_pairs], np.int32],
    pair_src: Arr[Fin[n_pairs], np.int32],
    pair_u0: Arr[Fin[n_pairs], Fin[n_b], Real],
    pair_v0: Arr[Fin[n_pairs], Fin[n_b], Real],
    pair_delta: Arr[Fin[n_pairs], Fin[n_b], Real],
    panel_nodes: Arr[Fin[n_panels], Fin[n_b], Fin[3], Real],
    panel_normals: Arr[Fin[n_panels], Fin[n_b], Fin[3], Real],
    panel_weights: Arr[Fin[n_panels], Fin[n_b], Real],
    mid_nodes: Arr[Fin[n_panels], Fin[m_mid_dim], Fin[3], Real],
    mid_normals: Arr[Fin[n_panels], Fin[m_mid_dim], Fin[3], Real],
    mid_weights: Arr[Fin[n_panels], Fin[m_mid_dim], Real],
    mid_l1d: Arr[Fin[q_mid_dim], Fin[20], Real],
    blocks_out: Arr[Fin[n_pairs], Fin[n_b], Fin[n_b], T_RC],
) -> None:
    """Assemble dense 3-regime (smooth/mid/sinh) near-pair interaction blocks."""
    for p in Fin[n_pairs]:
        ip = pair_tgt[p]
        jp = pair_src[p]
        tmp_mid = local_scratch((20,), T_RC)
        uq = local_scratch((320,), Real)
        wu = local_scratch((320,), Real)
        vq = local_scratch((320,), Real)
        wv = local_scratch((320,), Real)
        nu_arr = local_scratch((1,), Int)
        nv_arr = local_scratch((1,), Int)
        lv_all = local_scratch((320, 20), Real)
        dv_all = local_scratch((320, 20), Real)
        lu = local_scratch((20,), Real)
        du = local_scratch((20,), Real)
        gx_l = local_scratch((20,), Real)
        gy_l = local_scratch((20,), Real)
        gz_l = local_scratch((20,), Real)
        gx_d = local_scratch((20,), Real)
        gy_d = local_scratch((20,), Real)
        gz_d = local_scratch((20,), Real)
        c_v = local_scratch((20,), T_RC)
        k_out = local_scratch((1,), T_RC)

        for a in Fin[n_b]:
            xa = panel_nodes[ip, a, 0]
            ya = panel_nodes[ip, a, 1]
            za = panel_nodes[ip, a, 2]
            del_v = pair_delta[p, a]

            if del_v >= delta_mid_cut:
                for b in Fin[n_b]:
                    if is_complex:
                        eval_kernel_c128_sub(
                            dx=xa - panel_nodes[jp, b, 0],
                            dy=ya - panel_nodes[jp, b, 1],
                            dz=za - panel_nodes[jp, b, 2],
                            nx=panel_normals[jp, b, 0],
                            ny=panel_normals[jp, b, 1],
                            nz=panel_normals[jp, b, 2],
                            kernel_code=2,
                            param=param,
                            beta_dl=beta_dl,
                            gamma_sl=gamma_sl,
                            has_dl=has_dl,
                            has_sl=has_sl,
                            out_val=k_out,
                        )
                    else:
                        eval_kernel_f64_sub(
                            dx=xa - panel_nodes[jp, b, 0],
                            dy=ya - panel_nodes[jp, b, 1],
                            dz=za - panel_nodes[jp, b, 2],
                            nx=panel_normals[jp, b, 0],
                            ny=panel_normals[jp, b, 1],
                            nz=panel_normals[jp, b, 2],
                            kernel_code=kernel_code,
                            param=param,
                            beta_dl=beta_dl,
                            gamma_sl=gamma_sl,
                            has_dl=has_dl,
                            has_sl=has_sl,
                            out_val=k_out,
                        )
                    blocks_out[p, a, b] = k_out[0] * panel_weights[jp, b]
            elif del_v >= delta_sinh_cut:
                for b in Fin[n_b]:
                    blocks_out[p, a, b] = 0.0
                for iu in range(q_mid):
                    for b in range(q):
                        tmp_mid[b] = 0.0
                    for iv in range(q_mid):
                        m_idx = iu * q_mid + iv
                        if is_complex:
                            eval_kernel_c128_sub(
                                dx=xa - mid_nodes[jp, m_idx, 0],
                                dy=ya - mid_nodes[jp, m_idx, 1],
                                dz=za - mid_nodes[jp, m_idx, 2],
                                nx=mid_normals[jp, m_idx, 0],
                                ny=mid_normals[jp, m_idx, 1],
                                nz=mid_normals[jp, m_idx, 2],
                                kernel_code=2,
                                param=param,
                                beta_dl=beta_dl,
                                gamma_sl=gamma_sl,
                                has_dl=has_dl,
                                has_sl=has_sl,
                                out_val=k_out,
                            )
                        else:
                            eval_kernel_f64_sub(
                                dx=xa - mid_nodes[jp, m_idx, 0],
                                dy=ya - mid_nodes[jp, m_idx, 1],
                                dz=za - mid_nodes[jp, m_idx, 2],
                                nx=mid_normals[jp, m_idx, 0],
                                ny=mid_normals[jp, m_idx, 1],
                                nz=mid_normals[jp, m_idx, 2],
                                kernel_code=kernel_code,
                                param=param,
                                beta_dl=beta_dl,
                                gamma_sl=gamma_sl,
                                has_dl=has_dl,
                                has_sl=has_sl,
                                out_val=k_out,
                            )
                        kw = k_out[0] * mid_weights[jp, m_idx]
                        for b in range(q):
                            tmp_mid[b] = tmp_mid[b] + kw * mid_l1d[iv, b]
                    for k in range(q):
                        lk = mid_l1d[iu, k]
                        for b in range(q):
                            col_idx = k * q + b
                            blocks_out[p, a, col_idx] = (
                                blocks_out[p, a, col_idx] + lk * tmp_mid[b]
                            )
            else:
                for b in Fin[n_b]:
                    blocks_out[p, a, b] = 0.0
                del_v = max(del_v, 1e-6)
                bbq_build_sinh_1d_sub(
                    t0=pair_u0[p, a],
                    delta=del_v,
                    n_pts=n_sinh,
                    panel_width=sinh_pw,
                    gl_n=gl_n,
                    gw_n=gw_n,
                    t_out=uq,
                    w_out=wu,
                    n_out=nu_arr,
                )
                bbq_build_sinh_1d_sub(
                    t0=pair_v0[p, a],
                    delta=del_v,
                    n_pts=n_sinh,
                    panel_width=sinh_pw,
                    gl_n=gl_n,
                    gw_n=gw_n,
                    t_out=vq,
                    w_out=wv,
                    n_out=nv_arr,
                )
                nu = nu_arr[0]
                nv = nv_arr[0]
                for iv in range(nv):
                    bbq_lagrange_1d_eval_sub(
                        q=q,
                        gl_x=gl_x,
                        bary_w=bary_w,
                        diff_mat=diff_mat,
                        t=vq[iv],
                        need_deriv=1,
                        l_out=lv_all[iv, :],
                        d_out=dv_all[iv, :],
                    )
                for iu in range(nu):
                    bbq_lagrange_1d_eval_sub(
                        q=q,
                        gl_x=gl_x,
                        bary_w=bary_w,
                        diff_mat=diff_mat,
                        t=uq[iu],
                        need_deriv=1,
                        l_out=lu,
                        d_out=du,
                    )
                    for b in range(q):
                        lx = 0.0
                        ly = 0.0
                        lz = 0.0
                        dpx = 0.0
                        dpy = 0.0
                        dpz = 0.0
                        for m in range(q):
                            idx = m * q + b
                            lm = lu[m]
                            dm = du[m]
                            px = panel_nodes[jp, idx, 0]
                            py = panel_nodes[jp, idx, 1]
                            pz = panel_nodes[jp, idx, 2]
                            lx = lx + lm * px
                            ly = ly + lm * py
                            lz = lz + lm * pz
                            dpx = dpx + dm * px
                            dpy = dpy + dm * py
                            dpz = dpz + dm * pz
                        gx_l[b] = lx
                        gy_l[b] = ly
                        gz_l[b] = lz
                        gx_d[b] = dpx
                        gy_d[b] = dpy
                        gz_d[b] = dpz

                    for b in range(q):
                        c_v[b] = 0.0
                    w_iu = wu[iu]
                    for iv in range(nv):
                        yx = 0.0
                        yy = 0.0
                        yz = 0.0
                        d1x = 0.0
                        d1y = 0.0
                        d1z = 0.0
                        d2x = 0.0
                        d2y = 0.0
                        d2z = 0.0
                        for b in range(q):
                            lb = lv_all[iv, b]
                            db = dv_all[iv, b]
                            yx = yx + lb * gx_l[b]
                            yy = yy + lb * gy_l[b]
                            yz = yz + lb * gz_l[b]
                            d1x = d1x + lb * gx_d[b]
                            d1y = d1y + lb * gy_d[b]
                            d1z = d1z + lb * gz_d[b]
                            d2x = d2x + db * gx_l[b]
                            d2y = d2y + db * gy_l[b]
                            d2z = d2z + db * gz_l[b]
                        cx = d1y * d2z - d1z * d2y
                        cy = d1z * d2x - d1x * d2z
                        cz = d1x * d2y - d1y * d2x
                        jac = math.sqrt(cx * cx + cy * cy + cz * cz)
                        inv_j = (1.0 / jac) if jac > 1e-30 else 0.0
                        if is_complex:
                            eval_kernel_c128_sub(
                                dx=xa - yx,
                                dy=ya - yy,
                                dz=za - yz,
                                nx=cx * inv_j,
                                ny=cy * inv_j,
                                nz=cz * inv_j,
                                kernel_code=2,
                                param=param,
                                beta_dl=beta_dl,
                                gamma_sl=gamma_sl,
                                has_dl=has_dl,
                                has_sl=has_sl,
                                out_val=k_out,
                            )
                        else:
                            eval_kernel_f64_sub(
                                dx=xa - yx,
                                dy=ya - yy,
                                dz=za - yz,
                                nx=cx * inv_j,
                                ny=cy * inv_j,
                                nz=cz * inv_j,
                                kernel_code=kernel_code,
                                param=param,
                                beta_dl=beta_dl,
                                gamma_sl=gamma_sl,
                                has_dl=has_dl,
                                has_sl=has_sl,
                                out_val=k_out,
                            )
                        kw = k_out[0] * (w_iu * wv[iv] * jac)
                        for b in range(q):
                            c_v[b] = c_v[b] + kw * lv_all[iv, b]
                    for m in range(q):
                        lm = lu[m]
                        for b in range(q):
                            col_idx = m * q + b
                            blocks_out[p, a, col_idx] = (
                                blocks_out[p, a, col_idx] + lm * c_v[b]
                            )


@kernel(non_polyhedral=True)
def bbq_rrqr_compress_blocks_kernel(
    tol: Real,
    do_compress: Arr[Fin[n_blocks], np.int32],
    ref_norms: Arr[Fin[n_blocks], Real],
    blocks: Arr[Fin[n_blocks], Fin[n_b], Fin[n_b], T_RC],
    out_ranks: Arr[Fin[n_blocks], np.int32],
    out_u: Arr[Fin[n_blocks], Fin[uv_stride_dim], T_RC],
    out_v: Arr[Fin[n_blocks], Fin[uv_stride_dim], T_RC],
    max_k: Int,
) -> None:
    """Compress near-pair blocks via column-pivoted orthonormal RRQR."""
    for p in Fin[n_blocks]:
        r_buf = local_scratch((n_b, n_b), T_RC)
        q_buf = local_scratch((max_k, n_b), T_RC)
        v_buf = local_scratch((max_k, n_b), T_RC)
        col_n2 = local_scratch((n_b,), Real)
        qvec = local_scratch((n_b,), T_RC)
        vrow = local_scratch((n_b,), T_RC)

        if do_compress[p] == 0 or max_k <= 0:
            out_ranks[p] = -1
        else:
            thresh = tol * ref_norms[p]
            thresh2 = thresh * thresh
            for j in Fin[n_b]:
                col_n2[j] = 0.0
            for r in Fin[n_b]:
                for j in Fin[n_b]:
                    val = blocks[p, r, j]
                    r_buf[r, j] = val
                    col_n2[j] = col_n2[j] + (
                        val.real * val.real + val.imag * val.imag
                    )
            frob2 = 0.0
            for j in Fin[n_b]:
                frob2 = frob2 + col_n2[j]
            if frob2 <= thresh2:
                out_ranks[p] = 0
            else:
                k_found = -1
                for k in range(max_k):
                    piv = 0
                    max_c = col_n2[0]
                    for j in Fin[n_b]:
                        if j > 0 and col_n2[j] > max_c:
                            max_c = col_n2[j]
                            piv = j
                    if max_c <= 1e-300:
                        k_found = k
                        break
                    inv_n = 1.0 / math.sqrt(max_c)
                    for r in Fin[n_b]:
                        qvec[r] = r_buf[r, piv] * inv_n
                    for s in range(k):
                        dot: T_RC = 0.0
                        for r in Fin[n_b]:
                            dot = dot + q_buf[s, r].conjugate() * qvec[r]
                        for r in Fin[n_b]:
                            qvec[r] = qvec[r] - q_buf[s, r] * dot
                    qn2 = 0.0
                    for r in Fin[n_b]:
                        qv = qvec[r]
                        qn2 = qn2 + (qv.real * qv.real + qv.imag * qv.imag)
                    if qn2 <= 1e-300:
                        k_found = k
                        break
                    inv_qn = 1.0 / math.sqrt(qn2)
                    for r in Fin[n_b]:
                        qv = qvec[r] * inv_qn
                        qvec[r] = qv
                        q_buf[k, r] = qv
                    for j in Fin[n_b]:
                        vrow[j] = 0.0
                    for r in Fin[n_b]:
                        qrc = qvec[r].conjugate()
                        for j in Fin[n_b]:
                            vrow[j] = vrow[j] + qrc * r_buf[r, j]
                    for j in Fin[n_b]:
                        v_buf[k, j] = vrow[j]
                    for j in Fin[n_b]:
                        col_n2[j] = 0.0
                    for r in Fin[n_b]:
                        qr = qvec[r]
                        for j in Fin[n_b]:
                            nv = r_buf[r, j] - qr * vrow[j]
                            r_buf[r, j] = nv
                            col_n2[j] = col_n2[j] + (
                                nv.real * nv.real + nv.imag * nv.imag
                            )
                    frob2 = 0.0
                    for j in Fin[n_b]:
                        frob2 = frob2 + col_n2[j]
                    if frob2 <= thresh2:
                        k_found = k + 1
                        break

                if k_found < 0:
                    out_ranks[p] = -1
                else:
                    out_ranks[p] = k_found
                    if k_found > 0:
                        for r in Fin[n_b]:
                            for s in range(k_found):
                                out_u[p, r * k_found + s] = q_buf[s, r]
                        for s in range(k_found):
                            for j in Fin[n_b]:
                                out_v[p, s * n_b + j] = v_buf[s, j]
