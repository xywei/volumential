# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Pure-NumPy/SciPy 3D Laplace, Yukawa, and Helmholtz far-field evaluator (pg=1..3)."""

from __future__ import annotations

import time

import numpy as np

from volumential.fmm.adaptive_native_fmm import (
    AdaptiveKernelKind,
    AdaptiveTree,
    _build_3d_cone_plans,
    _build_m2l_3d_ops_cached,
    _build_octant_m2m_matrix_cached,
    _eval_reduced_bessel_i_np,
    _eval_reduced_bessel_k_np,
    _eval_schmidt_solid_harmonics_np,
    _schmidt_diff_csr,
    _schmidt_mode_parities,
)
from volumential.fmm.classical_kernels_native._helm3d_ops import (
    _build_m2l_3d_helm_ops_cached,
    _build_octant_m2m_helm3d_cached,
)
from volumential.fmm.classical_kernels_native._numpy_eval_2d import (
    _apply_csr_np,
    _apply_csr_t_np,
)
from volumential.kernels.special_functions import (
    eval_reduced_bessel_h_3d as _eval_reduced_bessel_h_3d_np,
    eval_reduced_bessel_j_3d as _eval_reduced_bessel_j_3d_np,
)


def _eval_fmm3d_far_np(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    kernel: AdaptiveKernelKind,
    order: int,
    tol: float,
    kappa: float,
    helmholtz_k: complex,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 3D Laplace/Yukawa/Helmholtz far-field (Lists 2/3/4, ``pg=1..3``)."""
    p = int(order)
    n_sh = (p + 1) ** 2
    is_helm = kernel == "helmholtz"
    is_yuk = kernel == "yukawa"
    dt = np.complex128 if is_helm else np.float64
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    mp = np.zeros((tree.n_boxes, nd, n_sh), dtype=dt)
    loc = np.zeros((tree.n_boxes, nd, n_sh), dtype=dt)
    ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = _schmidt_diff_csr(p)
    pars = _schmidt_mode_parities(p)
    sx, sy, sz = tree.src_soa[0], tree.src_soa[1], tree.src_soa[2]
    tx, ty, tz = tree.tgt_soa[0], tree.tgt_soa[1], tree.tgt_soa[2]
    cone_plans = _build_3d_cone_plans(tree)

    def _fn_rad(pmax: int, r_phys: np.ndarray) -> np.ndarray:
        if is_helm:
            return _eval_reduced_bessel_j_3d_np(pmax, helmholtz_k * r_phys)
        if is_yuk:
            return _eval_reduced_bessel_i_np(pmax, kappa * r_phys)
        return np.ones((r_phys.shape[0], pmax + 1), dtype=np.float64)

    def _gn_rad(pmax: int, r_phys: np.ndarray) -> np.ndarray:
        if is_helm:
            return _eval_reduced_bessel_h_3d_np(pmax, helmholtz_k * r_phys)
        if is_yuk:
            return _eval_reduced_bessel_k_np(pmax, kappa * r_phys)
        return np.ones((r_phys.shape[0], pmax + 1), dtype=np.float64)

    # 1. P2M
    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_h = 1.0 / hb
        dx = sx[s0:s1] - tree.centers[bi, 0]
        dy = sy[s0:s1] - tree.centers[bi, 1]
        dz = sz[s0:s1] - tree.centers[bi, 2]
        xh, yh, zh = dx * inv_h, dy * inv_h, dz * inv_h
        h_sh = _eval_schmidt_solid_harmonics_np(p, xh, yh, zh, 0.0)
        fn = _fn_rad(
            p + (1 if d_soa is not None else 0), np.sqrt(dx * dx + dy * dy + dz * dz)
        )
        r_sh = h_sh.astype(dt, copy=True)
        for n in range(p + 1):
            r_sh[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
        if q_soa is not None:
            mp[bi] += q_soa[:, s0:s1] @ r_sh
        if d_soa is not None:
            dhx = _apply_csr_np(ox, cx_d, vx, h_sh)
            dhy = _apply_csr_np(oy, cy_d, vy, h_sh)
            dhz = _apply_csr_np(oz, cz_d, vz, h_sh)
            g2 = (
                (-((helmholtz_k * hb) ** 2))
                if is_helm
                else ((kappa * hb) ** 2 if is_yuk else 0.0)
            )
            dr_x = dhx.astype(dt, copy=True)
            dr_y = dhy.astype(dt, copy=True)
            dr_z = dhz.astype(dt, copy=True)
            for n in range(p + 1):
                sl = slice(n * n, (n + 1) ** 2)
                dr_x[:, sl] *= fn[:, n : n + 1]
                dr_y[:, sl] *= fn[:, n : n + 1]
                dr_z[:, sl] *= fn[:, n : n + 1]
                if is_helm or is_yuk:
                    rf = (g2 / float(2 * n + 3)) * fn[:, n + 1 : n + 2]
                    dr_x[:, sl] += (rf * xh[:, None]) * h_sh[:, sl]
                    dr_y[:, sl] += (rf * yh[:, None]) * h_sh[:, sl]
                    dr_z[:, sl] += (rf * zh[:, None]) * h_sh[:, sl]
            mp[bi] += inv_h * (
                d_soa[:, 0, s0:s1] @ dr_x
                + d_soa[:, 1, s0:s1] @ dr_y
                + d_soa[:, 2, s0:s1] @ dr_z
            )
    t1 = time.perf_counter()

    # 2. M2M
    for lv in range(tree.max_depth - 1, 1, -1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        h_c = tree.root_extent / float(1 << (lv + 1))
        if is_helm:
            kh_c = helmholtz_k * h_c
            t_r, t_i = _build_octant_m2m_helm3d_cached(
                p, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}")
            )
            t_mat = t_r + 1j * t_i
        else:
            g_c = 0.0 if not is_yuk else float(f"{kappa * h_c:.12g}")
            t_mat = _build_octant_m2m_matrix_cached(p, g_c)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for q in range(8):
                c = int(tree.children[bi, q])
                if c < 0 or tree.src_end[c] <= tree.src_start[c]:
                    continue
                neg_mask = q ^ 7
                bits = pars & neg_mask
                sgn = np.where(
                    (((bits & 1) ^ ((bits >> 1) & 1) ^ ((bits >> 2) & 1)) != 0),
                    -1.0,
                    1.0,
                )
                mp[bi] += ((mp[c] * sgn[None, :]) @ t_mat.T) * sgn[None, :]
    t2 = time.perf_counter()

    # 3. List-2 M2L (6-cone plane-wave)
    def _rot_sh(
        w_packed: np.ndarray, deg_meta: np.ndarray, arr: np.ndarray
    ) -> np.ndarray:
        out = np.zeros_like(arr)
        for n in range(p + 1):
            s0_n, w_n = n * n, 2 * n + 1
            out[..., s0_n : s0_n + w_n] = (
                arr[..., s0_n : s0_n + w_n] @ w_packed[s0_n : s0_n + w_n, :w_n].T
            )
        return out

    for plan in cone_plans:
        h_lv = tree.root_extent / float(1 << plan.level)
        inv_h = 1.0 / h_lv
        if is_helm:
            kh_lv = helmholtz_k * h_lv
            ops_h = _build_m2l_3d_helm_ops_cached(
                p, float(f"{kh_lv.real:.12g}"), float(f"{kh_lv.imag:.12g}"), tol
            )
            rad_e = ops_h.rad_even_re + 1j * ops_h.rad_even_im
            rad_o = ops_h.rad_odd_re + 1j * ops_h.rad_odd_im
            rad_e2l = ops_h.rad_e2l_re + 1j * ops_h.rad_e2l_im
            for ax in range(3):
                entry = plan.axes[ax]
                if entry is None:
                    continue
                act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
                w_fwd = (
                    None if ax == 0 else (ops_h.w_z2y if ax == 1 else ops_h.w_z2x)
                )
                w_bwd = (
                    None if ax == 0 else (ops_h.w_y2z if ax == 1 else ops_h.w_x2z)
                )
                n_exp = ops_h.mode_counts[ax]
                ep = np.zeros((act_s.size, nd, 2 * n_exp), dtype=np.complex128)
                en = np.zeros((act_s.size, nd, 2 * n_exp), dtype=np.complex128)
                aev, aod = ops_h.az_even[ax], ops_h.az_odd[ax]
                az_w = ops_h.az_w_re[ax] + 1j * ops_h.az_w_im[ax]
                rm = ops_h.ring_of_mode[ax]
                for si, sb in enumerate(act_s):
                    ms = mp[int(sb)]
                    if w_fwd is not None:
                        ms = _rot_sh(w_fwd, ops_h.deg_meta, ms)
                    ev = np.einsum("dck,clk->dcl", ms[:, ops_h.rad_even_col], rad_e)
                    od = np.einsum("dck,clk->dcl", ms[:, ops_h.rad_odd_col], rad_o)
                    up_c, dn_c = ev + od, ev - od
                    peu = np.einsum(
                        "mc,dcm->dm", aev, up_c[:, : ops_h.n_ch_even, rm]
                    )
                    pou = np.einsum(
                        "mc,dcm->dm", aod, up_c[:, ops_h.n_ch_even :, rm]
                    )
                    ped = np.einsum(
                        "mc,dcm->dm", aev, dn_c[:, : ops_h.n_ch_even, rm]
                    )
                    pod = np.einsum(
                        "mc,dcm->dm", aod, dn_c[:, ops_h.n_ch_even :, rm]
                    )
                    ep[si, :, :n_exp] = peu + pou
                    ep[si, :, n_exp:] = peu - pou
                    en[si, :, :n_exp] = ped + pod
                    en[si, :, n_exp:] = ped - pod

                sp_p = ops_h.shift_pos_re[2 * ax] + 1j * ops_h.shift_pos_im[2 * ax]
                sp_n = ops_h.shift_neg_re[2 * ax] + 1j * ops_h.shift_neg_im[2 * ax]
                sn_p = (
                    ops_h.shift_pos_re[2 * ax + 1]
                    + 1j * ops_h.shift_pos_im[2 * ax + 1]
                )
                sn_n = (
                    ops_h.shift_neg_re[2 * ax + 1]
                    + 1j * ops_h.shift_neg_im[2 * ax + 1]
                )
                for ti, tb in enumerate(act_t):
                    ap = np.zeros((nd, 2 * n_exp), dtype=np.complex128)
                    an = np.zeros((nd, 2 * n_exp), dtype=np.complex128)
                    for k in range(int(ps[ti]), int(ps[ti + 1])):
                        si, cid = int(psi[k]), int(pci[k])
                        ap[:, :n_exp] += ep[si, :, :n_exp] * sp_p[cid][None, :]
                        ap[:, n_exp:] += ep[si, :, n_exp:] * sp_n[cid][None, :]
                    for k in range(int(ns_a[ti]), int(ns_a[ti + 1])):
                        si, cid = int(nsi[k]), int(nci[k])
                        an[:, :n_exp] += en[si, :, :n_exp] * sn_p[cid][None, :]
                        an[:, n_exp:] += en[si, :, n_exp:] * sn_n[cid][None, :]
                    cp_c = np.zeros(
                        (nd, ops_h.n_ch, ops_h.n_lam), dtype=np.complex128
                    )
                    cn_c = np.zeros(
                        (nd, ops_h.n_ch, ops_h.n_lam), dtype=np.complex128
                    )
                    wpev = (ap[:, :n_exp] + ap[:, n_exp:]) * az_w[None, :]
                    wpod = (ap[:, :n_exp] - ap[:, n_exp:]) * az_w[None, :]
                    wnev = (an[:, :n_exp] + an[:, n_exp:]) * az_w[None, :]
                    wnod = (an[:, :n_exp] - an[:, n_exp:]) * az_w[None, :]
                    for j in range(ops_h.n_lam):
                        p0, p1 = (
                            int(ops_h.ring_starts[ax][j]),
                            int(ops_h.ring_starts[ax][j + 1]),
                        )
                        cp_c[:, : ops_h.n_ch_even, j] = wpev[:, p0:p1] @ aev[p0:p1]
                        cp_c[:, ops_h.n_ch_even :, j] = wpod[:, p0:p1] @ aod[p0:p1]
                        cn_c[:, : ops_h.n_ch_even, j] = wnev[:, p0:p1] @ aev[p0:p1]
                        cn_c[:, ops_h.n_ch_even :, j] = wnod[:, p0:p1] @ aod[p0:p1]
                    l_box = inv_h * np.sum(
                        (
                            cp_c[:, ops_h.sh_to_ch, :]
                            + ops_h.sh_z_par[None, :, None]
                            * cn_c[:, ops_h.sh_to_ch, :]
                        )
                        * rad_e2l[None, :, :],
                        axis=2,
                    )
                    if w_bwd is not None:
                        l_box = _rot_sh(w_bwd, ops_h.deg_meta, l_box)
                    loc[int(tb)] += l_box
        else:
            g_k = 0.0 if not is_yuk else float(f"{kappa * h_lv:.12g}")
            ops = _build_m2l_3d_ops_cached(p, g_k, tol)
            for ax in range(3):
                entry = plan.axes[ax]
                if entry is None:
                    continue
                act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
                w_fwd = None if ax == 0 else (ops.w_z2y if ax == 1 else ops.w_z2x)
                w_bwd = None if ax == 0 else (ops.w_y2z if ax == 1 else ops.w_x2z)
                n_exp = ops.mode_counts[ax]
                ep = np.zeros((act_s.size, nd, n_exp), dtype=np.complex128)
                en = np.zeros((act_s.size, nd, n_exp), dtype=np.complex128)
                rm = ops.ring_of_mode[ax]
                a_re, a_im, a_adj = (
                    ops.az_m2e_re[ax],
                    ops.az_m2e_im[ax],
                    ops.az_e2l[ax],
                )
                for si, sb in enumerate(act_s):
                    ms = mp[int(sb)]
                    if w_fwd is not None:
                        ms = _rot_sh(w_fwd, ops.deg_meta, ms)
                    ev = np.einsum(
                        "dck,clk->dcl", ms[:, ops.rad_even_col], ops.rad_even_val
                    )
                    od = np.einsum(
                        "dck,clk->dcl", ms[:, ops.rad_odd_col], ops.rad_odd_val
                    )
                    up_c, dn_c = ev + od, ev - od
                    ep[si] = np.einsum(
                        "mc,dcm->dm", a_re, up_c[:, : ops.n_ch_re, rm]
                    ) + 1j * np.einsum(
                        "mc,dcm->dm", a_im, up_c[:, ops.n_ch_re :, rm]
                    )
                    en[si] = np.einsum(
                        "mc,dcm->dm", a_re, dn_c[:, : ops.n_ch_re, rm]
                    ) + 1j * np.einsum(
                        "mc,dcm->dm", a_im, dn_c[:, ops.n_ch_re :, rm]
                    )
                sp_c = ops.shift_re[2 * ax] + 1j * ops.shift_im[2 * ax]
                sn_c = ops.shift_re[2 * ax + 1] + 1j * ops.shift_im[2 * ax + 1]
                for ti, tb in enumerate(act_t):
                    ap = np.zeros((nd, n_exp), dtype=np.complex128)
                    an = np.zeros((nd, n_exp), dtype=np.complex128)
                    for k in range(int(ps[ti]), int(ps[ti + 1])):
                        ap += ep[int(psi[k])] * sp_c[int(pci[k])][None, :]
                    for k in range(int(ns_a[ti]), int(ns_a[ti + 1])):
                        an += en[int(nsi[k])] * sn_c[int(nci[k])][None, :]
                    cp_c = np.zeros((nd, ops.n_ch, ops.n_lam), dtype=np.float64)
                    cn_c = np.zeros((nd, ops.n_ch, ops.n_lam), dtype=np.float64)
                    for j in range(ops.n_lam):
                        p0, p1 = (
                            int(ops.ring_starts[ax][j]),
                            int(ops.ring_starts[ax][j + 1]),
                        )
                        cp_c[:, : ops.n_ch_re, j] = (
                            np.real(ap[:, p0:p1]) @ a_adj[p0:p1, : ops.n_ch_re]
                        )
                        cp_c[:, ops.n_ch_re :, j] = (
                            np.imag(ap[:, p0:p1]) @ a_adj[p0:p1, ops.n_ch_re :]
                        )
                        cn_c[:, : ops.n_ch_re, j] = (
                            np.real(an[:, p0:p1]) @ a_adj[p0:p1, : ops.n_ch_re]
                        )
                        cn_c[:, ops.n_ch_re :, j] = (
                            np.imag(an[:, p0:p1]) @ a_adj[p0:p1, ops.n_ch_re :]
                        )
                    l_box = inv_h * np.sum(
                        (
                            cp_c[:, ops.sh_to_ch, :]
                            + ops.sh_z_par[None, :, None] * cn_c[:, ops.sh_to_ch, :]
                        )
                        * ops.rad_e2l_val[None, :, :],
                        axis=2,
                    )
                    if w_bwd is not None:
                        l_box = _rot_sh(w_bwd, ops.deg_meta, l_box)
                    loc[int(tb)] += l_box
    t3 = time.perf_counter()

    # 4. List-3 M2P (pg = 1, 2, 3)
    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        for ki_i in range(ls, le):
            s = int(tree.list3_boxes[ki_i])
            hs = tree.root_extent / float(1 << int(tree.level[s]))
            inv_hs = 1.0 / hs
            dx = tx[t0_b:t1_b] - tree.centers[s, 0]
            dy = ty[t0_b:t1_b] - tree.centers[s, 1]
            dz = tz[t0_b:t1_b] - tree.centers[s, 2]
            r_phys = np.sqrt(dx * dx + dy * dy + dz * dz)
            r = r_phys * inv_hs
            inv_r = 1.0 / r
            ux, uy, uz = (
                (dx * inv_hs) * inv_r,
                (dy * inv_hs) * inv_r,
                (dz * inv_hs) * inv_r,
            )
            h_sh = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
            gn = _gn_rad(p + (pg - 1), r_phys)
            if pg >= 2:
                dhx = _apply_csr_np(ox, cx_d, vx, h_sh)
                dhy = _apply_csr_np(oy, cy_d, vy, h_sh)
                dhz = _apply_csr_np(oz, cz_d, vz, h_sh)
            if pg == 3:
                dhxx = _apply_csr_np(ox, cx_d, vx, dhx)
                dhxy = _apply_csr_np(oy, cy_d, vy, dhx)
                dhxz = _apply_csr_np(oz, cz_d, vz, dhx)
                dhyy = _apply_csr_np(oy, cy_d, vy, dhy)
                dhyz = _apply_csr_np(oz, cz_d, vz, dhy)
                dhzz = _apply_csr_np(oz, cz_d, vz, dhz)
            sm = mp[s]
            fac_p = scale * inv_hs
            fac_g = fac_p * inv_hs
            fac_h = fac_g * inv_hs
            rp = inv_r.copy()
            for n in range(p + 1):
                sl = slice(n * n, (n + 1) ** 2)
                gn_n = gn[:, n]
                sh_n = sm[:, sl] @ h_sh[:, sl].T
                pot[:, t0_b:t1_b] += fac_p * (sh_n * (gn_n * rp)[None, :])
                rp_g = rp * inv_r
                if grad is not None:
                    c1 = -(2 * n + 1) * gn[:, n + 1]
                    sdx = sm[:, sl] @ dhx[:, sl].T
                    sdy = sm[:, sl] @ dhy[:, sl].T
                    sdz = sm[:, sl] @ dhz[:, sl].T
                    grad[:, 0, t0_b:t1_b] += (
                        fac_g
                        * rp_g[None, :]
                        * (gn_n[None, :] * sdx + (c1 * ux)[None, :] * sh_n)
                    )
                    grad[:, 1, t0_b:t1_b] += (
                        fac_g
                        * rp_g[None, :]
                        * (gn_n[None, :] * sdy + (c1 * uy)[None, :] * sh_n)
                    )
                    grad[:, 2, t0_b:t1_b] += (
                        fac_g
                        * rp_g[None, :]
                        * (gn_n[None, :] * sdz + (c1 * uz)[None, :] * sh_n)
                    )
                if hess is not None:
                    rp_h = rp_g * inv_r
                    c1 = -(2 * n + 1) * gn[:, n + 1]
                    c2 = ((2 * n + 1) * (2 * n + 3)) * gn[:, n + 2]
                    hess[:, 0, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhxx[:, sl].T)
                            + c1[None, :] * (2.0 * ux[None, :] * sdx + sh_n)
                            + (c2 * ux * ux)[None, :] * sh_n
                        )
                    )
                    hess[:, 1, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhxy[:, sl].T)
                            + c1[None, :] * (ux[None, :] * sdy + uy[None, :] * sdx)
                            + (c2 * ux * uy)[None, :] * sh_n
                        )
                    )
                    hess[:, 2, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhxz[:, sl].T)
                            + c1[None, :] * (ux[None, :] * sdz + uz[None, :] * sdx)
                            + (c2 * ux * uz)[None, :] * sh_n
                        )
                    )
                    hess[:, 3, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhyy[:, sl].T)
                            + c1[None, :] * (2.0 * uy[None, :] * sdy + sh_n)
                            + (c2 * uy * uy)[None, :] * sh_n
                        )
                    )
                    hess[:, 4, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhyz[:, sl].T)
                            + c1[None, :] * (uy[None, :] * sdz + uz[None, :] * sdy)
                            + (c2 * uy * uz)[None, :] * sh_n
                        )
                    )
                    hess[:, 5, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhzz[:, sl].T)
                            + c1[None, :] * (2.0 * uz[None, :] * sdz + sh_n)
                            + (c2 * uz * uz)[None, :] * sh_n
                        )
                    )
                rp = rp_g
    t4 = time.perf_counter()

    # 5. List-4 P2L
    for bi in range(tree.n_boxes):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_hb = 1.0 / hb
        for ki_i in range(ls, le):
            s = int(tree.list4_boxes[ki_i])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            dx = sx[s0:s1] - tree.centers[bi, 0]
            dy = sy[s0:s1] - tree.centers[bi, 1]
            dz = sz[s0:s1] - tree.centers[bi, 2]
            r_phys = np.sqrt(dx * dx + dy * dy + dz * dz)
            r = r_phys * inv_hb
            inv_r = 1.0 / r
            ux, uy, uz = (
                (dx * inv_hb) * inv_r,
                (dy * inv_hb) * inv_r,
                (dz * inv_hb) * inv_r,
            )
            h_sh = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
            gn = _gn_rad(p + (1 if d_soa is not None else 0), r_phys)
            if d_soa is not None:
                dhx = _apply_csr_np(ox, cx_d, vx, h_sh)
                dhy = _apply_csr_np(oy, cy_d, vy, h_sh)
                dhz = _apply_csr_np(oz, cz_d, vz, h_sh)
            rp = inv_r.copy()
            for n in range(p + 1):
                sl = slice(n * n, (n + 1) ** 2)
                gn_n = gn[:, n]
                if q_soa is not None:
                    loc[bi, :, sl] += (
                        q_soa[:, s0:s1] * (inv_hb * gn_n * rp)[None, :]
                    ) @ h_sh[:, sl]
                rp_g = rp * inv_r
                if d_soa is not None:
                    ih2 = inv_hb * inv_hb
                    dpx, dpy, dpz = (
                        d_soa[:, 0, s0:s1] * ih2,
                        d_soa[:, 1, s0:s1] * ih2,
                        d_soa[:, 2, s0:s1] * ih2,
                    )
                    ddotu = dpx * ux[None, :] + dpy * uy[None, :] + dpz * uz[None, :]
                    w_dh = (gn_n * rp_g)[None, :]
                    w_dr = (-(2 * n + 1) * gn[:, n + 1] * rp_g)[None, :] * ddotu
                    loc[bi, :, sl] += (
                        (dpx * w_dh) @ dhx[:, sl]
                        + (dpy * w_dh) @ dhy[:, sl]
                        + (dpz * w_dh) @ dhz[:, sl]
                        + w_dr @ h_sh[:, sl]
                    )
                rp = rp_g
    t5 = time.perf_counter()

    # 6. L2L
    for lv in range(2, tree.max_depth):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        h_c = tree.root_extent / float(1 << (lv + 1))
        if is_helm:
            kh_c = helmholtz_k * h_c
            t_r, t_i = _build_octant_m2m_helm3d_cached(
                p, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}")
            )
            t_mat = t_r + 1j * t_i
        else:
            g_c = 0.0 if not is_yuk else float(f"{kappa * h_c:.12g}")
            t_mat = _build_octant_m2m_matrix_cached(p, g_c)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for q in range(8):
                c = int(tree.children[bi, q])
                if c < 0 or tree.tgt_end[c] <= tree.tgt_start[c]:
                    continue
                neg_mask = q ^ 7
                bits = pars & neg_mask
                sgn = np.where(
                    (((bits & 1) ^ ((bits >> 1) & 1) ^ ((bits >> 2) & 1)) != 0),
                    -1.0,
                    1.0,
                )
                loc[c] += ((loc[bi] * sgn[None, :]) @ t_mat) * sgn[None, :]
    t6 = time.perf_counter()

    # 7. L2P (pg = 1, 2, 3)
    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_h = 1.0 / hb
        sc_g = scale * inv_h
        sc_h = sc_g * inv_h
        dx = tx[t0_b:t1_b] - tree.centers[bi, 0]
        dy = ty[t0_b:t1_b] - tree.centers[bi, 1]
        dz = tz[t0_b:t1_b] - tree.centers[bi, 2]
        xh, yh, zh = dx * inv_h, dy * inv_h, dz * inv_h
        h_sh = _eval_schmidt_solid_harmonics_np(p, xh, yh, zh, 0.0)
        tl = loc[bi]
        if not is_yuk and not is_helm:
            pot[:, t0_b:t1_b] += scale * (tl @ h_sh.T)
            if grad is not None:
                lx = _apply_csr_t_np(ox, cx_d, vx, tl)
                ly = _apply_csr_t_np(oy, cy_d, vy, tl)
                lz = _apply_csr_t_np(oz, cz_d, vz, tl)
                grad[:, 0, t0_b:t1_b] += sc_g * (lx @ h_sh.T)
                grad[:, 1, t0_b:t1_b] += sc_g * (ly @ h_sh.T)
                grad[:, 2, t0_b:t1_b] += sc_g * (lz @ h_sh.T)
                if hess is not None:
                    hess[:, 0, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(ox, cx_d, vx, lx) @ h_sh.T
                    )
                    hess[:, 1, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(oy, cy_d, vy, lx) @ h_sh.T
                    )
                    hess[:, 2, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(oz, cz_d, vz, lx) @ h_sh.T
                    )
                    hess[:, 3, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(oy, cy_d, vy, ly) @ h_sh.T
                    )
                    hess[:, 4, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(oz, cz_d, vz, ly) @ h_sh.T
                    )
                    hess[:, 5, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(oz, cz_d, vz, lz) @ h_sh.T
                    )
            continue

        fn = _fn_rad(p + (pg - 1), np.sqrt(dx * dx + dy * dy + dz * dz))
        g2 = (-((helmholtz_k * hb) ** 2)) if is_helm else ((kappa * hb) ** 2)
        g4 = g2 * g2
        if pg >= 2:
            dhx = _apply_csr_np(ox, cx_d, vx, h_sh)
            dhy = _apply_csr_np(oy, cy_d, vy, h_sh)
            dhz = _apply_csr_np(oz, cz_d, vz, h_sh)
        if pg == 3:
            dhxx = _apply_csr_np(ox, cx_d, vx, dhx)
            dhxy = _apply_csr_np(oy, cy_d, vy, dhx)
            dhxz = _apply_csr_np(oz, cz_d, vz, dhx)
            dhyy = _apply_csr_np(oy, cy_d, vy, dhy)
            dhyz = _apply_csr_np(oz, cz_d, vz, dhy)
            dhzz = _apply_csr_np(oz, cz_d, vz, dhz)
        for n in range(p + 1):
            sl = slice(n * n, (n + 1) ** 2)
            fn_n = fn[:, n]
            sh_n = tl[:, sl] @ h_sh[:, sl].T
            pot[:, t0_b:t1_b] += scale * (fn_n[None, :] * sh_n)
            if grad is not None:
                c1 = (g2 / float(2 * n + 3)) * fn[:, n + 1]
                sdx = tl[:, sl] @ dhx[:, sl].T
                sdy = tl[:, sl] @ dhy[:, sl].T
                sdz = tl[:, sl] @ dhz[:, sl].T
                grad[:, 0, t0_b:t1_b] += sc_g * (
                    fn_n[None, :] * sdx + (c1 * xh)[None, :] * sh_n
                )
                grad[:, 1, t0_b:t1_b] += sc_g * (
                    fn_n[None, :] * sdy + (c1 * yh)[None, :] * sh_n
                )
                grad[:, 2, t0_b:t1_b] += sc_g * (
                    fn_n[None, :] * sdz + (c1 * zh)[None, :] * sh_n
                )
            if hess is not None:
                c1 = (g2 / float(2 * n + 3)) * fn[:, n + 1]
                c2 = (g4 / float((2 * n + 3) * (2 * n + 5))) * fn[:, n + 2]
                hess[:, 0, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhxx[:, sl].T)
                    + c1[None, :] * (2.0 * xh[None, :] * sdx + sh_n)
                    + (c2 * xh * xh)[None, :] * sh_n
                )
                hess[:, 1, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhxy[:, sl].T)
                    + c1[None, :] * (xh[None, :] * sdy + yh[None, :] * sdx)
                    + (c2 * xh * yh)[None, :] * sh_n
                )
                hess[:, 2, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhxz[:, sl].T)
                    + c1[None, :] * (xh[None, :] * sdz + zh[None, :] * sdx)
                    + (c2 * xh * zh)[None, :] * sh_n
                )
                hess[:, 3, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhyy[:, sl].T)
                    + c1[None, :] * (2.0 * yh[None, :] * sdy + sh_n)
                    + (c2 * yh * yh)[None, :] * sh_n
                )
                hess[:, 4, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhyz[:, sl].T)
                    + c1[None, :] * (yh[None, :] * sdz + zh[None, :] * sdy)
                    + (c2 * yh * zh)[None, :] * sh_n
                )
                hess[:, 5, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhzz[:, sl].T)
                    + c1[None, :] * (2.0 * zh[None, :] * sdz + sh_n)
                    + (c2 * zh * zh)[None, :] * sh_n
                )
    t7 = time.perf_counter()
    return {
        "p2m_s": t1 - t0,
        "m2m_s": t2 - t1,
        "m2l_s": t3 - t2,
        "list3_s": t4 - t3,
        "list4_s": t5 - t4,
        "l2l_s": t6 - t5,
        "l2p_s": t7 - t6,
    }
