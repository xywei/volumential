# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Pure-NumPy/SciPy 3D Laplace, Yukawa, and Helmholtz far-field evaluator (pg=1..3)."""

from __future__ import annotations

import time
from typing import Any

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


_HESS_3D_PAIRS: tuple[tuple[int, int], ...] = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def _rot_sh_np(p: int, w_packed: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """Apply block-diagonal Wigner axis rotation to ``(..., (p+1)^2)`` coefficients."""
    out = np.zeros_like(arr)
    for n in range(p + 1):
        s0, w = n * n, 2 * n + 1
        out[..., s0 : s0 + w] = arr[..., s0 : s0 + w] @ w_packed[s0 : s0 + w, :w].T
    return out


def _m2l_3d_axis_np(
    p: int, ax: int, nd: int, inv_h: float, is_helm: bool, ops: Any,
    entry: tuple[np.ndarray, ...], mp: np.ndarray, loc: np.ndarray,
) -> None:
    """Run one 3D real or Helmholtz 6-cone M2L axis-pair in pure NumPy."""
    act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
    w_fwd = None if ax == 0 else (ops.w_z2y if ax == 1 else ops.w_z2x)
    w_bwd = None if ax == 0 else (ops.w_y2z if ax == 1 else ops.w_x2z)
    n_exp, rm = ops.mode_counts[ax], ops.ring_of_mode[ax]
    if is_helm:
        rad_e, rad_o = ops.rad_even_re + 1j * ops.rad_even_im, ops.rad_odd_re + 1j * ops.rad_odd_im
        rad_e2l = ops.rad_e2l_re + 1j * ops.rad_e2l_im
        aev, aod, az_w = ops.az_even[ax], ops.az_odd[ax], ops.az_w_re[ax] + 1j * ops.az_w_im[ax]
        ep = np.zeros((act_s.size, nd, 2 * n_exp), dtype=np.complex128)
        en = np.zeros_like(ep)
        for si, sb in enumerate(act_s):
            ms = mp[int(sb)] if w_fwd is None else _rot_sh_np(p, w_fwd, mp[int(sb)])
            ev, od = np.einsum("dck,clk->dcl", ms[:, ops.rad_even_col], rad_e), np.einsum("dck,clk->dcl", ms[:, ops.rad_odd_col], rad_o)
            up_c, dn_c = ev + od, ev - od
            peu, pou = np.einsum("mc,dcm->dm", aev, up_c[:, : ops.n_ch_even, rm]), np.einsum("mc,dcm->dm", aod, up_c[:, ops.n_ch_even :, rm])
            ped, pod = np.einsum("mc,dcm->dm", aev, dn_c[:, : ops.n_ch_even, rm]), np.einsum("mc,dcm->dm", aod, dn_c[:, ops.n_ch_even :, rm])
            ep[si, :, :n_exp], ep[si, :, n_exp:] = peu + pou, peu - pou
            en[si, :, :n_exp], en[si, :, n_exp:] = ped + pod, ped - pod
        sp_p, sp_n = ops.shift_pos_re[2 * ax] + 1j * ops.shift_pos_im[2 * ax], ops.shift_neg_re[2 * ax] + 1j * ops.shift_neg_im[2 * ax]
        sn_p, sn_n = ops.shift_pos_re[2 * ax + 1] + 1j * ops.shift_pos_im[2 * ax + 1], ops.shift_neg_re[2 * ax + 1] + 1j * ops.shift_neg_im[2 * ax + 1]
        for ti, tb in enumerate(act_t):
            ap, an = np.zeros((nd, 2 * n_exp), dtype=np.complex128), np.zeros((nd, 2 * n_exp), dtype=np.complex128)
            for k in range(int(ps[ti]), int(ps[ti + 1])):
                si, cid = int(psi[k]), int(pci[k])
                ap[:, :n_exp] += ep[si, :, :n_exp] * sp_p[cid][None, :]
                ap[:, n_exp:] += ep[si, :, n_exp:] * sp_n[cid][None, :]
            for k in range(int(ns_a[ti]), int(ns_a[ti + 1])):
                si, cid = int(nsi[k]), int(nci[k])
                an[:, :n_exp] += en[si, :, :n_exp] * sn_p[cid][None, :]
                an[:, n_exp:] += en[si, :, n_exp:] * sn_n[cid][None, :]
            cp_c, cn_c = np.zeros((nd, ops.n_ch, ops.n_lam), dtype=np.complex128), np.zeros((nd, ops.n_ch, ops.n_lam), dtype=np.complex128)
            wpev, wpod = (ap[:, :n_exp] + ap[:, n_exp:]) * az_w[None, :], (ap[:, :n_exp] - ap[:, n_exp:]) * az_w[None, :]
            wnev, wnod = (an[:, :n_exp] + an[:, n_exp:]) * az_w[None, :], (an[:, :n_exp] - an[:, n_exp:]) * az_w[None, :]
            for j in range(ops.n_lam):
                p0, p1 = int(ops.ring_starts[ax][j]), int(ops.ring_starts[ax][j + 1])
                cp_c[:, : ops.n_ch_even, j], cp_c[:, ops.n_ch_even :, j] = wpev[:, p0:p1] @ aev[p0:p1], wpod[:, p0:p1] @ aod[p0:p1]
                cn_c[:, : ops.n_ch_even, j], cn_c[:, ops.n_ch_even :, j] = wnev[:, p0:p1] @ aev[p0:p1], wnod[:, p0:p1] @ aod[p0:p1]
            l_box = inv_h * np.sum((cp_c[:, ops.sh_to_ch, :] + ops.sh_z_par[None, :, None] * cn_c[:, ops.sh_to_ch, :]) * rad_e2l[None, :, :], axis=2)
            loc[int(tb)] += l_box if w_bwd is None else _rot_sh_np(p, w_bwd, l_box)
        return

    a_re, a_im, a_adj = ops.az_m2e_re[ax], ops.az_m2e_im[ax], ops.az_e2l[ax]
    ep, en = np.zeros((act_s.size, nd, n_exp), dtype=np.complex128), np.zeros((act_s.size, nd, n_exp), dtype=np.complex128)
    for si, sb in enumerate(act_s):
        ms = mp[int(sb)] if w_fwd is None else _rot_sh_np(p, w_fwd, mp[int(sb)])
        ev, od = np.einsum("dck,clk->dcl", ms[:, ops.rad_even_col], ops.rad_even_val), np.einsum("dck,clk->dcl", ms[:, ops.rad_odd_col], ops.rad_odd_val)
        up_c, dn_c = ev + od, ev - od
        ep[si] = np.einsum("mc,dcm->dm", a_re, up_c[:, : ops.n_ch_re, rm]) + 1j * np.einsum("mc,dcm->dm", a_im, up_c[:, ops.n_ch_re :, rm])
        en[si] = np.einsum("mc,dcm->dm", a_re, dn_c[:, : ops.n_ch_re, rm]) + 1j * np.einsum("mc,dcm->dm", a_im, dn_c[:, ops.n_ch_re :, rm])
    sp_c, sn_c = ops.shift_re[2 * ax] + 1j * ops.shift_im[2 * ax], ops.shift_re[2 * ax + 1] + 1j * ops.shift_im[2 * ax + 1]
    for ti, tb in enumerate(act_t):
        ap, an = np.zeros((nd, n_exp), dtype=np.complex128), np.zeros((nd, n_exp), dtype=np.complex128)
        for k in range(int(ps[ti]), int(ps[ti + 1])):
            ap += ep[int(psi[k])] * sp_c[int(pci[k])][None, :]
        for k in range(int(ns_a[ti]), int(ns_a[ti + 1])):
            an += en[int(nsi[k])] * sn_c[int(nci[k])][None, :]
        cp_c, cn_c = np.zeros((nd, ops.n_ch, ops.n_lam)), np.zeros((nd, ops.n_ch, ops.n_lam))
        for j in range(ops.n_lam):
            p0, p1 = int(ops.ring_starts[ax][j]), int(ops.ring_starts[ax][j + 1])
            cp_c[:, : ops.n_ch_re, j], cp_c[:, ops.n_ch_re :, j] = np.real(ap[:, p0:p1]) @ a_adj[p0:p1, : ops.n_ch_re], np.imag(ap[:, p0:p1]) @ a_adj[p0:p1, ops.n_ch_re :]
            cn_c[:, : ops.n_ch_re, j], cn_c[:, ops.n_ch_re :, j] = np.real(an[:, p0:p1]) @ a_adj[p0:p1, : ops.n_ch_re], np.imag(an[:, p0:p1]) @ a_adj[p0:p1, ops.n_ch_re :]
        l_box = inv_h * np.sum((cp_c[:, ops.sh_to_ch, :] + ops.sh_z_par[None, :, None] * cn_c[:, ops.sh_to_ch, :]) * ops.rad_e2l_val[None, :, :], axis=2)
        loc[int(tb)] += l_box if w_bwd is None else _rot_sh_np(p, w_bwd, l_box)


def _eval_fmm3d_far_np(
    tree: AdaptiveTree, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *,
    kernel: AdaptiveKernelKind, order: int, tol: float, kappa: float, helmholtz_k: complex,
    scale: float, pg: int, pot: np.ndarray, grad: np.ndarray | None, hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 3D Laplace/Yukawa/Helmholtz far-field (Lists 2/3/4, ``pg=1..3``)."""
    p, n_sh = int(order), (int(order) + 1) ** 2
    is_helm, is_yuk = kernel == "helmholtz", kernel == "yukawa"
    dt = np.complex128 if is_helm else np.float64
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    mp, loc = np.zeros((tree.n_boxes, nd, n_sh), dtype=dt), np.zeros((tree.n_boxes, nd, n_sh), dtype=dt)
    ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = _schmidt_diff_csr(p)
    diff_ops = ((ox, cx_d, vx), (oy, cy_d, vy), (oz, cz_d, vz))
    pars = _schmidt_mode_parities(p)
    oct_sgn = [np.where((((pars & (q ^ 7)) & 1) ^ (((pars & (q ^ 7)) >> 1) & 1) ^ (((pars & (q ^ 7)) >> 2) & 1)) != 0, -1.0, 1.0) for q in range(8)]
    sx, sy, sz = tree.src_soa[0], tree.src_soa[1], tree.src_soa[2]
    tx, ty, tz = tree.tgt_soa[0], tree.tgt_soa[1], tree.tgt_soa[2]
    cone_plans = _build_3d_cone_plans(tree)

    def _rad(pmax: int, r_phys: np.ndarray, *, singular: bool) -> np.ndarray:
        if is_helm:
            return _eval_reduced_bessel_h_3d_np(pmax, helmholtz_k * r_phys) if singular else _eval_reduced_bessel_j_3d_np(pmax, helmholtz_k * r_phys)
        if is_yuk:
            return _eval_reduced_bessel_k_np(pmax, kappa * r_phys) if singular else _eval_reduced_bessel_i_np(pmax, kappa * r_phys)
        return np.ones((r_phys.shape[0], pmax + 1))

    def _oct_mat(lv: int) -> np.ndarray:
        h_c = tree.root_extent / float(1 << (lv + 1))
        if is_helm:
            kh_c = helmholtz_k * h_c
            t_r, t_i = _build_octant_m2m_helm3d_cached(p, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}"))
            return t_r + 1j * t_i
        return _build_octant_m2m_matrix_cached(p, float(f"{kappa * h_c:.12g}") if is_yuk else 0.0)

    def _sh_derivs(h_sh: np.ndarray, need_pg: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
        d1 = [_apply_csr_np(*op, h_sh) for op in diff_ops] if need_pg >= 2 else []
        d2 = [_apply_csr_np(*diff_ops[b], d1[a]) for a, b in _HESS_3D_PAIRS] if need_pg == 3 else []
        return d1, d2

    def _eval_3d_exp(
        coeffs: np.ndarray, h_sh: np.ndarray, d1: list[np.ndarray], d2: list[np.ndarray],
        cu: tuple[np.ndarray, np.ndarray, np.ndarray], rad: np.ndarray, t0_b: int, t1_b: int, *,
        is_local: bool, fp: float, fg: float, fh: float, inv_r: np.ndarray | None = None, g2: Any = 0.0,
    ) -> None:
        rp = np.ones_like(cu[0]) if is_local else inv_r.copy()  # type: ignore[union-attr]
        g4 = g2 * g2
        for n in range(p + 1):
            sl, r0 = slice(n * n, (n + 1) ** 2), rad[:, n]
            sh_n = coeffs[:, sl] @ h_sh[:, sl].T
            pot[:, t0_b:t1_b] += fp * (sh_n * (r0 * rp)[None, :])
            rp_g = rp if is_local else (rp * inv_r)  # type: ignore[operator]
            if grad is not None:
                c1 = ((g2 / float(2 * n + 3)) if is_local else -float(2 * n + 1)) * rad[:, n + 1]
                sd = [coeffs[:, sl] @ d1[a][:, sl].T for a in range(3)]
                for a in range(3):
                    grad[:, a, t0_b:t1_b] += fg * rp_g[None, :] * (r0[None, :] * sd[a] + (c1 * cu[a])[None, :] * sh_n)
            if hess is not None:
                rp_h = rp if is_local else (rp_g * inv_r)  # type: ignore[operator]
                c1 = ((g2 / float(2 * n + 3)) if is_local else -float(2 * n + 1)) * rad[:, n + 1]
                c2 = ((g4 / float((2 * n + 3) * (2 * n + 5))) if is_local else float((2 * n + 1) * (2 * n + 3))) * rad[:, n + 2]
                for hi, (a, b) in enumerate(_HESS_3D_PAIRS):
                    tc1 = (cu[a][None, :] * sd[b] + cu[b][None, :] * sd[a]) + (sh_n if a == b else 0.0)
                    hess[:, hi, t0_b:t1_b] += fh * rp_h[None, :] * (r0[None, :] * (coeffs[:, sl] @ d2[hi][:, sl].T) + c1[None, :] * tc1 + (c2 * cu[a] * cu[b])[None, :] * sh_n)
            rp = rp_g

    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_h = 1.0 / hb
        dx, dy, dz = sx[s0:s1] - tree.centers[bi, 0], sy[s0:s1] - tree.centers[bi, 1], sz[s0:s1] - tree.centers[bi, 2]
        xh, yh, zh = dx * inv_h, dy * inv_h, dz * inv_h
        h_sh = _eval_schmidt_solid_harmonics_np(p, xh, yh, zh, 0.0)
        fn = _rad(p + (1 if d_soa is not None else 0), np.sqrt(dx * dx + dy * dy + dz * dz), singular=False)
        r_sh = h_sh.astype(dt, copy=True)
        for n in range(p + 1):
            r_sh[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
        if q_soa is not None:
            mp[bi] += q_soa[:, s0:s1] @ r_sh
        if d_soa is not None:
            d1, _ = _sh_derivs(h_sh, 2)
            g2 = (-((helmholtz_k * hb) ** 2)) if is_helm else ((kappa * hb) ** 2 if is_yuk else 0.0)
            dr = [da.astype(dt, copy=True) for da in d1]
            for n in range(p + 1):
                sl = slice(n * n, (n + 1) ** 2)
                for a, xa in enumerate((xh, yh, zh)):
                    dr[a][:, sl] *= fn[:, n : n + 1]
                    if is_helm or is_yuk:
                        dr[a][:, sl] += ((g2 / float(2 * n + 3)) * fn[:, n + 1 : n + 2] * xa[:, None]) * h_sh[:, sl]
            mp[bi] += inv_h * sum(d_soa[:, a, s0:s1] @ dr[a] for a in range(3))
    t1 = time.perf_counter()

    def _run_oct_shift(*, is_l2l: bool) -> None:
        arr = loc if is_l2l else mp
        starts, ends = (tree.tgt_start, tree.tgt_end) if is_l2l else (tree.src_start, tree.src_end)
        for lv in (range(2, tree.max_depth) if is_l2l else range(tree.max_depth - 1, 1, -1)):
            b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
            if b1 <= b0:
                continue
            t_mat = _oct_mat(lv)
            mat_use = t_mat if is_l2l else t_mat.T
            for bi in range(b0, b1):
                if tree.is_leaf[bi] or ends[bi] <= starts[bi]:
                    continue
                for q in range(8):
                    c = int(tree.children[bi, q])
                    if c >= 0 and ends[c] > starts[c]:
                        arr[c if is_l2l else bi] += ((arr[bi if is_l2l else c] * oct_sgn[q][None, :]) @ mat_use) * oct_sgn[q][None, :]

    _run_oct_shift(is_l2l=False)
    t2 = time.perf_counter()

    for plan in cone_plans:
        h_lv = tree.root_extent / float(1 << plan.level)
        if is_helm:
            kh_lv = helmholtz_k * h_lv
            ops = _build_m2l_3d_helm_ops_cached(p, float(f"{kh_lv.real:.12g}"), float(f"{kh_lv.imag:.12g}"), tol)
        else:
            ops = _build_m2l_3d_ops_cached(p, float(f"{kappa * h_lv:.12g}") if is_yuk else 0.0, tol)
        for ax in range(3):
            entry = plan.axes[ax]
            if entry is not None:
                _m2l_3d_axis_np(p, ax, nd, 1.0 / h_lv, is_helm, ops, entry, mp, loc)
    t3 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        for ki_i in range(int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])):
            s = int(tree.list3_boxes[ki_i])
            inv_hs = float(1 << int(tree.level[s])) / tree.root_extent
            dx, dy, dz = tx[t0_b:t1_b] - tree.centers[s, 0], ty[t0_b:t1_b] - tree.centers[s, 1], tz[t0_b:t1_b] - tree.centers[s, 2]
            r_phys = np.sqrt(dx * dx + dy * dy + dz * dz)
            inv_r = 1.0 / (r_phys * inv_hs)
            ux, uy, uz = (dx * inv_hs) * inv_r, (dy * inv_hs) * inv_r, (dz * inv_hs) * inv_r
            h_sh = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
            d1, d2 = _sh_derivs(h_sh, pg)
            _eval_3d_exp(mp[s], h_sh, d1, d2, (ux, uy, uz), _rad(p + pg - 1, r_phys, singular=True), t0_b, t1_b, is_local=False, fp=scale * inv_hs, fg=scale * inv_hs**2, fh=scale * inv_hs**3, inv_r=inv_r)
    t4 = time.perf_counter()

    for bi in range(tree.n_boxes):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        inv_hb = float(1 << int(tree.level[bi])) / tree.root_extent
        for ki_i in range(ls, le):
            s = int(tree.list4_boxes[ki_i])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            dx, dy, dz = sx[s0:s1] - tree.centers[bi, 0], sy[s0:s1] - tree.centers[bi, 1], sz[s0:s1] - tree.centers[bi, 2]
            r_phys = np.sqrt(dx * dx + dy * dy + dz * dz)
            inv_r = 1.0 / (r_phys * inv_hb)
            ux, uy, uz = (dx * inv_hb) * inv_r, (dy * inv_hb) * inv_r, (dz * inv_hb) * inv_r
            h_sh = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
            gn = _rad(p + (1 if d_soa is not None else 0), r_phys, singular=True)
            d1, _ = _sh_derivs(h_sh, 2 if d_soa is not None else 1)
            rp = inv_r.copy()
            for n in range(p + 1):
                sl = slice(n * n, (n + 1) ** 2)
                if q_soa is not None:
                    loc[bi, :, sl] += (q_soa[:, s0:s1] * (inv_hb * gn[:, n] * rp)[None, :]) @ h_sh[:, sl]
                rp_g = rp * inv_r
                if d_soa is not None:
                    dp = d_soa[:, :, s0:s1] * (inv_hb * inv_hb)
                    ddotu = dp[:, 0, :] * ux[None, :] + dp[:, 1, :] * uy[None, :] + dp[:, 2, :] * uz[None, :]
                    loc[bi, :, sl] += sum((dp[:, a, :] * (gn[:, n] * rp_g)[None, :]) @ d1[a][:, sl] for a in range(3)) + ((-(2 * n + 1) * gn[:, n + 1] * rp_g)[None, :] * ddotu) @ h_sh[:, sl]
                rp = rp_g
    t5 = time.perf_counter()

    _run_oct_shift(is_l2l=True)
    t6 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_h = 1.0 / hb
        sc_g, sc_h = scale * inv_h, scale * inv_h * inv_h
        dx, dy, dz = tx[t0_b:t1_b] - tree.centers[bi, 0], ty[t0_b:t1_b] - tree.centers[bi, 1], tz[t0_b:t1_b] - tree.centers[bi, 2]
        xh, yh, zh = dx * inv_h, dy * inv_h, dz * inv_h
        h_sh = _eval_schmidt_solid_harmonics_np(p, xh, yh, zh, 0.0)
        tl = loc[bi]
        if not is_yuk and not is_helm:
            pot[:, t0_b:t1_b] += scale * (tl @ h_sh.T)
            if grad is not None:
                lt1 = [_apply_csr_t_np(*op, tl) for op in diff_ops]
                for a in range(3):
                    grad[:, a, t0_b:t1_b] += sc_g * (lt1[a] @ h_sh.T)
                if hess is not None:
                    for hi, (a, b_ax) in enumerate(_HESS_3D_PAIRS):
                        hess[:, hi, t0_b:t1_b] += sc_h * (_apply_csr_t_np(*diff_ops[b_ax], lt1[a]) @ h_sh.T)
            continue
        d1, d2 = _sh_derivs(h_sh, pg)
        _eval_3d_exp(tl, h_sh, d1, d2, (xh, yh, zh), _rad(p + pg - 1, np.sqrt(dx * dx + dy * dy + dz * dz), singular=False), t0_b, t1_b, is_local=True, fp=scale, fg=sc_g, fh=sc_h, g2=(-((helmholtz_k * hb) ** 2)) if is_helm else ((kappa * hb) ** 2))
    t7 = time.perf_counter()
    return {"p2m_s": t1 - t0, "m2m_s": t2 - t1, "m2l_s": t3 - t2, "list3_s": t4 - t3, "list4_s": t5 - t4, "l2l_s": t6 - t5, "l2p_s": t7 - t6}
