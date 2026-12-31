# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Pure-NumPy/SciPy 2D Laplace, Cauchy, and Bessel far-field evaluators (pg=1..3)."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.special import hankel1, iv, jv, kv

from volumential.fmm.adaptive_native_fmm import AdaptiveTree


def _apply_csr_np(offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """Apply CSR differentiation matrix ``D`` along the last axis of *arr*."""
    out = np.zeros_like(arr)
    for r in range(offs.shape[0] - 1):
        s, e = int(offs[r]), int(offs[r + 1])
        if e > s:
            out[..., r] = np.tensordot(arr[..., cols[s:e]], vals[s:e], axes=([-1], [0]))
    return out


def _apply_csr_t_np(offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """Apply transpose ``D^T`` of CSR differentiation matrix along last axis."""
    out = np.zeros_like(arr)
    for r in range(offs.shape[0] - 1):
        for k in range(int(offs[r]), int(offs[r + 1])):
            out[..., int(cols[k])] += float(vals[k]) * arr[..., r]
    return out


def _accum_holo2d_out(
    val: np.ndarray, fp: np.ndarray | None, fpp: np.ndarray | None,
    t0: int, t1: int, scale: float, is_cauchy: bool,
    f0: np.ndarray | None, f1: np.ndarray | None, f2: np.ndarray | None,
    pot: np.ndarray | None, grad: np.ndarray | None, hess: np.ndarray | None,
) -> None:
    """Accumulate holomorphic ``(val, fp, fpp)`` into Cauchy or real Laplace targets."""
    if is_cauchy:
        assert f0 is not None
        f0[:, t0:t1] += val
        if fp is not None and f1 is not None:
            f1[:, t0:t1] += fp
        if fpp is not None and f2 is not None:
            f2[:, t0:t1] += fpp
    else:
        assert pot is not None
        pot[:, t0:t1] += scale * np.real(val)
        if fp is not None and grad is not None:
            grad[:, 0, t0:t1] += scale * np.real(fp)
            grad[:, 1, t0:t1] -= scale * np.imag(fp)
        if fpp is not None and hess is not None:
            fxx, fxy = scale * np.real(fpp), -scale * np.imag(fpp)
            hess[:, 0, t0:t1] += fxx
            hess[:, 1, t0:t1] += fxy
            hess[:, 2, t0:t1] -= fxx


def _eval_holo2d_list3_np(
    tree: AdaptiveTree, r_lvl: list[float] | tuple[float, ...], mp: np.ndarray,
    p: int, scale: float, pg: int, is_cauchy: bool,
    f0: np.ndarray | None, f1: np.ndarray | None, f2: np.ndarray | None,
    pot: np.ndarray | None, grad: np.ndarray | None, hess: np.ndarray | None,
) -> None:
    """Shared List-3 M2P for 2D Laplace and holomorphic Cauchy far-field."""
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)
    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1 <= t0:
            continue
        zt = tx[t0:t1] + 1j * ty[t0:t1]
        for ki in range(ls, le):
            s = int(tree.list3_boxes[ki])
            rs = r_lvl[int(tree.level[s])]
            inv_rs = 1.0 / rs
            zd = zt - (tree.centers[s, 0] + 1j * tree.centers[s, 1])
            w = rs / zd
            wp = np.power(w[:, None], np.arange(0, p + 1)[None, :])
            a0, m1 = mp[s, :, 0], mp[s, :, 1:]
            val = (m1 @ wp[:, 1:].T) + (0.0 if is_cauchy else a0[:, None] * np.log(np.abs(zd))[None, :])
            fp = (-inv_rs * (w * w)[None, :] * ((m1 * ks[None, :]) @ wp[:, :p].T) + (0.0 if is_cauchy else a0[:, None] / zd[None, :])) if pg >= 2 else None
            fpp = ((inv_rs * inv_rs) * (w**3)[None, :] * ((m1 * (ks * (ks + 1.0))[None, :]) @ wp[:, :p].T) + (0.0 if is_cauchy else -a0[:, None] / (zd * zd)[None, :])) if pg == 3 else None
            _accum_holo2d_out(val, fp, fpp, t0, t1, scale, is_cauchy, f0, f1, f2, pot, grad, hess)


def _eval_holo2d_list4_np(
    tree: AdaptiveTree, r_lvl: list[float] | tuple[float, ...], p: int, is_cauchy: bool,
    q_soa: np.ndarray | None, d_soa: np.ndarray | None, a_soa: np.ndarray | None, b_soa: np.ndarray | None,
    loc_r: np.ndarray, loc_i: np.ndarray | None = None,
) -> None:
    """Shared List-4 P2L into complex ``loc_r`` (when ``loc_i is None``) or split ``(loc_r, loc_i)``."""
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)
    sgn_l4 = np.where((np.arange(0 if is_cauchy else 1, p + 1) & 1) == (0 if is_cauchy else 1), 1.0, -1.0)
    ls_arr = np.arange(0, p + 1, dtype=np.float64)

    def _add(bi: int, sl: slice | int, val: np.ndarray) -> None:
        if loc_i is None:
            loc_r[bi, :, sl] += val
        else:
            loc_r[bi, :, sl] += np.real(val)
            loc_i[bi, :, sl] += np.imag(val)

    for bi in range(tree.n_boxes):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        rb = r_lvl[int(tree.level[bi])]
        inv_rb = 1.0 / rb
        zb = tree.centers[bi, 0] + 1j * tree.centers[bi, 1]
        for ki in range(ls, le):
            s = int(tree.list4_boxes[ki])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            z0 = zb - (sx[s0:s1] + 1j * sy[s0:s1])
            u = rb / z0
            up = np.power(u[:, None], np.arange(1, p + (3 if is_cauchy else 2))[None, :])
            if is_cauchy:
                if a_soa is not None:
                    _add(bi, slice(None), ((a_soa[:, s0:s1] * inv_rb) @ up[:, : p + 1]) * sgn_l4[None, :])
                if b_soa is not None:
                    _add(bi, slice(None), ((b_soa[:, s0:s1] * (inv_rb * inv_rb)) @ up[:, 1 : p + 2]) * (sgn_l4 * (ls_arr + 1.0))[None, :])
            else:
                if q_soa is not None:
                    qs = q_soa[:, s0:s1]
                    loc_r[bi, :, 0] += qs @ np.log(np.abs(z0))
                    _add(bi, slice(1, None), (qs @ up[:, :p]) * (sgn_l4 / ks)[None, :])
                if d_soa is not None:
                    dc = (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]) * inv_rb
                    _add(bi, 0, -(dc @ u))
                    _add(bi, slice(1, None), (dc @ up[:, 1 : p + 1]) * sgn_l4[None, :])


def _eval_2d_holo_far_np(
    tree: AdaptiveTree, *, is_cauchy: bool, order: int, nd: int, scale: float, pg: int,
    q_soa: np.ndarray | None = None, d_soa: np.ndarray | None = None,
    a_soa: np.ndarray | None = None, b_soa: np.ndarray | None = None,
    pot: np.ndarray | None = None, grad: np.ndarray | None = None, hess: np.ndarray | None = None,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, dict[str, float]]:
    """Shared pure-NumPy 2D Laplace / holomorphic Cauchy far-field (Lists 2/3/4)."""
    p = int(order)
    mp, lc = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.complex128), np.zeros((tree.n_boxes, nd, p + 1), dtype=np.complex128)
    f0 = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if is_cauchy else None
    f1 = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if (is_cauchy and pg >= 2) else None
    f2 = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if (is_cauchy and pg == 3) else None
    bn = 2 * p + 2
    binom = np.zeros((bn, bn))
    for n in range(bn):
        binom[n, 0] = 1.0
        for k in range(1, n + 1):
            binom[n, k] = binom[n - 1, k - 1] + binom[n - 1, k]
    r_lvl = [0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)]
    sx, sy, tx, ty = tree.src_soa[0], tree.src_soa[1], tree.tgt_soa[0], tree.tgt_soa[1]
    ks, rpow = np.arange(1, p + 1, dtype=np.float64), 0.5 ** np.arange(p + 1, dtype=np.float64)

    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        inv_r = 1.0 / r_lvl[int(tree.level[bi])]
        wp = np.power((((sx[s0:s1] - tree.centers[bi, 0]) + 1j * (sy[s0:s1] - tree.centers[bi, 1])) * inv_r)[:, None], np.arange(p + 1)[None, :])
        if is_cauchy:
            if a_soa is not None:
                mp[bi, :, 1:] += (a_soa[:, s0:s1] * inv_r) @ wp[:, :p]
            if b_soa is not None and p >= 2:
                mp[bi, :, 2:] += ((b_soa[:, s0:s1] * (inv_r * inv_r)) @ wp[:, : p - 1]) * np.arange(1, p, dtype=np.float64)[None, :]
        else:
            if q_soa is not None:
                mp[bi, :, 0] += np.sum(q_soa[:, s0:s1], axis=1)
                mp[bi, :, 1:] -= (q_soa[:, s0:s1] @ wp[:, 1:]) / ks[None, :]
            if d_soa is not None:
                mp[bi, :, 1:] -= ((d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]) * inv_r) @ wp[:, :p]
    t1 = time.perf_counter()

    for lv in range(tree.max_depth - 1, 1, -1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb = 1.0 / r_lvl[lv]
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.src_end[c] <= tree.src_start[c]:
                    continue
                zp = (((tree.centers[c, 0] - tree.centers[bi, 0]) + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])) * inv_rb) ** np.arange(p + 1)
                if not is_cauchy:
                    mp[bi, :, 0] += mp[c, :, 0]
                for k in range(1, p + 1):
                    ms = np.arange(1, k + 1)
                    mp[bi, :, k] += (mp[c, :, 1 : k + 1] @ (binom[k - 1, ms - 1] * rpow[ms] * zp[k - ms])) + (0.0 if is_cauchy else -(mp[c, :, 0] / float(k)) * zp[k])
    t2 = time.perf_counter()

    for bi in range(tree.n_boxes):
        ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
        if le <= ls:
            continue
        rb = r_lvl[int(tree.level[bi])]
        for ki in range(ls, le):
            s = int(tree.list2_boxes[ki])
            z0 = (tree.centers[bi, 0] - tree.centers[s, 0]) + 1j * (tree.centers[bi, 1] - tree.centers[s, 1])
            up = (rb / z0) ** np.arange(p + 1)
            amu, a0 = mp[s, :, 1:] * up[None, 1:], mp[s, :, 0]
            lc[bi, :, 0] += np.sum(amu, axis=1) + (0.0 if is_cauchy else a0 * math.log(abs(z0)))
            for li in range(1, p + 1):
                sgn = -1.0 if (li & 1) else 1.0
                lc[bi, :, li] += (sgn * (amu @ binom[np.arange(1, p + 1) + li - 1, li]) + (0.0 if is_cauchy else a0 * (-sgn / float(li)))) * up[li]
    t3 = time.perf_counter()

    _eval_holo2d_list3_np(tree, r_lvl, mp, p, scale, pg, is_cauchy, f0, f1, f2, pot, grad, hess)
    t4 = time.perf_counter()
    _eval_holo2d_list4_np(tree, r_lvl, p, is_cauchy, q_soa, d_soa, a_soa, b_soa, lc)
    t5 = time.perf_counter()

    for lv in range(2, tree.max_depth):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb = 1.0 / r_lvl[lv]
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.tgt_end[c] <= tree.tgt_start[c]:
                    continue
                ep = (((tree.centers[c, 0] - tree.centers[bi, 0]) + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])) * inv_rb) ** np.arange(p + 1)
                for li in range(p + 1):
                    lc[c, :, li] += rpow[li] * (lc[bi, :, li:] @ (binom[np.arange(li, p + 1), li] * ep[: p + 1 - li]))
    t6 = time.perf_counter()

    k2 = np.arange(2, p + 1, dtype=np.float64)
    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        inv_rb = 1.0 / r_lvl[int(tree.level[bi])]
        wp = np.power((((tx[t0_b:t1_b] - tree.centers[bi, 0]) + 1j * (ty[t0_b:t1_b] - tree.centers[bi, 1])) * inv_rb)[:, None], np.arange(p + 1)[None, :])
        val = lc[bi] @ wp.T
        fp = (inv_rb * ((lc[bi, :, 1:] * ks[None, :]) @ wp[:, :p].T)) if pg >= 2 else None
        fpp = ((inv_rb * inv_rb) * ((lc[bi, :, 2:] * (k2 * (k2 - 1.0))[None, :]) @ wp[:, : p - 1].T)) if (pg == 3 and p >= 2) else None
        _accum_holo2d_out(val, fp, fpp, t0_b, t1_b, scale, is_cauchy, f0, f1, f2, pot, grad, hess)
    t7 = time.perf_counter()
    return f0, f1, f2, {"p2m_s": t1 - t0, "m2m_s": t2 - t1, "m2l_s": t3 - t2, "list3_s": t4 - t3, "list4_s": t5 - t4, "l2l_s": t6 - t5, "l2p_s": t7 - t6}


def _eval_lap2d_far_np(
    tree: AdaptiveTree, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *,
    order: int, scale: float, pg: int, pot: np.ndarray, grad: np.ndarray | None, hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 2D Laplace far-field engine (Lists 2/3/4, ``pg in {1, 2, 3}``)."""
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    return _eval_2d_holo_far_np(tree, is_cauchy=False, order=order, nd=nd, scale=scale, pg=pg, q_soa=q_soa, d_soa=d_soa, pot=pot, grad=grad, hess=hess)[3]


def _eval_cauchy2d_far_np(
    tree: AdaptiveTree, a_soa: np.ndarray | None, b_soa: np.ndarray | None, *, order: int, pg: int
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, float]]:
    """Pure-NumPy 2D holomorphic Cauchy far-field (Lists 2/3/4, ``pg=1..3``)."""
    nd = int(a_soa.shape[0]) if a_soa is not None else int(b_soa.shape[0])  # type: ignore[union-attr]
    f0, f1, f2, tm = _eval_2d_holo_far_np(tree, is_cauchy=True, order=order, nd=nd, scale=1.0, pg=pg, a_soa=a_soa, b_soa=b_soa)
    assert f0 is not None
    return f0, f1, f2, tm


def _eval_bessel2d_far_np(
    tree: AdaptiveTree, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *,
    is_helm: bool, order: int, k_val: complex, scale: complex, pg: int,
    pot: np.ndarray, grad: np.ndarray | None, hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 2D Yukawa/Helmholtz Graf far-field (Lists 2/3/4, ``pg=1..3``)."""
    p, n_m = int(order), 2 * int(order) + 1
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    mp, lc = np.zeros((tree.n_boxes, nd, n_m), dtype=np.complex128), np.zeros((tree.n_boxes, nd, n_m), dtype=np.complex128)
    r_lvl = [0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)]
    s_lvl = [min(max(abs(k_val) * r, 1.0e-12), 1.0) for r in r_lvl]
    sx, sy, tx, ty = tree.src_soa[0], tree.src_soa[1], tree.tgt_soa[0], tree.tgt_soa[1]
    pad, lap2, sign_p = (2 if pg == 3 else 1), (-0.5 if is_helm else 0.5) * k_val * k_val, (-1.0 if is_helm else 1.0)
    ns_p = np.arange(-p, p + 1)
    an_p, am1_p, ap1_p, am2_p, ap2_p = np.abs(ns_p), np.abs(ns_p - 1), np.abs(ns_p + 1), np.abs(ns_p - 2), np.abs(ns_p + 2)

    def _basis(nmax: int, x: np.ndarray, y: np.ndarray, sb: float, *, singular: bool, conj_ang: bool = False) -> np.ndarray:
        z, ns = k_val * np.hypot(x, y), np.arange(-nmax, nmax + 1)
        ans = np.abs(ns)
        vals = np.column_stack([(hankel1(n, z) if is_helm else kv(n, np.real(z))) * (sb**n) if singular else (jv(n, z) if is_helm else iv(n, np.real(z))) / (sb**n) for n in range(nmax + 1)])
        out = vals[:, ans] * np.exp((-1j if conj_ang else 1j) * np.arctan2(y, x)[:, None] * ns[None, :])
        if is_helm:
            out[:, (ns < 0) & ((ans & 1) == 1)] *= -1.0
        return out

    def _eval_block(coeffs: np.ndarray, f_b: np.ndarray, sb: float, t0_b: int, t1_b: int, *, is_local: bool) -> None:
        u_c = coeffs @ f_b[:, pad : pad + n_m].T
        pot[:, t0_b:t1_b] += (scale * u_c) if is_helm else np.real(scale * u_c)
        if grad is not None:
            fm = 0.5 * k_val * np.where((am1_p < an_p) if is_local else (am1_p > an_p), 1.0 / sb, sb)
            fp = 0.5 * k_val * np.where((ap1_p < an_p) if is_local else (ap1_p > an_p), 1.0 / sb, sb)
            tm, tp = (coeffs * fm[None, :]) @ f_b[:, pad - 1 : pad - 1 + n_m].T, (coeffs * fp[None, :]) @ f_b[:, pad + 1 : pad + 1 + n_m].T
            gx_c, gy_c = (tm - tp, 1j * (tm + tp)) if is_helm else ((tm + tp, 1j * (tm - tp)) if is_local else (-(tm + tp), 1j * (tp - tm)))
            grad[:, 0, t0_b:t1_b] += (scale * gx_c) if is_helm else np.real(scale * gx_c)
            grad[:, 1, t0_b:t1_b] += (scale * gy_c) if is_helm else np.real(scale * gy_c)
        if hess is not None:
            sm2 = np.where(am2_p == an_p, 1.0, np.where((am2_p < an_p) if is_local else (am2_p > an_p), 1.0 / (sb * sb), sb * sb))
            sp2 = np.where(ap2_p == an_p, 1.0, np.where((ap2_p < an_p) if is_local else (ap2_p > an_p), 1.0 / (sb * sb), sb * sb))
            dz2 = (0.25 * k_val * k_val) * ((coeffs * sm2[None, :]) @ f_b[:, pad - 2 : pad - 2 + n_m].T)
            dzb2 = (0.25 * k_val * k_val) * ((coeffs * sp2[None, :]) @ f_b[:, pad + 2 : pad + 2 + n_m].T)
            for idx_h, val_h in enumerate((dz2 + dzb2 + lap2 * u_c, 1j * (dz2 - dzb2), -(dz2 + dzb2) + lap2 * u_c)):
                hess[:, idx_h, t0_b:t1_b] += (scale * val_h) if is_helm else np.real(scale * val_h)

    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        sb = s_lvl[int(tree.level[bi])]
        f_b = _basis(p + 1, sx[s0:s1] - tree.centers[bi, 0], sy[s0:s1] - tree.centers[bi, 1], sb, singular=False, conj_ang=True)
        if q_soa is not None:
            mp[bi] += q_soa[:, s0:s1] @ f_b[:, 1 : 2 * p + 2]
        if d_soa is not None:
            dp, dm = 0.5 * (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]), 0.5 * (d_soa[:, 0, s0:s1] - 1j * d_soa[:, 1, s0:s1])
            mp[bi] += (dm @ f_b[:, :n_m]) * (k_val * np.where(am1_p < an_p, 1.0 / sb, sb))[None, :] + sign_p * (dp @ f_b[:, 2 : n_m + 2]) * (k_val * np.where(ap1_p < an_p, 1.0 / sb, sb))[None, :]
    t1 = time.perf_counter()

    def _run_shift(*, is_l2l: bool) -> None:
        arr = lc if is_l2l else mp
        starts, ends = (tree.tgt_start, tree.tgt_end) if is_l2l else (tree.src_start, tree.src_end)
        for lv in (range(2, tree.max_depth) if is_l2l else range(tree.max_depth - 1, 1, -1)):
            b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
            rp, sp, sc_l = r_lvl[lv], s_lvl[lv], s_lvl[lv + 1]
            z = k_val * (0.5 * math.sqrt(2.0) * rp)
            rr = np.array([(jv(k, z) if is_helm else iv(k, z.real)) / (sp**k) for k in range(2 * p + 1)], dtype=np.complex128)
            diff = (ns_p[None, :] - ns_p[:, None]) if is_l2l else (ns_p[:, None] - ns_p[None, :])
            ad = np.abs(diff)
            sg = np.where((diff < 0) & ((ad & 1) == 1), -1.0, 1.0) if is_helm else 1.0
            a_r, a_c = (an_p[:, None], an_p[None, :]) if is_l2l else (an_p[None, :], an_p[:, None])
            scf = ((sc_l / sp) ** a_r) * (sp ** (a_r + ad - a_c)) * sg
            t_ch = [scf * rr[ad] * np.exp((1j if is_l2l else -1j) * diff * math.atan2(0.5 * rp if (ch & 2) else -0.5 * rp, 0.5 * rp if (ch & 1) else -0.5 * rp)) for ch in range(4)]
            for bi in range(b0, b1):
                if tree.is_leaf[bi] or ends[bi] <= starts[bi]:
                    continue
                for ch in range(4):
                    c = int(tree.children[bi, ch])
                    if c >= 0 and ends[c] > starts[c]:
                        arr[c if is_l2l else bi] += arr[bi if is_l2l else c] @ t_ch[ch].T

    _run_shift(is_l2l=False)
    t2 = time.perf_counter()

    dnl = ns_p[None, :] - ns_p[:, None]
    ad_l2 = np.abs(dnl)
    sg_l2 = np.where((dnl < 0) & ((ad_l2 & 1) == 1), -1.0, 1.0) if is_helm else 1.0
    lsgn_1d = np.ones(n_m) if is_helm else np.where((an_p & 1) == 1, -1.0, 1.0)
    for lv in range(2, tree.max_depth + 1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        h_lv, sl = 2.0 * r_lvl[lv], s_lvl[lv]
        cf = lsgn_1d[:, None] * sg_l2 * (sl ** (an_p[:, None] + an_p[None, :] - ad_l2))
        m2l_tbl: dict[tuple[int, int], np.ndarray] = {}
        for bi in range(b0, b1):
            bix, biy = int(tree.coords_int[bi, 0]), int(tree.coords_int[bi, 1])
            for ki_i in range(int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])):
                s = int(tree.list2_boxes[ki_i])
                key = (bix - int(tree.coords_int[s, 0]), biy - int(tree.coords_int[s, 1]))
                mat = m2l_tbl.get(key)
                if mat is None:
                    rx, ry = key[0] * h_lv, key[1] * h_lv
                    z = k_val * math.hypot(rx, ry)
                    uu = np.array([(hankel1(k, z) if is_helm else kv(k, z.real)) * (sl**k) for k in range(2 * p + 1)], dtype=np.complex128)
                    mat = cf * uu[ad_l2] * np.exp(1j * dnl * math.atan2(ry, rx))
                    m2l_tbl[key] = mat
                lc[bi] += mp[s] @ mat.T
    t3 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        for ki_i in range(int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])):
            s = int(tree.list3_boxes[ki_i])
            ss = s_lvl[int(tree.level[s])]
            _eval_block(mp[s], _basis(p + pad, tx[t0_b:t1_b] - tree.centers[s, 0], ty[t0_b:t1_b] - tree.centers[s, 1], ss, singular=True), ss, t0_b, t1_b, is_local=False)
    t4 = time.perf_counter()

    for bi in range(tree.n_boxes):
        sb = s_lvl[int(tree.level[bi])]
        for ki_i in range(int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])):
            s = int(tree.list4_boxes[ki_i])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            h_b = _basis(p + 1, tree.centers[bi, 0] - sx[s0:s1], tree.centers[bi, 1] - sy[s0:s1], sb, singular=True)
            if q_soa is not None:
                lc[bi] += (q_soa[:, s0:s1] @ h_b[:, (-ns_p) + (p + 1)]) * lsgn_1d[None, :]
            if d_soa is not None:
                dp, dm = 0.5 * (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]), 0.5 * (d_soa[:, 0, s0:s1] - 1j * d_soa[:, 1, s0:s1])
                m1, m2 = 1 - ns_p, -1 - ns_p
                lc[bi] += lsgn_1d[None, :] * ((dm @ h_b[:, m1 + (p + 1)]) * (k_val * np.where(np.abs(m1) > an_p, 1.0 / sb, sb))[None, :] + sign_p * (dp @ h_b[:, m2 + (p + 1)]) * (k_val * np.where(np.abs(m2) > an_p, 1.0 / sb, sb))[None, :])
    t5 = time.perf_counter()

    _run_shift(is_l2l=True)
    t6 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b > t0_b:
            sb = s_lvl[int(tree.level[bi])]
            _eval_block(lc[bi], _basis(p + pad, tx[t0_b:t1_b] - tree.centers[bi, 0], ty[t0_b:t1_b] - tree.centers[bi, 1], sb, singular=False), sb, t0_b, t1_b, is_local=True)
    t7 = time.perf_counter()
    return {"p2m_s": t1 - t0, "m2m_s": t2 - t1, "m2l_s": t3 - t2, "list3_s": t4 - t3, "list4_s": t5 - t4, "l2l_s": t6 - t5, "l2p_s": t7 - t6}
