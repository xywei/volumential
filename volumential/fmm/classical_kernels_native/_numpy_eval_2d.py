# SPDX-License-Identifier: MIT
"""Pure-NumPy/SciPy 2D Laplace, Cauchy, and Bessel far-field evaluators (pg=1..3)."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.special import hankel1, iv, jv, kv

from volumential.fmm.adaptive_native_fmm import AdaptiveTree


def _apply_csr_np(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, arr: np.ndarray
) -> np.ndarray:
    """Apply CSR differentiation matrix ``D`` along the last axis of *arr*."""
    out = np.zeros_like(arr)
    for r in range(offs.shape[0] - 1):
        s, e = int(offs[r]), int(offs[r + 1])
        if e > s:
            out[..., r] = np.tensordot(
                arr[..., cols[s:e]], vals[s:e], axes=([-1], [0])
            )
    return out


def _apply_csr_t_np(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, arr: np.ndarray
) -> np.ndarray:
    """Apply transpose ``D^T`` of CSR differentiation matrix along last axis."""
    out = np.zeros_like(arr)
    for r in range(offs.shape[0] - 1):
        s, e = int(offs[r]), int(offs[r + 1])
        if e > s:
            for k in range(s, e):
                out[..., int(cols[k])] += float(vals[k]) * arr[..., r]
    return out


def _eval_lap2d_far_np(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    order: int,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 2D Laplace far-field engine (Lists 2/3/4, ``pg in {1, 2, 3}``)."""
    p = int(order)
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    mp = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.complex128)
    lc = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.complex128)
    bn = 2 * p + 2
    binom = np.zeros((bn, bn), dtype=np.float64)
    for n in range(bn):
        binom[n, 0] = 1.0
        for k in range(1, n + 1):
            binom[n, k] = binom[n - 1, k - 1] + binom[n - 1, k]
    r_lvl = [
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ]
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)

    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        inv_r = 1.0 / r_lvl[int(tree.level[bi])]
        w = (
            sx[s0:s1] - tree.centers[bi, 0] + 1j * (sy[s0:s1] - tree.centers[bi, 1])
        ) * inv_r
        wp = np.power(w[:, None], np.arange(p + 1)[None, :])
        if q_soa is not None:
            mp[bi, :, 0] += np.sum(q_soa[:, s0:s1], axis=1)
            mp[bi, :, 1:] += -(q_soa[:, s0:s1] @ wp[:, 1:]) / ks[None, :]
        if d_soa is not None:
            dc = (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]) * inv_r
            mp[bi, :, 1:] -= dc @ wp[:, :p]
    t1 = time.perf_counter()

    for lv in range(tree.max_depth - 1, 1, -1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb = 1.0 / r_lvl[lv]
        rpow = 0.5 ** np.arange(p + 1, dtype=np.float64)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.src_end[c] <= tree.src_start[c]:
                    continue
                z0 = (
                    (tree.centers[c, 0] - tree.centers[bi, 0])
                    + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])
                ) * inv_rb
                zp = z0 ** np.arange(p + 1)
                a0 = mp[c, :, 0]
                mp[bi, :, 0] += a0
                for k in range(1, p + 1):
                    acc = -(a0 / float(k)) * zp[k]
                    for m in range(1, k + 1):
                        acc += (
                            binom[k - 1, m - 1] * rpow[m] * zp[k - m] * mp[c, :, m]
                        )
                    mp[bi, :, k] += acc
    t2 = time.perf_counter()

    for bi in range(tree.n_boxes):
        ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
        if le <= ls:
            continue
        rb = r_lvl[int(tree.level[bi])]
        for ki in range(ls, le):
            s = int(tree.list2_boxes[ki])
            z0 = (tree.centers[bi, 0] - tree.centers[s, 0]) + 1j * (
                tree.centers[bi, 1] - tree.centers[s, 1]
            )
            u = rb / z0
            up = u ** np.arange(p + 1)
            amu = mp[s, :, 1:] * up[None, 1:]
            a0 = mp[s, :, 0]
            lc[bi, :, 0] += a0 * math.log(abs(z0)) + np.sum(amu, axis=1)
            for l_i in range(1, p + 1):
                c_row = binom[np.arange(1, p + 1) + l_i - 1, l_i]
                sgn = -1.0 if (l_i & 1) else 1.0
                s_val = a0 * (-sgn / float(l_i)) + sgn * (amu @ c_row)
                lc[bi, :, l_i] += s_val * up[l_i]
    t3 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        zt = tx[t0_b:t1_b] + 1j * ty[t0_b:t1_b]
        for ki in range(ls, le):
            s = int(tree.list3_boxes[ki])
            rs = r_lvl[int(tree.level[s])]
            inv_rs = 1.0 / rs
            zd = zt - (tree.centers[s, 0] + 1j * tree.centers[s, 1])
            w = rs / zd
            wp = np.power(w[:, None], np.arange(1, p + 1)[None, :])
            a0 = mp[s, :, 0]
            val = a0[:, None] * np.log(np.abs(zd))[None, :] + (mp[s, :, 1:] @ wp.T)
            pot[:, t0_b:t1_b] += scale * np.real(val)
            if grad is not None:
                wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                df = (mp[s, :, 1:] * ks[None, :]) @ wp_m1.T
                fp = a0[:, None] / zd[None, :] - inv_rs * (w * w)[None, :] * df
                grad[:, 0, t0_b:t1_b] += scale * np.real(fp)
                grad[:, 1, t0_b:t1_b] += scale * (-np.imag(fp))
            if hess is not None:
                wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                d2f = (mp[s, :, 1:] * (ks * (ks + 1.0))[None, :]) @ wp_m1.T
                fpp = (
                    -a0[:, None] / (zd * zd)[None, :]
                    + (inv_rs * inv_rs) * (w**3)[None, :] * d2f
                )
                fxx = scale * np.real(fpp)
                fxy = scale * (-np.imag(fpp))
                hess[:, 0, t0_b:t1_b] += fxx
                hess[:, 1, t0_b:t1_b] += fxy
                hess[:, 2, t0_b:t1_b] += -fxx
    t4 = time.perf_counter()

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
            up = np.power(u[:, None], np.arange(1, p + 2)[None, :])
            sgn = np.where((np.arange(1, p + 1) & 1) == 1, 1.0, -1.0)
            if q_soa is not None:
                qs = q_soa[:, s0:s1]
                lc[bi, :, 0] += qs @ np.log(np.abs(z0))
                lc[bi, :, 1:] += (qs @ up[:, :p]) * (sgn / ks)[None, :]
            if d_soa is not None:
                dc = (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]) * inv_rb
                lc[bi, :, 0] -= dc @ u
                lc[bi, :, 1:] += (dc @ up[:, 1 : p + 1]) * sgn[None, :]
    t5 = time.perf_counter()

    for lv in range(2, tree.max_depth):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb = 1.0 / r_lvl[lv]
        rpow = 0.5 ** np.arange(p + 1, dtype=np.float64)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.tgt_end[c] <= tree.tgt_start[c]:
                    continue
                e0 = (
                    (tree.centers[c, 0] - tree.centers[bi, 0])
                    + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])
                ) * inv_rb
                ep = e0 ** np.arange(p + 1)
                for l_i in range(p + 1):
                    ks_r = np.arange(l_i, p + 1)
                    lc[c, :, l_i] += rpow[l_i] * (
                        lc[bi, :, l_i:] @ (binom[ks_r, l_i] * ep[: p + 1 - l_i])
                    )
    t6 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        inv_rb = 1.0 / r_lvl[int(tree.level[bi])]
        w = (
            (tx[t0_b:t1_b] - tree.centers[bi, 0])
            + 1j * (ty[t0_b:t1_b] - tree.centers[bi, 1])
        ) * inv_rb
        wp = np.power(w[:, None], np.arange(p + 1)[None, :])
        pot[:, t0_b:t1_b] += scale * np.real(lc[bi] @ wp.T)
        if grad is not None:
            fp = inv_rb * ((lc[bi, :, 1:] * ks[None, :]) @ wp[:, :p].T)
            grad[:, 0, t0_b:t1_b] += scale * np.real(fp)
            grad[:, 1, t0_b:t1_b] += scale * (-np.imag(fp))
        if hess is not None and p >= 2:
            k2 = np.arange(2, p + 1, dtype=np.float64)
            fpp = (inv_rb * inv_rb) * (
                (lc[bi, :, 2:] * (k2 * (k2 - 1.0))[None, :]) @ wp[:, : p - 1].T
            )
            fxx = scale * np.real(fpp)
            fxy = scale * (-np.imag(fpp))
            hess[:, 0, t0_b:t1_b] += fxx
            hess[:, 1, t0_b:t1_b] += fxy
            hess[:, 2, t0_b:t1_b] += -fxx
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


def _eval_cauchy2d_far_np(
    tree: AdaptiveTree,
    a_soa: np.ndarray | None,
    b_soa: np.ndarray | None,
    *,
    order: int,
    pg: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, float]]:
    """Pure-NumPy 2D holomorphic Cauchy far-field (Lists 2/3/4, ``pg=1..3``)."""
    p = int(order)
    nd = int(a_soa.shape[0]) if a_soa is not None else int(b_soa.shape[0])  # type: ignore[union-attr]
    f0 = np.zeros((nd, tree.n_tgt), dtype=np.complex128)
    f1 = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg >= 2 else None
    f2 = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg == 3 else None
    mp = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.complex128)
    lc = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.complex128)
    bn = 2 * p + 2
    binom = np.zeros((bn, bn), dtype=np.float64)
    for n in range(bn):
        binom[n, 0] = 1.0
        for k in range(1, n + 1):
            binom[n, k] = binom[n - 1, k - 1] + binom[n - 1, k]
    r_lvl = [
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ]
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)

    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        inv_r = 1.0 / r_lvl[int(tree.level[bi])]
        w = (
            (sx[s0:s1] - tree.centers[bi, 0])
            + 1j * (sy[s0:s1] - tree.centers[bi, 1])
        ) * inv_r
        wp = np.power(w[:, None], np.arange(p)[None, :])
        if a_soa is not None:
            mp[bi, :, 1:] += (a_soa[:, s0:s1] * inv_r) @ wp
        if b_soa is not None and p >= 2:
            km1 = np.arange(1, p, dtype=np.float64)
            mp[bi, :, 2:] += (
                (b_soa[:, s0:s1] * (inv_r * inv_r)) @ wp[:, : p - 1]
            ) * km1[None, :]
    t1 = time.perf_counter()

    for lv in range(tree.max_depth - 1, 1, -1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb = 1.0 / r_lvl[lv]
        rpow = 0.5 ** np.arange(p + 1, dtype=np.float64)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.src_end[c] <= tree.src_start[c]:
                    continue
                z0 = (
                    (tree.centers[c, 0] - tree.centers[bi, 0])
                    + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])
                ) * inv_rb
                zp = z0 ** np.arange(p + 1)
                for k in range(1, p + 1):
                    acc = np.zeros(nd, dtype=np.complex128)
                    for m in range(1, k + 1):
                        acc += (
                            binom[k - 1, m - 1] * rpow[m] * zp[k - m] * mp[c, :, m]
                        )
                    mp[bi, :, k] += acc
    t2 = time.perf_counter()

    for bi in range(tree.n_boxes):
        ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
        if le <= ls:
            continue
        rb = r_lvl[int(tree.level[bi])]
        for ki in range(ls, le):
            s = int(tree.list2_boxes[ki])
            z0 = (tree.centers[bi, 0] - tree.centers[s, 0]) + 1j * (
                tree.centers[bi, 1] - tree.centers[s, 1]
            )
            u = rb / z0
            up = u ** np.arange(p + 1)
            amu = mp[s, :, 1:] * up[None, 1:]
            lc[bi, :, 0] += np.sum(amu, axis=1)
            for l_i in range(1, p + 1):
                c_row = binom[np.arange(1, p + 1) + l_i - 1, l_i]
                sgn = -1.0 if (l_i & 1) else 1.0
                lc[bi, :, l_i] += (sgn * (amu @ c_row)) * up[l_i]
    t3 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        zt = tx[t0_b:t1_b] + 1j * ty[t0_b:t1_b]
        for ki in range(ls, le):
            s = int(tree.list3_boxes[ki])
            rs = r_lvl[int(tree.level[s])]
            inv_rs = 1.0 / rs
            zd = zt - (tree.centers[s, 0] + 1j * tree.centers[s, 1])
            w = rs / zd
            wp = np.power(w[:, None], np.arange(1, p + 1)[None, :])
            f0[:, t0_b:t1_b] += mp[s, :, 1:] @ wp.T
            if f1 is not None:
                wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                f1[:, t0_b:t1_b] -= (
                    inv_rs
                    * (w * w)[None, :]
                    * ((mp[s, :, 1:] * ks[None, :]) @ wp_m1.T)
                )
            if f2 is not None:
                wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                f2[:, t0_b:t1_b] += (
                    (inv_rs * inv_rs)
                    * (w**3)[None, :]
                    * ((mp[s, :, 1:] * (ks * (ks + 1.0))[None, :]) @ wp_m1.T)
                )
    t4 = time.perf_counter()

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
            up = np.power(u[:, None], np.arange(1, p + 3)[None, :])
            ls_arr = np.arange(0, p + 1, dtype=np.float64)
            sgn = np.where((np.arange(0, p + 1) & 1) == 0, 1.0, -1.0)
            if a_soa is not None:
                lc[bi] += ((a_soa[:, s0:s1] * inv_rb) @ up[:, : p + 1]) * sgn[
                    None, :
                ]
            if b_soa is not None:
                lc[bi] += (
                    (b_soa[:, s0:s1] * (inv_rb * inv_rb)) @ up[:, 1 : p + 2]
                ) * (sgn * (ls_arr + 1.0))[None, :]
    t5 = time.perf_counter()

    for lv in range(2, tree.max_depth):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb = 1.0 / r_lvl[lv]
        rpow = 0.5 ** np.arange(p + 1, dtype=np.float64)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.tgt_end[c] <= tree.tgt_start[c]:
                    continue
                e0 = (
                    (tree.centers[c, 0] - tree.centers[bi, 0])
                    + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])
                ) * inv_rb
                ep = e0 ** np.arange(p + 1)
                for l_i in range(p + 1):
                    ks_r = np.arange(l_i, p + 1)
                    lc[c, :, l_i] += rpow[l_i] * (
                        lc[bi, :, l_i:] @ (binom[ks_r, l_i] * ep[: p + 1 - l_i])
                    )
    t6 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        inv_rb = 1.0 / r_lvl[int(tree.level[bi])]
        w = (
            (tx[t0_b:t1_b] - tree.centers[bi, 0])
            + 1j * (ty[t0_b:t1_b] - tree.centers[bi, 1])
        ) * inv_rb
        wp = np.power(w[:, None], np.arange(p + 1)[None, :])
        f0[:, t0_b:t1_b] += lc[bi] @ wp.T
        if f1 is not None:
            f1[:, t0_b:t1_b] += inv_rb * (
                (lc[bi, :, 1:] * ks[None, :]) @ wp[:, :p].T
            )
        if f2 is not None and p >= 2:
            k2 = np.arange(2, p + 1, dtype=np.float64)
            f2[:, t0_b:t1_b] += (inv_rb * inv_rb) * (
                (lc[bi, :, 2:] * (k2 * (k2 - 1.0))[None, :]) @ wp[:, : p - 1].T
            )
    t7 = time.perf_counter()
    return (
        f0,
        f1,
        f2,
        {
            "p2m_s": t1 - t0,
            "m2m_s": t2 - t1,
            "m2l_s": t3 - t2,
            "list3_s": t4 - t3,
            "list4_s": t5 - t4,
            "l2l_s": t6 - t5,
            "l2p_s": t7 - t6,
        },
    )


def _eval_bessel2d_far_np(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    is_helm: bool,
    order: int,
    k_val: complex,
    scale: complex,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 2D Yukawa/Helmholtz Graf far-field (Lists 2/3/4, ``pg=1..3``)."""
    p = int(order)
    n_m = 2 * p + 1
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    mp = np.zeros((tree.n_boxes, nd, n_m), dtype=np.complex128)
    lc = np.zeros((tree.n_boxes, nd, n_m), dtype=np.complex128)
    r_lvl = [
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ]
    s_lvl = [
        min(max(abs(k_val) * r_lvl[lv], 1.0e-12), 1.0)
        for lv in range(tree.max_depth + 2)
    ]
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    pad = 2 if pg == 3 else 1
    lap2 = (-0.5 * k_val * k_val) if is_helm else (0.5 * k_val * k_val)

    def _reg_basis(
        nmax: int, x: np.ndarray, y: np.ndarray, sb: float, conj_ang: bool
    ) -> np.ndarray:
        rho = np.hypot(x, y)
        phi = np.arctan2(y, x)
        ns = np.arange(-nmax, nmax + 1)
        ans = np.abs(ns)
        z = k_val * rho
        vals = np.empty((x.shape[0], nmax + 1), dtype=np.complex128)
        for n in range(nmax + 1):
            b_n = jv(n, z) if is_helm else iv(n, np.real(z))
            vals[:, n] = b_n / (sb**n)
        out = vals[:, ans] * np.exp(
            (-1j if conj_ang else 1j) * phi[:, None] * ns[None, :]
        )
        if is_helm:
            neg_odd = (ns < 0) & ((ans & 1) == 1)
            out[:, neg_odd] *= -1.0
        return out

    def _irr_basis(nmax: int, x: np.ndarray, y: np.ndarray, sb: float) -> np.ndarray:
        rho = np.hypot(x, y)
        phi = np.arctan2(y, x)
        ns = np.arange(-nmax, nmax + 1)
        ans = np.abs(ns)
        z = k_val * rho
        vals = np.empty((x.shape[0], nmax + 1), dtype=np.complex128)
        for n in range(nmax + 1):
            u_n = hankel1(n, z) if is_helm else kv(n, np.real(z))
            vals[:, n] = u_n * (sb**n)
        out = vals[:, ans] * np.exp(1j * phi[:, None] * ns[None, :])
        if is_helm:
            neg_odd = (ns < 0) & ((ans & 1) == 1)
            out[:, neg_odd] *= -1.0
        return out

    t0 = time.perf_counter()
    ns_p = np.arange(-p, p + 1)
    an_p = np.abs(ns_p)
    am1_p = np.abs(ns_p - 1)
    ap1_p = np.abs(ns_p + 1)
    sign_p = -1.0 if is_helm else 1.0
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        sb = s_lvl[int(tree.level[bi])]
        f_b = _reg_basis(
            p + 1,
            sx[s0:s1] - tree.centers[bi, 0],
            sy[s0:s1] - tree.centers[bi, 1],
            sb,
            True,
        )
        if q_soa is not None:
            mp[bi] += q_soa[:, s0:s1] @ f_b[:, 1 : 2 * p + 2]
        if d_soa is not None:
            dp = 0.5 * (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1])
            dm = 0.5 * (d_soa[:, 0, s0:s1] - 1j * d_soa[:, 1, s0:s1])
            km = k_val * np.where(am1_p < an_p, 1.0 / sb, sb)
            kp = k_val * np.where(ap1_p < an_p, 1.0 / sb, sb)
            mp[bi] += (dm @ f_b[:, 0 : 2 * p + 1]) * km[None, :] + (
                sign_p * (dp @ f_b[:, 2 : 2 * p + 3]) * kp[None, :]
            )
    t1 = time.perf_counter()

    for lv in range(tree.max_depth - 1, 1, -1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        rp, sp, sc_l = r_lvl[lv], s_lvl[lv], s_lvl[lv + 1]
        ratio = sc_l / sp
        rho = 0.5 * math.sqrt(2.0) * rp
        z = k_val * rho
        rr = np.array(
            [
                (jv(k, z) if is_helm else iv(k, z.real)) / (sp**k)
                for k in range(2 * p + 1)
            ],
            dtype=np.complex128,
        )
        t_ch = []
        dnm = ns_p[:, None] - ns_p[None, :]
        ad = np.abs(dnm)
        sg = np.where((dnm < 0) & ((ad & 1) == 1), -1.0, 1.0) if is_helm else 1.0
        scf = (
            (ratio ** an_p[None, :])
            * (sp ** (an_p[None, :] + ad - an_p[:, None]))
            * sg
        )
        for ch in range(4):
            phi = math.atan2(
                0.5 * rp if (ch & 2) else -0.5 * rp,
                0.5 * rp if (ch & 1) else -0.5 * rp,
            )
            t_ch.append(scf * rr[ad] * np.exp(-1j * dnm * phi))
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c >= 0 and tree.src_end[c] > tree.src_start[c]:
                    mp[bi] += mp[c] @ t_ch[ch].T
    t2 = time.perf_counter()

    for lv in range(2, tree.max_depth + 1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        h_lv, sl = 2.0 * r_lvl[lv], s_lvl[lv]
        dnl = ns_p[None, :] - ns_p[:, None]
        ad = np.abs(dnl)
        sg = np.where((dnl < 0) & ((ad & 1) == 1), -1.0, 1.0) if is_helm else 1.0
        lsgn = 1.0 if is_helm else np.where((an_p & 1) == 1, -1.0, 1.0)[:, None]
        cf = lsgn * sg * (sl ** (an_p[:, None] + an_p[None, :] - ad))
        m2l_tbl: dict[tuple[int, int], np.ndarray] = {}
        for bi in range(b0, b1):
            ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
            if le <= ls:
                continue
            bix, biy = int(tree.coords_int[bi, 0]), int(tree.coords_int[bi, 1])
            for ki_i in range(ls, le):
                s = int(tree.list2_boxes[ki_i])
                key = (
                    bix - int(tree.coords_int[s, 0]),
                    biy - int(tree.coords_int[s, 1]),
                )
                mat = m2l_tbl.get(key)
                if mat is None:
                    rx, ry = key[0] * h_lv, key[1] * h_lv
                    z = k_val * math.hypot(rx, ry)
                    uu = np.array(
                        [
                            (hankel1(k, z) if is_helm else kv(k, z.real)) * (sl**k)
                            for k in range(2 * p + 1)
                        ],
                        dtype=np.complex128,
                    )
                    mat = cf * uu[ad] * np.exp(1j * dnl * math.atan2(ry, rx))
                    m2l_tbl[key] = mat
                lc[bi] += mp[s] @ mat.T
    t3 = time.perf_counter()

    am2_p = np.abs(ns_p - 2)
    ap2_p = np.abs(ns_p + 2)
    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        for ki_i in range(ls, le):
            s = int(tree.list3_boxes[ki_i])
            ss = s_lvl[int(tree.level[s])]
            f_b = _irr_basis(
                p + pad,
                tx[t0_b:t1_b] - tree.centers[s, 0],
                ty[t0_b:t1_b] - tree.centers[s, 1],
                ss,
            )
            u_c = mp[s] @ f_b[:, pad : pad + n_m].T
            pot[:, t0_b:t1_b] += (scale * u_c) if is_helm else np.real(scale * u_c)
            if grad is not None:
                fm = 0.5 * k_val * np.where(am1_p > an_p, 1.0 / ss, ss)
                fp = 0.5 * k_val * np.where(ap1_p > an_p, 1.0 / ss, ss)
                tm = (mp[s] * fm[None, :]) @ f_b[:, pad - 1 : pad - 1 + n_m].T
                tp = (mp[s] * fp[None, :]) @ f_b[:, pad + 1 : pad + 1 + n_m].T
                if is_helm:
                    gx_c, gy_c = tm - tp, 1j * (tm + tp)
                else:
                    gx_c, gy_c = -(tm + tp), 1j * (tp - tm)
                grad[:, 0, t0_b:t1_b] += (
                    (scale * gx_c) if is_helm else np.real(scale * gx_c)
                )
                grad[:, 1, t0_b:t1_b] += (
                    (scale * gy_c) if is_helm else np.real(scale * gy_c)
                )
            if hess is not None:
                sm2 = np.where(
                    am2_p == an_p,
                    1.0,
                    np.where(am2_p > an_p, 1.0 / (ss * ss), ss * ss),
                )
                sp2 = np.where(
                    ap2_p == an_p,
                    1.0,
                    np.where(ap2_p > an_p, 1.0 / (ss * ss), ss * ss),
                )
                dz2 = (0.25 * k_val * k_val) * (
                    (mp[s] * sm2[None, :]) @ f_b[:, pad - 2 : pad - 2 + n_m].T
                )
                dzb2 = (0.25 * k_val * k_val) * (
                    (mp[s] * sp2[None, :]) @ f_b[:, pad + 2 : pad + 2 + n_m].T
                )
                hxx_c = dz2 + dzb2 + lap2 * u_c
                hxy_c = 1j * (dz2 - dzb2)
                hyy_c = -(dz2 + dzb2) + lap2 * u_c
                hess[:, 0, t0_b:t1_b] += (
                    (scale * hxx_c) if is_helm else np.real(scale * hxx_c)
                )
                hess[:, 1, t0_b:t1_b] += (
                    (scale * hxy_c) if is_helm else np.real(scale * hxy_c)
                )
                hess[:, 2, t0_b:t1_b] += (
                    (scale * hyy_c) if is_helm else np.real(scale * hyy_c)
                )
    t4 = time.perf_counter()

    lsgn_1d = np.ones(n_m) if is_helm else np.where((an_p & 1) == 1, -1.0, 1.0)
    for bi in range(tree.n_boxes):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        sb = s_lvl[int(tree.level[bi])]
        for ki_i in range(ls, le):
            s = int(tree.list4_boxes[ki_i])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            h_b = _irr_basis(
                p + 1,
                tree.centers[bi, 0] - sx[s0:s1],
                tree.centers[bi, 1] - sy[s0:s1],
                sb,
            )
            if q_soa is not None:
                lc[bi] += (q_soa[:, s0:s1] @ h_b[:, (-ns_p) + (p + 1)]) * lsgn_1d[
                    None, :
                ]
            if d_soa is not None:
                dp = 0.5 * (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1])
                dm = 0.5 * (d_soa[:, 0, s0:s1] - 1j * d_soa[:, 1, s0:s1])
                m1, m2 = 1 - ns_p, -1 - ns_p
                f1 = k_val * np.where(np.abs(m1) > an_p, 1.0 / sb, sb)
                f2 = k_val * np.where(np.abs(m2) > an_p, 1.0 / sb, sb)
                lc[bi] += lsgn_1d[None, :] * (
                    (dm @ h_b[:, m1 + (p + 1)]) * f1[None, :]
                    + sign_p * (dp @ h_b[:, m2 + (p + 1)]) * f2[None, :]
                )
    t5 = time.perf_counter()

    for lv in range(2, tree.max_depth):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        rp, sp, sc_l = r_lvl[lv], s_lvl[lv], s_lvl[lv + 1]
        ratio = sc_l / sp
        rho = 0.5 * math.sqrt(2.0) * rp
        z = k_val * rho
        rr = np.array(
            [
                (jv(k, z) if is_helm else iv(k, z.real)) / (sp**k)
                for k in range(2 * p + 1)
            ],
            dtype=np.complex128,
        )
        t_ch = []
        dml = ns_p[None, :] - ns_p[:, None]
        ad = np.abs(dml)
        sg = np.where((dml < 0) & ((ad & 1) == 1), -1.0, 1.0) if is_helm else 1.0
        scf = (
            (ratio ** an_p[:, None])
            * (sp ** (an_p[:, None] + ad - an_p[None, :]))
            * sg
        )
        for ch in range(4):
            phi = math.atan2(
                0.5 * rp if (ch & 2) else -0.5 * rp,
                0.5 * rp if (ch & 1) else -0.5 * rp,
            )
            t_ch.append(scf * rr[ad] * np.exp(1j * dml * phi))
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c >= 0 and tree.tgt_end[c] > tree.tgt_start[c]:
                    lc[c] += lc[bi] @ t_ch[ch].T
    t6 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        sb = s_lvl[int(tree.level[bi])]
        f_b = _reg_basis(
            p + pad,
            tx[t0_b:t1_b] - tree.centers[bi, 0],
            ty[t0_b:t1_b] - tree.centers[bi, 1],
            sb,
            False,
        )
        u_c = lc[bi] @ f_b[:, pad : pad + n_m].T
        pot[:, t0_b:t1_b] += (scale * u_c) if is_helm else np.real(scale * u_c)
        if grad is not None:
            fm = 0.5 * k_val * np.where(am1_p < an_p, 1.0 / sb, sb)
            fp = 0.5 * k_val * np.where(ap1_p < an_p, 1.0 / sb, sb)
            tm = (lc[bi] * fm[None, :]) @ f_b[:, pad - 1 : pad - 1 + n_m].T
            tp = (lc[bi] * fp[None, :]) @ f_b[:, pad + 1 : pad + 1 + n_m].T
            if is_helm:
                gx_c, gy_c = tm - tp, 1j * (tm + tp)
            else:
                gx_c, gy_c = tm + tp, 1j * (tm - tp)
            grad[:, 0, t0_b:t1_b] += (
                (scale * gx_c) if is_helm else np.real(scale * gx_c)
            )
            grad[:, 1, t0_b:t1_b] += (
                (scale * gy_c) if is_helm else np.real(scale * gy_c)
            )
        if hess is not None:
            sm2 = np.where(
                am2_p == an_p, 1.0, np.where(am2_p < an_p, 1.0 / (sb * sb), sb * sb)
            )
            sp2 = np.where(
                ap2_p == an_p, 1.0, np.where(ap2_p < an_p, 1.0 / (sb * sb), sb * sb)
            )
            dz2 = (0.25 * k_val * k_val) * (
                (lc[bi] * sm2[None, :]) @ f_b[:, pad - 2 : pad - 2 + n_m].T
            )
            dzb2 = (0.25 * k_val * k_val) * (
                (lc[bi] * sp2[None, :]) @ f_b[:, pad + 2 : pad + 2 + n_m].T
            )
            hxx_c = dz2 + dzb2 + lap2 * u_c
            hxy_c = 1j * (dz2 - dzb2)
            hyy_c = -(dz2 + dzb2) + lap2 * u_c
            hess[:, 0, t0_b:t1_b] += (
                (scale * hxx_c) if is_helm else np.real(scale * hxx_c)
            )
            hess[:, 1, t0_b:t1_b] += (
                (scale * hxy_c) if is_helm else np.real(scale * hxy_c)
            )
            hess[:, 2, t0_b:t1_b] += (
                (scale * hyy_c) if is_helm else np.real(scale * hyy_c)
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
