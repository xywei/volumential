# SPDX-License-Identifier: MIT
"""Compact NumPy reference fallback and 2D holomorphic List-3/4 helpers."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from volumential.fmm.adaptive_native_fmm.types import AdaptiveKernelKind
from volumential.kernels.greens import direct_scalar_eval_numpy
from volumential.tree.adaptive import AdaptiveTree


def _direct_eval_numpy(
    dim: int, src: np.ndarray, tgt: np.ndarray, q: np.ndarray | None,
    dip: np.ndarray | None, kernel: AdaptiveKernelKind, kappa: float,
    helmholtz_k: complex, scale: complex, pg: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pure-NumPy vectorized direct summation (2D & 3D, chunked over targets)."""
    pot, grad, _ = direct_scalar_eval_numpy(
        dim, src, tgt, q, dip, kernel=kernel, kappa=kappa,
        helmholtz_k=helmholtz_k, scale=scale, pg=pg, chunk=256,
    )
    return pot, grad


def _accum_holo2d_out(
    val: np.ndarray, fp: np.ndarray | None, fpp: np.ndarray | None,
    t0: int, t1: int, scale: float, is_cauchy: bool,
    f0: np.ndarray | None, f1: np.ndarray | None, f2: np.ndarray | None,
    pot: np.ndarray | None, grad: np.ndarray | None, hess: np.ndarray | None,
) -> None:
    """Accumulate holomorphic ``(val, fp, fpp)`` into Cauchy or Laplace outputs."""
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
    *, skip_pair: Any = None,
) -> None:
    """Shared List-3 M2P for 2D Laplace and holomorphic Cauchy far-field."""
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)
    k2 = (ks * (ks + 1.0))[None, :]
    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1 <= t0:
            continue
        zt = tx[t0:t1] + 1j * ty[t0:t1]
        for ki in range(ls, le):
            s = int(tree.list3_boxes[ki])
            if skip_pair is not None and skip_pair(bi, s):
                continue
            rs = r_lvl[int(tree.level[s])]
            inv_rs = 1.0 / rs
            zd = zt - (tree.centers[s, 0] + 1j * tree.centers[s, 1])
            w = rs / zd
            wp = np.vander(w, N=p + 1, increasing=True)
            a0, m1 = mp[s, :, 0], mp[s, :, 1:]
            val = m1 @ wp[:, 1:].T
            if not is_cauchy:
                val = val + a0[:, None] * np.log(np.abs(zd))[None, :]
            fp = fpp = None
            if pg >= 2:
                fp = -inv_rs * (w * w)[None, :] * ((m1 * ks[None, :]) @ wp[:, :p].T)
                if not is_cauchy:
                    fp = fp + a0[:, None] / zd[None, :]
            if pg == 3:
                fpp = (inv_rs**2) * (w**3)[None, :] * ((m1 * k2) @ wp[:, :p].T)
                if not is_cauchy:
                    fpp = fpp - a0[:, None] / (zd * zd)[None, :]
            _accum_holo2d_out(
                val, fp, fpp, t0, t1, scale, is_cauchy, f0, f1, f2, pot, grad, hess
            )


def _eval_holo2d_list4_np(
    tree: AdaptiveTree, r_lvl: list[float] | tuple[float, ...], p: int,
    is_cauchy: bool, q_soa: np.ndarray | None, d_soa: np.ndarray | None,
    a_soa: np.ndarray | None, b_soa: np.ndarray | None,
    loc_r: np.ndarray, loc_i: np.ndarray | None = None,
    *, skip_pair: Any = None,
) -> None:
    """Shared List-4 P2L into complex or split ``(loc_r, loc_i)`` arrays."""
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    ks, p0_i = np.arange(1, p + 1, dtype=np.float64), (0 if is_cauchy else 1)
    sgn = np.where((np.arange(p0_i, p + 1) & 1) == p0_i, 1.0, -1.0)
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
            if skip_pair is not None and skip_pair(bi, s):
                continue
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            z0 = zb - (sx[s0:s1] + 1j * sy[s0:s1])
            u = rb / z0
            up = np.power(
                u[:, None], np.arange(1, p + (3 if is_cauchy else 2))[None]
            )
            if is_cauchy:
                if a_soa is not None:
                    _add(
                        bi, slice(None),
                        ((a_soa[:, s0:s1] * inv_rb) @ up[:, : p + 1]) * sgn[None],
                    )
                if b_soa is not None:
                    wt = (sgn * (ls_arr + 1.0))[None, :]
                    _add(
                        bi, slice(None),
                        ((b_soa[:, s0:s1] * (inv_rb**2)) @ up[:, 1 : p + 2]) * wt,
                    )
            else:
                if q_soa is not None:
                    qs = q_soa[:, s0:s1]
                    loc_r[bi, :, 0] += qs @ np.log(np.abs(z0))
                    _add(bi, slice(1, None), (qs @ up[:, :p]) * (sgn / ks)[None, :])
                if d_soa is not None:
                    dc = (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]) * inv_rb
                    _add(bi, 0, -(dc @ u))
                    _add(bi, slice(1, None), (dc @ up[:, 1 : p + 1]) * sgn[None, :])


def _eval_adaptive_fmm_numpy(
    tree: AdaptiveTree, q_soa: np.ndarray | None, dip_soa: np.ndarray | None, *,
    kernel: AdaptiveKernelKind, order: int, tol: float, kappa: float,
    helmholtz_k: complex, scale: complex, pg: int,
    skip_list1: bool = False, return_hess: bool = False,
) -> Any:
    """Exact pure-NumPy reference evaluator via ``direct_scalar_eval_numpy``."""
    del order, tol
    t0 = time.perf_counter()
    pot, grad, hess = direct_scalar_eval_numpy(
        tree.dim, tree.src_soa, tree.tgt_soa, q_soa, dip_soa,
        kernel=kernel, kappa=kappa, helmholtz_k=helmholtz_k,
        scale=scale, pg=pg, chunk=256,
    )
    if skip_list1:
        for b in tree.leaf_boxes:
            bi = int(b)
            t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
            if t1_b <= t0_b:
                continue
            t_sub = tree.tgt_soa[:, t0_b:t1_b]
            l1s, l1e = int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
            for k in range(l1s, l1e):
                sb = int(tree.list1_boxes[k])
                s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                if s1 <= s0:
                    continue
                p_s, g_s, h_s = direct_scalar_eval_numpy(
                    tree.dim, tree.src_soa[:, s0:s1], t_sub,
                    None if q_soa is None else q_soa[:, s0:s1],
                    None if dip_soa is None else dip_soa[:, :, s0:s1],
                    kernel=kernel, kappa=kappa, helmholtz_k=helmholtz_k,
                    scale=scale, pg=pg, chunk=256,
                )
                pot[:, t0_b:t1_b] -= p_s
                if grad is not None and g_s is not None:
                    grad[:, :, t0_b:t1_b] -= g_s
                if hess is not None and h_s is not None:
                    hess[:, :, t0_b:t1_b] -= h_s
    dt_s = time.perf_counter() - t0
    timings = {
        "p2m_s": 0.0, "m2m_s": 0.0, "m2l_s": 0.0, "list3_s": 0.0,
        "list4_s": 0.0, "l2l_s": 0.0, "l2p_s": 0.0, "near_list1_s": dt_s,
    }
    return (pot, grad, hess, timings) if return_hess else (pot, grad, timings)
