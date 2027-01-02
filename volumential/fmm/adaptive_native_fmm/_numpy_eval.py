# SPDX-License-Identifier: MIT
"""Unified pure-NumPy/SciPy reference evaluators for 2D and 3D adaptive FMM."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy.special import hankel1, iv, jv, kv

from volumential.fmm.adaptive_native_fmm._operators import (
    _bessel2d_m2l_tables_cached,
    _bessel2d_m2m_l2l_tables_cached,
    _build_m2l_3d_helm_ops_cached,
    _build_m2l_3d_ops_cached,
    _build_octant_m2m_helm3d_cached,
    _build_octant_m2m_matrix_cached,
    _lap2d_m2l_tables_cached,
    _lap2d_m2m_l2l_tables_cached,
)
from volumential.fmm.adaptive_native_fmm.types import AdaptiveKernelKind
from volumential.kernels.greens import direct_scalar_eval_numpy
from volumential.kernels.special_functions import (
    eval_reduced_bessel_h_3d as _eval_reduced_bessel_h_3d_np,
    eval_reduced_bessel_i_3d as _eval_reduced_bessel_i_np,
    eval_reduced_bessel_j_3d as _eval_reduced_bessel_j_3d_np,
    eval_reduced_bessel_k_3d as _eval_reduced_bessel_k_np,
    eval_schmidt_solid_harmonics as _eval_schmidt_solid_harmonics_np,
    schmidt_diff_csr as _schmidt_diff_csr,
    schmidt_mode_parities as _schmidt_mode_parities,
)
from volumential.tree.adaptive import AdaptiveTree


_HESS_3D_PAIRS = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


def _stage_dict(ts: list[float]) -> dict[str, float]:
    """Convert 8 stage timestamps into the canonical 7-stage timing dict."""
    keys = ("p2m_s", "m2m_s", "m2l_s", "list3_s", "list4_s", "l2l_s", "l2p_s")
    return {k: ts[i + 1] - ts[i] for i, k in enumerate(keys)}


def _apply_csr_np(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, arr: np.ndarray
) -> np.ndarray:
    """Apply sparse CSR matrix ``D`` along the last axis of *arr*."""
    out = np.zeros_like(arr)
    for r in range(int(offs.shape[0]) - 1):
        s, e = int(offs[r]), int(offs[r + 1])
        if e > s:
            out[..., r] = np.tensordot(arr[..., cols[s:e]], vals[s:e], axes=(-1, 0))
    return out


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
                k2 = (ks * (ks + 1.0))[None, :]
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


def _run_2d_quad_pass_np(
    tree: AdaptiveTree, arr: np.ndarray, mats_for_lv: Any, *, upward: bool
) -> None:
    """Apply 2D 4-quadrant M2M (upward) or L2L (downward) translation pass."""
    lvs = range(tree.max_depth - 1, 1, -1) if upward else range(2, tree.max_depth)
    st, en = (
        (tree.src_start, tree.src_end) if upward else (tree.tgt_start, tree.tgt_end)
    )
    for lv in lvs:
        mats = mats_for_lv(lv)
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or en[bi] <= st[bi]:
                continue
            for q in range(4):
                c = int(tree.children[bi, q])
                if c >= 0 and en[c] > st[c]:
                    arr[bi if upward else c] += arr[c if upward else bi] @ mats[q].T


def _eval_2d_holo_far_np(
    tree: AdaptiveTree, *, is_cauchy: bool, order: int, nd: int, scale: float,
    pg: int, q_soa: np.ndarray | None = None, d_soa: np.ndarray | None = None,
    a_soa: np.ndarray | None = None, b_soa: np.ndarray | None = None,
    pot: np.ndarray | None = None, grad: np.ndarray | None = None,
    hess: np.ndarray | None = None,
) -> tuple[Any, Any, Any, dict[str, float]]:
    """Shared pure-NumPy 2D Laplace / holomorphic Cauchy far-field."""
    p, cdt = int(order), np.complex128
    mp = np.zeros((tree.n_boxes, nd, p + 1), cdt)
    lc = np.zeros((tree.n_boxes, nd, p + 1), cdt)
    f0 = np.zeros((nd, tree.n_tgt), cdt) if is_cauchy else None
    f1 = np.zeros((nd, tree.n_tgt), cdt) if (is_cauchy and pg >= 2) else None
    f2 = np.zeros((nd, tree.n_tgt), cdt) if (is_cauchy and pg == 3) else None
    r_lvl = [0.5 * tree.root_extent / (1 << k) for k in range(tree.max_depth + 2)]
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)
    m2m_r, m2m_i, l2l_r, l2l_i = _lap2d_m2m_l2l_tables_cached(p)
    m2m_c, l2l_c = m2m_r + 1j * m2m_i, l2l_r + 1j * l2l_i
    m2l_r, m2l_i = _lap2d_m2l_tables_cached(p)
    m2l_c = m2l_r + 1j * m2l_i
    if is_cauchy:
        m2m_c, m2l_c = m2m_c.copy(), m2l_c.copy()
        m2m_c[:, :, 0] = 0.0
        m2l_c[:, :, 0] = 0.0

    ts = [time.perf_counter()]
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        ir = 1.0 / r_lvl[int(tree.level[bi])]
        dz = (
            (sx[s0:s1] - tree.centers[bi, 0])
            + 1j * (sy[s0:s1] - tree.centers[bi, 1])
        )
        wp = np.vander(dz * ir, N=p + 1, increasing=True)
        if is_cauchy:
            if a_soa is not None:
                mp[bi, :, 1:] += (a_soa[:, s0:s1] * ir) @ wp[:, :p]
            if b_soa is not None and p >= 2:
                km = np.arange(1, p, dtype=np.float64)[None, :]
                mp[bi, :, 2:] += (
                    (b_soa[:, s0:s1] * (ir * ir)) @ wp[:, : p - 1]
                ) * km
        else:
            if q_soa is not None:
                mp[bi, :, 0] += np.sum(q_soa[:, s0:s1], axis=1)
                mp[bi, :, 1:] -= (q_soa[:, s0:s1] @ wp[:, 1:]) / ks[None, :]
            if d_soa is not None:
                dc = (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]) * ir
                mp[bi, :, 1:] -= dc @ wp[:, :p]
    ts.append(time.perf_counter())
    _run_2d_quad_pass_np(tree, mp, lambda _lv: m2m_c, upward=True)
    ts.append(time.perf_counter())

    for bi in range(tree.n_boxes):
        ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
        if le <= ls:
            continue
        log_h = math.log(2.0 * r_lvl[int(tree.level[bi])])
        for ki in range(ls, le):
            s = int(tree.list2_boxes[ki])
            dx = int(tree.coords_int[bi, 0] - tree.coords_int[s, 0])
            dy = int(tree.coords_int[bi, 1] - tree.coords_int[s, 1])
            lc[bi] += mp[s] @ m2l_c[(dx + 3) * 7 + (dy + 3)].T
            if not is_cauchy:
                lc[bi, :, 0] += mp[s, :, 0] * log_h
    ts.append(time.perf_counter())
    _eval_holo2d_list3_np(
        tree, r_lvl, mp, p, scale, pg, is_cauchy, f0, f1, f2, pot, grad, hess
    )
    ts.append(time.perf_counter())
    _eval_holo2d_list4_np(tree, r_lvl, p, is_cauchy, q_soa, d_soa, a_soa, b_soa, lc)
    ts.append(time.perf_counter())
    _run_2d_quad_pass_np(tree, lc, lambda _lv: l2l_c, upward=False)
    ts.append(time.perf_counter())

    k2 = np.arange(2, p + 1, dtype=np.float64)
    k2f = (k2 * (k2 - 1.0))[None, :]
    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        ir = 1.0 / r_lvl[int(tree.level[bi])]
        dz = (tx[t0_b:t1_b] - tree.centers[bi, 0]) + 1j * (
            ty[t0_b:t1_b] - tree.centers[bi, 1]
        )
        wp = np.vander(dz * ir, N=p + 1, increasing=True)
        val = lc[bi] @ wp.T
        fp = ir * ((lc[bi, :, 1:] * ks[None, :]) @ wp[:, :p].T) if pg >= 2 else None
        fpp = (
            (ir * ir) * ((lc[bi, :, 2:] * k2f) @ wp[:, : p - 1].T)
            if (pg == 3 and p >= 2)
            else None
        )
        _accum_holo2d_out(
            val, fp, fpp, t0_b, t1_b, scale, is_cauchy, f0, f1, f2, pot, grad, hess
        )
    ts.append(time.perf_counter())
    return f0, f1, f2, _stage_dict(ts)


def _eval_lap2d_far_np(
    tree: AdaptiveTree, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *,
    order: int, scale: float, pg: int, pot: np.ndarray, grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 2D Laplace far-field engine (Lists 2/3/4, ``pg=1..3``)."""
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    return _eval_2d_holo_far_np(
        tree, is_cauchy=False, order=order, nd=nd, scale=scale, pg=pg,
        q_soa=q_soa, d_soa=d_soa, pot=pot, grad=grad, hess=hess,
    )[3]


def _eval_cauchy2d_far_np(
    tree: AdaptiveTree, a_soa: np.ndarray | None, b_soa: np.ndarray | None, *,
    order: int, pg: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, float]]:
    """Pure-NumPy 2D holomorphic Cauchy far-field (Lists 2/3/4, ``pg=1..3``)."""
    nd = int(a_soa.shape[0]) if a_soa is not None else int(b_soa.shape[0])  # type: ignore[union-attr]
    f0, f1, f2, tm = _eval_2d_holo_far_np(
        tree, is_cauchy=True, order=order, nd=nd, scale=1.0, pg=pg,
        a_soa=a_soa, b_soa=b_soa,
    )
    assert f0 is not None
    return f0, f1, f2, tm


def _eval_bessel2d_far_np(
    tree: AdaptiveTree, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *,
    is_helm: bool, order: int, k_val: complex, scale: complex, pg: int,
    pot: np.ndarray, grad: np.ndarray | None, hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 2D Yukawa/Helmholtz Graf far-field (Lists 2/3/4)."""
    p, n_m = int(order), 2 * int(order) + 1
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    mp = np.zeros((tree.n_boxes, nd, n_m), dtype=np.complex128)
    lc = np.zeros_like(mp)
    r_lvl = [0.5 * tree.root_extent / (1 << k) for k in range(tree.max_depth + 2)]
    s_lvl = [min(max(abs(k_val) * r, 1.0e-12), 1.0) for r in r_lvl]
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    pad, lap2 = (2 if pg == 3 else 1), (-0.5 if is_helm else 0.5) * k_val * k_val
    sign_p = -1.0 if is_helm else 1.0
    ns_p = np.arange(-p, p + 1)
    an, am1, ap1 = np.abs(ns_p), np.abs(ns_p - 1), np.abs(ns_p + 1)
    am2, ap2 = np.abs(ns_p - 2), np.abs(ns_p + 2)
    kr_v, ki_v = float(k_val.real), float(k_val.imag) if is_helm else 0.0
    lsgn = np.ones(n_m) if is_helm else np.where((an & 1) == 1, -1.0, 1.0)

    def _add_out(dst: np.ndarray, sl: Any, val: np.ndarray) -> None:
        v = scale * val
        dst[sl] += v if is_helm else np.real(v)

    def _basis(
        nm: int, x: np.ndarray, y: np.ndarray, sb: float,
        *, sing: bool, conj: bool = False,
    ) -> np.ndarray:
        z, ns = k_val * np.hypot(x, y), np.arange(-nm, nm + 1)
        ans = np.abs(ns)
        fn = (
            (lambda n: hankel1(n, z) * sb**n)
            if (sing and is_helm)
            else (
                (lambda n: kv(n, np.real(z)) * sb**n)
                if sing
                else (
                    (lambda n: jv(n, z) / sb**n)
                    if is_helm
                    else (lambda n: iv(n, np.real(z)) / sb**n)
                )
            )
        )
        vals = np.column_stack([fn(n) for n in range(nm + 1)])
        ph = (-1j if conj else 1j) * np.arctan2(y, x)[:, None] * ns[None, :]
        out = vals[:, ans] * np.exp(ph)
        if is_helm:
            out[:, (ns < 0) & ((ans & 1) == 1)] *= -1.0
        return out

    def _eval_blk(
        cf: np.ndarray, fb: np.ndarray, sb: float, t0_b: int, t1_b: int,
        *, loc_f: bool,
    ) -> None:
        u_c = cf @ fb[:, pad : pad + n_m].T
        _add_out(pot, (slice(None), slice(t0_b, t1_b)), u_c)
        if grad is not None:
            cm, cp = ((am1 < an), (ap1 < an)) if loc_f else ((am1 > an), (ap1 > an))
            fm = 0.5 * k_val * np.where(cm, 1.0 / sb, sb)
            fp = 0.5 * k_val * np.where(cp, 1.0 / sb, sb)
            tm = (cf * fm[None, :]) @ fb[:, pad - 1 : pad - 1 + n_m].T
            tp = (cf * fp[None, :]) @ fb[:, pad + 1 : pad + 1 + n_m].T
            if is_helm:
                gx, gy = tm - tp, 1j * (tm + tp)
            elif loc_f:
                gx, gy = tm + tp, 1j * (tm - tp)
            else:
                gx, gy = -(tm + tp), 1j * (tp - tm)
            _add_out(grad, (slice(None), 0, slice(t0_b, t1_b)), gx)
            _add_out(grad, (slice(None), 1, slice(t0_b, t1_b)), gy)
        if hess is not None:
            s2 = sb * sb
            c2m, c2p = (
                ((am2 < an), (ap2 < an)) if loc_f else ((am2 > an), (ap2 > an))
            )
            sm2 = np.where(am2 == an, 1.0, np.where(c2m, 1.0 / s2, s2))
            sp2 = np.where(ap2 == an, 1.0, np.where(c2p, 1.0 / s2, s2))
            qk2 = 0.25 * k_val * k_val
            dz2 = qk2 * ((cf * sm2[None, :]) @ fb[:, pad - 2 : pad - 2 + n_m].T)
            db2 = qk2 * ((cf * sp2[None, :]) @ fb[:, pad + 2 : pad + 2 + n_m].T)
            for idx_h, vh in enumerate(
                (dz2 + db2 + lap2 * u_c, 1j * (dz2 - db2), -(dz2 + db2) + lap2 * u_c)
            ):
                _add_out(hess, (slice(None), idx_h, slice(t0_b, t1_b)), vh)

    def _lv_tr(lv: int, *, up: bool) -> np.ndarray:
        mr, mi, lr, li = _bessel2d_m2m_l2l_tables_cached(
            is_helm, p, kr_v, ki_v, s_lvl[lv], s_lvl[lv + 1],
            tree.root_extent / float(1 << (lv + 1)),
        )
        return (mr + 1j * mi) if up else (lr + 1j * li)

    ts = [time.perf_counter()]
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        sb = s_lvl[int(tree.level[bi])]
        fb = _basis(
            p + 1, sx[s0:s1] - tree.centers[bi, 0],
            sy[s0:s1] - tree.centers[bi, 1], sb, sing=False, conj=True,
        )
        if q_soa is not None:
            mp[bi] += q_soa[:, s0:s1] @ fb[:, 1 : 2 * p + 2]
        if d_soa is not None:
            dp = 0.5 * (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1])
            dm = 0.5 * (d_soa[:, 0, s0:s1] - 1j * d_soa[:, 1, s0:s1])
            w1 = (k_val * np.where(am1 < an, 1.0 / sb, sb))[None, :]
            w2 = (k_val * np.where(ap1 < an, 1.0 / sb, sb))[None, :]
            mp[bi] += (
                (dm @ fb[:, :n_m]) * w1 + sign_p * (dp @ fb[:, 2 : n_m + 2]) * w2
            )
    ts.append(time.perf_counter())
    _run_2d_quad_pass_np(tree, mp, lambda lv: _lv_tr(lv, up=True), upward=True)
    ts.append(time.perf_counter())

    for lv in range(2, tree.max_depth + 1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0 or int(tree.list2_offsets[b1]) <= int(tree.list2_offsets[b0]):
            continue
        mr, mi = _bessel2d_m2l_tables_cached(
            is_helm, p, kr_v, ki_v, s_lvl[lv], tree.root_extent / float(1 << lv)
        )
        mc_m = mr + 1j * mi
        for bi in range(b0, b1):
            l2s, l2e = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
            for ki_i in range(l2s, l2e):
                s = int(tree.list2_boxes[ki_i])
                dx = int(tree.coords_int[bi, 0] - tree.coords_int[s, 0])
                dy = int(tree.coords_int[bi, 1] - tree.coords_int[s, 1])
                lc[bi] += mp[s] @ mc_m[(dx + 3) * 7 + (dy + 3)].T
    ts.append(time.perf_counter())

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        l3s, l3e = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        for ki_i in range(l3s, l3e):
            s = int(tree.list3_boxes[ki_i])
            ss = s_lvl[int(tree.level[s])]
            fb = _basis(
                p + pad, tx[t0_b:t1_b] - tree.centers[s, 0],
                ty[t0_b:t1_b] - tree.centers[s, 1], ss, sing=True,
            )
            _eval_blk(mp[s], fb, ss, t0_b, t1_b, loc_f=False)
    ts.append(time.perf_counter())

    for bi in range(tree.n_boxes):
        sb = s_lvl[int(tree.level[bi])]
        l4s, l4e = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        for ki_i in range(l4s, l4e):
            s = int(tree.list4_boxes[ki_i])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            hb = _basis(
                p + 1, tree.centers[bi, 0] - sx[s0:s1],
                tree.centers[bi, 1] - sy[s0:s1], sb, sing=True,
            )
            if q_soa is not None:
                lc[bi] += (q_soa[:, s0:s1] @ hb[:, (-ns_p) + p + 1]) * lsgn[None, :]
            if d_soa is not None:
                dp = 0.5 * (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1])
                dm = 0.5 * (d_soa[:, 0, s0:s1] - 1j * d_soa[:, 1, s0:s1])
                m1, m2 = 1 - ns_p, -1 - ns_p
                w1 = (k_val * np.where(np.abs(m1) > an, 1.0 / sb, sb))[None, :]
                w2 = (k_val * np.where(np.abs(m2) > an, 1.0 / sb, sb))[None, :]
                t1 = (dm @ hb[:, m1 + p + 1]) * w1
                t2 = sign_p * (dp @ hb[:, m2 + p + 1]) * w2
                lc[bi] += lsgn[None, :] * (t1 + t2)
    ts.append(time.perf_counter())
    _run_2d_quad_pass_np(tree, lc, lambda lv: _lv_tr(lv, up=False), upward=False)
    ts.append(time.perf_counter())

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b > t0_b:
            sb = s_lvl[int(tree.level[bi])]
            fb = _basis(
                p + pad, tx[t0_b:t1_b] - tree.centers[bi, 0],
                ty[t0_b:t1_b] - tree.centers[bi, 1], sb, sing=False,
            )
            _eval_blk(lc[bi], fb, sb, t0_b, t1_b, loc_f=True)
    ts.append(time.perf_counter())
    return _stage_dict(ts)


def _rot_sh_np(p: int, w_pack: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """Apply block-diagonal Wigner axis rotation to ``(..., (p+1)^2)``."""
    out = np.zeros_like(arr)
    for n in range(p + 1):
        s0, w = n * n, 2 * n + 1
        out[..., s0 : s0 + w] = arr[..., s0 : s0 + w] @ w_pack[s0 : s0 + w, :w].T
    return out


def _m2l_3d_axis_np(
    p: int, ax: int, nd: int, inv_h: float, is_helm: bool, ops: Any,
    entry: tuple[np.ndarray, ...], mp: np.ndarray, loc: np.ndarray,
) -> None:
    """Run one 3D real or Helmholtz 6-cone M2L axis-pair in pure NumPy."""
    act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
    wf = None if ax == 0 else (ops.w_z2y if ax == 1 else ops.w_z2x)
    wb = None if ax == 0 else (ops.w_y2z if ax == 1 else ops.w_x2z)
    n_exp, rm = ops.mode_counts[ax], ops.ring_of_mode[ax]
    rad_e = (ops.rad_even_re + 1j * ops.rad_even_im) if is_helm else ops.rad_even_val
    rad_o = (ops.rad_odd_re + 1j * ops.rad_odd_im) if is_helm else ops.rad_odd_val
    rad_l = (ops.rad_e2l_re + 1j * ops.rad_e2l_im) if is_helm else ops.rad_e2l_val
    n0 = ops.n_ch_even if is_helm else ops.n_ch_re
    a0 = ops.az_even[ax] if is_helm else ops.az_m2e_re[ax]
    a1 = ops.az_odd[ax] if is_helm else ops.az_m2e_im[ax]
    ew = 2 * n_exp if is_helm else n_exp
    ep = np.zeros((act_s.size, nd, ew), dtype=np.complex128)
    en = np.zeros_like(ep)
    for si, sb in enumerate(act_s):
        ms = mp[int(sb)] if wf is None else _rot_sh_np(p, wf, mp[int(sb)])
        ev = np.einsum("dck,clk->dcl", ms[:, ops.rad_even_col], rad_e)
        od = np.einsum("dck,clk->dcl", ms[:, ops.rad_odd_col], rad_o)
        for dst, w_c in ((ep, ev + od), (en, ev - od)):
            t0 = np.einsum("mc,dcm->dm", a0, w_c[:, :n0, rm])
            t1 = np.einsum("mc,dcm->dm", a1, w_c[:, n0:, rm])
            if is_helm:
                dst[si, :, :n_exp], dst[si, :, n_exp:] = t0 + t1, t0 - t1
            else:
                dst[si] = t0 + 1j * t1
    c0, c1 = 2 * ax, 2 * ax + 1
    if is_helm:
        sp = np.concatenate([
            ops.shift_pos_re[c0] + 1j * ops.shift_pos_im[c0],
            ops.shift_neg_re[c0] + 1j * ops.shift_neg_im[c0],
        ], axis=1)
        sn = np.concatenate([
            ops.shift_pos_re[c1] + 1j * ops.shift_pos_im[c1],
            ops.shift_neg_re[c1] + 1j * ops.shift_neg_im[c1],
        ], axis=1)
        az_w = ops.az_w_re[ax] + 1j * ops.az_w_im[ax]
    else:
        sp = ops.shift_re[c0] + 1j * ops.shift_im[c0]
        sn = ops.shift_re[c1] + 1j * ops.shift_im[c1]
        a_adj = ops.az_e2l[ax]
    dt_c: Any = np.complex128 if is_helm else np.float64
    for ti, tb in enumerate(act_t):
        ap = np.zeros((nd, ew), dtype=np.complex128)
        an = np.zeros_like(ap)
        for k in range(int(ps[ti]), int(ps[ti + 1])):
            ap += ep[int(psi[k])] * sp[int(pci[k])][None, :]
        for k in range(int(ns_a[ti]), int(ns_a[ti + 1])):
            an += en[int(nsi[k])] * sn[int(nci[k])][None, :]
        cp_c = np.zeros((nd, ops.n_ch, ops.n_lam), dtype=dt_c)
        cn_c = np.zeros_like(cp_c)
        if is_helm:
            p0a = (ap[:, :n_exp] + ap[:, n_exp:]) * az_w[None, :]
            p1a = (ap[:, :n_exp] - ap[:, n_exp:]) * az_w[None, :]
            n0a = (an[:, :n_exp] + an[:, n_exp:]) * az_w[None, :]
            n1a = (an[:, :n_exp] - an[:, n_exp:]) * az_w[None, :]
        for j in range(ops.n_lam):
            p0, p1 = int(ops.ring_starts[ax][j]), int(ops.ring_starts[ax][j + 1])
            if is_helm:
                cp_c[:, :n0, j] = p0a[:, p0:p1] @ a0[p0:p1]
                cp_c[:, n0:, j] = p1a[:, p0:p1] @ a1[p0:p1]
                cn_c[:, :n0, j] = n0a[:, p0:p1] @ a0[p0:p1]
                cn_c[:, n0:, j] = n1a[:, p0:p1] @ a1[p0:p1]
            else:
                cp_c[:, :n0, j] = np.real(ap[:, p0:p1]) @ a_adj[p0:p1, :n0]
                cp_c[:, n0:, j] = np.imag(ap[:, p0:p1]) @ a_adj[p0:p1, n0:]
                cn_c[:, :n0, j] = np.real(an[:, p0:p1]) @ a_adj[p0:p1, :n0]
                cn_c[:, n0:, j] = np.imag(an[:, p0:p1]) @ a_adj[p0:p1, n0:]
        comb = (
            cp_c[:, ops.sh_to_ch, :]
            + ops.sh_z_par[None, :, None] * cn_c[:, ops.sh_to_ch, :]
        )
        lb = inv_h * np.sum(comb * rad_l[None, :, :], axis=2)
        loc[int(tb)] += lb if wb is None else _rot_sh_np(p, wb, lb)


def _eval_fmm3d_far_np(
    tree: AdaptiveTree, q_soa: np.ndarray | None, d_soa: np.ndarray | None, *,
    kernel: AdaptiveKernelKind, order: int, tol: float, kappa: float,
    helmholtz_k: complex, scale: float, pg: int, pot: np.ndarray,
    grad: np.ndarray | None, hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 3D Laplace/Yukawa/Helmholtz far-field (``pg=1..3``)."""
    from volumential.fmm.adaptive_native_fmm.direct import _build_3d_cone_plans

    p, n_sh = int(order), (int(order) + 1) ** 2
    is_helm, is_yuk = kernel == "helmholtz", kernel == "yukawa"
    dt: Any = np.complex128 if is_helm else np.float64
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    mp = np.zeros((tree.n_boxes, nd, n_sh), dt)
    loc = np.zeros((tree.n_boxes, nd, n_sh), dt)
    ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = _schmidt_diff_csr(p)
    d_ops = ((ox, cx_d, vx), (oy, cy_d, vy), (oz, cz_d, vz))
    pars = _schmidt_mode_parities(p)
    oct_sgn = [
        np.where(
            (((pars & (q ^ 7)) & 1) ^ (((pars & (q ^ 7)) >> 1) & 1)
             ^ (((pars & (q ^ 7)) >> 2) & 1)) != 0, -1.0, 1.0,
        )
        for q in range(8)
    ]
    sx, sy, sz = tree.src_soa[0], tree.src_soa[1], tree.src_soa[2]
    tx, ty, tz = tree.tgt_soa[0], tree.tgt_soa[1], tree.tgt_soa[2]

    def _rad(pm: int, r_p: np.ndarray, *, sing: bool) -> np.ndarray:
        if is_helm:
            fn = (
                _eval_reduced_bessel_h_3d_np
                if sing else _eval_reduced_bessel_j_3d_np
            )
            return fn(pm, helmholtz_k * r_p)
        if is_yuk:
            fn = _eval_reduced_bessel_k_np if sing else _eval_reduced_bessel_i_np
            return fn(pm, kappa * r_p)
        return np.ones((r_p.shape[0], pm + 1))

    def _sh_d(
        h_sh: np.ndarray, need: int
    ) -> tuple[list[np.ndarray], list[np.ndarray]]:
        d1 = [_apply_csr_np(*op, h_sh) for op in d_ops] if need >= 2 else []
        d2 = (
            [_apply_csr_np(*d_ops[b], d1[a]) for a, b in _HESS_3D_PAIRS]
            if need == 3 else []
        )
        return d1, d2

    def _eval_3d(
        cf: np.ndarray, h_sh: np.ndarray, d1: list[np.ndarray], d2: list[np.ndarray],
        cu: tuple[np.ndarray, np.ndarray, np.ndarray], rad: np.ndarray,
        t0_b: int, t1_b: int, *, loc_f: bool, fp: float, fg: float, fh: float,
        inv_r: np.ndarray | None = None, g2: Any = 0.0,
    ) -> None:
        rp = np.ones_like(cu[0]) if loc_f else inv_r.copy()  # type: ignore[union-attr]
        for n in range(p + 1):
            sl, r0 = slice(n * n, (n + 1) ** 2), rad[:, n]
            sh_n = cf[:, sl] @ h_sh[:, sl].T
            pot[:, t0_b:t1_b] += fp * (sh_n * (r0 * rp)[None, :])
            rp_g = rp if loc_f else (rp * inv_r)  # type: ignore[operator]
            sd: list[np.ndarray] = []
            c1_sc = (g2 / float(2 * n + 3)) if loc_f else -float(2 * n + 1)
            if grad is not None:
                c1 = c1_sc * rad[:, n + 1]
                sd = [cf[:, sl] @ d1[a][:, sl].T for a in range(3)]
                for a in range(3):
                    grad[:, a, t0_b:t1_b] += fg * rp_g[None, :] * (
                        r0[None, :] * sd[a] + (c1 * cu[a])[None, :] * sh_n
                    )
            if hess is not None:
                rp_h = rp if loc_f else (rp_g * inv_r)  # type: ignore[operator]
                c1 = c1_sc * rad[:, n + 1]
                c2_sc = (
                    (g2 * g2) / float((2 * n + 3) * (2 * n + 5))
                    if loc_f
                    else float((2 * n + 1) * (2 * n + 3))
                )
                c2 = c2_sc * rad[:, n + 2]
                for hi, (a, b) in enumerate(_HESS_3D_PAIRS):
                    tc1 = (
                        cu[a][None, :] * sd[b] + cu[b][None, :] * sd[a]
                        + (sh_n if a == b else 0.0)
                    )
                    hess[:, hi, t0_b:t1_b] += fh * rp_h[None, :] * (
                        r0[None, :] * (cf[:, sl] @ d2[hi][:, sl].T)
                        + c1[None, :] * tc1
                        + (c2 * cu[a] * cu[b])[None, :] * sh_n
                    )
            rp = rp_g

    def _oct_pass(*, is_l2l: bool) -> None:
        arr = loc if is_l2l else mp
        st, en = (
            (tree.tgt_start, tree.tgt_end)
            if is_l2l else (tree.src_start, tree.src_end)
        )
        lvs = (
            range(2, tree.max_depth)
            if is_l2l else range(tree.max_depth - 1, 1, -1)
        )
        for lv in lvs:
            b0 = int(tree.level_box_starts[lv])
            b1 = int(tree.level_box_starts[lv + 1])
            if b1 <= b0:
                continue
            hc = tree.root_extent / float(1 << (lv + 1))
            if is_helm:
                khc = helmholtz_k * hc
                tr, ti = _build_octant_m2m_helm3d_cached(
                    p, float(f"{khc.real:.12g}"), float(f"{khc.imag:.12g}")
                )
                tm: np.ndarray = tr + 1j * ti
            else:
                gk = float(f"{kappa * hc:.12g}") if is_yuk else 0.0
                tm = _build_octant_m2m_matrix_cached(p, gk)
            op = tm if is_l2l else tm.T
            for bi in range(b0, b1):
                if tree.is_leaf[bi] or en[bi] <= st[bi]:
                    continue
                for q in range(8):
                    c = int(tree.children[bi, q])
                    if c >= 0 and en[c] > st[c]:
                        sq = oct_sgn[q][None, :]
                        src_b = arr[bi if is_l2l else c]
                        arr[c if is_l2l else bi] += ((src_b * sq) @ op) * sq

    ts = [time.perf_counter()]
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        ih = 1.0 / hb
        dx = sx[s0:s1] - tree.centers[bi, 0]
        dy = sy[s0:s1] - tree.centers[bi, 1]
        dz = sz[s0:s1] - tree.centers[bi, 2]
        xh, yh, zh = dx * ih, dy * ih, dz * ih
        h_sh = _eval_schmidt_solid_harmonics_np(p, xh, yh, zh, 0.0)
        fn = _rad(
            p + int(d_soa is not None),
            np.sqrt(dx * dx + dy * dy + dz * dz), sing=False,
        )
        r_sh = h_sh.astype(dt, copy=True)
        for n in range(p + 1):
            r_sh[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
        if q_soa is not None:
            mp[bi] += q_soa[:, s0:s1] @ r_sh
        if d_soa is not None:
            d1, _ = _sh_d(h_sh, 2)
            g2: Any = (
                -((helmholtz_k * hb) ** 2)
                if is_helm else ((kappa * hb) ** 2 if is_yuk else 0.0)
            )
            dr = [da.astype(dt, copy=True) for da in d1]
            for n in range(p + 1):
                sl = slice(n * n, (n + 1) ** 2)
                for a, xa in enumerate((xh, yh, zh)):
                    dr[a][:, sl] *= fn[:, n : n + 1]
                    if is_helm or is_yuk:
                        fac = (g2 / float(2 * n + 3)) * fn[:, n + 1 : n + 2]
                        dr[a][:, sl] += (fac * xa[:, None]) * h_sh[:, sl]
            mp[bi] += ih * sum(d_soa[:, a, s0:s1] @ dr[a] for a in range(3))
    ts.append(time.perf_counter())
    _oct_pass(is_l2l=False)
    ts.append(time.perf_counter())

    for plan in _build_3d_cone_plans(tree):
        h_lv = tree.root_extent / float(1 << plan.level)
        if is_helm:
            kh_lv = helmholtz_k * h_lv
            ops: Any = _build_m2l_3d_helm_ops_cached(
                p, float(f"{kh_lv.real:.12g}"), float(f"{kh_lv.imag:.12g}"), tol
            )
        else:
            ops = _build_m2l_3d_ops_cached(
                p, float(f"{kappa * h_lv:.12g}") if is_yuk else 0.0, tol
            )
        for ax in range(3):
            if plan.axes[ax] is not None:
                _m2l_3d_axis_np(
                    p, ax, nd, 1.0 / h_lv, is_helm, ops, plan.axes[ax], mp, loc
                )
    ts.append(time.perf_counter())

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        l3s, l3e = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        for ki_i in range(l3s, l3e):
            s = int(tree.list3_boxes[ki_i])
            ihs = float(1 << int(tree.level[s])) / tree.root_extent
            dx = tx[t0_b:t1_b] - tree.centers[s, 0]
            dy = ty[t0_b:t1_b] - tree.centers[s, 1]
            dz = tz[t0_b:t1_b] - tree.centers[s, 2]
            rp = np.sqrt(dx * dx + dy * dy + dz * dz)
            ir = 1.0 / (rp * ihs)
            ux, uy, uz = dx * ihs * ir, dy * ihs * ir, dz * ihs * ir
            h_sh = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
            d1, d2 = _sh_d(h_sh, pg)
            _eval_3d(
                mp[s], h_sh, d1, d2, (ux, uy, uz), _rad(p + pg - 1, rp, sing=True),
                t0_b, t1_b, loc_f=False, fp=scale * ihs, fg=scale * ihs**2,
                fh=scale * ihs**3, inv_r=ir,
            )
    ts.append(time.perf_counter())

    for bi in range(tree.n_boxes):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        ihb = float(1 << int(tree.level[bi])) / tree.root_extent
        for ki_i in range(ls, le):
            s = int(tree.list4_boxes[ki_i])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            dx = sx[s0:s1] - tree.centers[bi, 0]
            dy = sy[s0:s1] - tree.centers[bi, 1]
            dz = sz[s0:s1] - tree.centers[bi, 2]
            rp = np.sqrt(dx * dx + dy * dy + dz * dz)
            ir = 1.0 / (rp * ihb)
            ux, uy, uz = dx * ihb * ir, dy * ihb * ir, dz * ihb * ir
            h_sh = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
            gn = _rad(p + int(d_soa is not None), rp, sing=True)
            d1, _ = _sh_d(h_sh, 2 if d_soa is not None else 1)
            rk = ir.copy()
            for n in range(p + 1):
                sl = slice(n * n, (n + 1) ** 2)
                if q_soa is not None:
                    wq = (ihb * gn[:, n] * rk)[None]
                    loc[bi, :, sl] += (q_soa[:, s0:s1] * wq) @ h_sh[:, sl]
                rkg = rk * ir
                if d_soa is not None:
                    dp = d_soa[:, :, s0:s1] * (ihb * ihb)
                    du = (
                        dp[:, 0] * ux[None] + dp[:, 1] * uy[None]
                        + dp[:, 2] * uz[None]
                    )
                    gn_rk = (gn[:, n] * rkg)[None, :]
                    d_trm = sum((dp[:, a] * gn_rk) @ d1[a][:, sl] for a in range(3))
                    wr = (-(2 * n + 1) * gn[:, n + 1] * rkg)[None]
                    loc[bi, :, sl] += d_trm + (wr * du) @ h_sh[:, sl]
                rk = rkg
    ts.append(time.perf_counter())
    _oct_pass(is_l2l=True)
    ts.append(time.perf_counter())

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        ih = 1.0 / hb
        dx = tx[t0_b:t1_b] - tree.centers[bi, 0]
        dy = ty[t0_b:t1_b] - tree.centers[bi, 1]
        dz = tz[t0_b:t1_b] - tree.centers[bi, 2]
        xh, yh, zh = dx * ih, dy * ih, dz * ih
        h_sh = _eval_schmidt_solid_harmonics_np(p, xh, yh, zh, 0.0)
        tl = loc[bi]
        d1, d2 = _sh_d(h_sh, pg)
        g2_l: Any = (
            -((helmholtz_k * hb) ** 2)
            if is_helm
            else ((kappa * hb) ** 2 if is_yuk else 0.0)
        )
        _eval_3d(
            tl, h_sh, d1, d2, (xh, yh, zh),
            _rad(p + pg - 1, np.sqrt(dx * dx + dy * dy + dz * dz), sing=False),
            t0_b, t1_b, loc_f=True, fp=scale, fg=scale * ih, fh=scale * ih * ih,
            g2=g2_l,
        )
    ts.append(time.perf_counter())
    return _stage_dict(ts)


def _eval_adaptive_fmm_numpy(
    tree: AdaptiveTree, q_soa: np.ndarray | None, dip_soa: np.ndarray | None, *,
    kernel: AdaptiveKernelKind, order: int, tol: float, kappa: float,
    helmholtz_k: complex, scale: complex, pg: int,
    skip_list1: bool = False, return_hess: bool = False,
) -> Any:
    """Pure-NumPy adaptive FMM reference (``pg=1..3``, optional ``skip_list1``)."""
    dim, is_cplx = tree.dim, (kernel == "helmholtz")
    dt: Any = np.complex128 if is_cplx else np.float64
    nd = int(q_soa.shape[0]) if q_soa is not None else int(dip_soa.shape[0])  # type: ignore[union-attr]
    pot = np.zeros((nd, tree.n_tgt), dtype=dt)
    grad = np.zeros((nd, dim, tree.n_tgt), dtype=dt) if pg >= 2 else None
    hess = (
        np.zeros((nd, 3 if dim == 2 else 6, tree.n_tgt), dtype=dt)
        if pg == 3 else None
    )

    near_s = 0.0
    if not skip_list1:
        t_near0 = time.perf_counter()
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
                p_sub, g_sub, h_sub = direct_scalar_eval_numpy(
                    dim, tree.src_soa[:, s0:s1], t_sub,
                    None if q_soa is None else q_soa[:, s0:s1],
                    None if dip_soa is None else dip_soa[:, :, s0:s1],
                    kernel=kernel, kappa=kappa, helmholtz_k=helmholtz_k,
                    scale=scale, pg=pg, chunk=256,
                )
                pot[:, t0_b:t1_b] += p_sub
                if grad is not None and g_sub is not None:
                    grad[:, :, t0_b:t1_b] += g_sub
                if hess is not None and h_sub is not None:
                    hess[:, :, t0_b:t1_b] += h_sub
        near_s = time.perf_counter() - t_near0

    timings: dict[str, float] = {
        "p2m_s": 0.0, "m2m_s": 0.0, "m2l_s": 0.0, "list3_s": 0.0,
        "list4_s": 0.0, "l2l_s": 0.0, "l2p_s": 0.0, "near_list1_s": near_s,
    }
    has_far = (
        tree.list2_boxes.size > 0
        or tree.list3_boxes.size > 0
        or tree.list4_boxes.size > 0
    )
    if has_far:
        if dim == 2 and kernel == "laplace":
            timings.update(
                _eval_lap2d_far_np(
                    tree, q_soa, dip_soa, order=order, scale=float(scale.real),
                    pg=pg, pot=pot, grad=grad, hess=hess,
                )
            )
        elif dim == 2:
            timings.update(
                _eval_bessel2d_far_np(
                    tree, q_soa, dip_soa, is_helm=is_cplx, order=order,
                    k_val=helmholtz_k if is_cplx else complex(kappa),
                    scale=scale, pg=pg, pot=pot, grad=grad, hess=hess,
                )
            )
        else:
            timings.update(
                _eval_fmm3d_far_np(
                    tree, q_soa, dip_soa, kernel=kernel, order=order, tol=tol,
                    kappa=kappa, helmholtz_k=helmholtz_k, scale=float(scale.real),
                    pg=pg, pot=pot, grad=grad, hess=hess,
                )
            )
    return (pot, grad, hess, timings) if return_hess else (pot, grad, timings)
