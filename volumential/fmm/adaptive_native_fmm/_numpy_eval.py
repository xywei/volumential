# SPDX-License-Identifier: MIT
"""Pure-NumPy/SciPy reference evaluators for 2D and 3D adaptive FMM."""

from __future__ import annotations

import math
import time
from collections.abc import Callable

import numpy as np
from scipy.special import hankel1, iv, jv, kv

from volumential.fmm.adaptive_native_fmm._operators import (
    _bessel2d_m2l_tables_cached,
    _bessel2d_m2m_l2l_tables_cached,
    _build_m2l_3d_ops_cached,
    _build_octant_m2m_matrix_cached,
    _lap2d_m2l_tables_cached,
    _lap2d_m2m_l2l_tables_cached,
)
from volumential.fmm.adaptive_native_fmm.types import AdaptiveKernelKind
from volumential.kernels.greens import direct_scalar_eval_numpy
from volumential.kernels.special_functions import (
    eval_reduced_bessel_i_3d as _eval_reduced_bessel_i_np,
    eval_reduced_bessel_k_3d as _eval_reduced_bessel_k_np,
    eval_schmidt_solid_harmonics as _eval_schmidt_solid_harmonics_np,
    schmidt_diff_csr as _schmidt_diff_csr,
    schmidt_mode_parities as _schmidt_mode_parities,
)
from volumential.tree.adaptive import AdaptiveTree
from volumential.tree.geometry import (
    canonical_list2_cone_tables_3d as _canonical_list2_cone_tables,
)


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


def _run_2d_quad_pass_np(
    tree: AdaptiveTree,
    arr: np.ndarray,
    mats_for_lv: Callable[[int], np.ndarray],
    *,
    upward: bool,
) -> None:
    """Apply 2D 4-quadrant M2M (upward) or L2L (downward) translation pass."""
    lv_range = (
        range(tree.max_depth - 1, 1, -1) if upward else range(2, tree.max_depth)
    )
    starts = tree.src_start if upward else tree.tgt_start
    ends = tree.src_end if upward else tree.tgt_end
    for lv in lv_range:
        mats = mats_for_lv(lv)
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or ends[bi] <= starts[bi]:
                continue
            for q in range(4):
                c = int(tree.children[bi, q])
                if c >= 0 and ends[c] > starts[c]:
                    if upward:
                        arr[bi] += arr[c] @ mats[q].T
                    else:
                        arr[c] += arr[bi] @ mats[q].T


def _eval_adaptive_fmm_numpy(
    tree: AdaptiveTree, q_soa: np.ndarray | None, dip_soa: np.ndarray | None, *,
    kernel: AdaptiveKernelKind, order: int, tol: float, kappa: float,
    helmholtz_k: complex, scale: complex, pg: int,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, float]]:
    """Pure-NumPy adaptive FMM reference matching the Loopty native engine."""
    dim, is_cplx = tree.dim, (kernel == "helmholtz")
    dt = np.complex128 if is_cplx else np.float64
    nd = int(q_soa.shape[0]) if q_soa is not None else int(dip_soa.shape[0])  # type: ignore[union-attr]
    pot = np.zeros((nd, tree.n_tgt), dtype=dt)
    grad = np.zeros((nd, dim, tree.n_tgt), dtype=dt) if pg == 2 else None

    t_near0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        t_sub = tree.tgt_soa[:, t0_b:t1_b]
        for k in range(int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])):
            sb = int(tree.list1_boxes[k])
            s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
            if s1 <= s0:
                continue
            p_sub, g_sub = _direct_eval_numpy(
                dim, tree.src_soa[:, s0:s1], t_sub,
                None if q_soa is None else q_soa[:, s0:s1],
                None if dip_soa is None else dip_soa[:, :, s0:s1],
                kernel, kappa, helmholtz_k, scale, pg,
            )
            pot[:, t0_b:t1_b] += p_sub
            if grad is not None and g_sub is not None:
                grad[:, :, t0_b:t1_b] += g_sub
    t_near1 = time.perf_counter()

    timings: dict[str, float] = {
        "p2m_s": 0.0, "m2m_s": 0.0, "m2l_s": 0.0, "list3_s": 0.0,
        "list4_s": 0.0, "l2l_s": 0.0, "l2p_s": 0.0,
        "near_list1_s": t_near1 - t_near0,
    }
    if not (
        tree.list2_boxes.size > 0
        or tree.list3_boxes.size > 0
        or tree.list4_boxes.size > 0
    ):
        return pot, grad, timings

    if dim == 2 and kernel == "laplace":
        _eval_lap2d_far_numpy(
            tree, q_soa, dip_soa, order, float(scale.real), pg, pot, grad, timings
        )
    elif dim == 2:
        _eval_bessel2d_far_numpy(
            tree, q_soa, dip_soa, is_cplx, order,
            helmholtz_k if is_cplx else complex(kappa),
            scale, pg, pot, grad, timings,
        )
    elif kernel == "helmholtz":
        from volumential.fmm.classical_kernels_native._numpy_eval_3d import (
            _eval_fmm3d_far_np,
        )

        timings.update(
            _eval_fmm3d_far_np(
                tree, q_soa, dip_soa, kernel="helmholtz", order=order, tol=tol,
                kappa=0.0, helmholtz_k=helmholtz_k, scale=float(scale.real),
                pg=pg, pot=pot, grad=grad, hess=None,
            )
        )
    else:
        _eval_fmm3d_far_numpy(
            tree, q_soa, dip_soa, order, tol, kappa, float(scale.real),
            pg, pot, grad, timings,
        )
    return pot, grad, timings


def _eval_lap2d_far_numpy(
    tree: AdaptiveTree, q_soa: np.ndarray | None, dip_soa: np.ndarray | None,
    p: int, scale: float, pg: int, pot: np.ndarray, grad: np.ndarray | None,
    timings: dict[str, float],
) -> None:
    """Pure-NumPy 2D Laplace scaled Cauchy far-field evaluator."""
    del pg
    nd, nb = int(pot.shape[0]), tree.n_boxes
    mp = np.zeros((nb, nd, p + 1), dtype=np.complex128)
    loc = np.zeros((nb, nd, p + 1), dtype=np.complex128)
    r_lvl = [
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ]
    ks = np.arange(1, p + 1, dtype=np.float64)
    m2m_r, m2m_i, l2l_r, l2l_i = _lap2d_m2m_l2l_tables_cached(p)
    m2m_c, l2l_c = m2m_r + 1j * m2m_i, l2l_r + 1j * l2l_i
    m2l_r, m2l_i = _lap2d_m2l_tables_cached(p)
    m2l_c = m2l_r + 1j * m2l_i

    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        rb = r_lvl[int(tree.level[bi])]
        w = (
            (tree.src_soa[0, s0:s1] - tree.centers[bi, 0])
            + 1j * (tree.src_soa[1, s0:s1] - tree.centers[bi, 1])
        ) / rb
        wp = np.vander(w, N=p + 1, increasing=True)
        if q_soa is not None:
            qs = q_soa[:, s0:s1]
            mp[bi, :, 0] += np.sum(qs, axis=1)
            mp[bi, :, 1:] += -(qs @ wp[:, 1:]) / ks[None, :]
        if dip_soa is not None:
            dc = (dip_soa[:, 0, s0:s1] + 1j * dip_soa[:, 1, s0:s1]) / rb
            mp[bi, :, 1:] += -(dc @ wp[:, :-1])
    t1 = time.perf_counter()

    _run_2d_quad_pass_np(tree, mp, lambda _lv: m2m_c, upward=True)
    t2 = time.perf_counter()

    for bi in range(nb):
        ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
        if le <= ls:
            continue
        log_h = math.log(2.0 * r_lvl[int(tree.level[bi])])
        for ki in range(ls, le):
            s = int(tree.list2_boxes[ki])
            dx = int(tree.coords_int[bi, 0] - tree.coords_int[s, 0])
            dy = int(tree.coords_int[bi, 1] - tree.coords_int[s, 1])
            loc[bi] += mp[s] @ m2l_c[(dx + 3) * 7 + (dy + 3)].T
            loc[bi, :, 0] += mp[s, :, 0] * log_h
    t3 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        for ki in range(ls, le):
            s = int(tree.list3_boxes[ki])
            rs = r_lvl[int(tree.level[s])]
            zd = (tree.tgt_soa[0, t0_b:t1_b] - tree.centers[s, 0]) + 1j * (
                tree.tgt_soa[1, t0_b:t1_b] - tree.centers[s, 1]
            )
            w = rs / zd
            wp = np.vander(w, N=p + 1, increasing=True)
            pot[:, t0_b:t1_b] += scale * (
                mp[s, :, 0:1].real * np.log(np.abs(zd))[None, :]
                + (mp[s, :, 1:] @ wp[:, 1:].T).real
            )
            if grad is not None:
                fp = (
                    mp[s, :, 0:1] / zd[None, :]
                    - ((mp[s, :, 1:] * ks[None, :]) @ (wp[:, 1:] * w[:, None]).T)
                    / rs
                )
                grad[:, 0, t0_b:t1_b] += scale * fp.real
                grad[:, 1, t0_b:t1_b] += scale * (-fp.imag)
    t4 = time.perf_counter()

    signs = np.where((np.arange(1, p + 1) & 1) == 1, 1.0, -1.0)
    d_signs = np.where((np.arange(p + 1) & 1) == 0, -1.0, 1.0)
    for bi in range(nb):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        rb = r_lvl[int(tree.level[bi])]
        for ki in range(ls, le):
            s = int(tree.list4_boxes[ki])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            z0 = (tree.centers[bi, 0] - tree.src_soa[0, s0:s1]) + 1j * (
                tree.centers[bi, 1] - tree.src_soa[1, s0:s1]
            )
            up = np.vander(rb / z0, N=p + 2, increasing=True)
            if q_soa is not None:
                qs = q_soa[:, s0:s1]
                loc[bi, :, 0] += qs @ np.log(np.abs(z0))
                loc[bi, :, 1:] += (qs @ up[:, 1 : p + 1]) * (signs / ks)[None, :]
            if dip_soa is not None:
                dc = (dip_soa[:, 0, s0:s1] + 1j * dip_soa[:, 1, s0:s1]) / rb
                loc[bi] += (dc @ up[:, 1 : p + 2]) * d_signs[None, :]
    t5 = time.perf_counter()

    _run_2d_quad_pass_np(tree, loc, lambda _lv: l2l_c, upward=False)
    t6 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        rb = r_lvl[int(tree.level[bi])]
        w = (
            (tree.tgt_soa[0, t0_b:t1_b] - tree.centers[bi, 0])
            + 1j * (tree.tgt_soa[1, t0_b:t1_b] - tree.centers[bi, 1])
        ) / rb
        wp = np.vander(w, N=p + 1, increasing=True)
        pot[:, t0_b:t1_b] += scale * (loc[bi] @ wp.T).real
        if grad is not None:
            fp = ((loc[bi, :, 1:] * ks[None, :]) @ wp[:, :-1].T) / rb
            grad[:, 0, t0_b:t1_b] += scale * fp.real
            grad[:, 1, t0_b:t1_b] += scale * (-fp.imag)
    t7 = time.perf_counter()

    timings.update(
        p2m_s=t1 - t0, m2m_s=t2 - t1, m2l_s=t3 - t2, list3_s=t4 - t3,
        list4_s=t5 - t4, l2l_s=t6 - t5, l2p_s=t7 - t6,
    )


def _eval_bessel2d_far_numpy(
    tree: AdaptiveTree, q_soa: np.ndarray | None, dip_soa: np.ndarray | None,
    is_helm: bool, p: int, k_val: complex, scale: complex, pg: int,
    pot: np.ndarray, grad: np.ndarray | None, timings: dict[str, float],
) -> None:
    """Pure-NumPy 2D Yukawa & Helmholtz scaled Bessel/Hankel far-field."""
    del pg
    nd, nb, n_m = int(pot.shape[0]), tree.n_boxes, 2 * p + 1
    mp = np.zeros((nb, nd, n_m), dtype=np.complex128)
    loc = np.zeros((nb, nd, n_m), dtype=np.complex128)
    ns_ext = np.arange(-(p + 1), p + 2, dtype=np.int32)
    ns_mid = np.arange(-p, p + 1, dtype=np.int32)
    an = np.abs(ns_mid)
    r_lvl = [
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ]
    s_lvl = [min(1.0, max(abs(k_val) * r, 1.0e-12)) for r in r_lvl]
    kr_v, ki_v = float(k_val.real), float(k_val.imag) if is_helm else 0.0
    lsgn = np.ones(n_m) if is_helm else np.where((an & 1) == 1, -1.0, 1.0)

    def _basis(
        dx: np.ndarray, dy: np.ndarray, sb: float, *, sing: bool, conj: bool
    ) -> np.ndarray:
        z = (k_val if is_helm else kr_v) * np.hypot(dx, dy)[:, None]
        if sing:
            fn = (
                hankel1(ns_ext[None, :], z)
                if is_helm
                else kv(np.abs(ns_ext)[None, :], z)
            )
            vals = fn * (sb ** np.abs(ns_ext)[None, :])
        else:
            fn = (
                jv(ns_ext[None, :], z)
                if is_helm
                else iv(np.abs(ns_ext)[None, :], z)
            )
            vals = fn / (sb ** np.abs(ns_ext)[None, :])
        ang = np.arctan2(dy, dx)[:, None]
        return vals * np.exp((-1j if conj else 1j) * ns_ext[None, :] * ang)

    def _accum_eval(
        coeffs: np.ndarray, basis: np.ndarray, sb: float, t0_b: int, t1_b: int,
        *, sing: bool,
    ) -> None:
        val = scale * (coeffs @ basis[:, 1:-1].T)
        pot[:, t0_b:t1_b] += val if is_helm else val.real
        if grad is not None:
            em = (an - np.abs(ns_mid - 1)) if sing else (np.abs(ns_mid - 1) - an)
            ep = (an - np.abs(ns_mid + 1)) if sing else (np.abs(ns_mid + 1) - an)
            tm = basis[:, :-2] * (0.5 * k_val * (sb**em))[None, :]
            tp = basis[:, 2:] * (0.5 * k_val * (sb**ep))[None, :]
            if is_helm:
                dbx, dby = tm - tp, 1j * (tm + tp)
            elif sing:
                dbx, dby = -(tm + tp), 1j * (tp - tm)
            else:
                dbx, dby = tm + tp, 1j * (tm - tp)
            gx, gy = scale * (coeffs @ dbx.T), scale * (coeffs @ dby.T)
            grad[:, 0, t0_b:t1_b] += gx if is_helm else gx.real
            grad[:, 1, t0_b:t1_b] += gy if is_helm else gy.real

    def _lv_trans(lv: int, *, upward: bool) -> np.ndarray:
        m2m_r, m2m_i, l2l_r, l2l_i = _bessel2d_m2m_l2l_tables_cached(
            is_helm, p, kr_v, ki_v, s_lvl[lv], s_lvl[lv + 1],
            tree.root_extent / float(1 << (lv + 1)),
        )
        return (m2m_r + 1j * m2m_i) if upward else (l2l_r + 1j * l2l_i)

    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        sb = s_lvl[int(tree.level[bi])]
        basis = _basis(
            tree.src_soa[0, s0:s1] - tree.centers[bi, 0],
            tree.src_soa[1, s0:s1] - tree.centers[bi, 1], sb, sing=False, conj=True,
        )
        if q_soa is not None:
            mp[bi] += q_soa[:, s0:s1] @ basis[:, 1:-1]
        if dip_soa is not None:
            dp_p = 0.5 * (dip_soa[:, 0, s0:s1] + 1j * dip_soa[:, 1, s0:s1])
            dp_m = 0.5 * (dip_soa[:, 0, s0:s1] - 1j * dip_soa[:, 1, s0:s1])
            sc_m = k_val * (sb ** (np.abs(ns_mid - 1) - an))
            sc_p = (-k_val if is_helm else k_val) * (sb ** (np.abs(ns_mid + 1) - an))
            mp[bi] += (
                (dp_m @ basis[:, :-2]) * sc_m[None, :]
                + (dp_p @ basis[:, 2:]) * sc_p[None, :]
            )
    t1 = time.perf_counter()

    _run_2d_quad_pass_np(
        tree, mp, lambda lv: _lv_trans(lv, upward=True), upward=True
    )
    t2 = time.perf_counter()

    for lv in range(2, tree.max_depth + 1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0 or int(tree.list2_offsets[b1]) <= int(tree.list2_offsets[b0]):
            continue
        m2l_r, m2l_i = _bessel2d_m2l_tables_cached(
            is_helm, p, kr_v, ki_v, s_lvl[lv], tree.root_extent / float(1 << lv)
        )
        m2l_c = m2l_r + 1j * m2l_i
        for bi in range(b0, b1):
            l2_s, l2_e = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
            for ki in range(l2_s, l2_e):
                s = int(tree.list2_boxes[ki])
                dx = int(tree.coords_int[bi, 0] - tree.coords_int[s, 0])
                dy = int(tree.coords_int[bi, 1] - tree.coords_int[s, 1])
                loc[bi] += mp[s] @ m2l_c[(dx + 3) * 7 + (dy + 3)].T
    t3 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        for ki in range(ls, le):
            s = int(tree.list3_boxes[ki])
            ss = s_lvl[int(tree.level[s])]
            basis = _basis(
                tree.tgt_soa[0, t0_b:t1_b] - tree.centers[s, 0],
                tree.tgt_soa[1, t0_b:t1_b] - tree.centers[s, 1],
                ss, sing=True, conj=False,
            )
            _accum_eval(mp[s], basis, ss, t0_b, t1_b, sing=True)
    t4 = time.perf_counter()

    for bi in range(nb):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        sb = s_lvl[int(tree.level[bi])]
        for ki in range(ls, le):
            s = int(tree.list4_boxes[ki])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            h_ext = _basis(
                tree.centers[bi, 0] - tree.src_soa[0, s0:s1],
                tree.centers[bi, 1] - tree.src_soa[1, s0:s1],
                sb, sing=True, conj=False,
            )
            if q_soa is not None:
                loc[bi] += (
                    q_soa[:, s0:s1] @ h_ext[:, (p + 1) - ns_mid]
                ) * lsgn[None, :]
            if dip_soa is not None:
                dp_p = 0.5 * (dip_soa[:, 0, s0:s1] + 1j * dip_soa[:, 1, s0:s1])
                dp_m = 0.5 * (dip_soa[:, 0, s0:s1] - 1j * dip_soa[:, 1, s0:s1])
                m1, m2 = 1 - ns_mid, -1 - ns_mid
                f1 = k_val * (sb ** (an - np.abs(m1))) * lsgn
                f2 = (
                    (-k_val if is_helm else k_val) * (sb ** (an - np.abs(m2))) * lsgn
                )
                loc[bi] += (
                    (dp_m @ h_ext[:, m1 + (p + 1)]) * f1[None, :]
                    + (dp_p @ h_ext[:, m2 + (p + 1)]) * f2[None, :]
                )
    t5 = time.perf_counter()

    _run_2d_quad_pass_np(
        tree, loc, lambda lv: _lv_trans(lv, upward=False), upward=False
    )
    t6 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        sb = s_lvl[int(tree.level[bi])]
        basis = _basis(
            tree.tgt_soa[0, t0_b:t1_b] - tree.centers[bi, 0],
            tree.tgt_soa[1, t0_b:t1_b] - tree.centers[bi, 1],
            sb, sing=False, conj=False,
        )
        _accum_eval(loc[bi], basis, sb, t0_b, t1_b, sing=False)
    t7 = time.perf_counter()

    timings.update(
        p2m_s=t1 - t0, m2m_s=t2 - t1, m2l_s=t3 - t2, list3_s=t4 - t3,
        list4_s=t5 - t4, l2l_s=t6 - t5, l2p_s=t7 - t6,
    )


def _apply_csr_np(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, mat: np.ndarray
) -> np.ndarray:
    """Apply sparse CSR matrix ``D`` along the last axis of ``mat (..., n_sh)``."""
    out = np.zeros_like(mat)
    for r in range(int(offs.size) - 1):
        s0, s1 = int(offs[r]), int(offs[r + 1])
        if s1 > s0:
            out[..., r] = mat[..., cols[s0:s1]] @ vals[s0:s1]
    return out


def _eval_fmm3d_far_numpy(
    tree: AdaptiveTree, q_soa: np.ndarray | None, dip_soa: np.ndarray | None,
    p: int, tol: float, kappa: float, scale: float, pg: int, pot: np.ndarray,
    grad: np.ndarray | None, timings: dict[str, float],
) -> None:
    """Pure-NumPy 3D Laplace & Yukawa far-field evaluator (6-cone plane-wave M2L)."""
    nd, nb, n_sh = int(pot.shape[0]), tree.n_boxes, (p + 1) ** 2
    mp = np.zeros((nb, nd, n_sh), dtype=np.float64)
    loc = np.zeros((nb, nd, n_sh), dtype=np.float64)
    ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = _schmidt_diff_csr(p)
    pars = _schmidt_mode_parities(p)
    wh = np.array(
        [
            [(-1.0 if ((s & c).bit_count() & 1) else 1.0) for c in range(8)]
            for s in range(8)
        ],
        dtype=np.float64,
    )
    _, cone_lut, cid_lut = _canonical_list2_cone_tables()

    def _diff3(h_mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            _apply_csr_np(ox, cx_d, vx, h_mat), _apply_csr_np(oy, cy_d, vy, h_mat),
            _apply_csr_np(oz, cz_d, vz, h_mat),
        )

    def _reg_basis(
        dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, hb: float, *, need_grad: bool
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        ih = 1.0 / hb
        xh, yh, zh = dx * ih, dy * ih, dz * ih
        h_mat = _eval_schmidt_solid_harmonics_np(p, xh, yh, zh, 0.0)
        if kappa == 0.0:
            if not need_grad:
                return h_mat, None, None, None
            return h_mat, *_diff3(h_mat)
        gamma = kappa * hb
        r_phys = np.sqrt(xh * xh + yh * yh + zh * zh) * hb
        fn = _eval_reduced_bessel_i_np(p + int(need_grad), kappa * r_phys)
        r_mat = h_mat.copy()
        for n in range(p + 1):
            r_mat[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
        if not need_grad:
            return r_mat, None, None, None
        dhx, dhy, dhz = _diff3(h_mat)
        gx_b, gy_b, gz_b = (np.empty_like(h_mat) for _ in range(3))
        for n in range(p + 1):
            sl = slice(n * n, (n + 1) ** 2)
            f_n = fn[:, n : n + 1]
            rf = (gamma * gamma / float(2 * n + 3)) * fn[:, n + 1 : n + 2]
            gx_b[:, sl] = f_n * dhx[:, sl] + rf * h_mat[:, sl] * xh[:, None]
            gy_b[:, sl] = f_n * dhy[:, sl] + rf * h_mat[:, sl] * yh[:, None]
            gz_b[:, sl] = f_n * dhz[:, sl] + rf * h_mat[:, sl] * zh[:, None]
        return r_mat, gx_b, gy_b, gz_b

    def _sing_basis(
        dx: np.ndarray, dy: np.ndarray, dz: np.ndarray, hb: float, *, need_grad: bool
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        ih = 1.0 / hb
        xh, yh, zh = dx * ih, dy * ih, dz * ih
        r = np.sqrt(xh * xh + yh * yh + zh * zh)
        inv_r = 1.0 / r
        ux, uy, uz = xh * inv_r, yh * inv_r, zh * inv_r
        h_mat = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
        gn = (
            _eval_reduced_bessel_k_np(p + int(need_grad), kappa * r * hb)
            if kappa > 0.0
            else np.ones((r.size, p + 2), dtype=np.float64)
        )
        k_mat = np.empty_like(h_mat)
        rp = inv_r.copy()
        for n in range(p + 1):
            k_mat[:, n * n : (n + 1) ** 2] = (
                h_mat[:, n * n : (n + 1) ** 2] * (gn[:, n] * rp)[:, None]
            )
            rp = rp * inv_r
        if not need_grad:
            return k_mat, None, None, None
        dhx, dhy, dhz = _diff3(h_mat)
        kx, ky, kz = (np.empty_like(h_mat) for _ in range(3))
        rp = inv_r * inv_r
        for n in range(p + 1):
            sl = slice(n * n, (n + 1) ** 2)
            wh_n = (gn[:, n] * rp)[:, None]
            wr_n = (-(2 * n + 1) * gn[:, n + 1] * rp)[:, None]
            kx[:, sl] = wh_n * dhx[:, sl] + wr_n * h_mat[:, sl] * ux[:, None]
            ky[:, sl] = wh_n * dhy[:, sl] + wr_n * h_mat[:, sl] * uy[:, None]
            kz[:, sl] = wh_n * dhz[:, sl] + wr_n * h_mat[:, sl] * uz[:, None]
            rp = rp * inv_r
        return k_mat, kx, ky, kz

    def _rot(mat_pack: np.ndarray, vec: np.ndarray) -> np.ndarray:
        out_v = np.empty_like(vec)
        for n in range(p + 1):
            s0_n, w = n * n, 2 * n + 1
            out_v[..., s0_n : s0_n + w] = (
                vec[..., s0_n : s0_n + w] @ mat_pack[s0_n : s0_n + w, :w].T
            )
        return out_v

    def _octant_pass(arr: np.ndarray, *, upward: bool) -> None:
        lv_range = (
        range(tree.max_depth - 1, 1, -1) if upward else range(2, tree.max_depth)
    )
        starts = tree.src_start if upward else tree.tgt_start
        ends = tree.src_end if upward else tree.tgt_end
        for lv in lv_range:
            h_c = tree.root_extent / float(1 << (lv + 1))
            t_mat = _build_octant_m2m_matrix_cached(
                p, 0.0 if kappa == 0.0 else float(f"{kappa * h_c:.12g}")
            )
            op = t_mat.T if upward else t_mat
            b0 = int(tree.level_box_starts[lv])
            b1 = int(tree.level_box_starts[lv + 1])
            for bi in range(b0, b1):
                if tree.is_leaf[bi] or ends[bi] <= starts[bi]:
                    continue
                for q in range(8):
                    c = int(tree.children[bi, q])
                    if c >= 0 and ends[c] > starts[c]:
                        sgn = wh[pars, q ^ 7]
                        src_b, dst_b = (c, bi) if upward else (bi, c)
                        arr[dst_b] += (
                            ((arr[src_b] * sgn[None, :]) @ op) * sgn[None, :]
                        )

    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        r_mat, gx_b, gy_b, gz_b = _reg_basis(
            tree.src_soa[0, s0:s1] - tree.centers[bi, 0],
            tree.src_soa[1, s0:s1] - tree.centers[bi, 1],
            tree.src_soa[2, s0:s1] - tree.centers[bi, 2],
            hb, need_grad=(dip_soa is not None),
        )
        if q_soa is not None:
            mp[bi] += q_soa[:, s0:s1] @ r_mat
        if dip_soa is not None:
            assert gx_b is not None and gy_b is not None and gz_b is not None
            ih = 1.0 / hb
            mp[bi] += (
                (dip_soa[:, 0, s0:s1] * ih) @ gx_b
                + (dip_soa[:, 1, s0:s1] * ih) @ gy_b
                + (dip_soa[:, 2, s0:s1] * ih) @ gz_b
            )
    t1 = time.perf_counter()

    _octant_pass(mp, upward=True)
    t2 = time.perf_counter()

    for lv in range(2, tree.max_depth + 1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        offs_lv = tree.list2_offsets[b0 : b1 + 1]
        p0, p1 = int(offs_lv[0]), int(offs_lv[-1])
        if p1 <= p0:
            continue
        h_lv = tree.root_extent / float(1 << lv)
        ops = _build_m2l_3d_ops_cached(
            p, 0.0 if kappa == 0.0 else float(f"{kappa * h_lv:.12g}"), float(tol)
        )
        sb_all = tree.list2_boxes[p0:p1]
        tb_all = np.repeat(np.arange(b0, b1, dtype=np.int32), np.diff(offs_lv))
        dxyz = tree.coords_int[tb_all] - tree.coords_int[sb_all]
        keys = ((dxyz[:, 0] + 3) * 7 + (dxyz[:, 1] + 3)) * 7 + (dxyz[:, 2] + 3)
        cones, cids = cone_lut[keys], cid_lut[keys]

        for ax in range(3):
            m_pos, m_neg = cones == (2 * ax), cones == (2 * ax + 1)
            m_ax = m_pos | m_neg
            if not np.any(m_ax):
                continue
            act_s, act_t = np.unique(sb_all[m_ax]), np.unique(tb_all[m_ax])
            m_sub = mp[act_s]
            if ax != 0:
                m_sub = _rot(ops.w_z2y if ax == 1 else ops.w_z2x, m_sub)
            ev = np.einsum(
                "clm,sdcm->sdcl", ops.rad_even_val, m_sub[:, :, ops.rad_even_col]
            )
            od = np.einsum(
                "clm,sdcm->sdcl", ops.rad_odd_val, m_sub[:, :, ops.rad_odd_col]
            )
            rm, nr = ops.ring_of_mode[ax], ops.n_ch_re
            az_r, az_i = ops.az_m2e_re[ax], ops.az_m2e_im[ax]
            ep_c, en_c = (
                np.einsum("ec,sdce->sde", az_r, w[:, :, :nr, :][:, :, :, rm])
                + 1j * np.einsum("ec,sdce->sde", az_i, w[:, :, nr:, :][:, :, :, rm])
                for w in (ev + od, ev - od)
            )
            vp = np.zeros((act_t.size, nd, ops.mode_counts[ax]), dtype=np.complex128)
            vn = np.zeros_like(vp)
            for mask, cid, e_src, v_dst in (
                (m_pos, 2 * ax, ep_c, vp), (m_neg, 2 * ax + 1, en_c, vn)
            ):
                if np.any(mask):
                    sh = (
                        ops.shift_re[cid][cids[mask]]
                        + 1j * ops.shift_im[cid][cids[mask]]
                    )
                    np.add.at(
                        v_dst, np.searchsorted(act_t, tb_all[mask]),
                        e_src[np.searchsorted(act_s, sb_all[mask])] * sh[:, None, :],
                    )
            vev, vod = vp + vn, vp - vn
            t_ev = np.zeros((act_t.size, nd, ops.n_ch, ops.n_lam), dtype=np.float64)
            t_od = np.zeros_like(t_ev)
            rstarts = ops.ring_starts[ax]
            for j in range(ops.n_lam):
                e0, e1 = int(rstarts[j]), int(rstarts[j + 1])
                ae = ops.az_e2l[ax][e0:e1]
                ve_s, vo_s = vev[:, :, e0:e1], vod[:, :, e0:e1]
                t_ev[:, :, :nr, j] = np.einsum("sde,ec->sdc", ve_s.real, ae[:, :nr])
                t_od[:, :, :nr, j] = np.einsum("sde,ec->sdc", vo_s.real, ae[:, :nr])
                t_ev[:, :, nr:, j] = np.einsum("sde,ec->sdc", ve_s.imag, ae[:, nr:])
                t_od[:, :, nr:, j] = np.einsum("sde,ec->sdc", vo_s.imag, ae[:, nr:])
            t_sel = np.where(
                ops.sh_z_par[None, None, :, None] > 0.0,
                t_ev[:, :, ops.sh_to_ch, :], t_od[:, :, ops.sh_to_ch, :],
            )
            l_rot = np.einsum("sl,tdsl->tds", ops.rad_e2l_val, t_sel)
            if ax != 0:
                l_rot = _rot(ops.w_y2z if ax == 1 else ops.w_x2z, l_rot)
            loc[act_t] += (1.0 / h_lv) * l_rot
    t3 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        for ki in range(ls, le):
            s = int(tree.list3_boxes[ki])
            hs = tree.root_extent / float(1 << int(tree.level[s]))
            k_mat, kx, ky, kz = _sing_basis(
                tree.tgt_soa[0, t0_b:t1_b] - tree.centers[s, 0],
                tree.tgt_soa[1, t0_b:t1_b] - tree.centers[s, 1],
                tree.tgt_soa[2, t0_b:t1_b] - tree.centers[s, 2],
                hs, need_grad=(pg == 2),
            )
            pot[:, t0_b:t1_b] += (scale / hs) * (mp[s] @ k_mat.T)
            if grad is not None:
                assert kx is not None and ky is not None and kz is not None
                fg = scale / (hs * hs)
                for ax_i, km in enumerate((kx, ky, kz)):
                    grad[:, ax_i, t0_b:t1_b] += fg * (mp[s] @ km.T)
    t4 = time.perf_counter()

    for bi in range(nb):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_hb = 1.0 / hb
        for ki in range(ls, le):
            s = int(tree.list4_boxes[ki])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            k_mat, kx, ky, kz = _sing_basis(
                tree.src_soa[0, s0:s1] - tree.centers[bi, 0],
                tree.src_soa[1, s0:s1] - tree.centers[bi, 1],
                tree.src_soa[2, s0:s1] - tree.centers[bi, 2],
                hb, need_grad=(dip_soa is not None),
            )
            if q_soa is not None:
                loc[bi] += (q_soa[:, s0:s1] * inv_hb) @ k_mat
            if dip_soa is not None:
                assert kx is not None and ky is not None and kz is not None
                ih2 = inv_hb * inv_hb
                loc[bi] += (
                    (dip_soa[:, 0, s0:s1] * ih2) @ kx
                    + (dip_soa[:, 1, s0:s1] * ih2) @ ky
                    + (dip_soa[:, 2, s0:s1] * ih2) @ kz
                )
    t5 = time.perf_counter()

    _octant_pass(loc, upward=False)
    t6 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        r_mat, gx_b, gy_b, gz_b = _reg_basis(
            tree.tgt_soa[0, t0_b:t1_b] - tree.centers[bi, 0],
            tree.tgt_soa[1, t0_b:t1_b] - tree.centers[bi, 1],
            tree.tgt_soa[2, t0_b:t1_b] - tree.centers[bi, 2],
            hb, need_grad=(pg == 2),
        )
        pot[:, t0_b:t1_b] += scale * (loc[bi] @ r_mat.T)
        if grad is not None:
            assert gx_b is not None and gy_b is not None and gz_b is not None
            fg = scale / hb
            for ax_i, gm in enumerate((gx_b, gy_b, gz_b)):
                grad[:, ax_i, t0_b:t1_b] += fg * (loc[bi] @ gm.T)
    t7 = time.perf_counter()

    timings.update(
        p2m_s=t1 - t0, m2m_s=t2 - t1, m2l_s=t3 - t2, list3_s=t4 - t3,
        list4_s=t5 - t4, l2l_s=t6 - t5, l2p_s=t7 - t6,
    )
