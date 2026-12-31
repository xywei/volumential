# SPDX-License-Identifier: MIT
"""Pure-NumPy/SciPy reference evaluators for 2D and 3D adaptive FMM."""

from __future__ import annotations

import math
import time

import numpy as np
from scipy.special import hankel1, iv, jv, kv

from volumential.fmm.adaptive_native_fmm._operators import (
    _build_m2l_3d_ops_cached,
    _build_octant_m2m_matrix_cached,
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
    dim: int,
    src: np.ndarray,
    tgt: np.ndarray,
    q: np.ndarray | None,
    dip: np.ndarray | None,
    kernel: AdaptiveKernelKind,
    kappa: float,
    helmholtz_k: complex,
    scale: complex,
    pg: int,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pure-NumPy vectorized direct summation (2D & 3D, chunked over targets)."""
    pot, grad, _ = direct_scalar_eval_numpy(
        dim,
        src,
        tgt,
        q,
        dip,
        kernel=kernel,
        kappa=kappa,
        helmholtz_k=helmholtz_k,
        scale=scale,
        pg=pg,
        chunk=256,
    )
    return pot, grad


def _eval_adaptive_fmm_numpy(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    dip_soa: np.ndarray | None,
    *,
    kernel: AdaptiveKernelKind,
    order: int,
    tol: float,
    kappa: float,
    helmholtz_k: complex,
    scale: complex,
    pg: int,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, float]]:
    """Pure-NumPy adaptive FMM fallback matching the C99 engine's math."""
    dim = tree.dim
    is_cplx = kernel == "helmholtz"
    dt = np.complex128 if is_cplx else np.float64
    if q_soa is not None:
        nd = int(q_soa.shape[0])
    else:
        assert dip_soa is not None
        nd = int(dip_soa.shape[0])
    pot = np.zeros((nd, tree.n_tgt), dtype=dt)
    grad = np.zeros((nd, dim, tree.n_tgt), dtype=dt) if pg == 2 else None

    # List-1 near field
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
                dim,
                tree.src_soa[:, s0:s1],
                t_sub,
                None if q_soa is None else q_soa[:, s0:s1],
                None if dip_soa is None else dip_soa[:, :, s0:s1],
                kernel,
                kappa,
                helmholtz_k,
                scale,
                pg,
            )
            pot[:, t0_b:t1_b] += p_sub
            if grad is not None and g_sub is not None:
                grad[:, :, t0_b:t1_b] += g_sub
    t_near1 = time.perf_counter()

    # Far field via Lists 2, 3, 4 (skip when all interactions are in List-1)
    timings: dict[str, float] = {
        "p2m_s": 0.0,
        "m2m_s": 0.0,
        "m2l_s": 0.0,
        "list3_s": 0.0,
        "list4_s": 0.0,
        "l2l_s": 0.0,
        "l2p_s": 0.0,
        "near_list1_s": t_near1 - t_near0,
    }
    has_far = (
        tree.list2_boxes.size > 0
        or tree.list3_boxes.size > 0
        or tree.list4_boxes.size > 0
    )
    if not has_far:
        return pot, grad, timings

    if dim == 2 and kernel == "laplace":
        _eval_lap2d_far_numpy(
            tree, q_soa, dip_soa, order, float(scale.real), pg, pot, grad, timings
        )
    elif dim == 2:
        _eval_bessel2d_far_numpy(
            tree,
            q_soa,
            dip_soa,
            kernel == "helmholtz",
            order,
            helmholtz_k if kernel == "helmholtz" else complex(kappa),
            scale,
            pg,
            pot,
            grad,
            timings,
        )
    elif kernel == "helmholtz":
        from volumential.fmm.classical_kernels_native._numpy_eval_3d import (
            _eval_fmm3d_far_np,
        )

        far_t = _eval_fmm3d_far_np(
            tree,
            q_soa,
            dip_soa,
            kernel="helmholtz",
            order=order,
            tol=tol,
            kappa=0.0,
            helmholtz_k=helmholtz_k,
            scale=float(scale.real),
            pg=pg,
            pot=pot,
            grad=grad,
            hess=None,
        )
        timings.update(far_t)
    else:
        _eval_fmm3d_far_numpy(
            tree,
            q_soa,
            dip_soa,
            order,
            tol,
            kappa,
            float(scale.real),
            pg,
            pot,
            grad,
            timings,
        )

    return pot, grad, timings


def _eval_lap2d_far_numpy(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    dip_soa: np.ndarray | None,
    p: int,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    timings: dict[str, float],
) -> None:
    """Pure-NumPy 2D Laplace scaled Cauchy far-field evaluator."""
    nd = int(pot.shape[0])
    nb = tree.n_boxes
    mp = np.zeros((nb, nd, p + 1), dtype=np.complex128)
    loc = np.zeros((nb, nd, p + 1), dtype=np.complex128)
    r_lvl = [
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ]

    bn = np.zeros((2 * p + 2, 2 * p + 2), dtype=np.float64)
    for n in range(2 * p + 2):
        bn[n, 0] = 1.0
        for k in range(1, n + 1):
            bn[n, k] = bn[n - 1, k - 1] + bn[n - 1, k]
    ks = np.arange(1, p + 1, dtype=np.float64)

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
        wp = np.vander(w, N=p + 1, increasing=True)  # (ns, p+1)
        if q_soa is not None:
            qs = q_soa[:, s0:s1]
            mp[bi, :, 0] += np.sum(qs, axis=1)
            mp[bi, :, 1:] += -(qs @ wp[:, 1:]) / ks[None, :]
        if dip_soa is not None:
            dc = (dip_soa[:, 0, s0:s1] + 1j * dip_soa[:, 1, s0:s1]) / rb
            mp[bi, :, 1:] += -(dc @ wp[:, :-1])
    t1 = time.perf_counter()

    rpow = 0.5 ** np.arange(p + 1, dtype=np.float64)
    for lv in range(tree.max_depth - 1, 1, -1):
        rb = r_lvl[lv]
        for bi in range(
            int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        ):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.src_end[c] <= tree.src_start[c]:
                    continue
                zeta = (
                    (tree.centers[c, 0] - tree.centers[bi, 0])
                    + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])
                ) / rb
                zp = zeta ** np.arange(p + 1)
                mp[bi, :, 0] += mp[c, :, 0]
                for k in range(1, p + 1):
                    mp[bi, :, k] += -(mp[c, :, 0] / float(k)) * zp[k]
                    m_idx = np.arange(1, k + 1)
                    cf = bn[k - 1, m_idx - 1] * rpow[m_idx] * zp[k - m_idx]
                    mp[bi, :, k] += mp[c, :, 1 : k + 1] @ cf
    t2 = time.perf_counter()

    # List-2 M2L
    for bi in range(nb):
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
            loc[bi, :, 0] += mp[s, :, 0] * math.log(abs(z0)) + np.sum(amu, axis=1)
            for ell in range(1, p + 1):
                c_ml = bn[np.arange(1, p + 1) + ell - 1, ell]
                neg = -1.0 if (ell & 1) else 1.0
                loc[bi, :, ell] += (
                    mp[s, :, 0] * (-neg / float(ell)) + neg * (amu @ c_ml)
                ) * up[ell]
    t3 = time.perf_counter()

    # List-3 M2P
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
            val = (
                mp[s, :, 0:1].real * np.log(np.abs(zd))[None, :]
                + (mp[s, :, 1:] @ wp[:, 1:].T).real
            )
            pot[:, t0_b:t1_b] += scale * val
            if grad is not None:
                fp = (
                    mp[s, :, 0:1] / zd[None, :]
                    - ((mp[s, :, 1:] * ks[None, :]) @ (wp[:, 1:] * w[:, None]).T)
                    / rs
                )
                grad[:, 0, t0_b:t1_b] += scale * fp.real
                grad[:, 1, t0_b:t1_b] += scale * (-fp.imag)
    t4 = time.perf_counter()

    # List-4 P2L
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
            u = rb / z0
            up = np.vander(u, N=p + 2, increasing=True)
            signs = np.where((np.arange(1, p + 1) & 1) == 1, 1.0, -1.0)
            if q_soa is not None:
                qs = q_soa[:, s0:s1]
                loc[bi, :, 0] += qs @ np.log(np.abs(z0))
                loc[bi, :, 1:] += (qs @ up[:, 1 : p + 1]) * (signs / ks)[None, :]
            if dip_soa is not None:
                dc = (dip_soa[:, 0, s0:s1] + 1j * dip_soa[:, 1, s0:s1]) / rb
                d_signs = np.where((np.arange(p + 1) & 1) == 0, -1.0, 1.0)
                loc[bi, :, :] += (dc @ up[:, 1 : p + 2]) * d_signs[None, :]
    t5 = time.perf_counter()

    # L2L
    for lv in range(2, tree.max_depth):
        rb = r_lvl[lv]
        for bi in range(
            int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        ):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.tgt_end[c] <= tree.tgt_start[c]:
                    continue
                eta = (
                    (tree.centers[c, 0] - tree.centers[bi, 0])
                    + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])
                ) / rb
                ep = eta ** np.arange(p + 1)
                for ell in range(p + 1):
                    k_idx = np.arange(ell, p + 1)
                    cf = bn[k_idx, ell] * ep[k_idx - ell]
                    loc[c, :, ell] += rpow[ell] * (loc[bi, :, ell:] @ cf)
    t6 = time.perf_counter()

    # L2P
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

    timings["p2m_s"] = t1 - t0
    timings["m2m_s"] = t2 - t1
    timings["m2l_s"] = t3 - t2
    timings["list3_s"] = t4 - t3
    timings["list4_s"] = t5 - t4
    timings["l2l_s"] = t6 - t5
    timings["l2p_s"] = t7 - t6


def _eval_bessel2d_far_numpy(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    dip_soa: np.ndarray | None,
    is_helm: bool,
    p: int,
    k_val: complex,
    scale: complex,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    timings: dict[str, float],
) -> None:
    """Pure-NumPy 2D Yukawa & Helmholtz scaled Bessel/Hankel far-field evaluator."""
    nd = int(pot.shape[0])
    nb = tree.n_boxes
    n_m = 2 * p + 1
    mp = np.zeros((nb, nd, n_m), dtype=np.complex128)
    loc = np.zeros((nb, nd, n_m), dtype=np.complex128)
    ns_ext = np.arange(-(p + 1), p + 2, dtype=np.int32)
    ns_mid = np.arange(-p, p + 1, dtype=np.int32)
    r_lvl = [
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ]
    kmag = abs(k_val)
    s_lvl = [min(1.0, max(kmag * r, 1.0e-12)) for r in r_lvl]

    def _reg(n_arr: np.ndarray, dist: np.ndarray, sb: float) -> np.ndarray:
        z = (k_val if is_helm else float(k_val.real)) * dist[:, None]
        vals = jv(n_arr[None, :], z) if is_helm else iv(np.abs(n_arr)[None, :], z)
        return vals / (sb ** np.abs(n_arr)[None, :])

    def _sing(n_arr: np.ndarray, dist: np.ndarray, sb: float) -> np.ndarray:
        z = (k_val if is_helm else float(k_val.real)) * dist[:, None]
        vals = (
            hankel1(n_arr[None, :], z) if is_helm else kv(np.abs(n_arr)[None, :], z)
        )
        return vals * (sb ** np.abs(n_arr)[None, :])

    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        sb = s_lvl[int(tree.level[bi])]
        dx = tree.src_soa[0, s0:s1] - tree.centers[bi, 0]
        dy = tree.src_soa[1, s0:s1] - tree.centers[bi, 1]
        rho = np.hypot(dx, dy)
        phi = np.arctan2(dy, dx)
        basis = _reg(ns_ext, rho, sb) * np.exp(-1j * ns_ext[None, :] * phi[:, None])
        if q_soa is not None:
            mp[bi] += q_soa[:, s0:s1] @ basis[:, 1:-1]
        if dip_soa is not None:
            dp_p = 0.5 * (dip_soa[:, 0, s0:s1] + 1j * dip_soa[:, 1, s0:s1])
            dp_m = 0.5 * (dip_soa[:, 0, s0:s1] - 1j * dip_soa[:, 1, s0:s1])
            an = np.abs(ns_mid)
            sc_m = k_val * (sb ** (np.abs(ns_mid - 1) - an))
            sc_p = (-k_val if is_helm else k_val) * (sb ** (np.abs(ns_mid + 1) - an))
            mp[bi] += (dp_m @ basis[:, :-2]) * sc_m[None, :] + (
                dp_p @ basis[:, 2:]
            ) * sc_p[None, :]
    t1 = time.perf_counter()

    # M2M
    for lv in range(tree.max_depth - 1, 1, -1):
        sp, sc = s_lvl[lv], s_lvl[lv + 1]
        for bi in range(
            int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        ):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.src_end[c] <= tree.src_start[c]:
                    continue
                dx = tree.centers[c, 0] - tree.centers[bi, 0]
                dy = tree.centers[c, 1] - tree.centers[bi, 1]
                rho = math.hypot(dx, dy)
                phi = math.atan2(dy, dx)
                dnm = ns_mid[:, None] - ns_mid[None, :]
                tmat = (
                    ((sc / sp) ** np.abs(ns_mid)[None, :])
                    * (
                        sp
                        ** (
                            np.abs(ns_mid)[None, :]
                            + np.abs(dnm)
                            - np.abs(ns_mid)[:, None]
                        )
                    )
                    * _reg(dnm.ravel(), np.array([rho]), sp).reshape(n_m, n_m)
                    * np.exp(-1j * dnm * phi)
                )
                mp[bi] += mp[c] @ tmat.T
    t2 = time.perf_counter()

    # M2L
    lsgn_vec = (
        np.ones(n_m) if is_helm else np.where((np.abs(ns_mid) & 1) == 1, -1.0, 1.0)
    )
    for bi in range(nb):
        ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
        if le <= ls:
            continue
        sl = s_lvl[int(tree.level[bi])]
        for ki in range(ls, le):
            s = int(tree.list2_boxes[ki])
            dx = tree.centers[bi, 0] - tree.centers[s, 0]
            dy = tree.centers[bi, 1] - tree.centers[s, 1]
            dist_r = math.hypot(dx, dy)
            alpha = math.atan2(dy, dx)
            dnl = ns_mid[None, :] - ns_mid[:, None]
            tmat = (
                lsgn_vec[:, None]
                * (
                    sl
                    ** (
                        np.abs(ns_mid)[:, None]
                        + np.abs(ns_mid)[None, :]
                        - np.abs(dnl)
                    )
                )
                * _sing(dnl.ravel(), np.array([dist_r]), sl).reshape(n_m, n_m)
                * np.exp(1j * dnl * alpha)
            )
            loc[bi] += mp[s] @ tmat.T
    t3 = time.perf_counter()

    # List-3 M2P
    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        for ki in range(ls, le):
            s = int(tree.list3_boxes[ki])
            ss = s_lvl[int(tree.level[s])]
            dx = tree.tgt_soa[0, t0_b:t1_b] - tree.centers[s, 0]
            dy = tree.tgt_soa[1, t0_b:t1_b] - tree.centers[s, 1]
            r = np.hypot(dx, dy)
            th = np.arctan2(dy, dx)
            basis = _sing(ns_ext, r, ss) * np.exp(1j * ns_ext[None, :] * th[:, None])
            val = scale * (mp[s] @ basis[:, 1:-1].T)
            pot[:, t0_b:t1_b] += val if is_helm else val.real
            if grad is not None:
                an = np.abs(ns_mid)
                fm = 0.5 * k_val * (ss ** (an - np.abs(ns_mid - 1)))
                fp = 0.5 * k_val * (ss ** (an - np.abs(ns_mid + 1)))
                tm = basis[:, :-2] * fm[None, :]
                tp = basis[:, 2:] * fp[None, :]
                if is_helm:
                    dbx, dby = tm - tp, 1j * (tm + tp)
                else:
                    dbx, dby = -(tm + tp), 1j * (tp - tm)
                gx, gy = scale * (mp[s] @ dbx.T), scale * (mp[s] @ dby.T)
                grad[:, 0, t0_b:t1_b] += gx if is_helm else gx.real
                grad[:, 1, t0_b:t1_b] += gy if is_helm else gy.real
    t4 = time.perf_counter()

    # List-4 P2L
    for bi in range(nb):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        sb = s_lvl[int(tree.level[bi])]
        for ki in range(ls, le):
            s = int(tree.list4_boxes[ki])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            dx = tree.centers[bi, 0] - tree.src_soa[0, s0:s1]
            dy = tree.centers[bi, 1] - tree.src_soa[1, s0:s1]
            dist_r = np.hypot(dx, dy)
            alpha = np.arctan2(dy, dx)
            h_ext = _sing(ns_ext, dist_r, sb) * np.exp(
                1j * ns_ext[None, :] * alpha[:, None]
            )
            if q_soa is not None:
                # index -l corresponds to h_ext[:, (p+1) - l]
                idx_ml = (p + 1) - ns_mid
                loc[bi] += (q_soa[:, s0:s1] @ h_ext[:, idx_ml]) * lsgn_vec[None, :]
            if dip_soa is not None:
                dp_p = 0.5 * (dip_soa[:, 0, s0:s1] + 1j * dip_soa[:, 1, s0:s1])
                dp_m = 0.5 * (dip_soa[:, 0, s0:s1] - 1j * dip_soa[:, 1, s0:s1])
                al = np.abs(ns_mid)
                m1, m2 = 1 - ns_mid, -1 - ns_mid
                f1 = k_val * (sb ** (al - np.abs(m1))) * lsgn_vec
                f2 = (
                    (-k_val if is_helm else k_val)
                    * (sb ** (al - np.abs(m2)))
                    * lsgn_vec
                )
                loc[bi] += (dp_m @ h_ext[:, m1 + (p + 1)]) * f1[None, :] + (
                    dp_p @ h_ext[:, m2 + (p + 1)]
                ) * f2[None, :]
    t5 = time.perf_counter()

    # L2L
    for lv in range(2, tree.max_depth):
        sp, sc = s_lvl[lv], s_lvl[lv + 1]
        for bi in range(
            int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        ):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.tgt_end[c] <= tree.tgt_start[c]:
                    continue
                dx = tree.centers[c, 0] - tree.centers[bi, 0]
                dy = tree.centers[c, 1] - tree.centers[bi, 1]
                rho = math.hypot(dx, dy)
                phi = math.atan2(dy, dx)
                dml = ns_mid[None, :] - ns_mid[:, None]
                tmat = (
                    ((sc / sp) ** np.abs(ns_mid)[:, None])
                    * (
                        sp
                        ** (
                            np.abs(ns_mid)[:, None]
                            + np.abs(dml)
                            - np.abs(ns_mid)[None, :]
                        )
                    )
                    * _reg(dml.ravel(), np.array([rho]), sp).reshape(n_m, n_m)
                    * np.exp(1j * dml * phi)
                )
                loc[c] += loc[bi] @ tmat.T
    t6 = time.perf_counter()

    # L2P
    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        sb = s_lvl[int(tree.level[bi])]
        dx = tree.tgt_soa[0, t0_b:t1_b] - tree.centers[bi, 0]
        dy = tree.tgt_soa[1, t0_b:t1_b] - tree.centers[bi, 1]
        r = np.hypot(dx, dy)
        th = np.arctan2(dy, dx)
        basis = _reg(ns_ext, r, sb) * np.exp(1j * ns_ext[None, :] * th[:, None])
        val = scale * (loc[bi] @ basis[:, 1:-1].T)
        pot[:, t0_b:t1_b] += val if is_helm else val.real
        if grad is not None:
            al = np.abs(ns_mid)
            fm = 0.5 * k_val * (sb ** (np.abs(ns_mid - 1) - al))
            fp = 0.5 * k_val * (sb ** (np.abs(ns_mid + 1) - al))
            tm = basis[:, :-2] * fm[None, :]
            tp = basis[:, 2:] * fp[None, :]
            if is_helm:
                dbx, dby = tm - tp, 1j * (tm + tp)
            else:
                dbx, dby = tm + tp, 1j * (tm - tp)
            gx, gy = scale * (loc[bi] @ dbx.T), scale * (loc[bi] @ dby.T)
            grad[:, 0, t0_b:t1_b] += gx if is_helm else gx.real
            grad[:, 1, t0_b:t1_b] += gy if is_helm else gy.real
    t7 = time.perf_counter()

    timings["p2m_s"] = t1 - t0
    timings["m2m_s"] = t2 - t1
    timings["m2l_s"] = t3 - t2
    timings["list3_s"] = t4 - t3
    timings["list4_s"] = t5 - t4
    timings["l2l_s"] = t6 - t5
    timings["l2p_s"] = t7 - t6


def _apply_csr_np(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, mat: np.ndarray
) -> np.ndarray:
    """Apply sparse CSR matrix ``D`` along the last axis of ``mat (..., n_sh)``."""
    n_sh = int(offs.size) - 1
    out = np.zeros_like(mat)
    for r in range(n_sh):
        s0, s1 = int(offs[r]), int(offs[r + 1])
        if s1 > s0:
            out[..., r] = mat[..., cols[s0:s1]] @ vals[s0:s1]
    return out


def _eval_fmm3d_far_numpy(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    dip_soa: np.ndarray | None,
    p: int,
    tol: float,
    kappa: float,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    timings: dict[str, float],
) -> None:
    """Pure-NumPy 3D Laplace & Yukawa far-field evaluator (6-cone plane-wave M2L)."""
    nd = int(pot.shape[0])
    nb = tree.n_boxes
    n_sh = (p + 1) ** 2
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

    # 1. P2M
    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_h = 1.0 / hb
        gamma = kappa * hb
        xh = (tree.src_soa[0, s0:s1] - tree.centers[bi, 0]) * inv_h
        yh = (tree.src_soa[1, s0:s1] - tree.centers[bi, 1]) * inv_h
        zh = (tree.src_soa[2, s0:s1] - tree.centers[bi, 2]) * inv_h
        h_mat = _eval_schmidt_solid_harmonics_np(p, xh, yh, zh, 0.0)
        if kappa == 0.0:
            if q_soa is not None:
                mp[bi] += q_soa[:, s0:s1] @ h_mat
            if dip_soa is not None:
                mx = (dip_soa[:, 0, s0:s1] * inv_h) @ h_mat
                my = (dip_soa[:, 1, s0:s1] * inv_h) @ h_mat
                mz = (dip_soa[:, 2, s0:s1] * inv_h) @ h_mat
                mp[bi] += (
                    _apply_csr_np(ox, cx_d, vx, mx)
                    + _apply_csr_np(oy, cy_d, vy, my)
                    + _apply_csr_np(oz, cz_d, vz, mz)
                )
        else:
            r_phys = np.sqrt(xh * xh + yh * yh + zh * zh) * hb
            fn = _eval_reduced_bessel_i_np(
                p + (1 if dip_soa is not None else 0), kappa * r_phys
            )
            if q_soa is not None:
                r_mat = h_mat.copy()
                for n in range(p + 1):
                    r_mat[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
                mp[bi] += q_soa[:, s0:s1] @ r_mat
            if dip_soa is not None:
                dhx = _apply_csr_np(ox, cx_d, vx, h_mat)
                dhy = _apply_csr_np(oy, cy_d, vy, h_mat)
                dhz = _apply_csr_np(oz, cz_d, vz, h_mat)
                for n in range(p + 1):
                    sl = slice(n * n, (n + 1) ** 2)
                    f_n = fn[:, n : n + 1]
                    rf = (gamma * gamma / float(2 * n + 3)) * fn[:, n + 1 : n + 2]
                    gx_b = f_n * dhx[:, sl] + rf * h_mat[:, sl] * xh[:, None]
                    gy_b = f_n * dhy[:, sl] + rf * h_mat[:, sl] * yh[:, None]
                    gz_b = f_n * dhz[:, sl] + rf * h_mat[:, sl] * zh[:, None]
                    mp[bi, :, sl] += (
                        (dip_soa[:, 0, s0:s1] * inv_h) @ gx_b
                        + (dip_soa[:, 1, s0:s1] * inv_h) @ gy_b
                        + (dip_soa[:, 2, s0:s1] * inv_h) @ gz_b
                    )
    t1 = time.perf_counter()

    # 2. M2M
    for lv in range(tree.max_depth - 1, 1, -1):
        h_c = tree.root_extent / float(1 << (lv + 1))
        g_c = 0.0 if kappa == 0.0 else float(f"{kappa * h_c:.12g}")
        t_m2m = _build_octant_m2m_matrix_cached(p, g_c)
        for bi in range(
            int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        ):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for q in range(8):
                c = int(tree.children[bi, q])
                if c < 0 or tree.src_end[c] <= tree.src_start[c]:
                    continue
                sgn = wh[pars, q ^ 7]
                mp[bi] += ((mp[c] * sgn[None, :]) @ t_m2m.T) * sgn[None, :]
    t2 = time.perf_counter()

    # 3. List-2 M2L via 6-cone plane waves
    for lv in range(2, tree.max_depth + 1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        offs_lv = tree.list2_offsets[b0 : b1 + 1]
        p0, p1 = int(offs_lv[0]), int(offs_lv[-1])
        if p1 <= p0:
            continue
        h_lv = tree.root_extent / float(1 << lv)
        g_k = 0.0 if kappa == 0.0 else float(f"{kappa * h_lv:.12g}")
        ops = _build_m2l_3d_ops_cached(p, g_k, float(tol))
        sb_all = tree.list2_boxes[p0:p1]
        tb_all = np.repeat(np.arange(b0, b1, dtype=np.int32), np.diff(offs_lv))
        dxyz = tree.coords_int[tb_all] - tree.coords_int[sb_all]
        keys = ((dxyz[:, 0] + 3) * 7 + (dxyz[:, 1] + 3)) * 7 + (dxyz[:, 2] + 3)
        cones = cone_lut[keys]
        cids = cid_lut[keys]

        def _rot(mat_pack: np.ndarray, vec: np.ndarray) -> np.ndarray:
            out_v = np.empty_like(vec)
            for n in range(p + 1):
                s0_n = n * n
                w = 2 * n + 1
                blk = mat_pack[s0_n : s0_n + w, :w]
                out_v[..., s0_n : s0_n + w] = vec[..., s0_n : s0_n + w] @ blk.T
            return out_v

        for ax in range(3):
            m_pos = cones == (2 * ax)
            m_neg = cones == (2 * ax + 1)
            m_ax = m_pos | m_neg
            if not np.any(m_ax):
                continue
            act_s = np.unique(sb_all[m_ax])
            act_t = np.unique(tb_all[m_ax])
            n_exp = ops.mode_counts[ax]
            m_sub = mp[act_s]  # (ns_act, nd, n_sh)
            if ax == 1:
                m_sub = _rot(ops.w_z2y, m_sub)
            elif ax == 2:
                m_sub = _rot(ops.w_z2x, m_sub)
            # Radial M2E
            m_ev = m_sub[:, :, ops.rad_even_col]  # (ns, nd, n_ch, k_e)
            m_od = m_sub[:, :, ops.rad_odd_col]
            ev = np.einsum("clm,sdcm->sdcl", ops.rad_even_val, m_ev)
            od = np.einsum("clm,sdcm->sdcl", ops.rad_odd_val, m_od)
            wp = ev + od
            wn = ev - od
            rm = ops.ring_of_mode[ax]
            ep_re = np.einsum(
                "ec,sdce->sde",
                ops.az_m2e_re[ax],
                wp[:, :, : ops.n_ch_re, :][:, :, :, rm],
            )
            ep_im = np.einsum(
                "ec,sdce->sde",
                ops.az_m2e_im[ax],
                wp[:, :, ops.n_ch_re :, :][:, :, :, rm],
            )
            en_re = np.einsum(
                "ec,sdce->sde",
                ops.az_m2e_re[ax],
                wn[:, :, : ops.n_ch_re, :][:, :, :, rm],
            )
            en_im = np.einsum(
                "ec,sdce->sde",
                ops.az_m2e_im[ax],
                wn[:, :, ops.n_ch_re :, :][:, :, :, rm],
            )

            vp = np.zeros((act_t.size, nd, n_exp), dtype=np.complex128)
            vn = np.zeros((act_t.size, nd, n_exp), dtype=np.complex128)
            ep_c = ep_re + 1j * ep_im
            en_c = en_re + 1j * en_im
            if np.any(m_pos):
                si_p = np.searchsorted(act_s, sb_all[m_pos])
                ti_p = np.searchsorted(act_t, tb_all[m_pos])
                sh_p = (
                    ops.shift_re[2 * ax][cids[m_pos]]
                    + 1j * ops.shift_im[2 * ax][cids[m_pos]]
                )
                np.add.at(vp, ti_p, ep_c[si_p] * sh_p[:, None, :])
            if np.any(m_neg):
                si_n = np.searchsorted(act_s, sb_all[m_neg])
                ti_n = np.searchsorted(act_t, tb_all[m_neg])
                sh_n = (
                    ops.shift_re[2 * ax + 1][cids[m_neg]]
                    + 1j * ops.shift_im[2 * ax + 1][cids[m_neg]]
                )
                np.add.at(vn, ti_n, en_c[si_n] * sh_n[:, None, :])

            vev = vp + vn
            vod = vp - vn
            t_ev = np.zeros((act_t.size, nd, ops.n_ch, ops.n_lam), dtype=np.float64)
            t_od = np.zeros((act_t.size, nd, ops.n_ch, ops.n_lam), dtype=np.float64)
            rstarts = ops.ring_starts[ax]
            for j in range(ops.n_lam):
                e0, e1 = int(rstarts[j]), int(rstarts[j + 1])
                ae = ops.az_e2l[ax][e0:e1]
                t_ev[:, :, : ops.n_ch_re, j] = np.einsum(
                    "sde,ec->sdc", vev[:, :, e0:e1].real, ae[:, : ops.n_ch_re]
                )
                t_od[:, :, : ops.n_ch_re, j] = np.einsum(
                    "sde,ec->sdc", vod[:, :, e0:e1].real, ae[:, : ops.n_ch_re]
                )
                t_ev[:, :, ops.n_ch_re :, j] = np.einsum(
                    "sde,ec->sdc", vev[:, :, e0:e1].imag, ae[:, ops.n_ch_re :]
                )
                t_od[:, :, ops.n_ch_re :, j] = np.einsum(
                    "sde,ec->sdc", vod[:, :, e0:e1].imag, ae[:, ops.n_ch_re :]
                )
            t_sel = np.where(
                ops.sh_z_par[None, None, :, None] > 0.0,
                t_ev[:, :, ops.sh_to_ch, :],
                t_od[:, :, ops.sh_to_ch, :],
            )
            l_rot = np.einsum("sl,tdsl->tds", ops.rad_e2l_val, t_sel)
            if ax == 1:
                l_rot = _rot(ops.w_y2z, l_rot)
            elif ax == 2:
                l_rot = _rot(ops.w_x2z, l_rot)
            loc[act_t] += (1.0 / h_lv) * l_rot
    t3 = time.perf_counter()

    # 4. List-3 M2P
    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        for ki in range(ls, le):
            s = int(tree.list3_boxes[ki])
            hs = tree.root_extent / float(1 << int(tree.level[s]))
            inv_hs = 1.0 / hs
            dx = tree.tgt_soa[0, t0_b:t1_b] - tree.centers[s, 0]
            dy = tree.tgt_soa[1, t0_b:t1_b] - tree.centers[s, 1]
            dz = tree.tgt_soa[2, t0_b:t1_b] - tree.centers[s, 2]
            xh, yh, zh = dx * inv_hs, dy * inv_hs, dz * inv_hs
            r = np.sqrt(xh * xh + yh * yh + zh * zh)
            inv_r = 1.0 / r
            ux, uy, uz = xh * inv_r, yh * inv_r, zh * inv_r
            h_mat = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
            gn = (
                _eval_reduced_bessel_k_np(p + (1 if pg == 2 else 0), kappa * r * hs)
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
            pot[:, t0_b:t1_b] += (scale * inv_hs) * (mp[s] @ k_mat.T)
            if grad is not None:
                dhx = _apply_csr_np(ox, cx_d, vx, h_mat)
                dhy = _apply_csr_np(oy, cy_d, vy, h_mat)
                dhz = _apply_csr_np(oz, cz_d, vz, h_mat)
                kx = np.empty_like(h_mat)
                ky = np.empty_like(h_mat)
                kz = np.empty_like(h_mat)
                rp = inv_r * inv_r
                for n in range(p + 1):
                    sl = slice(n * n, (n + 1) ** 2)
                    wh_n = (gn[:, n] * rp)[:, None]
                    wr_n = (-(2 * n + 1) * gn[:, n + 1] * rp)[:, None]
                    kx[:, sl] = wh_n * dhx[:, sl] + wr_n * h_mat[:, sl] * ux[:, None]
                    ky[:, sl] = wh_n * dhy[:, sl] + wr_n * h_mat[:, sl] * uy[:, None]
                    kz[:, sl] = wh_n * dhz[:, sl] + wr_n * h_mat[:, sl] * uz[:, None]
                    rp = rp * inv_r
                fg = scale * inv_hs * inv_hs
                grad[:, 0, t0_b:t1_b] += fg * (mp[s] @ kx.T)
                grad[:, 1, t0_b:t1_b] += fg * (mp[s] @ ky.T)
                grad[:, 2, t0_b:t1_b] += fg * (mp[s] @ kz.T)
    t4 = time.perf_counter()

    # 5. List-4 P2L
    for bi in range(nb):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_hb = 1.0 / hb
        for ki in range(ls, le):
            s = int(tree.list4_boxes[ki])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            dx = tree.src_soa[0, s0:s1] - tree.centers[bi, 0]
            dy = tree.src_soa[1, s0:s1] - tree.centers[bi, 1]
            dz = tree.src_soa[2, s0:s1] - tree.centers[bi, 2]
            xh, yh, zh = dx * inv_hb, dy * inv_hb, dz * inv_hb
            r = np.sqrt(xh * xh + yh * yh + zh * zh)
            inv_r = 1.0 / r
            ux, uy, uz = xh * inv_r, yh * inv_r, zh * inv_r
            h_mat = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
            gn = (
                _eval_reduced_bessel_k_np(
                    p + (1 if dip_soa is not None else 0), kappa * r * hb
                )
                if kappa > 0.0
                else np.ones((r.size, p + 2), dtype=np.float64)
            )
            if q_soa is not None:
                k_mat = np.empty_like(h_mat)
                rp = inv_r.copy()
                for n in range(p + 1):
                    k_mat[:, n * n : (n + 1) ** 2] = (
                        h_mat[:, n * n : (n + 1) ** 2] * (gn[:, n] * rp)[:, None]
                    )
                    rp = rp * inv_r
                loc[bi] += (q_soa[:, s0:s1] * inv_hb) @ k_mat
            if dip_soa is not None:
                dhx = _apply_csr_np(ox, cx_d, vx, h_mat)
                dhy = _apply_csr_np(oy, cy_d, vy, h_mat)
                dhz = _apply_csr_np(oz, cz_d, vz, h_mat)
                kx = np.empty_like(h_mat)
                ky = np.empty_like(h_mat)
                kz = np.empty_like(h_mat)
                rp = inv_r * inv_r
                for n in range(p + 1):
                    sl = slice(n * n, (n + 1) ** 2)
                    wh_n = (gn[:, n] * rp)[:, None]
                    wr_n = (-(2 * n + 1) * gn[:, n + 1] * rp)[:, None]
                    kx[:, sl] = wh_n * dhx[:, sl] + wr_n * h_mat[:, sl] * ux[:, None]
                    ky[:, sl] = wh_n * dhy[:, sl] + wr_n * h_mat[:, sl] * uy[:, None]
                    kz[:, sl] = wh_n * dhz[:, sl] + wr_n * h_mat[:, sl] * uz[:, None]
                    rp = rp * inv_r
                ih2 = inv_hb * inv_hb
                loc[bi] += (
                    (dip_soa[:, 0, s0:s1] * ih2) @ kx
                    + (dip_soa[:, 1, s0:s1] * ih2) @ ky
                    + (dip_soa[:, 2, s0:s1] * ih2) @ kz
                )
    t5 = time.perf_counter()

    # 6. L2L
    for lv in range(2, tree.max_depth):
        h_c = tree.root_extent / float(1 << (lv + 1))
        g_c = 0.0 if kappa == 0.0 else float(f"{kappa * h_c:.12g}")
        t_m2m = _build_octant_m2m_matrix_cached(p, g_c)
        for bi in range(
            int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        ):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for q in range(8):
                c = int(tree.children[bi, q])
                if c < 0 or tree.tgt_end[c] <= tree.tgt_start[c]:
                    continue
                sgn = wh[pars, q ^ 7]
                loc[c] += ((loc[bi] * sgn[None, :]) @ t_m2m) * sgn[None, :]
    t6 = time.perf_counter()

    # 7. L2P
    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_h = 1.0 / hb
        gamma = kappa * hb
        xh = (tree.tgt_soa[0, t0_b:t1_b] - tree.centers[bi, 0]) * inv_h
        yh = (tree.tgt_soa[1, t0_b:t1_b] - tree.centers[bi, 1]) * inv_h
        zh = (tree.tgt_soa[2, t0_b:t1_b] - tree.centers[bi, 2]) * inv_h
        h_mat = _eval_schmidt_solid_harmonics_np(p, xh, yh, zh, 0.0)
        if kappa == 0.0:
            pot[:, t0_b:t1_b] += scale * (loc[bi] @ h_mat.T)
            if grad is not None:
                dhx = _apply_csr_np(ox, cx_d, vx, h_mat)
                dhy = _apply_csr_np(oy, cy_d, vy, h_mat)
                dhz = _apply_csr_np(oz, cz_d, vz, h_mat)
                sg = scale * inv_h
                grad[:, 0, t0_b:t1_b] += sg * (loc[bi] @ dhx.T)
                grad[:, 1, t0_b:t1_b] += sg * (loc[bi] @ dhy.T)
                grad[:, 2, t0_b:t1_b] += sg * (loc[bi] @ dhz.T)
        else:
            r_phys = np.sqrt(xh * xh + yh * yh + zh * zh) * hb
            fn = _eval_reduced_bessel_i_np(p + (1 if pg == 2 else 0), kappa * r_phys)
            r_mat = h_mat.copy()
            for n in range(p + 1):
                r_mat[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
            pot[:, t0_b:t1_b] += scale * (loc[bi] @ r_mat.T)
            if grad is not None:
                dhx = _apply_csr_np(ox, cx_d, vx, h_mat)
                dhy = _apply_csr_np(oy, cy_d, vy, h_mat)
                dhz = _apply_csr_np(oz, cz_d, vz, h_mat)
                gx_b = np.empty_like(h_mat)
                gy_b = np.empty_like(h_mat)
                gz_b = np.empty_like(h_mat)
                for n in range(p + 1):
                    sl = slice(n * n, (n + 1) ** 2)
                    f_n = fn[:, n : n + 1]
                    rf = (gamma * gamma / float(2 * n + 3)) * fn[:, n + 1 : n + 2]
                    gx_b[:, sl] = f_n * dhx[:, sl] + rf * h_mat[:, sl] * xh[:, None]
                    gy_b[:, sl] = f_n * dhy[:, sl] + rf * h_mat[:, sl] * yh[:, None]
                    gz_b[:, sl] = f_n * dhz[:, sl] + rf * h_mat[:, sl] * zh[:, None]
                sg = scale * inv_h
                grad[:, 0, t0_b:t1_b] += sg * (loc[bi] @ gx_b.T)
                grad[:, 1, t0_b:t1_b] += sg * (loc[bi] @ gy_b.T)
                grad[:, 2, t0_b:t1_b] += sg * (loc[bi] @ gz_b.T)
    t7 = time.perf_counter()

    timings["p2m_s"] = t1 - t0
    timings["m2m_s"] = t2 - t1
    timings["m2l_s"] = t3 - t2
    timings["list3_s"] = t4 - t3
    timings["list4_s"] = t5 - t4
    timings["l2l_s"] = t6 - t5
    timings["l2p_s"] = t7 - t6
