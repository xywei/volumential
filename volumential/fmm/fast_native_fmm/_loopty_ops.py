# SPDX-License-Identifier: MIT
"""Loopty native-C near-field, P2M/L2P, and direct-sum operations."""

from __future__ import annotations

import itertools
import math
import os
import threading
from typing import Any

import numpy as np

from volumential.fmm.fast_native_fmm import _types as _ft
from volumential.tree.geometry import encode_lexicographic_grid_keys as _pack3


def _pack_points_into_tiles(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, q: np.ndarray | None = None, *,
    leaf_starts: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, np.ndarray, np.ndarray]:
    from volumential.fmm._fast_native_kernels import P2P_TILE_WIDTH as BW

    n = int(x.size)
    ls = (
        np.array([0, n] if n > 0 else [0], np.int32)
        if leaf_starts is None else leaf_starts
    )
    tpl = (np.diff(ls) + BW - 1) // BW
    bts = _ft._csr_offsets(tpl)
    nt = int(bts[-1])
    coords = np.zeros((3, nt, BW), np.float64)
    flat_c, soa, slot_idx = coords.reshape(3, -1), (x, y, z), np.empty(n, np.int64)
    for a in range(int(tpl.size)):
        s, e = int(ls[a]), int(ls[a + 1])
        b0, b1, cnt = int(bts[a]) * BW, int(bts[a + 1]) * BW, e - s
        slot_idx[s:e] = np.arange(b0, b0 + cnt, dtype=np.int64)
        for d in range(3):
            flat_c[d, b0 : b0 + cnt] = soa[d][s:e]
            if b0 + cnt < b1:  # Pad trailing lanes with in-box point for Yukawa.
                flat_c[d, b0 + cnt : b1] = soa[d][s]
    if q is None:
        return coords, None, slot_idx, bts, tpl
    qt = np.zeros((nt, BW), np.float64)
    qt.ravel()[slot_idx] = q
    return coords, qt, slot_idx, bts, tpl


def _run_direct_eval_loopty(
    sx: np.ndarray, sy: np.ndarray, sz: np.ndarray, sq: np.ndarray,
    tx: np.ndarray, ty: np.ndarray, tz: np.ndarray, *,
    is_yukawa: bool, kappa: float, scale: float,
) -> np.ndarray:
    from volumential.fmm import _fast_native_kernels as _fnk

    if tx.size == 0 or sx.size == 0:
        return np.zeros(int(tx.size), np.float64)
    s_coords, sq_t, _, _, _ = _pack_points_into_tiles(sx, sy, sz, sq)
    t_coords = _pack_points_into_tiles(tx, ty, tz)[0]
    out_t = np.empty((int(t_coords.shape[1]), _fnk.P2P_TILE_WIDTH), np.float64)
    n_sq, neg_ks = 0, 0.0
    if is_yukawa:
        max_r = math.sqrt(sum(
            (max(float(a.max()), float(b.max()))
             - min(float(a.min()), float(b.min()))) ** 2
            for a, b in ((sx, tx), (sy, ty), (sz, tz))
        ))
        n_sq = _fnk.select_yukawa_squaring_steps(kappa * max_r)
        neg_ks = -kappa / float(1 << n_sq) if n_sq > 0 else -kappa
    _fnk.native_c_fast_native_kernel(
        "direct_eval", "<f8", ndim=3, is_yukawa=is_yukawa, n_sq=n_sq
    )(
        s_coords=s_coords, sq=sq_t, t_coords=t_coords,
        neg_kappa_scaled=float(neg_ks), scale=float(scale), out=out_t,
    )
    return _ft._c(out_t.ravel()[: int(tx.size)])


def _run_octree_bin_and_reorder_loopty(
    x_in: np.ndarray, y_in: np.ndarray, z_in: np.ndarray,
    ox: float, oy: float, oz: float, inv_h: float, nb: int,
) -> tuple[np.ndarray, ...]:
    from volumential.fmm._fast_native_kernels import native_c_fast_native_kernel

    n, coords_in = int(x_in.size), _ft._c(np.vstack((x_in, y_in, z_in)))
    cell_of_pt = np.empty(n, np.int32)
    native_c_fast_native_kernel("grid_bin", "<f8", ndim=3)(
        coords=coords_in, origin=np.array([ox, oy, oz], np.float64),
        inv_h=float(inv_h), nb=np.int32(nb), nb_m1_f=float(nb - 1),
        cell_of_pt=cell_of_pt,
    )
    cell_starts = _ft._csr_offsets(np.bincount(cell_of_pt, minlength=nb**3))
    perm = _ft._c(np.argsort(cell_of_pt, kind="stable"), np.int32)
    inv_perm = np.empty(n, np.int32)
    inv_perm[perm] = np.arange(n, dtype=np.int32)
    coords_out = np.empty((3, n), np.float64)
    native_c_fast_native_kernel("gather_coords", "<f8")(
        coords_in=coords_in, perm=perm, coords_out=coords_out
    )
    return (
        cell_of_pt, cell_starts, perm, inv_perm,
        *(_ft._c(coords_out[d]) for d in range(3)),
    )


def _build_leaf_p2p_tiles(
    nb: int, leaf_starts: np.ndarray, cell_to_leaf: np.ndarray,
    leaf_coords: np.ndarray, x_soa: np.ndarray, y_soa: np.ndarray,
    z_soa: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    tuple[tuple[np.ndarray, np.ndarray], ...], np.ndarray, np.ndarray,
]:
    tile_coords, _, slot_idx, bts, tpl = _pack_points_into_tiles(
        x_soa, y_soa, z_soa, leaf_starts=leaf_starts
    )
    tile_coords.setflags(write=False)
    nt, max_k = int(bts[-1]), int(tpl.max()) if tpl.size > 0 else 0
    raw = [
        (_ft._ro(bts[:-1][tpl > kb] + ka), _ft._ro(bts[:-1][tpl > kb] + kb))
        for ka in range(max_k) for kb in range(ka + 1, max_k) if np.any(tpl > kb)
    ]
    for off in itertools.product((0, 1), (-1, 0, 1), (-1, 0, 1)):
        if off <= (0, 0, 0):
            continue
        jc = leaf_coords + np.asarray(off, np.int64)
        ia = np.flatnonzero(np.all((jc >= 0) & (jc < nb), axis=1))
        if not ia.size:
            continue
        ib = cell_to_leaf[_pack3(jc[ia], nb)]
        va, vb = ia[ib >= 0], ib[ib >= 0]
        if not va.size:
            continue
        kc_a, kc_b = tpl[va], tpl[vb]
        for ka, kb in itertools.product(
            range(int(kc_a.max())), range(int(kc_b.max()))
        ):
            if np.any(m := (kc_a > ka) & (kc_b > kb)):
                raw.append((_ft._ro(bts[va[m]] + ka), _ft._ro(bts[vb[m]] + kb)))
    raw.sort(key=lambda pair: -int(pair[0].size))
    merged: list[tuple[list[np.ndarray], list[np.ndarray],
                       np.ndarray, np.ndarray]] = []
    for ta, tb in raw:
        for m_ta, m_tb, ua, ub in merged:
            if not np.any(ua[ta]) and not np.any(ub[tb]):
                m_ta.append(ta)
                m_tb.append(tb)
                ua[ta] = ub[tb] = True
                break
        else:
            ua, ub = np.zeros(nt, np.bool_), np.zeros(nt, np.bool_)
            ua[ta] = ub[tb] = True
            merged.append(([ta], [tb], ua, ub))
    batches = tuple(
        (m_ta[0] if len(m_ta) == 1 else _ft._ro(np.concatenate(m_ta)),
         m_tb[0] if len(m_tb) == 1 else _ft._ro(np.concatenate(m_tb)))
        for m_ta, m_tb, _, _ in merged
    )
    sids = np.arange(nt, dtype=np.int32)
    ba, bb = [a for a, _ in batches], [b for _, b in batches]
    ta_all, tb_all = np.concatenate([sids, *ba, *bb]), (
        np.concatenate([sids, *bb, *ba])
    )
    ord_f = np.argsort(ta_all, kind="stable")
    f_starts = _ft._csr_offsets(np.bincount(ta_all[ord_f], minlength=nt), np.int64)
    return (
        tile_coords, slot_idx, _ft._ro(np.arange(nt + 1), np.int64), _ft._ro(sids),
        batches, _ft._ro(f_starts, np.int64), _ft._ro(tb_all[ord_f]),
    )


def _run_p2p_list1_loopty(
    tile_coords: np.ndarray, slot_idx: np.ndarray, self_starts: np.ndarray,
    self_nbrs: np.ndarray, pair_batches: tuple[tuple[np.ndarray, np.ndarray], ...],
    full_starts: np.ndarray, full_nbrs: np.ndarray, q_soa: np.ndarray, *,
    kernel: _ft.FastKernelKind, kappa: float, n_sq: int, scale: float,
    ws_owner: Any = None,
) -> np.ndarray:
    from loopty import Rows

    from volumential.fmm import _fast_native_kernels as _fnk

    nt = int(tile_coords.shape[1])
    if nt == 0:
        return np.zeros(int(q_soa.size), np.float64)
    omp_env = os.environ.get("OMP_NUM_THREADS", "").strip()
    omp_t = int(omp_env) if omp_env.isdigit() else 0
    use_newton = len(pair_batches) <= 16 or (0 < omp_t <= 4)
    ws_local = getattr(ws_owner, "_p2p_ws_local", None) if ws_owner else None
    if ws_owner is not None and ws_local is None:
        ws_local = ws_owner._p2p_ws_local = threading.local()
    sfx, neg_ks, eff_nsq = (
        ("laplace", 0.0, 6) if kernel == "laplace"
        else (("yukawa_ss", float(-kappa / float(1 << n_sq)), int(n_sq))
              if n_sq > 0 else ("yukawa_exact", float(-kappa), 6))
    )
    attr = "plan_newton" if use_newton else "plan_single"
    plan = getattr(ws_local, attr, None) if ws_local is not None else None
    if plan is None:
        bw, par = _fnk.P2P_TILE_WIDTH, ((omp_t != 1) if use_newton else True)
        q_t, u_a = np.zeros((nt, bw), np.float64), np.empty((nt, bw), np.float64)
        nbr = Rows(
            self_nbrs if use_newton else full_nbrs,
            offsets=self_starts if use_newton else full_starts,
        )
        b_main = _fnk.native_c_fast_native_kernel(
            f"p2p_{sfx}", "<f8", ndim=3, n_sq=eff_nsq, parallel=par
        ).bind(
            coords=tile_coords, q=q_t, nbr_tile=nbr, neg_kappa_scaled=neg_ks,
            scale=1.0 if use_newton else float(scale), u=u_a,
        )
        if not use_newton:
            plan = (q_t, u_a, None, b_main, ())
        else:
            u_b = np.empty((nt, bw), np.float64)
            k_par, k_seq = (
                _fnk.native_c_fast_native_kernel(
                    f"p2p_newton_{sfx}", "<f8", ndim=3, n_sq=eff_nsq, parallel=p
                ) for p in (par, False)
            )
            b_pairs = tuple(
                (k_par if int(ta.size) >= 64 else k_seq).bind(
                    coords=tile_coords, q=q_t, ta_ids=ta, tb_ids=tb,
                    neg_kappa_scaled=neg_ks, u_a=u_a, u_b=u_b,
                ) for ta, tb in pair_batches
            )
            plan = (q_t, u_a, u_b, b_main, b_pairs)
        if ws_local is not None:
            setattr(ws_local, attr, plan)
    q_t, u_a, u_b, b_main, b_pairs = plan
    q_t.fill(0.0)
    q_t.ravel()[slot_idx] = q_soa
    if u_b is not None:
        u_b.fill(0.0)
    b_main()
    for b_fn in b_pairs:
        b_fn()
    if u_b is not None:
        u_a += u_b
        if scale != 1.0:
            u_a *= scale
    return _ft._c(u_a.ravel()[slot_idx])


def _run_schmidt_loopty(
    kind: str, *, is_yukawa: bool, inv_b: float, kappa: float,
    leaf_starts: np.ndarray, cx: np.ndarray, cy: np.ndarray, cz: np.ndarray,
    x_soa: np.ndarray, y_soa: np.ndarray, z_soa: np.ndarray,
    a_mat: np.ndarray, b_mat: np.ndarray, sec_shift: np.ndarray,
    miller_c: np.ndarray, sh_cos_idx: np.ndarray, sh_sin_idx: np.ndarray,
    q_soa: np.ndarray | None = None, mp_out: np.ndarray | None = None,
    loc_in: np.ndarray | None = None, u_out: np.ndarray | None = None,
) -> None:
    from loopty import Rows

    from volumential.fmm._fast_native_kernels import native_c_fast_native_kernel

    extra = (
        {"q": Rows(q_soa, offsets=leaf_starts), "mp_out": mp_out} if kind == "p2m"
        else {"loc_in": loc_in, "u_out": Rows(u_out, offsets=leaf_starts)}
    )
    native_c_fast_native_kernel(
        f"{kind}_{'yukawa' if is_yukawa else 'laplace'}", "<f8"
    )(
        cx=cx, cy=cy, cz=cz, x=Rows(x_soa, offsets=leaf_starts),
        y=Rows(y_soa, offsets=leaf_starts), z=Rows(z_soa, offsets=leaf_starts),
        a_mat=a_mat, b_mat=b_mat, sec_c=sec_shift, miller_c=miller_c,
        sh_cos_idx=sh_cos_idx, sh_sin_idx=sh_sin_idx,
        inv_b=float(inv_b), kappa=float(kappa), **extra,
    )


def direct_sum_3d(
    sources: np.ndarray, charges: np.ndarray, *,
    kernel: _ft.FastKernelKind = "laplace", kappa: float = 0.0,
    normalization: _ft.KernelNormalization = "green",
    target_indices: np.ndarray | None = None,
    points_layout: _ft.PointsLayout = "auto",
) -> np.ndarray:
    """Evaluate exact :math:`O(N^2)` 3D Laplace or Yukawa point sums."""
    knl, kap, _, scale = _ft._validate_kernel_args(kernel, kappa, normalization)
    sx, sy, sz, n = _ft._normalize_points_3d(sources, points_layout=points_layout)
    sq = _ft._c(charges)
    if sq.ndim != 1 or sq.size != n:
        raise ValueError(f"charges must have shape ({n},), got {sq.shape!r}")
    if n == 0:
        return np.empty(0, np.float64)
    if target_indices is None:
        tx, ty, tz = sx, sy, sz
    else:
        t_idx = _ft._validate_target_indices(target_indices, n)
        tx, ty, tz = (_ft._c(c[t_idx]) for c in (sx, sy, sz))
    return _run_direct_eval_loopty(
        sx, sy, sz, sq, tx, ty, tz,
        is_yukawa=(knl == "yukawa"), kappa=kap, scale=scale,
    )
