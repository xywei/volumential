# SPDX-License-Identifier: MIT
"""Loopty native-C near-field, P2M/L2P, B3 gather/scatter, and direct-sum ops."""

from __future__ import annotations

import itertools
import math
import os
import threading
from typing import Any

import numpy as np

from volumential.fmm.fast_native_fmm import _types as _ft


def _pack_points_into_tiles(
    x: np.ndarray, y: np.ndarray, z: np.ndarray, q: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pack 1D coordinate arrays (and optional charges) into fixed-width tiles."""
    from volumential.fmm._fast_native_kernels import P2P_TILE_WIDTH

    n, bw = int(x.size), P2P_TILE_WIDTH
    nt = (n + bw - 1) // bw
    coords = np.zeros((3, nt, bw), dtype=np.float64)
    if n > 0:
        # Pad empty SIMD lanes with an in-domain point so Yukawa Horner-squaring
        # never sees a spurious (0, 0, 0) origin distance under translation.
        for d, arr in enumerate((x, y, z)):
            coords[d].fill(float(arr[0]))
            coords[d].ravel()[:n] = arr
    if q is None:
        return coords, None
    qt = np.zeros((nt, bw), dtype=np.float64)
    qt.ravel()[:n] = q
    return coords, qt


def _run_direct_eval_loopty(
    sx: np.ndarray, sy: np.ndarray, sz: np.ndarray, sq: np.ndarray,
    tx: np.ndarray, ty: np.ndarray, tz: np.ndarray, *,
    is_yukawa: bool, kappa: float, scale: float,
) -> np.ndarray:
    """Evaluate exact 3D Laplace/Yukawa direct sum via tiled Loopty kernel."""
    from volumential.fmm import _fast_native_kernels as _fnk

    if tx.size == 0:
        return np.empty(0, dtype=np.float64)
    if sx.size == 0:
        return np.zeros(int(tx.size), dtype=np.float64)
    s_coords, sq_t = _pack_points_into_tiles(sx, sy, sz, sq)
    t_coords, _ = _pack_points_into_tiles(tx, ty, tz)
    out_t = np.empty((int(t_coords.shape[1]), _fnk.P2P_TILE_WIDTH), dtype=np.float64)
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
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray,
]:
    """Bin particles into uniform grid cells and gather SoA arrays via Loopty."""
    from volumential.fmm._fast_native_kernels import native_c_fast_native_kernel

    n, coords_in = int(x_in.size), _ft._c(np.vstack((x_in, y_in, z_in)))
    cell_of_pt = np.empty(n, dtype=np.int32)
    native_c_fast_native_kernel("grid_bin", "<f8", ndim=3)(
        coords=coords_in, origin=np.array([ox, oy, oz], dtype=np.float64),
        inv_h=float(inv_h), nb=np.int32(nb), nb_m1_f=float(nb - 1),
        cell_of_pt=cell_of_pt,
    )
    cell_starts = _ft._csr_offsets(np.bincount(cell_of_pt, minlength=nb**3))
    perm = _ft._c(np.argsort(cell_of_pt, kind="stable"), np.int32)
    inv_perm = np.empty(n, dtype=np.int32)
    inv_perm[perm] = np.arange(n, dtype=np.int32)
    coords_out = np.empty((3, n), dtype=np.float64)
    native_c_fast_native_kernel("gather_coords", "<f8")(
        coords_in=coords_in, perm=perm, coords_out=coords_out
    )
    xs, ys, zs = (_ft._c(coords_out[d]) for d in range(3))
    return cell_of_pt, cell_starts, perm, inv_perm, xs, ys, zs


def _build_leaf_p2p_tiles(
    n_points: int, n_leaves: int, nb: int, leaf_starts: np.ndarray,
    cell_to_leaf: np.ndarray, leaf_ix: np.ndarray, leaf_iy: np.ndarray,
    leaf_iz: np.ndarray, x_soa: np.ndarray, y_soa: np.ndarray, z_soa: np.ndarray,
) -> tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    tuple[tuple[np.ndarray, np.ndarray], ...], np.ndarray, np.ndarray,
]:
    """Pack leaves into P2P tiles, self-CSR, and bijective Newton pair batches."""
    from volumential.fmm._fast_native_kernels import P2P_TILE_WIDTH

    bw = P2P_TILE_WIDTH
    tpl = (np.diff(leaf_starts) + bw - 1) // bw
    bts = _ft._csr_offsets(tpl)
    nt = int(bts[-1])
    tile_coords = np.zeros((3, nt, bw), dtype=np.float64)
    flat_c, soa = tile_coords.reshape(3, -1), (x_soa, y_soa, z_soa)
    slot_idx = np.empty(n_points, dtype=np.int64)
    for a in range(n_leaves):
        s, e = int(leaf_starts[a]), int(leaf_starts[a + 1])
        b0, b1, cnt = int(bts[a]) * bw, int(bts[a + 1]) * bw, e - s
        slot_idx[s:e] = np.arange(b0, b0 + cnt, dtype=np.int64)
        for d in range(3):
            flat_c[d, b0 : b0 + cnt] = soa[d][s:e]
            if b0 + cnt < b1:  # Pad trailing lanes with in-box point for Yukawa.
                flat_c[d, b0 + cnt : b1] = soa[d][s]
    tile_coords.setflags(write=False)

    max_k = int(tpl.max()) if n_leaves > 0 else 0
    raw: list[tuple[np.ndarray, np.ndarray]] = [
        (_ft._ro(bts[:-1][tpl > kb] + ka), _ft._ro(bts[:-1][tpl > kb] + kb))
        for ka in range(max_k) for kb in range(ka + 1, max_k) if np.any(tpl > kb)
    ]
    for dx, dy, dz in itertools.product((0, 1), (-1, 0, 1), (-1, 0, 1)):
        if (dx, dy, dz) <= (0, 0, 0):
            continue
        jx, jy, jz = leaf_ix + dx, leaf_iy + dy, leaf_iz + dz
        ia = np.flatnonzero(
            (jx >= 0) & (jx < nb) & (jy >= 0) & (jy < nb) & (jz >= 0) & (jz < nb)
        )
        if not ia.size:
            continue
        ib = cell_to_leaf[(jx[ia] * nb + jy[ia]) * nb + jz[ia]]
        va, vb = ia[ib >= 0], ib[ib >= 0]
        if not va.size:
            continue
        kc_a, kc_b = tpl[va], tpl[vb]
        for ka, kb in itertools.product(
            range(int(kc_a.max())), range(int(kc_b.max()))
        ):
            m = (kc_a > ka) & (kc_b > kb)
            if np.any(m):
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
            ua, ub = np.zeros(nt, dtype=np.bool_), np.zeros(nt, dtype=np.bool_)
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
    return (tile_coords, slot_idx, _ft._ro(np.arange(nt + 1), np.int64),
            _ft._ro(sids), batches, _ft._ro(f_starts, np.int64),
            _ft._ro(tb_all[ord_f]))


def _run_p2p_list1_loopty(
    tile_coords: np.ndarray, slot_idx: np.ndarray, self_starts: np.ndarray,
    self_nbrs: np.ndarray, pair_batches: tuple[tuple[np.ndarray, np.ndarray], ...],
    full_starts: np.ndarray, full_nbrs: np.ndarray, q_soa: np.ndarray, *,
    kernel: _ft.FastKernelKind, kappa: float, n_sq: int, scale: float,
    ws_owner: Any = None,
) -> np.ndarray:
    """Evaluate List-1 P2P via Newton's-3rd-law or single-launch Loopty kernels."""
    from loopty import Rows

    from volumential.fmm import _fast_native_kernels as _fnk

    nt = int(tile_coords.shape[1])
    if nt == 0:
        return np.zeros(int(q_soa.size), dtype=np.float64)
    omp_env = os.environ.get("OMP_NUM_THREADS", "").strip()
    omp_t = int(omp_env) if omp_env.isdigit() else 0
    use_newton = len(pair_batches) <= 16 or (0 < omp_t <= 4)
    ws_local = getattr(ws_owner, "_p2p_ws_local", None) if ws_owner else None
    if ws_owner is not None and ws_local is None:
        ws_local = threading.local()
        ws_owner._p2p_ws_local = ws_local

    if kernel == "laplace":
        p2p_k, newt_k, neg_ks, eff_nsq = "p2p_laplace", "p2p_newton_laplace", 0.0, 6
    elif n_sq > 0:
        p2p_k, newt_k = "p2p_yukawa_ss", "p2p_newton_yukawa_ss"
        neg_ks, eff_nsq = float(-kappa / float(1 << n_sq)), int(n_sq)
    else:
        p2p_k, newt_k = "p2p_yukawa_exact", "p2p_newton_yukawa_exact"
        neg_ks, eff_nsq = float(-kappa), 6

    attr = "plan_newton" if use_newton else "plan_single"
    plan = getattr(ws_local, attr, None) if ws_local is not None else None
    if plan is None:
        bw, f64 = _fnk.P2P_TILE_WIDTH, np.float64
        q_t, u_a = np.zeros((nt, bw), dtype=f64), np.empty((nt, bw), dtype=f64)
        par = (omp_t != 1) if use_newton else True
        nbr = Rows(
            self_nbrs if use_newton else full_nbrs,
            offsets=self_starts if use_newton else full_starts,
        )
        b_main = _fnk.native_c_fast_native_kernel(
            p2p_k, "<f8", ndim=3, n_sq=eff_nsq, parallel=par
        ).bind(
            coords=tile_coords, q=q_t, nbr_tile=nbr, neg_kappa_scaled=neg_ks,
            scale=1.0 if use_newton else float(scale), u=u_a,
        )
        if not use_newton:
            plan = (q_t, u_a, None, b_main, ())
        else:
            u_b = np.empty((nt, bw), dtype=f64)
            k_par = _fnk.native_c_fast_native_kernel(
                newt_k, "<f8", ndim=3, n_sq=eff_nsq, parallel=par
            )
            k_seq = _fnk.native_c_fast_native_kernel(
                newt_k, "<f8", ndim=3, n_sq=eff_nsq, parallel=False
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
    """Run 3D Schmidt solid-harmonic P2M or L2P via Loopty Native-C."""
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


def _run_b3_gather_loopty(
    nb: int, sx0: int, sx1: int, sy0: int, sy1: int, sz0: int, sz1: int,
    src_act_2d: np.ndarray, perm_gather: np.ndarray,
    refl_signs: np.ndarray | None, x_buf: np.ndarray,
) -> None:
    """Run 3D B_3 source gather via dimension-generic Loopty kernel."""
    from volumential.fmm import _fast_native_kernels as _fnk

    kw: dict[str, Any] = {
        "src_act": src_act_2d, "perm_gather": perm_gather, "x_buf": x_buf,
        "box_ids": _fnk.slice_box_ids_3d(nb, sx0, sx1, sy0, sy1, sz0, sz1),
    }
    name = "b3_gather_signed" if refl_signs is not None else "b3_gather"
    if refl_signs is not None:
        kw["refl_signs"] = refl_signs
    _fnk.native_c_fast_native_kernel(name, "<f8")(**kw)


def _run_b3_scatter_add_loopty(
    nb: int, tx0: int, tx1: int, ty0: int, ty1: int, tz0: int, tz1: int,
    y_buf: np.ndarray, col_perm: np.ndarray | None,
    col_signs: np.ndarray | None, u_grid_2d: np.ndarray,
) -> None:
    """Run race-free Distinct target scatter-add via Loopty kernel."""
    from volumential.fmm import _fast_native_kernels as _fnk

    kw: dict[str, Any] = {
        "y_buf": y_buf, "u_grid": u_grid_2d,
        "box_ids": _fnk.slice_box_ids_3d(nb, tx0, tx1, ty0, ty1, tz0, tz1),
    }
    name = "b3_scatter_add"
    if col_perm is not None:
        kw["col_perm"], name = col_perm, "b3_scatter_add_perm"
    elif col_signs is not None:
        kw["col_signs"], name = col_signs, "b3_scatter_add_signed"
    _fnk.native_c_fast_native_kernel(name, "<f8")(**kw)


def _run_octant_decode_loopty(
    oct_all: np.ndarray, oct_node_idx: np.ndarray,
    oct_par_signs: np.ndarray, out: np.ndarray,
) -> None:
    """Run fused 2^d-parity octant butterfly decode via Loopty kernel."""
    from volumential.fmm._fast_native_kernels import native_c_fast_native_kernel

    native_c_fast_native_kernel("octant_decode", "<f8")(
        oct_all=oct_all, oct_node_idx=oct_node_idx,
        oct_par_signs=oct_par_signs, out=out,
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
        return np.empty(0, dtype=np.float64)
    if target_indices is None:
        tx, ty, tz = sx, sy, sz
    else:
        t_idx = _ft._c(target_indices, np.int64)
        if t_idx.ndim != 1:
            raise ValueError(f"target_indices must be 1D, got {t_idx.shape!r}")
        if t_idx.size and (int(t_idx.min()) < 0 or int(t_idx.max()) >= n):
            raise IndexError("target_indices out of range [0, N)")
        tx, ty, tz = (_ft._c(c[t_idx]) for c in (sx, sy, sz))
    return _run_direct_eval_loopty(
        sx, sy, sz, sq, tx, ty, tz,
        is_yukawa=(knl == "yukawa"), kappa=kap, scale=scale,
    )
