# SPDX-License-Identifier: MIT
"""Loopty native-C near-field, P2M/L2P, B3 gather/scatter, and direct-sum ops."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from volumential.fmm.fast_native_fmm._types import (
    FastKernelKind,
    KernelNormalization,
    PointsLayout,
    _normalize_points_3d,
    _validate_kernel_args,
)


# ---------------------------------------------------------------------------
# 1. Loopty Native-C Near-Field, P2M/L2P, and B_3 Utility Dispatchers
# ---------------------------------------------------------------------------


def _pack_points_into_tiles(
    x: np.ndarray,
    y: np.ndarray,
    z: np.ndarray,
    q: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Pack 1D coordinate arrays (and optional charges) into fixed-width tiles."""
    from volumential.fmm._fast_native_kernels import P2P_TILE_WIDTH

    n = int(x.size)
    bw = P2P_TILE_WIDTH
    nt = (n + bw - 1) // bw
    coords = np.zeros((3, nt, bw), dtype=np.float64)
    if n > 0:
        # Pad empty SIMD lanes with an in-domain point so Yukawa Horner-squaring
        # never evaluates exp(-kappa * r) at a spurious (0, 0, 0) origin distance
        # (which overflows to inf and produces 0 * inf = NaN under translation).
        coords[0].fill(float(x[0]))
        coords[1].fill(float(y[0]))
        coords[2].fill(float(z[0]))
        coords[0].ravel()[:n] = x
        coords[1].ravel()[:n] = y
        coords[2].ravel()[:n] = z
    if q is None:
        return coords, None
    qt = np.zeros((nt, bw), dtype=np.float64)
    qt.ravel()[:n] = q
    return coords, qt


def _run_direct_eval_loopty(
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    sq: np.ndarray,
    tx: np.ndarray,
    ty: np.ndarray,
    tz: np.ndarray,
    *,
    is_yukawa: bool,
    kappa: float,
    scale: float,
) -> np.ndarray:
    """Evaluate exact 3D Laplace/Yukawa direct sum via tiled Loopty kernel."""
    from volumential.fmm._fast_native_kernels import (
        P2P_TILE_WIDTH,
        native_c_fast_native_kernel,
        select_yukawa_squaring_steps,
    )

    n_src = int(sx.size)
    n_tgt = int(tx.size)
    if n_tgt == 0:
        return np.empty(0, dtype=np.float64)
    if n_src == 0:
        return np.zeros(n_tgt, dtype=np.float64)

    s_coords, sq_t = _pack_points_into_tiles(sx, sy, sz, sq)
    assert sq_t is not None
    t_coords, _ = _pack_points_into_tiles(tx, ty, tz)
    n_tt = int(t_coords.shape[1])
    out_t = np.empty((n_tt, P2P_TILE_WIDTH), dtype=np.float64)

    if is_yukawa:
        dx_s = max(float(sx.max()), float(tx.max())) - min(
            float(sx.min()), float(tx.min())
        )
        dy_s = max(float(sy.max()), float(ty.max())) - min(
            float(sy.min()), float(ty.min())
        )
        dz_s = max(float(sz.max()), float(tz.max())) - min(
            float(sz.min()), float(tz.min())
        )
        max_r = math.sqrt(dx_s * dx_s + dy_s * dy_s + dz_s * dz_s)
        n_sq = select_yukawa_squaring_steps(kappa * max_r)
        neg_k_scaled = -kappa / float(1 << n_sq) if n_sq > 0 else -kappa
    else:
        n_sq = 0
        neg_k_scaled = 0.0

    knl = native_c_fast_native_kernel(
        "direct_eval", "<f8", ndim=3, is_yukawa=is_yukawa, n_sq=n_sq
    )
    knl(
        s_coords=s_coords,
        sq=sq_t,
        t_coords=t_coords,
        neg_kappa_scaled=float(neg_k_scaled),
        scale=float(scale),
        out=out_t,
    )
    return np.ascontiguousarray(out_t.ravel()[:n_tgt], dtype=np.float64)


def _run_octree_bin_and_reorder_loopty(
    x_in: np.ndarray,
    y_in: np.ndarray,
    z_in: np.ndarray,
    ox: float,
    oy: float,
    oz: float,
    inv_h: float,
    nb: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Bin particles into uniform grid cells and gather SoA arrays via Loopty."""
    from volumential.fmm._fast_native_kernels import native_c_fast_native_kernel

    n = int(x_in.size)
    n_cells = nb * nb * nb
    coords_in = np.ascontiguousarray(np.vstack((x_in, y_in, z_in)), dtype=np.float64)
    origin = np.array([ox, oy, oz], dtype=np.float64)
    cell_of_pt = np.empty(n, dtype=np.int32)

    knl_bin = native_c_fast_native_kernel("grid_bin", "<f8", ndim=3)
    knl_bin(
        coords=coords_in,
        origin=origin,
        inv_h=float(inv_h),
        nb=np.int32(nb),
        nb_m1_f=float(nb - 1),
        cell_of_pt=cell_of_pt,
    )

    counts = np.bincount(cell_of_pt, minlength=n_cells).astype(np.int32, copy=False)
    cell_starts = np.empty(n_cells + 1, dtype=np.int32)
    cell_starts[0] = 0
    np.cumsum(counts, dtype=np.int32, out=cell_starts[1:])

    perm = np.ascontiguousarray(
        np.argsort(cell_of_pt, kind="stable"), dtype=np.int32
    )
    inv_perm = np.empty(n, dtype=np.int32)
    inv_perm[perm] = np.arange(n, dtype=np.int32)

    coords_out = np.empty((3, n), dtype=np.float64)
    knl_gather = native_c_fast_native_kernel("gather_coords", "<f8")
    knl_gather(coords_in=coords_in, perm=perm, coords_out=coords_out)
    x_soa = np.ascontiguousarray(coords_out[0], dtype=np.float64)
    y_soa = np.ascontiguousarray(coords_out[1], dtype=np.float64)
    z_soa = np.ascontiguousarray(coords_out[2], dtype=np.float64)
    return cell_of_pt, cell_starts, perm, inv_perm, x_soa, y_soa, z_soa


def _build_leaf_p2p_tiles(
    n_points: int,
    n_leaves: int,
    nb: int,
    leaf_starts: np.ndarray,
    cell_to_leaf: np.ndarray,
    leaf_ix: np.ndarray,
    leaf_iy: np.ndarray,
    leaf_iz: np.ndarray,
    x_soa: np.ndarray,
    y_soa: np.ndarray,
    z_soa: np.ndarray,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    tuple[tuple[np.ndarray, np.ndarray], ...],
    np.ndarray,
    np.ndarray,
]:
    """Pack leaves into P2P tiles, self-CSR, and bijective Newton pair batches."""
    from volumential.fmm._fast_native_kernels import P2P_TILE_WIDTH

    bw = P2P_TILE_WIDTH
    counts = np.diff(leaf_starts)
    tiles_per_leaf = (counts + bw - 1) // bw
    box_tile_start = np.empty(n_leaves + 1, dtype=np.int32)
    box_tile_start[0] = 0
    np.cumsum(tiles_per_leaf, dtype=np.int32, out=box_tile_start[1:])
    nt = int(box_tile_start[-1])

    tile_coords = np.zeros((3, nt, bw), dtype=np.float64)
    slot_idx = np.empty(n_points, dtype=np.int64)
    for a in range(n_leaves):
        s = int(leaf_starts[a])
        e = int(leaf_starts[a + 1])
        t0 = int(box_tile_start[a])
        cnt = e - s
        base_slot = t0 * bw
        end_slot = int(box_tile_start[a + 1]) * bw
        slot_idx[s:e] = np.arange(base_slot, base_slot + cnt, dtype=np.int64)
        tile_coords[0].ravel()[base_slot : base_slot + cnt] = x_soa[s:e]
        tile_coords[1].ravel()[base_slot : base_slot + cnt] = y_soa[s:e]
        tile_coords[2].ravel()[base_slot : base_slot + cnt] = z_soa[s:e]
        if base_slot + cnt < end_slot:
            # Pad empty trailing tile lanes with an in-box point so List-1
            # Yukawa Horner-squaring stays strictly within max_list1_kr.
            tile_coords[0].ravel()[base_slot + cnt : end_slot] = x_soa[s]
            tile_coords[1].ravel()[base_slot + cnt : end_slot] = y_soa[s]
            tile_coords[2].ravel()[base_slot + cnt : end_slot] = z_soa[s]
    tile_coords.setflags(write=False)

    self_starts = np.arange(nt + 1, dtype=np.int64)
    self_nbrs = np.arange(nt, dtype=np.int32)
    self_starts.setflags(write=False)
    self_nbrs.setflags(write=False)

    max_k = int(tiles_per_leaf.max()) if n_leaves > 0 else 0
    pair_batches_list: list[tuple[np.ndarray, np.ndarray]] = []

    # 1. Same-box distinct off-diagonal tile pairs (ka < kb)
    for ka in range(max_k):
        for kb in range(ka + 1, max_k):
            mask = tiles_per_leaf > kb
            if np.any(mask):
                ta = np.ascontiguousarray(
                    box_tile_start[:-1][mask] + ka, dtype=np.int32
                )
                tb = np.ascontiguousarray(
                    box_tile_start[:-1][mask] + kb, dtype=np.int32
                )
                ta.setflags(write=False)
                tb.setflags(write=False)
                pair_batches_list.append((ta, tb))

    # 2. 13 lexicographically positive neighbor directions (bijective shifts)
    pos_dirs = (
        (0, 0, 1),
        (0, 1, -1),
        (0, 1, 0),
        (0, 1, 1),
        (1, -1, -1),
        (1, -1, 0),
        (1, -1, 1),
        (1, 0, -1),
        (1, 0, 0),
        (1, 0, 1),
        (1, 1, -1),
        (1, 1, 0),
        (1, 1, 1),
    )
    for dx, dy, dz in pos_dirs:
        jx = leaf_ix + dx
        jy = leaf_iy + dy
        jz = leaf_iz + dz
        in_b = (
            (jx >= 0)
            & (jx < nb)
            & (jy >= 0)
            & (jy < nb)
            & (jz >= 0)
            & (jz < nb)
        )
        if not np.any(in_b):
            continue
        idx_a = np.nonzero(in_b)[0]
        flat_b = (jx[idx_a] * nb + jy[idx_a]) * nb + jz[idx_a]
        idx_b = cell_to_leaf[flat_b]
        valid = idx_b >= 0
        if not np.any(valid):
            continue
        va = idx_a[valid]
        vb = idx_b[valid]
        ka_cnt = tiles_per_leaf[va]
        kb_cnt = tiles_per_leaf[vb]
        ka_lim = int(ka_cnt.max())
        kb_lim = int(kb_cnt.max())
        for ka in range(ka_lim):
            ma = ka_cnt > ka
            for kb in range(kb_lim):
                m = ma & (kb_cnt > kb)
                if np.any(m):
                    ta = np.ascontiguousarray(
                        box_tile_start[va[m]] + ka, dtype=np.int32
                    )
                    tb = np.ascontiguousarray(
                        box_tile_start[vb[m]] + kb, dtype=np.int32
                    )
                    ta.setflags(write=False)
                    tb.setflags(write=False)
                    pair_batches_list.append((ta, tb))

    # Greedily merge smaller compatible batches so every batch has large
    # distinct ta_ids and tb_ids (cuts 200--650 tiny OpenMP launches -> ~40--75).
    pair_batches_list.sort(key=lambda pair: -int(pair[0].size))
    merged_batches: list[
        tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]
    ] = []
    for ta, tb in pair_batches_list:
        placed = False
        for m_ta, m_tb, used_a, used_b in merged_batches:
            if not np.any(used_a[ta]) and not np.any(used_b[tb]):
                m_ta.append(ta)
                m_tb.append(tb)
                used_a[ta] = True
                used_b[tb] = True
                placed = True
                break
        if not placed:
            ua = np.zeros(nt, dtype=np.bool_)
            ub = np.zeros(nt, dtype=np.bool_)
            ua[ta] = True
            ub[tb] = True
            merged_batches.append(([ta], [tb], ua, ub))

    final_batches: list[tuple[np.ndarray, np.ndarray]] = []
    for m_ta, m_tb, _, _ in merged_batches:
        ta_c = (
            m_ta[0]
            if len(m_ta) == 1
            else np.ascontiguousarray(np.concatenate(m_ta), dtype=np.int32)
        )
        tb_c = (
            m_tb[0]
            if len(m_tb) == 1
            else np.ascontiguousarray(np.concatenate(m_tb), dtype=np.int32)
        )
        ta_c.setflags(write=False)
        tb_c.setflags(write=False)
        final_batches.append((ta_c, tb_c))

    # Also build full single-launch colleague CSR for high-thread-count OpenMP
    # (1 barrier instead of len(final_batches) barriers).
    nbr_adj: list[list[int]] = [[t] for t in range(nt)]
    for ta_c, tb_c in final_batches:
        for a_t, b_t in zip(ta_c.tolist(), tb_c.tolist(), strict=True):
            nbr_adj[a_t].append(b_t)
            nbr_adj[b_t].append(a_t)
    full_starts = np.empty(nt + 1, dtype=np.int64)
    full_starts[0] = 0
    full_flat: list[int] = []
    for idx_t, lst in enumerate(nbr_adj):
        full_flat.extend(lst)
        full_starts[idx_t + 1] = len(full_flat)
    full_nbrs = np.asarray(full_flat, dtype=np.int32)
    full_starts.setflags(write=False)
    full_nbrs.setflags(write=False)

    return (
        tile_coords,
        slot_idx,
        self_starts,
        self_nbrs,
        tuple(final_batches),
        full_starts,
        full_nbrs,
    )


def _run_p2p_list1_loopty(
    tile_coords: np.ndarray,
    slot_idx: np.ndarray,
    self_starts: np.ndarray,
    self_nbrs: np.ndarray,
    pair_batches: tuple[tuple[np.ndarray, np.ndarray], ...],
    full_starts: np.ndarray,
    full_nbrs: np.ndarray,
    q_soa: np.ndarray,
    *,
    kernel: FastKernelKind,
    kappa: float,
    n_sq: int,
    scale: float,
    ws_owner: Any = None,
) -> np.ndarray:
    """Evaluate List-1 P2P via Newton's-3rd-law or single-launch Loopty kernels."""
    import os
    import threading

    from loopty import Rows

    from volumential.fmm._fast_native_kernels import (
        P2P_TILE_WIDTH,
        native_c_fast_native_kernel,
    )

    nt = int(tile_coords.shape[1])
    if nt == 0:
        return np.zeros(int(q_soa.size), dtype=np.float64)

    omp_env = os.environ.get("OMP_NUM_THREADS", "").strip()
    try:
        omp_threads = int(omp_env) if omp_env else 0
    except ValueError:
        omp_threads = 0
    # Newton's 3rd law cuts FLOPs 2x when single-threaded or <= 4 threads /
    # few batches; single-launch CSR avoids OpenMP barrier storms at 8+ threads.
    use_newton = (
        len(pair_batches) <= 16 or (0 < omp_threads <= 4)
    )

    ws_local = (
        getattr(ws_owner, "_p2p_ws_local", None)
        if ws_owner is not None
        else None
    )
    if ws_owner is not None and ws_local is None:
        ws_local = threading.local()
        ws_owner._p2p_ws_local = ws_local

    plan_attr = "plan_newton" if use_newton else "plan_single"
    plan = getattr(ws_local, plan_attr, None) if ws_local is not None else None
    if not use_newton:
        if plan is None:
            q_t = np.zeros((nt, P2P_TILE_WIDTH), dtype=np.float64)
            u_t = np.empty((nt, P2P_TILE_WIDTH), dtype=np.float64)
            full_rows = Rows(full_nbrs, offsets=full_starts)
            if kernel == "laplace":
                k_all = native_c_fast_native_kernel(
                    "p2p_laplace", "<f8", ndim=3, parallel=True
                )
                b_all = k_all.bind(
                    coords=tile_coords,
                    q=q_t,
                    nbr_tile=full_rows,
                    scale=float(scale),
                    u=u_t,
                )
            elif n_sq > 0:
                neg_ks = float(-kappa / float(1 << n_sq))
                k_all = native_c_fast_native_kernel(
                    "p2p_yukawa_ss", "<f8", ndim=3, n_sq=n_sq, parallel=True
                )
                b_all = k_all.bind(
                    coords=tile_coords,
                    q=q_t,
                    nbr_tile=full_rows,
                    neg_kappa_scaled=neg_ks,
                    scale=float(scale),
                    u=u_t,
                )
            else:
                k_all = native_c_fast_native_kernel(
                    "p2p_yukawa_exact", "<f8", ndim=3, parallel=True
                )
                b_all = k_all.bind(
                    coords=tile_coords,
                    q=q_t,
                    nbr_tile=full_rows,
                    neg_kappa=float(-kappa),
                    scale=float(scale),
                    u=u_t,
                )
            plan = (q_t, u_t, b_all)
            if ws_local is not None:
                setattr(ws_local, plan_attr, plan)
        q_t, u_t, b_all = plan
        q_t.fill(0.0)
        q_t.ravel()[slot_idx] = q_soa
        b_all()
        return np.ascontiguousarray(u_t.ravel()[slot_idx], dtype=np.float64)

    if plan is None:
        q_t = np.zeros((nt, P2P_TILE_WIDTH), dtype=np.float64)
        u_a = np.empty((nt, P2P_TILE_WIDTH), dtype=np.float64)
        u_b = np.empty((nt, P2P_TILE_WIDTH), dtype=np.float64)
        self_rows = Rows(self_nbrs, offsets=self_starts)
        par_newton = omp_threads != 1

        if kernel == "laplace":
            k_self = native_c_fast_native_kernel(
                "p2p_laplace", "<f8", ndim=3, parallel=par_newton
            )
            b_self = k_self.bind(
                coords=tile_coords,
                q=q_t,
                nbr_tile=self_rows,
                scale=1.0,
                u=u_a,
            )
            k_pair_par = native_c_fast_native_kernel(
                "p2p_newton_laplace", "<f8", ndim=3, parallel=par_newton
            )
            k_pair_serial = native_c_fast_native_kernel(
                "p2p_newton_laplace", "<f8", ndim=3, parallel=False
            )
            b_pairs = tuple(
                (k_pair_par if int(ta.size) >= 64 else k_pair_serial).bind(
                    coords=tile_coords,
                    q=q_t,
                    ta_ids=ta,
                    tb_ids=tb,
                    u_a=u_a,
                    u_b=u_b,
                )
                for ta, tb in pair_batches
            )
        elif n_sq > 0:
            neg_ks = float(-kappa / float(1 << n_sq))
            k_self = native_c_fast_native_kernel(
                "p2p_yukawa_ss", "<f8", ndim=3, n_sq=n_sq, parallel=par_newton
            )
            b_self = k_self.bind(
                coords=tile_coords,
                q=q_t,
                nbr_tile=self_rows,
                neg_kappa_scaled=neg_ks,
                scale=1.0,
                u=u_a,
            )
            k_pair_par = native_c_fast_native_kernel(
                "p2p_newton_yukawa_ss",
                "<f8",
                ndim=3,
                n_sq=n_sq,
                parallel=par_newton,
            )
            k_pair_serial = native_c_fast_native_kernel(
                "p2p_newton_yukawa_ss", "<f8", ndim=3, n_sq=n_sq, parallel=False
            )
            b_pairs = tuple(
                (k_pair_par if int(ta.size) >= 64 else k_pair_serial).bind(
                    coords=tile_coords,
                    q=q_t,
                    ta_ids=ta,
                    tb_ids=tb,
                    neg_kappa_scaled=neg_ks,
                    u_a=u_a,
                    u_b=u_b,
                )
                for ta, tb in pair_batches
            )
        else:
            k_self = native_c_fast_native_kernel(
                "p2p_yukawa_exact", "<f8", ndim=3, parallel=par_newton
            )
            b_self = k_self.bind(
                coords=tile_coords,
                q=q_t,
                nbr_tile=self_rows,
                neg_kappa=float(-kappa),
                scale=1.0,
                u=u_a,
            )
            k_pair_par = native_c_fast_native_kernel(
                "p2p_newton_yukawa_exact", "<f8", ndim=3, parallel=par_newton
            )
            k_pair_serial = native_c_fast_native_kernel(
                "p2p_newton_yukawa_exact", "<f8", ndim=3, parallel=False
            )
            b_pairs = tuple(
                (k_pair_par if int(ta.size) >= 64 else k_pair_serial).bind(
                    coords=tile_coords,
                    q=q_t,
                    ta_ids=ta,
                    tb_ids=tb,
                    neg_kappa=float(-kappa),
                    u_a=u_a,
                    u_b=u_b,
                )
                for ta, tb in pair_batches
            )
        plan = (q_t, u_a, u_b, b_self, b_pairs)
        if ws_local is not None:
            setattr(ws_local, plan_attr, plan)

    q_t, u_a, u_b, b_self, b_pairs = plan
    q_t.fill(0.0)
    q_t.ravel()[slot_idx] = q_soa
    u_b.fill(0.0)
    b_self()
    for b_fn in b_pairs:
        b_fn()
    u_a += u_b
    if scale != 1.0:
        u_a *= scale
    return np.ascontiguousarray(u_a.ravel()[slot_idx], dtype=np.float64)


def _run_p2m_schmidt_loopty(
    *,
    is_yukawa: bool,
    inv_b: float,
    kappa: float,
    leaf_starts: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    x_soa: np.ndarray,
    y_soa: np.ndarray,
    z_soa: np.ndarray,
    q_soa: np.ndarray,
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    sec_shift: np.ndarray,
    miller_c: np.ndarray,
    sh_cos_idx: np.ndarray,
    sh_sin_idx: np.ndarray,
    mp_out: np.ndarray,
) -> None:
    """Run 3D Schmidt solid-harmonic P2M via Loopty Native-C."""
    from loopty import Rows

    from volumential.fmm._fast_native_kernels import native_c_fast_native_kernel

    x_r = Rows(x_soa, offsets=leaf_starts)
    y_r = Rows(y_soa, offsets=leaf_starts)
    z_r = Rows(z_soa, offsets=leaf_starts)
    q_r = Rows(q_soa, offsets=leaf_starts)
    if is_yukawa:
        knl = native_c_fast_native_kernel("p2m_yukawa", "<f8")
        knl(
            cx=cx,
            cy=cy,
            cz=cz,
            x=x_r,
            y=y_r,
            z=z_r,
            q=q_r,
            a_mat=a_mat,
            b_mat=b_mat,
            sec_c=sec_shift,
            miller_c=miller_c,
            sh_cos_idx=sh_cos_idx,
            sh_sin_idx=sh_sin_idx,
            inv_b=float(inv_b),
            kappa=float(kappa),
            mp_out=mp_out,
        )
    else:
        knl = native_c_fast_native_kernel("p2m_laplace", "<f8")
        knl(
            cx=cx,
            cy=cy,
            cz=cz,
            x=x_r,
            y=y_r,
            z=z_r,
            q=q_r,
            a_mat=a_mat,
            b_mat=b_mat,
            sec_c=sec_shift,
            sh_cos_idx=sh_cos_idx,
            sh_sin_idx=sh_sin_idx,
            inv_b=float(inv_b),
            mp_out=mp_out,
        )


def _run_l2p_schmidt_loopty(
    *,
    is_yukawa: bool,
    inv_b: float,
    kappa: float,
    leaf_starts: np.ndarray,
    cx: np.ndarray,
    cy: np.ndarray,
    cz: np.ndarray,
    x_soa: np.ndarray,
    y_soa: np.ndarray,
    z_soa: np.ndarray,
    loc_in: np.ndarray,
    a_mat: np.ndarray,
    b_mat: np.ndarray,
    sec_shift: np.ndarray,
    miller_c: np.ndarray,
    sh_cos_idx: np.ndarray,
    sh_sin_idx: np.ndarray,
    u_out: np.ndarray,
) -> None:
    """Run 3D Schmidt solid-harmonic L2P via Loopty Native-C."""
    from loopty import Rows

    from volumential.fmm._fast_native_kernels import native_c_fast_native_kernel

    x_r = Rows(x_soa, offsets=leaf_starts)
    y_r = Rows(y_soa, offsets=leaf_starts)
    z_r = Rows(z_soa, offsets=leaf_starts)
    u_r = Rows(u_out, offsets=leaf_starts)
    if is_yukawa:
        knl = native_c_fast_native_kernel("l2p_yukawa", "<f8")
        knl(
            cx=cx,
            cy=cy,
            cz=cz,
            x=x_r,
            y=y_r,
            z=z_r,
            loc_in=loc_in,
            a_mat=a_mat,
            b_mat=b_mat,
            sec_c=sec_shift,
            miller_c=miller_c,
            sh_cos_idx=sh_cos_idx,
            sh_sin_idx=sh_sin_idx,
            inv_b=float(inv_b),
            kappa=float(kappa),
            u_out=u_r,
        )
    else:
        knl = native_c_fast_native_kernel("l2p_laplace", "<f8")
        knl(
            cx=cx,
            cy=cy,
            cz=cz,
            x=x_r,
            y=y_r,
            z=z_r,
            loc_in=loc_in,
            a_mat=a_mat,
            b_mat=b_mat,
            sec_c=sec_shift,
            sh_cos_idx=sh_cos_idx,
            sh_sin_idx=sh_sin_idx,
            inv_b=float(inv_b),
            u_out=u_r,
        )


def _run_b3_gather_loopty(
    nb: int,
    sx0: int,
    sx1: int,
    sy0: int,
    sy1: int,
    sz0: int,
    sz1: int,
    src_act_2d: np.ndarray,
    perm_gather: np.ndarray,
    refl_signs: np.ndarray | None,
    x_buf: np.ndarray,
) -> None:
    """Run 3D B_3 source gather via dimension-generic Loopty kernel."""
    from volumential.fmm._fast_native_kernels import (
        native_c_fast_native_kernel,
        slice_box_ids_3d,
    )

    box_ids = slice_box_ids_3d(nb, sx0, sx1, sy0, sy1, sz0, sz1)
    if refl_signs is not None:
        knl = native_c_fast_native_kernel("b3_gather_signed", "<f8")
        knl(
            src_act=src_act_2d,
            box_ids=box_ids,
            perm_gather=perm_gather,
            refl_signs=refl_signs,
            x_buf=x_buf,
        )
    else:
        knl = native_c_fast_native_kernel("b3_gather", "<f8")
        knl(
            src_act=src_act_2d,
            box_ids=box_ids,
            perm_gather=perm_gather,
            x_buf=x_buf,
        )


def _run_b3_scatter_add_loopty(
    nb: int,
    tx0: int,
    tx1: int,
    ty0: int,
    ty1: int,
    tz0: int,
    tz1: int,
    y_buf: np.ndarray,
    col_perm: np.ndarray | None,
    col_signs: np.ndarray | None,
    u_grid_2d: np.ndarray,
) -> None:
    """Run race-free Distinct target scatter-add via Loopty kernel."""
    from volumential.fmm._fast_native_kernels import (
        native_c_fast_native_kernel,
        slice_box_ids_3d,
    )

    box_ids = slice_box_ids_3d(nb, tx0, tx1, ty0, ty1, tz0, tz1)
    if col_perm is not None:
        knl = native_c_fast_native_kernel("b3_scatter_add_perm", "<f8")
        knl(
            y_buf=y_buf,
            box_ids=box_ids,
            col_perm=col_perm,
            u_grid=u_grid_2d,
        )
    elif col_signs is not None:
        knl = native_c_fast_native_kernel("b3_scatter_add_signed", "<f8")
        knl(
            y_buf=y_buf,
            box_ids=box_ids,
            col_signs=col_signs,
            u_grid=u_grid_2d,
        )
    else:
        knl = native_c_fast_native_kernel("b3_scatter_add", "<f8")
        knl(y_buf=y_buf, box_ids=box_ids, u_grid=u_grid_2d)


def _run_octant_decode_loopty(
    oct_all: np.ndarray,
    oct_node_idx: np.ndarray,
    oct_par_signs: np.ndarray,
    out: np.ndarray,
) -> None:
    """Run fused 2^d-parity octant butterfly decode via Loopty kernel."""
    from volumential.fmm._fast_native_kernels import native_c_fast_native_kernel

    knl = native_c_fast_native_kernel("octant_decode", "<f8")
    knl(
        oct_all=oct_all,
        oct_node_idx=oct_node_idx,
        oct_par_signs=oct_par_signs,
        out=out,
    )




def direct_sum_3d(
    sources: np.ndarray,
    charges: np.ndarray,
    *,
    kernel: FastKernelKind = "laplace",
    kappa: float = 0.0,
    normalization: KernelNormalization = "green",
    target_indices: np.ndarray | None = None,
    points_layout: PointsLayout = "auto",
) -> np.ndarray:
    """Evaluate exact :math:`O(N^2)` 3D Laplace or Yukawa point sums in C99/OpenMP.

    Parameters
    ----------
    sources:
        Point coordinates of shape ``(3, N)`` or ``(N, 3)``.
    charges:
        Scalar source strengths of shape ``(N,)``.
    kernel:
        ``"laplace"`` or ``"yukawa"``.
    kappa:
        Yukawa screening parameter (``0.0`` for Laplace, ``> 0`` for Yukawa).
    normalization:
        ``"green"`` for :math:`1/(4\\pi r)` / :math:`e^{-\\kappa r}/(4\\pi r)`,
        or ``"raw"`` for :math:`1/r` / :math:`e^{-\\kappa r}/r`.
    target_indices:
        Optional 1D integer index subset at which to evaluate the exact sum.
    points_layout:
        Explicit coordinate layout (``"auto"``, ``"3xN"``, or ``"Nx3"``). Use
        ``"3xN"`` or ``"Nx3"`` to disambiguate ``(3, 3)`` inputs.

    Returns
    -------
    numpy.ndarray
        Potentials of shape ``(N,)`` (or ``(len(target_indices),)``).
    """
    knl, kap, _, scale = _validate_kernel_args(kernel, kappa, normalization)
    sx, sy, sz, n = _normalize_points_3d(sources, points_layout=points_layout)
    sq = np.ascontiguousarray(charges, dtype=np.float64)
    if sq.ndim != 1 or sq.size != n:
        raise ValueError(f"charges must have shape ({n},), got {sq.shape!r}")
    if n == 0:
        return np.empty(0, dtype=np.float64)

    if target_indices is None:
        tx, ty, tz = sx, sy, sz
    else:
        t_idx = np.ascontiguousarray(target_indices, dtype=np.int64)
        if t_idx.ndim != 1:
            raise ValueError(f"target_indices must be 1D, got shape {t_idx.shape!r}")
        if t_idx.size > 0 and (int(t_idx.min()) < 0 or int(t_idx.max()) >= n):
            raise IndexError("target_indices out of range [0, N)")
        tx = np.ascontiguousarray(sx[t_idx], dtype=np.float64)
        ty = np.ascontiguousarray(sy[t_idx], dtype=np.float64)
        tz = np.ascontiguousarray(sz[t_idx], dtype=np.float64)

    return _run_direct_eval_loopty(
        sx,
        sy,
        sz,
        sq,
        tx,
        ty,
        tz,
        is_yukawa=(knl == "yukawa"),
        kappa=kap,
        scale=scale,
    )


