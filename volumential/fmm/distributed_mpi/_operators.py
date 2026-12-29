# SPDX-License-Identifier: MIT
"""Pure-NumPy orthonormal 3D backend and level translation adapter."""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.distributed_mpi._collars import ConeCSR
from volumential.fmm.distributed_mpi._comm import (
    DistributedEngineKind,
    DistributedKernelType,
)
from volumential.fmm.distributed_mpi._octree import _canonical_list2_cone_tables_3d


def _walsh_hadamard_8(dtype: np.dtype[Any]) -> np.ndarray:
    """Return ``(8, 8)`` 3D Walsh-Hadamard sign matrix ``(-1)^popcount(k&c)``."""
    out = np.empty((8, 8), dtype=dtype)
    for k in range(8):
        for c in range(8):
            out[k, c] = -1.0 if ((k & c).bit_count() & 1) else 1.0
    return out

def _eval_norm_legendre_1d(order: int, x_unit: np.ndarray) -> np.ndarray:
    """Evaluate orthonormal Legendre polynomials on ``[-1/2, 1/2]``.

    Returns ``V`` of shape ``(len(x_unit), order + 1)`` satisfying
    ``integral_{-1/2}^{1/2} V_m(x) V_n(x) dx = delta_{mn}``.
    """
    t = 2.0 * np.asarray(x_unit, dtype=np.float64)
    p = int(order)
    vals = np.empty((t.size, p + 1), dtype=np.float64)
    vals[:, 0] = 1.0
    if p >= 1:
        vals[:, 1] = t
    for n in range(1, p):
        vals[:, n + 1] = ((2 * n + 1) * t * vals[:, n] - n * vals[:, n - 1]) / (
            n + 1
        )
    norms = np.sqrt(2.0 * np.arange(p + 1, dtype=np.float64) + 1.0)
    return vals * norms[None, :]

def _legendre_diff2_1d(order: int) -> np.ndarray:
    """Return 1D second-derivative matrix in the orthonormal Legendre basis."""
    p = int(order)
    d1 = np.zeros((p + 1, p + 1), dtype=np.float64)
    for m in range(p + 1):
        for n in range(m + 1, p + 1, 2):
            d1[m, n] = 2.0 * math.sqrt((2 * m + 1) * (2 * n + 1))
    return d1 @ d1

@lru_cache(maxsize=64)
def _build_orthonormal_pde_basis_3d(
    order: int, sigma_b: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build exact ``(p+1)^2``-mode orthonormal 3D PDE-conforming Legendre basis.

    Enforces ``(Delta + sigma_b) u = 0`` independently in each of the 8
    :math:`B_3` parity sectors, returning ``(multi_indices, q_mat, parities,
    swaps)`` where ``q_mat`` has shape ``(n_full, n_modes)`` with
    ``q_mat.T @ q_mat == I``.
    """
    p = int(order)
    sig = float(f"{float(sigma_b):.12g}")
    full_idx: list[tuple[int, int, int]] = [
        (i, j, k)
        for deg in range(p + 1)
        for i in range(deg + 1)
        for j in range(deg - i + 1)
        for k in (deg - i - j,)
    ]
    n_full = len(full_idx)
    idx_map = {m: pos for pos, m in enumerate(full_idx)}
    d2 = _legendre_diff2_1d(p)

    # Assemble 3D PDE operator L = d_x^2 + d_y^2 + d_z^2 + sigma_b * I
    # mapping degree <= p polynomials into degree <= p - 2 polynomials.
    low_idx = [m for m in full_idx if sum(m) <= p - 2]
    n_low = len(low_idx)
    low_map = {m: pos for pos, m in enumerate(low_idx)}
    l_mat = np.zeros((n_low, n_full), dtype=np.float64)

    for col, (i, j, k) in enumerate(full_idx):
        if i + j + k <= p - 2 and sig != 0.0:
            l_mat[low_map[(i, j, k)], col] += sig
        for i2 in range(i):
            if d2[i2, i] != 0.0 and (i2, j, k) in low_map:
                l_mat[low_map[(i2, j, k)], col] += d2[i2, i]
        for j2 in range(j):
            if d2[j2, j] != 0.0 and (i, j2, k) in low_map:
                l_mat[low_map[(i, j2, k)], col] += d2[j2, j]
        for k2 in range(k):
            if d2[k2, k] != 0.0 and (i, j, k2) in low_map:
                l_mat[low_map[(i, j, k2)], col] += d2[k2, k]

    full_par = np.asarray(
        [(i & 1) | ((j & 1) << 1) | ((k & 1) << 2) for i, j, k in full_idx],
        dtype=np.int32,
    )
    low_par = np.asarray(
        [(i & 1) | ((j & 1) << 1) | ((k & 1) << 2) for i, j, k in low_idx],
        dtype=np.int32,
    )

    q_cols: list[np.ndarray] = []
    out_pars: list[int] = []
    for par in range(8):
        c_ids = np.flatnonzero(full_par == par)
        if c_ids.size == 0:
            continue
        r_ids = np.flatnonzero(low_par == par)
        if r_ids.size == 0:
            blk = np.zeros((n_full, c_ids.size), dtype=np.float64)
            blk[c_ids, np.arange(c_ids.size)] = 1.0
            q_cols.append(blk)
            out_pars.extend([par] * int(c_ids.size))
            continue
        l_blk = l_mat[np.ix_(r_ids, c_ids)]
        q_full, _ = np.linalg.qr(l_blk.T, mode="complete")
        n_null = int(c_ids.size) - int(r_ids.size)
        q_null = q_full[:, int(r_ids.size) :]
        assert q_null.shape[1] == n_null
        blk = np.zeros((n_full, n_null), dtype=np.float64)
        blk[c_ids, :] = q_null
        q_cols.append(blk)
        out_pars.extend([par] * n_null)

    q_mat = np.ascontiguousarray(np.hstack(q_cols), dtype=np.float64)
    parities = np.asarray(out_pars, dtype=np.int32)
    mi_arr = np.asarray(full_idx, dtype=np.int32)

    # Exact orthogonal axis swaps:
    # z -> y maps (x, y, z) -> (u, v, d) = (z, x, y), so P_i(u)P_j(v)P_k(d)
    #   = P_j(x)P_k(y)P_i(z) -> index (j, k, i).
    # z -> x maps (x, y, z) -> (u, v, d) = (y, z, x), so P_i(u)P_j(v)P_k(d)
    #   = P_k(x)P_i(y)P_j(z) -> index (k, i, j).
    perm_z2y = np.asarray([idx_map[(j, k, i)] for i, j, k in full_idx])
    perm_z2x = np.asarray([idx_map[(k, i, j)] for i, j, k in full_idx])
    w_z2y = np.ascontiguousarray(q_mat.T @ q_mat[perm_z2y, :], dtype=np.float64)
    w_z2x = np.ascontiguousarray(q_mat.T @ q_mat[perm_z2x, :], dtype=np.float64)
    swaps = np.stack([w_z2y, w_z2x], axis=0)
    return mi_arr, q_mat, parities, swaps

def _eval_orthonormal_pde_basis_3d(
    order: int,
    mi_arr: np.ndarray,
    q_mat: np.ndarray,
    pts_unit: np.ndarray,
) -> np.ndarray:
    """Evaluate the orthonormal 3D PDE-conforming basis at *pts_unit*."""
    vx = _eval_norm_legendre_1d(order, pts_unit[:, 0])
    vy = _eval_norm_legendre_1d(order, pts_unit[:, 1])
    vz = _eval_norm_legendre_1d(order, pts_unit[:, 2])
    full_v = vx[:, mi_arr[:, 0]] * vy[:, mi_arr[:, 1]] * vz[:, mi_arr[:, 2]]
    return np.ascontiguousarray(full_v @ q_mat, dtype=np.float64)

@lru_cache(maxsize=64)
def _build_orthonormal_octant_m2m_3d(
    order: int, sigma_child: float
) -> np.ndarray:
    """Build exact ``(n_modes, n_modes)`` ``(+1/4, +1/4, +1/4)`` octant M2M."""
    p = int(order)
    sig_c = float(f"{float(sigma_child):.12g}")
    sig_p = float(f"{4.0 * sig_c:.12g}")
    mi_c, q_c, _, _ = _build_orthonormal_pde_basis_3d(p, sig_c)
    mi_p, q_p, _, _ = _build_orthonormal_pde_basis_3d(p, sig_p)

    # 1D half-interval Legendre shift matrix: S1[m, n] = int P_m(x/2 + 1/4) P_n(x) dx
    xi, wi = leggauss(p + 2)
    x_c = 0.5 * xi
    w_c = 0.5 * wi
    v_c = _eval_norm_legendre_1d(p, x_c)
    v_p = _eval_norm_legendre_1d(p, 0.5 * x_c + 0.25)
    s1 = (v_p * w_c[:, None]).T @ v_c  # (p+1, p+1)

    # 3D tensor shift restricted to full degree <= p
    s3 = (
        s1[mi_p[:, 0][:, None], mi_c[:, 0][None, :]]
        * s1[mi_p[:, 1][:, None], mi_c[:, 1][None, :]]
        * s1[mi_p[:, 2][:, None], mi_c[:, 2][None, :]]
    )
    return np.ascontiguousarray(q_p.T @ s3 @ q_c, dtype=np.float64)

@lru_cache(maxsize=64)
def _build_orthonormal_svd_m2l_3d(
    order: int,
    kernel_type: str,
    param: float,
    box_extent: float,
    tol: float,
) -> dict[str, Any]:
    """Build cached 6-cone parity-blocked SVD M2L tables in pure NumPy."""
    p = int(order)
    ktype = str(kernel_type).lower()
    b_l = float(box_extent)
    is_homog = ktype == "laplace"
    eff_b = 1.0 if is_homog else float(f"{b_l:.12g}")
    ext_scale = (1.0 / b_l) if is_homog else 1.0

    param_b = 0.0 if ktype == "laplace" else float(param) * eff_b
    if ktype == "laplace":
        sigma_b = 0.0
    elif ktype == "yukawa":
        sigma_b = -(param_b**2)
    elif ktype == "helmholtz":
        sigma_b = +(param_b**2)
    else:
        raise ValueError(f"unsupported kernel_type={kernel_type!r}")

    mi, q_mat, parities, swaps = _build_orthonormal_pde_basis_3d(p, sigma_b)
    n_modes = int(q_mat.shape[1])

    # Exact L2 projection quadrature on [-1/2, 1/2]^3 (exact up to degree 2p+1)
    qm = max(p + 1, 2)
    xi, wi = leggauss(qm)
    xu = 0.5 * xi
    wu = 0.5 * wi
    gx, gy, gz = np.meshgrid(xu, xu, xu, indexing="ij")
    wx, wy, wz = np.meshgrid(wu, wu, wu, indexing="ij")
    pts_q = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    w_q = (wx * wy * wz).ravel()
    b_val = _eval_orthonormal_pde_basis_3d(p, mi, q_mat, pts_q)  # (qm^3, n_modes)
    phi = np.ascontiguousarray(b_val * w_q[:, None], dtype=np.float64)

    # 32 canonical +z quadrant offsets (0 <= du, dv <= 3, dd in {2, 3})
    q_offs = np.asarray(
        [[du, dv, dd] for dd in (2, 3) for du in range(4) for dv in range(4)],
        dtype=np.int32,
    )
    is_cplx = ktype == "helmholtz"
    dt = np.complex128 if is_cplx else np.float64
    t_quad = np.empty((32, n_modes, n_modes), dtype=dt)

    # Compact per-axis pairwise differences: avoids (N, N, 3) temporary allocs
    dx0 = pts_q[:, 0:1] - pts_q[None, :, 0]
    dy0 = pts_q[:, 1:2] - pts_q[None, :, 1]
    dz0 = pts_q[:, 2:3] - pts_q[None, :, 2]
    inv_4pi_b = 1.0 / (4.0 * math.pi * eff_b)
    for qid, (du, dv, dd) in enumerate(q_offs.tolist()):
        r = np.sqrt((dx0 + du) ** 2 + (dy0 + dv) ** 2 + (dz0 + dd) ** 2)
        if ktype == "laplace":
            g_mat = inv_4pi_b / r
        elif ktype == "yukawa":
            g_mat = inv_4pi_b * np.exp(-param_b * r) / r
        else:
            g_mat = inv_4pi_b * np.exp(1j * param_b * r) / r
        t_quad[qid] = phi.T @ g_mat @ phi

    # Parity-blocked SVD compression identical to TaylorM2L
    par_groups = [np.flatnonzero(parities == g) for g in range(8)]
    s_u_all: list[tuple[int, np.ndarray, np.ndarray]] = []
    s_v_all: list[tuple[int, np.ndarray, np.ndarray]] = []
    u_smax = 0.0
    v_smax = 0.0
    for g in range(8):
        idx_g = par_groups[g]
        if idx_g.size == 0:
            continue
        m_left = t_quad[:, idx_g, :].transpose(1, 0, 2).reshape(idx_g.size, -1)
        r_left = np.asarray(np.linalg.qr(m_left.conj().T, mode="r"))
        u_g, su_g, _ = np.linalg.svd(r_left.conj().T, full_matrices=False)
        s_u_all.append((g, u_g, su_g))
        if su_g.size:
            u_smax = max(u_smax, float(su_g[0]))

        m_right = (
            t_quad[:, :, idx_g].transpose(2, 0, 1).reshape(idx_g.size, -1).conj()
        )
        r_right = np.asarray(np.linalg.qr(m_right.conj().T, mode="r"))
        v_g, sv_g, _ = np.linalg.svd(r_right.conj().T, full_matrices=False)
        s_v_all.append((g, v_g, sv_g))
        if sv_g.size:
            v_smax = max(v_smax, float(sv_g[0]))

    thresh_u = 0.025 * float(tol) * max(u_smax, 1e-300)
    thresh_v = 0.025 * float(tol) * max(v_smax, 1e-300)
    u_cols: list[np.ndarray] = []
    v_cols: list[np.ndarray] = []
    u_pars: list[int] = []
    v_pars: list[int] = []
    for g, u_g, su_g in s_u_all:
        r_g = int(np.sum(su_g > thresh_u))
        if r_g == 0 and g == 0 and su_g.size > 0:
            r_g = 1
        if r_g > 0:
            blk = np.zeros((n_modes, r_g), dtype=dt)
            blk[par_groups[g], :] = u_g[:, :r_g]
            u_cols.append(blk)
            u_pars.extend([g] * r_g)
    for g, v_g, sv_g in s_v_all:
        r_g = int(np.sum(sv_g > thresh_v))
        if r_g == 0 and g == 0 and sv_g.size > 0:
            r_g = 1
        if r_g > 0:
            blk = np.zeros((n_modes, r_g), dtype=dt)
            blk[par_groups[g], :] = v_g[:, :r_g]
            v_cols.append(blk)
            v_pars.extend([g] * r_g)

    u_mat = np.ascontiguousarray(np.hstack(u_cols), dtype=dt)
    v_mat = np.ascontiguousarray(np.hstack(v_cols), dtype=dt)
    r_u, r_v = int(u_mat.shape[1]), int(v_mat.shape[1])
    rank = max(r_u, r_v)
    if r_u < rank:
        u_mat = np.ascontiguousarray(
            np.hstack([u_mat, np.zeros((n_modes, rank - r_u), dtype=dt)])
        )
        u_pars.extend([0] * (rank - r_u))
    if r_v < rank:
        v_mat = np.ascontiguousarray(
            np.hstack([v_mat, np.zeros((n_modes, rank - r_v), dtype=dt)])
        )
        v_pars.extend([0] * (rank - r_v))

    c_quad = np.ascontiguousarray(
        u_mat.conj().T[None, :, :] @ t_quad @ v_mat[None, :, :], dtype=dt
    )
    up = np.asarray(u_pars, dtype=np.int32)
    vp = np.asarray(v_pars, dtype=np.int32)
    u_sx = np.where((up & 1) != 0, -1.0, 1.0)
    u_sy = np.where((up & 2) != 0, -1.0, 1.0)
    u_sz = np.where((up & 4) != 0, -1.0, 1.0)
    v_sx = np.where((vp & 1) != 0, -1.0, 1.0)
    v_sy = np.where((vp & 2) != 0, -1.0, 1.0)
    v_sz = np.where((vp & 4) != 0, -1.0, 1.0)

    # Precompute signed (n_cids, rank, rank) core matrices for + and - cones
    cone_offs, _, _ = _canonical_list2_cone_tables_3d()
    c_signed_by_cone: list[np.ndarray] = []
    for cone_id in range(6):
        offs = cone_offs[cone_id]
        du, dv, dd = offs[:, 0], offs[:, 1], offs[:, 2]
        qids = (dd - 2) * 16 + np.abs(du) * 4 + np.abs(dv)
        fx = du < 0
        fy = dv < 0
        su = np.where(fx[:, None], u_sx[None, :], 1.0) * np.where(
            fy[:, None], u_sy[None, :], 1.0
        )
        sv = np.where(fx[:, None], v_sx[None, :], 1.0) * np.where(
            fy[:, None], v_sy[None, :], 1.0
        )
        cores = su[:, :, None] * c_quad[qids] * sv[:, None, :]
        c_signed_by_cone.append(
            np.ascontiguousarray(np.transpose(cores, (0, 2, 1)), dtype=dt)
        )

    v_pos = np.ascontiguousarray(v_mat.conj(), dtype=dt)
    v_neg = np.ascontiguousarray(v_mat.conj() * v_sz[None, :], dtype=dt)
    u_pos = np.ascontiguousarray(u_mat.T, dtype=dt)
    u_neg = np.ascontiguousarray(u_mat.T * u_sz[:, None], dtype=dt)

    return {
        "n_modes": n_modes,
        "rank": rank,
        "is_complex": is_cplx,
        "dtype": np.dtype(dt),
        "ext_scale": float(ext_scale),
        "w_swaps": (None, swaps[0], swaps[1]),
        "w_inv_swaps": (None, swaps[0].T, swaps[1].T),
        "v_pos": v_pos,
        "v_neg": v_neg,
        "u_pos": u_pos,
        "u_neg": u_neg,
        "c_signed_t": tuple(c_signed_by_cone),
    }

def _apply_svd_cone_m2l(
    mp_src: np.ndarray,
    cone_csrs: tuple[ConeCSR, ...],
    loc_tgt: np.ndarray,
    *,
    w_swaps: tuple[np.ndarray | None, ...],
    w_inv_swaps: tuple[np.ndarray | None, ...],
    v_pos_by_ax: tuple[np.ndarray, ...],
    v_neg_by_ax: tuple[np.ndarray, ...],
    u_pos_by_ax: tuple[np.ndarray, ...],
    u_neg_by_ax: tuple[np.ndarray, ...],
    c_signed_t_by_cone: tuple[np.ndarray, ...],
    ext_scale: float,
    dtype: np.dtype[Any],
) -> None:
    """Apply vectorized 6-cone parity-blocked SVD M2L from *mp_src* to *loc_tgt*."""
    n_tgt = int(loc_tgt.shape[0])
    if n_tgt == 0 or mp_src.shape[0] == 0:
        return

    for ax in range(3):
        c_pos_id = 2 * ax
        c_neg_id = 2 * ax + 1
        has_pos = cone_csrs[c_pos_id].n_pairs > 0
        has_neg = cone_csrs[c_neg_id].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        w_fwd = w_swaps[ax]
        mp_frame = mp_src if w_fwd is None else (mp_src @ w_fwd.T)
        loc_ax = np.zeros_like(loc_tgt)

        for cone_id, v_use, u_use, is_act in (
            (c_pos_id, v_pos_by_ax[ax], u_pos_by_ax[ax], has_pos),
            (c_neg_id, v_neg_by_ax[ax], u_neg_by_ax[ax], has_neg),
        ):
            if not is_act:
                continue
            csr = cone_csrs[cone_id]
            s_red = mp_frame @ v_use  # (n_src, rank)
            rank = int(s_red.shape[1])
            t_red = np.zeros((n_tgt, rank), dtype=dtype)
            c_t = c_signed_t_by_cone[cone_id]  # (n_cids, rank, rank)

            # Group pairs by cid so each active offset is one BLAS GEMM!
            t_ids = np.repeat(
                np.arange(n_tgt, dtype=np.int32), np.diff(csr.starts)
            )
            cids = csr.cid
            sbox = csr.sbox
            ord_c = np.argsort(cids, kind="stable")
            cids_s = cids[ord_c]
            t_s = t_ids[ord_c]
            s_s = sbox[ord_c]

            uniq_cids, grp_starts = np.unique(cids_s, return_index=True)
            grp_ends = np.append(grp_starts[1:], cids_s.size)
            for cid_val, g0, g1 in zip(
                uniq_cids.tolist(), grp_starts.tolist(), grp_ends.tolist(),
                strict=True,
            ):
                contrib = s_red[s_s[g0:g1]] @ c_t[cid_val]
                np.add.at(t_red, t_s[g0:g1], contrib)

            loc_ax += ext_scale * (t_red @ u_use)

        w_inv = w_inv_swaps[ax]
        if w_inv is None:
            loc_tgt += loc_ax
        else:
            loc_tgt += loc_ax @ w_inv.T

def _prepare_volumential_svd_bundle(
    ops: Any, ext_scale: float, dtype: np.dtype[Any]
) -> dict[str, Any]:
    """Convert a Volumential ``SVDOperators`` into signed host cone tables."""
    # Reconstruct dense swaps from packed sparse swaps
    n_modes = int(ops.basis.n_modes)

    def _unpack_swap(val: np.ndarray, col: np.ndarray) -> np.ndarray:
        dense = np.zeros((n_modes, n_modes), dtype=np.float64)
        for k in range(val.shape[0]):
            rows = np.arange(n_modes, dtype=np.int32)
            dense[rows, col[k]] += val[k]
        return np.ascontiguousarray(dense, dtype=np.float64)

    w_z2y = _unpack_swap(ops.swap_z2y_val, ops.swap_z2y_col)
    w_z2x = _unpack_swap(ops.swap_z2x_val, ops.swap_z2x_col)
    cone_offs, _, _ = _canonical_list2_cone_tables_3d()

    v_pos_l: list[np.ndarray] = []
    v_neg_l: list[np.ndarray] = []
    u_pos_l: list[np.ndarray] = []
    u_neg_l: list[np.ndarray] = []
    c_signed_l: list[np.ndarray] = []

    for ax in range(3):
        cp = ops.cone_pair_ops[ax]
        v_pos = np.ascontiguousarray(cp.v_mat.conj(), dtype=dtype)
        v_neg = np.ascontiguousarray(
            cp.v_mat.conj() * cp.v_sgn_z[None, :], dtype=dtype
        )
        u_pos = np.ascontiguousarray(cp.u_mat.T, dtype=dtype)
        u_neg = np.ascontiguousarray(
            cp.u_mat.T * cp.u_sgn_z[:, None], dtype=dtype
        )
        v_pos_l.append(v_pos)
        v_neg_l.append(v_neg)
        u_pos_l.append(u_pos)
        u_neg_l.append(u_neg)

        for sign_idx in (0, 1):
            cone_id = 2 * ax + sign_idx
            offs = cone_offs[cone_id]
            du, dv, dd = offs[:, 0], offs[:, 1], offs[:, 2]
            qids = (dd - 2) * 16 + np.abs(du) * 4 + np.abs(dv)
            fx = du < 0
            fy = dv < 0
            su = np.where(fx[:, None], cp.u_sgn_x[None, :], 1.0) * np.where(
                fy[:, None], cp.u_sgn_y[None, :], 1.0
            )
            sv = np.where(fx[:, None], cp.v_sgn_x[None, :], 1.0) * np.where(
                fy[:, None], cp.v_sgn_y[None, :], 1.0
            )
            cores = su[:, :, None] * cp.c_quad[qids] * sv[:, None, :]
            c_signed_l.append(
                np.ascontiguousarray(np.transpose(cores, (0, 2, 1)), dtype=dtype)
            )

    return {
        "w_swaps": (None, w_z2y, w_z2x),
        "w_inv_swaps": (None, w_z2y.T, w_z2x.T),
        "v_pos": tuple(v_pos_l),
        "v_neg": tuple(v_neg_l),
        "u_pos": tuple(u_pos_l),
        "u_neg": tuple(u_neg_l),
        "c_signed_t": tuple(c_signed_l),
        "ext_scale": float(ext_scale),
        "dtype": dtype,
    }

@lru_cache(maxsize=4)
def _ooc_cone_cid_remap(engine_kind: str) -> tuple[np.ndarray, ...]:
    """Build exact ``(6,)`` cone-local ``cid`` remapping LUTs for OOC engines.

    Maps each distributed ``cid`` from :func:`_canonical_list2_cone_tables_3d`
    to the matching ``cid`` order expected by ``exp_m2l`` or ``taylor_m2l``
    by matching ``(du, dv, dd)`` local cone offsets 1-to-1.
    """
    dist_offs, _, _ = _canonical_list2_cone_tables_3d()
    if engine_kind == "exp_m2l":
        from volumential.fmm.exp_m2l import canonical_list2_cone_tables

        eng_offs, _, _ = canonical_list2_cone_tables()
    else:
        from volumential.fmm.taylor_m2l.operators import (
            canonical_list2_cone_tables as taylor_cone_tables,
        )

        eng_offs, _, _ = taylor_cone_tables(dim=3)

    remaps: list[np.ndarray] = []
    for cone_id in range(6):
        eng_lookup = {
            tuple(int(v) for v in row): idx
            for idx, row in enumerate(eng_offs[cone_id].tolist())
        }
        lut = np.asarray(
            [
                eng_lookup[tuple(int(v) for v in row)]
                for row in dist_offs[cone_id].tolist()
            ],
            dtype=np.int32,
        )
        remaps.append(lut)
    return tuple(remaps)

class _DistributedLevelOperators:
    """Per-level P2M, M2M, M2L, L2L, L2P operator cache for distributed 3D FMM."""

    def __init__(
        self,
        *,
        engine_kind: DistributedEngineKind,
        kernel_type: DistributedKernelType,
        param: float,
        order: int,
        tol: float,
        root_extent: float,
        quad_order: int,
        use_native_c: bool = False,
    ) -> None:
        self.kernel_type = str(kernel_type).lower()
        if self.kernel_type not in ("laplace", "yukawa", "helmholtz"):
            raise ValueError(
                f"unsupported kernel_type={kernel_type!r}; "
                "expected 'laplace', 'yukawa', or 'helmholtz'"
            )
        self.param = float(param)
        if self.kernel_type in ("yukawa", "helmholtz") and self.param <= 0.0:
            raise ValueError(
                f"{self.kernel_type} kernel requires positive wavenumber/kappa, "
                f"got {param!r}"
            )
        self.order = int(order)
        self.tol = float(tol)
        self.root_extent = float(root_extent)
        self.quad_order = int(quad_order)
        self.use_native_c = bool(use_native_c)

        resolved = str(engine_kind).lower()
        if resolved == "auto":
            resolved = "multipole_cpu"
        if resolved not in (
            "multipole_cpu",
            "exp_m2l",
            "taylor_m2l",
            "taylor_svd",
            "legendre",
            "so3",
        ):
            raise ValueError(f"unsupported engine_kind={engine_kind!r}")
        if resolved in ("exp_m2l", "taylor_m2l") and self.kernel_type == "helmholtz":
            raise ValueError(
                f"engine_kind={resolved!r} supports real Laplace/Yukawa; use "
                "'multipole_cpu', 'taylor_svd', 'legendre', or 'so3' for Helmholtz"
            )
        self.engine_kind = resolved
        self.is_complex = self.kernel_type == "helmholtz"
        self.dtype = np.dtype(np.complex128 if self.is_complex else np.float64)
        self.real_dtype = np.dtype(np.float64)
        self.n_modes = (self.order + 1) ** 2
        self.wh_signs = _walsh_hadamard_8(self.real_dtype)

        self._ooc_ops: Any | None = None
        if self.engine_kind in ("exp_m2l", "taylor_m2l"):
            from volumential.fmm.ooc_far_field import _HierarchicalLevelOperators

            self._ooc_ops = _HierarchicalLevelOperators(
                engine_kind=self.engine_kind,  # type: ignore[arg-type]
                dim=3,
                kernel_type=self.kernel_type,
                kappa=self.param if self.kernel_type == "yukawa" else 0.0,
                order=self.order,
                tol=self.tol,
                root_extent=self.root_extent,
                quad_order=self.quad_order,
                dtype=self.real_dtype,
                use_native_c=self.use_native_c,
            )

        self._p2m_l2p_cache: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self._m2m_cache: dict[
            int, tuple[np.ndarray, np.ndarray, list[np.ndarray]]
        ] = {}
        self._svd_cache: dict[int, dict[str, Any]] = {}
        self._parsed_taylor: Any | None = None

    def _get_parsed_taylor(self) -> Any:
        """Lazily construct ``ParsedTaylorKernel`` for Volumential Taylor engines."""
        if self._parsed_taylor is None:
            from volumential.fmm.taylor_m2l.basis import parse_taylor_kernel

            kw: dict[str, Any] = {}
            if self.kernel_type == "yukawa":
                kw["kappa"] = self.param
            elif self.kernel_type == "helmholtz":
                kw["helmholtz_k"] = self.param
            self._parsed_taylor = parse_taylor_kernel(
                kernel_type=self.kernel_type, dim=3, **kw
            )
        return self._parsed_taylor

    def _sigma_at_level(self, level: int) -> float:
        """Return dimensionless PDE shift ``sigma_b`` at *level*."""
        b_l = self.root_extent * (0.5 ** int(level))
        if self.kernel_type == "laplace":
            return 0.0
        kb = self.param * b_l
        return -(kb * kb) if self.kernel_type == "yukawa" else +(kb * kb)

    def get_p2m_l2p(self, level: int) -> tuple[np.ndarray, np.ndarray]:
        """Return cached ``(p2m (q^3, n_modes), l2p (n_modes, q^3))`` matrices."""
        if self._ooc_ops is not None:
            return self._ooc_ops.get_p2m_l2p(level)
        hit = self._p2m_l2p_cache.get(level)
        if hit is not None:
            return hit

        xi_1d, _ = leggauss(self.quad_order)
        xi_u = 0.5 * xi_1d
        gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
        pts = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
        b_l = self.root_extent * (0.5 ** int(level))

        if self.engine_kind == "multipole_cpu":
            sig = self._sigma_at_level(level)
            mi, q_mat, _, _ = _build_orthonormal_pde_basis_3d(self.order, sig)
            b_mat = _eval_orthonormal_pde_basis_3d(self.order, mi, q_mat, pts)
        elif self.engine_kind == "taylor_svd":
            from volumential.fmm.taylor_m2l.basis import (
                build_taylor_basis,
                eval_taylor_basis,
            )

            pk = self._get_parsed_taylor()
            bas = build_taylor_basis(
                self.order,
                pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_l),
                dim=3,
            )
            b_mat = eval_taylor_basis(bas, pts[:, 0], pts[:, 1], pts[:, 2])
        elif self.engine_kind == "legendre":
            from volumential.fmm.taylor_m2l.legendre_basis import (
                build_legendre_basis,
                eval_legendre_basis,
            )

            pk = self._get_parsed_taylor()
            bas = build_legendre_basis(
                self.order,
                pde_order=pk.pde_order,
                sigma_b=pk.sigma_at_extent(b_l),
                dim=3,
            )
            b_mat = eval_legendre_basis(bas, pts[:, 0], pts[:, 1], pts[:, 2])
        else:  # so3
            from volumential.fmm.taylor_m2l.rsr_m2m import (
                build_so3_basis,
                eval_so3_basis,
            )

            bas = build_so3_basis(
                self.order,
                kind=self.kernel_type,
                param_b=self.param * b_l,
            )
            b_mat = eval_so3_basis(bas, pts[:, 0], pts[:, 1], pts[:, 2])

        p2m = np.ascontiguousarray(b_mat, dtype=self.real_dtype)
        l2p = np.ascontiguousarray(b_mat.T, dtype=self.real_dtype)
        self._p2m_l2p_cache[level] = (p2m, l2p)
        return p2m, l2p

    def _get_m2m_data(
        self, child_level: int
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
        """Return ``(t_m2m (n_modes, n_modes), parities, parity_groups)``."""
        if self._ooc_ops is not None:
            return self._ooc_ops._get_m2m_data(child_level)
        hit = self._m2m_cache.get(child_level)
        if hit is not None:
            return hit

        b_child = self.root_extent * (0.5 ** int(child_level))
        if self.engine_kind == "multipole_cpu":
            sig_c = self._sigma_at_level(child_level)
            _, _, pars, _ = _build_orthonormal_pde_basis_3d(self.order, sig_c)
            t_m2m = _build_orthonormal_octant_m2m_3d(self.order, sig_c)
        elif self.engine_kind == "taylor_svd":
            from volumential.fmm.taylor_m2l.basis import (
                build_taylor_basis,
                build_taylor_octant_m2m,
            )

            pk = self._get_parsed_taylor()
            sig_c = pk.sigma_at_extent(b_child)
            bas = build_taylor_basis(
                self.order, pde_order=pk.pde_order, sigma_b=sig_c, dim=3
            )
            t_m2m = build_taylor_octant_m2m(
                self.order, pde_order=pk.pde_order, sigma_child=sig_c, dim=3
            )
            pars = np.asarray(bas.parities, dtype=np.int32)
        elif self.engine_kind == "legendre":
            from volumential.fmm.taylor_m2l.legendre_basis import (
                build_legendre_basis,
                build_legendre_octant_m2m,
            )

            pk = self._get_parsed_taylor()
            sig_c = pk.sigma_at_extent(b_child)
            bas = build_legendre_basis(
                self.order, pde_order=pk.pde_order, sigma_b=sig_c, dim=3
            )
            t_m2m = build_legendre_octant_m2m(
                self.order, pde_order=pk.pde_order, sigma_child=sig_c, dim=3
            )
            pars = np.asarray(bas.parities, dtype=np.int32)
        else:  # so3
            from volumential.fmm.taylor_m2l.rsr_m2m import (
                build_rsr_dense_octant_m2m,
                build_rsr_m2m_operators,
                build_so3_basis,
            )

            bas = build_so3_basis(
                self.order,
                kind=self.kernel_type,
                param_b=self.param * b_child,
            )
            rsr_ops = build_rsr_m2m_operators(
                self.order,
                self.order,
                kind=self.kernel_type,
                param_child=self.param * b_child,
            )
            t_m2m = build_rsr_dense_octant_m2m(rsr_ops)
            pars = np.asarray(bas.parities, dtype=np.int32)

        t_m2m_c = np.ascontiguousarray(t_m2m, dtype=self.real_dtype)
        groups = [np.flatnonzero(pars == g).astype(np.int32) for g in range(8)]
        self._m2m_cache[child_level] = (t_m2m_c, pars, groups)
        return t_m2m_c, pars, groups

    def apply_p2m(self, leaf_weights: np.ndarray, level: int) -> np.ndarray:
        """Apply P2M on ``(n_boxes, q^3) -> (n_boxes, n_modes)``."""
        p2m, _ = self.get_p2m_l2p(level)
        return np.ascontiguousarray(leaf_weights @ p2m, dtype=self.dtype)

    def apply_l2p(self, leaf_locals: np.ndarray, level: int) -> np.ndarray:
        """Apply L2P on ``(n_boxes, n_modes) -> (n_boxes, q^3)``."""
        _, l2p = self.get_p2m_l2p(level)
        return np.ascontiguousarray(leaf_locals @ l2p, dtype=self.dtype)

    def apply_m2m_complete_morton(
        self, mp_child: np.ndarray, child_level: int
    ) -> np.ndarray:
        """Apply exact 8x Walsh-Hadamard M2M on complete Morton child blocks."""
        n_par = int(mp_child.shape[0]) // 8
        t_m2m, _, groups = self._get_m2m_data(child_level)
        ch_by_oct = mp_child.reshape((n_par, 8, self.n_modes))[:, ::-1, :]
        wh_buf = np.einsum("kc,pcm->pkm", self.wh_signs, ch_by_oct, optimize=True)
        mp_parent = np.zeros((n_par, self.n_modes), dtype=self.dtype)
        for g_out in range(8):
            rows = groups[g_out]
            if rows.size == 0:
                continue
            acc = np.zeros((n_par, rows.size), dtype=self.dtype)
            for g_in in range(8):
                cols = groups[g_in]
                if cols.size == 0:
                    continue
                k = g_in ^ g_out
                block = t_m2m[np.ix_(rows, cols)]
                acc += wh_buf[:, k, cols] @ block.T
            mp_parent[:, rows] = acc
        return mp_parent

    def apply_l2l_complete_morton(
        self, loc_parent: np.ndarray, child_level: int
    ) -> np.ndarray:
        """Apply exact adjoint 8x Walsh-Hadamard L2L onto Morton child blocks."""
        n_par = int(loc_parent.shape[0])
        t_m2m, _, groups = self._get_m2m_data(child_level)
        wh_loc = np.zeros((n_par, 8, self.n_modes), dtype=self.dtype)
        for g_in in range(8):
            cols = groups[g_in]
            if cols.size == 0:
                continue
            for g_out in range(8):
                rows = groups[g_out]
                if rows.size == 0:
                    continue
                k = g_in ^ g_out
                block = t_m2m[np.ix_(rows, cols)]
                wh_loc[:, k, cols] = loc_parent[:, rows] @ block
        ch_by_oct = np.einsum("kc,pkm->pcm", self.wh_signs, wh_loc, optimize=True)
        return np.ascontiguousarray(
            ch_by_oct[:, ::-1, :].reshape((n_par * 8, self.n_modes)),
            dtype=self.dtype,
        )

    def apply_m2m_octant_batch(
        self,
        mp_children: np.ndarray,
        morton_octants: np.ndarray,
        child_level: int,
    ) -> np.ndarray:
        """Apply exact single-child M2M for arbitrary Morton octants ``0..7``."""
        t_m2m, pars, _ = self._get_m2m_data(child_level)
        out = np.empty_like(mp_children, dtype=self.dtype)
        for m_oct in range(8):
            idx = np.flatnonzero(morton_octants == m_oct)
            if idx.size == 0:
                continue
            oct_flip = 7 ^ m_oct
            sgn = self.wh_signs[oct_flip, pars]  # (n_modes,)
            out[idx] = ((mp_children[idx] * sgn[None, :]) @ t_m2m.T) * sgn[None, :]
        return out

    def apply_l2l_octant_batch(
        self,
        loc_parents: np.ndarray,
        morton_octants: np.ndarray,
        child_level: int,
    ) -> np.ndarray:
        """Apply exact single-child L2L for arbitrary Morton octants ``0..7``."""
        t_m2m, pars, _ = self._get_m2m_data(child_level)
        out = np.empty_like(loc_parents, dtype=self.dtype)
        for m_oct in range(8):
            idx = np.flatnonzero(morton_octants == m_oct)
            if idx.size == 0:
                continue
            oct_flip = 7 ^ m_oct
            sgn = self.wh_signs[oct_flip, pars]
            out[idx] = ((loc_parents[idx] * sgn[None, :]) @ t_m2m) * sgn[None, :]
        return out

    def _get_svd_bundle(self, level: int) -> dict[str, Any]:
        """Build or fetch cached 6-cone SVD M2L operator bundle for *level*."""
        hit = self._svd_cache.get(level)
        if hit is not None:
            return hit

        b_l = self.root_extent * (0.5 ** int(level))
        if self.engine_kind == "multipole_cpu":
            raw = _build_orthonormal_svd_m2l_3d(
                self.order, self.kernel_type, self.param, b_l, self.tol
            )
            bundle = {
                "w_swaps": raw["w_swaps"],
                "w_inv_swaps": raw["w_inv_swaps"],
                "v_pos": (raw["v_pos"],) * 3,
                "v_neg": (raw["v_neg"],) * 3,
                "u_pos": (raw["u_pos"],) * 3,
                "u_neg": (raw["u_neg"],) * 3,
                "c_signed_t": raw["c_signed_t"],
                "ext_scale": raw["ext_scale"],
                "dtype": self.dtype,
            }
        else:
            pk = self._get_parsed_taylor()
            eff_b = 1.0 if pk.is_homogeneous else b_l
            ext_scale = pk.extent_scale(b_l) if pk.is_homogeneous else 1.0
            if self.engine_kind == "taylor_svd":
                from volumential.fmm.taylor_m2l.operators import (
                    build_svd_operators,
                )

                ops = build_svd_operators(
                    self.order, pk, tol=self.tol, box_extent=eff_b
                )
            elif self.engine_kind == "legendre":
                from volumential.fmm.taylor_m2l.legendre_basis import (
                    build_legendre_svd_operators,
                )

                ops = build_legendre_svd_operators(
                    self.order, pk, tol=self.tol, box_extent=eff_b
                )
            else:  # so3
                from volumential.fmm.taylor_m2l.rsr_m2m import (
                    build_so3_svd_operators,
                )

                ops = build_so3_svd_operators(
                    self.order, pk, tol=self.tol, box_extent=eff_b
                )
            bundle = _prepare_volumential_svd_bundle(ops, ext_scale, self.dtype)

        self._svd_cache[level] = bundle
        return bundle

    def apply_m2l_cones(
        self,
        mp_src: np.ndarray,
        cone_csrs: tuple[ConeCSR, ...],
        loc_tgt: np.ndarray,
        level: int,
    ) -> None:
        """Apply 6-cone M2L from *mp_src* into *loc_tgt* at *level*."""
        if all(c.n_pairs == 0 for c in cone_csrs) or loc_tgt.shape[0] == 0:
            return
        if self._ooc_ops is not None:
            from volumential.fmm.ooc_far_field import _ConeCSRChunk

            remap = _ooc_cone_cid_remap(self.engine_kind)
            ooc_csrs = tuple(
                _ConeCSRChunk(
                    c.starts,
                    c.sbox,
                    np.ascontiguousarray(remap[cone_id][c.cid], dtype=np.int32)
                    if c.n_pairs > 0
                    else c.cid,
                    c.n_pairs,
                )
                for cone_id, c in enumerate(cone_csrs)
            )
            self._ooc_ops.apply_m2l_brick(mp_src, ooc_csrs, loc_tgt, level)
            return

        bundle = self._get_svd_bundle(level)
        _apply_svd_cone_m2l(
            mp_src,
            cone_csrs,
            loc_tgt,
            w_swaps=bundle["w_swaps"],
            w_inv_swaps=bundle["w_inv_swaps"],
            v_pos_by_ax=bundle["v_pos"],
            v_neg_by_ax=bundle["v_neg"],
            u_pos_by_ax=bundle["u_pos"],
            u_neg_by_ax=bundle["u_neg"],
            c_signed_t_by_cone=bundle["c_signed_t"],
            ext_scale=bundle["ext_scale"],
            dtype=bundle["dtype"],
        )
