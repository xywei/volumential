# SPDX-License-Identifier: MIT
"""Occupied box-tree construction and bounded skeleton ID."""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import linalg as sla

from volumential.fmm._omg_bie_kernels import (
    load_omg_bie_aot_helpers as _get_mg_compiled_lib,
)
from volumential.fmm.octree_bie_multigrid.types import (
    MultigridKernelSpec,
    _mg_arr_f64,
    _mg_arr_i32,
    _mg_arr_i64,
)
from volumential.kernels.special_functions import (
    eval_orthonormal_legendre_basis as _eval_legendre_poly_basis,
)
from volumential.tree.occupied import (
    OccupiedBoxTree,
    build_occupied_box_tree_from_offsets,
)


def _rank_revealing_orthonormal_basis(
    mat: np.ndarray, *, tol: float = 1e-10, max_rank: int | None = None
) -> np.ndarray:
    """Compute thin orthonormal basis ``Q`` (``Q.T @ Q = I``) via SVD truncation."""
    if mat.shape[0] == 0 or mat.shape[1] == 0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    u, s, _ = sla.svd(mat, full_matrices=False, check_finite=False)
    if s.size == 0 or s[0] <= 0.0:
        return np.zeros((mat.shape[0], 0), dtype=np.float64)
    rank = max(1, int(np.sum(s > tol * s[0])))
    if max_rank is not None:
        rank = min(rank, int(max_rank))
    return np.ascontiguousarray(u[:, : min(rank, u.shape[1])], dtype=np.float64)


def _scale_points_isotropically(pts: np.ndarray) -> np.ndarray:
    """Isotropically map ``pts`` into ``[-1, 1]^d`` around their tight bbox."""
    if pts.shape[0] <= 1:
        return np.zeros_like(pts, dtype=np.float64)
    p_min, p_max = np.min(pts, axis=0), np.max(pts, axis=0)
    half_iso = max(float(np.max(0.5 * (p_max - p_min))), 1e-12)
    return (pts - 0.5 * (p_min + p_max)[None, :]) / half_iso


def _bounded_skeleton_id(
    v_mat: np.ndarray,
    *,
    tol: float = 1e-4,
    max_entry: float = 2.0,
    max_rank: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute a Strong-RRQR bounded-weight ID of ``v_mat``."""
    n_pts, m = v_mat.shape
    if n_pts == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float64)
    if n_pts == 1 or m == 0:
        return np.array([0], dtype=np.int64), np.ones((n_pts, 1), dtype=np.float64)

    a_t = np.ascontiguousarray(v_mat.T, dtype=np.float64)
    qr_res: Any = sla.qr(a_t, pivoting=True, mode="economic", check_finite=False)
    r_init, piv = qr_res[1], np.asarray(qr_res[2], dtype=np.int64).copy()
    diag_r = np.abs(np.diag(r_init))
    if diag_r.size == 0 or float(diag_r[0]) <= 0.0:
        return np.array([0], dtype=np.int64), np.ones((n_pts, 1), dtype=np.float64)

    rank = max(1, int(np.sum(diag_r > float(tol) * float(diag_r[0]))))
    rank = min(rank, int(max_rank) if max_rank is not None else rank, n_pts, m)
    if rank >= n_pts:
        return np.arange(n_pts, dtype=np.int64), np.eye(n_pts, dtype=np.float64)

    f_bound = max(1.05, float(max_entry))
    t_mat = np.zeros((rank, n_pts - rank), dtype=np.float64)
    fast_done = False
    diag11_0 = np.abs(np.diag(r_init[:rank, :rank]))
    if float(np.min(diag11_0)) > 1e-13 * max(float(diag11_0[0]), 1e-30):
        try:
            t_try = sla.solve_triangular(
                r_init[:rank, :rank], r_init[:rank, rank:], lower=False,
                check_finite=False
            )
            if t_try.size == 0 or float(np.max(np.abs(t_try))) <= f_bound:
                t_mat, fast_done = t_try, True
        except sla.LinAlgError:
            pass

    while (not fast_done) and rank >= 1:
        if rank >= n_pts:
            return np.arange(n_pts, dtype=np.int64), np.eye(n_pts, dtype=np.float64)
        qr1: Any = sla.qr(a_t[:, piv[:rank]], mode="economic", check_finite=False)
        q1, r11 = qr1[0], qr1[1]
        diag11 = np.abs(np.diag(r11))
        if float(np.min(diag11)) <= 1e-13 * max(float(diag11[0]), 1e-30):
            rank -= 1
            if rank >= 1:
                qr_p: Any = sla.qr(
                    a_t, pivoting=True, mode="economic", check_finite=False
                )
                piv = np.asarray(qr_p[2], dtype=np.int64).copy()
            continue
        try:
            t_mat = sla.solve_triangular(
                r11, q1.T @ a_t[:, piv[rank:]], lower=False, check_finite=False
            )
        except sla.LinAlgError:
            rank -= 1
            continue
        if t_mat.size == 0 or float(np.max(np.abs(t_mat))) <= f_bound:
            break
        log_det = float(np.sum(np.log(np.maximum(diag11, 1e-300))))
        swapped_ok, n_rem = False, n_pts - rank
        for _ in range(max(8, 4 * rank)):
            i_s, j_s = divmod(int(np.argmax(np.abs(t_mat))), n_rem)
            if abs(float(t_mat[i_s, j_s])) <= f_bound:
                swapped_ok = True
                break
            cand_piv = piv.copy()
            cand_piv[i_s], cand_piv[rank + j_s] = cand_piv[rank + j_s], cand_piv[i_s]
            qr_n: Any = sla.qr(
                a_t[:, cand_piv[:rank]], mode="economic", check_finite=False
            )
            q1_n, r11_n = qr_n[0], qr_n[1]
            d11_n = np.abs(np.diag(r11_n))
            if float(np.min(d11_n)) <= 1e-13 * max(float(d11_n[0]), 1e-30):
                break
            log_det_n = float(np.sum(np.log(np.maximum(d11_n, 1e-300))))
            if log_det_n <= log_det + 1e-10:
                break
            piv, log_det = cand_piv, log_det_n
            try:
                t_mat = sla.solve_triangular(
                    r11_n, q1_n.T @ a_t[:, piv[rank:]], lower=False,
                    check_finite=False
                )
            except sla.LinAlgError:
                break
            if float(np.max(np.abs(t_mat))) <= f_bound:
                swapped_ok = True
                break
        if swapped_ok or (t_mat.size > 0
            and float(np.max(np.abs(t_mat))) <= f_bound):
            break
        rank -= 1
        if rank >= 1:
            qr_p2: Any = sla.qr(
                a_t, pivoting=True, mode="economic", check_finite=False
            )
            piv = np.asarray(qr_p2[2], dtype=np.int64).copy()

    skel = np.ascontiguousarray(piv[:rank], dtype=np.int64)
    interp = np.zeros((n_pts, rank), dtype=np.float64)
    interp[skel, np.arange(rank)] = 1.0
    if rank < n_pts:
        interp[piv[rank:], :] = t_mat.T
    return skel, np.ascontiguousarray(interp, dtype=np.float64)


def _batched_bounded_skeleton_id(
    pts_list: Sequence[np.ndarray],
    s_idx: tuple[tuple[int, ...], ...],
    s_deg: int,
    *,
    tol: float = 1e-4,
    max_entry: float = 2.0,
    max_rank: int | None = None,
    use_compiled_c: bool = True,
    n_threads: int = 0,
) -> tuple[list[np.ndarray], list[np.ndarray], float]:
    """Run Strong-RRQR bounded-weight skeleton ID across a batch of boxes."""
    n_b = len(pts_list)
    if n_b == 0:
        return [], [], 0.0
    dim = int(pts_list[0].shape[1]) if pts_list[0].ndim == 2 else 3
    n_poly = len(s_idx)
    eff_max_r = n_poly if max_rank is None else min(int(max_rank), n_poly)
    lib_c = (
        _get_mg_compiled_lib()
        if (use_compiled_c and s_deg <= 20 and dim in (2, 3) and n_b >= 4)
        else None
    )
    if lib_c is not None:
        counts = np.array([int(p.shape[0]) for p in pts_list], dtype=np.int64)
        pts_starts = np.zeros(n_b, dtype=np.int64)
        if n_b > 1:
            np.cumsum(counts[:-1], out=pts_starts[1:])
        pts_ends = pts_starts + counts
        pts_xyz = (
            np.ascontiguousarray(
                np.vstack([p for p in pts_list if p.shape[0] > 0]), dtype=np.float64
            )
            if int(pts_ends[-1]) > 0
            else np.zeros((1, dim), dtype=np.float64)
        )
        s_pad_cap = max(1, eff_max_r)
        interp_sz = counts * np.minimum(counts, s_pad_cap)
        interp_offs = np.zeros(n_b, dtype=np.int64)
        if n_b > 1:
            np.cumsum(interp_sz[:-1], out=interp_offs[1:])
        out_interp = np.zeros(max(1, int(np.sum(interp_sz))), dtype=np.float64)
        out_ranks = np.zeros(n_b, dtype=np.int64)
        out_skel = np.zeros((n_b, s_pad_cap), dtype=np.int64)
        max_e_buf = np.zeros(1, dtype=np.float64)
        lib_c.mg_batched_bounded_skel_id_f64(
            n_b, dim, int(s_deg), n_poly,
            _mg_arr_i32(np.ascontiguousarray(s_idx, dtype=np.int32).ravel()),
            _mg_arr_i64(pts_starts), _mg_arr_i64(pts_ends), _mg_arr_f64(pts_xyz),
            float(tol), float(max_entry), eff_max_r, s_pad_cap,
            _mg_arr_i64(out_ranks), _mg_arr_i64(out_skel), _mg_arr_i64(interp_offs),
            _mg_arr_f64(out_interp), _mg_arr_f64(max_e_buf), int(n_threads),
        )
        sk_list, ip_list = [], []
        for b in range(n_b):
            nb, rb = int(counts[b]), int(out_ranks[b])
            if nb == 0 or rb == 0:
                sk_list.append(np.zeros(0, dtype=np.int64))
                ip_list.append(np.zeros((0, 0), dtype=np.float64))
            else:
                sk_list.append(out_skel[b, :rb].copy())
                o0 = int(interp_offs[b])
                ip_list.append(out_interp[o0 : o0 + nb * rb].reshape(nb, rb).copy())
        return sk_list, ip_list, float(max_e_buf[0])

    sk_out, ip_out, max_e = [], [], 0.0
    for xb in pts_list:
        if xb.shape[0] == 0:
            sk_out.append(np.zeros(0, dtype=np.int64))
            ip_out.append(np.zeros((0, 0), dtype=np.float64))
            continue
        v_b = _eval_legendre_poly_basis(_scale_points_isotropically(xb), s_idx,
            s_deg)
        sk, ip = _bounded_skeleton_id(v_b, tol=tol, max_entry=max_entry,
            max_rank=eff_max_r)
        if ip.size > 0:
            max_e = max(max_e, float(np.max(np.abs(ip))))
        sk_out.append(sk)
        ip_out.append(ip)
    return sk_out, ip_out, max_e


def _select_qr_skeletons(u_basis: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Select well-conditioned skeleton rows of orthonormal ``u_basis``."""
    n_pts, r = u_basis.shape
    if r == 0:
        return np.zeros(0, dtype=np.int64), np.zeros((0, 0), dtype=np.float64)
    if r >= n_pts:
        return np.arange(n_pts, dtype=np.int64), np.ascontiguousarray(
            sla.pinv(u_basis, check_finite=False), dtype=np.float64
        )
    qr_s: Any = sla.qr(
        u_basis.T, pivoting=True, mode="economic", check_finite=False
    )
    piv = qr_s[2]
    skel = np.asarray(piv[:r], dtype=np.int64)
    try:
        inv_sub = sla.inv(u_basis[skel, :], check_finite=False)
    except sla.LinAlgError:
        inv_sub = sla.pinv(u_basis[skel, :], check_finite=False)
    return skel, np.ascontiguousarray(inv_sub, dtype=np.float64)


def _near_offsets_for_spec(spec: MultigridKernelSpec) -> np.ndarray:
    """Return integer near-neighbor offsets respecting 2D/3D PDE admissibility."""
    if spec.family != "anisotropic_diffusion":
        return np.array(
            list(itertools.product((-1, 0, 1), repeat=spec.dim)), dtype=np.int64
        )
    pde = spec.resolved_aniso_pde
    assert pde.metric_inv is not None
    m_inv = np.asarray(pde.metric_inv, dtype=np.float64)
    eig_min_inv = float(np.min(np.linalg.eigvalsh(m_inv)))
    if spec.dim == 2:
        corners = np.array(list(itertools.product((-0.5, 0.5), repeat=2)),
            dtype=np.float64)
        r_a = float(np.sqrt(np.max(np.einsum("ni,ij,nj->n", corners, m_inv,
            corners))))
        thresh = float(pde.mac_ratio) * r_a
        mk = max(2, math.ceil(thresh / math.sqrt(eig_min_inv)) + 1)
        return np.asarray(
            [
                (dx, dy)
                for dx in range(-mk, mk + 1)
                for dy in range(-mk, mk + 1)
                if max(abs(dx), abs(dy)) < 2
                or math.sqrt(float(np.array([dx, dy]) @ m_inv @ np.array([dx,
                dy]))) < thresh
            ],
            dtype=np.int64,
        )
    mk = max(
        2,
        math.ceil(pde.mac_ratio * pde.box_circumradius_metric()
        / math.sqrt(eig_min_inv)) + 1,
    )
    return np.asarray(
        [
            pt
            for pt in itertools.product(range(-mk, mk + 1), repeat=3)
            if not pde.is_well_separated(np.array(pt, dtype=np.float64))
        ],
        dtype=np.int64,
    )


def build_occupied_box_tree(
    nodes: np.ndarray,
    spec: MultigridKernelSpec,
    *,
    max_leaf_nodes: int = 64,
    max_bottom_boxes: int = 64,
    max_tree_depth: int = 8,
    leaf_depth: int | None = None,
    min_coarse_levels: int = 1,
) -> OccupiedBoxTree:
    """Build a sparse occupied 2D quadtree or 3D octree over boundary *nodes*."""
    return build_occupied_box_tree_from_offsets(
        nodes,
        dim=spec.dim,
        near_offsets=_near_offsets_for_spec(spec),
        max_leaf_nodes=max_leaf_nodes,
        max_bottom_boxes=max_bottom_boxes,
        max_tree_depth=max_tree_depth,
        leaf_depth=leaf_depth,
        min_coarse_levels=min_coarse_levels,
    )
