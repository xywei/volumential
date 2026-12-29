# SPDX-License-Identifier: MIT
"""Windowed-DMK proxy-ring Row-ID and Stokeslet touching-block builders."""

from __future__ import annotations

import math
from typing import Any, cast

import numpy as np
from scipy import linalg as sla

from volumential.fmm.compressed_bbq.compression import (
    CompressedBlock,
    _early_stop_row_id_proxy,
    _eval_separable_sinh_row,
    _recompress_factored_to_block,
    _svd_to_row_id,
)
from volumential.fmm.compressed_bbq.geometry import (
    _cached_leggauss,
    closest_point_on_patch_batch,
    lagrange_1d_val_deriv,
)
from volumential.fmm.compressed_bbq.kernels import (
    PairKind,
    eval_windowed_kernel,
)


def _build_touching_block_proxy_row_id_impl(
    op: Any,
    i: int,
    j: int,
    pts_i: np.ndarray,
    ref_nrm: float,
    u_nod: np.ndarray,
    v_nod: np.ndarray,
    *,
    pair_kind: PairKind = "edge_sharing",
) -> tuple[CompressedBlock, int, int]:
    """Build compressed touching block via Active-Strip Proxy-Ring Row-ID.

    Never assembles a dense ``(n_b, n_b)`` or ``(m_r, m_c)`` block before
    compression:

    1. Geometric support filter identifies ``row_cand`` and ``col_cand``.
    2. Very close rows (``delta < delta_split``) are evaluated via
       separable 2D sinh-product BLAS (``O(q * n_u * n_v)`` per row).
    3. Remaining active rows (``delta >= delta_split``) use a single
       shared Gauss--Legendre grid strictly on the active sub-rectangle of
       patch ``j``, where early-stopping pivoted QR / ACA selects only
       ``r_far`` skeleton rows BEFORE basis contraction.
    4. The combined ``(n_close + r_far) x m_c`` skeleton matrix is
       recompressed in ``O(r^2 m_c)`` FLOPs into optimal Row-ID form.
    """
    assert op.sigma is not None
    surf = op.surface
    pts_j = surf.panel_nodes[j]
    q = surf.quad_order
    n_b = surf.n_b
    h_pair = max(float(surf.panel_widths[i]), float(surf.panel_widths[j]))
    pad = 0.08 * h_pair
    r_lim = op._r_supp + pad

    d_ij = np.linalg.norm(pts_i[:, None, :] - pts_j[None, :, :], axis=-1)
    row_cand = np.flatnonzero(np.min(d_ij, axis=1) <= r_lim).astype(np.int32)
    supp_cols = np.flatnonzero(np.min(d_ij, axis=0) <= r_lim).astype(np.int32)
    m_r = len(row_cand)
    if m_r == 0:
        empty = np.empty((0, 0), dtype=np.float64)
        return (
            CompressedBlock(
                target_patch=i,
                source_patch=j,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
                pair_kind=pair_kind,
            ),
            0,
            0,
        )

    x_sub = pts_i[row_cand]
    u_rc, v_rc, _, delta_rc = closest_point_on_patch_batch(
        x_sub, pts_j, surf.gl_x
    )

    # Split active target rows into very-close (sinh) and moderate (strip)
    delta_split = 0.20 if surf.metric_anisotropy <= 1.5 else 0.26
    close_loc = np.flatnonzero(delta_rc < delta_split)
    far_loc = np.flatnonzero(delta_rc >= delta_split)
    n_close = len(close_loc)
    n_far = len(far_loc)

    c_ker_short = 28 if op.spec.is_stokeslet else 18
    flops = 0

    # Active sub-rectangle [u_lo, u_hi] x [v_lo, v_hi] on source patch P_j
    h_j = float(surf.panel_widths[j])
    pad_uv = min(
        0.65,
        max(0.35, 3.0 * op.sigma / max(h_j, 1e-12), 2.0 / q),
    )
    if len(supp_cols) > 0:
        u_col = u_nod[supp_cols]
        v_col = v_nod[supp_cols]
        u_lo = max(-1.0, float(np.min(u_col)) - pad_uv)
        u_hi = min(1.0, float(np.max(u_col)) + pad_uv)
        v_lo = max(-1.0, float(np.min(v_col)) - pad_uv)
        v_hi = min(1.0, float(np.max(v_col)) + pad_uv)
    else:
        u_lo, u_hi, v_lo, v_hi = -1.0, 1.0, -1.0, 1.0

    # A. Evaluate very-close rows DIRECTLY on purely real G_short over the
    # active sub-rectangle via separable 1D sinh BLAS (zero M_long cost!)
    w_close: np.ndarray | None = None
    if n_close > 0:
        y_mat = np.ascontiguousarray(pts_j.reshape(q, q * 3))
        if op.spec.is_stokeslet:
            w_close = np.empty((6, n_close, n_b), dtype=np.float64)
        else:
            w_close = np.empty((n_close, n_b), dtype=np.float64)

        for loc_k, idx in enumerate(close_loc):
            d_ref = max(float(delta_rc[idx]), 1e-6)
            row_val, n_q, c_fl = _eval_separable_sinh_row(
                x_sub[idx],
                y_mat,
                surf.gl_x,
                float(u_rc[idx]),
                float(v_rc[idx]),
                d_ref,
                op.spec,
                part="short",
                sigma=op.sigma,
                n_pts=op._n_sinh_n,
                panel_width=op._sinh_pw,
                u_bounds=(u_lo, u_hi),
                v_bounds=(v_lo, v_hi),
            )
            flops += n_q * c_ker_short + c_fl
            if op.spec.is_stokeslet:
                assert w_close is not None
                w_close[:, loc_k, :] = row_val
            else:
                assert w_close is not None
                w_close[loc_k, :] = row_val

    # B. Evaluate far active rows via Active-Strip Proxy-Ring Row-ID
    r_far = 0
    sk_far = np.empty(0, dtype=np.int32)
    rest_far = np.empty(0, dtype=np.int32)
    t_far = np.empty((0, 0), dtype=np.float64)
    w_sk_far: np.ndarray | None = None

    if n_far > 0:
        bw_s = 2.65 if op.config.tol <= 5e-10 else 2.40
        aniso_cap = min(surf.metric_anisotropy, 2.2)
        span_u_phys = 0.5 * (u_hi - u_lo) * h_j * aniso_cap
        span_v_phys = 0.5 * (v_hi - v_lo) * h_j * aniso_cap
        nu_s = max(q + 2, math.ceil(bw_s * span_u_phys / op.sigma))
        nv_s = max(q + 2, math.ceil(bw_s * span_v_phys / op.sigma))
        nu_s = min(nu_s, op._q_up)
        nv_s = min(nv_s, op._q_up)

        gxu, gwu = _cached_leggauss(nu_s)
        gxv, gwv = _cached_leggauss(nv_s)
        us = 0.5 * (u_lo + u_hi) + 0.5 * (u_hi - u_lo) * gxu
        wus = 0.5 * (u_hi - u_lo) * gwu
        vs = 0.5 * (v_lo + v_hi) + 0.5 * (v_hi - v_lo) * gxv
        wvs = 0.5 * (v_hi - v_lo) * gwv
        lu_1d, du_1d = lagrange_1d_val_deriv(surf.gl_x, us)
        lv_1d, dv_1d = lagrange_1d_val_deriv(surf.gl_x, vs)
        y_mat_s = np.ascontiguousarray(pts_j.reshape(q, q * 3))
        tl_s = (lu_1d @ y_mat_s).reshape(nu_s, q, 3).transpose(0, 2, 1)
        tdu_s = (du_1d @ y_mat_s).reshape(nu_s, q, 3).transpose(0, 2, 1)
        pts_2d = (tl_s @ lv_1d.T).transpose(0, 2, 1)
        dyu_2d = (tdu_s @ lv_1d.T).transpose(0, 2, 1)
        dyv_2d = (tl_s @ dv_1d.T).transpose(0, 2, 1)
        cr_s = np.cross(dyu_2d, dyv_2d)
        jac_2d = np.linalg.norm(cr_s, axis=-1)
        nrm_2d = cr_s / np.maximum(jac_2d[..., None], 1e-30)
        pts_s = pts_2d.reshape(-1, 3)
        nrm_s = nrm_2d.reshape(-1, 3)
        w_s = (jac_2d * (wus[:, None] * wvs[None, :])).ravel()

        x_far = x_sub[far_loc]
        d_fs = np.linalg.norm(
            x_far[:, None, :] - pts_s[None, :, :], axis=-1
        )
        keep_s = np.min(d_fs, axis=0) <= op._r_supp + 0.04 * h_pair
        if np.any(keep_s):
            pts_s = pts_s[keep_s]
            nrm_s = nrm_s[keep_s]
            w_s = w_s[keep_s]
            keep_idx = np.flatnonzero(keep_s)
            iu_k = keep_idx // nv_s
            iv_k = keep_idx % nv_s
            l2d_s = (lu_1d[iu_k, :, None] * lv_1d[iv_k, None, :]).reshape(
                len(pts_s), n_b
            )
            n_s = len(pts_s)
            diff_fs = x_far[:, None, :] - pts_s[None, :, :]
            k_far = eval_windowed_kernel(
                diff_fs,
                nrm_s[None, :, :] if op.spec.is_double else None,
                op.spec,
                part="short",
                sigma=op.sigma,
            )
            flops += n_far * n_s * c_ker_short

            if op.spec.is_stokeslet:
                k_far_w = k_far * w_s[None, None, :]
                proxy_mat = np.transpose(k_far_w, (1, 0, 2)).reshape(
                    n_far, 6 * n_s
                )
                sk_far, rest_far, t_far, qr_fl = _early_stop_row_id_proxy(
                    proxy_mat, 0.15 * op.config.tol, ref_nrm
                )
                flops += qr_fl
                r_far = len(sk_far)
                if r_far > 0:
                    w_sk_far = k_far_w[:, sk_far, :] @ l2d_s
                    flops += 2 * 6 * r_far * n_s * n_b
            else:
                k_far_w = k_far * w_s[None, :]
                sk_far, rest_far, t_far, qr_fl = _early_stop_row_id_proxy(
                    k_far_w, 0.20 * op.config.tol, ref_nrm
                )
                flops += qr_fl
                r_far = len(sk_far)
                if r_far > 0:
                    w_sk_far = k_far_w[sk_far] @ l2d_s
                    flops += 2 * r_far * n_s * n_b

    r_skel = n_close + r_far
    if r_skel == 0:
        empty = np.empty((0, 0), dtype=np.float64)
        return (
            CompressedBlock(
                target_patch=i,
                source_patch=j,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
            ),
            int(flops),
            0,
        )

    # C. Assemble factored P_left @ W_skel, prune negligible cols/rows,
    # and recompress in O(r^2 m_c)
    p_node = np.zeros((m_r, r_skel), dtype=np.float64)
    if n_close > 0:
        p_node[close_loc, np.arange(n_close)] = 1.0
    if r_far > 0:
        p_node[far_loc[sk_far], n_close + np.arange(r_far)] = 1.0
        if len(rest_far) > 0:
            p_node[far_loc[rest_far], n_close:] = t_far

    prune_tol = 0.1 * op.config.tol * ref_nrm
    if op.spec.is_stokeslet:
        w_6 = np.empty((6, r_skel, n_b), dtype=np.float64)
        if n_close > 0:
            assert w_close is not None
            w_6[:, :n_close, :] = w_close
        if r_far > 0:
            assert w_sk_far is not None
            w_6[:, n_close:, :] = w_sk_far
        c_norms = np.sqrt(np.sum(w_6 * w_6, axis=(0, 1)))
        keep_c = c_norms > prune_tol
        act_c = np.flatnonzero(keep_c).astype(np.int32)
        m_c = len(act_c)
        if m_c == 0:
            empty = np.empty((0, 0), dtype=np.float64)
            return (
                CompressedBlock(
                    target_patch=i,
                    source_patch=j,
                    row_idx=np.empty(0, dtype=np.int32),
                    col_idx=np.empty(0, dtype=np.int32),
                    u_factor=empty,
                    v_factor=None,
                    rank=0,
                    is_dense_active=True,
                ),
                int(flops),
                r_skel,
            )
        w_6 = w_6[:, :, keep_c]
        # Prune negligible target rows in O(m_r * r_skel^2) via 6-channel R
        w_flat = np.transpose(w_6, (1, 0, 2)).reshape(r_skel, 6 * m_c)
        r_w6 = cast("tuple[np.ndarray]", sla.qr(w_flat.T, mode="r"))[0]
        p_row_norms = np.linalg.norm(p_node @ r_w6.T, axis=1)
        keep_r = p_row_norms > prune_tol
        act_r = row_cand[keep_r]
        m_r_act = len(act_r)
        if m_r_act == 0:
            empty = np.empty((0, 0), dtype=np.float64)
            return (
                CompressedBlock(
                    target_patch=i,
                    source_patch=j,
                    row_idx=np.empty(0, dtype=np.int32),
                    col_idx=np.empty(0, dtype=np.int32),
                    u_factor=empty,
                    v_factor=None,
                    rank=0,
                    is_dense_active=True,
                ),
                int(flops),
                r_skel,
            )
        # Exploit block-diagonal structure P_3 = kron(I_3, P_node):
        # QR(P_3) = (kron(I_3, Q_n), kron(I_3, R_n)) -> 9x fewer QR FLOPs!
        p_act = p_node[keep_r]
        q_n, r_n = cast(
            "tuple[np.ndarray, np.ndarray]",
            sla.qr(p_act, mode="economic"),
        )
        k_n = r_n.shape[0]
        flops += 2 * m_r_act * r_skel * r_skel
        # Core = kron(I_3, R_n) @ W_3 (3*k_n x 3*m_c)
        rw_6 = np.empty((6, k_n, m_c), dtype=np.float64)
        for comp in range(6):
            rw_6[comp] = r_n @ w_6[comp]
        flops += 2 * 6 * k_n * r_skel * m_c
        core = np.empty((3 * k_n, 3 * m_c), dtype=np.float64)
        core[0:k_n, 0:m_c] = rw_6[0]
        core[0:k_n, m_c : 2 * m_c] = rw_6[1]
        core[0:k_n, 2 * m_c : 3 * m_c] = rw_6[2]
        core[k_n : 2 * k_n, 0:m_c] = rw_6[1]
        core[k_n : 2 * k_n, m_c : 2 * m_c] = rw_6[3]
        core[k_n : 2 * k_n, 2 * m_c : 3 * m_c] = rw_6[4]
        core[2 * k_n : 3 * k_n, 0:m_c] = rw_6[2]
        core[2 * k_n : 3 * k_n, m_c : 2 * m_c] = rw_6[4]
        core[2 * k_n : 3 * k_n, 2 * m_c : 3 * m_c] = rw_6[5]

        u_c, sv, vh = np.linalg.svd(core, full_matrices=False)
        flops += 4 * (3 * k_n) * (3 * m_c) * min(3 * k_n, 3 * m_c)
        thresh = (0.35 * op.config.tol) * max(
            ref_nrm, float(sv[0]) if len(sv) else 0.0
        )
        rank = int(np.sum(sv > thresh))
        if rank == 0:
            empty = np.empty((0, 0), dtype=np.float64)
            return (
                CompressedBlock(
                    target_patch=i,
                    source_patch=j,
                    row_idx=np.empty(0, dtype=np.int32),
                    col_idx=np.empty(0, dtype=np.int32),
                    u_factor=empty,
                    v_factor=None,
                    rank=0,
                    is_dense_active=True,
                ),
                int(flops),
                r_skel,
            )
        # U_r = kron(I_3, Q_n) @ u_c[:, :rank]
        u_r = np.empty((3 * m_r_act, rank), dtype=np.float64)
        u_r[0:m_r_act] = q_n @ u_c[0:k_n, :rank]
        u_r[m_r_act : 2 * m_r_act] = q_n @ u_c[k_n : 2 * k_n, :rank]
        u_r[2 * m_r_act : 3 * m_r_act] = q_n @ u_c[2 * k_n : 3 * k_n, :rank]
        flops += 2 * 3 * m_r_act * k_n * rank
        sv_r = sv[:rank]
        vh_r = vh[:rank, :]
        dense_sz = 6 * m_r_act * m_c
        id_sz = (3 * m_r_act + 3 * m_c - rank) * rank
        if id_sz < dense_sz:
            rid = _svd_to_row_id(u_r, sv_r, vh_r)
            if rid is not None:
                sk_loc, rest_loc, t_interp, w_sk = rid
                return (
                    CompressedBlock(
                        target_patch=i,
                        source_patch=j,
                        row_idx=np.ascontiguousarray(act_r, dtype=np.int32),
                        col_idx=np.ascontiguousarray(act_c, dtype=np.int32),
                        u_factor=t_interp,
                        v_factor=w_sk,
                        rank=rank,
                        is_dense_active=False,
                        skel_rows=sk_loc,
                        rest_rows=rest_loc,
                        pair_kind=pair_kind,
                    ),
                    int(flops),
                    r_skel,
                )
        if (3 * m_r_act + 3 * m_c) * rank < dense_sz:
            return (
                CompressedBlock(
                    target_patch=i,
                    source_patch=j,
                    row_idx=np.ascontiguousarray(act_r, dtype=np.int32),
                    col_idx=np.ascontiguousarray(act_c, dtype=np.int32),
                    u_factor=np.ascontiguousarray(u_r * sv_r[None, :]),
                    v_factor=np.ascontiguousarray(vh_r),
                    rank=rank,
                    is_dense_active=False,
                    pair_kind=pair_kind,
                ),
                int(flops),
                r_skel,
            )
        mat_full = (u_r * sv_r[None, :]) @ vh_r
        m6 = np.empty((6, m_r_act, m_c), dtype=np.float64)
        m6[0] = mat_full[0:m_r_act, 0:m_c]
        m6[1] = mat_full[0:m_r_act, m_c : 2 * m_c]
        m6[2] = mat_full[0:m_r_act, 2 * m_c : 3 * m_c]
        m6[3] = mat_full[m_r_act : 2 * m_r_act, m_c : 2 * m_c]
        m6[4] = mat_full[m_r_act : 2 * m_r_act, 2 * m_c : 3 * m_c]
        m6[5] = mat_full[2 * m_r_act : 3 * m_r_act, 2 * m_c : 3 * m_c]
        return (
            CompressedBlock(
                target_patch=i,
                source_patch=j,
                row_idx=np.ascontiguousarray(act_r, dtype=np.int32),
                col_idx=np.ascontiguousarray(act_c, dtype=np.int32),
                u_factor=m6,
                v_factor=None,
                rank=rank,
                is_dense_active=True,
                pair_kind=pair_kind,
            ),
            int(flops),
            r_skel,
        )

    w_sk_all = np.empty((r_skel, n_b), dtype=np.float64)
    if n_close > 0:
        assert w_close is not None
        w_sk_all[:n_close, :] = w_close
    if r_far > 0:
        assert w_sk_far is not None
        w_sk_all[n_close:, :] = w_sk_far

    c_norms = np.linalg.norm(w_sk_all, axis=0)
    keep_c = c_norms > prune_tol
    act_c = np.flatnonzero(keep_c).astype(np.int32)
    if len(act_c) == 0:
        empty = np.empty((0, 0), dtype=np.float64)
        return (
            CompressedBlock(
                target_patch=i,
                source_patch=j,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
            ),
            int(flops),
            r_skel,
        )
    w_sk_sub = w_sk_all[:, keep_c]
    # Compute exact row norms in O(m_r * r_skel^2) without forming m_r x m_c
    r_w = cast("tuple[np.ndarray]", sla.qr(w_sk_sub.T, mode="r"))[0]
    p_row_norms = np.linalg.norm(p_node @ r_w.T, axis=1)
    keep_r = p_row_norms > prune_tol
    act_r = row_cand[keep_r]
    if len(act_r) == 0:
        empty = np.empty((0, 0), dtype=np.float64)
        return (
            CompressedBlock(
                target_patch=i,
                source_patch=j,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
            ),
            int(flops),
            r_skel,
        )

    blk, rec_fl = _recompress_factored_to_block(
        p_node[keep_r],
        w_sk_sub,
        act_r,
        act_c,
        target_patch=i,
        source_patch=j,
        tol=0.35 * op.config.tol,
        ref_norm=ref_nrm,
        is_stokeslet=False,
        pair_kind=pair_kind,
    )
    flops += rec_fl
    return blk, int(flops), r_skel


def _recompress_stokeslet_factored_impl(
    op: Any,
    p_node: np.ndarray,
    w_6: np.ndarray,
    act_r: np.ndarray,
    act_c: np.ndarray,
    *,
    target_patch: int,
    source_patch: int,
    ref_nrm: float,
    pair_kind: PairKind,
) -> tuple[CompressedBlock, int]:
    """Recompress 6-channel Stokeslet factored block with dense break-even."""
    m_r_act = len(act_r)
    m_c = len(act_c)
    r_skel = p_node.shape[1]
    if m_r_act == 0 or m_c == 0 or r_skel == 0:
        empty = np.empty((0, 0), dtype=np.float64)
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
                pair_kind=pair_kind,
            ),
            0,
        )
    q_n, r_n = cast(
        "tuple[np.ndarray, np.ndarray]",
        sla.qr(p_node, mode="economic"),
    )
    k_n = r_n.shape[0]
    flops = 2 * m_r_act * r_skel * r_skel
    rw_6 = np.empty((6, k_n, m_c), dtype=np.float64)
    for comp in range(6):
        rw_6[comp] = r_n @ w_6[comp]
    flops += 2 * 6 * k_n * r_skel * m_c
    core = np.empty((3 * k_n, 3 * m_c), dtype=np.float64)
    core[0:k_n, 0:m_c] = rw_6[0]
    core[0:k_n, m_c : 2 * m_c] = rw_6[1]
    core[0:k_n, 2 * m_c : 3 * m_c] = rw_6[2]
    core[k_n : 2 * k_n, 0:m_c] = rw_6[1]
    core[k_n : 2 * k_n, m_c : 2 * m_c] = rw_6[3]
    core[k_n : 2 * k_n, 2 * m_c : 3 * m_c] = rw_6[4]
    core[2 * k_n : 3 * k_n, 0:m_c] = rw_6[2]
    core[2 * k_n : 3 * k_n, m_c : 2 * m_c] = rw_6[4]
    core[2 * k_n : 3 * k_n, 2 * m_c : 3 * m_c] = rw_6[5]

    u_c, sv, vh = np.linalg.svd(core, full_matrices=False)
    flops += 4 * (3 * k_n) * (3 * m_c) * min(3 * k_n, 3 * m_c)
    thresh = (0.35 * op.config.tol) * max(
        ref_nrm, float(sv[0]) if len(sv) else 0.0
    )
    rank = int(np.sum(sv > thresh))
    if rank == 0:
        empty = np.empty((0, 0), dtype=np.float64)
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.empty(0, dtype=np.int32),
                col_idx=np.empty(0, dtype=np.int32),
                u_factor=empty,
                v_factor=None,
                rank=0,
                is_dense_active=True,
                pair_kind=pair_kind,
            ),
            int(flops),
        )
    u_r = np.empty((3 * m_r_act, rank), dtype=np.float64)
    u_r[0:m_r_act] = q_n @ u_c[0:k_n, :rank]
    u_r[m_r_act : 2 * m_r_act] = q_n @ u_c[k_n : 2 * k_n, :rank]
    u_r[2 * m_r_act : 3 * m_r_act] = q_n @ u_c[2 * k_n : 3 * k_n, :rank]
    flops += 2 * 3 * m_r_act * k_n * rank
    sv_r = sv[:rank]
    vh_r = vh[:rank, :]
    dense_sz = 6 * m_r_act * m_c
    id_sz = (3 * m_r_act + 3 * m_c - rank) * rank
    if id_sz < dense_sz:
        rid = _svd_to_row_id(u_r, sv_r, vh_r)
        if rid is not None:
            sk_loc, rest_loc, t_interp, w_sk = rid
            return (
                CompressedBlock(
                    target_patch=target_patch,
                    source_patch=source_patch,
                    row_idx=np.ascontiguousarray(act_r, dtype=np.int32),
                    col_idx=np.ascontiguousarray(act_c, dtype=np.int32),
                    u_factor=t_interp,
                    v_factor=w_sk,
                    rank=rank,
                    is_dense_active=False,
                    skel_rows=sk_loc,
                    rest_rows=rest_loc,
                    pair_kind=pair_kind,
                ),
                int(flops),
            )
    if (3 * m_r_act + 3 * m_c) * rank < dense_sz:
        return (
            CompressedBlock(
                target_patch=target_patch,
                source_patch=source_patch,
                row_idx=np.ascontiguousarray(act_r, dtype=np.int32),
                col_idx=np.ascontiguousarray(act_c, dtype=np.int32),
                u_factor=np.ascontiguousarray(u_r * sv_r[None, :]),
                v_factor=np.ascontiguousarray(vh_r),
                rank=rank,
                is_dense_active=False,
                pair_kind=pair_kind,
            ),
            int(flops),
        )
    mat_full = (u_r * sv_r[None, :]) @ vh_r
    m6 = np.empty((6, m_r_act, m_c), dtype=np.float64)
    m6[0] = mat_full[0:m_r_act, 0:m_c]
    m6[1] = mat_full[0:m_r_act, m_c : 2 * m_c]
    m6[2] = mat_full[0:m_r_act, 2 * m_c : 3 * m_c]
    m6[3] = mat_full[m_r_act : 2 * m_r_act, m_c : 2 * m_c]
    m6[4] = mat_full[m_r_act : 2 * m_r_act, 2 * m_c : 3 * m_c]
    m6[5] = mat_full[2 * m_r_act : 3 * m_r_act, 2 * m_c : 3 * m_c]
    return (
        CompressedBlock(
            target_patch=target_patch,
            source_patch=source_patch,
            row_idx=np.ascontiguousarray(act_r, dtype=np.int32),
            col_idx=np.ascontiguousarray(act_c, dtype=np.int32),
            u_factor=m6,
            v_factor=None,
            rank=rank,
            is_dense_active=True,
            pair_kind=pair_kind,
        ),
        int(flops),
    )
