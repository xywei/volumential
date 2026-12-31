# SPDX-License-Identifier: MIT
"""Unified full-kernel, Windowed-DMK, and dense-SVD touching-block builders."""

from __future__ import annotations

import math
from typing import Any, Literal, cast

import numpy as np
from scipy import linalg as sla

from volumential.fmm.compressed_bbq.compression import (
    CompressedBlock,
    _compress_dense_block_svd,
    _early_stop_row_id_proxy,
    _empty_block,
    _eval_separable_sinh_row,
    _finalize_svd_block,
    _recompress_factored_to_block,
    _sinh_1d_rule,
    _sym6_to_3x3,
)
from volumential.fmm.compressed_bbq.geometry import (
    _cached_leggauss,
    closest_point_on_patch_batch,
    eval_patch_tensor_grid,
)
from volumential.fmm.compressed_bbq.kernels import PairKind, eval_windowed_kernel


def _assemble_p_node(
    m_rows: int,
    close_loc: np.ndarray,
    far_loc: np.ndarray,
    sk_far: np.ndarray,
    rest_far: np.ndarray,
    t_far: np.ndarray,
    dtype: np.dtype[Any] | type,
) -> np.ndarray:
    """Assemble ``(m_rows, n_close + r_far)`` Row-ID interpolation matrix."""
    n_close, r_far = len(close_loc), len(sk_far)
    p_node = np.zeros((m_rows, n_close + r_far), dtype=dtype)
    if n_close > 0:
        p_node[close_loc, np.arange(n_close)] = 1.0
    if r_far > 0:
        p_node[far_loc[sk_far], n_close + np.arange(r_far)] = 1.0
        if len(rest_far) > 0:
            p_node[far_loc[rest_far], n_close:] = t_far
    return p_node


def _eval_sinh_rows_batch(
    op: Any,
    x_pts: np.ndarray,
    y_mat: np.ndarray,
    u_rc: np.ndarray,
    v_rc: np.ndarray,
    delta_rc: np.ndarray,
    part: Literal["full", "short"],
    sigma: float | None,
    c_ker: int,
    c_contr: int,
    *,
    u_bounds: tuple[float, float] = (-1.0, 1.0),
    v_bounds: tuple[float, float] = (-1.0, 1.0),
    dt: np.dtype[Any] | type = np.float64,
) -> tuple[np.ndarray, int]:
    """Evaluate a batch of target rows via separable 1D sinh-product BLAS."""
    n_rows, n_b = len(x_pts), op.surface.n_b
    out = (
        np.empty((6, n_rows, n_b), dtype=np.float64)
        if op.spec.is_stokeslet
        else np.empty((n_rows, n_b), dtype=dt)
    )
    flops = 0
    for k in range(n_rows):
        rv, n_q, c_fl = _eval_separable_sinh_row(
            x_pts[k],
            y_mat,
            op.surface.gl_x,
            float(u_rc[k]),
            float(v_rc[k]),
            max(float(delta_rc[k]), 1e-6),
            op.spec,
            part=part,
            sigma=sigma,
            n_pts=op._n_sinh_n,
            panel_width=op._sinh_pw,
            u_bounds=u_bounds,
            v_bounds=v_bounds,
        )
        flops += n_q * c_ker + (1 if op.spec.is_stokeslet else c_contr) * c_fl
        if op.spec.is_stokeslet:
            out[:, k, :] = rv
        else:
            out[k, :] = rv
    return out, flops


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
    """Recompress 6-channel Stokeslet factored block exploiting ``kron(I_3, P)``."""
    m_r, m_c, r_sk = len(act_r), len(act_c), p_node.shape[1]
    if m_r == 0 or m_c == 0 or r_sk == 0:
        return _empty_block(target_patch, source_patch, np.float64, pair_kind), 0
    q_n, r_n = cast("tuple[np.ndarray, np.ndarray]", sla.qr(p_node, mode="economic"))
    k_n = r_n.shape[0]
    rw_6 = np.stack([r_n @ w_6[c] for c in range(6)], axis=0)
    u_c, sv, vh = np.linalg.svd(_sym6_to_3x3(rw_6), full_matrices=False)
    flops = (
        2 * m_r * r_sk * r_sk
        + 12 * k_n * r_sk * m_c
        + 4 * (3 * k_n) * (3 * m_c) * min(3 * k_n, 3 * m_c)
    )
    rank = int(
        np.sum(
            sv
            > (0.35 * op.config.tol) * max(ref_nrm, float(sv[0]) if len(sv) else 0.0)
        )
    )
    if rank == 0:
        return _empty_block(target_patch, source_patch, np.float64, pair_kind), int(
            flops
        )
    u_r = np.vstack([q_n @ u_c[c * k_n : (c + 1) * k_n, :rank] for c in range(3)])
    flops += 6 * m_r * k_n * rank
    return _finalize_svd_block(
        u_r,
        sv[:rank],
        vh[:rank, :],
        act_r,
        act_c,
        target_patch=target_patch,
        source_patch=source_patch,
        is_stokeslet=True,
        pair_kind=pair_kind,
    ), int(flops)


def _eval_proxy_row_id(
    op: Any,
    pts_tgt: np.ndarray,
    pts_src: np.ndarray,
    nrm_src: np.ndarray,
    w_src: np.ndarray,
    *,
    part: Literal["full", "short"],
    sigma: float | None,
    tol_scale: float,
    ref_nrm: float,
    c_ker: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Evaluate weighted kernel on proxy grid and run early-stop Row-ID."""
    k_px = eval_windowed_kernel(
        pts_tgt[:, None, :] - pts_src[None, :, :],
        nrm_src[None, :, :] if op.spec.is_double else None,
        op.spec,
        part=part,
        sigma=sigma,
    )
    kw = k_px * (w_src[None, None, :] if op.spec.is_stokeslet else w_src[None, :])
    n_r, n_s = len(pts_tgt), len(pts_src)
    p_mat = (
        np.transpose(kw, (1, 0, 2)).reshape(n_r, 6 * n_s)
        if op.spec.is_stokeslet
        else kw
    )
    sk, rest, t_mat, qr_fl = _early_stop_row_id_proxy(
        p_mat, tol_scale * op.config.tol, ref_nrm
    )
    return kw, sk, rest, t_mat, n_r * n_s * c_ker + qr_fl


def _prune_and_recompress_w(
    op: Any,
    p_node: np.ndarray,
    w_sk: np.ndarray,
    row_cand: np.ndarray,
    *,
    i: int,
    j: int,
    ref_nrm: float,
    pair_kind: PairKind,
) -> tuple[CompressedBlock, int]:
    """Prune negligible columns/rows of ``P @ W`` and recompress into a block."""
    prune_tol = 0.1 * op.config.tol * ref_nrm
    is_st = op.spec.is_stokeslet
    keep_c = (
        np.sqrt(np.sum(w_sk * w_sk, axis=(0, 1))) > prune_tol
        if is_st
        else np.linalg.norm(w_sk, axis=0) > prune_tol
    )
    act_c = np.flatnonzero(keep_c).astype(np.int32)
    if len(act_c) == 0:
        return _empty_block(i, j, np.float64, pair_kind), 0
    w_sub = w_sk[:, :, keep_c] if is_st else w_sk[:, keep_c]
    w_mat = (
        np.transpose(w_sub, (1, 0, 2)).reshape(w_sub.shape[1], 6 * len(act_c)).T
        if is_st
        else w_sub.T
    )
    r_w = cast("tuple[np.ndarray]", sla.qr(w_mat, mode="r"))[0]
    keep_r = np.linalg.norm(p_node @ r_w.T, axis=1) > prune_tol
    act_r = row_cand[keep_r]
    if len(act_r) == 0:
        return _empty_block(i, j, np.float64, pair_kind), 0
    if is_st:
        return _recompress_stokeslet_factored_impl(
            op,
            p_node[keep_r],
            w_sub,
            act_r,
            act_c,
            target_patch=i,
            source_patch=j,
            ref_nrm=ref_nrm,
            pair_kind=pair_kind,
        )
    return _recompress_factored_to_block(
        p_node[keep_r],
        w_sub,
        act_r,
        act_c,
        target_patch=i,
        source_patch=j,
        tol=0.35 * op.config.tol,
        ref_norm=ref_nrm,
        is_stokeslet=False,
        pair_kind=pair_kind,
    )


def _build_touching_block_proxy_row_id_full_impl(
    op: Any,
    i: int,
    j: int,
    pts_i: np.ndarray,
    ref_nrm: float,
    *,
    pair_kind: PairKind = "edge_sharing",
) -> tuple[list[CompressedBlock], int, int]:
    """Build compressed full-kernel ``G_full`` near-patch block(s)."""
    surf, q, n_b = op.surface, op.surface.quad_order, op.surface.n_b
    pts_j = surf.panel_nodes[j]
    y_mat = np.ascontiguousarray(pts_j.reshape(q, q * 3))
    is_cplx = op.spec.is_complex and (not op.spec.is_stokeslet)
    dt = np.complex128 if is_cplx else np.float64
    c_contr = 2 if is_cplx else 1
    c_ker = 28 if op.spec.is_stokeslet else (24 if op.spec.is_complex else 18)
    all_idx = np.arange(n_b, dtype=np.int32)
    flops = 0

    # Fast path: smooth well-separated near_non_touching pair
    if pair_kind == "near_non_touching" and (j not in surf.touching_neighbors[i]):
        q_mid = q + (6 if op.config.tol <= 5e-8 else 4)
        gx, gw = _cached_leggauss(q_mid)
        pts_2d, nrm_2d, jac, lu_1d, _ = eval_patch_tensor_grid(
            y_mat, surf.gl_x, gx, gx
        )
        m_mid = q_mid * q_mid
        w_m = (jac * (gw[:, None] * gw[None, :])).ravel()
        kw, sk_loc, rest_loc, t_interp, px_fl = _eval_proxy_row_id(
            op,
            pts_i,
            pts_2d.reshape(m_mid, 3),
            nrm_2d.reshape(m_mid, 3),
            w_m,
            part="full",
            sigma=None,
            tol_scale=0.15,
            ref_nrm=ref_nrm,
            c_ker=c_ker,
        )
        flops += px_fl
        r_sk = len(sk_loc)
        if r_sk == 0:
            return [], int(flops), 0
        p_node = _assemble_p_node(
            n_b,
            np.empty(0, dtype=np.int32),
            all_idx,
            sk_loc,
            rest_loc,
            t_interp,
            np.float64 if op.spec.is_stokeslet else dt,
        )
        if op.spec.is_stokeslet:
            tmp = np.einsum(
                "ai,csij->csaj",
                lu_1d.T,
                kw[:, sk_loc, :].reshape(6, r_sk, q_mid, q_mid),
            )
            w_6 = np.einsum("csaj,jb->csab", tmp, lu_1d).reshape(6, r_sk, n_b)
            flops += 12 * r_sk * q * q_mid * (q_mid + q)
            blk, rec_fl = op._recompress_stokeslet_factored(
                p_node,
                w_6,
                all_idx,
                all_idx,
                target_patch=i,
                source_patch=j,
                ref_nrm=ref_nrm,
                pair_kind=pair_kind,
            )
        else:
            tmp = np.einsum(
                "ai,sij->saj", lu_1d.T, kw[sk_loc].reshape(r_sk, q_mid, q_mid)
            )
            w_sk = np.einsum("saj,jb->sab", tmp, lu_1d).reshape(r_sk, n_b)
            flops += 2 * c_contr * r_sk * q * q_mid * (q_mid + q)
            blk, rec_fl = _recompress_factored_to_block(
                p_node,
                w_sk,
                all_idx,
                all_idx,
                target_patch=i,
                source_patch=j,
                tol=0.35 * op.config.tol,
                ref_norm=ref_nrm,
                is_stokeslet=False,
                pair_kind=pair_kind,
            )
        return ([blk] if blk.rank > 0 else []), int(flops + rec_fl), r_sk

    # Touching pair: close rows via sinh, far rows via seam-graded proxy Row-ID
    u_rc, v_rc, _, delta_rc = closest_point_on_patch_batch(pts_i, pts_j, surf.gl_x)
    delta_split = 0.32 if surf.metric_anisotropy <= 1.5 else 0.36
    close_loc, far_loc = (
        np.flatnonzero(delta_rc < delta_split),
        np.flatnonzero(delta_rc >= delta_split),
    )
    n_close, n_far = len(close_loc), len(far_loc)
    sk_far, rest_far, t_far = (
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty((0, 0), dtype=dt),
    )

    if n_far > 0:
        u_near = u_rc[close_loc] if n_close > 0 else u_rc
        v_near = v_rc[close_loc] if n_close > 0 else v_rc
        n_px_sinh = 8 if op.config.tol <= 5e-8 else 7
        n_px_gl = max(q + (4 if op.config.tol <= 5e-8 else 3), 12)
        us, wus = (
            _sinh_1d_rule(
                float(np.median(u_near)), 0.22, n_pts=n_px_sinh, panel_width=1.8
            )
            if float(np.ptp(u_near)) < 0.65
            else _cached_leggauss(n_px_gl)
        )
        vs, wvs = (
            _sinh_1d_rule(
                float(np.median(v_near)), 0.22, n_pts=n_px_sinh, panel_width=1.8
            )
            if float(np.ptp(v_near)) < 0.65
            else _cached_leggauss(n_px_gl)
        )
        pts_p2, nrm_p2, jac_p, _, _ = eval_patch_tensor_grid(
            y_mat, surf.gl_x, us, vs
        )
        pts_p, nrm_p, w_p = (
            pts_p2.reshape(-1, 3),
            nrm_p2.reshape(-1, 3),
            (jac_p * (wus[:, None] * wvs[None, :])).ravel(),
        )
        _, sk_far, rest_far, t_far, px_fl = _eval_proxy_row_id(
            op,
            pts_i[far_loc],
            pts_p,
            nrm_p,
            w_p,
            part="full",
            sigma=None,
            tol_scale=0.05,
            ref_nrm=ref_nrm,
            c_ker=c_ker,
        )
        flops += px_fl

    r_far = len(sk_far)
    eval_rows = (
        np.concatenate([close_loc, far_loc[sk_far]]) if r_far > 0 else close_loc
    )
    r_skel = len(eval_rows)
    if r_skel == 0:
        return [], int(flops), 0
    w_sk_all, row_fl = _eval_sinh_rows_batch(
        op,
        pts_i[eval_rows],
        y_mat,
        u_rc[eval_rows],
        v_rc[eval_rows],
        delta_rc[eval_rows],
        "full",
        None,
        c_ker,
        c_contr,
        dt=dt,
    )
    flops += row_fl
    p_node = _assemble_p_node(
        n_b,
        close_loc,
        far_loc,
        sk_far,
        rest_far,
        t_far,
        np.float64 if op.spec.is_stokeslet else dt,
    )

    if op.spec.is_stokeslet:
        if r_skel > int(0.65 * n_b):
            m6 = np.stack([p_node @ w_sk_all[c] for c in range(6)], axis=0)
            blk = CompressedBlock(
                i,
                j,
                all_idx,
                all_idx,
                m6,
                None,
                min(3 * r_skel, 3 * n_b),
                True,
                pair_kind=pair_kind,
            )
            return [blk], int(flops + 12 * n_b * r_skel * n_b), r_skel
        blk, rec_fl = op._recompress_stokeslet_factored(
            p_node,
            w_sk_all,
            all_idx,
            all_idx,
            target_patch=i,
            source_patch=j,
            ref_nrm=ref_nrm,
            pair_kind=pair_kind,
        )
        return ([blk] if blk.rank > 0 else []), int(flops + rec_fl), r_skel

    blk_single, rec_fl = _recompress_factored_to_block(
        p_node,
        w_sk_all,
        all_idx,
        all_idx,
        target_patch=i,
        source_patch=j,
        tol=0.35 * op.config.tol,
        ref_norm=ref_nrm,
        is_stokeslet=False,
        pair_kind=pair_kind,
    )
    flops += rec_fl

    if (
        op.config.seam_strip_split
        and pair_kind == "edge_sharing"
        and n_close > 0
        and n_far > 0
    ):
        _, _, _, delta_cc = closest_point_on_patch_batch(pts_j, pts_i, surf.gl_x)
        c_close, c_far = (
            np.flatnonzero(delta_cc < delta_split).astype(np.int32),
            np.flatnonzero(delta_cc >= delta_split).astype(np.int32),
        )
        if len(c_close) > 0 and len(c_far) > 0:
            if r_far > 0:
                b_far, f1 = _recompress_factored_to_block(
                    p_node[far_loc, n_close:],
                    w_sk_all[n_close:, :],
                    far_loc.astype(np.int32),
                    all_idx,
                    target_patch=i,
                    source_patch=j,
                    tol=0.35 * op.config.tol,
                    ref_norm=ref_nrm,
                    is_stokeslet=False,
                    pair_kind=pair_kind,
                )
            else:
                b_far, f1 = _empty_block(i, j, dt, pair_kind), 0
            b_cf, f2 = _compress_dense_block_svd(
                w_sk_all[:n_close, c_far],
                close_loc.astype(np.int32),
                c_far,
                target_patch=i,
                source_patch=j,
                tol=0.35 * op.config.tol,
                ref_norm=ref_nrm,
                is_stokeslet=False,
                pair_kind=pair_kind,
            )
            b_cc, f3 = _compress_dense_block_svd(
                w_sk_all[:n_close, c_close],
                close_loc.astype(np.int32),
                c_close,
                target_patch=i,
                source_patch=j,
                tol=0.35 * op.config.tol,
                ref_norm=ref_nrm,
                is_stokeslet=False,
                pair_kind=pair_kind,
            )
            flops += f1 + f2 + f3
            strip_blks = [b for b in (b_far, b_cf, b_cc) if b.rank > 0]
            if (
                sum(b.storage_scalars for b in strip_blks)
                < blk_single.storage_scalars
            ):
                return strip_blks, int(flops), r_skel
    return ([blk_single] if blk_single.rank > 0 else []), int(flops), r_skel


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
    """Build touching block via Active-Strip Proxy-Ring Row-ID (windowed DMK)."""
    assert op.sigma is not None
    surf, q, n_b = op.surface, op.surface.quad_order, op.surface.n_b
    pts_j = surf.panel_nodes[j]
    h_pair = max(float(surf.panel_widths[i]), float(surf.panel_widths[j]))
    r_lim = op._r_supp + 0.08 * h_pair
    d_ij = np.linalg.norm(pts_i[:, None, :] - pts_j[None, :, :], axis=-1)
    row_cand = np.flatnonzero(np.min(d_ij, axis=1) <= r_lim).astype(np.int32)
    supp_cols = np.flatnonzero(np.min(d_ij, axis=0) <= r_lim).astype(np.int32)
    m_r = len(row_cand)
    if m_r == 0:
        return _empty_block(i, j, np.float64, pair_kind), 0, 0

    x_sub = pts_i[row_cand]
    u_rc, v_rc, _, delta_rc = closest_point_on_patch_batch(x_sub, pts_j, surf.gl_x)
    delta_split = 0.20 if surf.metric_anisotropy <= 1.5 else 0.26
    close_loc, far_loc = (
        np.flatnonzero(delta_rc < delta_split),
        np.flatnonzero(delta_rc >= delta_split),
    )
    n_close, n_far = len(close_loc), len(far_loc)
    c_ker, flops = (28 if op.spec.is_stokeslet else 18), 0

    h_j = float(surf.panel_widths[j])
    pad_uv = min(0.65, max(0.35, 3.0 * op.sigma / max(h_j, 1e-12), 2.0 / q))
    if len(supp_cols) > 0:
        u_lo, u_hi = (
            max(-1.0, float(np.min(u_nod[supp_cols])) - pad_uv),
            min(1.0, float(np.max(u_nod[supp_cols])) + pad_uv),
        )
        v_lo, v_hi = (
            max(-1.0, float(np.min(v_nod[supp_cols])) - pad_uv),
            min(1.0, float(np.max(v_nod[supp_cols])) + pad_uv),
        )
    else:
        u_lo, u_hi, v_lo, v_hi = -1.0, 1.0, -1.0, 1.0

    y_mat = np.ascontiguousarray(pts_j.reshape(q, q * 3))
    w_close: np.ndarray | None = None
    if n_close > 0:
        w_close, c_fl = _eval_sinh_rows_batch(
            op,
            x_sub[close_loc],
            y_mat,
            u_rc[close_loc],
            v_rc[close_loc],
            delta_rc[close_loc],
            "short",
            op.sigma,
            c_ker,
            1,
            u_bounds=(u_lo, u_hi),
            v_bounds=(v_lo, v_hi),
        )
        flops += c_fl

    sk_far, rest_far, t_far = (
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
        np.empty((0, 0), dtype=np.float64),
    )
    w_sk_far: np.ndarray | None = None
    if n_far > 0:
        bw_s = 2.65 if op.config.tol <= 5e-10 else 2.40
        aniso_cap = min(surf.metric_anisotropy, 2.2)
        nu_s = min(
            max(
                q + 2,
                math.ceil(bw_s * 0.5 * (u_hi - u_lo) * h_j * aniso_cap / op.sigma),
            ),
            op._q_up,
        )
        nv_s = min(
            max(
                q + 2,
                math.ceil(bw_s * 0.5 * (v_hi - v_lo) * h_j * aniso_cap / op.sigma),
            ),
            op._q_up,
        )
        gxu, gwu = _cached_leggauss(nu_s)
        gxv, gwv = _cached_leggauss(nv_s)
        us, wus = (
            0.5 * (u_lo + u_hi) + 0.5 * (u_hi - u_lo) * gxu,
            0.5 * (u_hi - u_lo) * gwu,
        )
        vs, wvs = (
            0.5 * (v_lo + v_hi) + 0.5 * (v_hi - v_lo) * gxv,
            0.5 * (v_hi - v_lo) * gwv,
        )
        pts_2d, nrm_2d, jac_2d, lu_1d, lv_1d = eval_patch_tensor_grid(
            y_mat, surf.gl_x, us, vs
        )
        pts_s, nrm_s, w_s = (
            pts_2d.reshape(-1, 3),
            nrm_2d.reshape(-1, 3),
            (jac_2d * (wus[:, None] * wvs[None, :])).ravel(),
        )
        x_far = x_sub[far_loc]
        keep_s = (
            np.min(
                np.linalg.norm(x_far[:, None, :] - pts_s[None, :, :], axis=-1),
                axis=0,
            )
            <= op._r_supp + 0.04 * h_pair
        )
        if np.any(keep_s):
            keep_idx = np.flatnonzero(keep_s)
            pts_s, nrm_s, w_s = pts_s[keep_s], nrm_s[keep_s], w_s[keep_s]
            l2d_s = (
                lu_1d[keep_idx // nv_s, :, None] * lv_1d[keep_idx % nv_s, None, :]
            ).reshape(len(pts_s), n_b)
            kw, sk_far, rest_far, t_far, px_fl = _eval_proxy_row_id(
                op,
                x_far,
                pts_s,
                nrm_s,
                w_s,
                part="short",
                sigma=op.sigma,
                tol_scale=(0.15 if op.spec.is_stokeslet else 0.20),
                ref_nrm=ref_nrm,
                c_ker=c_ker,
            )
            flops += px_fl
            if len(sk_far) > 0:
                w_sk_far = (
                    kw[:, sk_far, :] if op.spec.is_stokeslet else kw[sk_far]
                ) @ l2d_s
                flops += (
                    2
                    * (6 if op.spec.is_stokeslet else 1)
                    * len(sk_far)
                    * len(pts_s)
                    * n_b
                )

    r_far, r_skel = len(sk_far), n_close + len(sk_far)
    if r_skel == 0:
        return _empty_block(i, j, np.float64, pair_kind), int(flops), 0
    p_node = _assemble_p_node(
        m_r, close_loc, far_loc, sk_far, rest_far, t_far, np.float64
    )
    w_all = (
        np.empty((6, r_skel, n_b), dtype=np.float64)
        if op.spec.is_stokeslet
        else np.empty((r_skel, n_b), dtype=np.float64)
    )
    if n_close > 0:
        assert w_close is not None
        if op.spec.is_stokeslet:
            w_all[:, :n_close, :] = w_close
        else:
            w_all[:n_close, :] = w_close
    if r_far > 0:
        assert w_sk_far is not None
        if op.spec.is_stokeslet:
            w_all[:, n_close:, :] = w_sk_far
        else:
            w_all[n_close:, :] = w_sk_far
    blk, rec_fl = _prune_and_recompress_w(
        op, p_node, w_all, row_cand, i=i, j=j, ref_nrm=ref_nrm, pair_kind=pair_kind
    )
    return blk, int(flops + rec_fl), r_skel


def _build_touching_block_full_dense_svd_impl(
    op: Any,
    i: int,
    j: int,
    pts_i: np.ndarray,
    ref_nrm: float,
    *,
    pair_kind: PairKind = "edge_sharing",
) -> tuple[CompressedBlock, int, int]:
    """Baseline assembling all active rows before full dense SVD."""
    surf, q, n_b = op.surface, op.surface.quad_order, op.surface.n_b
    pts_j = surf.panel_nodes[j]
    h_pair = max(float(surf.panel_widths[i]), float(surf.panel_widths[j]))
    if op.config.windowed_dmk:
        d_ij = np.linalg.norm(pts_i[:, None, :] - pts_j[None, :, :], axis=-1)
        row_cand = np.flatnonzero(
            np.min(d_ij, axis=1) <= op._r_supp + 0.08 * h_pair
        ).astype(np.int32)
    else:
        row_cand = np.arange(n_b, dtype=np.int32)
    m_r = len(row_cand)
    if m_r == 0:
        return _empty_block(i, j, np.float64, pair_kind), 0, 0

    x_sub = pts_i[row_cand]
    u_rc, v_rc, _, delta_rc = closest_point_on_patch_batch(x_sub, pts_j, surf.gl_x)
    y_mat = np.ascontiguousarray(pts_j.reshape(q, q * 3))
    is_cplx = op.spec.is_complex and (not op.config.windowed_dmk)
    n_ch = 6 if op.spec.is_stokeslet else 1
    c_ker = 28 if op.spec.is_stokeslet else (24 if op.spec.is_complex else 18)
    dt = np.complex128 if is_cplx else np.float64
    mat_rows = (
        np.zeros((6, m_r, n_b), dtype=np.float64)
        if op.spec.is_stokeslet
        else np.zeros((m_r, n_b), dtype=dt)
    )
    flops, m_long = 0, None

    if op.config.windowed_dmk:
        assert (
            op.sigma is not None
            and op._up_nodes is not None
            and op._up_normals is not None
            and op._up_weights is not None
            and op._up_l2d is not None
        )
        up_pts, up_w = op._up_nodes[j], op._up_weights[j]
        k_l = eval_windowed_kernel(
            x_sub[:, None, :] - up_pts[None, :, :],
            op._up_normals[j][None, :, :] if op.spec.is_double else None,
            op.spec,
            part="long",
            sigma=op.sigma,
        )
        flops += m_r * len(up_pts) * (c_ker + 2 * n_ch * n_b)
        m_long = (
            k_l * (up_w[None, None, :] if op.spec.is_stokeslet else up_w[None, :])
        ) @ op._up_l2d

    for idx in range(m_r):
        rv, n_q, _ = _eval_separable_sinh_row(
            x_sub[idx],
            y_mat,
            surf.gl_x,
            float(u_rc[idx]),
            float(v_rc[idx]),
            max(float(delta_rc[idx]), 1e-6),
            op.spec,
            part="full",
            sigma=None,
            n_pts=op._n_sinh_n,
            panel_width=op._sinh_pw,
        )
        flops += n_q * (c_ker + 2 * n_ch * n_b)
        if m_long is not None:
            if op.spec.is_stokeslet:
                mat_rows[:, idx, :] = rv - m_long[:, idx, :]
            else:
                vd = rv - m_long[idx]
                mat_rows[idx, :] = np.real(vd) if np.iscomplexobj(vd) else vd
        elif op.spec.is_stokeslet:
            mat_rows[:, idx, :] = rv
        else:
            mat_rows[idx, :] = rv

    prune_tol = 0.1 * op.config.tol * ref_nrm
    if op.spec.is_stokeslet:
        keep_r = np.sqrt(np.sum(mat_rows * mat_rows, axis=(0, 2))) > prune_tol
        keep_c = np.sqrt(np.sum(mat_rows * mat_rows, axis=(0, 1))) > prune_tol
        sub = mat_rows[:, keep_r, :][:, :, keep_c]
    else:
        keep_r = np.linalg.norm(mat_rows, axis=1) > prune_tol
        keep_c = np.linalg.norm(mat_rows, axis=0) > prune_tol
        sub = mat_rows[np.ix_(keep_r, keep_c)]
    blk, svd_fl = _compress_dense_block_svd(
        sub,
        row_cand[keep_r],
        np.flatnonzero(keep_c).astype(np.int32),
        target_patch=i,
        source_patch=j,
        tol=0.35 * op.config.tol,
        ref_norm=ref_nrm,
        is_stokeslet=op.spec.is_stokeslet,
        pair_kind=pair_kind,
    )
    return blk, int(flops + svd_fl), m_r
