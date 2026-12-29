# SPDX-License-Identifier: MIT
"""Full-kernel proxy-ring Row-ID and dense-SVD touching-block builders."""

from __future__ import annotations

from typing import Any

import numpy as np

from volumential.fmm.compressed_bbq.compression import (
    CompressedBlock,
    _compress_dense_block_svd,
    _early_stop_row_id_proxy,
    _eval_separable_sinh_row,
    _recompress_factored_to_block,
    _sinh_1d_rule,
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


def _build_touching_block_proxy_row_id_full_impl(
    op: Any,
    i: int,
    j: int,
    pts_i: np.ndarray,
    ref_nrm: float,
    *,
    pair_kind: PairKind = "edge_sharing",
) -> tuple[list[CompressedBlock], int, int]:
    """Build compressed full-kernel ``G_full`` near-patch block(s).

    Used when ``windowed_dmk=False`` and ``setup_mode="proxy_row_id"``:

    - For ``near_non_touching`` pairs, evaluates :math:`G_{\\mathrm{full}}`
      on a smooth shared ``(q_mid x q_mid)`` Gauss--Legendre grid, selects
      only ``r_far`` skeleton rows via early-stopping Row-ID, and contracts
      those skeleton rows separably in :math:`O(r q q_{\\mathrm{mid}}^2)`.
    - For ``edge_sharing`` and ``vertex_sharing`` pairs, evaluates very
      close rows via separable 1D sinh-product BLAS, selects skeleton rows
      among remaining rows using a seam/corner-graded proxy grid on patch
      ``j``, evaluates only those selected skeleton rows via separable sinh
      quadrature, and recompresses with exact dense break-even fallback
      (plus optional 2x2 seam-strip splitting on edge-sharing pairs when
      ``seam_strip_split=True``).
    """
    surf = op.surface
    pts_j = surf.panel_nodes[j]
    q = surf.quad_order
    n_b = surf.n_b
    y_mat = np.ascontiguousarray(pts_j.reshape(q, q * 3))
    is_cplx = op.spec.is_complex and (not op.spec.is_stokeslet)
    dt = np.complex128 if is_cplx else np.float64
    # Real 1D Lagrange basis multiplying complex kernel = 2x real FLOPs
    c_contr = 2 if is_cplx else 1
    c_ker = (
        28
        if op.spec.is_stokeslet
        else (24 if op.spec.is_complex else 18)
    )
    all_idx = np.arange(n_b, dtype=np.int32)
    flops = 0

    # Fast path 1: well-separated smooth near_non_touching pair
    # (disjoint small-gap pairs in touching_neighbors still use close-row sinh!)
    if pair_kind == "near_non_touching" and (
        j not in surf.touching_neighbors[i]
    ):
        q_mid = q + (6 if op.config.tol <= 5e-8 else 4)
        gx, gw = _cached_leggauss(q_mid)
        lu_1d, du_1d = lagrange_1d_val_deriv(surf.gl_x, gx)
        tl = (lu_1d @ y_mat).reshape(q_mid, q, 3).transpose(0, 2, 1)
        tdu = (du_1d @ y_mat).reshape(q_mid, q, 3).transpose(0, 2, 1)
        pts_2d = (tl @ lu_1d.T).transpose(0, 2, 1)
        dyu = (tdu @ lu_1d.T).transpose(0, 2, 1)
        dyv = (tl @ du_1d.T).transpose(0, 2, 1)
        cr = np.cross(dyu, dyv)
        jac = np.linalg.norm(cr, axis=-1)
        nrm_2d = cr / np.maximum(jac[..., None], 1e-30)
        w2d = jac * (gw[:, None] * gw[None, :])
        m_mid = q_mid * q_mid
        pts_m = pts_2d.reshape(m_mid, 3)
        nrm_m = nrm_2d.reshape(m_mid, 3)
        w_m = w2d.ravel()

        k_all = eval_windowed_kernel(
            pts_i[:, None, :] - pts_m[None, :, :],
            nrm_m[None, :, :] if op.spec.is_double else None,
            op.spec,
            part="full",
        )
        flops += n_b * m_mid * c_ker

        if op.spec.is_stokeslet:
            kw = k_all * w_m[None, None, :]
            proxy_mat = np.transpose(kw, (1, 0, 2)).reshape(n_b, 6 * m_mid)
            sk_loc, rest_loc, t_interp, qr_fl = _early_stop_row_id_proxy(
                proxy_mat, 0.15 * op.config.tol, ref_nrm
            )
            flops += qr_fl
            r_sk = len(sk_loc)
            if r_sk == 0:
                return [], int(flops), 0
            # Separable contraction ONLY on r_sk skeleton rows
            kw_sk = kw[:, sk_loc, :].reshape(6, r_sk, q_mid, q_mid)
            tmp = np.einsum("ai,csij->csaj", lu_1d.T, kw_sk)
            w_6 = np.einsum("csaj,jb->csab", tmp, lu_1d).reshape(
                6, r_sk, n_b
            )
            flops += 2 * 6 * r_sk * q * q_mid * (q_mid + q)
            p_node = np.zeros((n_b, r_sk), dtype=np.float64)
            p_node[sk_loc, np.arange(r_sk)] = 1.0
            if len(rest_loc) > 0:
                p_node[rest_loc, :] = t_interp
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
            flops += rec_fl
            return ([blk] if blk.rank > 0 else []), int(flops), r_sk

        kw = k_all * w_m[None, :]
        sk_loc, rest_loc, t_interp, qr_fl = _early_stop_row_id_proxy(
            kw, 0.15 * op.config.tol, ref_nrm
        )
        flops += qr_fl
        r_sk = len(sk_loc)
        if r_sk == 0:
            return [], int(flops), 0
        kw_sk = kw[sk_loc].reshape(r_sk, q_mid, q_mid)
        tmp = np.einsum("ai,sij->saj", lu_1d.T, kw_sk)
        w_sk = np.einsum("saj,jb->sab", tmp, lu_1d).reshape(r_sk, n_b)
        flops += 2 * c_contr * r_sk * q * q_mid * (q_mid + q)
        p_node = np.zeros((n_b, r_sk), dtype=dt)
        p_node[sk_loc, np.arange(r_sk)] = 1.0
        if len(rest_loc) > 0:
            p_node[rest_loc, :] = t_interp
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
        flops += rec_fl
        return ([blk] if blk.rank > 0 else []), int(flops), r_sk

    # Path 2: edge_sharing / vertex_sharing direct G_full compression
    u_rc, v_rc, _, delta_rc = closest_point_on_patch_batch(
        pts_i, pts_j, surf.gl_x
    )
    delta_split = 0.32 if surf.metric_anisotropy <= 1.5 else 0.36
    close_loc = np.flatnonzero(delta_rc < delta_split)
    far_loc = np.flatnonzero(delta_rc >= delta_split)
    n_close = len(close_loc)
    n_far = len(far_loc)

    # A. Select skeleton rows among far_loc via seam/corner-graded proxy
    r_far = 0
    sk_far = np.empty(0, dtype=np.int32)
    rest_far = np.empty(0, dtype=np.int32)
    t_far = np.empty((0, 0), dtype=dt)

    if n_far > 0:
        u_near = u_rc[close_loc] if n_close > 0 else u_rc
        v_near = v_rc[close_loc] if n_close > 0 else v_rc
        u_span = float(np.max(u_near) - np.min(u_near))
        v_span = float(np.max(v_near) - np.min(v_near))
        n_px_sinh = 8 if op.config.tol <= 5e-8 else 7
        n_px_gl = max(q + (4 if op.config.tol <= 5e-8 else 3), 12)
        if u_span < 0.65:
            us, wus = _sinh_1d_rule(
                float(np.median(u_near)),
                0.22,
                n_pts=n_px_sinh,
                panel_width=1.8,
            )
        else:
            us, wus = _cached_leggauss(n_px_gl)
        if v_span < 0.65:
            vs, wvs = _sinh_1d_rule(
                float(np.median(v_near)),
                0.22,
                n_pts=n_px_sinh,
                panel_width=1.8,
            )
        else:
            vs, wvs = _cached_leggauss(n_px_gl)
        nu_p = len(us)
        lu_p, du_p = lagrange_1d_val_deriv(surf.gl_x, us)
        lv_p, dv_p = lagrange_1d_val_deriv(surf.gl_x, vs)
        tl_p = (lu_p @ y_mat).reshape(nu_p, q, 3).transpose(0, 2, 1)
        tdu_p = (du_p @ y_mat).reshape(nu_p, q, 3).transpose(0, 2, 1)
        pts_p2 = (tl_p @ lv_p.T).transpose(0, 2, 1)
        dyu_p = (tdu_p @ lv_p.T).transpose(0, 2, 1)
        dyv_p = (tl_p @ dv_p.T).transpose(0, 2, 1)
        cr_p = np.cross(dyu_p, dyv_p)
        jac_p = np.linalg.norm(cr_p, axis=-1)
        nrm_p = (cr_p / np.maximum(jac_p[..., None], 1e-30)).reshape(-1, 3)
        w_p = (jac_p * (wus[:, None] * wvs[None, :])).ravel()
        pts_p = pts_p2.reshape(-1, 3)
        n_px = len(pts_p)

        x_far = pts_i[far_loc]
        k_px = eval_windowed_kernel(
            x_far[:, None, :] - pts_p[None, :, :],
            nrm_p[None, :, :] if op.spec.is_double else None,
            op.spec,
            part="full",
        )
        flops += n_far * n_px * c_ker

        if op.spec.is_stokeslet:
            p_mat = np.transpose(k_px * w_p[None, None, :], (1, 0, 2)).reshape(
                n_far, 6 * n_px
            )
        else:
            p_mat = k_px * w_p[None, :]

        # Use tight proxy tolerance so T_far @ M[sk_far] matches exact < tol
        sk_far, rest_far, t_far, qr_fl = _early_stop_row_id_proxy(
            p_mat, 0.05 * op.config.tol, ref_nrm
        )
        flops += qr_fl
        r_far = len(sk_far)

    # B. Evaluate ONLY skeleton rows (close_loc + far_loc[sk_far]) via
    # exact separable 1D sinh-product BLAS (never all n_b rows!)
    eval_rows = (
        np.concatenate([close_loc, far_loc[sk_far]])
        if r_far > 0
        else close_loc
    )
    r_skel = len(eval_rows)
    if r_skel == 0:
        return [], int(flops), 0

    if op.spec.is_stokeslet:
        w_sk_6 = np.empty((6, r_skel, n_b), dtype=np.float64)
        for k_idx, row_a in enumerate(eval_rows):
            d_ref = max(float(delta_rc[row_a]), 1e-6)
            rv, n_q, c_fl_row = _eval_separable_sinh_row(
                pts_i[row_a],
                y_mat,
                surf.gl_x,
                float(u_rc[row_a]),
                float(v_rc[row_a]),
                d_ref,
                op.spec,
                part="full",
                sigma=None,
                n_pts=op._n_sinh_n,
                panel_width=op._sinh_pw,
            )
            flops += n_q * c_ker + c_fl_row
            w_sk_6[:, k_idx, :] = rv
        p_node = np.zeros((n_b, r_skel), dtype=np.float64)
        if n_close > 0:
            p_node[close_loc, np.arange(n_close)] = 1.0
        if r_far > 0:
            p_node[far_loc[sk_far], n_close + np.arange(r_far)] = 1.0
            if len(rest_far) > 0:
                p_node[far_loc[rest_far], n_close:] = t_far
        if r_skel > int(0.65 * n_b):
            # Above symmetric 6-channel dense break-even: assemble directly
            # in O(6 * n_b^2 * r_skel) without paying O(27 * n_b^3) SVD
            m6 = np.empty((6, n_b, n_b), dtype=np.float64)
            for comp in range(6):
                m6[comp] = p_node @ w_sk_6[comp]
            flops += 2 * 6 * n_b * r_skel * n_b
            blk = CompressedBlock(
                target_patch=i,
                source_patch=j,
                row_idx=all_idx,
                col_idx=all_idx,
                u_factor=m6,
                v_factor=None,
                rank=min(3 * r_skel, 3 * n_b),
                is_dense_active=True,
                pair_kind=pair_kind,
            )
            return [blk], int(flops), r_skel
        blk, rec_fl = op._recompress_stokeslet_factored(
            p_node,
            w_sk_6,
            all_idx,
            all_idx,
            target_patch=i,
            source_patch=j,
            ref_nrm=ref_nrm,
            pair_kind=pair_kind,
        )
        flops += rec_fl
        return ([blk] if blk.rank > 0 else []), int(flops), r_skel

    w_sk_all = np.empty((r_skel, n_b), dtype=dt)
    for k_idx, row_a in enumerate(eval_rows):
        d_ref = max(float(delta_rc[row_a]), 1e-6)
        rv, n_q, c_fl_row = _eval_separable_sinh_row(
            pts_i[row_a],
            y_mat,
            surf.gl_x,
            float(u_rc[row_a]),
            float(v_rc[row_a]),
            d_ref,
            op.spec,
            part="full",
            sigma=None,
            n_pts=op._n_sinh_n,
            panel_width=op._sinh_pw,
        )
        flops += n_q * c_ker + c_contr * c_fl_row
        w_sk_all[k_idx, :] = rv

    p_node = np.zeros((n_b, r_skel), dtype=dt)
    if n_close > 0:
        p_node[close_loc, np.arange(n_close)] = 1.0
    if r_far > 0:
        p_node[far_loc[sk_far], n_close + np.arange(r_far)] = 1.0
        if len(rest_far) > 0:
            p_node[far_loc[rest_far], n_close:] = t_far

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

    # Optional 2x2 seam-strip partition on edge-sharing pairs: keep ONLY if
    # total storage strictly beats single-block Row-ID / dense storage
    if (
        op.config.seam_strip_split
        and pair_kind == "edge_sharing"
        and n_close > 0
        and n_far > 0
    ):
        _, _, _, delta_cc = closest_point_on_patch_batch(
            pts_j, pts_i, surf.gl_x
        )
        c_close = np.flatnonzero(delta_cc < delta_split).astype(np.int32)
        c_far = np.flatnonzero(delta_cc >= delta_split).astype(np.int32)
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
                b_far = CompressedBlock(
                    target_patch=i,
                    source_patch=j,
                    row_idx=np.empty(0, dtype=np.int32),
                    col_idx=np.empty(0, dtype=np.int32),
                    u_factor=np.empty((0, 0), dtype=dt),
                    v_factor=None,
                    rank=0,
                    is_dense_active=True,
                    pair_kind=pair_kind,
                )
                f1 = 0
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
            mat_cc = w_sk_all[:n_close, c_close]
            b_cc, f3 = _compress_dense_block_svd(
                mat_cc,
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
            strip_stor = sum(b.storage_scalars for b in strip_blks)
            if strip_stor < blk_single.storage_scalars:
                return strip_blks, int(flops), r_skel

    return (
        ([blk_single] if blk_single.rank > 0 else []),
        int(flops),
        r_skel,
    )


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
    surf = op.surface
    pts_j = surf.panel_nodes[j]
    q = surf.quad_order
    n_b = surf.n_b
    h_pair = max(float(surf.panel_widths[i]), float(surf.panel_widths[j]))
    if op.config.windowed_dmk:
        d_ij = np.linalg.norm(
            pts_i[:, None, :] - pts_j[None, :, :], axis=-1
        )
        row_cand = np.flatnonzero(
            np.min(d_ij, axis=1) <= op._r_supp + 0.08 * h_pair
        ).astype(np.int32)
    else:
        row_cand = np.arange(n_b, dtype=np.int32)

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
    y_mat = np.ascontiguousarray(pts_j.reshape(q, q * 3))
    is_cplx = op.spec.is_complex and (not op.config.windowed_dmk)
    n_ch = 6 if op.spec.is_stokeslet else 1
    c_ker = (
        28 if op.spec.is_stokeslet else (24 if op.spec.is_complex else 18)
    )
    flops = 0

    if op.spec.is_stokeslet:
        mat_rows = np.zeros((6, m_r, n_b), dtype=np.float64)
    else:
        mat_rows = np.zeros(
            (m_r, n_b), dtype=np.complex128 if is_cplx else np.float64
        )

    if op.config.windowed_dmk:
        assert op.sigma is not None
        assert op._up_nodes is not None
        assert op._up_normals is not None
        assert op._up_weights is not None
        assert op._up_l2d is not None
        up_pts = op._up_nodes[j]
        up_nrm = op._up_normals[j]
        up_w = op._up_weights[j]
        diff_l = x_sub[:, None, :] - up_pts[None, :, :]
        k_l = eval_windowed_kernel(
            diff_l,
            up_nrm[None, :, :] if op.spec.is_double else None,
            op.spec,
            part="long",
            sigma=op.sigma,
        )
        flops += m_r * len(up_pts) * (c_ker + 2 * n_ch * n_b)
        if op.spec.is_stokeslet:
            m_long = (k_l * up_w[None, None, :]) @ op._up_l2d
        else:
            m_long = (k_l * up_w[None, :]) @ op._up_l2d
    else:
        m_long = None

    for idx in range(m_r):
        d_ref = max(float(delta_rc[idx]), 1e-6)
        row_val, n_q, _ = _eval_separable_sinh_row(
            x_sub[idx],
            y_mat,
            surf.gl_x,
            float(u_rc[idx]),
            float(v_rc[idx]),
            d_ref,
            op.spec,
            part="full",
            sigma=None,
            n_pts=op._n_sinh_n,
            panel_width=op._sinh_pw,
        )
        # Full dense baseline contracts against all n_b 2D basis functions
        flops += n_q * (c_ker + 2 * n_ch * n_b)
        if m_long is not None:
            if op.spec.is_stokeslet:
                mat_rows[:, idx, :] = row_val - m_long[:, idx, :]
            else:
                vd = row_val - m_long[idx]
                mat_rows[idx, :] = np.real(vd) if np.iscomplexobj(vd) else vd
        elif op.spec.is_stokeslet:
            mat_rows[:, idx, :] = row_val
        else:
            mat_rows[idx, :] = row_val

    prune_tol = 0.1 * op.config.tol * ref_nrm
    if op.spec.is_stokeslet:
        r_n = np.sqrt(np.sum(mat_rows * mat_rows, axis=(0, 2)))
        c_n = np.sqrt(np.sum(mat_rows * mat_rows, axis=(0, 1)))
        keep_r = r_n > prune_tol
        keep_c = c_n > prune_tol
        sub = mat_rows[:, keep_r, :][:, :, keep_c]
    else:
        r_n = np.linalg.norm(mat_rows, axis=1)
        c_n = np.linalg.norm(mat_rows, axis=0)
        keep_r = r_n > prune_tol
        keep_c = c_n > prune_tol
        sub = mat_rows[np.ix_(keep_r, keep_c)]

    act_r = row_cand[keep_r]
    act_c = np.flatnonzero(keep_c).astype(np.int32)
    blk, svd_fl = _compress_dense_block_svd(
        sub,
        act_r,
        act_c,
        target_patch=i,
        source_patch=j,
        tol=0.35 * op.config.tol,
        ref_norm=ref_nrm,
        is_stokeslet=op.spec.is_stokeslet,
        pair_kind=pair_kind,
    )
    flops += svd_fl
    return blk, int(flops), m_r
