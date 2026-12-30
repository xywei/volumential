# SPDX-License-Identifier: MIT
"""Singular/near-singular surface double-layer BIE quadrature and solver.

Implements 4-triangle Duffy self-panel quadrature, adaptive near-panel BIE
corrections, FMM-accelerated GMRES for the interior Dirichlet double-layer
equation, and separable sinh-rule evaluation of the interior double-layer
potential.
"""

from __future__ import annotations

import math
from collections import OrderedDict
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.classical_kernels_native import (
    AdaptiveClassicalFMM,
    classical_direct_eval,
)
from volumential.fmm.cutcell_local_fit._geom_kernels import (
    build_self_panel_duffy_compiled,
    classify_near_bie_pairs_compiled,
    eval_dl_close_pairs_compiled,
    eval_near_bie_sinh_rows_compiled,
    eval_near_bie_upsample_rows_compiled,
)
from volumential.fmm.cutcell_local_fit.basis import (
    _cached_leggauss,
    _lagrange_matrix_1d,
)
from volumential.fmm.cutcell_local_fit.surface import (
    ParametricSurface3D,
    SurfacePanelMesh,
)


def _duffy_4triangle_panel_weights(
    surface: ParametricSurface3D,
    chart: int,
    box: np.ndarray,
    u_star: float,
    v_star: float,
    target_pt: np.ndarray,
    *,
    panel_order: int,
    duffy_order: int = 10,
    sinh_beta: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute 4-triangle Polar/Sinh-Duffy double-layer weights on one panel.

    Returns ``(k_weights, interp_weights)`` where ``k_weights`` has shape
    ``(n_quad,)`` holding :math:`K(x, y_q) dS_q` and ``interp_weights`` has
    shape ``(n_quad, p^2)`` mapping panel nodal values to quadrature points.
    """
    u0, u1, v0, v1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    g_d, w_d = _cached_leggauss(duffy_order)
    t_01 = 0.5 * (g_d + 1.0)
    wt_01 = 0.5 * w_d

    if sinh_beta > 0.0:
        # Sinh radial clustering near r = 0 for off-surface close evaluation
        s_scale = math.sinh(sinh_beta)
        r_vals = np.sinh(sinh_beta * t_01) / s_scale
        dr_dt = (sinh_beta * np.cosh(sinh_beta * t_01)) / s_scale
        wr_vals = wt_01 * dr_dt
    else:
        r_vals = t_01
        wr_vals = wt_01

    rr, ss = np.meshgrid(r_vals, t_01, indexing="ij")
    w_rs = np.outer(wr_vals, wt_01).ravel()
    rr_f = rr.ravel()
    ss_f = ss.ravel()

    # 4 triangles connecting (u_star, v_star) to the 4 edges of [u0, u1] x [v0, v1]
    u_parts: list[np.ndarray] = []
    v_parts: list[np.ndarray] = []
    jac_parts: list[np.ndarray] = []
    corners = (
        (u0, v0, u1, v0),
        (u1, v0, u1, v1),
        (u1, v1, u0, v1),
        (u0, v1, u0, v0),
    )
    for ax, ay, bx, by in corners:
        det = abs((ax - u_star) * (by - v_star) - (ay - v_star) * (bx - u_star))
        if det <= 1.0e-28:
            continue
        ex = (1.0 - ss_f) * ax + ss_f * bx
        ey = (1.0 - ss_f) * ay + ss_f * by
        u_parts.append(u_star + rr_f * (ex - u_star))
        v_parts.append(v_star + rr_f * (ey - v_star))
        jac_parts.append(det * rr_f * w_rs)

    if not u_parts:
        return np.zeros(0, dtype=np.float64), np.zeros(
            (0, panel_order * panel_order), dtype=np.float64
        )

    u_all = np.concatenate(u_parts)
    v_all = np.concatenate(v_parts)
    j_all = np.concatenate(jac_parts)
    jet = surface.eval_jet(np.full(len(u_all), chart, dtype=np.int64), u_all, v_all)
    normals, area = surface.eval_normals_and_area(jet)
    diff = target_pt[None, :] - jet[:, 0, :]
    r2 = np.sum(diff * diff, axis=1)
    r3 = np.maximum(r2, 1.0e-300) ** 1.5
    k_val = np.sum(diff * normals, axis=1) / (4.0 * math.pi * r3)
    k_weights = k_val * area * j_all

    # 2D Lagrange interpolation weights from p x p Gauss nodes of panel
    g_p, _ = _cached_leggauss(panel_order)
    tu = 2.0 * (u_all - u0) / (u1 - u0) - 1.0
    tv = 2.0 * (v_all - v0) / (v1 - v0) - 1.0
    lu = _lagrange_matrix_1d(g_p, tu)  # (nq, p)
    lv = _lagrange_matrix_1d(g_p, tv)  # (nq, p)
    interp = (lu[:, :, None] * lv[:, None, :]).reshape(
        len(u_all), panel_order * panel_order
    )
    return k_weights, interp


@lru_cache(maxsize=8)
def _canonical_self_panel_duffy_rule(
    panel_order: int, duffy_order: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Precompute canonical ``[-1, 1]^2`` sinh-edge Polar-Duffy rule for all nodes.

    Uses a Gudermannian (``sinh``) parametrization along each of the four panel
    edges split at the perpendicular projection of ``(xi0, eta0)`` so sliver
    triangles near outer Gauss nodes are integrated to machine precision.

    Returns ``(xi_all, eta_all, ref_w, lu, lv)`` with shapes
    ``(p^2, n_q)``, ``(p^2, n_q)``, ``(p^2, n_q)``, ``(p^2, n_q, p)``, and
    ``(p^2, n_q, p)`` where ``n_q = 8 * duffy_order**2``. Keeping the 1D
    Lagrange factors ``lu`` and ``lv`` separable avoids materializing the
    ``(p^2, n_q, p^2)`` tensor.
    """
    p = int(panel_order)
    p2 = p * p
    g_p, _ = _cached_leggauss(p)
    gu, gv = np.meshgrid(g_p, g_p, indexing="ij")
    xi0, eta0 = gu.ravel(), gv.ravel()
    g_d, w_d = _cached_leggauss(duffy_order)
    t_01 = 0.5 * (g_d + 1.0)
    wt_01 = 0.5 * w_d
    n_d = int(duffy_order)
    n_seg = n_d * n_d
    n_q = 8 * n_seg

    xi_all = np.empty((p2, n_q), dtype=np.float64)
    eta_all = np.empty((p2, n_q), dtype=np.float64)
    ref_w = np.empty((p2, n_q), dtype=np.float64)

    # 4 edges: (fixed_axis, fixed_val, d_perp, c_proj)
    edge_specs = (
        (1, -1.0, eta0 + 1.0, xi0),
        (1, 1.0, 1.0 - eta0, xi0),
        (0, -1.0, xi0 + 1.0, eta0),
        (0, 1.0, 1.0 - xi0, eta0),
    )
    seg_idx = 0
    for fixed_ax, fval, d_perp, c_proj in edge_specs:
        for sgn, span in ((-1.0, c_proj + 1.0), (1.0, 1.0 - c_proj)):
            sl = slice(seg_idx * n_seg, (seg_idx + 1) * n_seg)
            seg_idx += 1
            um = np.arcsinh(span / d_perp)  # (p2,)
            u_s = um[:, None] * t_01[None, :]  # (p2, n_d)
            sv = c_proj[:, None] + sgn * d_perp[:, None] * np.sinh(u_s)
            sw = d_perp[:, None] * np.cosh(u_s) * (um[:, None] * wt_01[None, :])
            # Tensor product with radial r in [0, 1]: shape (p2, n_d, n_d)
            r_3d = t_01[None, :, None]
            w_3d = (
                d_perp[:, None, None]
                * (t_01 * wt_01)[None, :, None]
                * sw[:, None, :]
            )
            if fixed_ax == 1:
                ex = sv[:, None, :]
                ey = np.full_like(ex, fval)
            else:
                ex = np.full((p2, 1, n_d), fval, dtype=np.float64)
                ey = sv[:, None, :]
            xi_blk = xi0[:, None, None] + r_3d * (ex - xi0[:, None, None])
            eta_blk = eta0[:, None, None] + r_3d * (ey - eta0[:, None, None])
            xi_all[:, sl] = xi_blk.reshape(p2, n_seg)
            eta_all[:, sl] = eta_blk.reshape(p2, n_seg)
            ref_w[:, sl] = w_3d.reshape(p2, n_seg)

    lu = _lagrange_matrix_1d(g_p, xi_all.ravel()).reshape(p2, n_q, p)
    lv = _lagrange_matrix_1d(g_p, eta_all.ravel()).reshape(p2, n_q, p)
    for arr in (xi_all, eta_all, ref_w, lu, lv):
        arr.setflags(write=False)
    return xi_all, eta_all, ref_w, lu, lv


_SELF_PANEL_DUFFY_CACHE: OrderedDict[tuple[str, int, int], np.ndarray] = (
    OrderedDict()
)
_NEAR_PANEL_BIE_CACHE: OrderedDict[
    tuple[str, int, float, float, int, int], csr_matrix
] = OrderedDict()
_MAX_BIE_CACHE_ENTRIES = 4


def _build_self_panel_duffy_matrices(
    mesh: SurfacePanelMesh,
    *,
    duffy_order: int = 10,
) -> np.ndarray:
    """Build per-panel ``(n_panels, p^2, p^2)`` self-interaction correction matrices.

    Uses a cached canonical ``[-1, 1]^2`` 4-triangle Polar-Duffy rule with one
    batched surface jet evaluation per panel, cached across repeated solves on
    the same panel mesh.
    """
    cache_key = (
        mesh.panel_fingerprint(),
        int(mesh.order),
        int(duffy_order),
    )
    cached = _SELF_PANEL_DUFFY_CACHE.get(cache_key)
    if cached is not None:
        _SELF_PANEL_DUFFY_CACHE.move_to_end(cache_key)
        return cached

    n_pan = mesh.n_panels
    p = mesh.order
    p2 = p * p
    xi_all, eta_all, ref_w, lu, lv = _canonical_self_panel_duffy_rule(
        p, int(duffy_order)
    )
    n_q = xi_all.shape[1]
    corr_compiled = build_self_panel_duffy_compiled(
        mesh, xi_all, eta_all, ref_w, lu, lv
    )
    if corr_compiled is not None:
        _SELF_PANEL_DUFFY_CACHE[cache_key] = corr_compiled
        while len(_SELF_PANEL_DUFFY_CACHE) > _MAX_BIE_CACHE_ENTRIES:
            _SELF_PANEL_DUFFY_CACHE.popitem(last=False)
        return corr_compiled

    corr = np.zeros((n_pan, p2, p2), dtype=np.float64)

    for e in range(n_pan):
        box = mesh.boxes[e]
        ch = int(mesh.charts[e])
        u0, u1, v0, v1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
        hu, hv = 0.5 * (u1 - u0), 0.5 * (v1 - v0)
        um, vm = 0.5 * (u0 + u1), 0.5 * (v0 + v1)
        x_e = mesh.nodes[e]
        n_e = mesh.normals[e]
        w_e = mesh.weights[e]

        # Naive off-diagonal Nystrom matrix on self panel
        diff = x_e[:, None, :] - x_e[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        np.fill_diagonal(r2, 1.0)
        k_naive = np.sum(diff * n_e[None, :, :], axis=2) / (
            4.0 * math.pi * (r2**1.5)
        )
        np.fill_diagonal(k_naive, 0.0)
        m_naive = k_naive * w_e[None, :]
        m_naive[np.arange(p2), np.arange(p2)] = -m_naive.sum(axis=1)

        # Batched Polar-Duffy evaluation for all p^2 target nodes on panel e
        u_eval = (um + hu * xi_all).ravel()
        v_eval = (vm + hv * eta_all).ravel()
        jet = mesh.surface.eval_jet(
            np.full(p2 * n_q, ch, dtype=np.int64), u_eval, v_eval
        )
        nrm_q, area_q = mesh.surface.eval_normals_and_area(jet)
        pts_q = jet[:, 0, :].reshape(p2, n_q, 3)
        nrm_q = nrm_q.reshape(p2, n_q, 3)
        area_q = area_q.reshape(p2, n_q)
        df_q = x_e[:, None, :] - pts_q
        r2_q = np.sum(df_q * df_q, axis=2)
        k_q = np.sum(df_q * nrm_q, axis=2) / (
            4.0 * math.pi * (np.maximum(r2_q, 1.0e-300) ** 1.5)
        )
        kw = k_q * area_q * (hu * hv) * ref_w  # (p2, n_q)
        m_duffy = ((lu * kw[:, :, None]).transpose(0, 2, 1) @ lv).reshape(p2, p2)
        m_duffy[np.arange(p2), np.arange(p2)] -= kw.sum(axis=1)
        corr[e] = m_duffy - m_naive

    _SELF_PANEL_DUFFY_CACHE[cache_key] = corr
    while len(_SELF_PANEL_DUFFY_CACHE) > _MAX_BIE_CACHE_ENTRIES:
        _SELF_PANEL_DUFFY_CACHE.popitem(last=False)
    return corr


def _build_near_panel_bie_correction(
    mesh: SurfacePanelMesh,
    *,
    far_ratio: float = 0.65,
    sinh_ratio: float = 0.14,
    upsample_order: int = 26,
    sinh_order: int = 10,
) -> csr_matrix:
    """Build sparse off-panel near-singular correction for ``(-1/2 + K) mu``.

    Uses vectorized upsampled Gauss quadrature for intermediate neighbors
    (``sinh_ratio * L <= d < far_ratio * L``) and batched projected-edge
    composite 1D-sinh quadrature for touching-edge nodes (``d < sinh_ratio * L``).
    """
    cache_key = (
        mesh.panel_fingerprint(),
        int(mesh.order),
        float(far_ratio),
        float(sinh_ratio),
        int(upsample_order),
        int(sinh_order),
    )
    cached = _NEAR_PANEL_BIE_CACHE.get(cache_key)
    if cached is not None:
        _NEAR_PANEL_BIE_CACHE.move_to_end(cache_key)
        return cached

    n_tot = mesh.n_nodes
    p = mesh.order
    p2 = p * p
    pts = mesh.nodes.reshape(n_tot, 3)
    pan_ctrs = mesh.nodes.mean(axis=1)
    pan_rads = np.sqrt(
        np.sum((mesh.nodes - pan_ctrs[:, None, :]) ** 2, axis=2).max(axis=1)
    )
    pt_tree = cKDTree(pts)
    g_p, _ = _cached_leggauss(p)

    # Upsampled rule (shared across all panels)
    g_up, w_up = _cached_leggauss(upsample_order)
    gu_u, gv_u = np.meshgrid(g_up, g_up, indexing="ij")
    wu_u, wv_u = np.meshgrid(w_up, w_up, indexing="ij")
    gu_f = gu_u.ravel()
    gv_f = gv_u.ravel()
    w2_f = (wu_u * wv_u).ravel()
    lu_1d = _lagrange_matrix_1d(g_p, g_up)
    lv_1d = lu_1d
    interp_up = (
        lu_1d[:, None, :, None] * lv_1d[None, :, None, :]
    ).reshape(len(gu_f), p2)

    g_s, w_s = _cached_leggauss(sinh_order)
    t_01 = 0.5 * (g_s + 1.0)
    wt_01 = 0.5 * w_s

    def _sinh_1d_fast(
        a: float, b: float, c: float, sc: float
    ) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ws: list[np.ndarray] = []
        for sign, span in ((-1.0, c - a), (1.0, b - c)):
            if span <= 1.0e-15:
                continue
            um = math.asinh(span / sc)
            n_sub = max(1, math.ceil(um / 3.0))
            du = um / float(n_sub)
            u_starts = np.arange(n_sub, dtype=np.float64) * du
            u = (u_starts[:, None] + du * t_01[None, :]).ravel()
            wu = np.tile(du * wt_01, n_sub)
            xs.append(c + sign * sc * np.sinh(u))
            ws.append(sc * np.cosh(u) * wu)
        if not xs:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        return np.concatenate(xs), np.concatenate(ws)

    # Collect all candidate (target, panel) pairs across all panels once
    cand_tgt_parts: list[np.ndarray] = []
    cand_pan_parts: list[np.ndarray] = []
    for e in range(mesh.n_panels):
        l_e = float(mesh.side_lengths[e])
        cand_raw = pt_tree.query_ball_point(
            pan_ctrs[e], float(pan_rads[e]) + far_ratio * l_e
        )
        if not cand_raw:
            continue
        cand_pts = np.asarray(cand_raw, dtype=np.int64)
        cand_pts = cand_pts[cand_pts // p2 != e]
        if len(cand_pts) == 0:
            continue
        cand_tgt_parts.append(cand_pts)
        cand_pan_parts.append(np.full(len(cand_pts), e, dtype=np.int64))

    if not cand_tgt_parts:
        near_csr = csr_matrix((n_tot, n_tot), dtype=np.float64)
        _NEAR_PANEL_BIE_CACHE[cache_key] = near_csr
        while len(_NEAR_PANEL_BIE_CACHE) > _MAX_BIE_CACHE_ENTRIES:
            _NEAR_PANEL_BIE_CACHE.popitem(last=False)
        return near_csr

    all_cand_tgt = np.concatenate(cand_tgt_parts)
    all_cand_pan = np.concatenate(cand_pan_parts)

    classified = classify_near_bie_pairs_compiled(
        mesh,
        all_cand_tgt,
        all_cand_pan,
        pts,
        far_ratio=far_ratio,
        sinh_ratio=sinh_ratio,
    )
    rows_i: list[np.ndarray] = []
    cols_j: list[np.ndarray] = []
    vals_v: list[np.ndarray] = []
    col_offs = np.arange(p2, dtype=np.int64)[None, :]

    if classified is not None:
        pair_kind, pair_jmin = classified
        up_mask = pair_kind == 1
        sh_mask = pair_kind == 2
        up_tgt = all_cand_tgt[up_mask]
        up_pan = all_cand_pan[up_mask]
        sh_tgt = all_cand_tgt[sh_mask]
        sh_pan = all_cand_pan[sh_mask]
        sh_jmin = pair_jmin[sh_mask]
    else:
        up_tgt_l: list[np.ndarray] = []
        up_pan_l: list[np.ndarray] = []
        sh_tgt_l: list[np.ndarray] = []
        sh_pan_l: list[np.ndarray] = []
        sh_jm_l: list[np.ndarray] = []
        for cand_pts, pan_vec in zip(cand_tgt_parts, cand_pan_parts, strict=True):
            e = int(pan_vec[0])
            l_e = float(mesh.side_lengths[e])
            diff_c = pts[cand_pts][:, None, :] - mesh.nodes[e][None, :, :]
            r2_c = np.sum(diff_c * diff_c, axis=2)
            jmin_c = np.argmin(r2_c, axis=1)
            dmin_c = np.sqrt(r2_c[np.arange(len(cand_pts)), jmin_c])
            m_up = (dmin_c >= sinh_ratio * l_e) & (dmin_c < far_ratio * l_e)
            m_sh = dmin_c < sinh_ratio * l_e
            if m_up.any():
                up_tgt_l.append(cand_pts[m_up])
                up_pan_l.append(np.full(int(m_up.sum()), e, dtype=np.int64))
            if m_sh.any():
                sh_tgt_l.append(cand_pts[m_sh])
                sh_pan_l.append(np.full(int(m_sh.sum()), e, dtype=np.int64))
                sh_jm_l.append(jmin_c[m_sh])
        up_tgt = (
            np.concatenate(up_tgt_l) if up_tgt_l else np.zeros(0, dtype=np.int64)
        )
        up_pan = (
            np.concatenate(up_pan_l) if up_pan_l else np.zeros(0, dtype=np.int64)
        )
        sh_tgt = (
            np.concatenate(sh_tgt_l) if sh_tgt_l else np.zeros(0, dtype=np.int64)
        )
        sh_pan = (
            np.concatenate(sh_pan_l) if sh_pan_l else np.zeros(0, dtype=np.int64)
        )
        sh_jmin = (
            np.concatenate(sh_jm_l) if sh_jm_l else np.zeros(0, dtype=np.int64)
        )

    # 1. Intermediate upsampled-Gauss pairs
    if len(up_tgt) > 0:
        n_up2 = len(gu_f)
        hu_all = 0.5 * (mesh.boxes[:, 1] - mesh.boxes[:, 0])
        hv_all = 0.5 * (mesh.boxes[:, 3] - mesh.boxes[:, 2])
        um_all = 0.5 * (mesh.boxes[:, 0] + mesh.boxes[:, 1])
        vm_all = 0.5 * (mesh.boxes[:, 2] + mesh.boxes[:, 3])
        u_eval = (um_all[:, None] + hu_all[:, None] * gu_f[None, :]).ravel()
        v_eval = (vm_all[:, None] + hv_all[:, None] * gv_f[None, :]).ravel()
        ch_eval = np.repeat(mesh.charts, n_up2)
        jet_u = mesh.surface.eval_jet(ch_eval, u_eval, v_eval)
        nu_all, au_all = mesh.surface.eval_normals_and_area(jet_u)
        up_pts = jet_u[:, 0, :].reshape(mesh.n_panels, n_up2, 3)
        up_nrms = nu_all.reshape(mesh.n_panels, n_up2, 3)
        up_wts = (
            au_all.reshape(mesh.n_panels, n_up2)
            * (hu_all * hv_all)[:, None]
            * w2_f[None, :]
        )
        compiled_up = eval_near_bie_upsample_rows_compiled(
            mesh,
            up_tgt,
            up_pan,
            pts,
            up_pts,
            up_nrms,
            up_wts,
            lu_1d,
            lv_1d,
        )
        if compiled_up is not None:
            delta_up, diag_up = compiled_up
            rows_i.append(np.repeat(up_tgt, p2 + 1))
            cols_j.append(
                np.concatenate(
                    [up_pan[:, None] * p2 + col_offs, up_tgt[:, None]], axis=1
                ).ravel()
            )
            vals_v.append(
                np.concatenate([delta_up, diag_up[:, None]], axis=1).ravel()
            )
        else:
            for e in np.unique(up_pan):
                e_i = int(e)
                idx_u = up_tgt[up_pan == e_i]
                xu_t = pts[idx_u]
                df_u = xu_t[:, None, :] - up_pts[e_i][None, :, :]
                r2_u = np.sum(df_u * df_u, axis=2)
                k_up = (
                    np.sum(df_u * up_nrms[e_i][None, :, :], axis=2)
                    / (4.0 * math.pi * (np.maximum(r2_u, 1.0e-300) ** 1.5))
                ) * up_wts[e_i][None, :]
                row_ex = k_up @ interp_up
                df_n = xu_t[:, None, :] - mesh.nodes[e_i][None, :, :]
                r2_n = np.sum(df_n * df_n, axis=2)
                k_nv = (
                    np.sum(df_n * mesh.normals[e_i][None, :, :], axis=2)
                    / (4.0 * math.pi * (np.maximum(r2_n, 1.0e-300) ** 1.5))
                ) * mesh.weights[e_i][None, :]
                delta = row_ex - k_nv
                diag = -np.sum(delta, axis=1)
                col_range = np.arange(e_i * p2, (e_i + 1) * p2, dtype=np.int64)
                rows_i.append(np.repeat(idx_u, p2 + 1))
                cols_j.append(
                    np.concatenate(
                        [np.tile(col_range, (len(idx_u), 1)), idx_u[:, None]],
                        axis=1,
                    ).ravel()
                )
                vals_v.append(
                    np.concatenate([delta, diag[:, None]], axis=1).ravel()
                )

    # 2. Touching-edge composite 1D-sinh pairs
    if len(sh_tgt) > 0:
        compiled_sh = eval_near_bie_sinh_rows_compiled(
            mesh,
            sh_tgt,
            sh_pan,
            sh_jmin,
            pts,
            g_p,
            t_01,
            wt_01,
            sinh_div=3.0,
        )
        if compiled_sh is not None:
            delta_all, diag_all, overflow_sh = compiled_sh
            ov_idx = np.flatnonzero(overflow_sh != 0)
        else:
            delta_all = np.zeros((len(sh_tgt), p2), dtype=np.float64)
            diag_all = np.zeros(len(sh_tgt), dtype=np.float64)
            ov_idx = np.arange(len(sh_tgt), dtype=np.int64)

        if len(ov_idx) > 0:
            for k_ov in ov_idx:
                e = int(sh_pan[k_ov])
                ti = int(sh_tgt[k_ov])
                jm = int(sh_jmin[k_ov])
                b_e = mesh.boxes[e]
                u0_b, u1_b, v0_b, v1_b = (
                    float(b_e[0]),
                    float(b_e[1]),
                    float(b_e[2]),
                    float(b_e[3]),
                )
                ch_e = int(mesh.charts[e])
                x_t = pts[ti]
                u_s_v = 0.5 * (u0_b + u1_b) + 0.5 * (u1_b - u0_b) * float(
                    g_p[jm // p]
                )
                v_s_v = 0.5 * (v0_b + v1_b) + 0.5 * (v1_b - v0_b) * float(
                    g_p[jm % p]
                )
                ch_arr = np.array([ch_e], dtype=np.int64)
                for _ in range(5):
                    jl = mesh.surface.eval_jet(
                        ch_arr,
                        np.array([u_s_v], dtype=np.float64),
                        np.array([v_s_v], dtype=np.float64),
                    )[0]
                    rl = jl[0] - x_t
                    xu_l, xv_l = jl[1], jl[2]
                    huu = float(np.dot(xu_l, xu_l))
                    huv = float(np.dot(xu_l, xv_l))
                    hvv = float(np.dot(xv_l, xv_l))
                    det = huu * hvv - huv * huv
                    if det > 1.0e-24:
                        gu_l = float(np.dot(rl, xu_l))
                        gv_l = float(np.dot(rl, xv_l))
                        u_s_v = float(
                            np.clip(
                                u_s_v - (hvv * gu_l - huv * gv_l) / det,
                                u0_b,
                                u1_b,
                            )
                        )
                        v_s_v = float(
                            np.clip(
                                v_s_v - (huu * gv_l - huv * gu_l) / det,
                                v0_b,
                                v1_b,
                            )
                        )
                j_fin = mesh.surface.eval_jet(
                    ch_arr,
                    np.array([u_s_v], dtype=np.float64),
                    np.array([v_s_v], dtype=np.float64),
                )[0]
                h_d = float(np.linalg.norm(x_t - j_fin[0]))
                hu_v = max(
                    h_d / max(float(np.linalg.norm(j_fin[1])), 1.0e-12), 1.0e-12
                )
                hv_v = max(
                    h_d / max(float(np.linalg.norm(j_fin[2])), 1.0e-12), 1.0e-12
                )
                df_n = x_t[None, :] - mesh.nodes[e]
                r2_n = np.sum(df_n * df_n, axis=1)
                k_nv = (
                    np.sum(df_n * mesh.normals[e], axis=1)
                    / (4.0 * math.pi * (np.maximum(r2_n, 1.0e-300) ** 1.5))
                ) * mesh.weights[e]
                uv_q, uw_q = _sinh_1d_fast(u0_b, u1_b, u_s_v, hu_v)
                vv_q, vw_q = _sinh_1d_fast(v0_b, v1_b, v_s_v, hv_v)
                if len(uv_q) == 0 or len(vv_q) == 0:
                    row_ex = np.zeros(p2, dtype=np.float64)
                else:
                    uu_g, vv_g = np.meshgrid(uv_q, vv_q, indexing="ij")
                    w2_g = np.outer(uw_q, vw_q).ravel()
                    u_all = uu_g.ravel()
                    v_all = vv_g.ravel()
                    jet_q = mesh.surface.eval_jet(
                        np.full(len(u_all), ch_e, dtype=np.int64), u_all, v_all
                    )
                    nrm_q, area_q = mesh.surface.eval_normals_and_area(jet_q)
                    df_q = x_t[None, :] - jet_q[:, 0, :]
                    r2_q = np.sum(df_q * df_q, axis=1)
                    kw_all = (
                        np.sum(df_q * nrm_q, axis=1)
                        / (4.0 * math.pi * (np.maximum(r2_q, 1.0e-300) ** 1.5))
                    ) * (area_q * w2_g)
                    tu_q = 2.0 * (u_all - u0_b) / (u1_b - u0_b) - 1.0
                    tv_q = 2.0 * (v_all - v0_b) / (v1_b - v0_b) - 1.0
                    lu_q = _lagrange_matrix_1d(g_p, tu_q)
                    lv_q = _lagrange_matrix_1d(g_p, tv_q)
                    row_ex = ((lu_q * kw_all[:, None]).T @ lv_q).ravel()
                delta_all[k_ov] = row_ex - k_nv
                diag_all[k_ov] = -float(np.sum(delta_all[k_ov]))

        sh_cols = np.concatenate(
            [sh_pan[:, None] * p2 + col_offs, sh_tgt[:, None]], axis=1
        ).ravel()
        rows_i.append(np.repeat(sh_tgt, p2 + 1))
        cols_j.append(sh_cols)
        vals_v.append(
            np.concatenate([delta_all, diag_all[:, None]], axis=1).ravel()
        )

    if rows_i:
        near_csr = csr_matrix(
            (
                np.concatenate(vals_v),
                (np.concatenate(rows_i), np.concatenate(cols_j)),
            ),
            shape=(n_tot, n_tot),
        )
    else:
        near_csr = csr_matrix((n_tot, n_tot), dtype=np.float64)
    _NEAR_PANEL_BIE_CACHE[cache_key] = near_csr
    while len(_NEAR_PANEL_BIE_CACHE) > _MAX_BIE_CACHE_ENTRIES:
        _NEAR_PANEL_BIE_CACHE.popitem(last=False)
    return near_csr


def _solve_surface_double_layer_bie(
    mesh: SurfacePanelMesh,
    g_rhs: np.ndarray,
    *,
    gmres_tol: float = 1.0e-11,
    fmm_tol: float = 1.0e-11,
    duffy_order: int = 10,
    maxiter: int = 80,
) -> tuple[np.ndarray, int]:
    """Solve ``(-1/2 + K) mu = g_rhs`` on *mesh* with ``D[1] = -1`` inside."""
    n_tot = mesh.n_nodes
    p2 = mesh.order * mesh.order
    pts = mesh.nodes.reshape(n_tot, 3)
    nrms = mesh.normals.reshape(n_tot, 3)
    wts = mesh.weights.reshape(n_tot)
    g_vec = np.asarray(g_rhs, dtype=np.float64).reshape(n_tot)

    # Precompute cached self-panel Duffy and off-panel near-singular corrections
    self_corr = _build_self_panel_duffy_matrices(mesh, duffy_order=duffy_order)
    near_corr = _build_near_panel_bie_correction(mesh)

    # Build reusable FMM (or direct matrix for small meshes)
    use_direct = n_tot <= 2400
    fmm: AdaptiveClassicalFMM | None = None
    k_mat_direct: np.ndarray | None = None
    if use_direct:
        diff = pts[:, None, :] - pts[None, :, :]
        r2 = np.sum(diff * diff, axis=2)
        np.fill_diagonal(r2, 1.0)
        k_mat = np.sum(diff * nrms[None, :, :], axis=2) / (4.0 * math.pi * (r2**1.5))
        np.fill_diagonal(k_mat, 0.0)
        k_mat_loc = k_mat * wts[None, :]
        k_mat_direct = k_mat_loc
        k_one = k_mat_loc.sum(axis=1)
    else:
        fmm = AdaptiveClassicalFMM(
            pts.T,
            kernel="laplace",
            tol=fmm_tol,
            normalization="green",
        )
        dip_one = (nrms * wts[:, None]).T
        k_one = fmm.evaluate(dipoles=dip_one, pg=1).pot

    iters = [0]

    def _matvec(mu: np.ndarray) -> np.ndarray:
        iters[0] += 1
        if use_direct:
            assert k_mat_direct is not None
            raw = k_mat_direct @ mu
        else:
            assert fmm is not None
            dip = (nrms * (wts * mu)[:, None]).T
            raw = fmm.evaluate(dipoles=dip, pg=1).pot
        # Global density subtraction: (-1/2 + K) mu = -mu + K[mu] - mu * K[1] +
        # self_corr + near_corr
        out = -mu + raw - mu * k_one
        mu_p = mu.reshape(mesh.n_panels, p2)
        out += np.einsum("eij,ej->ei", self_corr, mu_p).reshape(n_tot)
        out += near_corr @ mu
        return out

    class _DoubleLayerOp(LinearOperator):
        def __init__(self) -> None:
            super().__init__(dtype=np.dtype(np.float64), shape=(n_tot, n_tot))

        def _matvec(self, x: np.ndarray) -> np.ndarray:
            return _matvec(np.asarray(x, dtype=np.float64).reshape(n_tot))

    linop = _DoubleLayerOp()
    # Initial guess mu0 = -g (exact for a sphere up to smooth harmonic modes)
    sol, _info = gmres(
        linop,
        g_vec,
        x0=-g_vec,
        rtol=gmres_tol,
        atol=0.0,
        restart=40,
        maxiter=maxiter,
    )
    return sol, iters[0]


def _separable_sinh_panel_weights(
    surface: ParametricSurface3D,
    chart: int,
    box: np.ndarray,
    u_star: float,
    v_star: float,
    target_pt: np.ndarray,
    *,
    panel_order: int,
    sinh_order: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute separable 1D-sinh split double-layer weights on one surface panel."""
    u0, u1, v0, v1 = float(box[0]), float(box[1]), float(box[2]), float(box[3])
    jet_s = surface.eval_jet(
        np.array([chart], dtype=np.int64),
        np.array([u_star], dtype=np.float64),
        np.array([v_star], dtype=np.float64),
    )[0]
    h_dist = float(np.linalg.norm(target_pt - jet_s[0]))
    lu_scale = max(float(np.linalg.norm(jet_s[1])), 1.0e-12)
    lv_scale = max(float(np.linalg.norm(jet_s[2])), 1.0e-12)
    hu_s = max(h_dist / lu_scale, 1.0e-12)
    hv_s = max(h_dist / lv_scale, 1.0e-12)

    g_d, w_d = _cached_leggauss(sinh_order)
    t_01 = 0.5 * (g_d + 1.0)
    wt_01 = 0.5 * w_d

    def _split_1d(
        a: float, b: float, c: float, sc: float
    ) -> tuple[np.ndarray, np.ndarray]:
        xs: list[np.ndarray] = []
        ws: list[np.ndarray] = []
        for sign, span in ((-1.0, c - a), (1.0, b - c)):
            if span <= 1.0e-15:
                continue
            um = math.asinh(span / sc)
            n_sub = max(1, math.ceil(um / 2.5))
            du = um / float(n_sub)
            u_starts = np.arange(n_sub, dtype=np.float64) * du
            u = (u_starts[:, None] + du * t_01[None, :]).ravel()
            wu = np.tile(du * wt_01, n_sub)
            xs.append(c + sign * sc * np.sinh(u))
            ws.append(sc * np.cosh(u) * wu)
        if not xs:
            return np.zeros(0, dtype=np.float64), np.zeros(0, dtype=np.float64)
        return np.concatenate(xs), np.concatenate(ws)

    uv, uw = _split_1d(u0, u1, u_star, hu_s)
    vv, vw = _split_1d(v0, v1, v_star, hv_s)
    if len(uv) == 0 or len(vv) == 0:
        return (
            np.zeros(0, dtype=np.float64),
            np.zeros((0, panel_order * panel_order), dtype=np.float64),
        )
    uu, vv_g = np.meshgrid(uv, vv, indexing="ij")
    w2 = np.outer(uw, vw).ravel()
    u_all = uu.ravel()
    v_all = vv_g.ravel()
    jet = surface.eval_jet(np.full(len(u_all), chart, dtype=np.int64), u_all, v_all)
    normals, area = surface.eval_normals_and_area(jet)
    diff = target_pt[None, :] - jet[:, 0, :]
    r2 = np.sum(diff * diff, axis=1)
    k_val = np.sum(diff * normals, axis=1) / (
        4.0 * math.pi * (np.maximum(r2, 1.0e-300) ** 1.5)
    )
    k_weights = k_val * area * w2

    g_p, _ = _cached_leggauss(panel_order)
    tu = 2.0 * (u_all - u0) / (u1 - u0) - 1.0
    tv = 2.0 * (v_all - v0) / (v1 - v0) - 1.0
    lu = _lagrange_matrix_1d(g_p, tu)
    lv = _lagrange_matrix_1d(g_p, tv)
    interp = (lu[:, :, None] * lv[:, None, :]).reshape(
        len(u_all), panel_order * panel_order
    )
    return k_weights, interp


def _eval_double_layer_interior(
    mesh: SurfacePanelMesh,
    mu: np.ndarray,
    targets: np.ndarray,
    *,
    fmm_tol: float = 1.0e-11,
    close_ratio: float = 1.05,
    duffy_order: int = 16,
) -> np.ndarray:
    """Evaluate interior double-layer potential ``D[mu](x)`` with density subtraction
    and sinh-Duffy.
    """
    tgt = np.atleast_2d(np.asarray(targets, dtype=np.float64))
    n_tgt = len(tgt)
    if n_tgt == 0:
        return np.zeros(0, dtype=np.float64)

    n_tot = mesh.n_nodes
    p = mesh.order
    p2 = p * p
    pts = mesh.nodes.reshape(n_tot, 3)
    nrms = mesh.normals.reshape(n_tot, 3)
    wts = mesh.weights.reshape(n_tot)
    mu_vec = np.asarray(mu, dtype=np.float64).reshape(n_tot)
    mu_pan = mu_vec.reshape(mesh.n_panels, p2)

    # 1. Find foot points to obtain mu(y_foot) for density subtraction
    foot_res = mesh.surface.find_foot_points(
        tgt, sample_spacing=0.15 * float(np.min(mesh.side_lengths))
    )
    can_charts, can_u, can_v = mesh.surface.canonicalize_chart_params(
        foot_res.chart, foot_res.params[:, 0], foot_res.params[:, 1]
    )
    g_p, _ = _cached_leggauss(p)
    foot_panel = np.full(n_tgt, -1, dtype=np.int64)
    foot_u = np.empty(n_tgt, dtype=np.float64)
    foot_v = np.empty(n_tgt, dtype=np.float64)
    pan_ctrs = mesh.nodes.mean(axis=1)
    chart_panels = {
        int(ch_val): np.flatnonzero(mesh.charts == ch_val)
        for ch_val in np.unique(mesh.charts)
    }
    for i in range(n_tgt):
        ch_i = int(can_charts[i])
        u_i, v_i = float(can_u[i]), float(can_v[i])
        cand_e = chart_panels[ch_i]
        b_c = mesh.boxes[cand_e]
        hit = (
            (u_i >= b_c[:, 0] - 1.0e-12)
            & (u_i <= b_c[:, 1] + 1.0e-12)
            & (v_i >= b_c[:, 2] - 1.0e-12)
            & (v_i <= b_c[:, 3] + 1.0e-12)
        )
        if hit.any():
            e_hit = int(cand_e[int(np.flatnonzero(hit)[0])])
        else:
            d2_c = np.sum(
                (pan_ctrs[cand_e] - foot_res.foot[i][None, :]) ** 2,
                axis=1,
            )
            e_hit = int(cand_e[int(np.argmin(d2_c))])
        foot_panel[i] = e_hit
        b_e = mesh.boxes[e_hit]
        u_loc, v_loc = mesh.surface.clip_params_to_box(u_i, v_i, b_e)
        foot_u[i] = u_loc
        foot_v[i] = v_loc

    fp_boxes = mesh.boxes[foot_panel]
    tu_all = np.clip(
        2.0 * (foot_u - fp_boxes[:, 0]) / (fp_boxes[:, 1] - fp_boxes[:, 0]) - 1.0,
        -1.0,
        1.0,
    )
    tv_all = np.clip(
        2.0 * (foot_v - fp_boxes[:, 2]) / (fp_boxes[:, 3] - fp_boxes[:, 2]) - 1.0,
        -1.0,
        1.0,
    )
    lu_all = _lagrange_matrix_1d(g_p, tu_all)
    lv_all = _lagrange_matrix_1d(g_p, tv_all)
    mu_foot = np.einsum(
        "ia,iab,ib->i", lu_all, mu_pan[foot_panel].reshape(n_tgt, p, p), lv_all
    )

    # 2. Global far evaluation of D[mu] and D[1]
    dip_mu = (nrms * (wts * mu_vec)[:, None]).T
    dip_one = (nrms * wts[:, None]).T
    if n_tot * n_tgt <= 1_500_000:
        d_mu = classical_direct_eval(
            pts.T,
            targets=tgt.T,
            dipoles=dip_mu,
            kernel="laplace",
            normalization="green",
            pg=1,
        )[0]
        d_one = classical_direct_eval(
            pts.T,
            targets=tgt.T,
            dipoles=dip_one,
            kernel="laplace",
            normalization="green",
            pg=1,
        )[0]
    else:
        fmm = AdaptiveClassicalFMM(
            pts.T, tgt.T, kernel="laplace", tol=fmm_tol, normalization="green"
        )
        d_mu = fmm.evaluate(dipoles=dip_mu, pg=1).pot
        d_one = fmm.evaluate(dipoles=dip_one, pg=1).pot

    val = -mu_foot + (d_mu - mu_foot * d_one)

    # 3. Sinh-Duffy close correction for targets near any panel
    pan_rads = np.sqrt(
        np.sum((mesh.nodes - pan_ctrs[:, None, :]) ** 2, axis=2).max(axis=1)
    )
    pan_tree = cKDTree(pan_ctrs)
    max_search = float(np.max(pan_rads + close_ratio * mesh.side_lengths))
    near_lists = pan_tree.query_ball_point(tgt, max_search)

    counts = np.fromiter(
        (len(lst) for lst in near_lists), dtype=np.int64, count=n_tgt
    )
    n_pairs = int(counts.sum())
    if n_pairs == 0:
        return val

    pair_tgt = np.repeat(np.arange(n_tgt, dtype=np.int64), counts)
    pair_pan = np.fromiter(
        (e for lst in near_lists for e in lst), dtype=np.int64, count=n_pairs
    )
    # Exact panel bounding-sphere pre-filter before C99 kernel launch
    ctr_dist = np.linalg.norm(tgt[pair_tgt] - pan_ctrs[pair_pan], axis=1)
    keep_sph = (
        ctr_dist
        <= pan_rads[pair_pan] + close_ratio * mesh.side_lengths[pair_pan]
    )
    pair_tgt = pair_tgt[keep_sph]
    pair_pan = pair_pan[keep_sph]
    if len(pair_tgt) == 0:
        return val

    g_s, w_s = _cached_leggauss(duffy_order)
    t_01 = 0.5 * (g_s + 1.0)
    wt_01 = 0.5 * w_s
    compiled_dl = eval_dl_close_pairs_compiled(
        mesh,
        mu_pan,
        tgt,
        mu_foot,
        foot_panel,
        foot_u,
        foot_v,
        pair_tgt,
        pair_pan,
        g_p,
        t_01,
        wt_01,
        close_ratio=close_ratio,
        sinh_div=2.5,
    )
    if compiled_dl is not None:
        pair_delta, overflow_dl = compiled_dl
        np.add.at(val, pair_tgt, pair_delta)
        ov_pairs = np.flatnonzero(overflow_dl != 0)
    else:
        ov_pairs = np.arange(len(pair_tgt), dtype=np.int64)

    for k_ov in ov_pairs:
        i = int(pair_tgt[k_ov])
        e = int(pair_pan[k_ov])
        x_i = tgt[i]
        mu0 = float(mu_foot[i])
        l_e = float(mesh.side_lengths[e])
        x_e = mesh.nodes[e]
        d_min = float(np.min(np.linalg.norm(x_e - x_i[None, :], axis=1)))
        if d_min > close_ratio * l_e:
            continue
        diff_e = x_i[None, :] - x_e
        r2_e = np.sum(diff_e * diff_e, axis=1)
        k_e = np.sum(diff_e * mesh.normals[e], axis=1) / (
            4.0 * math.pi * (np.maximum(r2_e, 1.0e-300) ** 1.5)
        )
        naive_e = float(np.sum(k_e * mesh.weights[e] * (mu_pan[e] - mu0)))

        b_e = mesh.boxes[e]
        ch_e = int(mesh.charts[e])
        if e == int(foot_panel[i]):
            u_s = float(foot_u[i])
            v_s = float(foot_v[i])
        else:
            j_min = int(np.argmin(r2_e))
            iu, iv = divmod(j_min, p)
            u_s = 0.5 * (b_e[0] + b_e[1]) + 0.5 * (b_e[1] - b_e[0]) * float(g_p[iu])
            v_s = 0.5 * (b_e[2] + b_e[3]) + 0.5 * (b_e[3] - b_e[2]) * float(g_p[iv])
            ch_arr = np.array([ch_e], dtype=np.int64)
            for _ in range(5):
                j_loc = mesh.surface.eval_jet(
                    ch_arr,
                    np.array([u_s], dtype=np.float64),
                    np.array([v_s], dtype=np.float64),
                )[0]
                r_loc = j_loc[0] - x_i
                xu_l, xv_l = j_loc[1], j_loc[2]
                g_u = float(np.dot(r_loc, xu_l))
                g_v = float(np.dot(r_loc, xv_l))
                h_uu = float(np.dot(xu_l, xu_l))
                h_uv = float(np.dot(xu_l, xv_l))
                h_vv = float(np.dot(xv_l, xv_l))
                det = h_uu * h_vv - h_uv * h_uv
                if det <= 1.0e-24:
                    break
                du_s = (h_vv * g_u - h_uv * g_v) / det
                dv_s = (h_uu * g_v - h_uv * g_u) / det
                u_n = float(np.clip(u_s - du_s, b_e[0], b_e[1]))
                v_n = float(np.clip(v_s - dv_s, b_e[2], b_e[3]))
                if abs(u_n - u_s) + abs(v_n - v_s) < 1.0e-13:
                    u_s, v_s = u_n, v_n
                    break
                u_s, v_s = u_n, v_n
        kw, interp = _separable_sinh_panel_weights(
            mesh.surface,
            int(mesh.charts[e]),
            b_e,
            u_s,
            v_s,
            x_i,
            panel_order=p,
            sinh_order=duffy_order,
        )
        exact_e = float(kw @ (interp @ mu_pan[e] - mu0))
        val[i] += exact_e - naive_e

    return val
