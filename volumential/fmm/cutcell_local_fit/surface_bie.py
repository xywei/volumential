# SPDX-License-Identifier: MIT
"""Singular/near-singular surface double-layer BIE quadrature and solver.

Implements 4-triangle Duffy self-panel quadrature, adaptive near-panel BIE
corrections, FMM-accelerated GMRES for the interior Dirichlet double-layer
equation, and separable sinh-rule evaluation of the interior double-layer
potential.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import LinearOperator, gmres
from scipy.spatial import KDTree as cKDTree

from volumential.fmm.classical_kernels_native import (
    AdaptiveClassicalFMM,
    classical_direct_eval,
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


_SELF_PANEL_DUFFY_CACHE: dict[tuple[int, int, int, bytes, bytes], np.ndarray] = {}
_NEAR_PANEL_BIE_CACHE: dict[tuple[int, int, bytes, bytes], csr_matrix] = {}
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
        id(mesh.surface),
        mesh.order,
        int(duffy_order),
        mesh.charts.tobytes(),
        mesh.boxes.tobytes(),
    )
    cached = _SELF_PANEL_DUFFY_CACHE.get(cache_key)
    if cached is not None:
        return cached

    n_pan = mesh.n_panels
    p = mesh.order
    p2 = p * p
    xi_all, eta_all, ref_w, lu, lv = _canonical_self_panel_duffy_rule(
        p, int(duffy_order)
    )
    n_q = xi_all.shape[1]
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

    if len(_SELF_PANEL_DUFFY_CACHE) >= _MAX_BIE_CACHE_ENTRIES:
        _SELF_PANEL_DUFFY_CACHE.pop(next(iter(_SELF_PANEL_DUFFY_CACHE)))
    _SELF_PANEL_DUFFY_CACHE[cache_key] = corr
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
        id(mesh.surface),
        mesh.order,
        mesh.charts.tobytes(),
        mesh.boxes.tobytes(),
    )
    cached = _NEAR_PANEL_BIE_CACHE.get(cache_key)
    if cached is not None:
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
    lu_u = _lagrange_matrix_1d(g_p, gu_f)
    lv_u = _lagrange_matrix_1d(g_p, gv_f)
    interp_up = (lu_u[:, :, None] * lv_u[:, None, :]).reshape(len(gu_f), p2)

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

    rows_i: list[np.ndarray] = []
    cols_j: list[np.ndarray] = []
    vals_v: list[np.ndarray] = []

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

        x_e = mesh.nodes[e]
        n_e = mesh.normals[e]
        w_e = mesh.weights[e]
        b_e = mesh.boxes[e]
        u0_b, u1_b, v0_b, v1_b = (
            float(b_e[0]),
            float(b_e[1]),
            float(b_e[2]),
            float(b_e[3]),
        )
        ch_e = int(mesh.charts[e])
        col_base = e * p2
        col_range = np.arange(col_base, col_base + p2, dtype=np.int64)

        xi_c = pts[cand_pts]
        diff_c = xi_c[:, None, :] - x_e[None, :, :]
        r2_c = np.sum(diff_c * diff_c, axis=2)
        jmin_c = np.argmin(r2_c, axis=1)
        dmin_c = np.sqrt(r2_c[np.arange(len(cand_pts)), jmin_c])

        m_up = (dmin_c >= sinh_ratio * l_e) & (dmin_c < far_ratio * l_e)
        m_sh = dmin_c < sinh_ratio * l_e

        if m_up.any():
            idx_u = cand_pts[m_up]
            hu = 0.5 * (u1_b - u0_b)
            hv = 0.5 * (v1_b - v0_b)
            um = 0.5 * (u0_b + u1_b)
            vm = 0.5 * (v0_b + v1_b)
            jet_u = mesh.surface.eval_jet(
                np.full(len(gu_f), ch_e, dtype=np.int64),
                um + hu * gu_f,
                vm + hv * gv_f,
            )
            nu, au = mesh.surface.eval_normals_and_area(jet_u)
            pu = jet_u[:, 0, :]
            wu = au * (hu * hv) * w2_f
            xu_t = pts[idx_u]
            df_u = xu_t[:, None, :] - pu[None, :, :]
            r2_u = np.sum(df_u * df_u, axis=2)
            k_up = (
                np.sum(df_u * nu[None, :, :], axis=2)
                / (4.0 * math.pi * (np.maximum(r2_u, 1.0e-300) ** 1.5))
            ) * wu[None, :]
            row_ex = k_up @ interp_up
            df_n = diff_c[m_up]
            r2_n = r2_c[m_up]
            k_nv = (
                np.sum(df_n * n_e[None, :, :], axis=2)
                / (4.0 * math.pi * (np.maximum(r2_n, 1.0e-300) ** 1.5))
            ) * w_e[None, :]
            delta = row_ex - k_nv
            diag = -np.sum(delta, axis=1)
            rows_i.append(np.repeat(idx_u, p2 + 1))
            cols_j.append(
                np.concatenate(
                    [np.tile(col_range, (len(idx_u), 1)), idx_u[:, None]], axis=1
                ).ravel()
            )
            vals_v.append(np.concatenate([delta, diag[:, None]], axis=1).ravel())

        if m_sh.any():
            idx_s = cand_pts[m_sh]
            m_s = len(idx_s)
            xs_t = pts[idx_s]
            jm_s = jmin_c[m_sh]
            u_s = 0.5 * (u0_b + u1_b) + 0.5 * (u1_b - u0_b) * g_p[jm_s // p]
            v_s = 0.5 * (v0_b + v1_b) + 0.5 * (v1_b - v0_b) * g_p[jm_s % p]
            ch_vec = np.full(m_s, ch_e, dtype=np.int64)
            # Vectorized projected Gauss-Newton for all m_s edge-close nodes
            for _ in range(5):
                jl = mesh.surface.eval_jet(ch_vec, u_s, v_s)
                rl = jl[:, 0, :] - xs_t
                xu_l, xv_l = jl[:, 1, :], jl[:, 2, :]
                huu = np.sum(xu_l * xu_l, axis=1)
                huv = np.sum(xu_l * xv_l, axis=1)
                hvv = np.sum(xv_l * xv_l, axis=1)
                det = huu * hvv - huv * huv
                ok_d = det > 1.0e-24
                gu_l = np.sum(rl * xu_l, axis=1)
                gv_l = np.sum(rl * xv_l, axis=1)
                safe_det = np.where(ok_d, det, 1.0)
                du_l = np.where(ok_d, (hvv * gu_l - huv * gv_l) / safe_det, 0.0)
                dv_l = np.where(ok_d, (huu * gv_l - huv * gu_l) / safe_det, 0.0)
                u_s = np.clip(u_s - du_l, u0_b, u1_b)
                v_s = np.clip(v_s - dv_l, v0_b, v1_b)
            j_fin = mesh.surface.eval_jet(ch_vec, u_s, v_s)
            h_d = np.linalg.norm(xs_t - j_fin[:, 0, :], axis=1)
            lu_sc = np.maximum(np.linalg.norm(j_fin[:, 1, :], axis=1), 1.0e-12)
            lv_sc = np.maximum(np.linalg.norm(j_fin[:, 2, :], axis=1), 1.0e-12)
            hu_arr = np.maximum(h_d / lu_sc, 1.0e-12)
            hv_arr = np.maximum(h_d / lv_sc, 1.0e-12)

            # Collect all quadrature points for this panel in one batch
            u_cat: list[np.ndarray] = []
            v_cat: list[np.ndarray] = []
            w_cat: list[np.ndarray] = []
            pt_ptrs = np.zeros(m_s + 1, dtype=np.int64)
            for q_loc in range(m_s):
                uv_q, uw_q = _sinh_1d_fast(
                    u0_b, u1_b, float(u_s[q_loc]), float(hu_arr[q_loc])
                )
                vv_q, vw_q = _sinh_1d_fast(
                    v0_b, v1_b, float(v_s[q_loc]), float(hv_arr[q_loc])
                )
                uu_g, vv_g = np.meshgrid(uv_q, vv_q, indexing="ij")
                w2_g = np.outer(uw_q, vw_q).ravel()
                u_cat.append(uu_g.ravel())
                v_cat.append(vv_g.ravel())
                w_cat.append(w2_g)
                pt_ptrs[q_loc + 1] = pt_ptrs[q_loc] + len(w2_g)

            tot_q = int(pt_ptrs[-1])
            if tot_q == 0:
                continue
            u_all = np.concatenate(u_cat)
            v_all = np.concatenate(v_cat)
            w_all = np.concatenate(w_cat)
            jet_q = mesh.surface.eval_jet(
                np.full(tot_q, ch_e, dtype=np.int64), u_all, v_all
            )
            nrm_q, area_q = mesh.surface.eval_normals_and_area(jet_q)
            owner = np.repeat(np.arange(m_s, dtype=np.int64), np.diff(pt_ptrs))
            df_q = xs_t[owner] - jet_q[:, 0, :]
            r2_q = np.sum(df_q * df_q, axis=1)
            kw_all = (
                np.sum(df_q * nrm_q, axis=1)
                / (4.0 * math.pi * (np.maximum(r2_q, 1.0e-300) ** 1.5))
            ) * (area_q * w_all)
            tu_q = 2.0 * (u_all - u0_b) / (u1_b - u0_b) - 1.0
            tv_q = 2.0 * (v_all - v0_b) / (v1_b - v0_b) - 1.0
            lu_q = _lagrange_matrix_1d(g_p, tu_q)
            lv_q = _lagrange_matrix_1d(g_p, tv_q)

            df_n = diff_c[m_sh]
            r2_n = r2_c[m_sh]
            k_nv = (
                np.sum(df_n * n_e[None, :, :], axis=2)
                / (4.0 * math.pi * (np.maximum(r2_n, 1.0e-300) ** 1.5))
            ) * w_e[None, :]
            row_ex_s = np.empty((m_s, p2), dtype=np.float64)
            for q_loc in range(m_s):
                s0, s1 = int(pt_ptrs[q_loc]), int(pt_ptrs[q_loc + 1])
                # Sum_q kw_q * lu_q[a] * lv_q[b] = (lu_q * kw_q[:, None]).T @ lv_q
                row_ex_s[q_loc] = (
                    (lu_q[s0:s1] * kw_all[s0:s1, None]).T @ lv_q[s0:s1]
                ).ravel()
            delta_s = row_ex_s - k_nv
            diag_s = -np.sum(delta_s, axis=1)
            rows_i.append(np.repeat(idx_s, p2 + 1))
            cols_j.append(
                np.concatenate(
                    [np.tile(col_range, (m_s, 1)), idx_s[:, None]], axis=1
                ).ravel()
            )
            vals_v.append(np.concatenate([delta_s, diag_s[:, None]], axis=1).ravel())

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
    if len(_NEAR_PANEL_BIE_CACHE) >= _MAX_BIE_CACHE_ENTRIES:
        _NEAR_PANEL_BIE_CACHE.pop(next(iter(_NEAR_PANEL_BIE_CACHE)))
    _NEAR_PANEL_BIE_CACHE[cache_key] = near_csr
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
    mu_foot = np.zeros(n_tgt, dtype=np.float64)
    foot_panel = np.full(n_tgt, -1, dtype=np.int64)
    foot_u = np.empty(n_tgt, dtype=np.float64)
    foot_v = np.empty(n_tgt, dtype=np.float64)
    for i in range(n_tgt):
        ch_i = int(can_charts[i])
        u_i, v_i = float(can_u[i]), float(can_v[i])
        cand_e = np.flatnonzero(mesh.charts == ch_i)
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
                (mesh.nodes[cand_e].mean(axis=1) - foot_res.foot[i][None, :]) ** 2,
                axis=1,
            )
            e_hit = int(cand_e[int(np.argmin(d2_c))])
        foot_panel[i] = e_hit
        b_e = mesh.boxes[e_hit]
        u_loc, v_loc = mesh.surface.clip_params_to_box(u_i, v_i, b_e)
        foot_u[i] = u_loc
        foot_v[i] = v_loc
        tu = np.clip(2.0 * (u_loc - b_e[0]) / (b_e[1] - b_e[0]) - 1.0, -1.0, 1.0)
        tv = np.clip(2.0 * (v_loc - b_e[2]) / (b_e[3] - b_e[2]) - 1.0, -1.0, 1.0)
        lu = _lagrange_matrix_1d(g_p, np.array([tu]))[0]
        lv = _lagrange_matrix_1d(g_p, np.array([tv]))[0]
        mu_foot[i] = float(lu @ mu_pan[e_hit].reshape(p, p) @ lv)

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
    pan_ctrs = mesh.nodes.mean(axis=1)
    pan_rads = np.sqrt(
        np.sum((mesh.nodes - pan_ctrs[:, None, :]) ** 2, axis=2).max(axis=1)
    )
    pan_tree = cKDTree(pan_ctrs)
    max_search = float(np.max(pan_rads + close_ratio * mesh.side_lengths))
    near_lists = pan_tree.query_ball_point(tgt, max_search)

    for i in range(n_tgt):
        cand_panels = near_lists[i]
        if not cand_panels:
            continue
        x_i = tgt[i]
        mu0 = float(mu_foot[i])
        for e in cand_panels:
            l_e = float(mesh.side_lengths[e])
            x_e = mesh.nodes[e]
            d_min = float(np.min(np.linalg.norm(x_e - x_i[None, :], axis=1)))
            if d_min > close_ratio * l_e:
                continue
            # Naive panel contribution to (mu - mu0)
            diff_e = x_i[None, :] - x_e
            r2_e = np.sum(diff_e * diff_e, axis=1)
            k_e = np.sum(diff_e * mesh.normals[e], axis=1) / (
                4.0 * math.pi * (np.maximum(r2_e, 1.0e-300) ** 1.5)
            )
            naive_e = float(np.sum(k_e * mesh.weights[e] * (mu_pan[e] - mu0)))

            # Center composite 1D-sinh split at the closest point on panel e
            b_e = mesh.boxes[e]
            ch_e = int(mesh.charts[e])
            if e == int(foot_panel[i]):
                u_s = float(foot_u[i])
                v_s = float(foot_v[i])
            else:
                j_min = int(np.argmin(r2_e))
                iu, iv = divmod(j_min, p)
                u_s = 0.5 * (b_e[0] + b_e[1]) + 0.5 * (b_e[1] - b_e[0]) * float(
                    g_p[iu]
                )
                v_s = 0.5 * (b_e[2] + b_e[3]) + 0.5 * (b_e[3] - b_e[2]) * float(
                    g_p[iv]
                )
                # Projected Gauss-Newton to land accurately on shared panel edges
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
