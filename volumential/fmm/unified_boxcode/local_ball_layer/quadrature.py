# SPDX-License-Identifier: MIT
"""1D Lagrange/graded rules, Duffy square tables, and 3D quadrant topology."""

from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.unified_boxcode.local_ball_layer.meshes import (
    SurfacePanelMesh3D,
)


def _lagrange_matrix_1d(src_nodes: np.ndarray, eval_pts: np.ndarray) -> np.ndarray:
    """Build 1D barycentric Lagrange interpolation matrix ``(M, len(src))``."""
    x = np.asarray(src_nodes, dtype=np.float64)
    t = np.asarray(eval_pts, dtype=np.float64)
    diff_x = x[:, None] - x[None, :]
    np.fill_diagonal(diff_x, 1.0)
    bary_w = 1.0 / np.prod(diff_x, axis=1)

    dt = t[:, None] - x[None, :]
    exact_mask = np.abs(dt) < 1e-14
    safe_dt = np.where(exact_mask, 1.0, dt)
    terms = bary_w[None, :] / safe_dt
    mat = terms / np.sum(terms, axis=1, keepdims=True)
    exact_rows = np.any(exact_mask, axis=1)
    if np.any(exact_rows):
        mat[exact_rows] = exact_mask[exact_rows].astype(np.float64)
    return np.ascontiguousarray(mat, dtype=np.float64)


def _graded_rule_1d(
    a: float,
    b: float,
    sing_at_left: bool,
    *,
    n_grade: int,
    q_sub: int,
    ratio: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite dyadically graded Gauss--Legendre rule on ``[a, b]``."""
    gl_x, gl_w = leggauss(q_sub)
    length = b - a
    cuts = [0.0]
    for k in range(n_grade - 1, -1, -1):
        cuts.append(ratio**k)
    pts_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []
    for k in range(len(cuts) - 1):
        c0, c1 = cuts[k], cuts[k + 1]
        if sing_at_left:
            x0, x1 = a + c0 * length, a + c1 * length
        else:
            x0, x1 = b - c1 * length, b - c0 * length
        mid = 0.5 * (x0 + x1)
        half = 0.5 * (x1 - x0)
        pts_list.append(mid + half * gl_x)
        w_list.append(half * gl_w)
    return np.concatenate(pts_list), np.concatenate(w_list)


def _build_d4_permutations(q_ord: int) -> tuple[np.ndarray, np.ndarray]:
    """Return all 8 :math:`D_4` node permutations and corner permutations.

    Corner ordering is ``0:(-1,-1), 1:(+1,-1), 2:(-1,+1), 3:(+1,+1)``.
    For a panel grid indexed ``b = iu * q + iv``, ``d4_perms[pid, b]`` gives
    the source panel node index corresponding to canonical slot ``b``.
    """
    n_b = q_ord * q_ord
    perms = np.empty((8, n_b), dtype=np.int32)
    corner_perms = np.empty((8, 4), dtype=np.int32)
    c_coords = [(0, 0), (1, 0), (0, 1), (1, 1)]
    c_idx_map = {xy: i for i, xy in enumerate(c_coords)}

    pid = 0
    for swap in (False, True):
        for flip_u in (False, True):
            for flip_v in (False, True):
                for iu in range(q_ord):
                    for iv in range(q_ord):
                        su = (q_ord - 1 - iu) if flip_u else iu
                        sv = (q_ord - 1 - iv) if flip_v else iv
                        if swap:
                            su, sv = sv, su
                        perms[pid, iu * q_ord + iv] = su * q_ord + sv
                for ci, (cu, cv) in enumerate(c_coords):
                    su = (1 - cu) if flip_u else cu
                    sv = (1 - cv) if flip_v else cv
                    if swap:
                        su, sv = sv, su
                    corner_perms[pid, ci] = c_idx_map[(su, sv)]
                pid += 1
    return perms, corner_perms


def _duffy_square_rule(
    xi0: float,
    eta0: float,
    *,
    n_rad: int,
    n_ang: int,
    delta_sinh: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build polar/sinh Duffy rule on ``[-1, 1]^2`` around ``(xi0, eta0)``.

    Splits ``[-1, 1]^2`` into up to 4 non-degenerate triangles with apex
    ``(xi0, eta0)`` parameterized by true polar angle :math:`\\theta` around
    the apex (eliminating the :math:`O(1/h)` tangential peak on thin edge
    triangles!) and normalized radial variable :math:`s \\in [0, 1]` (or
    :math:`s = \\delta \\sinh(\\tau)` for near-singular neighbor panels).
    """
    gl_s, gw_s = leggauss(n_rad)
    gl_th, gw_th = leggauss(n_ang)
    if delta_sinh is not None:
        d = max(float(delta_sinh), 1e-4)
        tau_max = math.asinh(1.0 / d)
        tau = 0.5 * tau_max * (gl_s + 1.0)
        s_vals = d * np.sinh(tau)
        ds_w = 0.5 * tau_max * d * np.cosh(tau) * gw_s
    else:
        s_vals = 0.5 * (gl_s + 1.0)
        ds_w = 0.5 * gw_s

    xi_list: list[np.ndarray] = []
    eta_list: list[np.ndarray] = []
    w_list: list[np.ndarray] = []

    def _add_triangle(
        h_perp: float,
        sign_perp: float,
        par0: float,
        is_xi_perp: bool,
    ) -> None:
        # Sinh-angular map along the opposite edge:
        # par(psi) = par0 + h_perp * sinh(psi), d(par)/d(psi) = h_perp * cosh(psi).
        # Splitting [p_min, p_max] into two panels at psi=0 (when 0 lies inside
        # and the span is wide) places the skewed-metric branch points at an
        # endpoint rather than the midpoint, yielding 1e-9+ accuracy on skewed
        # curved panels with only 2 * (n_ang // 2) angular nodes.
        p_min = math.asinh((-1.0 - par0) / h_perp)
        p_max = math.asinh((1.0 - par0) / h_perp)
        if p_min < -0.25 and p_max > 0.25 and (p_max - p_min) > 2.5 and n_ang >= 8:
            n_lo = n_ang // 2
            n_hi = n_ang - n_lo
            gx_lo, gw_lo = leggauss(n_lo)
            gx_hi, gw_hi = leggauss(n_hi)
            psi_lo = 0.5 * p_min * (1.0 - gx_lo)
            w_lo = 0.5 * (-p_min) * gw_lo
            psi_hi = 0.5 * p_max * (1.0 + gx_hi)
            w_hi = 0.5 * p_max * gw_hi
            psi = np.concatenate([psi_lo, psi_hi])
            w_psi = np.concatenate([w_lo, w_hi])
        else:
            p_mid = 0.5 * (p_min + p_max)
            p_half = 0.5 * (p_max - p_min)
            psi = p_mid + p_half * gl_th
            w_psi = p_half * gw_th
        dpar = h_perp * np.sinh(psi)
        jac_par = h_perp * np.cosh(psi)

        ss = s_vals[:, None]
        par_pts = par0 + ss * dpar[None, :]
        perp_pts = np.broadcast_to(
            (xi0 if is_xi_perp else eta0) + ss * (sign_perp * h_perp),
            par_pts.shape,
        )
        w_tri = (ds_w * s_vals)[:, None] * (w_psi * h_perp * jac_par)[None, :]
        if is_xi_perp:
            xi_list.append(perp_pts.ravel())
            eta_list.append(par_pts.ravel())
        else:
            xi_list.append(par_pts.ravel())
            eta_list.append(perp_pts.ravel())
        w_list.append(w_tri.ravel())

    # 4 edges: right (xi=+1), left (xi=-1), top (eta=+1), bottom (eta=-1)
    if 1.0 - xi0 > 1e-12:
        _add_triangle(1.0 - xi0, 1.0, eta0, is_xi_perp=True)
    if 1.0 + xi0 > 1e-12:
        _add_triangle(1.0 + xi0, -1.0, eta0, is_xi_perp=True)
    if 1.0 - eta0 > 1e-12:
        _add_triangle(1.0 - eta0, 1.0, xi0, is_xi_perp=False)
    if 1.0 + eta0 > 1e-12:
        _add_triangle(1.0 + eta0, -1.0, xi0, is_xi_perp=False)

    return np.concatenate(xi_list), np.concatenate(eta_list), np.concatenate(w_list)


def _build_3d_ref_duffy_tables(
    quad_order: int, tol: float
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build canonical SW-quadrant Duffy and sinh-Duffy interpolation tables."""
    gl_x, _ = leggauss(quad_order)
    half_q = quad_order // 2
    n_t = half_q * half_q
    n_b = quad_order * quad_order

    if tol < 1e-7:
        n_rad_self, n_ang_self = 10, 16
        n_rad_nbr, n_ang_nbr = 10, 12
    else:
        n_rad_self, n_ang_self = 8, 12
        n_rad_nbr, n_ang_nbr = 8, 10

    m_self = 4 * n_rad_self * n_ang_self
    m_edge = 3 * n_rad_nbr * n_ang_nbr
    m_corner = 2 * n_rad_nbr * n_ang_nbr

    def _lagrange_2d(xi: np.ndarray, eta: np.ndarray) -> np.ndarray:
        lu = _lagrange_matrix_1d(gl_x, xi)  # (M, q)
        lv = _lagrange_matrix_1d(gl_x, eta)  # (M, q)
        return (lu[:, :, None] * lv[:, None, :]).reshape(len(xi), n_b)

    l_self = np.empty((n_t, m_self, n_b), dtype=np.float64)
    w_self = np.empty((n_t, m_self), dtype=np.float64)
    l_e1 = np.empty((n_t, m_edge, n_b), dtype=np.float64)
    w_e1 = np.empty((n_t, m_edge), dtype=np.float64)
    l_e2 = np.empty((n_t, m_edge, n_b), dtype=np.float64)
    w_e2 = np.empty((n_t, m_edge), dtype=np.float64)
    l_cor = np.empty((n_t, m_corner, n_b), dtype=np.float64)
    w_cor = np.empty((n_t, m_corner), dtype=np.float64)

    a = 0
    for iu in range(half_q):
        xi_a = float(gl_x[iu])
        for iv in range(half_q):
            eta_a = float(gl_x[iv])
            # 0. Self panel: apex (xi_a, eta_a)
            xs, ys, ws = _duffy_square_rule(
                xi_a, eta_a, n_rad=n_rad_self, n_ang=n_ang_self
            )
            l_self[a] = _lagrange_2d(xs, ys)
            w_self[a] = ws

            # 1. Edge-1 neighbor (West edge u=-1, matching v): apex (-1, eta_a)
            d1 = max(0.5 * (1.0 + xi_a), 0.01)
            x1, y1, w1 = _duffy_square_rule(
                -1.0, eta_a, n_rad=n_rad_nbr, n_ang=n_ang_nbr, delta_sinh=d1
            )
            l_e1[a] = _lagrange_2d(x1, y1)
            w_e1[a] = w1

            # 2. Edge-2 neighbor (South edge v=-1, matching u): apex (xi_a, -1)
            d2 = max(0.5 * (1.0 + eta_a), 0.01)
            x2, y2, w2 = _duffy_square_rule(
                xi_a, -1.0, n_rad=n_rad_nbr, n_ang=n_ang_nbr, delta_sinh=d2
            )
            l_e2[a] = _lagrange_2d(x2, y2)
            w_e2[a] = w2

            # 3. Corner neighbor (shared SW corner (-1, -1))
            dc = max(0.5 * math.hypot(1.0 + xi_a, 1.0 + eta_a), 0.01)
            xc, yc, wc = _duffy_square_rule(
                -1.0, -1.0, n_rad=n_rad_nbr, n_ang=n_ang_nbr, delta_sinh=dc
            )
            l_cor[a] = _lagrange_2d(xc, yc)
            w_cor[a] = wc
            a += 1

    return {
        "self": (np.ascontiguousarray(l_self), np.ascontiguousarray(w_self)),
        "edge1": (np.ascontiguousarray(l_e1), np.ascontiguousarray(w_e1)),
        "edge2": (np.ascontiguousarray(l_e2), np.ascontiguousarray(w_e2)),
        "corner": (np.ascontiguousarray(l_cor), np.ascontiguousarray(w_cor)),
    }


def _build_3d_quadrant_topology(
    mesh: SurfacePanelMesh3D,
) -> dict[str, np.ndarray]:
    """Build ``D_4``-canonical 4-quadrant local-ball topology for *mesh*."""
    q_ord = mesh.quad_order
    half_q = q_ord // 2
    n_t = half_q * half_q
    n_panels = mesh.n_panels
    n_quads = 4 * n_panels

    d4_perms, d4_corners = _build_d4_permutations(q_ord)
    # Canonical SW target permutations for quadrants 0:SW, 1:SE, 2:NW, 3:NE
    # In _build_d4_permutations order: swap=False -> (flip_u, flip_v) = 0,1,2,3
    # pid=0: (F,F) SW, pid=1: (F,T) NW, pid=2: (T,F) SE, pid=3: (T,T) NE
    quad_self_pid = (0, 2, 1, 3)

    # Hash panel corner coordinates into integer vertex IDs
    corners = mesh.panel_corners  # (n_panels, 4, 3)
    scale = 1.0 / max(mesh.min_panel_h * 1e-4, 1e-10)
    vert_map: dict[tuple[int, int, int], int] = {}
    pan_vids = np.empty((n_panels, 4), dtype=np.int32)
    vert_to_pans: dict[int, list[int]] = {}
    for p in range(n_panels):
        for ci in range(4):
            key = (
                round(float(corners[p, ci, 0]) * scale),
                round(float(corners[p, ci, 1]) * scale),
                round(float(corners[p, ci, 2]) * scale),
            )
            vid = vert_map.get(key)
            if vid is None:
                vid = len(vert_map)
                vert_map[key] = vid
                vert_to_pans[vid] = []
            pan_vids[p, ci] = vid
            vert_to_pans[vid].append(p)

    # Canonical SW local node indices inside a panel
    sw_nodes = np.array(
        [iu * q_ord + iv for iu in range(half_q) for iv in range(half_q)],
        dtype=np.int32,
    )

    quad_t_pan = np.empty(n_quads, dtype=np.int32)
    quad_t_nodes = np.empty((n_quads, n_t), dtype=np.int32)
    quad_s_pans = np.zeros((n_quads, 4), dtype=np.int32)
    quad_s_perms = np.zeros((n_quads, 4), dtype=np.int32)
    quad_masks = np.zeros((n_quads, 4), dtype=np.float64)

    def _find_edge_perm(pan: int, v00: int, v_other: int, slot: int) -> int:
        pv = pan_vids[pan]
        for pid in range(8):
            cp = d4_corners[pid]
            if pv[cp[0]] == v00 and pv[cp[slot]] == v_other:
                return pid
        raise RuntimeError(
            f"Failed to orient edge neighbor panel {pan} "
            f"for vertices ({v00}, {v_other})"
        )

    def _find_corner_perm(pan: int, v00: int) -> int:
        pv = pan_vids[pan]
        for pid in range(8):
            if pv[d4_corners[pid, 0]] == v00:
                return pid
        raise RuntimeError(
            f"Failed to orient corner neighbor panel {pan} for vertex {v00}"
        )

    q_idx = 0
    for p in range(n_panels):
        pv = pan_vids[p]
        for qid in range(4):
            spid = quad_self_pid[qid]
            cp = d4_corners[spid]
            v_c = int(pv[cp[0]])  # canonical 00 corner
            v_e2 = int(pv[cp[1]])  # canonical 10 corner (South edge)
            v_e1 = int(pv[cp[2]])  # canonical 01 corner (West edge)

            quad_t_pan[q_idx] = p
            quad_t_nodes[q_idx] = d4_perms[spid, sw_nodes]

            # Slot 0: self panel
            quad_s_pans[q_idx, 0] = p
            quad_s_perms[q_idx, 0] = spid
            quad_masks[q_idx, 0] = 1.0

            cands = [nb for nb in vert_to_pans[v_c] if nb != p]
            e1_pan = -1
            e2_pan = -1
            cor_pan = -1
            for nb in cands:
                nb_v = {int(v) for v in pan_vids[nb]}
                has_e1 = v_e1 in nb_v
                has_e2 = v_e2 in nb_v
                if has_e1:
                    e1_pan = nb
                elif has_e2:
                    e2_pan = nb
                else:
                    cor_pan = nb

            if e1_pan >= 0:
                quad_s_pans[q_idx, 1] = e1_pan
                quad_s_perms[q_idx, 1] = _find_edge_perm(e1_pan, v_c, v_e1, 2)
                quad_masks[q_idx, 1] = 1.0
            if e2_pan >= 0:
                quad_s_pans[q_idx, 2] = e2_pan
                quad_s_perms[q_idx, 2] = _find_edge_perm(e2_pan, v_c, v_e2, 1)
                quad_masks[q_idx, 2] = 1.0
            if cor_pan >= 0:
                quad_s_pans[q_idx, 3] = cor_pan
                quad_s_perms[q_idx, 3] = _find_corner_perm(cor_pan, v_c)
                quad_masks[q_idx, 3] = 1.0

            q_idx += 1

    # Flat mapping from (n_quads, n_t) back to (n_panels * n_b,)
    quad_to_flat = (
        quad_t_pan[:, None] * (q_ord * q_ord) + quad_t_nodes
    ).reshape(-1)
    flat_to_quad = np.empty_like(quad_to_flat)
    flat_to_quad[quad_to_flat] = np.arange(len(quad_to_flat), dtype=np.int32)

    return {
        "d4_perms": np.ascontiguousarray(d4_perms, dtype=np.int32),
        "quad_t_pan": np.ascontiguousarray(quad_t_pan, dtype=np.int32),
        "quad_t_nodes": np.ascontiguousarray(quad_t_nodes, dtype=np.int32),
        "quad_s_pans": np.ascontiguousarray(quad_s_pans, dtype=np.int32),
        "quad_s_perms": np.ascontiguousarray(quad_s_perms, dtype=np.int32),
        "quad_masks": np.ascontiguousarray(quad_masks, dtype=np.float64),
        "quad_to_flat": np.ascontiguousarray(quad_to_flat, dtype=np.int32),
        "flat_to_quad": np.ascontiguousarray(flat_to_quad, dtype=np.int32),
    }

