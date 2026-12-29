# SPDX-License-Identifier: MIT
"""Two-stage 2D-wedge operators, kite quad builders, and Redheffer helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import numpy as np
from scipy.linalg import lu_factor

from volumential.fmm.recursive_3d_rcip import (
    RedhefferScattering,
    VertexFace3D,
    WedgeRCIPBlock,
    _build_2side_step_ops,
    build_2d_wedge_rcip_block,
    redheffer_apply,
    redheffer_star,
)
from volumential.fmm.vertex_rcip_hardening.geometry import _make_flat_bilinear_face
from volumential.fmm.vertex_rcip_hardening.quadrature import (
    _bary_matrix_quiet,
    _eval_face_quad_nodes_fast,
    _gl_panel,
    _quad_n_dof,
    eval_face_quad_block_hardened,
)


@lru_cache(maxsize=256)
def _get_2d_wedge_defect_cached(
    theta_q: float,
    gamma_q: float,
    p_u: int,
    n_deep: int,
) -> tuple[WedgeRCIPBlock, np.ndarray, np.ndarray]:
    """Build and cache 2D normal-plane wedge RCIP block, inverse, and defect."""
    wblk = build_2d_wedge_rcip_block(
        theta_q,
        gamma=gamma_q,
        p_u=p_u,
        n_deep=n_deep,
        include_unwind=True,
        use_doubling=True,
    )
    r_cb_inv = np.linalg.inv(wblk.r_cb)
    delta_m = r_cb_inv - (np.eye(4 * p_u, dtype=float) + wblk.k_2d_coarse)
    return wblk, r_cb_inv, delta_m


def _edge_station_indices(
    side_a: str,
    side_b: str,
    p_across: int,
    p_along: int | None = None,
) -> list[np.ndarray]:
    """Return per-station ``4*p_across`` indices in a ``4*p_across*p_along`` map."""
    p_al = p_across if p_along is None else p_along
    nq = p_across * p_al
    out: list[np.ndarray] = []
    for q in range(p_al):
        ia = (
            np.arange(p_across) * p_al + q
            if side_a == "u0"
            else q * p_across + np.arange(p_across)
        )
        ib = (
            np.arange(p_across) * p_al + q
            if side_b == "u0"
            else q * p_across + np.arange(p_across)
        )
        out.append(np.concatenate([ia, nq + ib, 2 * nq + ia, 3 * nq + ib]))
    return out


def _side_quad(
    fi: int,
    side: str,
    xi_a: float,
    xi_b: float,
    eta_a: float,
    eta_b: float,
    order: int | tuple[int, int],
) -> tuple[int, float, float, float, float, int | tuple[int, int]]:
    """Map ``(across-edge xi, along-edge eta)`` to face quad bounds and order."""
    if side == "u0":
        return (fi, xi_a, xi_b, eta_a, eta_b, order)
    ord_v0: int | tuple[int, int] = (
        (order[1], order[0]) if isinstance(order, tuple) else order
    )
    return (fi, eta_a, eta_b, xi_a, xi_b, ord_v0)


def _detect_vertex_edges_signed(
    faces: tuple[VertexFace3D, ...],
) -> tuple[
    list[tuple[int, str, int, str, float, float, float]],
    list[tuple[int, str]],
]:
    """Detect non-coplanar geometric edge pairs meeting at ``(u=0, v=0)``.

    Computes the exact interior dihedral angle in ``(0, 2*pi)`` (supporting
    convex acute, right, obtuse, and re-entrant edges) and physical
    perpendicular strip widths across both incident faces.
    """
    rays: list[tuple[int, str, np.ndarray, np.ndarray, float, np.ndarray]] = []
    eps = 1e-5
    for fi, face in enumerate(faces):
        p0, _, _ = face.eval_fn(np.array([0.0]), np.array([0.0]))
        p0_v = p0[0]
        # Side u0: edge along u=0 (v varies), across-edge is u
        pe, _, _ = face.eval_fn(np.array([0.0]), np.array([eps]))
        t_u0 = pe[0] - p0_v
        t_u0 = t_u0 / max(float(np.linalg.norm(t_u0)), 1e-15)
        pm, nm, _ = face.eval_fn(np.array([0.0]), np.array([0.5]))
        pf, _, _ = face.eval_fn(np.array([1.0]), np.array([0.5]))
        d_perp = (pf[0] - pm[0]) - float(np.dot(pf[0] - pm[0], t_u0)) * t_u0
        w_u = float(np.linalg.norm(d_perp))
        in_u = d_perp / max(w_u, 1e-15)
        rays.append((fi, "u0", t_u0, nm[0], w_u, in_u))

        # Side v0: edge along v=0 (u varies), across-edge is v
        pe_v, _, _ = face.eval_fn(np.array([eps]), np.array([0.0]))
        t_v0 = pe_v[0] - p0_v
        t_v0 = t_v0 / max(float(np.linalg.norm(t_v0)), 1e-15)
        pm_v, nm_v, _ = face.eval_fn(np.array([0.5]), np.array([0.0]))
        pf_v, _, _ = face.eval_fn(np.array([0.5]), np.array([1.0]))
        d_perp_v = (
            (pf_v[0] - pm_v[0]) - float(np.dot(pf_v[0] - pm_v[0], t_v0)) * t_v0
        )
        w_v = float(np.linalg.norm(d_perp_v))
        in_v = d_perp_v / max(w_v, 1e-15)
        rays.append((fi, "v0", t_v0, nm_v[0], w_v, in_v))

    used = [False] * len(rays)
    edge_pairs: list[tuple[int, str, int, str, float, float, float]] = []
    unpaired: list[tuple[int, str]] = []
    for i, (fi, si, ti, ni, wi, _ini) in enumerate(rays):
        if used[i]:
            continue
        best_j = -1
        best_dot = -1.0
        for j in range(i + 1, len(rays)):
            if used[j]:
                continue
            fj, _sj, tj, _nj, _wj, _inj = rays[j]
            if fi == fj:
                continue
            d_val = float(np.dot(ti, tj))
            if d_val > 0.995 and d_val > best_dot:
                best_dot = d_val
                best_j = j
        if best_j >= 0:
            fj, sj, _tj, nj, wj, inj = rays[best_j]
            used[i] = True
            used[best_j] = True
            if (
                float(np.linalg.norm(ni - nj)) < 1e-5
                and faces[fi].plane_id >= 0
                and faces[fi].plane_id == faces[fj].plane_id
            ):
                unpaired.append((fi, si))
                unpaired.append((fj, sj))
            else:
                ang = math.acos(float(np.clip(-np.dot(ni, nj), -1.0, 1.0)))
                dih = (
                    (2.0 * math.pi - ang) if float(np.dot(inj, ni)) > 0.0 else ang
                )
                edge_pairs.append((fi, si, fj, sj, dih, wi, wj))
        else:
            used[i] = True
            unpaired.append((fi, si))
    return edge_pairs, unpaired


def _eval_face_obj_quads_mat(
    quads_t: Sequence[
        tuple[VertexFace3D, float, float, float, float, int | tuple[int, int]]
    ],
    quads_s: Sequence[
        tuple[VertexFace3D, float, float, float, float, int | tuple[int, int]]
    ],
    pde: str,
    param: float,
    same_group: bool = False,
    diff_only: bool = False,
) -> np.ndarray:
    """Assemble DLP kernel matrix between explicit ``VertexFace3D`` quad lists."""
    dt = np.complex128 if pde == "helmholtz" else np.float64
    pt_t = np.vstack(
        [
            _eval_face_quad_nodes_fast(f, ua, ub, va, vb, qo)[0]
            for f, ua, ub, va, vb, qo in quads_t
        ]
    )
    t_offs: list[int] = []
    t_sizes: list[int] = []
    t_cur = 0
    for _, _, _, _, _, qo in quads_t:
        sz = _quad_n_dof(qo)
        t_offs.append(t_cur)
        t_sizes.append(sz)
        t_cur += sz
    s_offs: list[int] = []
    s_sizes: list[int] = []
    s_cur = 0
    for _, _, _, _, _, qo in quads_s:
        sz = _quad_n_dof(qo)
        s_offs.append(s_cur)
        s_sizes.append(sz)
        s_cur += sz
    mat = np.zeros((t_cur, s_cur), dtype=dt)
    t_planes = [f.plane_id for f, _, _, _, _, _ in quads_t]
    for j, (fs, ua, ub, va, vb, qo_s) in enumerate(quads_s):
        col_sl = slice(s_offs[j], s_offs[j] + s_sizes[j])
        if same_group and fs.plane_id < 0:
            row_sl = slice(t_offs[j], t_offs[j] + t_sizes[j])
            mat[row_sl, col_sl] = eval_face_quad_block_hardened(
                pt_t[row_sl],
                fs,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=True,
                diff_only=diff_only,
            )
        active = [
            i
            for i, tp in enumerate(t_planes)
            if not (same_group and i == j)
            and not (fs.plane_id >= 0 and tp == fs.plane_id)
        ]
        if active:
            idx = np.concatenate(
                [
                    np.arange(t_offs[i], t_offs[i] + t_sizes[i])
                    for i in active
                ]
            )
            mat[idx, col_sl] = eval_face_quad_block_hardened(
                pt_t[idx],
                fs,
                ua,
                ub,
                va,
                vb,
                qo_s,
                pde,
                param,
                same_quad=False,
                diff_only=diff_only,
            )
    return mat


def _build_kite_core_step_ops(
    core_faces: Sequence[VertexFace3D],
    sub_core_faces: Sequence[VertexFace3D],
    shell_quads: Sequence[
        tuple[
            int,
            VertexFace3D,
            float,
            float,
            float,
            float,
            int | tuple[int, int],
        ]
    ],
    pc: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact ``(P_step, PW_step)`` on scale-invariant orthogonal kites."""
    n_f = len(core_faces)
    pc2 = pc * pc
    n_c = n_f * pc2
    n_s = sum(_quad_n_dof(q[6]) for q in shell_quads)
    p_step = np.zeros((n_c + n_s, n_c), dtype=float)
    pw_step = np.zeros((n_c, n_c + n_s), dtype=float)

    tc, wc = _gl_panel(pc, 0.0, 1.0)
    uu_c, vv_c = np.meshgrid(tc, tc, indexing="ij")
    w2d_c = (wc[:, None] * wc[None, :]).ravel()

    def _invert_bilinear_2d(
        face: VertexFace3D, pts_3d: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        p00, _, _ = face.eval_fn(np.array([0.0]), np.array([0.0]))
        p10, _, _ = face.eval_fn(np.array([1.0]), np.array([0.0]))
        p01, _, _ = face.eval_fn(np.array([0.0]), np.array([1.0]))
        p11, _, _ = face.eval_fn(np.array([1.0]), np.array([1.0]))
        c00, c10, c01, c11 = p00[0], p10[0], p01[0], p11[0]
        e1 = c10 - c00
        e2 = c01 - c00
        tw = c11 - c10 - c01 + c00
        ex = e1 / float(np.linalg.norm(e1))
        ey = e2 - float(np.dot(e2, ex)) * ex
        ey = ey / float(np.linalg.norm(ey))
        rel = pts_3d - c00[None, :]
        tx = rel @ ex
        ty = rel @ ey
        a1x, a1y = float(np.dot(e1, ex)), float(np.dot(e1, ey))
        a2x, a2y = float(np.dot(e2, ex)), float(np.dot(e2, ey))
        twx, twy = float(np.dot(tw, ex)), float(np.dot(tw, ey))
        det0 = a1x * a2y - a1y * a2x
        u = np.clip((a2y * tx - a2x * ty) / det0, 0.0, 1.0)
        v = np.clip((-a1y * tx + a1x * ty) / det0, 0.0, 1.0)
        for _ in range(8):
            rx = a1x * u + a2x * v + twx * u * v - tx
            ry = a1y * u + a2y * v + twy * u * v - ty
            j11 = a1x + twx * v
            j12 = a2x + twx * u
            j21 = a1y + twy * v
            j22 = a2y + twy * u
            det = j11 * j22 - j12 * j21
            du = -(j22 * rx - j12 * ry) / det
            dv = -(-j21 * rx + j11 * ry) / det
            u += du
            v += dv
            if float(np.max(np.abs(du) + np.abs(dv))) < 1e-14:
                break
        return u, v

    parent_w_phys: list[np.ndarray] = []
    for fi in range(n_f):
        _, _, jac_c = core_faces[fi].eval_fn(uu_c, vv_c)
        parent_w_phys.append(w2d_c * jac_c.ravel())

    for fi in range(n_f):
        pts_sc, _, w_sc = _eval_face_quad_nodes_fast(
            sub_core_faces[fi], 0.0, 1.0, 0.0, 1.0, pc
        )
        u_sc, v_sc = _invert_bilinear_2d(core_faces[fi], pts_sc)
        lu = _bary_matrix_quiet(tc, u_sc)
        lv = _bary_matrix_quiet(tc, v_sc)
        p_blk = (lu[:, :, None] * lv[:, None, :]).reshape(pc2, pc2)
        sl = slice(fi * pc2, (fi + 1) * pc2)
        p_step[sl, sl] = p_blk
        pw_step[sl, sl] = (p_blk.T * w_sc[None, :]) / parent_w_phys[fi][:, None]

    off = n_c
    for fi, f_obj, ua, ub, va, vb, qo in shell_quads:
        nq = _quad_n_dof(qo)
        pts_q, _, w_q = _eval_face_quad_nodes_fast(f_obj, ua, ub, va, vb, qo)
        u_q, v_q = _invert_bilinear_2d(core_faces[fi], pts_q)
        lu = _bary_matrix_quiet(tc, u_q)
        lv = _bary_matrix_quiet(tc, v_q)
        p_blk = (lu[:, :, None] * lv[:, None, :]).reshape(nq, pc2)
        sl_c = slice(fi * pc2, (fi + 1) * pc2)
        sl_b = slice(off, off + nq)
        p_step[sl_b, sl_c] = p_blk
        pw_step[sl_c, sl_b] = (p_blk.T * w_q[None, :]) / parent_w_phys[fi][:, None]
        off += nq

    for fi in range(n_f):
        sl_c = slice(fi * pc2, (fi + 1) * pc2)
        gram = pw_step[sl_c, :] @ p_step[:, sl_c]
        pw_step[sl_c, :] = np.linalg.solve(gram, pw_step[sl_c, :])
    return p_step, pw_step


def _unwind_2d_wedge_strip_quads(
    wblk: WedgeRCIPBlock,
    r_cb_inv: np.ndarray,
    sig_4p2: np.ndarray,
    face_a: VertexFace3D,
    side_a: str,
    face_b: VertexFace3D,
    side_b: str,
    wa_end: float,
    wb_end: float,
    eta_a: float,
    eta_b: float,
    p: int,
) -> list[
    tuple[
        list[tuple[VertexFace3D, float, float, float, float, int]],
        np.ndarray,
    ]
]:
    """Unwind a ``4*p^2`` 2D-wedge compressed edge strip across all dyadic levels."""
    n_src = sig_4p2.shape[1]
    p2 = p * p
    idx_q = _edge_station_indices(side_a, side_b, p)
    sig_batched = np.empty((4 * p, p * n_src), dtype=sig_4p2.dtype)
    for q in range(p):
        sig_batched[:, q * n_src : (q + 1) * n_src] = sig_4p2[idx_q[q], :]

    t_cur = r_cb_inv @ sig_batched
    p2_op, _ = _build_2side_step_ops(p)
    assert wblk.r_stack is not None
    r_stack = wblk.r_stack
    a_lap = wblk.a_lap
    assert r_stack is not None and a_lap is not None
    n_levels = len(r_stack) - 1
    n_c2 = 2 * p

    def _scatter_2p(arr_2p: np.ndarray) -> np.ndarray:
        out = np.empty((2 * p2, n_src), dtype=sig_4p2.dtype)
        for q in range(p):
            ia = np.arange(p) * p + q if side_a == "u0" else q * p + np.arange(p)
            ib = np.arange(p) * p + q if side_b == "u0" else q * p + np.arange(p)
            bq = arr_2p[:, q * n_src : (q + 1) * n_src]
            out[ia, :] = bq[:p, :]
            out[p2 + ib, :] = bq[p:, :]
        return out

    def _face_quad(
        f_obj: VertexFace3D, side: str, xi_lo: float, xi_hi: float
    ) -> tuple[VertexFace3D, float, float, float, float, int]:
        if side == "u0":
            return (f_obj, xi_lo, xi_hi, eta_a, eta_b, p)
        return (f_obj, eta_a, eta_b, xi_lo, xi_hi, p)

    shells: list[
        tuple[
            list[tuple[VertexFace3D, float, float, float, float, int]],
            np.ndarray,
        ]
    ] = []
    xi_hi = 1.0
    for step_i in range(n_levels):
        sig_o_2p = (r_stack[n_levels - step_i] @ t_cur)[n_c2:, :]
        xi_lo = 0.5 * xi_hi
        q_o = [
            _face_quad(face_a, side_a, xi_lo * wa_end, xi_hi * wa_end),
            _face_quad(face_b, side_b, xi_lo * wb_end, xi_hi * wb_end),
        ]
        shells.append((q_o, _scatter_2p(sig_o_2p)))
        t_cur = p2_op @ t_cur[:n_c2, :] - a_lap @ sig_o_2p
        xi_hi = xi_lo

    sig_base = r_stack[0] @ t_cur
    xi_lo = 0.5 * xi_hi
    shells.append(
        (
            [
                _face_quad(face_a, side_a, xi_lo * wa_end, xi_hi * wa_end),
                _face_quad(face_b, side_b, xi_lo * wb_end, xi_hi * wb_end),
            ],
            _scatter_2p(sig_base[n_c2:, :]),
        )
    )
    shells.append(
        (
            [
                _face_quad(face_a, side_a, 0.0, xi_lo * wa_end),
                _face_quad(face_b, side_b, 0.0, xi_lo * wb_end),
            ],
            _scatter_2p(sig_base[:n_c2, :]),
        )
    )
    return shells


def _eval_2d_wedge_strip_early_stop(
    targets: np.ndarray,
    wblk: WedgeRCIPBlock,
    r_cb_inv: np.ndarray,
    sig_e: np.ndarray,
    face_a: VertexFace3D,
    side_a: str,
    face_b: VertexFace3D,
    side_b: str,
    wa_end: float,
    wb_end: float,
    va: float,
    vb: float,
    p: int,
    pde: str,
    param: float,
    p_edge: int | None = None,
) -> np.ndarray:
    """Evaluate a 2D-wedge compressed edge strip with per-target early stop.

    Unwinds across-edge levels from outermost ``xi = 1`` inward and retires
    each target as soon as its distance to the remaining inner edge strip
    ``[0, xi_lo]`` exceeds ``1.5`` times the strip's perpendicular physical
    width (evaluating the exact compressed inner strip density at that level).
    Supports anisotropic ``(p_edge, p)`` across-edge vs. along-edge orders.
    """
    n_t = len(targets)
    n_src = sig_e.shape[1]
    u_out = np.zeros((n_src, n_t), dtype=sig_e.dtype)
    if n_t == 0:
        return u_out

    pe = p if p_edge is None else int(p_edge)
    nq_e = pe * p
    iq = _edge_station_indices(side_a, side_b, pe, p)
    s_b = np.empty((4 * pe, p * n_src), dtype=sig_e.dtype)
    for q in range(p):
        s_b[:, q * n_src : (q + 1) * n_src] = sig_e[iq[q], :]
    t_cur = r_cb_inv @ s_b
    p2_op, _ = _build_2side_step_ops(pe)
    r_stack = wblk.r_stack
    a_lap = wblk.a_lap
    assert r_stack is not None and a_lap is not None
    n_levels = len(r_stack) - 1
    n_c2 = 2 * pe

    def _scatter_2p(arr_2p: np.ndarray) -> np.ndarray:
        out = np.empty((2 * nq_e, n_src), dtype=sig_e.dtype)
        for q in range(p):
            idx_a = (
                np.arange(pe) * p + q
                if side_a == "u0"
                else q * pe + np.arange(pe)
            )
            idx_b = (
                np.arange(pe) * p + q
                if side_b == "u0"
                else q * pe + np.arange(pe)
            )
            blk_q = arr_2p[:, q * n_src : (q + 1) * n_src]
            out[idx_a, :] = blk_q[:pe, :]
            out[nq_e + idx_b, :] = blk_q[pe:, :]
        return out

    ord_u0: int | tuple[int, int] = (pe, p) if pe != p else p
    ord_v0: int | tuple[int, int] = (p, pe) if pe != p else p

    def _face_quad(
        face: VertexFace3D, side: str, s0: float, s1: float
    ) -> tuple[VertexFace3D, float, float, float, float, int | tuple[int, int]]:
        if side == "u0":
            return (face, s0, s1, va, vb, ord_u0)
        return (face, va, vb, s0, s1, ord_v0)

    def _core_bbox_and_width(
        xi_c: float,
    ) -> tuple[np.ndarray, np.ndarray, float]:
        pts_c: list[np.ndarray] = []
        w_max = 0.0
        for face, side, w_e in (
            (face_a, side_a, wa_end),
            (face_b, side_b, wb_end),
        ):
            s_hi = xi_c * w_e
            if side == "u0":
                u_arr = np.array([0.0, s_hi, 0.0, s_hi])
                v_arr = np.array([va, va, vb, vb])
            else:
                u_arr = np.array([va, va, vb, vb])
                v_arr = np.array([0.0, s_hi, 0.0, s_hi])
            c4 = face.eval_fn(u_arr, v_arr)[0]
            pts_c.append(c4)
            w_max = max(
                w_max,
                float(np.linalg.norm(c4[1] - c4[0])),
                float(np.linalg.norm(c4[3] - c4[2])),
            )
        all_c = np.vstack(pts_c)
        return np.min(all_c, axis=0), np.max(all_c, axis=0), max(w_max, 1e-15)

    def _eval_pair(
        t_idx: np.ndarray,
        s0_a: float,
        s1_a: float,
        s0_b: float,
        s1_b: float,
        sig_2p: np.ndarray,
    ) -> None:
        sig_sc = _scatter_2p(sig_2p)
        t_sub = targets[t_idx]
        for qi_p, (f_o, ua, ub, v0, v1, qo) in enumerate(
            (
                _face_quad(face_a, side_a, s0_a, s1_a),
                _face_quad(face_b, side_b, s0_b, s1_b),
            )
        ):
            blk = eval_face_quad_block_hardened(
                t_sub,
                f_o,
                ua,
                ub,
                v0,
                v1,
                qo,
                pde,
                param,
                high_accuracy_close=True,
            )
            u_out[:, t_idx] += (
                blk @ sig_sc[qi_p * nq_e : (qi_p + 1) * nq_e, :]
            ).T

    rem = np.arange(n_t, dtype=int)
    xi_hi = 1.0
    for step_i in range(n_levels):
        full_2p = r_stack[n_levels - step_i] @ t_cur
        sig_c_2p = full_2p[:n_c2, :]
        sig_o_2p = full_2p[n_c2:, :]
        xi_lo = 0.5 * xi_hi
        _eval_pair(
            rem,
            xi_lo * wa_end,
            xi_hi * wa_end,
            xi_lo * wb_end,
            xi_hi * wb_end,
            sig_o_2p,
        )

        clo, chi, w_core = _core_bbox_and_width(xi_lo)
        d_core = np.linalg.norm(
            np.maximum(
                np.maximum(
                    clo[None, :] - targets[rem], targets[rem] - chi[None, :]
                ),
                0.0,
            ),
            axis=-1,
        )
        done = d_core >= 1.5 * w_core
        if np.any(done):
            _eval_pair(
                rem[done], 0.0, xi_lo * wa_end, 0.0, xi_lo * wb_end, sig_c_2p
            )
            rem = rem[~done]
            if len(rem) == 0:
                return u_out
        t_cur = p2_op @ t_cur[:n_c2, :] - a_lap @ sig_o_2p
        xi_hi = xi_lo

    sig_base = r_stack[0] @ t_cur
    xi_lo = 0.5 * xi_hi
    _eval_pair(
        rem,
        xi_lo * wa_end,
        xi_hi * wa_end,
        xi_lo * wb_end,
        xi_hi * wb_end,
        sig_base[n_c2:, :],
    )
    _eval_pair(
        rem, 0.0, xi_lo * wa_end, 0.0, xi_lo * wb_end, sig_base[:n_c2, :]
    )
    return u_out


def _build_kite_core_faces(
    r_scale: float,
    fdatas: tuple[dict[str, Any], ...],
) -> list[VertexFace3D]:
    """Build scaled orthogonal-kite core faces at radius factor ``r_scale``."""
    out_c: list[VertexFace3D] = []
    for fd in fdatas:
        v_p = fd["v_pt"]
        a1 = v_p + (r_scale * fd["r_v"]) * fd["t1"]
        a2 = v_p + (r_scale * fd["r_v"]) * fd["t2"]
        c_p = v_p + r_scale * (fd["c_pt"] - v_p)
        out_c.append(
            _make_flat_bilinear_face(v_p, a1, a2, c_p, fd["n_out"], fd["pid"])
        )
    return out_c


def _build_kite_shell_quads(
    r_in: float,
    r_out: float,
    fdatas: tuple[dict[str, Any], ...],
    edge_pairs_k: Sequence[
        tuple[tuple[int, int], int, int, int, int, float, float]
    ],
    p: int,
    p_edge: int | None = None,
    p_smooth: int | None = None,
) -> list[
    tuple[
        int,
        VertexFace3D,
        float,
        float,
        float,
        float,
        int | tuple[int, int],
    ]
]:
    """Build orthogonal-kite shell quads on ``[r_in, r_out]``."""
    pe = p if p_edge is None else int(p_edge)
    ps_sm = p if p_smooth is None else int(p_smooth)
    ord_e: int | tuple[int, int] = (pe, p) if pe != p else p
    qs_k: list[
        tuple[
            int,
            VertexFace3D,
            float,
            float,
            float,
            float,
            int | tuple[int, int],
        ]
    ] = []
    for _ek, fa, wa_i, fb, wb_i, _dih, h_in_u in edge_pairs_k:
        h_in = h_in_u * r_in
        for f_idx, w_i in ((fa, wa_i), (fb, wb_i)):
            fd = fdatas[f_idx]
            v_p = fd["v_pt"]
            t_v = fd[f"t{w_i}"]
            m_v = fd[f"m{w_i}"]
            p_lo = v_p + (r_in * fd["r_v"]) * t_v
            p_hi = v_p + (r_out * fd["r_v"]) * t_v
            qs_k.append(
                (
                    f_idx,
                    _make_flat_bilinear_face(
                        p_lo,
                        p_lo + 0.5 * h_in * m_v,
                        p_hi,
                        p_hi + 0.5 * h_in * m_v,
                        fd["n_out"],
                        fd["pid"],
                    ),
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    ord_e,
                )
            )
        for f_idx, w_i in ((fa, wa_i), (fb, wb_i)):
            fd = fdatas[f_idx]
            v_p = fd["v_pt"]
            t_v = fd[f"t{w_i}"]
            m_v = fd[f"m{w_i}"]
            p_lo = v_p + (r_in * fd["r_v"]) * t_v
            p_hi = v_p + (r_out * fd["r_v"]) * t_v
            qs_k.append(
                (
                    f_idx,
                    _make_flat_bilinear_face(
                        p_lo + 0.5 * h_in * m_v,
                        p_lo + h_in * m_v,
                        p_hi + 0.5 * h_in * m_v,
                        p_hi + h_in * m_v,
                        fd["n_out"],
                        fd["pid"],
                    ),
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    ord_e,
                )
            )
    for _ek, fa, wa_i, fb, wb_i, _dih, h_in_u in edge_pairs_k:
        h_in = h_in_u * r_in
        for f_idx, w_i in ((fa, wa_i), (fb, wb_i)):
            fd = fdatas[f_idx]
            v_p = fd["v_pt"]
            t_v = fd[f"t{w_i}"]
            m_v = fd[f"m{w_i}"]
            p_lo = v_p + (r_in * fd["r_v"]) * t_v
            p_hi = v_p + (r_out * fd["r_v"]) * t_v
            c_lo = v_p + r_in * (fd["c_pt"] - v_p)
            c_hi = v_p + r_out * (fd["c_pt"] - v_p)
            h_full_lo = r_in * fd["h_k"]
            cur_h = h_in
            while cur_h < 0.45 * h_full_lo:
                nxt_h = min(0.75 * h_full_lo, cur_h * 2.0)
                qs_k.append(
                    (
                        f_idx,
                        _make_flat_bilinear_face(
                            p_lo + cur_h * m_v,
                            p_lo + nxt_h * m_v,
                            p_hi + cur_h * m_v,
                            p_hi + nxt_h * m_v,
                            fd["n_out"],
                            fd["pid"],
                        ),
                        0.0,
                        1.0,
                        0.0,
                        1.0,
                        ps_sm,
                    )
                )
                cur_h = nxt_h
            qs_k.append(
                (
                    f_idx,
                    _make_flat_bilinear_face(
                        p_lo + cur_h * m_v,
                        c_lo,
                        p_hi + cur_h * m_v,
                        c_hi,
                        fd["n_out"],
                        fd["pid"],
                    ),
                    0.0,
                    1.0,
                    0.0,
                    1.0,
                    ps_sm,
                )
            )
    return qs_k


def _build_param_shell_quads(
    r_in: float,
    r_out: float,
    edge_specs_p: Sequence[tuple[int, str, int, str, float, float]],
    unpaired_p: Sequence[tuple[int, str]],
    n_f: int,
    p: int,
    p_edge: int | None = None,
    p_smooth: int | None = None,
) -> list[tuple[int, float, float, float, float, int | tuple[int, int]]]:
    """Build standard parametric vertex L-shell sub-quads on ``[r_in, r_out]``."""
    pe = p if p_edge is None else int(p_edge)
    ps_sm = p if p_smooth is None else int(p_smooth)
    ord_e: int | tuple[int, int] = (pe, p) if pe != p else p
    qs_p: list[
        tuple[int, float, float, float, float, int | tuple[int, int]]
    ] = []
    for fa, sa, fb, sb, ca, cb in edge_specs_p:
        qs_p.append(_side_quad(fa, sa, 0.0, 0.5 * ca * r_in, r_in, r_out, ord_e))
        qs_p.append(_side_quad(fb, sb, 0.0, 0.5 * cb * r_in, r_in, r_out, ord_e))
        qs_p.append(
            _side_quad(fa, sa, 0.5 * ca * r_in, ca * r_in, r_in, r_out, ord_e)
        )
        qs_p.append(
            _side_quad(fb, sb, 0.5 * cb * r_in, cb * r_in, r_in, r_out, ord_e)
        )
    for fa, sa, fb, sb, ca, cb in edge_specs_p:
        if ca < 0.45:
            qs_p.append(
                _side_quad(fa, sa, ca * r_in, 2.0 * ca * r_in, r_in, r_out, ps_sm)
            )
            qs_p.append(
                _side_quad(fa, sa, 2.0 * ca * r_in, r_in, r_in, r_out, ps_sm)
            )
        else:
            qs_p.append(_side_quad(fa, sa, ca * r_in, r_in, r_in, r_out, ps_sm))
        if cb < 0.45:
            qs_p.append(
                _side_quad(fb, sb, cb * r_in, 2.0 * cb * r_in, r_in, r_out, ps_sm)
            )
            qs_p.append(
                _side_quad(fb, sb, 2.0 * cb * r_in, r_in, r_in, r_out, ps_sm)
            )
        else:
            qs_p.append(_side_quad(fb, sb, cb * r_in, r_in, r_in, r_out, ps_sm))
    for fu, su in unpaired_p:
        qs_p.append(_side_quad(fu, su, 0.0, 0.5 * r_in, r_in, r_out, ps_sm))
        qs_p.append(_side_quad(fu, su, 0.5 * r_in, r_in, r_in, r_out, ps_sm))
    for fi in range(n_f):
        qs_p.append((fi, r_in, r_out, r_in, r_out, ps_sm))
    return qs_p


def _build_param_core_quads(
    r_out: float, n_f: int, pc: int
) -> list[tuple[int, float, float, float, float, int]]:
    """Build standard parametric vertex core quads on ``[0, r_out]^2``."""
    return [(fi, 0.0, r_out, 0.0, r_out, pc) for fi in range(n_f)]


def _eval_redheffer_r(
    m_lvl: int,
    r_base_m: np.ndarray,
    q_pows_m: Sequence[RedhefferScattering],
) -> np.ndarray:
    """Evaluate the compressed local inverse at Redheffer depth ``m_lvl``."""
    if m_lvl == 0:
        return r_base_m
    q_acc_m: RedhefferScattering | None = None
    kk_m = m_lvl
    bb_m = 0
    while kk_m > 0:
        if kk_m & 1:
            q_acc_m = (
                q_pows_m[bb_m]
                if q_acc_m is None
                else redheffer_star(q_acc_m, q_pows_m[bb_m])
            )
        kk_m >>= 1
        bb_m += 1
    assert q_acc_m is not None
    return redheffer_apply(q_acc_m, r_base_m)


def _redheffer_power_list(
    q_step: RedhefferScattering,
    n_levels: int,
) -> tuple[list[RedhefferScattering], RedhefferScattering, int]:
    """Build dyadic powers of a Redheffer step and their composed product."""
    q_pows = [q_step]
    n_stars = 0
    for _ in range(math.floor(math.log2(n_levels))):
        q_pows.append(redheffer_star(q_pows[-1], q_pows[-1]))
        n_stars += 1
    q_acc: RedhefferScattering | None = None
    kk = n_levels
    bb = 0
    while kk > 0:
        if kk & 1:
            if q_acc is None:
                q_acc = q_pows[bb]
            else:
                q_acc = redheffer_star(q_acc, q_pows[bb])
                n_stars += 1
        kk >>= 1
        bb += 1
    assert q_acc is not None
    return q_pows, q_acc, n_stars


def _build_rhs_schur_levels(
    r_base_m: np.ndarray,
    q_pows_m: Sequence[RedhefferScattering],
    a_lap_m: np.ndarray | None,
    b_lap_m: np.ndarray | None,
    d_lap_m: np.ndarray | None,
    recon_full_m: Sequence[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            float,
        ]
    ],
    n_deep_m: int,
    n_sub_m: int,
    l_rhs_req: int,
) -> tuple[
    list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            tuple[Any, Any],
            float,
            float,
        ]
    ],
    np.ndarray | None,
    float,
]:
    """Assemble exact bottom-up Schur RHS levels on top dyadic vertex shells."""
    total_lvls = len(recon_full_m) + n_deep_m
    l_use = min(l_rhs_req, total_lvls) if (l_rhs_req > 0 and n_sub_m >= 3) else 0
    if l_use <= 0:
        return [], None, 1.0
    levels_out: list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            tuple[Any, Any],
            float,
            float,
        ]
    ] = []
    r_base_out: np.ndarray | None = None
    n_rec = len(recon_full_m)
    for k in range(l_use):
        if k < n_rec:
            r_in_k, r_k, a_k, b_k, d_k, r_in_s, r_out_s = recon_full_m[
                n_rec - 1 - k
            ]
        else:
            assert (
                a_lap_m is not None
                and b_lap_m is not None
                and d_lap_m is not None
            )
            m_rem = n_deep_m - (k - n_rec)
            r_k = _eval_redheffer_r(m_rem, r_base_m, q_pows_m)
            r_in_k = _eval_redheffer_r(m_rem - 1, r_base_m, q_pows_m)
            a_k, b_k, d_k = a_lap_m, b_lap_m, d_lap_m
            r_in_s = 2.0 ** (-k - 1)
            r_out_s = 2.0 ** (-k)
        r_in_a = r_in_k @ a_k
        s_lu = lu_factor(d_k - b_k @ r_in_a)
        levels_out.append((r_k, r_in_a, b_k, a_k, s_lu, r_in_s, r_out_s))
        r_base_out = r_in_k
    return levels_out, r_base_out, float(2.0 ** (-l_use))
