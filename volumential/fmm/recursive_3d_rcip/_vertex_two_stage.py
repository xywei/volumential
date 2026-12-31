# SPDX-License-Identifier: MIT
"""Two-stage 2D-wedge residual-corrected 3D vertex/edge compression & close eval."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import lru_cache, partial
from itertools import pairwise
from typing import Any

import numpy as np

from volumential.fmm.recursive_3d_rcip._vertex_compress import (
    _run_dyadic_vertex_recursion,
    compute_adaptive_vertex_depth,
)
from volumential.fmm.recursive_3d_rcip._vertex_quad import (
    _assemble_quad_group_mat,
    _eval_face_quad_nodes,
    _quad_n_dof,
    _quad_orders,
    eval_face_quad_block_hardened,
)
from volumential.fmm.recursive_3d_rcip.primitives import (
    _bary_matrix_quiet,
    _build_2side_step_ops,
    gl_panel,
)
from volumential.fmm.recursive_3d_rcip.redheffer import redheffer_apply_level
from volumential.fmm.recursive_3d_rcip.vertex_domains import (
    HardenedVertexDomain3D,
    RecursiveVertexDomain3D,
    VertexCluster3D,
    VertexFace3D,
    _make_flat_bilinear_face,
)
from volumential.fmm.recursive_3d_rcip.wedge_table import (
    WedgeRCIPBlock,
    build_2d_wedge_rcip_block,
)


@dataclass(frozen=True)
class _TSCtx:
    """Shared parameters for two-stage vertex compression and evaluation."""

    pde: str
    param: float
    dtype: Any
    p: int
    pe: int
    pc: int
    use_doubling: bool = True
    l_top_nonlaplace: int = 12
    l_top_curved: int = 20
    l_rhs_req: int = 4


def _dihedral_angle(n_a: np.ndarray, n_b: np.ndarray, inward_b: np.ndarray) -> float:
    """Compute signed interior dihedral angle (convex or re-entrant)."""
    ang = math.acos(float(np.clip(-np.dot(n_a, n_b), -1.0, 1.0)))
    return (2.0 * math.pi - ang) if float(np.dot(inward_b, n_a)) > 0.0 else ang


def _kite_strip_face(
    fd: dict[str, Any], wi: int, r_in: float, r_out: float, h0: float, h1: float
) -> VertexFace3D:
    """Build a flat rectangular strip face on an orthogonal kite arm."""
    p_lo = fd["v_pt"] + (r_in * fd["r_v"]) * fd[f"t{wi}"]
    p_hi = fd["v_pt"] + (r_out * fd["r_v"]) * fd[f"t{wi}"]
    m_v = fd[f"m{wi}"]
    return _make_flat_bilinear_face(
        p_lo + h0 * m_v,
        p_lo + h1 * m_v,
        p_hi + h0 * m_v,
        p_hi + h1 * m_v,
        fd["n_out"],
        fd["pid"],
    )


@lru_cache(maxsize=256)
def _get_2d_wedge_defect_cached(
    theta_q: float, gamma_q: float, p_u: int, n_deep: int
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
    dm = r_cb_inv - (np.eye(4 * p_u, dtype=float) + wblk.k_2d_coarse)
    return wblk, r_cb_inv, dm


def _edge_station_indices(
    side_a: str, side_b: str, p_across: int, p_along: int | None = None
) -> list[np.ndarray]:
    """Return per-station ``4*p_across`` indices in a ``4*p_across*p_along`` map."""
    p_al = p_across if p_along is None else p_along
    nq, ar = p_across * p_al, np.arange(p_across)
    out = []
    for q in range(p_al):
        ia = ar * p_al + q if side_a == "u0" else q * p_across + ar
        ib = ar * p_al + q if side_b == "u0" else q * p_across + ar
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
    o_sw = (order[1], order[0]) if isinstance(order, tuple) else order
    return (fi, eta_a, eta_b, xi_a, xi_b, o_sw)


def _detect_vertex_edges_signed(
    faces: tuple[VertexFace3D, ...],
) -> tuple[
    list[tuple[int, str, int, str, float, float, float]], list[tuple[int, str]]
]:
    """Detect non-coplanar geometric edge pairs meeting at ``(u=0, v=0)``."""
    rays: list[tuple[int, str, np.ndarray, np.ndarray, float, np.ndarray]] = []
    eps = 1e-5
    for fi, face in enumerate(faces):
        p0_v = face.eval_fn(np.array([0.0]), np.array([0.0]))[0][0]
        for side, pe_u, pe_v, pm_u, pm_v, pf_u, pf_v in (
            ("u0", 0.0, eps, 0.0, 0.5, 1.0, 0.5),
            ("v0", eps, 0.0, 0.5, 0.0, 0.5, 1.0),
        ):
            t_v = face.eval_fn(np.array([pe_u]), np.array([pe_v]))[0][0] - p0_v
            t_v = t_v / max(float(np.linalg.norm(t_v)), 1e-15)
            pm, nm, _ = face.eval_fn(np.array([pm_u]), np.array([pm_v]))
            pf = face.eval_fn(np.array([pf_u]), np.array([pf_v]))[0][0]
            dp = (pf - pm[0]) - float(np.dot(pf - pm[0], t_v)) * t_v
            w = float(np.linalg.norm(dp))
            rays.append((fi, side, t_v, nm[0], w, dp / max(w, 1e-15)))

    used = [False] * len(rays)
    edge_pairs: list[tuple[int, str, int, str, float, float, float]] = []
    unpaired: list[tuple[int, str]] = []
    for i, (fi, si, ti, ni, wi, _) in enumerate(rays):
        if used[i]:
            continue
        best_j, best_dot = -1, -1.0
        for j in range(i + 1, len(rays)):
            if not used[j] and rays[j][0] != fi:
                dv = float(np.dot(ti, rays[j][2]))
                if dv > 0.995 and dv > best_dot:
                    best_dot, best_j = dv, j
        used[i] = True
        if best_j >= 0:
            fj, sj, _, nj, wj, inj = rays[best_j]
            used[best_j] = True
            if (
                float(np.linalg.norm(ni - nj)) < 1e-5
                and faces[fi].plane_id >= 0
                and faces[fi].plane_id == faces[fj].plane_id
            ):
                unpaired.extend([(fi, si), (fj, sj)])
            else:
                edge_pairs.append(
                    (fi, si, fj, sj, _dihedral_angle(ni, nj, inj), wi, wj)
                )
        else:
            unpaired.append((fi, si))
    return edge_pairs, unpaired


def _eval_face_obj_quads_mat(
    quads_t: Sequence[tuple[Any, ...]],
    quads_s: Sequence[tuple[Any, ...]],
    pde: str,
    param: float,
    same_group: bool = False,
    diff_only: bool = False,
) -> np.ndarray:
    """Assemble DLP kernel matrix between explicit ``VertexFace3D`` quad lists."""
    return _assemble_quad_group_mat(
        quads_t,
        quads_s,
        pde,
        param,
        same_group=same_group,
        diff_only=diff_only,
        hardened=True,
    )


def _build_kite_core_step_ops(
    core_faces: Sequence[VertexFace3D],
    sub_core_faces: Sequence[VertexFace3D],
    shell_quads: Sequence[tuple[Any, ...]],
    pc: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact ``(P_step, PW_step)`` on scale-invariant orthogonal kites."""
    n_f, pc2 = len(core_faces), pc * pc
    n_c = n_f * pc2
    n_s = sum(_quad_n_dof(q[6]) for q in shell_quads)
    p_step = np.zeros((n_c + n_s, n_c), dtype=float)
    pw_step = np.zeros((n_c, n_c + n_s), dtype=float)
    tc, wc = gl_panel(pc, 0.0, 1.0)
    uu_c, vv_c = np.meshgrid(tc, tc, indexing="ij")
    w2d_c = (wc[:, None] * wc[None, :]).ravel()
    parent_w = [
        w2d_c * core_faces[fi].eval_fn(uu_c, vv_c)[2].ravel() for fi in range(n_f)
    ]

    def _inv_bi(
        face: VertexFace3D, pts_3d: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        c4 = face.eval_fn(
            np.array([0.0, 1.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0, 1.0])
        )[0]
        c00, e1, e2 = c4[0], c4[1] - c4[0], c4[2] - c4[0]
        tw = c4[3] - c4[1] - c4[2] + c4[0]
        ex = e1 / float(np.linalg.norm(e1))
        ey = e2 - float(np.dot(e2, ex)) * ex
        ey = ey / float(np.linalg.norm(ey))
        rel = pts_3d - c00[None, :]
        tx, ty = rel @ ex, rel @ ey
        a1x, a1y = float(np.dot(e1, ex)), float(np.dot(e1, ey))
        a2x, a2y = float(np.dot(e2, ex)), float(np.dot(e2, ey))
        twx, twy = float(np.dot(tw, ex)), float(np.dot(tw, ey))
        det0 = a1x * a2y - a1y * a2x
        u = np.clip((a2y * tx - a2x * ty) / det0, 0.0, 1.0)
        v = np.clip((-a1y * tx + a1x * ty) / det0, 0.0, 1.0)
        for _ in range(8):
            rx = a1x * u + a2x * v + twx * u * v - tx
            ry = a1y * u + a2y * v + twy * u * v - ty
            j11, j12 = a1x + twx * v, a2x + twx * u
            j21, j22 = a1y + twy * v, a2y + twy * u
            det = j11 * j22 - j12 * j21
            du, dv = -(j22 * rx - j12 * ry) / det, -(-j21 * rx + j11 * ry) / det
            u, v = u + du, v + dv
            if float(np.max(np.abs(du) + np.abs(dv))) < 1e-14:
                break
        return u, v

    def _fill(fi: int, q_tup: tuple[Any, ...], sl_row: slice) -> None:
        f_obj, ua, ub, va, vb, qo = q_tup
        pts_q, _, w_q = _eval_face_quad_nodes(f_obj, ua, ub, va, vb, qo)
        u_q, v_q = _inv_bi(core_faces[fi], pts_q)
        p_blk = (
            _bary_matrix_quiet(tc, u_q)[:, :, None]
            * _bary_matrix_quiet(tc, v_q)[:, None, :]
        ).reshape(_quad_n_dof(qo), pc2)
        sl_c = slice(fi * pc2, (fi + 1) * pc2)
        p_step[sl_row, sl_c] = p_blk
        pw_step[sl_c, sl_row] = (p_blk.T * w_q[None, :]) / parent_w[fi][:, None]

    for fi in range(n_f):
        _fill(
            fi,
            (sub_core_faces[fi], 0.0, 1.0, 0.0, 1.0, pc),
            slice(fi * pc2, (fi + 1) * pc2),
        )
    off = n_c
    for q in shell_quads:
        nq = _quad_n_dof(q[6])
        _fill(q[0], q[1:7], slice(off, off + nq))
        off += nq
    for fi in range(n_f):
        sl_c = slice(fi * pc2, (fi + 1) * pc2)
        pw_step[sl_c, :] = np.linalg.solve(
            pw_step[sl_c, :] @ p_step[:, sl_c], pw_step[sl_c, :]
        )
    return p_step, pw_step


def _scatter_wedge_2p(
    arr_2p: np.ndarray, side_a: str, side_b: str, pe: int, p_al: int, n_src: int
) -> np.ndarray:
    """Scatter ``(2*pe, p_al*n_src)`` 2D-wedge strip densities to 3D quad layout."""
    nq_e, ar = pe * p_al, np.arange(pe)
    out = np.empty((2 * nq_e, n_src), dtype=arr_2p.dtype)
    for q in range(p_al):
        ia = ar * p_al + q if side_a == "u0" else q * pe + ar
        ib = ar * p_al + q if side_b == "u0" else q * pe + ar
        bq = arr_2p[:, q * n_src : (q + 1) * n_src]
        out[ia, :], out[nq_e + ib, :] = bq[:pe, :], bq[pe:, :]
    return out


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
    tuple[list[tuple[VertexFace3D, float, float, float, float, int]], np.ndarray]
]:
    """Unwind a ``4*p^2`` 2D-wedge compressed edge strip across all dyadic levels."""
    n_src, n_c2 = sig_4p2.shape[1], 2 * p
    iq = _edge_station_indices(side_a, side_b, p)
    t_cur = r_cb_inv @ np.hstack([sig_4p2[iq[q], :] for q in range(p)])
    p2_op, _ = _build_2side_step_ops(p)
    assert wblk.r_stack is not None and wblk.a_lap is not None
    r_stack, a_lap = wblk.r_stack, wblk.a_lap

    def _pair(s0: float, s1: float, sig_2p: np.ndarray) -> tuple[Any, np.ndarray]:
        qs = [
            (f, s0 * w, s1 * w, eta_a, eta_b, p)
            if sd == "u0"
            else (f, eta_a, eta_b, s0 * w, s1 * w, p)
            for f, sd, w in ((face_a, side_a, wa_end), (face_b, side_b, wb_end))
        ]
        return qs, _scatter_wedge_2p(sig_2p, side_a, side_b, p, p, n_src)

    shells, xi_hi = [], 1.0
    for step_i in range(len(r_stack) - 1):
        sig_o = (r_stack[len(r_stack) - 1 - step_i] @ t_cur)[n_c2:, :]
        xi_lo = 0.5 * xi_hi
        shells.append(_pair(xi_lo, xi_hi, sig_o))
        t_cur = p2_op @ t_cur[:n_c2, :] - a_lap @ sig_o
        xi_hi = xi_lo
    sig_b = r_stack[0] @ t_cur
    xi_lo = 0.5 * xi_hi
    shells.append(_pair(xi_lo, xi_hi, sig_b[n_c2:, :]))
    shells.append(_pair(0.0, xi_lo, sig_b[:n_c2, :]))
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
    """Evaluate a 2D-wedge compressed edge strip with per-target early stop."""
    n_t, n_src = len(targets), sig_e.shape[1]
    u_out = np.zeros((n_src, n_t), dtype=sig_e.dtype)
    if n_t == 0:
        return u_out
    pe = p if p_edge is None else int(p_edge)
    n_c2 = 2 * pe
    iq = _edge_station_indices(side_a, side_b, pe, p)
    t_cur = r_cb_inv @ np.hstack([sig_e[iq[q], :] for q in range(p)])
    p2_op, _ = _build_2side_step_ops(pe)
    assert wblk.r_stack is not None and wblk.a_lap is not None
    r_stack, a_lap = wblk.r_stack, wblk.a_lap
    ord_u0: int | tuple[int, int] = (pe, p) if pe != p else p
    ord_v0: int | tuple[int, int] = (p, pe) if pe != p else p

    def _eval_pair(
        t_idx: np.ndarray, s0: float, s1: float, sig_2p: np.ndarray
    ) -> None:
        sig_sc = _scatter_wedge_2p(sig_2p, side_a, side_b, pe, p, n_src)
        qs = [
            (f, s0 * w, s1 * w, va, vb, ord_u0)
            if sd == "u0"
            else (f, va, vb, s0 * w, s1 * w, ord_v0)
            for f, sd, w in ((face_a, side_a, wa_end), (face_b, side_b, wb_end))
        ]
        _eval_quad_list_accum(u_out, targets, t_idx, qs, sig_sc, pde, param, True)

    rem, xi_hi = np.arange(n_t, dtype=int), 1.0
    for step_i in range(len(r_stack) - 1):
        full = r_stack[len(r_stack) - 1 - step_i] @ t_cur
        sig_c_2p, sig_o_2p = full[:n_c2, :], full[n_c2:, :]
        xi_lo = 0.5 * xi_hi
        _eval_pair(rem, xi_lo, xi_hi, sig_o_2p)
        pts_c, w_max = [], 0.0
        for f, s, w_e in ((face_a, side_a, wa_end), (face_b, side_b, wb_end)):
            s_hi = xi_lo * w_e
            a_arr = np.array([0.0, s_hi, 0.0, s_hi])
            b_arr = np.array([va, va, vb, vb])
            c4 = (
                f.eval_fn(a_arr, b_arr)[0]
                if s == "u0"
                else f.eval_fn(b_arr, a_arr)[0]
            )
            pts_c.append(c4)
            w_max = max(
                w_max,
                float(np.linalg.norm(c4[1] - c4[0])),
                float(np.linalg.norm(c4[3] - c4[2])),
            )
        all_c = np.vstack(pts_c)
        done = _bbox_dist(
            targets[rem], np.min(all_c, axis=0), np.max(all_c, axis=0)
        ) >= 1.5 * max(w_max, 1e-15)
        if np.any(done):
            _eval_pair(rem[done], 0.0, xi_lo, sig_c_2p)
            rem = rem[~done]
            if len(rem) == 0:
                return u_out
        t_cur = p2_op @ t_cur[:n_c2, :] - a_lap @ sig_o_2p
        xi_hi = xi_lo
    sig_b = r_stack[0] @ t_cur
    xi_lo = 0.5 * xi_hi
    _eval_pair(rem, xi_lo, xi_hi, sig_b[n_c2:, :])
    _eval_pair(rem, 0.0, xi_lo, sig_b[:n_c2, :])
    return u_out


def _build_kite_core_faces(
    r_scale: float, fdatas: tuple[dict[str, Any], ...]
) -> list[VertexFace3D]:
    """Build scaled orthogonal-kite core faces at radius factor ``r_scale``."""
    return [
        _make_flat_bilinear_face(
            fd["v_pt"],
            fd["v_pt"] + (r_scale * fd["r_v"]) * fd["t1"],
            fd["v_pt"] + (r_scale * fd["r_v"]) * fd["t2"],
            fd["v_pt"] + r_scale * (fd["c_pt"] - fd["v_pt"]),
            fd["n_out"],
            fd["pid"],
        )
        for fd in fdatas
    ]


def _build_kite_shell_quads(
    r_in: float,
    r_out: float,
    fdatas: tuple[dict[str, Any], ...],
    edge_pairs_k: Sequence[tuple[Any, ...]],
    p: int,
    p_edge: int | None = None,
    p_smooth: int | None = None,
) -> list[tuple[Any, ...]]:
    """Build orthogonal-kite shell quads on ``[r_in, r_out]``."""
    pe = p if p_edge is None else int(p_edge)
    ps_sm = p if p_smooth is None else int(p_smooth)
    ord_e: int | tuple[int, int] = (pe, p) if pe != p else p
    qs_e, qs_s = [], []
    for _, fa, wa_i, fb, wb_i, _, h_in_u in edge_pairs_k:
        h_in = h_in_u * r_in
        for h0_s, h1_s in ((0.0, 0.5 * h_in), (0.5 * h_in, h_in)):
            for fi, wi in ((fa, wa_i), (fb, wb_i)):
                face_s = _kite_strip_face(fdatas[fi], wi, r_in, r_out, h0_s, h1_s)
                qs_e.append((fi, face_s, 0.0, 1.0, 0.0, 1.0, ord_e))
        for fi, wi in ((fa, wa_i), (fb, wb_i)):
            fd = fdatas[fi]
            p_lo = fd["v_pt"] + (r_in * fd["r_v"]) * fd[f"t{wi}"]
            p_hi = fd["v_pt"] + (r_out * fd["r_v"]) * fd[f"t{wi}"]
            c_lo = fd["v_pt"] + r_in * (fd["c_pt"] - fd["v_pt"])
            c_hi = fd["v_pt"] + r_out * (fd["c_pt"] - fd["v_pt"])
            h_full, cur_h = r_in * fd["h_k"], h_in
            while cur_h < 0.45 * h_full:
                nxt_h = min(0.75 * h_full, cur_h * 2.0)
                face_s = _kite_strip_face(fd, wi, r_in, r_out, cur_h, nxt_h)
                qs_s.append((fi, face_s, 0.0, 1.0, 0.0, 1.0, ps_sm))
                cur_h = nxt_h
            face_c = _make_flat_bilinear_face(
                p_lo + cur_h * fd[f"m{wi}"],
                c_lo,
                p_hi + cur_h * fd[f"m{wi}"],
                c_hi,
                fd["n_out"],
                fd["pid"],
            )
            qs_s.append((fi, face_c, 0.0, 1.0, 0.0, 1.0, ps_sm))
    return qs_e + qs_s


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
    qs_e, qs_s = [], []
    for fa, sa, fb, sb, ca, cb in edge_specs_p:
        qs_e.extend(
            [
                _side_quad(fa, sa, 0.0, 0.5 * ca * r_in, r_in, r_out, ord_e),
                _side_quad(fb, sb, 0.0, 0.5 * cb * r_in, r_in, r_out, ord_e),
                _side_quad(fa, sa, 0.5 * ca * r_in, ca * r_in, r_in, r_out, ord_e),
                _side_quad(fb, sb, 0.5 * cb * r_in, cb * r_in, r_in, r_out, ord_e),
            ]
        )
        for fi_s, sd_s, c_s in ((fa, sa, ca), (fb, sb, cb)):
            c_r = c_s * r_in
            if c_s < 0.45:
                qs_s.append(
                    _side_quad(fi_s, sd_s, c_r, 2.0 * c_r, r_in, r_out, ps_sm)
                )
                qs_s.append(
                    _side_quad(fi_s, sd_s, 2.0 * c_r, r_in, r_in, r_out, ps_sm)
                )
            else:
                qs_s.append(_side_quad(fi_s, sd_s, c_r, r_in, r_in, r_out, ps_sm))
    for fu, su in unpaired_p:
        qs_s.append(_side_quad(fu, su, 0.0, 0.5 * r_in, r_in, r_out, ps_sm))
        qs_s.append(_side_quad(fu, su, 0.5 * r_in, r_in, r_in, r_out, ps_sm))
    qs_s.extend((fi, r_in, r_out, r_in, r_out, ps_sm) for fi in range(n_f))
    return qs_e + qs_s


def _build_param_core_quads(
    r_out: float, n_f: int, pc: int
) -> list[tuple[int, float, float, float, float, int]]:
    """Build standard parametric vertex core quads on ``[0, r_out]^2``."""
    return [(fi, 0.0, r_out, 0.0, r_out, pc) for fi in range(n_f)]


def _bridge_unit(c_start: float) -> list[tuple[float, float]]:
    """Build dyadically graded smooth-bridge intervals from ``c_start`` to 1."""
    pts, cur = [c_start], c_start
    while cur < 1.0 - 1e-9:
        nxt = min(1.0, cur * 2.0)
        if 1.0 - nxt < 0.20 * nxt:
            nxt = 1.0
        pts.append(nxt)
        cur = nxt
    return list(pairwise(pts))


def _finalize_two_stage_vertex(
    ctx: _TSCtx,
    kind: str,
    is_scale_inv: bool,
    q_cb_fn: Callable[[float], Sequence[Any]],
    q_o_fn: Callable[[float, float], Sequence[Any]],
    add_dm: Callable[[np.ndarray, int], None],
    p_step: np.ndarray,
    pw_step: np.ndarray,
    counts: tuple[int, int, int, int, int, int, int],
    extra: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, int]]:
    """Run two-stage vertex recursion and pack work + cluster compression dict."""
    n_c, n_s, n_sm, n_edges, n_new_w, n_sub_eff, n_edge_eff = counts
    n_outer_si = (
        0
        if ctx.pde == "laplace"
        else max(2, min(n_sub_eff - 1, ctx.l_top_nonlaplace))
    )
    rec = _run_dyadic_vertex_recursion(
        is_scale_inv=is_scale_inv,
        q_cb_fn=q_cb_fn,
        q_o_fn=q_o_fn,
        gmat_fn=lambda qt, qs, pde_, par_, same=False, diff=False: (
            _eval_face_obj_quads_mat(
                qt, qs, pde_, par_, same_group=same, diff_only=diff
            )
        ),
        p_step=p_step,
        pw_step=pw_step,
        n_c=n_c,
        n_s=n_s,
        n_sub_eff=n_sub_eff,
        pde=ctx.pde,
        param=ctx.param,
        dtype=ctx.dtype,
        use_doubling=ctx.use_doubling,
        n_outer_scale_inv=n_outer_si,
        l_top_curved=ctx.l_top_curved,
        l_rhs_req=ctx.l_rhs_req,
        add_dm=add_dm,
        store_x1=True,
    )
    work = {
        "n_c": n_c,
        "n_s": n_s,
        "n_schur_steps": rec["n_schur"],
        "n_redheffer_stars": rec["n_stars"],
        "used_redheffer": rec["used_red"],
        "n_seam_outer": 0,
        "n_2d_wedges": n_new_w,
        "n_2d_wedge_p": ctx.pe,
        "n_2d_wedge_steps": n_edge_eff - 1,
    }
    n_fine = n_c + n_sub_eff * (
        n_edges * 2 * (n_edge_eff + 1) * ctx.pe * ctx.p + n_sm
    )
    return {**rec, "kind": kind, "n_fine": n_fine, "work": work, **extra}, work


def _compress_two_stage_clusters(
    hdom: HardenedVertexDomain3D,
    *,
    pde: str,
    param: float,
    dtype: Any,
    p: int,
    pe: int,
    pc: int,
    n_sub: int,
    base_edge_depth: int,
    c_edge: float,
    use_doubling: bool,
    reuse_congruent_clusters: bool,
    l_top_nonlaplace: int,
    l_top_curved: int,
    adaptive_depth: bool,
    l_rhs_req: int,
) -> tuple[list[dict[str, Any]], list[dict[str, int]]]:
    """Compress all domain clusters for two-stage 2D-wedge vertex RCIP."""
    ctx = _TSCtx(
        pde,
        param,
        dtype,
        p,
        pe,
        pc,
        use_doubling,
        l_top_nonlaplace,
        l_top_curved,
        l_rhs_req,
    )
    domain, kite_specs = hdom.domain, hdom.kite_cluster_specs
    cache: dict[str, dict[str, Any]] = {}
    comps, unique_work = [], []
    seen_wedges: set[tuple[float, float, int, int]] = set()
    pc2, ebs = pc * pc, 4 * pe * p

    def _acq(theta: float, gamma: float, n_e: int) -> tuple[Any, ...]:
        key = (round(float(theta), 10), round(float(gamma), 8), pe, n_e)
        is_new = 0 if key in seen_wedges else 1
        seen_wedges.add(key)
        return (*_get_2d_wedge_defect_cached(*key), is_new)

    for cid, cl in enumerate(domain.clusters):
        if reuse_congruent_clusters and cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
            continue
        kspec = None if kite_specs is None else kite_specs[cid]

        if cl.kind == "smooth":
            cl_pc = p + 2 if kite_specs is not None else max(p + 3, 9)
            o_quads = [
                (fi, 0.0, 1.0, 0.0, 1.0, cl_pc) for fi in range(len(cl.faces))
            ]
            n_per_s = sum(q[5] * q[5] for q in o_quads)
            work = {
                "n_c": n_per_s,
                "n_s": 0,
                "n_schur_steps": 0,
                "n_redheffer_stars": 0,
                "used_redheffer": 0,
                "n_seam_outer": 0,
            }
            comp: dict[str, Any] = {
                "kind": "smooth",
                "r_loc": np.eye(n_per_s, dtype=dtype),
                "n_per": n_per_s,
                "n_fine": n_per_s,
                "n_doubled": 0,
                "outer_quads": o_quads,
                "work": work,
            }
        elif (
            kspec is not None and kspec["kind"] == "kite_edge"
        ) or cl.kind == "edge":
            if kspec is not None and kspec["kind"] == "kite_edge":
                w0, w1 = float(kspec["w0"]), float(kspec["w1"])
                dih = _dihedral_angle(kspec["n0"], kspec["n1"], kspec["m1"])
                w_in = c_edge * min(w0, w1)
                c0, c1 = w_in / w0, w_in / w1
                p_al = min(pc, p + 3) if p >= 4 else p
                v_edges = np.array([0.0, 1.0], dtype=float)
                sm0, sm1 = _bridge_unit(c0), _bridge_unit(c1)
            else:
                f0, f1 = cl.faces[0], cl.faces[1]
                p00, n0, _ = f0.eval_fn(np.array([0.0]), np.array([0.5]))
                t_e = (
                    f0.eval_fn(np.array([0.0]), np.array([0.5 + 1e-5]))[0][0]
                    - p00[0]
                )
                t_e = t_e / max(float(np.linalg.norm(t_e)), 1e-15)
                p10, n1, _ = f1.eval_fn(np.array([0.0]), np.array([0.5]))
                pf1 = f1.eval_fn(np.array([1.0]), np.array([0.5]))[0][0]
                d1 = (pf1 - p10[0]) - float(np.dot(pf1 - p10[0], t_e)) * t_e
                dih = _dihedral_angle(
                    n0[0], n1[0], d1 / max(float(np.linalg.norm(d1)), 1e-15)
                )
                c0, c1, p_al = 0.25, 0.25, p
                e_len = float(
                    np.linalg.norm(
                        f0.eval_fn(np.array([0.0]), np.array([1.0]))[0][0]
                        - f0.eval_fn(np.array([0.0]), np.array([0.0]))[0][0]
                    )
                )
                n_seg = max(2, math.ceil(e_len / max(0.90 * hdom.h_patch, 1e-12)))
                v_edges = np.linspace(0.0, 1.0, n_seg + 1)
                sm0 = sm1 = [(c0, 0.5), (0.5, 1.0)]
            n_edge_eff = (
                compute_adaptive_vertex_depth(dih, n_sub, base_edge_depth)[1]
                if adaptive_depth
                else base_edge_depth
            )
            wblk, r_cb_inv, dm_e, n_new_w = _acq(dih, 1.0, n_edge_eff)
            ord_e: int | tuple[int, int] = (pe, p_al) if pe != p_al else pe
            oq_idx: list[Any] = []
            sco, sco_dof, dof_cur = [], [], 0
            for va_e, vb_e in pairwise(v_edges):
                sco.append(len(oq_idx))
                sco_dof.append(dof_cur)
                oq_idx.extend(
                    [
                        (0, 0.0, 0.5 * c0, va_e, vb_e, ord_e),
                        (1, 0.0, 0.5 * c1, va_e, vb_e, ord_e),
                        (0, 0.5 * c0, c0, va_e, vb_e, ord_e),
                        (1, 0.5 * c1, c1, va_e, vb_e, ord_e),
                    ]
                )
                oq_idx.extend((0, ua, ub, va_e, vb_e, p_al) for ua, ub in sm0)
                oq_idx.extend((1, ua, ub, va_e, vb_e, p_al) for ua, ub in sm1)
                dof_cur += 4 * pe * p_al + (len(sm0) + len(sm1)) * p_al * p_al
            oq_f = [(cl.faces[q[0]], *q[1:6]) for q in oq_idx]
            m_loc = np.eye(dof_cur, dtype=dtype) - 2.0 * _eval_face_obj_quads_mat(
                oq_f, oq_f, pde, param, same_group=True
            )
            idx_u0 = _edge_station_indices("u0", "u0", pe, p_al)
            for doff in sco_dof:
                for q in range(p_al):
                    g_i = doff + idx_u0[q]
                    m_loc[np.ix_(g_i, g_i)] += dm_e
            work = {
                "n_c": 0,
                "n_s": dof_cur,
                "n_schur_steps": 0,
                "n_redheffer_stars": 0,
                "used_redheffer": 0,
                "n_seam_outer": 0,
                "n_2d_wedges": n_new_w,
                "n_2d_wedge_p": pe,
                "n_2d_wedge_steps": n_edge_eff - 1,
            }
            n_fine_e = len(sco) * (
                2 * (n_edge_eff + 1) * pe * p_al
                + (len(sm0) + len(sm1)) * p_al * p_al
            )
            comp = {
                "kind": "edge_2d",
                "r_loc": np.linalg.inv(m_loc),
                "n_per": dof_cur,
                "n_fine": n_fine_e,
                "n_doubled": 0,
                "outer_quads": oq_idx,
                "wblk": wblk,
                "r_cb_inv": r_cb_inv,
                "c0": c0,
                "c1": c1,
                "p_along": p_al,
                "v_edges": v_edges,
                "seg_comp_offs": sco,
                "seg_comp_dof_offs": sco_dof,
                "work": work,
            }
        elif kspec is not None and kspec["kind"] == "kite_vertex":
            fdatas: tuple[dict[str, Any], ...] = kspec["fdatas"]
            e_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
            for fi, fd in enumerate(fdatas):
                e_map.setdefault(fd["e1"], []).append((fi, 1))
                e_map.setdefault(fd["e2"], []).append((fi, 2))
            ep_k = [
                (
                    ek,
                    fa,
                    wai,
                    fb,
                    wbi,
                    _dihedral_angle(
                        fdatas[fa]["n_out"],
                        fdatas[fb]["n_out"],
                        fdatas[fb][f"m{wbi}"],
                    ),
                    c_edge * min(fdatas[fa]["h_k"], fdatas[fb]["h_k"]),
                )
                for ek, ((fa, wai), (fb, wbi)) in sorted(e_map.items())
            ]
            n_sub_eff, n_edge_eff = (
                compute_adaptive_vertex_depth(
                    min(ep[5] for ep in ep_k), n_sub, base_edge_depth
                )
                if adaptive_depth
                else (n_sub, base_edge_depth)
            )
            acq = [_acq(ep[5], 1.0, n_edge_eff) for ep in ep_k]
            dms_k = [a[2] for a in acq]
            make_kc = partial(_build_kite_core_faces, fdatas=fdatas)
            make_ks = partial(
                _build_kite_shell_quads,
                fdatas=fdatas,
                edge_pairs_k=ep_k,
                p=p,
                p_edge=pe,
                p_smooth=pc,
            )
            core_half, sh_h = make_kc(0.5), make_ks(0.5, 1.0)
            p_st, pw_st = _build_kite_core_step_ops(
                make_kc(1.0), core_half, sh_h, pc
            )
            idx_u0 = _edge_station_indices("u0", "u0", pe, p)

            def _add_dm_k(
                mat: np.ndarray,
                bo: int,
                _dms: list[np.ndarray] = dms_k,
                _iq: list[np.ndarray] = idx_u0,
            ) -> None:
                for ei, dm in enumerate(_dms):
                    for q in range(p):
                        g_i = bo + ei * ebs + _iq[q]
                        mat[np.ix_(g_i, g_i)] += dm

            counts_k = (
                len(fdatas) * pc2,
                sum(_quad_n_dof(q[6]) for q in sh_h),
                sum(_quad_n_dof(q[6]) for q in sh_h[4 * len(ep_k) :]),
                len(ep_k),
                sum(a[3] for a in acq),
                n_sub_eff,
                n_edge_eff,
            )
            comp, work = _finalize_two_stage_vertex(
                ctx,
                "kite_vertex",
                True,
                lambda r, _c=make_kc, _s=make_ks: (
                    [(f, 0.0, 1.0, 0.0, 1.0, pc) for f in _c(r)]
                    + [q[1:7] for q in _s(r, 2.0 * r)]
                ),
                lambda ra, rb, _s=make_ks: [q[1:7] for q in _s(ra, rb)],
                _add_dm_k,
                p_st,
                pw_st,
                counts_k,
                {
                    "outer_quads": [(f, 0.0, 1.0, 0.0, 1.0, pc) for f in core_half]
                    + [q[1:7] for q in sh_h],
                    "core_fn": make_kc,
                    "shell_fn": make_ks,
                    "fdatas": fdatas,
                    "edge_pairs": ep_k,
                    "wblks": [a[0] for a in acq],
                    "rinvs": [a[1] for a in acq],
                },
            )
        else:
            edges_p, unpaired_p = _detect_vertex_edges_signed(cl.faces)
            n_f, n_c_p = len(cl.faces), len(cl.faces) * pc2
            min_dih_p = min(ep[4] for ep in edges_p) if edges_p else 0.5 * math.pi
            n_sub_eff, n_edge_eff = (
                compute_adaptive_vertex_depth(min_dih_p, n_sub, base_edge_depth)
                if adaptive_depth
                else (n_sub, base_edge_depth)
            )
            c_e_p = c_edge if cl.scale_invariant else 0.25
            acq = [
                _acq(dih, wb_w / max(wa, 1e-15), n_edge_eff)
                for _, _, _, _, dih, wa, wb_w in edges_p
            ]
            dms_p = [a[2] for a in acq]
            es_p = [(fa, sa, fb, sb, c_e_p, c_e_p) for fa, sa, fb, sb, *_ in edges_p]
            shell_p = partial(
                _build_param_shell_quads,
                edge_specs_p=es_p,
                unpaired_p=unpaired_p,
                n_f=n_f,
                p=p,
                p_edge=pe,
                p_smooth=min(pc, p + 2),
            )
            core_p = partial(_build_param_core_quads, n_f=n_f, pc=pc)
            q_o0 = shell_p(0.5, 1.0)
            n_s_p = sum(_quad_n_dof(q[5]) for q in q_o0)
            tc, wc = gl_panel(pc, 0.0, 1.0)
            t_lo, w_lo = gl_panel(pc, 0.0, 0.5)
            p_lo = _bary_matrix_quiet(tc, t_lo)
            pw_lo = (p_lo.T * w_lo[None, :]) / wc[:, None]
            p_st = np.zeros((n_c_p + n_s_p, n_c_p), dtype=float)
            pw_st = np.zeros((n_c_p, n_c_p + n_s_p), dtype=float)
            for fi in range(n_f):
                sl = slice(fi * pc2, (fi + 1) * pc2)
                p_st[sl, sl], pw_st[sl, sl] = (
                    np.kron(p_lo, p_lo),
                    np.kron(pw_lo, pw_lo),
                )
            off_p = n_c_p
            for fi, ua, ub, va, vb, qo_s in q_o0:
                ou_s, ov_s = _quad_orders(qo_s)
                nq_s = ou_s * ov_s
                tu, wu = gl_panel(ou_s, ua, ub)
                tv, wv = gl_panel(ov_s, va, vb)
                pu, pv = _bary_matrix_quiet(tc, tu), _bary_matrix_quiet(tc, tv)
                sl_c, sl_b = (
                    slice(fi * pc2, (fi + 1) * pc2),
                    slice(off_p, off_p + nq_s),
                )
                p_st[sl_b, sl_c] = np.kron(pu, pv)
                pw_st[sl_c, sl_b] = np.kron(
                    (pu.T * wu[None, :]) / wc[:, None],
                    (pv.T * wv[None, :]) / wc[:, None],
                )
                off_p += nq_s

            def _add_dm_p(
                mat: np.ndarray,
                bo: int,
                _es: list[Any] = es_p,
                _dms: list[np.ndarray] = dms_p,
            ) -> None:
                for ei, (_, sa, _, sb, _, _) in enumerate(_es):
                    iq_e = _edge_station_indices(sa, sb, pe, p)
                    for q in range(p):
                        g_i = bo + ei * ebs + iq_e[q]
                        mat[np.ix_(g_i, g_i)] += _dms[ei]

            def _tf(
                qs: list[Any], _f: tuple[VertexFace3D, ...] = cl.faces
            ) -> list[Any]:
                return [(_f[q[0]], *q[1:6]) for q in qs]

            counts_p = (
                n_c_p,
                n_s_p,
                sum(_quad_n_dof(q[5]) for q in q_o0[4 * len(es_p) :]),
                len(es_p),
                sum(a[3] for a in acq),
                n_sub_eff,
                n_edge_eff,
            )
            comp, work = _finalize_two_stage_vertex(
                ctx,
                "vertex_2d",
                cl.scale_invariant,
                lambda r, _c=core_p, _s=shell_p, _t=_tf: _t(_c(r) + _s(r, 2.0 * r)),
                lambda ra, rb, _s=shell_p, _t=_tf: _t(_s(ra, rb)),
                _add_dm_p,
                p_st,
                pw_st,
                counts_p,
                {
                    "outer_quads": core_p(0.5) + q_o0,
                    "core_fn": core_p,
                    "shell_fn": shell_p,
                    "edge_specs": es_p,
                    "wblks": [a[0] for a in acq],
                    "rinvs": [a[1] for a in acq],
                },
            )

        comps.append(comp)
        unique_work.append(work)
        if reuse_congruent_clusters:
            cache[cl.congruence_key] = comp
    return comps, unique_work


def _resolve_face(
    cl_ref: VertexCluster3D, f_ref: int | VertexFace3D
) -> VertexFace3D:
    """Resolve a cluster face index or direct ``VertexFace3D`` instance."""
    return cl_ref.faces[f_ref] if isinstance(f_ref, int) else f_ref


def _bbox_dist(pts: np.ndarray, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Euclidean distance from ``pts`` to axis-aligned bounding box ``[lo, hi]``."""
    return np.linalg.norm(
        np.maximum(np.maximum(lo[None, :] - pts, pts - hi[None, :]), 0.0), axis=-1
    )


def _quads_bbox_close(
    pts: np.ndarray, quads: Sequence[tuple[Any, ...]], factor: float
) -> np.ndarray:
    """Return boolean mask of ``pts`` within ``factor * diam`` of ``quads``."""
    e_pts = np.vstack(
        [
            f_o.eval_fn(np.array([ua, ub, ua, ub]), np.array([v0, v0, v1, v1]))[0]
            for f_o, ua, ub, v0, v1, _ in quads
        ]
    )
    lo, hi = np.min(e_pts, axis=0), np.max(e_pts, axis=0)
    return _bbox_dist(pts, lo, hi) < factor * max(
        float(np.linalg.norm(hi - lo)), 1e-15
    )


def _eval_quad_list_accum(
    u_num: np.ndarray,
    targets: np.ndarray,
    t_idx: np.ndarray,
    quads: Sequence[tuple[Any, ...]],
    sig_mat: np.ndarray,
    pde: str,
    param: float,
    high_acc: bool,
) -> None:
    """Accumulate DLP potential from explicit face quads onto ``u_num[:, t_idx]``."""
    pts_sub, off = targets[t_idx], 0
    for f_o, ua, ub, va, vb, qo in quads:
        nq = _quad_n_dof(qo)
        blk = eval_face_quad_block_hardened(
            pts_sub,
            f_o,
            ua,
            ub,
            va,
            vb,
            qo,
            pde,
            param,
            high_accuracy_close=high_acc,
        )
        u_num[:, t_idx] += (blk @ sig_mat[off : off + nq, :]).T
        off += nq


def _eval_edge_strip(
    ctx: _TSCtx,
    u_num: np.ndarray,
    targets: np.ndarray,
    t_idx: np.ndarray,
    q_ec: Sequence[tuple[Any, ...]],
    sig_e: np.ndarray,
    wblk: WedgeRCIPBlock,
    r_cb_inv: np.ndarray,
    geom: tuple[
        VertexFace3D, str, VertexFace3D, str, float, float, float, float, int
    ],
) -> None:
    """Evaluate a 4-quad edge strip directly (far) or unwound (close)."""
    e_cl = _quads_bbox_close(targets[t_idx], q_ec, 1.2)
    if np.any(~e_cl):
        _eval_quad_list_accum(
            u_num, targets, t_idx[~e_cl], q_ec, sig_e, ctx.pde, ctx.param, True
        )
    if np.any(e_cl):
        eg = t_idx[e_cl]
        u_num[:, eg] += _eval_2d_wedge_strip_early_stop(
            targets[eg],
            wblk,
            r_cb_inv,
            sig_e,
            *geom,
            ctx.pde,
            ctx.param,
            p_edge=ctx.pe,
        )


def _core_quads_for_comp(
    cl: VertexCluster3D, comp: dict[str, Any], rad: float, pc: int
) -> list[tuple[Any, ...]]:
    """Return explicit ``(VertexFace3D, ...)`` core quads at radius ``rad``."""
    if comp["kind"] == "kite_vertex":
        return [(fc_o, 0.0, 1.0, 0.0, 1.0, pc) for fc_o in comp["core_fn"](rad)]
    return [(_resolve_face(cl, q[0]), *q[1:6]) for q in comp["core_fn"](rad)]


def _eval_two_stage_shell_and_retire(
    ctx: _TSCtx,
    u_num: np.ndarray,
    all_targets: np.ndarray,
    cl: VertexCluster3D,
    comp: dict[str, Any],
    rem_idx: np.ndarray,
    r_in_s: float,
    r_out_s: float,
    sig_c: np.ndarray | None,
    sig_o: np.ndarray,
) -> np.ndarray:
    """Evaluate one L-shell (with 2D-wedge edge unwinding) and retire far targets."""
    is_k, ebs = comp["kind"] == "kite_vertex", 4 * ctx.pe * ctx.p
    q_raw = comp["shell_fn"](r_in_s, r_out_s)
    q_sh = (
        [q[1:7] for q in q_raw]
        if is_k
        else [(_resolve_face(cl, q[0]), *q[1:6]) for q in q_raw]
    )
    n_ec = len(comp["edge_pairs"] if is_k else comp["edge_specs"])
    _eval_quad_list_accum(
        u_num,
        all_targets,
        rem_idx,
        q_sh[4 * n_ec :],
        sig_o[n_ec * ebs :, :],
        ctx.pde,
        ctx.param,
        True,
    )
    for ei in range(n_ec):
        sig_e, q_ec = (
            sig_o[ei * ebs : (ei + 1) * ebs, :],
            q_sh[ei * 4 : (ei + 1) * 4],
        )
        if is_k:
            _, fa, wai, fb, wbi, _, h_in_u = comp["edge_pairs"][ei]
            h_in = h_in_u * r_in_s
            f_a = _kite_strip_face(
                comp["fdatas"][fa], wai, r_in_s, r_out_s, 0.0, h_in
            )
            f_b = _kite_strip_face(
                comp["fdatas"][fb], wbi, r_in_s, r_out_s, 0.0, h_in
            )
            geom = (f_a, "u0", f_b, "u0", 1.0, 1.0, 0.0, 1.0, ctx.p)
        else:
            fa, sa, fb, sb, ca, cb = comp["edge_specs"][ei]
            geom = (
                cl.faces[fa],
                sa,
                cl.faces[fb],
                sb,
                ca * r_in_s,
                cb * r_in_s,
                r_in_s,
                r_out_s,
                ctx.p,
            )
        _eval_edge_strip(
            ctx,
            u_num,
            all_targets,
            rem_idx,
            q_ec,
            sig_e,
            comp["wblks"][ei],
            comp["rinvs"][ei],
            geom,
        )
    if sig_c is None:
        return rem_idx
    c_quads = _core_quads_for_comp(cl, comp, r_in_s, ctx.pc)
    done = ~_quads_bbox_close(all_targets[rem_idx], c_quads, 1.5)
    if np.any(done):
        _eval_quad_list_accum(
            u_num,
            all_targets,
            rem_idx[done],
            c_quads,
            sig_c,
            ctx.pde,
            ctx.param,
            False,
        )
        return rem_idx[~done]
    return rem_idx


def _evaluate_two_stage_potentials(
    domain: RecursiveVertexDomain3D,
    comps: Sequence[dict[str, Any]],
    offsets: Sequence[int],
    cluster_bbox_lo: Sequence[np.ndarray],
    cluster_bbox_hi: Sequence[np.ndarray],
    cluster_diam: Sequence[float],
    all_targets: np.ndarray,
    sig_outers: Sequence[Sequence[np.ndarray]],
    tildes: Sequence[np.ndarray],
    tilde_corrs: Sequence[np.ndarray],
    vertex_unforced_stacks: Sequence[list[tuple[np.ndarray, np.ndarray]] | None],
    vertex_g_bases: Sequence[np.ndarray | None],
    *,
    p: int,
    pe: int,
    pc: int,
    pde: str,
    param: float,
    dtype: Any,
) -> np.ndarray:
    """Evaluate two-stage potentials across all sources and target points."""
    ctx = _TSCtx(pde, param, dtype, p, pe, pc)
    n_src, n_tot = len(sig_outers), len(all_targets)
    u_num = np.zeros((n_src, n_tot), dtype=dtype)
    r_level_caches: dict[str, dict[int, np.ndarray]] = {}

    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        sl_c = slice(offsets[cid], offsets[cid] + int(comp["n_per"]))
        sig_outer_mat = np.column_stack([sig_outers[s][cid] for s in range(n_src)])
        outer_f: list[tuple[Any, ...]] = [
            (_resolve_face(cl, q[0]), *q[1:6]) for q in comp["outer_quads"]
        ]
        if comp["kind"] == "smooth":
            _eval_quad_list_accum(
                u_num,
                all_targets,
                np.arange(n_tot),
                outer_f,
                sig_outer_mat,
                pde,
                param,
                True,
            )
            continue

        need_fine = (
            _bbox_dist(all_targets, cluster_bbox_lo[cid], cluster_bbox_hi[cid])
            < 0.75 * cluster_diam[cid]
        )
        if np.any(~need_fine):
            _eval_quad_list_accum(
                u_num,
                all_targets,
                np.where(~need_fine)[0],
                outer_f,
                sig_outer_mat,
                pde,
                param,
                True,
            )
        if not np.any(need_fine):
            continue
        fine_idx = np.where(need_fine)[0]

        if comp["kind"] == "edge_2d":
            comp_set = {
                i for q_o in comp["seg_comp_offs"] for i in range(q_o, q_o + 4)
            }
            off_s = 0
            for qi, q_t in enumerate(outer_f):
                nq = _quad_n_dof(q_t[5])
                if qi not in comp_set:
                    _eval_quad_list_accum(
                        u_num,
                        all_targets,
                        fine_idx,
                        [q_t],
                        sig_outer_mat[off_s : off_s + nq, :],
                        pde,
                        param,
                        True,
                    )
                off_s += nq
            p_al_c = int(comp.get("p_along", p))
            nq_ec = pe * p_al_c
            for seg_i, (va_s, vb_s) in enumerate(pairwise(comp["v_edges"])):
                q_off = comp["seg_comp_offs"][seg_i]
                d_off = comp["seg_comp_dof_offs"][seg_i]
                geom = (
                    cl.faces[0],
                    "u0",
                    cl.faces[1],
                    "u0",
                    float(comp["c0"]),
                    float(comp["c1"]),
                    float(va_s),
                    float(vb_s),
                    p_al_c,
                )
                _eval_edge_strip(
                    ctx,
                    u_num,
                    all_targets,
                    fine_idx,
                    outer_f[q_off : q_off + 4],
                    sig_outer_mat[d_off : d_off + 4 * nq_ec, :],
                    comp["wblk"],
                    comp["r_cb_inv"],
                    geom,
                )
            continue

        n_c_v, rem_idx = int(comp["n_c"]), fine_idx.copy()
        unforced_v, g_base_v = vertex_unforced_stacks[cid], vertex_g_bases[cid]
        rhs_lvls_v = comp.get("rhs_schur_levels", [])
        l_rhs_v = len(rhs_lvls_v) if unforced_v is not None else 0
        n_rec_v = len(comp["recon_steps"])

        def _ret(
            ri: np.ndarray,
            r0: float,
            r1: float,
            sc: np.ndarray | None,
            so: np.ndarray,
            _cl: VertexCluster3D = cl,
            _co: dict[str, Any] = comp,
        ) -> np.ndarray:
            return _eval_two_stage_shell_and_retire(
                ctx, u_num, all_targets, _cl, _co, ri, r0, r1, sc, so
            )

        if l_rhs_v > 0:
            assert unforced_v is not None and g_base_v is not None
            t_extra = np.column_stack([tilde_corrs[s][sl_c] for s in range(n_src)])
            for k_r in range(l_rhs_v):
                r_k, _, _, a_k, _, r_in_s, r_out_s = rhs_lvls_v[k_r]
                sig_c_0, sig_o_0 = unforced_v[k_r]
                sig_ex = r_k @ t_extra
                sig_o_s = sig_o_0 + sig_ex[n_c_v:, :]
                rem_idx = _ret(
                    rem_idx, r_in_s, r_out_s, sig_c_0 + sig_ex[:n_c_v, :], sig_o_s
                )
                if len(rem_idx) == 0:
                    break
                t_extra = comp["p_step"] @ t_extra[:n_c_v] - a_k @ sig_o_s
            if len(rem_idx) == 0:
                continue
            t_cur = g_base_v + t_extra
        else:
            t_cur = np.column_stack([tildes[s][sl_c] for s in range(n_src)])

        if l_rhs_v < n_rec_v:
            for x1, x2, a_k, r_in_s, r_out_s in reversed(
                comp["recon_steps"][: n_rec_v - l_rhs_v]
            ):
                sig_o_s = x2 @ t_cur
                rem_idx = _ret(rem_idx, r_in_s, r_out_s, x1 @ t_cur, sig_o_s)
                if len(rem_idx) == 0:
                    break
                t_cur = comp["p_step"] @ t_cur[:n_c_v] - a_k @ sig_o_s
        if len(rem_idx) == 0:
            continue

        n_deep_v = int(comp["n_deep"])
        deep_rem = max(0, n_deep_v - max(0, l_rhs_v - n_rec_v))
        if n_deep_v > 0:
            lvl_cache = r_level_caches.setdefault(cl.congruence_key, {})
            rad_v = 0.25 * (2.0 ** (-max(n_rec_v, l_rhs_v)))
            for step_i in range(deep_rem):
                m_rem = deep_rem - step_i
                r_m = lvl_cache.get(m_rem)
                if r_m is None:
                    r_m = redheffer_apply_level(
                        m_rem, comp["r_base"], comp["q_pows"]
                    )
                    lvl_cache[m_rem] = r_m
                sig_full = r_m @ t_cur
                rem_idx = _ret(
                    rem_idx,
                    2.0 * rad_v,
                    4.0 * rad_v,
                    sig_full[:n_c_v, :],
                    sig_full[n_c_v:, :],
                )
                if len(rem_idx) == 0:
                    break
                t_cur = (
                    comp["p_step"] @ t_cur[:n_c_v]
                    - comp["a_lap"] @ sig_full[n_c_v:, :]
                )
                rad_v *= 0.5
            r_base_r = 2.0 * rad_v
        else:
            r_base_r = float(comp["h0"])

        if len(rem_idx) > 0:
            sig_base = comp["r_base"] @ t_cur
            _ret(rem_idx, r_base_r, 2.0 * r_base_r, None, sig_base[n_c_v:, :])
            _eval_quad_list_accum(
                u_num,
                all_targets,
                rem_idx,
                _core_quads_for_comp(cl, comp, r_base_r, pc),
                sig_base[:n_c_v, :],
                pde,
                param,
                True,
            )
    return u_num
