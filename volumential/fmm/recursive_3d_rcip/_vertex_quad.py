# SPDX-License-Identifier: MIT
"""Face quadrature blocks, cluster prolongation/restriction, and shell layouts."""

from __future__ import annotations

import math
from itertools import pairwise

import numpy as np

from volumential.fmm.recursive_3d_rcip.primitives import (
    barycentric_lagrange_batch,
    barycentric_lagrange_matrix,
    dlp_kernel_3d_diff_from_laplace,
    dlp_kernel_3d_split,
    gl_panel,
    sinh_polar_rect_quad,
    sinh_quad_1d_batch,
)
from volumential.fmm.recursive_3d_rcip.vertex_domains import (
    VertexCluster3D,
    VertexFace3D,
)


def _eval_face_quad_nodes(
    face: VertexFace3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 3D positions, normals, and quadrature weights on a face quad."""
    u, wu = gl_panel(order, ua, ub)
    v, wv = gl_panel(order, va, vb)
    uu, vv = np.meshgrid(u, v, indexing="ij")
    pos, nrm, jac = face.eval_fn(uu, vv)
    wts = (wu[:, None] * wv[None, :] * jac).ravel()
    return pos.reshape(-1, 3), nrm.reshape(-1, 3), wts


def _eval_face_quad_block(
    pos_t: np.ndarray,
    face: VertexFace3D,
    ua: float,
    ub: float,
    va: float,
    vb: float,
    order: int,
    pde: str,
    param: float,
    same_quad: bool = False,
    diff_only: bool = False,
    nq_hi: int = 20,
    target_plane_id: int = -2,
) -> np.ndarray:
    """Assemble ``(nt, order*order)`` DLP block (full or diff) from one quad."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_t = len(pos_t)
    n_s = order * order

    if face.plane_id >= 0 and target_plane_id == face.plane_id:
        return np.zeros((n_t, n_s), dtype=dtype)

    if face.plane_info is not None:
        p_pl, n_pl = face.plane_info
        hp_pl = np.abs((pos_t - p_pl[None, :]) @ n_pl)
        ref_pl = np.maximum(
            np.linalg.norm(pos_t, axis=-1), float(np.linalg.norm(p_pl))
        )
        if bool(np.all(hp_pl <= 1e-14 * ref_pl)):
            return np.zeros((n_t, n_s), dtype=dtype)

    if face.flat_geom is not None:
        o_s, e1_s, e2_s, n_s_vec = face.flat_geom
        rel_all = pos_t - o_s[None, :]
        hp_all = np.abs(rel_all @ n_s_vec)
        ref_fl = np.maximum(
            np.linalg.norm(pos_t, axis=-1), float(np.linalg.norm(o_s))
        )
        if bool(np.all(hp_all <= 1e-14 * ref_fl)):
            return np.zeros((n_t, n_s), dtype=dtype)
        e1_sq = float(np.dot(e1_s, e1_s))
        e2_sq = float(np.dot(e2_s, e2_s))
        up_all = (rel_all @ e1_s) / e1_sq
        vp_all = (rel_all @ e2_s) / e2_sq
        u_cl_all = np.clip(up_all, ua, ub)
        v_cl_all = np.clip(vp_all, va, vb)
        dist_est = np.sqrt(
            hp_all * hp_all
            + (up_all - u_cl_all) ** 2 * e1_sq
            + (vp_all - v_cl_all) ** 2 * e2_sq
        )
        scale_u_flat = math.sqrt(e1_sq)
        scale_v_flat = math.sqrt(e2_sq)
        diam = max(
            math.hypot((ub - ua) * scale_u_flat, (vb - va) * scale_v_flat),
            1e-14,
        )
    else:
        ps_chk, _, _ = _eval_face_quad_nodes(face, ua, ub, va, vb, order)
        p_min = np.min(ps_chk, axis=0)
        p_max = np.max(ps_chk, axis=0)
        ctr = 0.5 * (p_min + p_max)
        half_d = float(np.linalg.norm(0.5 * (p_max - p_min)))
        diam = max(2.0 * half_d, 1e-14)
        dist_est = np.maximum(
            np.linalg.norm(pos_t - ctr[None, :], axis=-1) - half_d, 0.0
        )

    def _keval(xt: np.ndarray, xs: np.ndarray, ns: np.ndarray) -> np.ndarray:
        if diff_only:
            return dlp_kernel_3d_diff_from_laplace(xt, xs, ns, pde, param)
        return dlp_kernel_3d_split(xt, xs, ns, 1.0, pde, param, "full")

    if same_quad:
        if face.plane_id >= 0:
            return np.zeros((n_t, n_s), dtype=dtype)
        us, _ = gl_panel(order, ua, ub)
        vs, _ = gl_panel(order, va, vb)
        k_mat = np.zeros((n_t, n_s), dtype=dtype)
        du = ub - ua
        dv = vb - va
        um = 0.5 * (ua + ub)
        vm = 0.5 * (va + vb)
        eps = 1e-4 * min(du, dv)
        p_u1, _, _ = face.eval_fn(np.array([um + eps]), np.array([vm]))
        p_u0, _, _ = face.eval_fn(np.array([um - eps]), np.array([vm]))
        p_v1, _, _ = face.eval_fn(np.array([um]), np.array([vm + eps]))
        p_v0, _, _ = face.eval_fn(np.array([um]), np.array([vm - eps]))
        sx = max(float(np.linalg.norm(p_u1 - p_u0)) / (2.0 * eps), 1e-6)
        sy = max(float(np.linalg.norm(p_v1 - p_v0)) / (2.0 * eps), 1e-6)
        n_tau_seg = max(10, order + 3)
        n_r_seg = max(14, order + 7)
        for ia, u0 in enumerate(us):
            for ib, v0 in enumerate(vs):
                it = ia * order + ib
                uq, vq, wq = sinh_polar_rect_quad(
                    ua,
                    ub,
                    va,
                    vb,
                    float(u0),
                    float(v0),
                    sx,
                    sy,
                    n_tau=n_tau_seg,
                    n_r=n_r_seg,
                    tau_breaks=(-3.0, -1.5, 0.0, 1.5, 3.0),
                )
                pos_q, nrm_q, jac_q = face.eval_fn(uq, vq)
                kv = _keval(pos_t[it, None, :], pos_q, nrm_q) * jac_q * wq
                l_u = barycentric_lagrange_matrix(us, uq)
                l_v = barycentric_lagrange_matrix(vs, vq)
                basis = (l_u[:, :, None] * l_v[:, None, :]).reshape(len(uq), n_s)
                k_mat[it] = kv @ basis
        return k_mat

    ps, ns, ws = _eval_face_quad_nodes(face, ua, ub, va, vb, order)
    k_mat = np.zeros((n_t, n_s), dtype=dtype)

    if diff_only:
        # Bounded O(k^2) perturbation: plain GL for far, upsampled GL for mid,
        # light 14-pt sinh only for adjacent rows where dot/r jumps across an edge.
        far = dist_est > 1.2 * diam
        mid = (~far) & (dist_est > 0.25 * diam)
        near_tiers: tuple[tuple[np.ndarray, int], ...] = (((~far) & (~mid), 14),)
    else:
        far = dist_est > 1.5 * diam
        mid = (~far) & (dist_est > 0.6 * diam)
        near1 = (~far) & (~mid) & (dist_est > 0.15 * diam)
        near2 = (~far) & (~mid) & (~near1)
        near_tiers = ((near1, 14), (near2, nq_hi))

    if np.any(far):
        k_mat[far] = (
            _keval(pos_t[far, None, :], ps[None, :, :], ns[None, :, :])
            * ws[None, :]
        )

    if np.any(mid):
        nm = max(12, order + 4)
        us, _ = gl_panel(order, ua, ub)
        vs, _ = gl_panel(order, va, vb)
        um, wum = gl_panel(nm, ua, ub)
        vm, wvm = gl_panel(nm, va, vb)
        lu_m = barycentric_lagrange_matrix(us, um)
        lv_m = barycentric_lagrange_matrix(vs, vm)
        uum, vvm = np.meshgrid(um, vm, indexing="ij")
        pm, nm_v, jm = face.eval_fn(uum, vvm)
        wm = (wum[:, None] * wvm[None, :] * jm).ravel()
        km = (
            _keval(
                pos_t[mid, None, :], pm.reshape(1, -1, 3), nm_v.reshape(1, -1, 3)
            )
            * wm[None, :]
        ).reshape(-1, nm, nm)
        k_mat[mid] = np.matmul(lu_m.T, np.matmul(km, lv_m)).reshape(-1, n_s)

    for mask, nq in near_tiers:
        if not np.any(mask):
            continue
        pt_n = pos_t[mask]
        us, _ = gl_panel(order, ua, ub)
        vs, _ = gl_panel(order, va, vb)
        if face.flat_geom is not None:
            o_s, e1_s, e2_s, n_s_vec = face.flat_geom
            e1_sq = float(np.dot(e1_s, e1_s))
            e2_sq = float(np.dot(e2_s, e2_s))
            rel = pt_n - o_s[None, :]
            up = (rel @ e1_s) / e1_sq
            vp = (rel @ e2_s) / e2_sq
            hp = np.abs(rel @ n_s_vec)
            u_cl = np.clip(up, ua, ub)
            v_cl = np.clip(vp, va, vb)
            dist = np.sqrt(
                hp * hp + (up - u_cl) ** 2 * e1_sq + (vp - v_cl) ** 2 * e2_sq
            )
            scale_u: float | np.ndarray = math.sqrt(e1_sq)
            scale_v: float | np.ndarray = math.sqrt(e2_sq)
        else:
            ug = np.linspace(ua, ub, 5)
            vg = np.linspace(va, vb, 5)
            uug, vvg = np.meshgrid(ug, vg, indexing="ij")
            pg, _, _ = face.eval_fn(uug, vvg)
            pg_flat = pg.reshape(-1, 3)
            d_grid = np.linalg.norm(
                pt_n[:, None, :] - pg_flat[None, :, :], axis=-1
            )
            idx_min = np.argmin(d_grid, axis=1)
            u_cl = uug.ravel()[idx_min].copy()
            v_cl = vvg.ravel()[idx_min].copy()
            eps_u = 1e-5 * max(ub - ua, 1e-8)
            eps_v = 1e-5 * max(vb - va, 1e-8)
            for _ in range(3):
                p0, _, _ = face.eval_fn(u_cl, v_cl)
                pu1, _, _ = face.eval_fn(u_cl + eps_u, v_cl)
                pu0, _, _ = face.eval_fn(u_cl - eps_u, v_cl)
                pv1, _, _ = face.eval_fn(u_cl, v_cl + eps_v)
                pv0, _, _ = face.eval_fn(u_cl, v_cl - eps_v)
                ju = (pu1 - pu0) / (2.0 * eps_u)
                jv = (pv1 - pv0) / (2.0 * eps_v)
                res_v = pt_n - p0
                g11 = np.sum(ju * ju, axis=-1) + 1e-14
                g12 = np.sum(ju * jv, axis=-1)
                g22 = np.sum(jv * jv, axis=-1) + 1e-14
                b1 = np.sum(ju * res_v, axis=-1)
                b2 = np.sum(jv * res_v, axis=-1)
                det = np.maximum(g11 * g22 - g12 * g12, 1e-24)
                u_cl = np.clip(u_cl + (g22 * b1 - g12 * b2) / det, ua, ub)
                v_cl = np.clip(v_cl + (-g12 * b1 + g11 * b2) / det, va, vb)
            p_cl, _, _ = face.eval_fn(u_cl, v_cl)
            dist = np.linalg.norm(pt_n - p_cl, axis=-1)
            pu1, _, _ = face.eval_fn(u_cl + eps_u, v_cl)
            pu0, _, _ = face.eval_fn(u_cl - eps_u, v_cl)
            pv1, _, _ = face.eval_fn(u_cl, v_cl + eps_v)
            pv0, _, _ = face.eval_fn(u_cl, v_cl - eps_v)
            scale_u = np.maximum(
                np.linalg.norm(pu1 - pu0, axis=-1) / (2.0 * eps_u), 1e-6
            )
            scale_v = np.maximum(
                np.linalg.norm(pv1 - pv0, axis=-1) / (2.0 * eps_v), 1e-6
            )

        uq, wuq = sinh_quad_1d_batch(ua, ub, u_cl, dist / scale_u, nq)
        vq, wvq = sinh_quad_1d_batch(va, vb, v_cl, dist / scale_v, nq)
        l_u = barycentric_lagrange_batch(us, uq)
        l_v = barycentric_lagrange_batch(vs, vq)
        uu_3d = np.broadcast_to(uq[:, :, None], (len(pt_n), nq, nq))
        vv_3d = np.broadcast_to(vq[:, None, :], (len(pt_n), nq, nq))
        pos_q, nrm_q, jac_q = face.eval_fn(uu_3d, vv_3d)
        kv = (
            _keval(pt_n[:, None, None, :], pos_q, nrm_q)
            * jac_q
            * wuq[:, :, None]
            * wvq[:, None, :]
        )
        res = np.matmul(np.swapaxes(l_u, -1, -2), np.matmul(kv, l_v))
        k_mat[mask] = res.reshape(-1, n_s)
    return k_mat


def _cluster_at_origin(cluster: VertexCluster3D) -> VertexCluster3D:
    """Return ``cluster`` moved so that its vertex is the origin, if possible."""
    if any(f.at_origin is None for f in cluster.faces):
        return cluster
    return VertexCluster3D(
        kind=cluster.kind,
        faces=tuple(f.at_origin() for f in cluster.faces if f.at_origin),
        anchor=np.zeros(3),
        congruence_key=cluster.congruence_key,
        scale_invariant=cluster.scale_invariant,
    )


def _build_cluster_step_ops(
    kind: str,
    n_faces: int,
    p_shell: int,
    edge_cuts: tuple[float, ...],
    p_core: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Build exact ``(P_step, PW_step, n_c, n_s)`` for a vertex or edge cluster.

    Supports distinct core order ``p_core >= p_shell`` on the inner core
    ``C_k = [0, r]^2`` so the core-to-outer shell interpolation reaches
    ``< 1e-11`` accuracy while keeping the L-shell size ``n_s`` compact.
    """
    p = p_shell
    pc = p_shell if p_core is None else p_core
    p2_dof = p * p
    pc2_dof = pc * pc
    tc, wc = gl_panel(pc, 0.0, 1.0)
    t_lo_c, w_lo_c = gl_panel(pc, 0.0, 0.5)
    t_hi_s, w_hi_s = gl_panel(p, 0.5, 1.0)
    p_lo_c = barycentric_lagrange_matrix(tc, t_lo_c)
    p_hi_s = barycentric_lagrange_matrix(tc, t_hi_s)
    pw_lo_c = (p_lo_c.T * w_lo_c[None, :]) / wc[:, None]
    pw_hi_s = (p_hi_s.T * w_hi_s[None, :]) / wc[:, None]

    if kind == "edge":
        t_v_c, w_v_c = gl_panel(pc, 0.0, 1.0)
        t_v_s, w_v_s = gl_panel(p, 0.0, 1.0)
        p_v_cs = barycentric_lagrange_matrix(t_v_c, t_v_s)
        pw_v_sc = (p_v_cs.T * w_v_s[None, :]) / w_v_c[:, None]
        eye_pc = np.eye(pc, dtype=float)
        n_c = n_faces * pc2_dof
        n_s = n_faces * p2_dof
        p_step = np.zeros((n_c + n_s, n_c), dtype=float)
        pw_step = np.zeros((n_c, n_c + n_s), dtype=float)
        p_u_lo = np.kron(p_lo_c, eye_pc)
        p_u_hi = np.kron(p_hi_s, p_v_cs)
        pw_u_lo = np.kron(pw_lo_c, eye_pc)
        pw_u_hi = np.kron(pw_hi_s, pw_v_sc)
        for f in range(n_faces):
            sl_c = slice(f * pc2_dof, (f + 1) * pc2_dof)
            sl_s = slice(n_c + f * p2_dof, n_c + (f + 1) * p2_dof)
            p_step[sl_c, sl_c] = p_u_lo
            p_step[sl_s, sl_c] = p_u_hi
            pw_step[sl_c, sl_c] = pw_u_lo
            pw_step[sl_c, sl_s] = pw_u_hi
        return p_step, pw_step, n_c, n_s

    e_p: list[np.ndarray] = []
    e_pw: list[np.ndarray] = []
    for a, b in pairwise(edge_cuts):
        te, we = gl_panel(p, 0.5 * a, 0.5 * b)
        pe = barycentric_lagrange_matrix(tc, te)
        e_p.append(pe)
        e_pw.append((pe.T * we[None, :]) / wc[:, None])

    m_e = len(edge_cuts) - 1
    n_q_sh = 2 * m_e + 1
    n_c = n_faces * pc2_dof
    n_s = n_faces * n_q_sh * p2_dof
    p_step = np.zeros((n_c + n_s, n_c), dtype=float)
    pw_step = np.zeros((n_c, n_c + n_s), dtype=float)
    for f in range(n_faces):
        sl_c = slice(f * pc2_dof, (f + 1) * pc2_dof)
        p_step[sl_c, sl_c] = np.kron(p_lo_c, p_lo_c)
        pw_step[sl_c, sl_c] = np.kron(pw_lo_c, pw_lo_c)
        qi = 0
        for pe, pwe in zip(e_p, e_pw, strict=True):
            sl_b = slice(
                n_c + (f * n_q_sh + qi) * p2_dof,
                n_c + (f * n_q_sh + qi + 1) * p2_dof,
            )
            p_step[sl_b, sl_c] = np.kron(pe, p_hi_s)
            pw_step[sl_c, sl_b] = np.kron(pwe, pw_hi_s)
            qi += 1
        for pe, pwe in zip(e_p, e_pw, strict=True):
            sl_b = slice(
                n_c + (f * n_q_sh + qi) * p2_dof,
                n_c + (f * n_q_sh + qi + 1) * p2_dof,
            )
            p_step[sl_b, sl_c] = np.kron(p_hi_s, pe)
            pw_step[sl_c, sl_b] = np.kron(pw_hi_s, pwe)
            qi += 1
        sl_b = slice(
            n_c + (f * n_q_sh + qi) * p2_dof,
            n_c + (f * n_q_sh + qi + 1) * p2_dof,
        )
        p_step[sl_b, sl_c] = np.kron(p_hi_s, p_hi_s)
        pw_step[sl_c, sl_b] = np.kron(pw_hi_s, pw_hi_s)
    return p_step, pw_step, n_c, n_s


def _cluster_shell_quads(
    kind: str,
    n_faces: int,
    r_in: float,
    r_out: float,
    shell_type: str,
    edge_cuts: tuple[float, ...],
    p_shell: int,
    p_core: int | None = None,
) -> list[tuple[int, float, float, float, float, int]]:
    """Enumerate ``(face_idx, ua, ub, va, vb, order)`` quads in a cluster shell."""
    pc = p_shell if p_core is None else p_core
    quads: list[tuple[int, float, float, float, float, int]] = []
    if kind == "smooth":
        for f in range(n_faces):
            quads.append((f, 0.0, 1.0, 0.0, 1.0, pc))
        return quads
    if kind == "edge":
        for f in range(n_faces):
            if shell_type == "core":
                quads.append((f, 0.0, r_out, 0.0, 1.0, pc))
            else:
                quads.append((f, r_in, r_out, 0.0, 1.0, p_shell))
        return quads
    for f in range(n_faces):
        if shell_type == "core":
            quads.append((f, 0.0, r_out, 0.0, r_out, pc))
        else:
            for a, b in pairwise(edge_cuts):
                quads.append((f, r_in * a, r_in * b, r_in, r_out, p_shell))
            for a, b in pairwise(edge_cuts):
                quads.append((f, r_in, r_out, r_in * a, r_in * b, p_shell))
            quads.append((f, r_in, r_out, r_in, r_out, p_shell))
    return quads


def _edge_cluster_dihedral_and_ratio(
    cluster: VertexCluster3D,
) -> tuple[float, float]:
    """Compute interior dihedral angle and arm ratio of an edge cluster."""
    u_pr = np.array([0.0, 1e-6], dtype=float)
    v_pr = np.array([0.5, 0.5], dtype=float)
    p0, n0, _ = cluster.faces[0].eval_fn(u_pr, v_pr)
    p1, _n1, _ = cluster.faces[1].eval_fn(u_pr, v_pr)
    t0 = p0[1] - p0[0]
    t1 = p1[1] - p1[0]
    l0 = float(np.linalg.norm(t0))
    l1 = float(np.linalg.norm(t1))
    u0 = t0 / max(l0, 1e-300)
    u1 = t1 / max(l1, 1e-300)
    cos_th = float(np.clip(np.dot(u0, u1), -1.0, 1.0))
    angle = math.acos(cos_th)
    # Interior is on the -n0 side of face 0; if t1 points toward +n0, angle > pi
    if float(np.dot(u1, n0[0])) > 0.0:
        angle = 2.0 * math.pi - angle
    return angle, l1 / max(l0, 1e-300)
