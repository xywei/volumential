# SPDX-License-Identifier: MIT
"""Level-by-level 3D vertex/edge cluster RCIP compression and power-band base."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from volumential.fmm.recursive_3d_rcip._vertex_quad import (
    _build_cluster_step_ops,
    _cluster_at_origin,
    _cluster_shell_quads,
    _edge_cluster_dihedral_and_ratio,
    _eval_face_quad_block,
    _eval_face_quad_nodes,
)
from volumential.fmm.recursive_3d_rcip.primitives import (
    barycentric_lagrange_matrix,
    gl_panel,
)
from volumential.fmm.recursive_3d_rcip.redheffer import (
    RedhefferScattering,
    build_rcip_redheffer_step,
    redheffer_apply,
    redheffer_star,
    schur_rcip_step,
)
from volumential.fmm.recursive_3d_rcip.vertex_domains import VertexCluster3D


@dataclass(frozen=True)
class _Cluster3DCompression:
    """Internal compression record for one 3D vertex/edge/smooth cluster."""

    r_loc: np.ndarray
    m_base: np.ndarray
    r_base: np.ndarray
    p_step: np.ndarray
    p_shell: int
    p_core: int
    n_c: int
    n_s: int
    n_per: int
    n_fine_cluster: int
    n_doubled: int
    outer_quads: list[tuple[int, float, float, float, float, int]]
    recon_steps: list[tuple[np.ndarray, np.ndarray, float, float]]
    q_pows: list[RedhefferScattering]
    a_lap: np.ndarray | None
    n_deep: int
    n_outer: int
    pw_step: np.ndarray | None = None
    rhs_schur_levels: tuple[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            tuple[Any, Any],
            float,
            float,
        ],
        ...,
    ] = ()
    r_rhs_base: np.ndarray | None = None
    r_rhs_rad: float = 1.0
    pb_tip_h0: float = 0.0
    pb_vertex_expand: tuple[Any, ...] | None = None


def _build_3d_vertex_power_band_base(
    cluster: VertexCluster3D,
    p_shell: int,
    p_core: int,
    edge_cuts: tuple[float, ...],
    r_tip: float,
    pde: str,
    param: float,
    *,
    power_band: tuple[float, float] = (0.25, 25.0),
    power_tol: float = 1e-6,
) -> tuple[np.ndarray, tuple[Any, ...]]:
    """Build a radial power-band terminal vertex block on ``[0, 2*r_tip]^2``.

    Discretizes the inner vertex core ``[0, r_tip]^2`` with universal 1D radial
    power-band nodes on ``(0, 1]`` tensored with angular edge-graded panels,
    evaluates all cross-face integrals via exact 2D ``sinh_polar_rect_quad``
    through :func:`_eval_face_quad_block` on fine radial L-shells, and couples
    with the outer L-shell ``[r_tip, 2*r_tip]^2`` to return the compressed
    ``(n_c + n_s, n_c + n_s)`` inverse ``r_base`` and expansion handle.
    """
    from volumential.fmm.corner_power_band import build_power_band_basis

    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_faces = len(cluster.faces)
    n_fine_lvls = 14
    pb = build_power_band_basis(
        band=power_band,
        tol=power_tol,
        kind="dirichlet",
        n_coarse=p_core,
        include_constant=True,
        n_fine_per_panel=max(p_shell, 4),
        n_fine_levels=n_fine_lvls,
    )
    n_r = pb.num_nodes
    # The innermost square must be smaller than the smallest radial node.
    # Otherwise the near rule meets a target far closer than its panel is wide.
    n_fine_lvls = max(
        n_fine_lvls, 2 + math.ceil(-math.log2(float(pb.nodes.min())))
    )
    p_ang = max(2, min(p_shell, 4))
    ang_panels = list(pairwise(edge_cuts))
    gx_e, _ = gl_panel(p_ang, 0.0, 1.0)
    eta_panels = [a + (b - a) * gx_e for a, b in ang_panels]
    eta_nodes = np.concatenate(eta_panels)
    n_eta = len(eta_nodes)
    n_ang_f = 2 * n_eta
    n_in_f = n_ang_f * n_r
    n_inner = n_faces * n_in_f

    # Collocation target points on [0, r_tip]^2 in (face, sector, i_eta, i_r)
    rr_c = np.broadcast_to(pb.nodes[None, :], (n_eta, n_r))
    ee_c = np.broadcast_to(eta_nodes[:, None], (n_eta, n_r))
    u_c_f = np.stack([r_tip * rr_c, r_tip * rr_c * ee_c], axis=0).ravel()
    v_c_f = np.stack([r_tip * rr_c * ee_c, r_tip * rr_c], axis=0).ravel()
    tgt_pts_f: list[np.ndarray] = []
    for f in cluster.faces:
        pos_f, _, _ = f.eval_fn(u_c_f, v_c_f)
        tgt_pts_f.append(pos_f)
    tgt_all = np.vstack(tgt_pts_f)

    # Fine L-shells covering [0, r_tip]^2 down to r_tip * 2^(-n_fine_lvls)
    fine_quads_1f: list[tuple[float, float, float, float, int]] = []
    h_min = r_tip * (2.0 ** (-n_fine_lvls))
    fine_quads_1f.append((0.0, h_min, 0.0, h_min, p_shell))
    r_cur = h_min
    for _ in range(n_fine_lvls):
        r_nxt = 2.0 * r_cur
        for a, b in ang_panels:
            fine_quads_1f.append((r_cur * a, r_cur * b, r_cur, r_nxt, p_shell))
            fine_quads_1f.append((r_cur, r_nxt, r_cur * a, r_cur * b, p_shell))
        fine_quads_1f.append((r_cur, r_nxt, r_cur, r_nxt, p_shell))
        r_cur = r_nxt

    # Precompute interpolation E_quad (q^2, n_in_f) for every fine sub-quad
    u_gl, _ = gl_panel(p_shell, 0.0, 1.0)
    n_q_fine = p_shell * p_shell
    n_quads_1f = len(fine_quads_1f)
    rf_all = np.empty((n_quads_1f, n_q_fine), dtype=float)
    ef_all = np.empty((n_quads_1f, n_q_fine), dtype=float)
    sec_all = np.empty((n_quads_1f, n_q_fine), dtype=bool)
    for iq, (ua, ub, va, vb, _qo) in enumerate(fine_quads_1f):
        uq = ua + (ub - ua) * u_gl
        vq = va + (vb - va) * u_gl
        uu, vv = np.meshgrid(uq, vq, indexing="ij")
        uf = uu.ravel()
        vf = vv.ravel()
        uv_max = np.maximum(uf, vf)
        rf_all[iq] = np.maximum(uv_max / r_tip, 1e-30)
        ef_all[iq] = np.minimum(uf, vf) / np.maximum(uv_max, 1e-30)
        sec_all[iq] = uf < vf

    # Evaluate the power-band radial basis once per unique radius across all L-shells
    rf_uniq, rf_inv = np.unique(rf_all.ravel(), return_inverse=True)
    e_rad_all = pb.interpolation_matrix(rf_uniq)[rf_inv].reshape(
        n_quads_1f, n_q_fine, n_r
    )

    ef_flat = ef_all.ravel()
    ip_all = np.full(ef_flat.shape, len(ang_panels) - 1, dtype=int)
    for ip_k in range(len(ang_panels) - 2, -1, -1):
        ip_all[ef_flat <= ang_panels[ip_k][1] + 1e-14] = ip_k
    l_ang_flat = np.zeros((len(ef_flat), p_ang), dtype=float)
    for ip_k, eta_p in enumerate(eta_panels):
        m_ip = ip_all == ip_k
        if np.any(m_ip):
            l_ang_flat[m_ip] = barycentric_lagrange_matrix(
                eta_p, ef_flat[m_ip]
            )
    ip_2d = ip_all.reshape(n_quads_1f, n_q_fine)
    l_ang_3d = l_ang_flat.reshape(n_quads_1f, n_q_fine, p_ang)

    e_quads: list[np.ndarray] = []
    for iq in range(n_quads_1f):
        e_mat = np.zeros((n_q_fine, 2, n_eta, n_r), dtype=float)
        for q_idx in range(n_q_fine):
            sec_q = 1 if sec_all[iq, q_idx] else 0
            ip_sel = int(ip_2d[iq, q_idx])
            sl_e = slice(ip_sel * p_ang, (ip_sel + 1) * p_ang)
            e_mat[q_idx, sec_q, sl_e, :] = (
                l_ang_3d[iq, q_idx, :, None] * e_rad_all[iq, q_idx, None, :]
            )
        e_quads.append(e_mat.reshape(n_q_fine, n_in_f))

    # Outer L-shell [r_tip, 2*r_tip]^2
    q_o = _cluster_shell_quads(
        "vertex", n_faces, r_tip, 2.0 * r_tip, "shell", edge_cuts, p_shell, p_core
    )
    n_s = sum(q[5] * q[5] for q in q_o)
    o_pts_list: list[np.ndarray] = []
    o_fids_list: list[int] = []
    for fi, ua, ub, va, vb, qo in q_o:
        o_pts_list.append(
            _eval_face_quad_nodes(cluster.faces[fi], ua, ub, va, vb, qo)[0]
        )
        o_fids_list.extend([fi] * (qo * qo))
    o_pts = np.vstack(o_pts_list)
    o_fids = np.array(o_fids_list, dtype=int)

    # Assemble [[A_ii, K_io], [K_oi, I + K_oo]] via exact _eval_face_quad_block
    a_ii = np.eye(n_inner, dtype=dtype)
    k_oi = np.zeros((n_s, n_inner), dtype=dtype)
    for fs in range(n_faces):
        face_s = cluster.faces[fs]
        col_sl = slice(fs * n_in_f, (fs + 1) * n_in_f)
        act_ft = [
            ft
            for ft in range(n_faces)
            if ft != fs
            and not (
                face_s.plane_id >= 0
                and cluster.faces[ft].plane_id == face_s.plane_id
            )
        ]
        idx_in_rows = (
            np.concatenate(
                [np.arange(ft * n_in_f, (ft + 1) * n_in_f) for ft in act_ft]
            )
            if act_ft
            else np.empty(0, dtype=int)
        )
        o_mask = np.array(
            [
                int(o_fids[k]) != fs
                and not (
                    face_s.plane_id >= 0
                    and cluster.faces[int(o_fids[k])].plane_id == face_s.plane_id
                )
                for k in range(n_s)
            ],
            dtype=bool,
        )
        idx_o_rows = np.nonzero(o_mask)[0]
        comb_pts = np.vstack(
            [
                tgt_all[idx_in_rows] if len(idx_in_rows) else np.empty((0, 3)),
                o_pts[idx_o_rows] if len(idx_o_rows) else np.empty((0, 3)),
            ]
        )
        if len(comb_pts) == 0:
            continue
        acc = np.zeros((len(comb_pts), n_in_f), dtype=dtype)
        for (ua, ub, va, vb, qo), e_q in zip(
            fine_quads_1f, e_quads, strict=True
        ):
            blk = -2.0 * _eval_face_quad_block(
                comb_pts,
                face_s,
                ua,
                ub,
                va,
                vb,
                qo,
                pde,
                param,
                same_quad=False,
            )
            acc += blk @ e_q
        n_ir = len(idx_in_rows)
        if n_ir > 0:
            a_ii[idx_in_rows, col_sl] = acc[:n_ir]
        if len(idx_o_rows) > 0:
            k_oi[idx_o_rows, col_sl] = acc[n_ir:]

    k_io = np.zeros((n_inner, n_s), dtype=dtype)
    k_oo = np.zeros((n_s, n_s), dtype=dtype)
    off_s = 0
    for fi, ua, ub, va, vb, qo in q_o:
        nq = qo * qo
        face_s = cluster.faces[fi]
        col_sl = slice(off_s, off_s + nq)
        act_ft = [
            ft
            for ft in range(n_faces)
            if ft != fi
            and not (
                face_s.plane_id >= 0
                and cluster.faces[ft].plane_id == face_s.plane_id
            )
        ]
        if act_ft:
            idx_in_r = np.concatenate(
                [np.arange(ft * n_in_f, (ft + 1) * n_in_f) for ft in act_ft]
            )
            k_io[idx_in_r, col_sl] = -2.0 * _eval_face_quad_block(
                tgt_all[idx_in_r], face_s, ua, ub, va, vb, qo, pde, param
            )
        o_mask = np.array(
            [
                int(o_fids[k]) != fi
                and not (
                    face_s.plane_id >= 0
                    and cluster.faces[int(o_fids[k])].plane_id == face_s.plane_id
                )
                for k in range(n_s)
            ],
            dtype=bool,
        )
        if np.any(o_mask):
            k_oo[o_mask, col_sl] = -2.0 * _eval_face_quad_block(
                o_pts[o_mask], face_s, ua, ub, va, vb, qo, pde, param
            )
        off_s += nq

    # Prolongation P_core & weighted moment restriction WM_core on [0, r_tip]^2
    uc, wc = gl_panel(p_core, 0.0, r_tip)
    n_c_f = p_core * p_core
    n_c = n_faces * n_c_f
    wc_2d = np.outer(wc, wc).ravel()
    lu_c = barycentric_lagrange_matrix(uc, u_c_f)
    lv_c = barycentric_lagrange_matrix(uc, v_c_f)
    p_1f = (lu_c[:, :, None] * lv_c[:, None, :]).reshape(n_in_f, n_c_f)

    wm_1f = np.zeros((n_c_f, n_in_f), dtype=float)
    _, w_gl = gl_panel(p_shell, 0.0, 1.0)
    for (ua, ub, va, vb, _qo), e_q in zip(fine_quads_1f, e_quads, strict=True):
        uq = ua + (ub - ua) * u_gl
        vq = va + (vb - va) * u_gl
        wq = np.outer((ub - ua) * w_gl, (vb - va) * w_gl).ravel()
        uu, vv = np.meshgrid(uq, vq, indexing="ij")
        lu_q = barycentric_lagrange_matrix(uc, uu.ravel())
        lv_q = barycentric_lagrange_matrix(uc, vv.ravel())
        l_2d = (lu_q[:, :, None] * lv_q[:, None, :]).reshape(-1, n_c_f)
        wm_1f += (l_2d.T * wq[None, :]) @ e_q
    wm_1f = wm_1f / wc_2d[:, None]

    a_star = np.block([[a_ii, k_io], [k_oi, np.eye(n_s, dtype=dtype) + k_oo]])
    lu_star = lu_factor(a_star)
    p_full = np.zeros((n_inner + n_s, n_c + n_s), dtype=dtype)
    wm_full = np.zeros((n_c + n_s, n_inner + n_s), dtype=dtype)
    for f in range(n_faces):
        p_full[f * n_in_f : (f + 1) * n_in_f, f * n_c_f : (f + 1) * n_c_f] = p_1f
        wm_full[f * n_c_f : (f + 1) * n_c_f, f * n_in_f : (f + 1) * n_in_f] = (
            wm_1f
        )
    p_full[n_inner:, n_c:] = np.eye(n_s, dtype=dtype)
    wm_full[n_c:, n_inner:] = np.eye(n_s, dtype=dtype)

    r_base = wm_full @ lu_solve(lu_star, p_full)
    expand_rec = (lu_star, p_full, n_inner, n_in_f, fine_quads_1f, e_quads, q_o)
    return r_base, expand_rec


def _compress_cluster_3d(
    cluster: VertexCluster3D,
    p_shell: int,
    n_sub: int,
    edge_cuts: tuple[float, ...],
    pde: str,
    param: float,
    use_doubling: bool = True,
    p_core: int | None = None,
    l_rhs_exact: int = 0,
    *,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.25, 25.0),
    power_tol: float = 1e-6,
    power_outer_shells: int = 2,
) -> _Cluster3DCompression:
    """Compress one 3D cluster over ``n_sub`` dyadic levels in O(n_sub) time."""
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}"
        )
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_faces = len(cluster.faces)
    pc = p_shell if p_core is None else p_core

    if cluster.kind == "smooth":
        quads = _cluster_shell_quads(
            "smooth", n_faces, 0.0, 1.0, "core", edge_cuts, p_shell, pc
        )
        n_per = sum(q[5] * q[5] for q in quads)
        eye = np.eye(n_per, dtype=dtype)
        return _Cluster3DCompression(
            r_loc=eye,
            m_base=eye,
            r_base=eye,
            p_step=eye,
            p_shell=p_shell,
            p_core=pc,
            n_c=n_per,
            n_s=0,
            n_per=n_per,
            n_fine_cluster=n_per,
            n_doubled=0,
            outer_quads=quads,
            recon_steps=[],
            q_pows=[],
            a_lap=None,
            n_deep=0,
            n_outer=0,
        )

    p_step, pw_step, n_c, n_s = _build_cluster_step_ops(
        cluster.kind, n_faces, p_shell, edge_cuts, p_core=pc
    )
    n_per = n_c + n_s
    n_fine_cluster = n_c + n_sub * n_s

    def _group_nodes(
        qs: Sequence[tuple[int, float, float, float, float, int]],
    ) -> np.ndarray:
        return np.vstack(
            [
                _eval_face_quad_nodes(
                    cluster.faces[fi], ua, ub, va, vb, qo
                )[0]
                for fi, ua, ub, va, vb, qo in qs
            ]
        )

    def _group_mat(
        q_t: Sequence[tuple[int, float, float, float, float, int]],
        q_s: Sequence[tuple[int, float, float, float, float, int]],
        pde_: str,
        param_: float,
        same_group: bool = False,
        diff_only: bool = False,
    ) -> np.ndarray:
        dt = np.complex128 if pde_ == "helmholtz" else np.float64
        pt_t = _group_nodes(q_t)
        t_offs: list[int] = []
        t_cur = 0
        for _, _, _, _, _, qo in q_t:
            t_offs.append(t_cur)
            t_cur += qo * qo
        s_offs: list[int] = []
        s_cur = 0
        for _, _, _, _, _, qo in q_s:
            s_offs.append(s_cur)
            s_cur += qo * qo
        mat = np.zeros((t_cur, s_cur), dtype=dt)
        t_planes = [cluster.faces[fi].plane_id for fi, _, _, _, _, _ in q_t]
        for j, (fs, ua, ub, va, vb, qo_s) in enumerate(q_s):
            face_s = cluster.faces[fs]
            col_sl = slice(s_offs[j], s_offs[j] + qo_s * qo_s)
            if same_group and face_s.plane_id < 0:
                row_sl = slice(t_offs[j], t_offs[j] + qo_s * qo_s)
                mat[row_sl, col_sl] = _eval_face_quad_block(
                    pt_t[row_sl],
                    face_s,
                    ua,
                    ub,
                    va,
                    vb,
                    qo_s,
                    pde_,
                    param_,
                    same_quad=True,
                    diff_only=diff_only,
                )
            active_rows: list[int] = []
            for i, tp in enumerate(t_planes):
                if same_group and i == j:
                    continue
                if face_s.plane_id >= 0 and tp == face_s.plane_id:
                    continue
                active_rows.append(i)
            if active_rows:
                idx_pts = np.concatenate(
                    [
                        np.arange(t_offs[i], t_offs[i] + q_t[i][5] * q_t[i][5])
                        for i in active_rows
                    ]
                )
                mat[idx_pts, col_sl] = _eval_face_quad_block(
                    pt_t[idx_pts],
                    face_s,
                    ua,
                    ub,
                    va,
                    vb,
                    qo_s,
                    pde_,
                    param_,
                    same_quad=False,
                    diff_only=diff_only,
                )
        return mat

    # Opt-in power-band terminal core path (strictly isolated from default RCIP)
    if basis == "power_band":
        if cluster.kind == "edge" and n_faces == 2:
            from volumential.fmm.corner_power_band import (
                CornerOptions,
                build_power_band_corner_operator,
            )

            dihed, ratio_e = _edge_cluster_dihedral_and_ratio(cluster)
            pb_e_blk = build_power_band_corner_operator(
                dihed,
                CornerOptions(
                    basis="power_band",
                    band=(0.5, 50.0),
                    power_tol=max(power_tol, 1e-12),
                    kind="dirichlet",
                    n_coarse=p_shell,
                    outer_shells=2,
                ),
                panel_ordering="rcip_3d",
                aspect_ratio=ratio_e,
            )
            r_2d = pb_e_blk.compressed_inverse.astype(dtype)
            # Lift 2D [C0, C1, B0, B1] across-edge R along smooth edge axis v
            r_pb_e = np.kron(r_2d, np.eye(p_shell, dtype=dtype))
            m_e = max(0, int(power_outer_shells))
            if len(edge_cuts) > 2:
                r_seam = 0.5 * edge_cuts[1]
                r_cur_e = r_pb_e.copy()
                rad_e = 0.5 * r_seam * (2.0 ** (-m_e))
                for _ in range(m_e):
                    q_c = _cluster_shell_quads(
                        "edge", n_faces, 0.0, rad_e, "core", edge_cuts, p_shell, pc
                    )
                    q_b = _cluster_shell_quads(
                        "edge",
                        n_faces,
                        rad_e,
                        2.0 * rad_e,
                        "shell",
                        edge_cuts,
                        p_shell,
                        pc,
                    )
                    q_o = _cluster_shell_quads(
                        "edge",
                        n_faces,
                        2.0 * rad_e,
                        4.0 * rad_e,
                        "shell",
                        edge_cuts,
                        p_shell,
                        pc,
                    )
                    q_cb = q_c + q_b
                    a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
                    b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
                    d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                        q_o, q_o, pde, param, same_group=True
                    )
                    r_cur_e, _ = schur_rcip_step(
                        r_cur_e, a_k, b_k, d_k, p_step, pw_step
                    )
                    rad_e *= 2.0
                r_seam_c = pw_step @ r_cur_e @ p_step
                seam_cuts = [0.5 * c for c in edge_cuts] + [1.0]
                q_inner_s = [
                    (f, 0.0, seam_cuts[1], 0.0, 1.0, pc) for f in range(n_faces)
                ]
                q_outer_s = [
                    (f, ca, cb, 0.0, 1.0, p_shell)
                    for f in range(n_faces)
                    for ca, cb in pairwise(seam_cuts[1:])
                ]
                outer_quads_e = q_inner_s + q_outer_s
                n_o_tot = sum(q[5] * q[5] for q in q_outer_s)
                a_ext = -2.0 * _group_mat(
                    q_inner_s, q_outer_s, pde, param, same_group=False
                )
                b_ext = -2.0 * _group_mat(
                    q_outer_s, q_inner_s, pde, param, same_group=False
                )
                d_ext = np.eye(n_o_tot, dtype=dtype) - 2.0 * _group_mat(
                    q_outer_s, q_outer_s, pde, param, same_group=True
                )
                ra_e = r_seam_c @ a_ext
                lu_se = lu_factor(d_ext - b_ext @ ra_e)
                x2_e = lu_solve(
                    lu_se,
                    np.hstack(
                        [-(b_ext @ r_seam_c), np.eye(n_o_tot, dtype=dtype)]
                    ),
                )
                x2_1e = x2_e[:, :n_c]
                x2_2e = x2_e[:, n_c:]
                r_ext = np.block(
                    [[r_seam_c - ra_e @ x2_1e, -ra_e @ x2_2e], [x2_1e, x2_2e]]
                )
                return _Cluster3DCompression(
                    r_loc=r_ext,
                    m_base=np.eye(n_per, dtype=dtype),
                    r_base=r_pb_e,
                    p_step=p_step,
                    p_shell=p_shell,
                    p_core=pc,
                    n_c=n_c,
                    n_s=n_o_tot,
                    n_per=n_c + n_o_tot,
                    n_fine_cluster=n_c + (m_e + 2) * n_s + n_o_tot,
                    n_doubled=0,
                    outer_quads=outer_quads_e,
                    recon_steps=[],
                    q_pows=[],
                    a_lap=None,
                    n_deep=0,
                    n_outer=m_e,
                )

            r_cur_e = r_pb_e.copy()
            rad_e = 0.5 * (2.0 ** (-m_e))
            for _ in range(m_e):
                q_c = _cluster_shell_quads(
                    "edge", n_faces, 0.0, rad_e, "core", edge_cuts, p_shell, pc
                )
                q_b = _cluster_shell_quads(
                    "edge",
                    n_faces,
                    rad_e,
                    2.0 * rad_e,
                    "shell",
                    edge_cuts,
                    p_shell,
                    pc,
                )
                q_o = _cluster_shell_quads(
                    "edge",
                    n_faces,
                    2.0 * rad_e,
                    4.0 * rad_e,
                    "shell",
                    edge_cuts,
                    p_shell,
                    pc,
                )
                q_cb = q_c + q_b
                a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
                b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
                d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                    q_o, q_o, pde, param, same_group=True
                )
                r_cur_e, _ = schur_rcip_step(
                    r_cur_e, a_k, b_k, d_k, p_step, pw_step
                )
                rad_e *= 2.0
            outer_quads_e = _cluster_shell_quads(
                "edge", n_faces, 0.0, 0.5, "core", edge_cuts, p_shell, pc
            ) + _cluster_shell_quads(
                "edge", n_faces, 0.5, 1.0, "shell", edge_cuts, p_shell, pc
            )
            return _Cluster3DCompression(
                r_loc=r_cur_e,
                m_base=np.eye(n_per, dtype=dtype),
                r_base=r_pb_e,
                p_step=p_step,
                p_shell=p_shell,
                p_core=pc,
                n_c=n_c,
                n_s=n_s,
                n_per=n_per,
                n_fine_cluster=n_c + (m_e + 1) * n_s,
                n_doubled=0,
                outer_quads=outer_quads_e,
                recon_steps=[],
                q_pows=[],
                a_lap=None,
                n_deep=0,
                n_outer=m_e,
            )

        if cluster.kind == "vertex":
            cluster = _cluster_at_origin(cluster)
            m_v = max(0, int(power_outer_shells))
            h0_pb = 0.5 * (2.0 ** (-m_v))
            r_base_pb, exp_rec_pb = _build_3d_vertex_power_band_base(
                cluster,
                p_shell,
                pc,
                edge_cuts,
                r_tip=h0_pb,
                pde=pde,
                param=param,
                power_band=power_band,
                power_tol=power_tol,
            )
            r_cur_v = r_base_pb.copy()
            recon_v: list[tuple[np.ndarray, np.ndarray, float, float]] = []
            rad_v = h0_pb
            for _ in range(m_v):
                q_c = _cluster_shell_quads(
                    "vertex", n_faces, 0.0, rad_v, "core", edge_cuts, p_shell, pc
                )
                q_b = _cluster_shell_quads(
                    "vertex",
                    n_faces,
                    rad_v,
                    2.0 * rad_v,
                    "shell",
                    edge_cuts,
                    p_shell,
                    pc,
                )
                q_o = _cluster_shell_quads(
                    "vertex",
                    n_faces,
                    2.0 * rad_v,
                    4.0 * rad_v,
                    "shell",
                    edge_cuts,
                    p_shell,
                    pc,
                )
                q_cb = q_c + q_b
                a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
                b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
                d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                    q_o, q_o, pde, param, same_group=True
                )
                r_cur_v, x2_v = schur_rcip_step(
                    r_cur_v, a_k, b_k, d_k, p_step, pw_step
                )
                recon_v.append((x2_v, a_k, 2.0 * rad_v, 4.0 * rad_v))
                rad_v *= 2.0
            outer_quads_v = _cluster_shell_quads(
                "vertex", n_faces, 0.0, 0.5, "core", edge_cuts, p_shell, pc
            ) + _cluster_shell_quads(
                "vertex", n_faces, 0.5, 1.0, "shell", edge_cuts, p_shell, pc
            )
            n_inner_pb = int(exp_rec_pb[2])
            return _Cluster3DCompression(
                r_loc=r_cur_v,
                m_base=np.eye(n_per, dtype=dtype),
                r_base=r_base_pb,
                p_step=p_step,
                p_shell=p_shell,
                p_core=pc,
                n_c=n_c,
                n_s=n_s,
                n_per=n_per,
                n_fine_cluster=n_inner_pb + (m_v + 1) * n_s,
                n_doubled=0,
                outer_quads=outer_quads_v,
                recon_steps=recon_v,
                q_pows=[],
                a_lap=None,
                n_deep=0,
                n_outer=m_v,
                pw_step=pw_step,
                pb_tip_h0=h0_pb,
                pb_vertex_expand=exp_rec_pb,
            )

    # Determine scale-invariant deep levels vs outer non-Laplace/curved levels
    is_scale_inv = cluster.scale_invariant and cluster.kind == "vertex"
    if is_scale_inv:
        g0 = cluster.faces[0].flat_geom
        phys_l = float(np.linalg.norm(g0[1])) if g0 is not None else 0.5
        if pde == "laplace":
            n_outer = 0
        else:
            r_split = 1e-6 / max(param * max(phys_l, 1e-12), 1e-12)
            n_outer = max(2, min(n_sub - 1, math.ceil(-math.log2(r_split))))
    else:
        n_outer = n_sub - 1
    n_deep = (n_sub - 1) - n_outer

    h0 = 2.0 ** (-n_sub)
    recon_steps: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    recon_full: list[
        tuple[
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            float,
        ]
    ] = []
    q_pows: list[RedhefferScattering] = []
    a_lap_t: np.ndarray | None = None
    b_lap_t: np.ndarray | None = None
    d_lap_t: np.ndarray | None = None
    n_doubled = 0

    if is_scale_inv:
        q_c0 = _cluster_shell_quads(
            cluster.kind, n_faces, 0.0, 0.25, "core", edge_cuts, p_shell, pc
        )
        q_b0 = _cluster_shell_quads(
            cluster.kind, n_faces, 0.25, 0.5, "shell", edge_cuts, p_shell, pc
        )
        q_o0 = _cluster_shell_quads(
            cluster.kind, n_faces, 0.5, 1.0, "shell", edge_cuts, p_shell, pc
        )
        q_cb0 = q_c0 + q_b0
        d_cb_lap = _group_mat(q_cb0, q_cb0, "laplace", 0.0, same_group=True)
        a_lap_t = (
            -2.0 * _group_mat(q_cb0, q_o0, "laplace", 0.0, same_group=False)
        ).astype(dtype)
        b_lap_t = (
            -2.0 * _group_mat(q_o0, q_cb0, "laplace", 0.0, same_group=False)
        ).astype(dtype)
        d_lap_t = (
            np.eye(n_s)
            - 2.0 * _group_mat(q_o0, q_o0, "laplace", 0.0, same_group=True)
        ).astype(dtype)

        m_base = (np.eye(n_per) - 2.0 * d_cb_lap).astype(dtype)
        if pde != "laplace" and n_deep == 0:
            q_cb_h0 = _cluster_shell_quads(
                cluster.kind, n_faces, 0.0, h0, "core", edge_cuts, p_shell, pc
            ) + _cluster_shell_quads(
                cluster.kind, n_faces, h0, 2.0 * h0, "shell", edge_cuts, p_shell, pc
            )
            m_base = m_base - 2.0 * _group_mat(
                q_cb_h0, q_cb_h0, pde, param, same_group=True, diff_only=True
            )
        r_base = np.linalg.inv(m_base)

        if n_deep > 0 and use_doubling and n_deep >= 4:
            q_step = build_rcip_redheffer_step(
                a_lap_t, b_lap_t, d_lap_t, p_step, pw_step
            )
            max_b = math.floor(math.log2(n_deep)) + 1
            q_pows.append(q_step)
            for _ in range(max_b - 1):
                q_pows.append(redheffer_star(q_pows[-1], q_pows[-1]))
            q_acc: RedhefferScattering | None = None
            kk = n_deep
            bb = 0
            while kk > 0:
                if kk & 1:
                    q_acc = (
                        q_pows[bb]
                        if q_acc is None
                        else redheffer_star(q_acc, q_pows[bb])
                    )
                kk >>= 1
                bb += 1
            assert q_acc is not None
            r_cur = redheffer_apply(q_acc, r_base)
            n_doubled = n_deep
            rad = h0 * (2.0**n_deep)
        else:
            r_cur = r_base.copy()
            rad = h0
            for _ in range(n_deep):
                r_prev = r_cur.copy()
                r_cur, x2 = schur_rcip_step(
                    r_cur, a_lap_t, b_lap_t, d_lap_t, p_step, pw_step
                )
                recon_steps.append((x2, a_lap_t, 2.0 * rad, 4.0 * rad))
                recon_full.append(
                    (
                        r_prev,
                        r_cur.copy(),
                        a_lap_t,
                        b_lap_t,
                        d_lap_t,
                        2.0 * rad,
                        4.0 * rad,
                    )
                )
                rad *= 2.0

        for _ in range(n_outer):
            q_c = _cluster_shell_quads(
                cluster.kind, n_faces, 0.0, rad, "core", edge_cuts, p_shell, pc
            )
            q_b = _cluster_shell_quads(
                cluster.kind,
                n_faces,
                rad,
                2.0 * rad,
                "shell",
                edge_cuts,
                p_shell,
                pc,
            )
            q_o = _cluster_shell_quads(
                cluster.kind,
                n_faces,
                2.0 * rad,
                4.0 * rad,
                "shell",
                edge_cuts,
                p_shell,
                pc,
            )
            q_cb = q_c + q_b
            a_k = a_lap_t - 2.0 * _group_mat(
                q_cb, q_o, pde, param, same_group=False, diff_only=True
            )
            b_k = b_lap_t - 2.0 * _group_mat(
                q_o, q_cb, pde, param, same_group=False, diff_only=True
            )
            d_k = d_lap_t - 2.0 * _group_mat(
                q_o, q_o, pde, param, same_group=True, diff_only=True
            )
            r_prev = r_cur.copy()
            r_cur, x2 = schur_rcip_step(r_cur, a_k, b_k, d_k, p_step, pw_step)
            recon_steps.append((x2, a_k, 2.0 * rad, 4.0 * rad))
            recon_full.append(
                (
                    r_prev,
                    r_cur.copy(),
                    a_k,
                    b_k,
                    d_k,
                    2.0 * rad,
                    4.0 * rad,
                )
            )
            rad *= 2.0
    else:
        # Finite-length edge strip or curved vertex:
        # For kind == "edge", stop 1D across-edge recursion at r_seam = 0.5*c1
        # (matching adjacent vertex edge_cuts) and keep the outer edge_cuts
        # strips uncompressed in outer_quads so the edge-vertex seam matches!
        if cluster.kind == "edge" and len(edge_cuts) > 2:
            # Compress deep across-edge levels from h0 to r_seam = 0.5*edge_cuts[1]
            r_seam = 0.5 * edge_cuts[1]
            n_edge_deep = max(2, n_sub - round(-math.log2(r_seam)))
            h0_e = r_seam * (2.0 ** (-n_edge_deep))
            q_c0 = _cluster_shell_quads(
                "edge", n_faces, 0.0, h0_e, "core", edge_cuts, p_shell, pc
            )
            q_b0 = _cluster_shell_quads(
                "edge", n_faces, h0_e, 2.0 * h0_e, "shell", edge_cuts, p_shell, pc
            )
            q_cb0 = q_c0 + q_b0
            m_base = np.eye(n_per, dtype=dtype) - 2.0 * _group_mat(
                q_cb0, q_cb0, pde, param, same_group=True
            )
            r_base = np.linalg.inv(m_base)
            r_cur = r_base.copy()
            rad = h0_e
            for _ in range(n_edge_deep - 1):
                q_c = _cluster_shell_quads(
                    "edge", n_faces, 0.0, rad, "core", edge_cuts, p_shell, pc
                )
                q_b = _cluster_shell_quads(
                    "edge", n_faces, rad, 2.0 * rad, "shell", edge_cuts, p_shell, pc
                )
                q_o = _cluster_shell_quads(
                    "edge",
                    n_faces,
                    2.0 * rad,
                    4.0 * rad,
                    "shell",
                    edge_cuts,
                    p_shell,
                    pc,
                )
                q_cb = q_c + q_b
                a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
                b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
                d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                    q_o, q_o, pde, param, same_group=True
                )
                r_cur, _ = schur_rcip_step(r_cur, a_k, b_k, d_k, p_step, pw_step)
                rad *= 2.0
            # Now compress [0, 0.5*r_seam] U [0.5*r_seam, r_seam] onto [0, r_seam]
            # and couple directly with remaining outer cuts [r_seam, ..., 0.5, 1.0].
            r_seam_c = pw_step @ r_cur @ p_step
            seam_cuts = [0.5 * c for c in edge_cuts] + [1.0]
            q_inner_s = [
                (f, 0.0, seam_cuts[1], 0.0, 1.0, pc) for f in range(n_faces)
            ]
            q_outer_s = [
                (f, ca, cb, 0.0, 1.0, p_shell)
                for f in range(n_faces)
                for ca, cb in pairwise(seam_cuts[1:])
            ]
            outer_quads = q_inner_s + q_outer_s
            n_o_tot = sum(q[5] * q[5] for q in q_outer_s)
            a_ext = -2.0 * _group_mat(
                q_inner_s, q_outer_s, pde, param, same_group=False
            )
            b_ext = -2.0 * _group_mat(
                q_outer_s, q_inner_s, pde, param, same_group=False
            )
            d_ext = np.eye(n_o_tot, dtype=dtype) - 2.0 * _group_mat(
                q_outer_s, q_outer_s, pde, param, same_group=True
            )
            # Block inverse of [[R_seam_c^{-1}, a_ext], [b_ext, d_ext]] via Schur!
            ra_e = r_seam_c @ a_ext
            lu_se = lu_factor(d_ext - b_ext @ ra_e)
            x2_e = lu_solve(
                lu_se,
                np.hstack([-(b_ext @ r_seam_c), np.eye(n_o_tot, dtype=dtype)]),
            )
            x2_1e = x2_e[:, :n_c]
            x2_2e = x2_e[:, n_c:]
            r_ext = np.block(
                [[r_seam_c - ra_e @ x2_1e, -ra_e @ x2_2e], [x2_1e, x2_2e]]
            )
            return _Cluster3DCompression(
                r_loc=r_ext,
                m_base=m_base,
                r_base=r_base,
                p_step=p_step,
                p_shell=p_shell,
                p_core=pc,
                n_c=n_c,
                n_s=n_o_tot,
                n_per=n_c + n_o_tot,
                n_fine_cluster=n_c + n_edge_deep * n_s + n_o_tot,
                n_doubled=0,
                outer_quads=outer_quads,
                recon_steps=[],
                q_pows=[],
                a_lap=None,
                n_deep=0,
                n_outer=n_edge_deep - 1,
            )

        q_c0 = _cluster_shell_quads(
            cluster.kind, n_faces, 0.0, h0, "core", edge_cuts, p_shell, pc
        )
        q_b0 = _cluster_shell_quads(
            cluster.kind, n_faces, h0, 2.0 * h0, "shell", edge_cuts, p_shell, pc
        )
        q_cb0 = q_c0 + q_b0
        m_base = np.eye(n_per, dtype=dtype) - 2.0 * _group_mat(
            q_cb0, q_cb0, pde, param, same_group=True
        )
        r_base = np.linalg.inv(m_base)
        r_cur = r_base.copy()
        rad = h0
        for _ in range(n_sub - 1):
            q_c = _cluster_shell_quads(
                cluster.kind, n_faces, 0.0, rad, "core", edge_cuts, p_shell, pc
            )
            q_b = _cluster_shell_quads(
                cluster.kind,
                n_faces,
                rad,
                2.0 * rad,
                "shell",
                edge_cuts,
                p_shell,
                pc,
            )
            q_o = _cluster_shell_quads(
                cluster.kind,
                n_faces,
                2.0 * rad,
                4.0 * rad,
                "shell",
                edge_cuts,
                p_shell,
                pc,
            )
            q_cb = q_c + q_b
            a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
            b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
            d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                q_o, q_o, pde, param, same_group=True
            )
            r_prev = r_cur.copy()
            r_cur, x2 = schur_rcip_step(r_cur, a_k, b_k, d_k, p_step, pw_step)
            recon_steps.append((x2, a_k, 2.0 * rad, 4.0 * rad))
            recon_full.append(
                (
                    r_prev,
                    r_cur.copy(),
                    a_k,
                    b_k,
                    d_k,
                    2.0 * rad,
                    4.0 * rad,
                )
            )
            rad *= 2.0

    n_deep_eff = n_deep if n_doubled > 0 else 0
    n_outer_eff = n_outer if n_doubled > 0 else (n_sub - 1)
    rhs_lvls_out: list[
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
    r_rhs_base_out: np.ndarray | None = None
    r_rhs_rad_out = 1.0
    l_rhs_use = (
        min(int(l_rhs_exact), len(recon_full) + n_deep_eff)
        if (cluster.kind == "vertex" and l_rhs_exact > 0 and n_sub >= 3)
        else 0
    )
    if l_rhs_use > 0:
        n_rec_f = len(recon_full)

        def _eval_red_r(m_lvl: int) -> np.ndarray:
            if m_lvl == 0:
                return r_base
            q_acc_m: RedhefferScattering | None = None
            kk_m = m_lvl
            bb_m = 0
            while kk_m > 0:
                if kk_m & 1:
                    q_acc_m = (
                        q_pows[bb_m]
                        if q_acc_m is None
                        else redheffer_star(q_acc_m, q_pows[bb_m])
                    )
                kk_m >>= 1
                bb_m += 1
            assert q_acc_m is not None
            return redheffer_apply(q_acc_m, r_base)

        for k_r in range(l_rhs_use):
            if k_r < n_rec_f:
                r_in_k, r_k, a_k, b_k, d_k, r_in_s, r_out_s = recon_full[
                    n_rec_f - 1 - k_r
                ]
            else:
                assert (
                    a_lap_t is not None
                    and b_lap_t is not None
                    and d_lap_t is not None
                )
                m_rem = n_deep_eff - (k_r - n_rec_f)
                r_k = _eval_red_r(m_rem)
                r_in_k = _eval_red_r(m_rem - 1)
                a_k, b_k, d_k = a_lap_t, b_lap_t, d_lap_t
                r_in_s = 2.0 ** (-k_r - 1)
                r_out_s = 2.0 ** (-k_r)
            r_in_a = r_in_k @ a_k
            s_lu = lu_factor(d_k - b_k @ r_in_a)
            rhs_lvls_out.append((r_k, r_in_a, b_k, a_k, s_lu, r_in_s, r_out_s))
            r_rhs_base_out = r_in_k
        r_rhs_rad_out = float(2.0 ** (-l_rhs_use))

    outer_quads = _cluster_shell_quads(
        cluster.kind, n_faces, 0.0, 0.5, "core", edge_cuts, p_shell, pc
    ) + _cluster_shell_quads(
        cluster.kind, n_faces, 0.5, 1.0, "shell", edge_cuts, p_shell, pc
    )
    return _Cluster3DCompression(
        r_loc=r_cur,
        m_base=m_base,
        r_base=r_base,
        p_step=p_step,
        p_shell=p_shell,
        p_core=pc,
        n_c=n_c,
        n_s=n_s,
        n_per=n_per,
        n_fine_cluster=n_fine_cluster,
        n_doubled=n_doubled,
        outer_quads=outer_quads,
        recon_steps=recon_steps,
        q_pows=q_pows,
        a_lap=a_lap_t,
        n_deep=n_deep_eff,
        n_outer=n_outer_eff,
        pw_step=pw_step,
        rhs_schur_levels=tuple(rhs_lvls_out),
        r_rhs_base=r_rhs_base_out,
        r_rhs_rad=r_rhs_rad_out,
    )
