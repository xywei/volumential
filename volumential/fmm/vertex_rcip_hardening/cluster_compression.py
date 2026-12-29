# SPDX-License-Identifier: MIT
"""Hardened recursive 3D cluster compression and full fine-shell reconstruction."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from volumential.fmm.recursive_3d_rcip import (
    RedhefferScattering,
    VertexCluster3D,
    build_rcip_redheffer_step,
    redheffer_apply,
    redheffer_star,
    schur_rcip_step,
)
from volumential.fmm.vertex_rcip_hardening.quadrature import (
    _bary_matrix_quiet,
    _eval_face_quad_nodes_fast,
    _gl_panel,
    eval_face_quad_block_hardened,
)


def _build_cluster_step_ops_matched(
    kind: str,
    n_faces: int,
    p_shell: int,
    face_cuts: Sequence[Any],
    p_core: int,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Build exact ``(P_step, PW_step, n_c, n_s)`` for per-face matched cuts."""
    p = p_shell
    pc = p_core
    p2_dof = p * p
    pc2_dof = pc * pc
    tc, wc = _gl_panel(pc, 0.0, 1.0)
    t_lo_c, w_lo_c = _gl_panel(pc, 0.0, 0.5)
    t_hi_s, w_hi_s = _gl_panel(p, 0.5, 1.0)
    p_lo_c = _bary_matrix_quiet(tc, t_lo_c)
    p_hi_s = _bary_matrix_quiet(tc, t_hi_s)
    pw_lo_c = (p_lo_c.T * w_lo_c[None, :]) / wc[:, None]
    pw_hi_s = (p_hi_s.T * w_hi_s[None, :]) / wc[:, None]

    if kind == "edge":
        t_v_c, w_v_c = _gl_panel(pc, 0.0, 1.0)
        t_v_s, w_v_s = _gl_panel(p, 0.0, 1.0)
        p_v_cs = _bary_matrix_quiet(t_v_c, t_v_s)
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

    # Vertex cluster with per-face (u_cuts, v_cuts)
    n_c = n_faces * pc2_dof
    face_n_q = [(len(u_c) - 1) + (len(v_c) - 1) + 1 for u_c, v_c in face_cuts]
    n_s = sum(nq * p2_dof for nq in face_n_q)
    p_step = np.zeros((n_c + n_s, n_c), dtype=float)
    pw_step = np.zeros((n_c, n_c + n_s), dtype=float)

    shell_off = n_c
    for f, (u_cuts, v_cuts) in enumerate(face_cuts):
        sl_c = slice(f * pc2_dof, (f + 1) * pc2_dof)
        p_step[sl_c, sl_c] = np.kron(p_lo_c, p_lo_c)
        pw_step[sl_c, sl_c] = np.kron(pw_lo_c, pw_lo_c)

        for a, b in pairwise(u_cuts):
            te, we = _gl_panel(p, 0.5 * a, 0.5 * b)
            pe = _bary_matrix_quiet(tc, te)
            pwe = (pe.T * we[None, :]) / wc[:, None]
            sl_b = slice(shell_off, shell_off + p2_dof)
            p_step[sl_b, sl_c] = np.kron(pe, p_hi_s)
            pw_step[sl_c, sl_b] = np.kron(pwe, pw_hi_s)
            shell_off += p2_dof

        for a, b in pairwise(v_cuts):
            te, we = _gl_panel(p, 0.5 * a, 0.5 * b)
            pe = _bary_matrix_quiet(tc, te)
            pwe = (pe.T * we[None, :]) / wc[:, None]
            sl_b = slice(shell_off, shell_off + p2_dof)
            p_step[sl_b, sl_c] = np.kron(p_hi_s, pe)
            pw_step[sl_c, sl_b] = np.kron(pw_hi_s, pwe)
            shell_off += p2_dof

        sl_b = slice(shell_off, shell_off + p2_dof)
        p_step[sl_b, sl_c] = np.kron(p_hi_s, p_hi_s)
        pw_step[sl_c, sl_b] = np.kron(pw_hi_s, pw_hi_s)
        shell_off += p2_dof

    return p_step, pw_step, n_c, n_s


def _cluster_shell_quads_matched(
    kind: str,
    n_faces: int,
    r_in: float,
    r_out: float,
    shell_type: str,
    face_cuts: Sequence[Any],
    p_shell: int,
    p_core: int,
    face_r_scales: Sequence[float] | None = None,
) -> list[tuple[int, float, float, float, float, int]]:
    """Enumerate ``(face_idx, ua, ub, va, vb, order)`` quads with matched cuts."""
    quads: list[tuple[int, float, float, float, float, int]] = []
    if kind == "smooth":
        for f in range(n_faces):
            quads.append((f, 0.0, 1.0, 0.0, 1.0, p_core))
        return quads
    if kind == "edge":
        for f in range(n_faces):
            sc = 1.0 if face_r_scales is None else float(face_r_scales[f])
            if shell_type == "core":
                quads.append((f, 0.0, r_out * sc, 0.0, 1.0, p_core))
            else:
                quads.append((f, r_in * sc, r_out * sc, 0.0, 1.0, p_shell))
        return quads
    for f, (u_cuts, v_cuts) in enumerate(face_cuts):
        if shell_type == "core":
            quads.append((f, 0.0, r_out, 0.0, r_out, p_core))
        else:
            for a, b in pairwise(u_cuts):
                quads.append((f, r_in * a, r_in * b, r_in, r_out, p_shell))
            for a, b in pairwise(v_cuts):
                quads.append((f, r_in, r_out, r_in * a, r_in * b, p_shell))
            quads.append((f, r_in, r_out, r_in, r_out, p_shell))
    return quads


@dataclass(frozen=True)
class _HardenedClusterCompression:
    """Internal compression and reconstruction record for one 3D cluster."""

    kind: str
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
    face_cuts: tuple[Any, ...]
    face_r_scales: tuple[float, ...] | None
    recon_steps: list[tuple[np.ndarray, np.ndarray, float, float]]
    q_pows: list[RedhefferScattering]
    a_lap: np.ndarray | None
    n_deep: int
    n_outer: int
    h0_base: float
    # Edge-cluster seam reconstruction fields (for kind == "edge" outer strips)
    edge_outer_quads_only: list[tuple[int, float, float, float, float, int]]
    edge_a_ext: np.ndarray | None
    edge_x2_ext: np.ndarray | None
    work_record: dict[str, int]


def _compress_cluster_hardened(
    cluster: VertexCluster3D,
    p_shell: int,
    p_core: int,
    n_sub: int,
    default_edge_cuts: tuple[float, ...],
    face_cuts_override: Any,
    pde: str,
    param: float,
    use_doubling: bool = True,
) -> _HardenedClusterCompression:
    """Compress one 3D cluster with per-face matched cuts and full recon data."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_faces = len(cluster.faces)

    if cluster.kind == "smooth":
        quads = [(f, 0.0, 1.0, 0.0, 1.0, p_core) for f in range(n_faces)]
        n_per = sum(q[5] * q[5] for q in quads)
        eye = np.eye(n_per, dtype=dtype)
        return _HardenedClusterCompression(
            kind="smooth",
            r_loc=eye,
            m_base=eye,
            r_base=eye,
            p_step=eye,
            p_shell=p_shell,
            p_core=p_core,
            n_c=n_per,
            n_s=0,
            n_per=n_per,
            n_fine_cluster=n_per,
            n_doubled=0,
            outer_quads=quads,
            face_cuts=(),
            face_r_scales=None,
            recon_steps=[],
            q_pows=[],
            a_lap=None,
            n_deep=0,
            n_outer=0,
            h0_base=1.0,
            edge_outer_quads_only=[],
            edge_a_ext=None,
            edge_x2_ext=None,
            work_record={
                "n_c": n_per,
                "n_s": 0,
                "n_schur_steps": 0,
                "n_redheffer_stars": 0,
                "used_redheffer": 0,
                "n_seam_outer": 0,
            },
        )

    if cluster.kind == "vertex":
        if face_cuts_override is None:
            face_cuts: tuple[Any, ...] = tuple(
                (default_edge_cuts, default_edge_cuts) for _ in range(n_faces)
            )
        else:
            face_cuts = tuple(face_cuts_override)
    elif face_cuts_override is None:
        face_cuts = tuple(default_edge_cuts for _ in range(n_faces))
    else:
        face_cuts = tuple(face_cuts_override)

    p_step, pw_step, n_c, n_s = _build_cluster_step_ops_matched(
        cluster.kind, n_faces, p_shell, face_cuts, p_core=p_core
    )
    n_per = n_c + n_s

    def _group_nodes(
        qs: Sequence[tuple[int, float, float, float, float, int]],
    ) -> np.ndarray:
        return np.vstack(
            [
                _eval_face_quad_nodes_fast(cluster.faces[fi], ua, ub, va, vb, qo)[0]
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
                mat[row_sl, col_sl] = eval_face_quad_block_hardened(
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
                mat[idx_pts, col_sl] = eval_face_quad_block_hardened(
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

    # --- Branch 1: Edge cluster with per-face matched seam cuts & full recon ---
    if cluster.kind == "edge":
        r_seams = tuple(0.5 * float(fc[1]) for fc in face_cuts)
        r_seam_min = min(r_seams)
        n_edge_deep = max(2, n_sub - round(-math.log2(max(r_seam_min, 1e-6))))
        h0_e = 2.0 ** (-n_edge_deep)
        q_c0 = _cluster_shell_quads_matched(
            "edge", n_faces, 0.0, h0_e, "core", face_cuts, p_shell, p_core, r_seams
        )
        q_b0 = _cluster_shell_quads_matched(
            "edge",
            n_faces,
            h0_e,
            2.0 * h0_e,
            "shell",
            face_cuts,
            p_shell,
            p_core,
            r_seams,
        )
        q_cb0 = q_c0 + q_b0
        m_base = np.eye(n_per, dtype=dtype) - 2.0 * _group_mat(
            q_cb0, q_cb0, pde, param, same_group=True
        )
        r_base = np.linalg.inv(m_base)
        r_cur = r_base.copy()
        rad = h0_e
        recon_steps: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        for _ in range(n_edge_deep - 1):
            q_c = _cluster_shell_quads_matched(
                "edge",
                n_faces,
                0.0,
                rad,
                "core",
                face_cuts,
                p_shell,
                p_core,
                r_seams,
            )
            q_b = _cluster_shell_quads_matched(
                "edge",
                n_faces,
                rad,
                2.0 * rad,
                "shell",
                face_cuts,
                p_shell,
                p_core,
                r_seams,
            )
            q_o = _cluster_shell_quads_matched(
                "edge",
                n_faces,
                2.0 * rad,
                4.0 * rad,
                "shell",
                face_cuts,
                p_shell,
                p_core,
                r_seams,
            )
            q_cb = q_c + q_b
            a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
            b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
            d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                q_o, q_o, pde, param, same_group=True
            )
            r_cur, x2 = schur_rcip_step(r_cur, a_k, b_k, d_k, p_step, pw_step)
            recon_steps.append((x2, a_k, 2.0 * rad, 4.0 * rad))
            rad *= 2.0

        # Final seam step: compress [0, 0.5*r_seam_f] U [0.5*r_seam_f, r_seam_f]
        # onto [0, r_seam_f] and couple with outer seam cuts matching vertices
        r_seam_c = pw_step @ r_cur @ p_step
        q_inner_s = [(f, 0.0, r_seams[f], 0.0, 1.0, p_core) for f in range(n_faces)]
        q_outer_s: list[tuple[int, float, float, float, float, int]] = []
        for f, fc in enumerate(face_cuts):
            seam_cuts_f = [0.5 * float(c) for c in fc] + [1.0]
            for ca, cb in pairwise(seam_cuts_f[1:]):
                q_outer_s.append((f, ca, cb, 0.0, 1.0, p_shell))
        outer_quads = q_inner_s + q_outer_s
        n_o_tot = sum(q[5] * q[5] for q in q_outer_s)
        a_ext = -2.0 * _group_mat(q_inner_s, q_outer_s, pde, param, same_group=False)
        b_ext = -2.0 * _group_mat(q_outer_s, q_inner_s, pde, param, same_group=False)
        d_ext = np.eye(n_o_tot, dtype=dtype) - 2.0 * _group_mat(
            q_outer_s, q_outer_s, pde, param, same_group=True
        )
        ra_e = r_seam_c @ a_ext
        lu_se = lu_factor(d_ext - b_ext @ ra_e)
        x2_e = lu_solve(
            lu_se, np.hstack([-(b_ext @ r_seam_c), np.eye(n_o_tot, dtype=dtype)])
        )
        x2_1e = x2_e[:, :n_c]
        x2_2e = x2_e[:, n_c:]
        r_ext = np.block([[r_seam_c - ra_e @ x2_1e, -ra_e @ x2_2e], [x2_1e, x2_2e]])
        return _HardenedClusterCompression(
            kind="edge",
            r_loc=r_ext,
            m_base=m_base,
            r_base=r_base,
            p_step=p_step,
            p_shell=p_shell,
            p_core=p_core,
            n_c=n_c,
            n_s=n_o_tot,
            n_per=n_c + n_o_tot,
            n_fine_cluster=n_c + n_edge_deep * n_s + n_o_tot,
            n_doubled=0,
            outer_quads=outer_quads,
            face_cuts=face_cuts,
            face_r_scales=r_seams,
            recon_steps=recon_steps,
            q_pows=[],
            a_lap=None,
            n_deep=0,
            n_outer=n_edge_deep - 1,
            h0_base=h0_e,
            edge_outer_quads_only=q_outer_s,
            edge_a_ext=a_ext,
            edge_x2_ext=x2_e,
            work_record={
                "n_c": n_c,
                "n_s": n_s,
                "n_schur_steps": n_edge_deep - 1,
                "n_redheffer_stars": 0,
                "used_redheffer": 0,
                "n_seam_outer": n_o_tot,
            },
        )

    # --- Branch 2: Vertex cluster (scale-invariant with doubling or general) ---
    is_scale_inv = cluster.scale_invariant
    if is_scale_inv:
        phys_lengths = [
            max(
                float(np.linalg.norm(f.flat_geom[1])),
                float(np.linalg.norm(f.flat_geom[2])),
            )
            for f in cluster.faces
            if f.flat_geom is not None
        ]
        phys_l = max(phys_lengths) if phys_lengths else 0.5
        if pde == "laplace":
            n_outer = 0
        else:
            r_split = 1e-6 / max(param * max(phys_l, 1e-12), 1e-12)
            n_outer = max(2, min(n_sub - 1, math.ceil(-math.log2(r_split))))
    else:
        n_outer = n_sub - 1
    n_deep = (n_sub - 1) - n_outer

    h0 = 2.0 ** (-n_sub)
    recon_steps = []
    q_pows: list[RedhefferScattering] = []
    a_lap_t: np.ndarray | None = None
    n_doubled = 0
    n_stars = 0
    used_red = 0
    n_schur_steps = 0

    if is_scale_inv:
        q_c0 = _cluster_shell_quads_matched(
            "vertex", n_faces, 0.0, 0.25, "core", face_cuts, p_shell, p_core
        )
        q_b0 = _cluster_shell_quads_matched(
            "vertex", n_faces, 0.25, 0.5, "shell", face_cuts, p_shell, p_core
        )
        q_o0 = _cluster_shell_quads_matched(
            "vertex", n_faces, 0.5, 1.0, "shell", face_cuts, p_shell, p_core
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
            q_cb_h0 = _cluster_shell_quads_matched(
                "vertex", n_faces, 0.0, h0, "core", face_cuts, p_shell, p_core
            ) + _cluster_shell_quads_matched(
                "vertex", n_faces, h0, 2.0 * h0, "shell", face_cuts, p_shell, p_core
            )
            m_base = m_base - 2.0 * _group_mat(
                q_cb_h0, q_cb_h0, pde, param, same_group=True, diff_only=True
            )
        r_base = np.linalg.inv(m_base)

        if n_deep > 0 and use_doubling and n_deep >= 4:
            q_step = build_rcip_redheffer_step(
                a_lap_t, b_lap_t, d_lap_t, p_step, pw_step
            )
            used_red = 1
            max_b = math.floor(math.log2(n_deep)) + 1
            q_pows.append(q_step)
            for _ in range(max_b - 1):
                q_pows.append(redheffer_star(q_pows[-1], q_pows[-1]))
                n_stars += 1
            q_acc: RedhefferScattering | None = None
            kk = n_deep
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
            r_cur = redheffer_apply(q_acc, r_base)
            n_doubled = n_deep
            rad = h0 * (2.0**n_deep)
        else:
            r_cur = r_base.copy()
            rad = h0
            for _ in range(n_deep):
                r_cur, x2 = schur_rcip_step(
                    r_cur, a_lap_t, b_lap_t, d_lap_t, p_step, pw_step
                )
                n_schur_steps += 1
                recon_steps.append((x2, a_lap_t, 2.0 * rad, 4.0 * rad))
                rad *= 2.0

        for _ in range(n_outer):
            q_c = _cluster_shell_quads_matched(
                "vertex", n_faces, 0.0, rad, "core", face_cuts, p_shell, p_core
            )
            q_b = _cluster_shell_quads_matched(
                "vertex",
                n_faces,
                rad,
                2.0 * rad,
                "shell",
                face_cuts,
                p_shell,
                p_core,
            )
            q_o = _cluster_shell_quads_matched(
                "vertex",
                n_faces,
                2.0 * rad,
                4.0 * rad,
                "shell",
                face_cuts,
                p_shell,
                p_core,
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
            r_cur, x2 = schur_rcip_step(r_cur, a_k, b_k, d_k, p_step, pw_step)
            n_schur_steps += 1
            recon_steps.append((x2, a_k, 2.0 * rad, 4.0 * rad))
            rad *= 2.0
    else:
        q_c0 = _cluster_shell_quads_matched(
            "vertex", n_faces, 0.0, h0, "core", face_cuts, p_shell, p_core
        )
        q_b0 = _cluster_shell_quads_matched(
            "vertex", n_faces, h0, 2.0 * h0, "shell", face_cuts, p_shell, p_core
        )
        q_cb0 = q_c0 + q_b0
        m_base = np.eye(n_per, dtype=dtype) - 2.0 * _group_mat(
            q_cb0, q_cb0, pde, param, same_group=True
        )
        r_base = np.linalg.inv(m_base)
        r_cur = r_base.copy()
        rad = h0
        for _ in range(n_sub - 1):
            q_c = _cluster_shell_quads_matched(
                "vertex", n_faces, 0.0, rad, "core", face_cuts, p_shell, p_core
            )
            q_b = _cluster_shell_quads_matched(
                "vertex",
                n_faces,
                rad,
                2.0 * rad,
                "shell",
                face_cuts,
                p_shell,
                p_core,
            )
            q_o = _cluster_shell_quads_matched(
                "vertex",
                n_faces,
                2.0 * rad,
                4.0 * rad,
                "shell",
                face_cuts,
                p_shell,
                p_core,
            )
            q_cb = q_c + q_b
            a_k = -2.0 * _group_mat(q_cb, q_o, pde, param, same_group=False)
            b_k = -2.0 * _group_mat(q_o, q_cb, pde, param, same_group=False)
            d_k = np.eye(n_s, dtype=dtype) - 2.0 * _group_mat(
                q_o, q_o, pde, param, same_group=True
            )
            r_cur, x2 = schur_rcip_step(r_cur, a_k, b_k, d_k, p_step, pw_step)
            n_schur_steps += 1
            recon_steps.append((x2, a_k, 2.0 * rad, 4.0 * rad))
            rad *= 2.0

    outer_quads = _cluster_shell_quads_matched(
        "vertex", n_faces, 0.0, 0.5, "core", face_cuts, p_shell, p_core
    ) + _cluster_shell_quads_matched(
        "vertex", n_faces, 0.5, 1.0, "shell", face_cuts, p_shell, p_core
    )
    return _HardenedClusterCompression(
        kind="vertex",
        r_loc=r_cur,
        m_base=m_base,
        r_base=r_base,
        p_step=p_step,
        p_shell=p_shell,
        p_core=p_core,
        n_c=n_c,
        n_s=n_s,
        n_per=n_per,
        n_fine_cluster=n_c + n_sub * n_s,
        n_doubled=n_doubled,
        outer_quads=outer_quads,
        face_cuts=face_cuts,
        face_r_scales=None,
        recon_steps=recon_steps,
        q_pows=q_pows,
        a_lap=a_lap_t,
        n_deep=n_deep if n_doubled > 0 else 0,
        n_outer=n_outer if n_doubled > 0 else (n_sub - 1),
        h0_base=h0,
        edge_outer_quads_only=[],
        edge_a_ext=None,
        edge_x2_ext=None,
        work_record={
            "n_c": n_c,
            "n_s": n_s,
            "n_schur_steps": n_schur_steps,
            "n_redheffer_stars": n_stars,
            "used_redheffer": used_red,
            "n_seam_outer": 0,
        },
    )


def _reconstruct_cluster_fine_shells(
    cl: VertexCluster3D,
    comp: _HardenedClusterCompression,
    tilde_cluster: np.ndarray,
    r_level_cache: dict[int, np.ndarray] | None = None,
) -> list[tuple[list[tuple[int, float, float, float, float, int]], np.ndarray]]:
    """Reconstruct exact fine-shell densities on a vertex or edge cluster.

    Supports both 1D ``(n_per,)`` and batched 2D ``(n_per, n_src)`` inputs and
    caches Redheffer level matrices across congruent clusters.

    Returns a list of ``(shell_quads, sigma_shell)`` covering the entire
    cluster down to the finest dyadic core ``h0``.
    """
    n_f = len(cl.faces)
    if comp.kind == "smooth":
        return [(comp.outer_quads, comp.r_loc @ tilde_cluster)]

    shells: list[
        tuple[list[tuple[int, float, float, float, float, int]], np.ndarray]
    ] = []
    t_cur = tilde_cluster.copy()

    if comp.kind == "edge":
        # First unpack the outer seam coupling onto [0, r_seam_f] and outer strips
        assert comp.edge_x2_ext is not None and comp.edge_a_ext is not None
        sig_outer_strips = comp.edge_x2_ext @ t_cur
        shells.append((comp.edge_outer_quads_only, sig_outer_strips))
        t_inner_coarse = t_cur[: comp.n_c] - comp.edge_a_ext @ sig_outer_strips
        t_cur = comp.p_step @ t_inner_coarse
        for x2, a_k, r_in, r_out in reversed(comp.recon_steps):
            sig_o = x2 @ t_cur
            shells.append(
                (
                    _cluster_shell_quads_matched(
                        "edge",
                        n_f,
                        r_in,
                        r_out,
                        "shell",
                        comp.face_cuts,
                        comp.p_shell,
                        comp.p_core,
                        comp.face_r_scales,
                    ),
                    sig_o,
                )
            )
            t_cur = comp.p_step @ t_cur[: comp.n_c] - a_k @ sig_o
        sig_base = comp.r_base @ t_cur
        h0 = comp.h0_base
        shells.append(
            (
                _cluster_shell_quads_matched(
                    "edge",
                    n_f,
                    h0,
                    2.0 * h0,
                    "shell",
                    comp.face_cuts,
                    comp.p_shell,
                    comp.p_core,
                    comp.face_r_scales,
                ),
                sig_base[comp.n_c :],
            )
        )
        shells.append(
            (
                _cluster_shell_quads_matched(
                    "edge",
                    n_f,
                    0.0,
                    h0,
                    "core",
                    comp.face_cuts,
                    comp.p_shell,
                    comp.p_core,
                    comp.face_r_scales,
                ),
                sig_base[: comp.n_c],
            )
        )
        return shells

    # Vertex cluster downward reconstruction
    for x2, a_k, r_in, r_out in reversed(comp.recon_steps):
        sig_o = x2 @ t_cur
        shells.append(
            (
                _cluster_shell_quads_matched(
                    "vertex",
                    n_f,
                    r_in,
                    r_out,
                    "shell",
                    comp.face_cuts,
                    comp.p_shell,
                    comp.p_core,
                ),
                sig_o,
            )
        )
        t_cur = comp.p_step @ t_cur[: comp.n_c] - a_k @ sig_o

    if comp.n_deep > 0:
        assert comp.a_lap is not None
        lvl_cache = {} if r_level_cache is None else r_level_cache

        def _get_r_v(m_lvl: int) -> np.ndarray:
            if m_lvl == 0:
                return comp.r_base
            cached = lvl_cache.get(m_lvl)
            if cached is not None:
                return cached
            q_acc: RedhefferScattering | None = None
            kk = m_lvl
            bb = 0
            while kk > 0:
                if kk & 1:
                    q_acc = (
                        comp.q_pows[bb]
                        if q_acc is None
                        else redheffer_star(q_acc, comp.q_pows[bb])
                    )
                kk >>= 1
                bb += 1
            assert q_acc is not None
            r_mat = redheffer_apply(q_acc, comp.r_base)
            lvl_cache[m_lvl] = r_mat
            return r_mat

        rad = 0.25 * (2.0 ** (-comp.n_outer))
        for step_i in range(comp.n_deep):
            m_rem = comp.n_deep - step_i
            r_use = _get_r_v(m_rem)
            sig_o = (r_use @ t_cur)[comp.n_c :]
            shells.append(
                (
                    _cluster_shell_quads_matched(
                        "vertex",
                        n_f,
                        2.0 * rad,
                        4.0 * rad,
                        "shell",
                        comp.face_cuts,
                        comp.p_shell,
                        comp.p_core,
                    ),
                    sig_o,
                )
            )
            t_cur = comp.p_step @ t_cur[: comp.n_c] - comp.a_lap @ sig_o
            rad *= 0.5
        sig_base = comp.r_base @ t_cur
        shells.append(
            (
                _cluster_shell_quads_matched(
                    "vertex",
                    n_f,
                    2.0 * rad,
                    4.0 * rad,
                    "shell",
                    comp.face_cuts,
                    comp.p_shell,
                    comp.p_core,
                ),
                sig_base[comp.n_c :],
            )
        )
        shells.append(
            (
                _cluster_shell_quads_matched(
                    "vertex",
                    n_f,
                    0.0,
                    2.0 * rad,
                    "core",
                    comp.face_cuts,
                    comp.p_shell,
                    comp.p_core,
                ),
                sig_base[: comp.n_c],
            )
        )
    else:
        h0 = comp.h0_base
        sig_base = np.linalg.solve(comp.m_base, t_cur)
        shells.append(
            (
                _cluster_shell_quads_matched(
                    "vertex",
                    n_f,
                    h0,
                    2.0 * h0,
                    "shell",
                    comp.face_cuts,
                    comp.p_shell,
                    comp.p_core,
                ),
                sig_base[comp.n_c :],
            )
        )
        shells.append(
            (
                _cluster_shell_quads_matched(
                    "vertex",
                    n_f,
                    0.0,
                    h0,
                    "core",
                    comp.face_cuts,
                    comp.p_shell,
                    comp.p_core,
                ),
                sig_base[: comp.n_c],
            )
        )
    return shells
