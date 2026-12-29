# SPDX-License-Identifier: MIT
"""Two-stage downward fine-shell unwinding and close target evaluation."""

from __future__ import annotations

from collections.abc import Sequence
from itertools import pairwise
from typing import Any

import numpy as np

from volumential.fmm.recursive_3d_rcip import (
    RecursiveVertexDomain3D,
    VertexCluster3D,
    VertexFace3D,
)
from volumential.fmm.vertex_rcip_hardening.geometry import _make_flat_bilinear_face
from volumential.fmm.vertex_rcip_hardening.quadrature import (
    _quad_n_dof,
    eval_face_quad_block_hardened,
)
from volumential.fmm.vertex_rcip_hardening.two_stage_ops import (
    _eval_2d_wedge_strip_early_stop,
    _eval_redheffer_r,
)


def _resolve_face(
    cl_ref: VertexCluster3D, f_ref: int | VertexFace3D
) -> VertexFace3D:
    """Resolve a cluster face index or direct ``VertexFace3D`` instance."""
    return cl_ref.faces[f_ref] if isinstance(f_ref, int) else f_ref


def _eval_core_at(
    u_num: np.ndarray,
    all_targets: np.ndarray,
    cl_ref: VertexCluster3D,
    comp_ref: dict[str, Any],
    is_k: bool,
    t_idx: np.ndarray,
    r_c: float,
    sig_c_mat: np.ndarray,
    *,
    pc: int,
    pde: str,
    param: float,
    high_acc: bool,
) -> None:
    """Accumulate potential from a vertex cluster's inner core at ``t_idx``."""
    pc2 = pc * pc
    pts_sub = all_targets[t_idx]
    off_c = 0
    if is_k:
        for fc_obj in comp_ref["core_fn"](r_c):
            blk = eval_face_quad_block_hardened(
                pts_sub,
                fc_obj,
                0.0,
                1.0,
                0.0,
                1.0,
                pc,
                pde,
                param,
                high_accuracy_close=high_acc,
            )
            u_num[:, t_idx] += (
                blk @ sig_c_mat[off_c : off_c + pc2, :]
            ).T
            off_c += pc2
    else:
        for fs_i, ua, ub, va, vb, qo in comp_ref["core_fn"](r_c):
            nq = _quad_n_dof(qo)
            blk = eval_face_quad_block_hardened(
                pts_sub,
                cl_ref.faces[fs_i],
                ua,
                ub,
                va,
                vb,
                qo,
                pde,
                param,
                high_accuracy_close=high_acc,
            )
            u_num[:, t_idx] += (blk @ sig_c_mat[off_c : off_c + nq, :]).T
            off_c += nq


def _retire_far_from_core(
    u_num: np.ndarray,
    all_targets: np.ndarray,
    cl_ref: VertexCluster3D,
    comp_ref: dict[str, Any],
    is_k: bool,
    cur_rem: np.ndarray,
    r_c: float,
    sig_c_mat: np.ndarray,
    *,
    pc: int,
    pde: str,
    param: float,
    c_u4: np.ndarray,
    c_v4: np.ndarray,
) -> np.ndarray:
    """Evaluate and retire targets far enough from the current inner core."""
    if is_k:
        c_pts_list = [
            fc_obj.eval_fn(c_u4, c_v4)[0]
            for fc_obj in comp_ref["core_fn"](r_c)
        ]
    else:
        c_pts_list = [
            cl_ref.faces[fs_i].eval_fn(
                np.array([ua, ub, ua, ub]), np.array([va, va, vb, vb])
            )[0]
            for fs_i, ua, ub, va, vb, _ in comp_ref["core_fn"](r_c)
        ]
    all_c = np.vstack(c_pts_list)
    clo, chi = np.min(all_c, axis=0), np.max(all_c, axis=0)
    cdiam = max(float(np.linalg.norm(chi - clo)), 1e-15)
    pts_r = all_targets[cur_rem]
    d_c = np.linalg.norm(
        np.maximum(
            np.maximum(clo[None, :] - pts_r, pts_r - chi[None, :]),
            0.0,
        ),
        axis=-1,
    )
    done = d_c >= 1.5 * cdiam
    if np.any(done):
        _eval_core_at(
            u_num,
            all_targets,
            cl_ref,
            comp_ref,
            is_k,
            cur_rem[done],
            r_c,
            sig_c_mat,
            pc=pc,
            pde=pde,
            param=param,
            high_acc=False,
        )
        return cur_rem[~done]
    return cur_rem


def _eval_shell_on(
    u_num: np.ndarray,
    all_targets: np.ndarray,
    cl_ref: VertexCluster3D,
    comp_ref: dict[str, Any],
    is_k: bool,
    cur_rem: np.ndarray,
    r_in_s: float,
    r_out_s: float,
    sig_o: np.ndarray,
    *,
    p: int,
    pe: int,
    pde: str,
    param: float,
    c_u4: np.ndarray,
    c_v4: np.ndarray,
) -> None:
    """Evaluate one dyadic L-shell with 2D-wedge edge unwinding for close targets."""
    ebs_eval = 4 * pe * p
    pts_r = all_targets[cur_rem]
    if is_k:
        n_ec_k = len(comp_ref["edge_pairs"])
        q_sh_k = comp_ref["shell_fn"](r_in_s, r_out_s)
        off_s = n_ec_k * ebs_eval
        for _, f_o, ua, ub, va, vb, qo in q_sh_k[n_ec_k * 4 :]:
            nq = _quad_n_dof(qo)
            blk = eval_face_quad_block_hardened(
                pts_r,
                f_o,
                ua,
                ub,
                va,
                vb,
                qo,
                pde,
                param,
                high_accuracy_close=True,
            )
            u_num[:, cur_rem] += (blk @ sig_o[off_s : off_s + nq, :]).T
            off_s += nq
        for ei, (_ek, fa, wa_i, fb, wb_i, _dih, h_in_u) in enumerate(
            comp_ref["edge_pairs"]
        ):
            sig_e = sig_o[ei * ebs_eval : (ei + 1) * ebs_eval, :]
            q_ec = q_sh_k[ei * 4 : (ei + 1) * 4]
            e_pts = np.vstack(
                [
                    f_o.eval_fn(c_u4, c_v4)[0]
                    for _, f_o, _, _, _, _, _ in q_ec
                ]
            )
            elo, ehi = np.min(e_pts, axis=0), np.max(e_pts, axis=0)
            ediam = max(float(np.linalg.norm(ehi - elo)), 1e-15)
            de = np.linalg.norm(
                np.maximum(
                    np.maximum(
                        elo[None, :] - pts_r, pts_r - ehi[None, :]
                    ),
                    0.0,
                ),
                axis=-1,
            )
            e_cl = de < 1.2 * ediam
            if np.any(~e_cl):
                eg = cur_rem[~e_cl]
                oq = 0
                for _, f_o, ua, ub, v0, v1, qo in q_ec:
                    nq = _quad_n_dof(qo)
                    blk = eval_face_quad_block_hardened(
                        all_targets[eg],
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
                    u_num[:, eg] += (blk @ sig_e[oq : oq + nq, :]).T
                    oq += nq
            if np.any(e_cl):
                eg = cur_rem[e_cl]
                h_in = h_in_u * r_in_s
                fda = comp_ref["fdatas"][fa]
                fdb = comp_ref["fdatas"][fb]
                va_pt, ta_v, ma_v = (
                    fda["v_pt"],
                    fda[f"t{wa_i}"],
                    fda[f"m{wa_i}"],
                )
                vb_pt, tb_v, mb_v = (
                    fdb["v_pt"],
                    fdb[f"t{wb_i}"],
                    fdb[f"m{wb_i}"],
                )
                fa_rect = _make_flat_bilinear_face(
                    va_pt + r_in_s * fda["r_v"] * ta_v,
                    va_pt + r_in_s * fda["r_v"] * ta_v + h_in * ma_v,
                    va_pt + r_out_s * fda["r_v"] * ta_v,
                    va_pt + r_out_s * fda["r_v"] * ta_v + h_in * ma_v,
                    fda["n_out"],
                    fda["pid"],
                )
                fb_rect = _make_flat_bilinear_face(
                    vb_pt + r_in_s * fdb["r_v"] * tb_v,
                    vb_pt + r_in_s * fdb["r_v"] * tb_v + h_in * mb_v,
                    vb_pt + r_out_s * fdb["r_v"] * tb_v,
                    vb_pt + r_out_s * fdb["r_v"] * tb_v + h_in * mb_v,
                    fdb["n_out"],
                    fdb["pid"],
                )
                u_num[:, eg] += _eval_2d_wedge_strip_early_stop(
                    all_targets[eg],
                    comp_ref["wblks"][ei],
                    comp_ref["rinvs"][ei],
                    sig_e,
                    fa_rect,
                    "u0",
                    fb_rect,
                    "u0",
                    1.0,
                    1.0,
                    0.0,
                    1.0,
                    p,
                    pde,
                    param,
                    p_edge=pe,
                )
    else:
        n_ec_p = len(comp_ref["edge_specs"])
        q_sh_p = comp_ref["shell_fn"](r_in_s, r_out_s)
        off_s = n_ec_p * ebs_eval
        for fs_i, ua, ub, va, vb, qo in q_sh_p[n_ec_p * 4 :]:
            nq = _quad_n_dof(qo)
            blk = eval_face_quad_block_hardened(
                pts_r,
                cl_ref.faces[fs_i],
                ua,
                ub,
                va,
                vb,
                qo,
                pde,
                param,
                high_accuracy_close=True,
            )
            u_num[:, cur_rem] += (blk @ sig_o[off_s : off_s + nq, :]).T
            off_s += nq
        for ei, (fa, sa, fb, sb, ca, cb) in enumerate(
            comp_ref["edge_specs"]
        ):
            sig_e = sig_o[ei * ebs_eval : (ei + 1) * ebs_eval, :]
            q_ec_idx = q_sh_p[ei * 4 : (ei + 1) * 4]
            e_pts = np.vstack(
                [
                    cl_ref.faces[fi_q].eval_fn(
                        np.array([ua, ub, ua, ub]),
                        np.array([v0, v0, v1, v1]),
                    )[0]
                    for fi_q, ua, ub, v0, v1, _ in q_ec_idx
                ]
            )
            elo, ehi = np.min(e_pts, axis=0), np.max(e_pts, axis=0)
            ediam = max(float(np.linalg.norm(ehi - elo)), 1e-15)
            de = np.linalg.norm(
                np.maximum(
                    np.maximum(
                        elo[None, :] - pts_r, pts_r - ehi[None, :]
                    ),
                    0.0,
                ),
                axis=-1,
            )
            e_cl = de < 1.2 * ediam
            if np.any(~e_cl):
                eg = cur_rem[~e_cl]
                oq = 0
                for fi_q, ua, ub, v0, v1, qo in q_ec_idx:
                    nq = _quad_n_dof(qo)
                    blk = eval_face_quad_block_hardened(
                        all_targets[eg],
                        cl_ref.faces[fi_q],
                        ua,
                        ub,
                        v0,
                        v1,
                        qo,
                        pde,
                        param,
                        high_accuracy_close=True,
                    )
                    u_num[:, eg] += (blk @ sig_e[oq : oq + nq, :]).T
                    oq += nq
            if np.any(e_cl):
                eg = cur_rem[e_cl]
                u_num[:, eg] += _eval_2d_wedge_strip_early_stop(
                    all_targets[eg],
                    comp_ref["wblks"][ei],
                    comp_ref["rinvs"][ei],
                    sig_e,
                    cl_ref.faces[fa],
                    sa,
                    cl_ref.faces[fb],
                    sb,
                    ca * r_in_s,
                    cb * r_in_s,
                    r_in_s,
                    r_out_s,
                    p,
                    pde,
                    param,
                    p_edge=pe,
                )


def _eval_edge_2d_fine(
    u_num: np.ndarray,
    all_targets: np.ndarray,
    cl: VertexCluster3D,
    comp: dict[str, Any],
    fine_idx: np.ndarray,
    sig_outer_mat: np.ndarray,
    *,
    p: int,
    pe: int,
    pde: str,
    param: float,
) -> None:
    """Evaluate a 2D-wedge edge cluster for targets near its bounding box."""
    pts_f = all_targets[fine_idx]
    comp_set: set[int] = set()
    for q_off in comp["seg_comp_offs"]:
        comp_set.update(range(q_off, q_off + 4))
    off_s = 0
    for qi, (f_ref, ua, ub, va, vb, qo) in enumerate(comp["outer_quads"]):
        nq = _quad_n_dof(qo)
        if qi not in comp_set:
            f_obj = _resolve_face(cl, f_ref)
            blk = eval_face_quad_block_hardened(
                pts_f,
                f_obj,
                ua,
                ub,
                va,
                vb,
                qo,
                pde,
                param,
                high_accuracy_close=True,
            )
            u_num[:, fine_idx] += (
                blk @ sig_outer_mat[off_s : off_s + nq, :]
            ).T
        off_s += nq

    fa_e, fb_e = cl.faces[0], cl.faces[1]
    p_al_c = int(comp.get("p_along", p))
    nq_ec = pe * p_al_c
    for seg_i, (va_s, vb_s) in enumerate(pairwise(comp["v_edges"])):
        q_off = comp["seg_comp_offs"][seg_i]
        dof_off = comp["seg_comp_dof_offs"][seg_i]
        sig_e = sig_outer_mat[dof_off : dof_off + 4 * nq_ec, :]
        q_ec = comp["outer_quads"][q_off : q_off + 4]
        e_pts = np.vstack(
            [
                _resolve_face(cl, f_ref).eval_fn(
                    np.array([ua, ub, ua, ub]),
                    np.array([v0, v0, v1, v1]),
                )[0]
                for f_ref, ua, ub, v0, v1, _ in q_ec
            ]
        )
        elo, ehi = np.min(e_pts, axis=0), np.max(e_pts, axis=0)
        ediam = max(float(np.linalg.norm(ehi - elo)), 1e-15)
        de = np.linalg.norm(
            np.maximum(
                np.maximum(elo[None, :] - pts_f, pts_f - ehi[None, :]), 0.0
            ),
            axis=-1,
        )
        e_cl = de < 1.2 * ediam
        if np.any(~e_cl):
            eg = fine_idx[~e_cl]
            oq = 0
            for f_ref, ua, ub, v0, v1, qo in q_ec:
                nq = _quad_n_dof(qo)
                blk = eval_face_quad_block_hardened(
                    all_targets[eg],
                    _resolve_face(cl, f_ref),
                    ua,
                    ub,
                    v0,
                    v1,
                    qo,
                    pde,
                    param,
                    high_accuracy_close=True,
                )
                u_num[:, eg] += (blk @ sig_e[oq : oq + nq, :]).T
                oq += nq
        if np.any(e_cl):
            eg = fine_idx[e_cl]
            u_num[:, eg] += _eval_2d_wedge_strip_early_stop(
                all_targets[eg],
                comp["wblk"],
                comp["r_cb_inv"],
                sig_e,
                fa_e,
                "u0",
                fb_e,
                "u0",
                float(comp["c0"]),
                float(comp["c1"]),
                float(va_s),
                float(vb_s),
                p_al_c,
                pde,
                param,
                p_edge=pe,
            )


def _eval_vertex_downward_fine(
    u_num: np.ndarray,
    all_targets: np.ndarray,
    cl: VertexCluster3D,
    comp: dict[str, Any],
    sl_c: slice,
    fine_idx: np.ndarray,
    tildes: Sequence[np.ndarray],
    tilde_corrs: Sequence[np.ndarray],
    unforced_v: list[tuple[np.ndarray, np.ndarray]] | None,
    g_base_v: np.ndarray | None,
    r_level_caches: dict[int, dict[int, np.ndarray]],
    *,
    n_src: int,
    p: int,
    pe: int,
    pc: int,
    pde: str,
    param: float,
    c_u4: np.ndarray,
    c_v4: np.ndarray,
) -> None:
    """Unwind a vertex cluster downward with adaptive per-target early stop."""
    n_c_v = int(comp["n_c"])
    rem_idx = fine_idx.copy()
    is_kite_v = comp["kind"] == "kite_vertex"
    rhs_lvls_v = comp.get("rhs_schur_levels", [])
    l_rhs_v = len(rhs_lvls_v) if unforced_v is not None else 0
    n_rec_v = len(comp["recon_steps"])

    if l_rhs_v > 0:
        assert unforced_v is not None and g_base_v is not None
        t_extra = np.column_stack([tilde_corrs[s][sl_c] for s in range(n_src)])
        for k_r in range(l_rhs_v):
            r_k, _r_in_a_k, _b_k, a_k, _s_lu_k, r_in_s, r_out_s = rhs_lvls_v[
                k_r
            ]
            sig_c_0, sig_o_0 = unforced_v[k_r]
            sig_extra = r_k @ t_extra
            sig_c_s = sig_c_0 + sig_extra[:n_c_v, :]
            sig_o_s = sig_o_0 + sig_extra[n_c_v:, :]
            _eval_shell_on(
                u_num,
                all_targets,
                cl,
                comp,
                is_kite_v,
                rem_idx,
                r_in_s,
                r_out_s,
                sig_o_s,
                p=p,
                pe=pe,
                pde=pde,
                param=param,
                c_u4=c_u4,
                c_v4=c_v4,
            )
            rem_idx = _retire_far_from_core(
                u_num,
                all_targets,
                cl,
                comp,
                is_kite_v,
                rem_idx,
                r_in_s,
                sig_c_s,
                pc=pc,
                pde=pde,
                param=param,
                c_u4=c_u4,
                c_v4=c_v4,
            )
            if len(rem_idx) == 0:
                break
            t_extra = comp["p_step"] @ t_extra[:n_c_v] - a_k @ sig_o_s
        if len(rem_idx) == 0:
            return
        t_cur = g_base_v + t_extra
    else:
        t_cur = np.column_stack([tildes[s][sl_c] for s in range(n_src)])

    if l_rhs_v < n_rec_v:
        for x1, x2, a_k, r_in_s, r_out_s in reversed(
            comp["recon_steps"][: n_rec_v - l_rhs_v]
        ):
            sig_c_s = x1 @ t_cur
            sig_o_s = x2 @ t_cur
            _eval_shell_on(
                u_num,
                all_targets,
                cl,
                comp,
                is_kite_v,
                rem_idx,
                r_in_s,
                r_out_s,
                sig_o_s,
                p=p,
                pe=pe,
                pde=pde,
                param=param,
                c_u4=c_u4,
                c_v4=c_v4,
            )
            rem_idx = _retire_far_from_core(
                u_num,
                all_targets,
                cl,
                comp,
                is_kite_v,
                rem_idx,
                r_in_s,
                sig_c_s,
                pc=pc,
                pde=pde,
                param=param,
                c_u4=c_u4,
                c_v4=c_v4,
            )
            if len(rem_idx) == 0:
                break
            t_cur = comp["p_step"] @ t_cur[:n_c_v] - a_k @ sig_o_s

    if len(rem_idx) == 0:
        return

    n_deep_v = int(comp["n_deep"])
    deep_done_v = max(0, l_rhs_v - n_rec_v)
    deep_rem_v = max(0, n_deep_v - deep_done_v)
    if n_deep_v > 0:
        lvl_cache = r_level_caches.setdefault(id(comp), {})

        def _get_r_v(m_lvl: int) -> np.ndarray:
            if m_lvl == 0:
                return comp["r_base"]
            cached = lvl_cache.get(m_lvl)
            if cached is not None:
                return cached
            rm = _eval_redheffer_r(m_lvl, comp["r_base"], comp["q_pows"])
            lvl_cache[m_lvl] = rm
            return rm

        rad_v = 0.25 * (2.0 ** (-max(n_rec_v, l_rhs_v)))
        for step_i in range(deep_rem_v):
            m_rem = deep_rem_v - step_i
            sig_full = _get_r_v(m_rem) @ t_cur
            sig_c_s = sig_full[:n_c_v, :]
            sig_o_s = sig_full[n_c_v:, :]
            _eval_shell_on(
                u_num,
                all_targets,
                cl,
                comp,
                is_kite_v,
                rem_idx,
                2.0 * rad_v,
                4.0 * rad_v,
                sig_o_s,
                p=p,
                pe=pe,
                pde=pde,
                param=param,
                c_u4=c_u4,
                c_v4=c_v4,
            )
            rem_idx = _retire_far_from_core(
                u_num,
                all_targets,
                cl,
                comp,
                is_kite_v,
                rem_idx,
                2.0 * rad_v,
                sig_c_s,
                pc=pc,
                pde=pde,
                param=param,
                c_u4=c_u4,
                c_v4=c_v4,
            )
            if len(rem_idx) == 0:
                break
            t_cur = comp["p_step"] @ t_cur[:n_c_v] - comp["a_lap"] @ sig_o_s
            rad_v *= 0.5
        if len(rem_idx) > 0:
            sig_base = comp["r_base"] @ t_cur
            _eval_shell_on(
                u_num,
                all_targets,
                cl,
                comp,
                is_kite_v,
                rem_idx,
                2.0 * rad_v,
                4.0 * rad_v,
                sig_base[n_c_v:, :],
                p=p,
                pe=pe,
                pde=pde,
                param=param,
                c_u4=c_u4,
                c_v4=c_v4,
            )
            _eval_core_at(
                u_num,
                all_targets,
                cl,
                comp,
                is_kite_v,
                rem_idx,
                2.0 * rad_v,
                sig_base[:n_c_v, :],
                pc=pc,
                pde=pde,
                param=param,
                high_acc=True,
            )
    else:
        sig_base = comp["r_base"] @ t_cur
        h0_v = float(comp["h0"])
        _eval_shell_on(
            u_num,
            all_targets,
            cl,
            comp,
            is_kite_v,
            rem_idx,
            h0_v,
            2.0 * h0_v,
            sig_base[n_c_v:, :],
            p=p,
            pe=pe,
            pde=pde,
            param=param,
            c_u4=c_u4,
            c_v4=c_v4,
        )
        _eval_core_at(
            u_num,
            all_targets,
            cl,
            comp,
            is_kite_v,
            rem_idx,
            h0_v,
            sig_base[:n_c_v, :],
            pc=pc,
            pde=pde,
            param=param,
            high_acc=True,
        )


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
    vertex_unforced_stacks: Sequence[
        list[tuple[np.ndarray, np.ndarray]] | None
    ],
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
    n_src = len(sig_outers)
    n_tot_targets = len(all_targets)
    u_num = np.zeros((n_src, n_tot_targets), dtype=dtype)
    r_level_caches: dict[int, dict[int, np.ndarray]] = {}
    c_u4 = np.array([0.0, 1.0, 0.0, 1.0])
    c_v4 = np.array([0.0, 0.0, 1.0, 1.0])

    for cid, (cl, comp) in enumerate(zip(domain.clusters, comps, strict=True)):
        sl_c = slice(offsets[cid], offsets[cid] + int(comp["n_per"]))
        sig_outer_mat = np.column_stack(
            [sig_outers[s][cid] for s in range(n_src)]
        )
        if comp["kind"] == "smooth":
            off_s = 0
            for f_ref, ua, ub, va, vb, qo in comp["outer_quads"]:
                f_obj = _resolve_face(cl, f_ref)
                nq = _quad_n_dof(qo)
                blk = eval_face_quad_block_hardened(
                    all_targets,
                    f_obj,
                    ua,
                    ub,
                    va,
                    vb,
                    qo,
                    pde,
                    param,
                    high_accuracy_close=True,
                )
                u_num += (blk @ sig_outer_mat[off_s : off_s + nq, :]).T
                off_s += nq
            continue

        d_box = np.linalg.norm(
            np.maximum(
                np.maximum(
                    cluster_bbox_lo[cid][None, :] - all_targets,
                    all_targets - cluster_bbox_hi[cid][None, :],
                ),
                0.0,
            ),
            axis=-1,
        )
        need_fine = d_box < 0.75 * cluster_diam[cid]
        far_mask = ~need_fine

        if np.any(far_mask):
            far_idx = np.where(far_mask)[0]
            off_s = 0
            for f_ref, ua, ub, va, vb, qo in comp["outer_quads"]:
                f_obj = _resolve_face(cl, f_ref)
                nq = _quad_n_dof(qo)
                blk = eval_face_quad_block_hardened(
                    all_targets[far_idx],
                    f_obj,
                    ua,
                    ub,
                    va,
                    vb,
                    qo,
                    pde,
                    param,
                    high_accuracy_close=True,
                )
                u_num[:, far_idx] += (
                    blk @ sig_outer_mat[off_s : off_s + nq, :]
                ).T
                off_s += nq

        if not np.any(need_fine):
            continue

        fine_idx = np.where(need_fine)[0]
        if comp["kind"] == "edge_2d":
            _eval_edge_2d_fine(
                u_num,
                all_targets,
                cl,
                comp,
                fine_idx,
                sig_outer_mat,
                p=p,
                pe=pe,
                pde=pde,
                param=param,
            )
            continue

        _eval_vertex_downward_fine(
            u_num,
            all_targets,
            cl,
            comp,
            sl_c,
            fine_idx,
            tildes,
            tilde_corrs,
            vertex_unforced_stacks[cid],
            vertex_g_bases[cid],
            r_level_caches,
            n_src=n_src,
            p=p,
            pe=pe,
            pc=pc,
            pde=pde,
            param=param,
            c_u4=c_u4,
            c_v4=c_v4,
        )

    return u_num
