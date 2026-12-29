# SPDX-License-Identifier: MIT
"""Two-stage 2D-wedge residual-corrected local cluster compression builders."""

from __future__ import annotations

import math
from collections.abc import Callable
from functools import partial
from itertools import pairwise
from typing import Any

import numpy as np

from volumential.fmm.recursive_3d_rcip import (
    RedhefferScattering,
    VertexCluster3D,
    VertexFace3D,
    WedgeRCIPBlock,
    build_rcip_redheffer_step,
    redheffer_apply,
    schur_rcip_step,
)
from volumential.fmm.vertex_rcip_hardening.cost import (
    compute_adaptive_vertex_depth,
)
from volumential.fmm.vertex_rcip_hardening.geometry import HardenedVertexDomain3D
from volumential.fmm.vertex_rcip_hardening.quadrature import (
    _bary_matrix_quiet,
    _gl_panel,
    _quad_n_dof,
    _quad_orders,
)
from volumential.fmm.vertex_rcip_hardening.two_stage_ops import (
    _build_kite_core_faces,
    _build_kite_core_step_ops,
    _build_kite_shell_quads,
    _build_param_core_quads,
    _build_param_shell_quads,
    _build_rhs_schur_levels,
    _detect_vertex_edges_signed,
    _edge_station_indices,
    _eval_face_obj_quads_mat,
    _get_2d_wedge_defect_cached,
    _redheffer_power_list,
)


_AcquireWedgeFn = Callable[
    [float, float, int],
    tuple[WedgeRCIPBlock, np.ndarray, np.ndarray, int],
]


def _bridge_unit(c_start: float) -> list[tuple[float, float]]:
    """Build dyadically graded smooth-bridge intervals from ``c_start`` to 1."""
    pts = [c_start]
    cur_u = c_start
    while cur_u < 1.0 - 1e-9:
        nxt_u = min(1.0, cur_u * 2.0)
        if 1.0 - nxt_u < 0.20 * nxt_u:
            nxt_u = 1.0
        pts.append(nxt_u)
        cur_u = nxt_u
    return list(pairwise(pts))


def _compress_two_stage_smooth_cluster(
    cl: VertexCluster3D,
    *,
    p: int,
    is_kite_domain: bool,
    dtype: Any,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Build an identity-compressed smooth cluster descriptor."""
    cl_pc = p + 2 if is_kite_domain else max(p + 3, 9)
    o_quads: list[tuple[int | VertexFace3D, float, float, float, float, int]] = [
        (fi, 0.0, 1.0, 0.0, 1.0, cl_pc) for fi in range(len(cl.faces))
    ]
    n_per_s = sum(q[5] * q[5] for q in o_quads)
    work_s = {
        "n_c": n_per_s,
        "n_s": 0,
        "n_schur_steps": 0,
        "n_redheffer_stars": 0,
        "used_redheffer": 0,
        "n_seam_outer": 0,
    }
    comp_s: dict[str, Any] = {
        "kind": "smooth",
        "r_loc": np.eye(n_per_s, dtype=dtype),
        "n_per": n_per_s,
        "n_fine": n_per_s,
        "n_doubled": 0,
        "outer_quads": o_quads,
        "work": work_s,
    }
    return comp_s, work_s


def _compress_two_stage_kite_edge(
    cl: VertexCluster3D,
    kspec: dict[str, Any],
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
    adaptive_depth: bool,
    acquire_wedge: _AcquireWedgeFn,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Compress a 90-degree rectangular orthogonal-kite edge cluster."""
    w0, w1 = float(kspec["w0"]), float(kspec["w1"])
    n0, n1 = kspec["n0"], kspec["n1"]
    m1 = kspec["m1"]
    ang = math.acos(float(np.clip(-np.dot(n0, n1), -1.0, 1.0)))
    dih = (2.0 * math.pi - ang) if float(np.dot(m1, n0)) > 0.0 else ang
    if adaptive_depth:
        _, n_edge_eff = compute_adaptive_vertex_depth(
            dih, n_sub, base_edge_depth
        )
    else:
        n_edge_eff = base_edge_depth
    w_in = c_edge * min(w0, w1)
    c0 = w_in / w0
    c1 = w_in / w1

    sm0 = _bridge_unit(c0)
    sm1 = _bridge_unit(c1)
    wblk, r_cb_inv, dm_e, n_new_w = acquire_wedge(dih, 1.0, n_edge_eff)
    p_al_e = min(pc, p + 3) if p >= 4 else p
    nq_ke = pe * p_al_e
    ord_ke_u0: int | tuple[int, int] = (
        (pe, p_al_e) if pe != p_al_e else pe
    )
    oq_e_idx: list[
        tuple[int, float, float, float, float, int | tuple[int, int]]
    ] = [
        (0, 0.0, 0.5 * c0, 0.0, 1.0, ord_ke_u0),
        (1, 0.0, 0.5 * c1, 0.0, 1.0, ord_ke_u0),
        (0, 0.5 * c0, c0, 0.0, 1.0, ord_ke_u0),
        (1, 0.5 * c1, c1, 0.0, 1.0, ord_ke_u0),
    ]
    oq_e_idx.extend((0, ua, ub, 0.0, 1.0, p_al_e) for ua, ub in sm0)
    oq_e_idx.extend((1, ua, ub, 0.0, 1.0, p_al_e) for ua, ub in sm1)
    oq_e = [
        (cl.faces[fi_e], ua, ub, va, vb, qo)
        for fi_e, ua, ub, va, vb, qo in oq_e_idx
    ]
    n_per_e = sum(_quad_n_dof(q[5]) for q in oq_e_idx)
    m_loc = np.eye(n_per_e, dtype=dtype) - 2.0 * _eval_face_obj_quads_mat(
        oq_e, oq_e, pde, param, same_group=True
    )
    idx_u0 = _edge_station_indices("u0", "u0", pe, p_al_e)
    for q in range(p_al_e):
        g_idx = idx_u0[q]
        m_loc[np.ix_(g_idx, g_idx)] += dm_e
    r_loc_e = np.linalg.inv(m_loc)
    n_fine_e = (
        2 * (n_edge_eff + 1) * nq_ke
        + (len(sm0) + len(sm1)) * p_al_e * p_al_e
    )
    work_e = {
        "n_c": 0,
        "n_s": n_per_e,
        "n_schur_steps": 0,
        "n_redheffer_stars": 0,
        "used_redheffer": 0,
        "n_seam_outer": 0,
        "n_2d_wedges": n_new_w,
        "n_2d_wedge_p": pe,
        "n_2d_wedge_steps": n_edge_eff - 1,
    }
    comp_e: dict[str, Any] = {
        "kind": "edge_2d",
        "r_loc": r_loc_e,
        "n_per": n_per_e,
        "n_fine": n_fine_e,
        "n_doubled": 0,
        "outer_quads": oq_e_idx,
        "wblk": wblk,
        "r_cb_inv": r_cb_inv,
        "c0": c0,
        "c1": c1,
        "p_along": p_al_e,
        "v_edges": np.array([0.0, 1.0], dtype=float),
        "seg_comp_offs": [0],
        "seg_comp_dof_offs": [0],
        "work": work_e,
    }
    return comp_e, work_e


def _compress_two_stage_kite_vertex(
    kspec: dict[str, Any],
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
    l_top_nonlaplace: int,
    adaptive_depth: bool,
    l_rhs_req: int,
    acquire_wedge: _AcquireWedgeFn,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Compress a scale-invariant orthogonal-kite 3D vertex cluster."""
    pc2 = pc * pc
    nq_e = pe * p
    fdatas: tuple[dict[str, Any], ...] = kspec["fdatas"]
    n_f = len(fdatas)
    e_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for fi, fd in enumerate(fdatas):
        e_map.setdefault(fd["e1"], []).append((fi, 1))
        e_map.setdefault(fd["e2"], []).append((fi, 2))
    edge_pairs_k: list[
        tuple[tuple[int, int], int, int, int, int, float, float]
    ] = []
    for ek, pair in sorted(e_map.items()):
        (fa, wa_i), (fb, wb_i) = pair
        na, nb = fdatas[fa]["n_out"], fdatas[fb]["n_out"]
        mb = fdatas[fb][f"m{wb_i}"]
        ang = math.acos(float(np.clip(-np.dot(na, nb), -1.0, 1.0)))
        dih = (2.0 * math.pi - ang) if float(np.dot(mb, na)) > 0.0 else ang
        h_in_u = c_edge * min(fdatas[fa]["h_k"], fdatas[fb]["h_k"])
        edge_pairs_k.append((ek, fa, wa_i, fb, wb_i, dih, h_in_u))

    min_dih = min(ep[5] for ep in edge_pairs_k)
    if adaptive_depth:
        n_sub_eff, n_edge_eff = compute_adaptive_vertex_depth(
            min_dih, n_sub, base_edge_depth
        )
    else:
        n_sub_eff, n_edge_eff = n_sub, base_edge_depth

    wblks_k: list[WedgeRCIPBlock] = []
    rinvs_k: list[np.ndarray] = []
    dms_k: list[np.ndarray] = []
    n_new_w_tot = 0
    for _ek, _fa, _wai, _fb, _wbi, dih, _h_in_u in edge_pairs_k:
        wb, rinv, dm, is_nw = acquire_wedge(dih, 1.0, n_edge_eff)
        wblks_k.append(wb)
        rinvs_k.append(rinv)
        dms_k.append(dm)
        n_new_w_tot += is_nw

    make_kite_core = partial(_build_kite_core_faces, fdatas=fdatas)
    make_kite_shell = partial(
        _build_kite_shell_quads,
        fdatas=fdatas,
        edge_pairs_k=edge_pairs_k,
        p=p,
        p_edge=pe,
        p_smooth=pc,
    )

    core_1 = make_kite_core(1.0)
    core_half = make_kite_core(0.5)
    sh_half_1 = make_kite_shell(0.5, 1.0)
    p_step, pw_step = _build_kite_core_step_ops(
        core_1, core_half, sh_half_1, pc
    )
    n_c = n_f * pc2
    n_s = sum(_quad_n_dof(q[6]) for q in sh_half_1)
    n_per_k = n_c + n_s
    q_o0 = [(q[1], q[2], q[3], q[4], q[5], q[6]) for q in sh_half_1]
    d_lap = (
        np.eye(n_s, dtype=float)
        - 2.0
        * _eval_face_obj_quads_mat(
            q_o0, q_o0, "laplace", 0.0, same_group=True
        )
    ).astype(dtype)
    ebs = 4 * nq_e
    idx_u0 = _edge_station_indices("u0", "u0", pe, p)
    for ei in range(len(edge_pairs_k)):
        for q in range(p):
            g_i = ei * ebs + idx_u0[q]
            d_lap[np.ix_(g_i, g_i)] += dms_k[ei]

    core_qtr = make_kite_core(0.25)
    sh_qtr_half = make_kite_shell(0.25, 0.5)
    q_cb0 = [(f, 0.0, 1.0, 0.0, 1.0, pc) for f in core_qtr] + [
        (q[1], q[2], q[3], q[4], q[5], q[6]) for q in sh_qtr_half
    ]
    m_base = (
        np.eye(n_per_k, dtype=float)
        - 2.0
        * _eval_face_obj_quads_mat(
            q_cb0, q_cb0, "laplace", 0.0, same_group=True
        )
    ).astype(dtype)
    for ei in range(len(edge_pairs_k)):
        for q in range(p):
            g_i = n_c + ei * ebs + idx_u0[q]
            m_base[np.ix_(g_i, g_i)] += dms_k[ei]

    h0_k = 2.0 ** (-n_sub_eff)
    n_outer_k = (
        0
        if pde == "laplace"
        else max(2, min(n_sub_eff - 1, l_top_nonlaplace))
    )
    n_deep_k = (n_sub_eff - 1) - n_outer_k
    if pde != "laplace" and n_deep_k == 0:
        q_cb_h0 = [
            (f, 0.0, 1.0, 0.0, 1.0, pc) for f in make_kite_core(h0_k)
        ] + [
            (q[1], q[2], q[3], q[4], q[5], q[6])
            for q in make_kite_shell(h0_k, 2.0 * h0_k)
        ]
        m_base = m_base - 2.0 * _eval_face_obj_quads_mat(
            q_cb_h0, q_cb_h0, pde, param, same_group=True, diff_only=True
        )
    r_base = np.linalg.inv(m_base)
    a_lap_k = (
        -2.0
        * _eval_face_obj_quads_mat(
            q_cb0, q_o0, "laplace", 0.0, same_group=False
        )
    ).astype(dtype)
    b_lap_k = (
        -2.0
        * _eval_face_obj_quads_mat(
            q_o0, q_cb0, "laplace", 0.0, same_group=False
        )
    ).astype(dtype)

    recon_steps_k: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, float, float]
    ] = []
    recon_full_k: list[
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
    q_pows_k: list[RedhefferScattering] = []
    n_stars_k = 0
    used_red_k = 0
    n_schur_k = 0
    n_doubled_k = 0

    if n_deep_k >= 4 and use_doubling:
        q_step_k = build_rcip_redheffer_step(
            a_lap_k, b_lap_k, d_lap, p_step, pw_step
        )
        q_pows_k, q_acc_k, n_stars_k = _redheffer_power_list(
            q_step_k, n_deep_k
        )
        r_cur = redheffer_apply(q_acc_k, r_base)
        used_red_k = 1
        n_doubled_k = n_deep_k
        rad = h0_k * (2.0**n_deep_k)
    else:
        r_cur = r_base.copy()
        rad = h0_k
        for _ in range(n_deep_k):
            r_prev = r_cur.copy()
            r_cur, x2 = schur_rcip_step(
                r_cur, a_lap_k, b_lap_k, d_lap, p_step, pw_step
            )
            n_schur_k += 1
            recon_steps_k.append(
                (
                    r_cur[:n_c, :].copy(),
                    x2,
                    a_lap_k,
                    2.0 * rad,
                    4.0 * rad,
                )
            )
            recon_full_k.append(
                (
                    r_prev,
                    r_cur.copy(),
                    a_lap_k,
                    b_lap_k,
                    d_lap,
                    2.0 * rad,
                    4.0 * rad,
                )
            )
            rad *= 2.0
        n_deep_k = 0

    for _ in range(n_outer_k):
        q_cb = [
            (f, 0.0, 1.0, 0.0, 1.0, pc) for f in make_kite_core(rad)
        ] + [
            (q[1], q[2], q[3], q[4], q[5], q[6])
            for q in make_kite_shell(rad, 2.0 * rad)
        ]
        q_o = [
            (q[1], q[2], q[3], q[4], q[5], q[6])
            for q in make_kite_shell(2.0 * rad, 4.0 * rad)
        ]
        a_k = a_lap_k - 2.0 * _eval_face_obj_quads_mat(
            q_cb, q_o, pde, param, same_group=False, diff_only=True
        )
        b_k = b_lap_k - 2.0 * _eval_face_obj_quads_mat(
            q_o, q_cb, pde, param, same_group=False, diff_only=True
        )
        d_k = d_lap - 2.0 * _eval_face_obj_quads_mat(
            q_o, q_o, pde, param, same_group=True, diff_only=True
        )
        r_prev = r_cur.copy()
        r_cur, x2 = schur_rcip_step(r_cur, a_k, b_k, d_k, p_step, pw_step)
        n_schur_k += 1
        recon_steps_k.append(
            (r_cur[:n_c, :].copy(), x2, a_k, 2.0 * rad, 4.0 * rad)
        )
        recon_full_k.append(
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

    rhs_lvls_k, r_rhs_base_k, r_rhs_rad_k = _build_rhs_schur_levels(
        r_base,
        q_pows_k,
        a_lap_k,
        b_lap_k,
        d_lap,
        recon_full_k,
        n_deep_k,
        n_sub_eff,
        l_rhs_req,
    )
    outer_quads_k = [(f, 0.0, 1.0, 0.0, 1.0, pc) for f in core_half] + q_o0
    n_sm_dofs_k = sum(
        _quad_n_dof(q[6]) for q in sh_half_1[4 * len(edge_pairs_k) :]
    )
    n_fine_k = n_c + n_sub_eff * (
        len(edge_pairs_k) * 2 * (n_edge_eff + 1) * nq_e + n_sm_dofs_k
    )
    work_k = {
        "n_c": n_c,
        "n_s": n_s,
        "n_schur_steps": n_schur_k,
        "n_redheffer_stars": n_stars_k,
        "used_redheffer": used_red_k,
        "n_seam_outer": 0,
        "n_2d_wedges": n_new_w_tot,
        "n_2d_wedge_p": pe,
        "n_2d_wedge_steps": n_edge_eff - 1,
    }
    comp_k: dict[str, Any] = {
        "kind": "kite_vertex",
        "r_loc": r_cur,
        "r_base": r_base,
        "p_step": p_step,
        "pw_step": pw_step,
        "a_lap": a_lap_k,
        "q_pows": q_pows_k,
        "recon_steps": recon_steps_k,
        "rhs_schur_levels": rhs_lvls_k,
        "r_rhs_base": r_rhs_base_k,
        "r_rhs_rad": r_rhs_rad_k,
        "n_deep": n_deep_k,
        "n_outer": n_outer_k,
        "h0": h0_k,
        "n_c": n_c,
        "n_s": n_s,
        "n_per": n_per_k,
        "n_fine": n_fine_k,
        "n_doubled": n_doubled_k,
        "outer_quads": outer_quads_k,
        "core_fn": make_kite_core,
        "shell_fn": make_kite_shell,
        "fdatas": fdatas,
        "edge_pairs": edge_pairs_k,
        "wblks": wblks_k,
        "rinvs": rinvs_k,
        "work": work_k,
    }
    return comp_k, work_k


def _compress_two_stage_param_edge(
    cl: VertexCluster3D,
    *,
    h_patch: float,
    pde: str,
    param: float,
    dtype: Any,
    p: int,
    pe: int,
    n_sub: int,
    base_edge_depth: int,
    adaptive_depth: bool,
    acquire_wedge: _AcquireWedgeFn,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Compress a standard parametric 2-face edge cluster."""
    p2 = p * p
    nq_e = pe * p
    ord_e_u0: int | tuple[int, int] = (pe, p) if pe != p else p
    f0, f1 = cl.faces[0], cl.faces[1]
    p00, n0, _ = f0.eval_fn(np.array([0.0]), np.array([0.5]))
    p01, _, _ = f0.eval_fn(np.array([0.0]), np.array([0.5 + 1e-5]))
    t_e = p01[0] - p00[0]
    t_e = t_e / max(float(np.linalg.norm(t_e)), 1e-15)
    p10, n1, _ = f1.eval_fn(np.array([0.0]), np.array([0.5]))
    pf1, _, _ = f1.eval_fn(np.array([1.0]), np.array([0.5]))
    d1 = (pf1[0] - p10[0]) - float(np.dot(pf1[0] - p10[0], t_e)) * t_e
    in1 = d1 / max(float(np.linalg.norm(d1)), 1e-15)
    ang = math.acos(float(np.clip(-np.dot(n0[0], n1[0]), -1.0, 1.0)))
    dih = (2.0 * math.pi - ang) if float(np.dot(in1, n0[0])) > 0.0 else ang
    if adaptive_depth:
        _, n_edge_eff = compute_adaptive_vertex_depth(
            dih, n_sub, base_edge_depth
        )
    else:
        n_edge_eff = base_edge_depth
    wblk, r_cb_inv, dm_e, n_new_w = acquire_wedge(dih, 1.0, n_edge_eff)
    c0_p = 0.25
    pe0, _, _ = f0.eval_fn(np.array([0.0]), np.array([0.0]))
    pe1, _, _ = f0.eval_fn(np.array([0.0]), np.array([1.0]))
    e_len_p = float(np.linalg.norm(pe1[0] - pe0[0]))
    n_seg_p = max(2, math.ceil(e_len_p / max(0.90 * h_patch, 1e-12)))
    v_edges = np.linspace(0.0, 1.0, n_seg_p + 1)
    oq_pe_idx: list[
        tuple[int, float, float, float, float, int | tuple[int, int]]
    ] = []
    sco_pe: list[int] = []
    sco_dof_pe: list[int] = []
    dof_cur_pe = 0
    for va_e, vb_e in pairwise(v_edges):
        sco_pe.append(len(oq_pe_idx))
        sco_dof_pe.append(dof_cur_pe)
        oq_pe_idx.extend(
            [
                (0, 0.0, 0.5 * c0_p, va_e, vb_e, ord_e_u0),
                (1, 0.0, 0.5 * c0_p, va_e, vb_e, ord_e_u0),
                (0, 0.5 * c0_p, c0_p, va_e, vb_e, ord_e_u0),
                (1, 0.5 * c0_p, c0_p, va_e, vb_e, ord_e_u0),
                (0, c0_p, 0.5, va_e, vb_e, p),
                (0, 0.5, 1.0, va_e, vb_e, p),
                (1, c0_p, 0.5, va_e, vb_e, p),
                (1, 0.5, 1.0, va_e, vb_e, p),
            ]
        )
        dof_cur_pe += 4 * nq_e + 4 * p2
    oq_pe = [
        (cl.faces[fi_e], ua, ub, va, vb, qo)
        for fi_e, ua, ub, va, vb, qo in oq_pe_idx
    ]
    n_per_pe = dof_cur_pe
    k_loc_pe = _eval_face_obj_quads_mat(
        oq_pe, oq_pe, pde, param, same_group=True
    )
    m_loc_pe = np.eye(n_per_pe, dtype=dtype) - 2.0 * k_loc_pe
    idx_u0 = _edge_station_indices("u0", "u0", pe, p)
    for dof_off in sco_dof_pe:
        for q in range(p):
            g_i = dof_off + idx_u0[q]
            m_loc_pe[np.ix_(g_i, g_i)] += dm_e
    r_loc_pe = np.linalg.inv(m_loc_pe)
    n_fine_pe = len(sco_pe) * (2 * (n_edge_eff + 1) * nq_e + 4 * p2)
    work_pe = {
        "n_c": 0,
        "n_s": n_per_pe,
        "n_schur_steps": 0,
        "n_redheffer_stars": 0,
        "used_redheffer": 0,
        "n_seam_outer": 0,
        "n_2d_wedges": n_new_w,
        "n_2d_wedge_p": pe,
        "n_2d_wedge_steps": n_edge_eff - 1,
    }
    comp_pe: dict[str, Any] = {
        "kind": "edge_2d",
        "r_loc": r_loc_pe,
        "n_per": n_per_pe,
        "n_fine": n_fine_pe,
        "n_doubled": 0,
        "outer_quads": oq_pe_idx,
        "wblk": wblk,
        "r_cb_inv": r_cb_inv,
        "c0": c0_p,
        "c1": c0_p,
        "v_edges": v_edges,
        "seg_comp_offs": sco_pe,
        "seg_comp_dof_offs": sco_dof_pe,
        "work": work_pe,
    }
    return comp_pe, work_pe


def _compress_two_stage_param_vertex(
    cl: VertexCluster3D,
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
    l_top_nonlaplace: int,
    l_top_curved: int,
    adaptive_depth: bool,
    l_rhs_req: int,
    acquire_wedge: _AcquireWedgeFn,
) -> tuple[dict[str, Any], dict[str, int]]:
    """Compress a standard parametric vertex cluster (flat or curved)."""
    pc2 = pc * pc
    nq_e = pe * p
    edges_p, unpaired_p = _detect_vertex_edges_signed(cl.faces)
    n_f = len(cl.faces)
    n_c = n_f * pc2
    min_dih_p = (
        min(ep[4] for ep in edges_p) if edges_p else 0.5 * math.pi
    )
    if adaptive_depth:
        n_sub_eff, n_edge_eff = compute_adaptive_vertex_depth(
            min_dih_p, n_sub, base_edge_depth
        )
    else:
        n_sub_eff, n_edge_eff = n_sub, base_edge_depth

    wblks_p: list[WedgeRCIPBlock] = []
    rinvs_p: list[np.ndarray] = []
    dms_p: list[np.ndarray] = []
    edge_specs_p: list[tuple[int, str, int, str, float, float]] = []
    n_new_w_p = 0
    c_e_p = c_edge if cl.scale_invariant else 0.25
    for fa, sa, fb, sb, dih, wa, wb_w in edges_p:
        gamma_p = wb_w / max(wa, 1e-15)
        wb, rinv, dm, is_nw = acquire_wedge(dih, gamma_p, n_edge_eff)
        wblks_p.append(wb)
        rinvs_p.append(rinv)
        dms_p.append(dm)
        edge_specs_p.append((fa, sa, fb, sb, c_e_p, c_e_p))
        n_new_w_p += is_nw

    shell_quads_p = partial(
        _build_param_shell_quads,
        edge_specs_p=edge_specs_p,
        unpaired_p=unpaired_p,
        n_f=n_f,
        p=p,
        p_edge=pe,
        p_smooth=min(pc, p + 2),
    )
    core_quads_p = partial(_build_param_core_quads, n_f=n_f, pc=pc)

    def _to_fobj(
        qs_idx: list[
            tuple[int, float, float, float, float, int | tuple[int, int]]
        ],
    ) -> list[
        tuple[VertexFace3D, float, float, float, float, int | tuple[int, int]]
    ]:
        return [
            (cl.faces[fi], ua, ub, va, vb, qo)
            for fi, ua, ub, va, vb, qo in qs_idx
        ]

    tc, wc = _gl_panel(pc, 0.0, 1.0)
    t_lo_c, w_lo_c = _gl_panel(pc, 0.0, 0.5)
    p_lo_c = _bary_matrix_quiet(tc, t_lo_c)
    pw_lo_c = (p_lo_c.T * w_lo_c[None, :]) / wc[:, None]

    q_o0_idx = shell_quads_p(0.5, 1.0)
    n_s = sum(_quad_n_dof(q[5]) for q in q_o0_idx)
    n_per_p = n_c + n_s
    p_step_p = np.zeros((n_per_p, n_c), dtype=float)
    pw_step_p = np.zeros((n_c, n_per_p), dtype=float)
    for fi in range(n_f):
        sl_c = slice(fi * pc2, (fi + 1) * pc2)
        p_step_p[sl_c, sl_c] = np.kron(p_lo_c, p_lo_c)
        pw_step_p[sl_c, sl_c] = np.kron(pw_lo_c, pw_lo_c)
    off_p = n_c
    for fi, ua, ub, va, vb, qo_s in q_o0_idx:
        ou_s, ov_s = _quad_orders(qo_s)
        nq_s = ou_s * ov_s
        tu, wu = _gl_panel(ou_s, ua, ub)
        tv, wv = _gl_panel(ov_s, va, vb)
        pu = _bary_matrix_quiet(tc, tu)
        pv = _bary_matrix_quiet(tc, tv)
        pwu = (pu.T * wu[None, :]) / wc[:, None]
        pwv = (pv.T * wv[None, :]) / wc[:, None]
        sl_c = slice(fi * pc2, (fi + 1) * pc2)
        sl_b = slice(off_p, off_p + nq_s)
        p_step_p[sl_b, sl_c] = np.kron(pu, pv)
        pw_step_p[sl_c, sl_b] = np.kron(pwu, pwv)
        off_p += nq_s

    ebs = 4 * nq_e

    def _add_dm_p(mat: np.ndarray, base_off: int) -> None:
        for ei, (_fa, sa, _fb, sb, _, _) in enumerate(edge_specs_p):
            iq = _edge_station_indices(sa, sb, pe, p)
            for q in range(p):
                g_i = base_off + ei * ebs + iq[q]
                mat[np.ix_(g_i, g_i)] += dms_p[ei]

    h0_p = 2.0 ** (-n_sub_eff)
    recon_steps_p: list[
        tuple[np.ndarray, np.ndarray, np.ndarray, float, float]
    ] = []
    recon_full_p: list[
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
    q_pows_p: list[RedhefferScattering] = []
    a_lap_p: np.ndarray | None = None
    b_lap_p: np.ndarray | None = None
    d_lap_p: np.ndarray | None = None
    n_stars_p = 0
    used_red_p = 0
    n_schur_p = 0
    n_doubled_p = 0

    if cl.scale_invariant:
        n_outer_p = (
            0
            if pde == "laplace"
            else max(2, min(n_sub_eff - 1, l_top_nonlaplace))
        )
        n_deep_p = (n_sub_eff - 1) - n_outer_p
        q_o0_f = _to_fobj(q_o0_idx)
        q_cb0_f = _to_fobj(core_quads_p(0.25) + shell_quads_p(0.25, 0.5))
        d_lap_p = (
            np.eye(n_s, dtype=float)
            - 2.0
            * _eval_face_obj_quads_mat(
                q_o0_f, q_o0_f, "laplace", 0.0, same_group=True
            )
        ).astype(dtype)
        _add_dm_p(d_lap_p, 0)
        m_base_p = (
            np.eye(n_per_p, dtype=float)
            - 2.0
            * _eval_face_obj_quads_mat(
                q_cb0_f, q_cb0_f, "laplace", 0.0, same_group=True
            )
        ).astype(dtype)
        _add_dm_p(m_base_p, n_c)
        if pde != "laplace" and n_deep_p == 0:
            q_cb_h0_f = _to_fobj(
                core_quads_p(h0_p) + shell_quads_p(h0_p, 2.0 * h0_p)
            )
            m_base_p = m_base_p - 2.0 * _eval_face_obj_quads_mat(
                q_cb_h0_f,
                q_cb_h0_f,
                pde,
                param,
                same_group=True,
                diff_only=True,
            )
        r_base_p = np.linalg.inv(m_base_p)
        a_lap_p = (
            -2.0
            * _eval_face_obj_quads_mat(
                q_cb0_f, q_o0_f, "laplace", 0.0, same_group=False
            )
        ).astype(dtype)
        b_lap_p = (
            -2.0
            * _eval_face_obj_quads_mat(
                q_o0_f, q_cb0_f, "laplace", 0.0, same_group=False
            )
        ).astype(dtype)
        if n_deep_p >= 4 and use_doubling:
            q_step_p = build_rcip_redheffer_step(
                a_lap_p, b_lap_p, d_lap_p, p_step_p, pw_step_p
            )
            q_pows_p, q_acc_p, n_stars_p = _redheffer_power_list(
                q_step_p, n_deep_p
            )
            r_cur_p = redheffer_apply(q_acc_p, r_base_p)
            used_red_p = 1
            n_doubled_p = n_deep_p
            rad_p = h0_p * (2.0**n_deep_p)
        else:
            r_cur_p = r_base_p.copy()
            rad_p = h0_p
            for _ in range(n_deep_p):
                r_prev_p = r_cur_p.copy()
                r_cur_p, x2 = schur_rcip_step(
                    r_cur_p, a_lap_p, b_lap_p, d_lap_p, p_step_p, pw_step_p
                )
                n_schur_p += 1
                recon_steps_p.append(
                    (
                        r_cur_p[:n_c, :].copy(),
                        x2,
                        a_lap_p,
                        2.0 * rad_p,
                        4.0 * rad_p,
                    )
                )
                recon_full_p.append(
                    (
                        r_prev_p,
                        r_cur_p.copy(),
                        a_lap_p,
                        b_lap_p,
                        d_lap_p,
                        2.0 * rad_p,
                        4.0 * rad_p,
                    )
                )
                rad_p *= 2.0
            n_deep_p = 0
        for _ in range(n_outer_p):
            q_cb_f = _to_fobj(
                core_quads_p(rad_p) + shell_quads_p(rad_p, 2.0 * rad_p)
            )
            q_o_f = _to_fobj(shell_quads_p(2.0 * rad_p, 4.0 * rad_p))
            a_k = a_lap_p - 2.0 * _eval_face_obj_quads_mat(
                q_cb_f, q_o_f, pde, param, same_group=False, diff_only=True
            )
            b_k = b_lap_p - 2.0 * _eval_face_obj_quads_mat(
                q_o_f, q_cb_f, pde, param, same_group=False, diff_only=True
            )
            d_k = d_lap_p - 2.0 * _eval_face_obj_quads_mat(
                q_o_f, q_o_f, pde, param, same_group=True, diff_only=True
            )
            r_prev_p = r_cur_p.copy()
            r_cur_p, x2 = schur_rcip_step(
                r_cur_p, a_k, b_k, d_k, p_step_p, pw_step_p
            )
            n_schur_p += 1
            recon_steps_p.append(
                (r_cur_p[:n_c, :].copy(), x2, a_k, 2.0 * rad_p, 4.0 * rad_p)
            )
            recon_full_p.append(
                (
                    r_prev_p,
                    r_cur_p.copy(),
                    a_k,
                    b_k,
                    d_k,
                    2.0 * rad_p,
                    4.0 * rad_p,
                )
            )
            rad_p *= 2.0
    else:
        # Curved vertex (e.g., ball octant): full curved shells up to
        # l_top_curved, plus tangent-cone Redheffer doubling deeper than that!
        n_outer_p = min(n_sub_eff - 1, l_top_curved)
        n_deep_p = (n_sub_eff - 1) - n_outer_p
        if n_deep_p >= 4 and use_doubling:
            q_cb_ref = _to_fobj(
                core_quads_p(h0_p) + shell_quads_p(h0_p, 2.0 * h0_p)
            )
            q_o_ref = _to_fobj(shell_quads_p(2.0 * h0_p, 4.0 * h0_p))
            d_lap_p = (
                np.eye(n_s, dtype=float)
                - 2.0
                * _eval_face_obj_quads_mat(
                    q_o_ref, q_o_ref, "laplace", 0.0, same_group=True
                )
            ).astype(dtype)
            _add_dm_p(d_lap_p, 0)
            m_base_p = (
                np.eye(n_per_p, dtype=float)
                - 2.0
                * _eval_face_obj_quads_mat(
                    q_cb_ref, q_cb_ref, "laplace", 0.0, same_group=True
                )
            ).astype(dtype)
            _add_dm_p(m_base_p, n_c)
            r_base_p = np.linalg.inv(m_base_p)
            a_lap_p = (
                -2.0
                * _eval_face_obj_quads_mat(
                    q_cb_ref, q_o_ref, "laplace", 0.0, same_group=False
                )
            ).astype(dtype)
            b_lap_p = (
                -2.0
                * _eval_face_obj_quads_mat(
                    q_o_ref, q_cb_ref, "laplace", 0.0, same_group=False
                )
            ).astype(dtype)
            q_step_p = build_rcip_redheffer_step(
                a_lap_p, b_lap_p, d_lap_p, p_step_p, pw_step_p
            )
            q_pows_p, q_acc_p, n_stars_p = _redheffer_power_list(
                q_step_p, n_deep_p
            )
            r_cur_p = redheffer_apply(q_acc_p, r_base_p)
            used_red_p = 1
            n_doubled_p = n_deep_p
            rad_p = h0_p * (2.0**n_deep_p)
        else:
            n_deep_p = 0
            n_outer_p = n_sub_eff - 1
            q_cb0_f = _to_fobj(
                core_quads_p(h0_p) + shell_quads_p(h0_p, 2.0 * h0_p)
            )
            k_base_p = _eval_face_obj_quads_mat(
                q_cb0_f, q_cb0_f, pde, param, same_group=True
            )
            m_base_p = np.eye(n_per_p, dtype=dtype) - 2.0 * k_base_p
            _add_dm_p(m_base_p, n_c)
            r_base_p = np.linalg.inv(m_base_p)
            r_cur_p = r_base_p.copy()
            rad_p = h0_p
        for _ in range(n_outer_p):
            q_cb_f = _to_fobj(
                core_quads_p(rad_p) + shell_quads_p(rad_p, 2.0 * rad_p)
            )
            q_o_f = _to_fobj(shell_quads_p(2.0 * rad_p, 4.0 * rad_p))
            a_k = -2.0 * _eval_face_obj_quads_mat(
                q_cb_f, q_o_f, pde, param, same_group=False
            )
            b_k = -2.0 * _eval_face_obj_quads_mat(
                q_o_f, q_cb_f, pde, param, same_group=False
            )
            d_k = np.eye(n_s, dtype=dtype) - 2.0 * _eval_face_obj_quads_mat(
                q_o_f, q_o_f, pde, param, same_group=True
            )
            _add_dm_p(d_k, 0)
            r_prev_p = r_cur_p.copy()
            r_cur_p, x2 = schur_rcip_step(
                r_cur_p, a_k, b_k, d_k, p_step_p, pw_step_p
            )
            n_schur_p += 1
            recon_steps_p.append(
                (r_cur_p[:n_c, :].copy(), x2, a_k, 2.0 * rad_p, 4.0 * rad_p)
            )
            recon_full_p.append(
                (
                    r_prev_p,
                    r_cur_p.copy(),
                    a_k,
                    b_k,
                    d_k,
                    2.0 * rad_p,
                    4.0 * rad_p,
                )
            )
            rad_p *= 2.0

    rhs_lvls_p, r_rhs_base_p, r_rhs_rad_p = _build_rhs_schur_levels(
        r_base_p,
        q_pows_p,
        a_lap_p,
        b_lap_p,
        d_lap_p,
        recon_full_p,
        n_deep_p,
        n_sub_eff,
        l_rhs_req,
    )
    outer_quads_p = core_quads_p(0.5) + q_o0_idx
    n_sm_dofs_p = sum(
        _quad_n_dof(q[5]) for q in q_o0_idx[4 * len(edge_specs_p) :]
    )
    n_fine_p = n_c + n_sub_eff * (
        len(edge_specs_p) * 2 * (n_edge_eff + 1) * nq_e + n_sm_dofs_p
    )
    work_p = {
        "n_c": n_c,
        "n_s": n_s,
        "n_schur_steps": n_schur_p,
        "n_redheffer_stars": n_stars_p,
        "used_redheffer": used_red_p,
        "n_seam_outer": 0,
        "n_2d_wedges": n_new_w_p,
        "n_2d_wedge_p": pe,
        "n_2d_wedge_steps": n_edge_eff - 1,
    }
    comp_p: dict[str, Any] = {
        "kind": "vertex_2d",
        "r_loc": r_cur_p,
        "r_base": r_base_p,
        "p_step": p_step_p,
        "pw_step": pw_step_p,
        "a_lap": a_lap_p,
        "q_pows": q_pows_p,
        "recon_steps": recon_steps_p,
        "rhs_schur_levels": rhs_lvls_p,
        "r_rhs_base": r_rhs_base_p,
        "r_rhs_rad": r_rhs_rad_p,
        "n_deep": n_deep_p,
        "n_outer": n_outer_p,
        "h0": h0_p,
        "n_c": n_c,
        "n_s": n_s,
        "n_per": n_per_p,
        "n_fine": n_fine_p,
        "n_doubled": n_doubled_p,
        "outer_quads": outer_quads_p,
        "core_fn": core_quads_p,
        "shell_fn": shell_quads_p,
        "edge_specs": edge_specs_p,
        "wblks": wblks_p,
        "rinvs": rinvs_p,
        "work": work_p,
    }
    return comp_p, work_p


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
    """Compress all domain clusters for the two-stage 2D-wedge vertex RCIP."""
    domain = hdom.domain
    kite_specs = hdom.kite_cluster_specs
    cache: dict[str, dict[str, Any]] = {}
    comps: list[dict[str, Any]] = []
    unique_work: list[dict[str, int]] = []
    seen_wedges: set[tuple[float, float, int, int]] = set()

    def _acquire_wedge(
        theta_rad: float, gamma_val: float, n_e: int
    ) -> tuple[WedgeRCIPBlock, np.ndarray, np.ndarray, int]:
        tq = round(float(theta_rad), 10)
        gq = round(float(gamma_val), 8)
        key = (tq, gq, pe, n_e)
        is_new = 0 if key in seen_wedges else 1
        seen_wedges.add(key)
        wb, rinv, dm = _get_2d_wedge_defect_cached(tq, gq, pe, n_e)
        return wb, rinv, dm, is_new

    for cid, cl in enumerate(domain.clusters):
        if reuse_congruent_clusters and cl.congruence_key in cache:
            comps.append(cache[cl.congruence_key])
            continue

        kspec = None if kite_specs is None else kite_specs[cid]
        if cl.kind == "smooth":
            comp, work = _compress_two_stage_smooth_cluster(
                cl, p=p, is_kite_domain=(kite_specs is not None), dtype=dtype
            )
        elif kspec is not None and kspec["kind"] == "kite_edge":
            comp, work = _compress_two_stage_kite_edge(
                cl,
                kspec,
                pde=pde,
                param=param,
                dtype=dtype,
                p=p,
                pe=pe,
                pc=pc,
                n_sub=n_sub,
                base_edge_depth=base_edge_depth,
                c_edge=c_edge,
                adaptive_depth=adaptive_depth,
                acquire_wedge=_acquire_wedge,
            )
        elif kspec is not None and kspec["kind"] == "kite_vertex":
            comp, work = _compress_two_stage_kite_vertex(
                kspec,
                pde=pde,
                param=param,
                dtype=dtype,
                p=p,
                pe=pe,
                pc=pc,
                n_sub=n_sub,
                base_edge_depth=base_edge_depth,
                c_edge=c_edge,
                use_doubling=use_doubling,
                l_top_nonlaplace=l_top_nonlaplace,
                adaptive_depth=adaptive_depth,
                l_rhs_req=l_rhs_req,
                acquire_wedge=_acquire_wedge,
            )
        elif cl.kind == "edge":
            comp, work = _compress_two_stage_param_edge(
                cl,
                h_patch=hdom.h_patch,
                pde=pde,
                param=param,
                dtype=dtype,
                p=p,
                pe=pe,
                n_sub=n_sub,
                base_edge_depth=base_edge_depth,
                adaptive_depth=adaptive_depth,
                acquire_wedge=_acquire_wedge,
            )
        else:
            comp, work = _compress_two_stage_param_vertex(
                cl,
                pde=pde,
                param=param,
                dtype=dtype,
                p=p,
                pe=pe,
                pc=pc,
                n_sub=n_sub,
                base_edge_depth=base_edge_depth,
                c_edge=c_edge,
                use_doubling=use_doubling,
                l_top_nonlaplace=l_top_nonlaplace,
                l_top_curved=l_top_curved,
                adaptive_depth=adaptive_depth,
                l_rhs_req=l_rhs_req,
                acquire_wedge=_acquire_wedge,
            )

        comps.append(comp)
        unique_work.append(work)
        if reuse_congruent_clusters:
            cache[cl.congruence_key] = comp

    return comps, unique_work
