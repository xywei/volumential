# SPDX-License-Identifier: MIT
"""Unified level-by-level 3D vertex/edge RCIP compression and reconstruction."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Any

import numpy as np
from scipy.linalg import lu_factor, lu_solve

from volumential.fmm.recursive_3d_rcip._vertex_quad import (
    _assemble_quad_group_mat,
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
    redheffer_apply_level,
    redheffer_power_table,
    schur_rcip_step,
)
from volumential.fmm.recursive_3d_rcip.vertex_domains import VertexCluster3D


def compute_adaptive_vertex_depth(
    min_dihedral_rad: float,
    base_n_sub: int = 22,
    base_n_edge: int = 20,
    max_extra_levels: int = 12,
) -> tuple[int, int]:
    """Choose adaptive vertex and across-edge dyadic depth from sharpest dihedral."""
    if not (0.0 < min_dihedral_rad < 2.0 * math.pi):
        raise ValueError(
            f"min_dihedral_rad must lie in (0, 2*pi), got {min_dihedral_rad}"
        )
    if base_n_sub < 2 or base_n_edge < 2:
        raise ValueError("base_n_sub and base_n_edge must be >= 2")
    theta_eff = min(
        min_dihedral_rad, 2.0 * math.pi - min_dihedral_rad, 0.5 * math.pi
    )
    sin_eff = max(math.sin(theta_eff), 0.12)
    extra = min(max_extra_levels, max(0, math.ceil(2.0 * math.log2(1.0 / sin_eff))))
    return int(base_n_sub + extra), int(base_n_edge + extra)


def _build_rhs_schur_levels(
    r_base_m: np.ndarray,
    q_pows_m: Sequence[RedhefferScattering],
    a_lap_m: np.ndarray | None,
    b_lap_m: np.ndarray | None,
    d_lap_m: np.ndarray | None,
    recon_full_m: Sequence[tuple[Any, ...]],
    n_deep_m: int,
    n_sub_m: int,
    l_rhs_req: int,
) -> tuple[list[tuple[Any, ...]], np.ndarray | None, float]:
    """Assemble exact bottom-up Schur RHS levels on top dyadic vertex shells."""
    l_use = (
        min(l_rhs_req, len(recon_full_m) + n_deep_m)
        if (l_rhs_req > 0 and n_sub_m >= 3)
        else 0
    )
    if l_use <= 0:
        return [], None, 1.0
    levels_out: list[tuple[Any, ...]] = []
    r_base_out: np.ndarray | None = None
    n_rec = len(recon_full_m)
    for k in range(l_use):
        if k < n_rec:
            r_in_k, r_k, a_k, b_k, d_k, r_in_s, r_out_s = recon_full_m[n_rec - 1 - k]
        else:
            assert (
                a_lap_m is not None and b_lap_m is not None and d_lap_m is not None
            )
            m_rem = n_deep_m - (k - n_rec)
            r_k = redheffer_apply_level(m_rem, r_base_m, q_pows_m)
            r_in_k = redheffer_apply_level(m_rem - 1, r_base_m, q_pows_m)
            a_k, b_k, d_k = a_lap_m, b_lap_m, d_lap_m
            r_in_s, r_out_s = 2.0 ** (-k - 1), 2.0 ** (-k)
        r_in_a = r_in_k @ a_k
        s_lu = lu_factor(d_k - b_k @ r_in_a)
        levels_out.append((r_k, r_in_a, b_k, a_k, s_lu, r_in_s, r_out_s))
        r_base_out = r_in_k
    return levels_out, r_base_out, float(2.0 ** (-l_use))


def _run_dyadic_vertex_recursion(
    *,
    is_scale_inv: bool,
    q_cb_fn: Callable[[float], Sequence[Any]],
    q_o_fn: Callable[[float, float], Sequence[Any]],
    gmat_fn: Callable[..., np.ndarray],
    p_step: np.ndarray,
    pw_step: np.ndarray,
    n_c: int,
    n_s: int,
    n_sub_eff: int,
    pde: str,
    param: float,
    dtype: Any,
    use_doubling: bool,
    n_outer_scale_inv: int,
    l_top_curved: int | None,
    l_rhs_req: int,
    add_dm: Callable[[np.ndarray, int], None] | None = None,
    store_x1: bool = False,
) -> dict[str, Any]:
    """Unified scale-invariant/curved Schur + Redheffer + exact-RHS recursion."""
    n_per = n_c + n_s
    h0 = 2.0 ** (-n_sub_eff)
    recon_steps: list[tuple[Any, ...]] = []
    recon_full: list[tuple[Any, ...]] = []
    q_pows: list[RedhefferScattering] = []
    a_lap: np.ndarray | None = None
    b_lap: np.ndarray | None = None
    d_lap: np.ndarray | None = None
    n_stars = used_red = n_schur = n_doubled = 0

    def _lap_blocks(
        r_ref: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        q_cb_r, q_o_r = q_cb_fn(r_ref), q_o_fn(2.0 * r_ref, 4.0 * r_ref)
        d_l = (
            np.eye(n_s) - 2.0 * gmat_fn(q_o_r, q_o_r, "laplace", 0.0, same=True)
        ).astype(dtype)
        m_b = (
            np.eye(n_per) - 2.0 * gmat_fn(q_cb_r, q_cb_r, "laplace", 0.0, same=True)
        ).astype(dtype)
        if add_dm is not None:
            add_dm(d_l, 0)
            add_dm(m_b, n_c)
        a_l = (-2.0 * gmat_fn(q_cb_r, q_o_r, "laplace", 0.0)).astype(dtype)
        b_l = (-2.0 * gmat_fn(q_o_r, q_cb_r, "laplace", 0.0)).astype(dtype)
        return m_b, a_l, b_l, d_l

    def _do_step(
        r_cur_s: np.ndarray,
        a_k: np.ndarray,
        b_k: np.ndarray,
        d_k: np.ndarray,
        rad_s: float,
    ) -> np.ndarray:
        nonlocal n_schur
        r_prev = r_cur_s.copy()
        r_nxt, x2 = schur_rcip_step(r_cur_s, a_k, b_k, d_k, p_step, pw_step)
        n_schur += 1
        r0, r1 = 2.0 * rad_s, 4.0 * rad_s
        if store_x1:
            recon_steps.append((r_nxt[:n_c, :].copy(), x2, a_k, r0, r1))
        else:
            recon_steps.append((x2, a_k, r0, r1))
        recon_full.append((r_prev, r_nxt.copy(), a_k, b_k, d_k, r0, r1))
        return r_nxt

    if is_scale_inv:
        n_outer = n_outer_scale_inv
        n_deep = (n_sub_eff - 1) - n_outer
        m_base, a_lap, b_lap, d_lap = _lap_blocks(0.25)
        if pde != "laplace" and n_deep == 0:
            q_cb_h = q_cb_fn(h0)
            m_base = m_base - 2.0 * gmat_fn(
                q_cb_h, q_cb_h, pde, param, same=True, diff=True
            )
        r_base = np.linalg.inv(m_base)
        if n_deep >= 4 and use_doubling:
            q_pows, q_acc, n_stars = redheffer_power_table(
                build_rcip_redheffer_step(a_lap, b_lap, d_lap, p_step, pw_step),
                n_deep,
            )
            r_cur = redheffer_apply(q_acc, r_base)
            used_red, n_doubled, rad = 1, n_deep, h0 * (2.0**n_deep)
        else:
            r_cur, rad = r_base.copy(), h0
            for _ in range(n_deep):
                r_cur = _do_step(r_cur, a_lap, b_lap, d_lap, rad)
                rad *= 2.0
            n_deep = 0
        for _ in range(n_outer):
            q_cb, q_o = q_cb_fn(rad), q_o_fn(2.0 * rad, 4.0 * rad)
            a_k = a_lap - 2.0 * gmat_fn(q_cb, q_o, pde, param, diff=True)
            b_k = b_lap - 2.0 * gmat_fn(q_o, q_cb, pde, param, diff=True)
            d_k = d_lap - 2.0 * gmat_fn(q_o, q_o, pde, param, same=True, diff=True)
            r_cur = _do_step(r_cur, a_k, b_k, d_k, rad)
            rad *= 2.0
    else:
        n_outer = (
            min(n_sub_eff - 1, l_top_curved)
            if l_top_curved is not None
            else (n_sub_eff - 1)
        )
        n_deep = (n_sub_eff - 1) - n_outer
        if n_deep >= 4 and use_doubling and l_top_curved is not None:
            m_base, a_lap, b_lap, d_lap = _lap_blocks(h0)
            r_base = np.linalg.inv(m_base)
            q_pows, q_acc, n_stars = redheffer_power_table(
                build_rcip_redheffer_step(a_lap, b_lap, d_lap, p_step, pw_step),
                n_deep,
            )
            r_cur = redheffer_apply(q_acc, r_base)
            used_red, n_doubled, rad = 1, n_deep, h0 * (2.0**n_deep)
        else:
            n_deep, n_outer = 0, n_sub_eff - 1
            q_cb0 = q_cb_fn(h0)
            m_base = np.eye(n_per, dtype=dtype) - 2.0 * gmat_fn(
                q_cb0, q_cb0, pde, param, same=True
            )
            if add_dm is not None:
                add_dm(m_base, n_c)
            r_base = np.linalg.inv(m_base)
            r_cur, rad = r_base.copy(), h0
        for _ in range(n_outer):
            q_cb, q_o = q_cb_fn(rad), q_o_fn(2.0 * rad, 4.0 * rad)
            a_k = -2.0 * gmat_fn(q_cb, q_o, pde, param)
            b_k = -2.0 * gmat_fn(q_o, q_cb, pde, param)
            d_k = np.eye(n_s, dtype=dtype) - 2.0 * gmat_fn(
                q_o, q_o, pde, param, same=True
            )
            if add_dm is not None:
                add_dm(d_k, 0)
            r_cur = _do_step(r_cur, a_k, b_k, d_k, rad)
            rad *= 2.0

    n_deep_eff = n_deep if n_doubled > 0 else 0
    rhs_lvls, r_rhs_base, r_rhs_rad = _build_rhs_schur_levels(
        r_base,
        q_pows,
        a_lap,
        b_lap,
        d_lap,
        recon_full,
        n_deep_eff,
        n_sub_eff,
        l_rhs_req,
    )
    return {
        "r_loc": r_cur,
        "m_base": m_base,
        "r_base": r_base,
        "p_step": p_step,
        "pw_step": pw_step,
        "a_lap": a_lap,
        "q_pows": q_pows,
        "recon_steps": recon_steps,
        "rhs_schur_levels": rhs_lvls,
        "r_rhs_base": r_rhs_base,
        "r_rhs_rad": r_rhs_rad,
        "n_deep": n_deep_eff,
        "n_outer": n_outer if n_doubled > 0 else (n_sub_eff - 1),
        "h0": h0,
        "n_c": n_c,
        "n_s": n_s,
        "n_per": n_per,
        "n_doubled": n_doubled,
        "n_schur": n_schur,
        "n_stars": n_stars,
        "used_red": used_red,
    }


@dataclass(frozen=True)
class _Cluster3DCompression:
    """Unified compression and reconstruction record for one 3D cluster."""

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
    rhs_schur_levels: tuple[tuple[Any, ...], ...] = ()
    r_rhs_base: np.ndarray | None = None
    r_rhs_rad: float = 1.0
    pb_tip_h0: float = 0.0
    pb_vertex_expand: tuple[Any, ...] | None = None
    kind: str = "vertex"
    face_cuts: tuple[Any, ...] = ()
    face_r_scales: tuple[float, ...] | None = None
    h0_base: float = 1.0
    edge_outer_quads_only: list[tuple[int, float, float, float, float, int]] = field(
        default_factory=list
    )
    edge_a_ext: np.ndarray | None = None
    edge_x2_ext: np.ndarray | None = None
    work_record: dict[str, int] = field(default_factory=dict)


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
    """Build a radial power-band terminal vertex block on ``[0, 2*r_tip]^2``."""
    from volumential.fmm.corner_power_band import build_power_band_basis

    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_faces = len(cluster.faces)
    pb = build_power_band_basis(
        band=power_band,
        tol=power_tol,
        kind="dirichlet",
        n_coarse=p_core,
        include_constant=True,
        n_fine_per_panel=max(p_shell, 4),
        n_fine_levels=14,
    )
    n_r = pb.num_nodes
    n_fine_lvls = max(14, 2 + math.ceil(-math.log2(float(pb.nodes.min()))))
    p_ang = max(2, min(p_shell, 4))
    ang_panels = list(pairwise(edge_cuts))
    gx_e, _ = gl_panel(p_ang, 0.0, 1.0)
    eta_panels = [a + (b - a) * gx_e for a, b in ang_panels]
    eta_nodes = np.concatenate(eta_panels)
    n_eta = len(eta_nodes)
    n_in_f = 2 * n_eta * n_r
    n_inner = n_faces * n_in_f

    rr_c = np.broadcast_to(pb.nodes[None, :], (n_eta, n_r))
    ee_c = np.broadcast_to(eta_nodes[:, None], (n_eta, n_r))
    u_c_f = np.stack([r_tip * rr_c, r_tip * rr_c * ee_c], axis=0).ravel()
    v_c_f = np.stack([r_tip * rr_c * ee_c, r_tip * rr_c], axis=0).ravel()
    tgt_all = np.vstack([f.eval_fn(u_c_f, v_c_f)[0] for f in cluster.faces])

    h_min = r_tip * (2.0 ** (-n_fine_lvls))
    fine_quads_1f: list[tuple[float, float, float, float, int]] = [
        (0.0, h_min, 0.0, h_min, p_shell)
    ]
    r_cur = h_min
    for _ in range(n_fine_lvls):
        r_nxt = 2.0 * r_cur
        for a, b in ang_panels:
            fine_quads_1f.append((r_cur * a, r_cur * b, r_cur, r_nxt, p_shell))
            fine_quads_1f.append((r_cur, r_nxt, r_cur * a, r_cur * b, p_shell))
        fine_quads_1f.append((r_cur, r_nxt, r_cur, r_nxt, p_shell))
        r_cur = r_nxt

    u_gl, w_gl = gl_panel(p_shell, 0.0, 1.0)
    n_q_fine, n_quads_1f = p_shell * p_shell, len(fine_quads_1f)
    rf_all = np.empty((n_quads_1f, n_q_fine), dtype=float)
    ef_all = np.empty((n_quads_1f, n_q_fine), dtype=float)
    sec_all = np.empty((n_quads_1f, n_q_fine), dtype=bool)
    for iq, (ua, ub, va, vb, _qo) in enumerate(fine_quads_1f):
        uu, vv = np.meshgrid(
            ua + (ub - ua) * u_gl, va + (vb - va) * u_gl, indexing="ij"
        )
        uf, vf = uu.ravel(), vv.ravel()
        uv_max = np.maximum(uf, vf)
        rf_all[iq] = np.maximum(uv_max / r_tip, 1e-30)
        ef_all[iq] = np.minimum(uf, vf) / np.maximum(uv_max, 1e-30)
        sec_all[iq] = uf < vf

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
            l_ang_flat[m_ip] = barycentric_lagrange_matrix(eta_p, ef_flat[m_ip])
    ip_2d = ip_all.reshape(n_quads_1f, n_q_fine)
    l_ang_3d = l_ang_flat.reshape(n_quads_1f, n_q_fine, p_ang)

    e_quads: list[np.ndarray] = []
    for iq in range(n_quads_1f):
        e_mat = np.zeros((n_q_fine, 2, n_eta, n_r), dtype=float)
        for q_idx in range(n_q_fine):
            k_p = int(ip_2d[iq, q_idx])
            e_mat[
                q_idx,
                1 if sec_all[iq, q_idx] else 0,
                k_p * p_ang : (k_p + 1) * p_ang,
                :,
            ] = l_ang_3d[iq, q_idx, :, None] * e_rad_all[iq, q_idx, None, :]
        e_quads.append(e_mat.reshape(n_q_fine, n_in_f))

    q_o = _cluster_shell_quads(
        "vertex", n_faces, r_tip, 2.0 * r_tip, "shell", edge_cuts, p_shell, p_core
    )
    n_s = sum(q[5] * q[5] for q in q_o)
    o_pts = np.vstack(
        [
            _eval_face_quad_nodes(cluster.faces[fi], ua, ub, va, vb, qo)[0]
            for fi, ua, ub, va, vb, qo in q_o
        ]
    )
    o_fids = np.array(
        [fi for fi, _, _, _, _, qo in q_o for _ in range(qo * qo)], dtype=int
    )

    def _active_targets(fs_idx: int) -> tuple[np.ndarray, np.ndarray]:
        pid_s = cluster.faces[fs_idx].plane_id
        act_ft = [
            ft
            for ft in range(n_faces)
            if ft != fs_idx
            and not (pid_s >= 0 and cluster.faces[ft].plane_id == pid_s)
        ]
        idx_in = (
            np.concatenate(
                [np.arange(ft * n_in_f, (ft + 1) * n_in_f) for ft in act_ft]
            )
            if act_ft
            else np.empty(0, dtype=int)
        )
        o_mask = np.array(
            [
                int(o_fids[k]) != fs_idx
                and not (
                    pid_s >= 0 and cluster.faces[int(o_fids[k])].plane_id == pid_s
                )
                for k in range(n_s)
            ],
            dtype=bool,
        )
        return idx_in, np.nonzero(o_mask)[0]

    a_ii = np.eye(n_inner, dtype=dtype)
    k_oi = np.zeros((n_s, n_inner), dtype=dtype)
    for fs in range(n_faces):
        idx_in, idx_o = _active_targets(fs)
        if len(idx_in) == 0 and len(idx_o) == 0:
            continue
        comb = np.vstack(
            [
                tgt_all[idx_in] if len(idx_in) else np.empty((0, 3)),
                o_pts[idx_o] if len(idx_o) else np.empty((0, 3)),
            ]
        )
        acc = np.zeros((len(comb), n_in_f), dtype=dtype)
        for (ua, ub, va, vb, qo), e_q in zip(fine_quads_1f, e_quads, strict=True):
            acc += (
                -2.0
                * _eval_face_quad_block(
                    comb, cluster.faces[fs], ua, ub, va, vb, qo, pde, param
                )
            ) @ e_q
        col_sl = slice(fs * n_in_f, (fs + 1) * n_in_f)
        if len(idx_in) > 0:
            a_ii[idx_in, col_sl] = acc[: len(idx_in)]
        if len(idx_o) > 0:
            k_oi[idx_o, col_sl] = acc[len(idx_in) :]

    k_io = np.zeros((n_inner, n_s), dtype=dtype)
    k_oo = np.zeros((n_s, n_s), dtype=dtype)
    off_s = 0
    for fi, ua, ub, va, vb, qo in q_o:
        nq = qo * qo
        idx_in, idx_o = _active_targets(fi)
        col_sl = slice(off_s, off_s + nq)
        if len(idx_in) > 0:
            k_io[idx_in, col_sl] = -2.0 * _eval_face_quad_block(
                tgt_all[idx_in], cluster.faces[fi], ua, ub, va, vb, qo, pde, param
            )
        if len(idx_o) > 0:
            k_oo[idx_o, col_sl] = -2.0 * _eval_face_quad_block(
                o_pts[idx_o], cluster.faces[fi], ua, ub, va, vb, qo, pde, param
            )
        off_s += nq

    uc, wc = gl_panel(p_core, 0.0, r_tip)
    n_c_f, n_c = p_core * p_core, n_faces * p_core * p_core
    wc_2d = np.outer(wc, wc).ravel()
    p_1f = (
        barycentric_lagrange_matrix(uc, u_c_f)[:, :, None]
        * barycentric_lagrange_matrix(uc, v_c_f)[:, None, :]
    ).reshape(n_in_f, n_c_f)
    wm_1f = np.zeros((n_c_f, n_in_f), dtype=float)
    for (ua, ub, va, vb, _qo), e_q in zip(fine_quads_1f, e_quads, strict=True):
        uu, vv = np.meshgrid(
            ua + (ub - ua) * u_gl, va + (vb - va) * u_gl, indexing="ij"
        )
        wq = np.outer((ub - ua) * w_gl, (vb - va) * w_gl).ravel()
        l_2d = (
            barycentric_lagrange_matrix(uc, uu.ravel())[:, :, None]
            * barycentric_lagrange_matrix(uc, vv.ravel())[:, None, :]
        ).reshape(-1, n_c_f)
        wm_1f += (l_2d.T * wq[None, :]) @ e_q
    wm_1f /= wc_2d[:, None]

    lu_star = lu_factor(
        np.block([[a_ii, k_io], [k_oi, np.eye(n_s, dtype=dtype) + k_oo]])
    )
    p_full = np.zeros((n_inner + n_s, n_c + n_s), dtype=dtype)
    wm_full = np.zeros((n_c + n_s, n_inner + n_s), dtype=dtype)
    for f in range(n_faces):
        p_full[f * n_in_f : (f + 1) * n_in_f, f * n_c_f : (f + 1) * n_c_f] = p_1f
        wm_full[f * n_c_f : (f + 1) * n_c_f, f * n_in_f : (f + 1) * n_in_f] = wm_1f
    p_full[n_inner:, n_c:] = np.eye(n_s, dtype=dtype)
    wm_full[n_c:, n_inner:] = np.eye(n_s, dtype=dtype)
    return wm_full @ lu_solve(lu_star, p_full), (
        lu_star,
        p_full,
        n_inner,
        n_in_f,
        fine_quads_1f,
        e_quads,
        q_o,
    )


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
    hardened: bool = False,
    face_cuts_override: Any = None,
) -> _Cluster3DCompression:
    """Compress one 3D cluster over ``n_sub`` dyadic levels."""
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}"
        )
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_faces = len(cluster.faces)
    pc = p_shell if p_core is None else p_core

    if cluster.kind == "smooth":
        quads = [(f, 0.0, 1.0, 0.0, 1.0, pc) for f in range(n_faces)]
        n_per = sum(q[5] * q[5] for q in quads)
        eye = np.eye(n_per, dtype=dtype)
        return _Cluster3DCompression(
            eye,
            eye,
            eye,
            eye,
            p_shell,
            pc,
            n_per,
            0,
            n_per,
            n_per,
            0,
            quads,
            [],
            [],
            None,
            0,
            0,
            kind="smooth",
            h0_base=1.0,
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
        cuts_eff: tuple[Any, ...] = (
            tuple((edge_cuts, edge_cuts) for _ in range(n_faces))
            if face_cuts_override is None
            else tuple(face_cuts_override)
        )
    else:
        cuts_eff = (
            tuple(edge_cuts for _ in range(n_faces))
            if face_cuts_override is None
            else tuple(face_cuts_override)
        )

    cuts_arg = cuts_eff if cluster.kind == "vertex" else edge_cuts
    p_step, pw_step, n_c, n_s = _build_cluster_step_ops(
        cluster.kind, n_faces, p_shell, cuts_arg, p_core=pc
    )
    n_per = n_c + n_s
    n_fine_cluster = n_c + n_sub * n_s

    def _gmat(
        qt: Sequence[Any],
        qs: Sequence[Any],
        pde_: str,
        param_: float,
        same: bool = False,
        diff: bool = False,
    ) -> np.ndarray:
        return _assemble_quad_group_mat(
            qt,
            qs,
            pde_,
            param_,
            faces=cluster.faces,
            same_group=same,
            diff_only=diff,
            hardened=hardened,
        )

    def _qs(
        r0: float,
        r1: float,
        role: str = "shell",
        cuts_a: Any = cuts_arg,
        r_sc: tuple[float, ...] | None = None,
    ) -> list[tuple[int, float, float, float, float, int]]:
        return _cluster_shell_quads(
            cluster.kind, n_faces, r0, r1, role, cuts_a, p_shell, pc, r_sc
        )

    def _edge_seam_step(
        r_cur_e: np.ndarray, r_seams: tuple[float, ...], edge_fc: tuple[Any, ...]
    ) -> tuple[np.ndarray, list[Any], list[Any], np.ndarray, np.ndarray, int]:
        r_seam_c = pw_step @ r_cur_e @ p_step
        q_in_s = [(f, 0.0, r_seams[f], 0.0, 1.0, pc) for f in range(n_faces)]
        q_out_s = [
            (f, ca, cb, 0.0, 1.0, p_shell)
            for f, fc in enumerate(edge_fc)
            for ca, cb in pairwise(([0.5 * float(c) for c in fc] + [1.0])[1:])
        ]
        n_o_tot = sum(q[5] * q[5] for q in q_out_s)
        a_ext = -2.0 * _gmat(q_in_s, q_out_s, pde, param)
        b_ext = -2.0 * _gmat(q_out_s, q_in_s, pde, param)
        d_ext = np.eye(n_o_tot, dtype=dtype) - 2.0 * _gmat(
            q_out_s, q_out_s, pde, param, same=True
        )
        ra_e = r_seam_c @ a_ext
        x2_e = lu_solve(
            lu_factor(d_ext - b_ext @ ra_e),
            np.hstack([-(b_ext @ r_seam_c), np.eye(n_o_tot, dtype=dtype)]),
        )
        r_ext = np.block(
            [
                [r_seam_c - ra_e @ x2_e[:, :n_c], -ra_e @ x2_e[:, n_c:]],
                [x2_e[:, :n_c], x2_e[:, n_c:]],
            ]
        )
        return r_ext, q_in_s + q_out_s, q_out_s, a_ext, x2_e, n_o_tot

    if basis == "power_band" and not hardened:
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
            r_pb_e = np.kron(
                pb_e_blk.compressed_inverse.astype(dtype),
                np.eye(p_shell, dtype=dtype),
            )
            m_e = max(0, int(power_outer_shells))
            has_seam = len(edge_cuts) > 2
            r_seam = 0.5 * edge_cuts[1] if has_seam else 1.0
            r_cur_e, rad_e = r_pb_e.copy(), 0.5 * r_seam * (2.0 ** (-m_e))
            for _ in range(m_e):
                q_cb = _qs(0.0, rad_e, "core") + _qs(rad_e, 2.0 * rad_e)
                q_o = _qs(2.0 * rad_e, 4.0 * rad_e)
                r_cur_e, _ = schur_rcip_step(
                    r_cur_e,
                    -2.0 * _gmat(q_cb, q_o, pde, param),
                    -2.0 * _gmat(q_o, q_cb, pde, param),
                    np.eye(n_s, dtype=dtype)
                    - 2.0 * _gmat(q_o, q_o, pde, param, same=True),
                    p_step,
                    pw_step,
                )
                rad_e *= 2.0
            if has_seam:
                r_ext, outer_qs_e, q_out_s, a_ext, x2_e, n_o_tot = _edge_seam_step(
                    r_cur_e, (r_seam, r_seam), cuts_eff
                )
                return _Cluster3DCompression(
                    r_ext,
                    np.eye(n_per, dtype=dtype),
                    r_pb_e,
                    p_step,
                    p_shell,
                    pc,
                    n_c,
                    n_o_tot,
                    n_c + n_o_tot,
                    n_c + (m_e + 2) * n_s + n_o_tot,
                    0,
                    outer_qs_e,
                    [],
                    [],
                    None,
                    0,
                    m_e,
                    kind="edge",
                    edge_outer_quads_only=q_out_s,
                    edge_a_ext=a_ext,
                    edge_x2_ext=x2_e,
                )
            return _Cluster3DCompression(
                r_cur_e,
                np.eye(n_per, dtype=dtype),
                r_pb_e,
                p_step,
                p_shell,
                pc,
                n_c,
                n_s,
                n_per,
                n_c + (m_e + 1) * n_s,
                0,
                _qs(0.0, 0.5, "core") + _qs(0.5, 1.0),
                [],
                [],
                None,
                0,
                m_e,
                kind="edge",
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
            r_cur_v, recon_v, rad_v = r_base_pb.copy(), [], h0_pb
            for _ in range(m_v):
                q_cb = _qs(0.0, rad_v, "core") + _qs(rad_v, 2.0 * rad_v)
                q_o = _qs(2.0 * rad_v, 4.0 * rad_v)
                a_k = -2.0 * _gmat(q_cb, q_o, pde, param)
                r_cur_v, x2_v = schur_rcip_step(
                    r_cur_v,
                    a_k,
                    -2.0 * _gmat(q_o, q_cb, pde, param),
                    np.eye(n_s, dtype=dtype)
                    - 2.0 * _gmat(q_o, q_o, pde, param, same=True),
                    p_step,
                    pw_step,
                )
                recon_v.append((x2_v, a_k, 2.0 * rad_v, 4.0 * rad_v))
                rad_v *= 2.0
            return _Cluster3DCompression(
                r_cur_v,
                np.eye(n_per, dtype=dtype),
                r_base_pb,
                p_step,
                p_shell,
                pc,
                n_c,
                n_s,
                n_per,
                int(exp_rec_pb[2]) + (m_v + 1) * n_s,
                0,
                _qs(0.0, 0.5, "core") + _qs(0.5, 1.0),
                recon_v,
                [],
                None,
                0,
                m_v,
                pw_step=pw_step,
                pb_tip_h0=h0_pb,
                pb_vertex_expand=exp_rec_pb,
                kind="vertex",
            )

    if cluster.kind == "edge" and (hardened or len(edge_cuts) > 2):
        r_seams = tuple(0.5 * float(fc[1]) for fc in cuts_eff)
        n_edge_deep = max(2, n_sub - round(-math.log2(max(min(r_seams), 1e-6))))
        h0_e = (
            2.0 ** (-n_edge_deep)
            if hardened
            else r_seams[0] * (2.0 ** (-n_edge_deep))
        )
        r_scales = r_seams if hardened else None
        q_cb0 = _qs(0.0, h0_e, "core", cuts_eff, r_scales) + _qs(
            h0_e, 2.0 * h0_e, "shell", cuts_eff, r_scales
        )
        m_base = np.eye(n_per, dtype=dtype) - 2.0 * _gmat(
            q_cb0, q_cb0, pde, param, same=True
        )
        r_base = np.linalg.inv(m_base)
        r_cur, rad = r_base.copy(), h0_e
        recon_e: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        for _ in range(n_edge_deep - 1):
            q_cb = _qs(0.0, rad, "core", cuts_eff, r_scales) + _qs(
                rad, 2.0 * rad, "shell", cuts_eff, r_scales
            )
            q_o = _qs(2.0 * rad, 4.0 * rad, "shell", cuts_eff, r_scales)
            a_k = -2.0 * _gmat(q_cb, q_o, pde, param)
            r_cur, x2 = schur_rcip_step(
                r_cur,
                a_k,
                -2.0 * _gmat(q_o, q_cb, pde, param),
                np.eye(n_s, dtype=dtype)
                - 2.0 * _gmat(q_o, q_o, pde, param, same=True),
                p_step,
                pw_step,
            )
            if hardened:
                recon_e.append((x2, a_k, 2.0 * rad, 4.0 * rad))
            rad *= 2.0
        r_ext, outer_qs, q_out_s, a_ext, x2_e, n_o_tot = _edge_seam_step(
            r_cur, r_seams, cuts_eff
        )
        return _Cluster3DCompression(
            r_ext,
            m_base,
            r_base,
            p_step,
            p_shell,
            pc,
            n_c,
            n_o_tot,
            n_c + n_o_tot,
            n_c + n_edge_deep * n_s + n_o_tot,
            0,
            outer_qs,
            recon_e,
            [],
            None,
            0,
            n_edge_deep - 1,
            pw_step=pw_step,
            kind="edge",
            face_cuts=cuts_eff,
            face_r_scales=r_seams,
            h0_base=h0_e,
            edge_outer_quads_only=q_out_s,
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

    is_scale_inv = cluster.scale_invariant and cluster.kind == "vertex"
    phys_ls = [
        max(
            float(np.linalg.norm(f.flat_geom[1])),
            float(np.linalg.norm(f.flat_geom[2])),
        )
        for f in cluster.faces
        if f.flat_geom is not None
    ]
    phys_l = max(phys_ls) if phys_ls else 0.5
    n_outer_si = (
        0
        if pde == "laplace"
        else max(
            2,
            min(
                n_sub - 1,
                math.ceil(-math.log2(1e-6 / max(param * max(phys_l, 1e-12), 1e-12))),
            ),
        )
    )
    rec = _run_dyadic_vertex_recursion(
        is_scale_inv=is_scale_inv,
        q_cb_fn=lambda r: _qs(0.0, r, "core") + _qs(r, 2.0 * r),
        q_o_fn=_qs,
        gmat_fn=_gmat,
        p_step=p_step,
        pw_step=pw_step,
        n_c=n_c,
        n_s=n_s,
        n_sub_eff=n_sub,
        pde=pde,
        param=param,
        dtype=dtype,
        use_doubling=use_doubling,
        n_outer_scale_inv=n_outer_si,
        l_top_curved=None,
        l_rhs_req=int(l_rhs_exact) if cluster.kind == "vertex" else 0,
    )
    return _Cluster3DCompression(
        rec["r_loc"],
        rec["m_base"],
        rec["r_base"],
        p_step,
        p_shell,
        pc,
        n_c,
        n_s,
        n_per,
        n_fine_cluster,
        rec["n_doubled"],
        _qs(0.0, 0.5, "core") + _qs(0.5, 1.0),
        rec["recon_steps"],
        rec["q_pows"],
        rec["a_lap"],
        rec["n_deep"],
        rec["n_outer"],
        pw_step=pw_step,
        rhs_schur_levels=tuple(rec["rhs_schur_levels"]),
        r_rhs_base=rec["r_rhs_base"],
        r_rhs_rad=rec["r_rhs_rad"],
        kind=cluster.kind,
        face_cuts=cuts_eff,
        h0_base=rec["h0"],
        work_record={
            "n_c": n_c,
            "n_s": n_s,
            "n_schur_steps": rec["n_schur"],
            "n_redheffer_stars": rec["n_stars"],
            "used_redheffer": rec["used_red"],
            "n_seam_outer": 0,
        },
    )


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
) -> _Cluster3DCompression:
    """Compress one 3D cluster with per-face matched cuts and hardened quadrature."""
    return _compress_cluster_3d(
        cluster,
        p_shell=p_shell,
        n_sub=n_sub,
        edge_cuts=default_edge_cuts,
        pde=pde,
        param=param,
        use_doubling=use_doubling,
        p_core=p_core,
        hardened=True,
        face_cuts_override=face_cuts_override,
    )


def _reconstruct_cluster_fine_shells(
    cl: VertexCluster3D,
    comp: _Cluster3DCompression,
    tilde_cluster: np.ndarray,
    r_level_cache: dict[int, np.ndarray] | None = None,
) -> list[tuple[list[tuple[int, float, float, float, float, int]], np.ndarray]]:
    """Reconstruct exact fine-shell densities on a vertex or edge cluster."""
    n_f = len(cl.faces)
    if comp.kind == "smooth":
        return [(comp.outer_quads, comp.r_loc @ tilde_cluster)]

    def _qs(r0: float, r1: float, role: str = "shell") -> list[Any]:
        return _cluster_shell_quads(
            comp.kind,
            n_f,
            r0,
            r1,
            role,
            comp.face_cuts,
            comp.p_shell,
            comp.p_core,
            comp.face_r_scales,
        )

    shells: list[
        tuple[list[tuple[int, float, float, float, float, int]], np.ndarray]
    ] = []
    t_cur = tilde_cluster.copy()
    if comp.kind == "edge":
        assert comp.edge_x2_ext is not None and comp.edge_a_ext is not None
        sig_out = comp.edge_x2_ext @ t_cur
        shells.append((comp.edge_outer_quads_only, sig_out))
        t_cur = comp.p_step @ (t_cur[: comp.n_c] - comp.edge_a_ext @ sig_out)
    for x2, a_k, r_in, r_out in reversed(comp.recon_steps):
        sig_o = x2 @ t_cur
        shells.append((_qs(r_in, r_out), sig_o))
        t_cur = comp.p_step @ t_cur[: comp.n_c] - a_k @ sig_o

    if comp.kind != "edge" and comp.n_deep > 0:
        assert comp.a_lap is not None
        lvl_cache = {} if r_level_cache is None else r_level_cache
        rad = 0.25 * (2.0 ** (-len(comp.recon_steps)))
        for step_i in range(comp.n_deep):
            m_rem = comp.n_deep - step_i
            r_use = lvl_cache.get(m_rem)
            if r_use is None:
                r_use = redheffer_apply_level(m_rem, comp.r_base, comp.q_pows)
                lvl_cache[m_rem] = r_use
            sig_o = (r_use @ t_cur)[comp.n_c :]
            shells.append((_qs(2.0 * rad, 4.0 * rad), sig_o))
            t_cur = comp.p_step @ t_cur[: comp.n_c] - comp.a_lap @ sig_o
            rad *= 0.5
        r_b = 2.0 * rad
    else:
        r_b = comp.h0_base
    sig_base = comp.r_base @ t_cur
    shells.append((_qs(r_b, 2.0 * r_b), sig_base[comp.n_c :]))
    shells.append((_qs(0.0, r_b, "core"), sig_base[: comp.n_c]))
    return shells
