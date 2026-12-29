# SPDX-License-Identifier: MIT
"""RCIP boundary compression and 2D Almansi Green lifting for the L-shape."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import legvander

from volumential.fmm.composite_ls_solver._kernels import (
    QuadraticCoeff,
    _get_gl,
)


def _cauchy_panel_weights_leg(
    z_a: complex,
    z_b: complex,
    z_targets: np.ndarray,
    leg_inv: np.ndarray,
    *,
    is_self: bool = False,
) -> np.ndarray:
    """Helsing-Ojala exact Legendre recurrence for ``int d(zeta)/(zeta - z)``."""
    z_mid = 0.5 * (z_a + z_b)
    z_half = 0.5 * (z_b - z_a)
    t_t = (z_targets - z_mid) / z_half
    n_gl = leg_inv.shape[0]
    q_mat = np.zeros((len(z_targets), n_gl), dtype=np.complex128)
    if is_self:
        t_real = np.real(t_t)
        q_mat[:, 0] = np.log(np.abs((1.0 - t_real) / (1.0 + t_real)))
    else:
        q_mat[:, 0] = np.log((1.0 - t_t) / (-1.0 - t_t))
    if n_gl > 1:
        q_mat[:, 1] = t_t * q_mat[:, 0] + 2.0
    for k in range(1, n_gl - 1):
        q_mat[:, k + 1] = (
            (2 * k + 1) * t_t * q_mat[:, k] - k * q_mat[:, k - 1]
        ) / (k + 1)
    return q_mat @ leg_inv


def _build_dl_block_ho(
    za_t: complex,
    zb_t: complex,
    za_s: complex,
    zb_s: complex,
    xi: np.ndarray,
    wi: np.ndarray,
    leg_inv: np.ndarray,
) -> np.ndarray:
    """Double-layer panel interaction matrix with close-evaluation quadrature."""
    zt = 0.5 * (za_t + zb_t) + 0.5 * (zb_t - za_t) * xi
    z_mid = 0.5 * (za_s + zb_s)
    z_half = 0.5 * (zb_s - za_s)
    t_t = (zt - z_mid) / z_half
    if float(np.min(np.abs(t_t))) < 1.8:
        w_ho = _cauchy_panel_weights_leg(
            za_s, zb_s, zt, leg_inv, is_self=False
        )
        return np.real((-1.0 / (2j * np.pi)) * w_ho)
    zs = z_mid + z_half * xi
    ds = abs(zb_s - za_s)
    t_s = (zb_s - za_s) / ds
    n_s = t_s.imag - 1j * t_s.real
    diff = zt[:, None] - zs[None, :]
    dot = diff.real * n_s.real + diff.imag * n_s.imag
    return (
        (1.0 / (2.0 * np.pi))
        * dot
        / (np.abs(diff) ** 2)
        * (0.5 * ds * wi)[None, :]
    )


def _rcip_corner_operator(
    z_prev: complex,
    z_corner: complex,
    z_next: complex,
    n_sub: int,
    n_gl: int,
) -> tuple[np.ndarray, list[tuple[np.ndarray | None, np.ndarray]]]:
    """Compute Helsing-Ojala RCIP compressed inverse ``R`` and back-factors."""
    xi, wi = _get_gl(n_gl)
    leg_inv = np.linalg.inv(legvander(xi, n_gl - 1))
    p_l = legvander(0.5 * (xi - 1.0), n_gl - 1) @ leg_inv
    p_r = legvander(0.5 * (xi + 1.0), n_gl - 1) @ leg_inv

    prol = np.zeros((4 * n_gl, 2 * n_gl), dtype=np.float64)
    prol[0:n_gl, 0:n_gl] = p_r
    prol[n_gl : 2 * n_gl, n_gl : 2 * n_gl] = p_l
    prol[2 * n_gl : 3 * n_gl, 0:n_gl] = p_l
    prol[3 * n_gl : 4 * n_gl, n_gl : 2 * n_gl] = p_r

    len0 = abs(z_corner - z_prev)
    len1 = abs(z_next - z_corner)
    w_c = np.concatenate([0.5 * len0 * wi, 0.5 * len1 * wi])
    w_f = np.concatenate(
        [
            0.25 * len0 * wi,
            0.25 * len1 * wi,
            0.25 * len0 * wi,
            0.25 * len1 * wi,
        ]
    )
    pw_t = (prol.T * w_f[None, :]) / w_c[:, None]

    mid0 = 0.5 * (z_prev + z_corner)
    mid1 = 0.5 * (z_corner + z_next)
    segs = [
        (mid0, z_corner),
        (z_corner, mid1),
        (z_prev, mid0),
        (mid1, z_next),
    ]
    k4 = np.zeros((4 * n_gl, 4 * n_gl), dtype=np.float64)
    for i in range(4):
        for j in range(4):
            if (i % 2) != (j % 2):
                k4[
                    i * n_gl : (i + 1) * n_gl, j * n_gl : (j + 1) * n_gl
                ] = -2.0 * _build_dl_block_ho(
                    segs[i][0],
                    segs[i][1],
                    segs[j][0],
                    segs[j][1],
                    xi,
                    wi,
                    leg_inv,
                )

    k_io = k4[: 2 * n_gl, 2 * n_gl :]
    k_oi = k4[2 * n_gl :, : 2 * n_gl]
    k_oo = k4[2 * n_gl :, 2 * n_gl :]
    r_mat = np.eye(2 * n_gl, dtype=np.float64)
    back_factors: list[tuple[np.ndarray | None, np.ndarray]] = []
    for lvl in range(n_sub):
        if lvl == 0:
            a_lvl = np.eye(4 * n_gl, dtype=np.float64) + k4
            r_prev_inv = None
        else:
            r_prev_inv = np.linalg.inv(r_mat)
            a_lvl = np.block(
                [[r_prev_inv, k_io], [k_oi, np.eye(2 * n_gl) + k_oo]]
            )
        a_inv_p = np.linalg.solve(a_lvl, prol)
        r_mat = pw_t @ a_inv_p
        back_factors.append((r_prev_inv, a_inv_p))
    return r_mat, back_factors


@dataclass(frozen=True)
class LShapeRCIPBoundary:
    """RCIP-compressed boundary discretization of the 2D 270-degree L-shape.

    The domain is ``[-1, 1]^2 \\ (0, 1)^2`` with reentrant 270-degree corner at
    ``(0, 0)``. Compressed boundary unknowns ``sigma_tilde`` live on the coarse
    panels (``n_coarse_dofs``), while ``reconstruct_mat`` and ``trace_mat`` map
    live ``sigma_tilde`` to the dyadically graded fine panels and holomorphic
    boundary traces ``F = w + i w*`` without solving any fine-grid linear system.
    """

    n_gl: int
    n_coarse_dofs: int
    n_fine_dofs: int
    z_coarse: np.ndarray
    w_coarse: np.ndarray
    n_coarse: np.ndarray
    z_fine: np.ndarray
    w_fine: np.ndarray
    t_fine: np.ndarray
    n_fine: np.ndarray
    fine_panels: tuple[tuple[complex, complex], ...]
    rcip_operator: np.ndarray
    reconstruct_mat: np.ndarray
    trace_mat: np.ndarray
    leg_inv: np.ndarray


_LSHAPE_BDY_CACHE: dict[tuple[int, int, int], LShapeRCIPBoundary] = {}


def build_lshape_rcip_boundary(
    n_gl: int = 16,
    n_sub_reentrant: int = 28,
    n_sub_convex: int = 16,
) -> LShapeRCIPBoundary:
    """Build (and cache) the RCIP-compressed boundary of the 2D L-shape."""
    if n_sub_reentrant < 1 or n_sub_convex < 1:
        raise ValueError(
            "RCIP corner subdivision counts must be >= 1, got "
            f"n_sub_reentrant={n_sub_reentrant}, n_sub_convex={n_sub_convex}"
        )
    key = (n_gl, n_sub_reentrant, n_sub_convex)
    if key in _LSHAPE_BDY_CACHE:
        return _LSHAPE_BDY_CACHE[key]

    xi, wi = _get_gl(n_gl)
    leg_inv = np.linalg.inv(legvander(xi, n_gl - 1))

    verts = [
        1.0 + 0.0j,
        0.0 + 0.0j,  # index 1: reentrant 270-degree corner
        0.0 + 1.0j,
        -1.0 + 1.0j,
        -1.0 - 1.0j,
        1.0 - 1.0j,
    ]
    coarse_panels: list[tuple[complex, complex]] = []
    corner_pairs: list[tuple[int, int]] = []
    idx = 0
    seg_counts = [
        4 if abs(verts[(e + 1) % 6] - verts[e]) > 1.5 else 2 for e in range(6)
    ]
    n_cp = sum(seg_counts)
    for e in range(6):
        v0, v1 = verts[e], verts[(e + 1) % 6]
        n_seg = seg_counts[e]
        corner_pairs.append(((idx - 1) % n_cp, idx))
        for s in range(n_seg):
            coarse_panels.append(
                (
                    v0 + (s / n_seg) * (v1 - v0),
                    v0 + ((s + 1) / n_seg) * (v1 - v0),
                )
            )
        idx += n_seg

    n_c = n_cp * n_gl
    r_reent, bm_reent = _rcip_corner_operator(
        0.5 + 0.0j, 0.0 + 0.0j, 0.0 + 0.5j, n_sub=n_sub_reentrant, n_gl=n_gl
    )
    r_conv, bm_conv = _rcip_corner_operator(
        0.0 + 0.5j, 0.0 + 1.0j, -0.5 + 1.0j, n_sub=n_sub_convex, n_gl=n_gl
    )

    r_global = np.eye(n_c, dtype=np.float64)
    corner_info: dict[
        int, tuple[int, int, list[tuple[np.ndarray | None, np.ndarray]], int]
    ] = {}
    for c_idx, (p_in, p_out) in enumerate(corner_pairs):
        if c_idx == 1:
            r_c, bm, n_sub = r_reent, bm_reent, n_sub_reentrant
        else:
            r_c, bm, n_sub = r_conv, bm_conv, n_sub_convex
        inds = list(range(p_in * n_gl, (p_in + 1) * n_gl)) + list(
            range(p_out * n_gl, (p_out + 1) * n_gl)
        )
        r_global[np.ix_(inds, inds)] = r_c
        corner_info[c_idx] = (p_in, p_out, bm, n_sub)

    z_coarse = np.concatenate(
        [0.5 * (a + b) + 0.5 * (b - a) * xi for a, b in coarse_panels]
    )
    w_coarse = np.concatenate(
        [0.5 * abs(b - a) * wi for a, b in coarse_panels]
    )
    t_coarse = np.concatenate(
        [np.full(n_gl, (b - a) / abs(b - a)) for a, b in coarse_panels]
    )
    n_coarse = np.imag(t_coarse) - 1j * np.real(t_coarse)

    diff_c = z_coarse[:, None] - z_coarse[None, :]
    r2_c = np.abs(diff_c) ** 2
    np.fill_diagonal(r2_c, 1.0)
    k_coarse = (
        -2.0
        * (1.0 / (2.0 * np.pi))
        * (
            np.real(diff_c) * np.real(n_coarse)[None, :]
            + np.imag(diff_c) * np.imag(n_coarse)[None, :]
        )
        / r2_c
        * w_coarse[None, :]
    )
    np.fill_diagonal(k_coarse, 0.0)
    for p_in, p_out in corner_pairs:
        k_coarse[
            p_in * n_gl : (p_in + 1) * n_gl, p_out * n_gl : (p_out + 1) * n_gl
        ] = 0.0
        k_coarse[
            p_out * n_gl : (p_out + 1) * n_gl, p_in * n_gl : (p_in + 1) * n_gl
        ] = 0.0

    rcip_op = np.eye(n_c, dtype=np.float64) + k_coarse @ r_global

    # Assemble linear backward reconstruction matrix B_rcip: (N_f, N_c)
    panel_geom_map: dict[int, list[tuple[complex, complex]]] = {}
    panel_mat_map: dict[int, list[tuple[np.ndarray, list[int]]]] = {}
    for _c_idx, (p_in, p_out, bm, n_sub) in corner_info.items():
        za = coarse_panels[p_in][0]
        zcorn = coarse_panels[p_in][1]
        zb = coarse_panels[p_out][1]
        col_inds = list(range(p_in * n_gl, (p_in + 1) * n_gl)) + list(
            range(p_out * n_gl, (p_out + 1) * n_gl)
        )
        cur_map = np.eye(2 * n_gl, dtype=np.float64)
        in_geom: list[tuple[complex, complex]] = []
        out_geom: list[tuple[complex, complex]] = []
        in_mats: list[tuple[np.ndarray, list[int]]] = []
        out_mats: list[tuple[np.ndarray, list[int]]] = []
        cur_a, cur_b = za, zb
        for lvl in range(n_sub - 1, -1, -1):
            r_prev_inv, a_inv_p = bm[lvl]
            sol_map = a_inv_p @ cur_map
            u_in_map = sol_map[: 2 * n_gl, :]
            sig_out_map = sol_map[2 * n_gl :, :]
            mid_a = 0.5 * (cur_a + zcorn)
            mid_b = 0.5 * (zcorn + cur_b)
            in_geom.append((cur_a, mid_a))
            in_mats.append((sig_out_map[:n_gl, :], col_inds))
            out_geom.append((mid_b, cur_b))
            out_mats.append((sig_out_map[n_gl:, :], col_inds))
            if lvl == 0:
                in_geom.append((mid_a, zcorn))
                in_mats.append((u_in_map[:n_gl, :], col_inds))
                out_geom.append((zcorn, mid_b))
                out_mats.append((u_in_map[n_gl:, :], col_inds))
            else:
                assert r_prev_inv is not None
                cur_map = r_prev_inv @ u_in_map
            cur_a, cur_b = mid_a, mid_b
        panel_geom_map[p_in] = in_geom
        panel_mat_map[p_in] = in_mats
        panel_geom_map[p_out] = out_geom[::-1]
        panel_mat_map[p_out] = out_mats[::-1]

    fine_panels: list[tuple[complex, complex]] = []
    fine_blocks: list[tuple[np.ndarray, list[int]]] = []
    for p, (za, zb) in enumerate(coarse_panels):
        if p in panel_geom_map:
            fine_panels.extend(panel_geom_map[p])
            fine_blocks.extend(panel_mat_map[p])
        else:
            fine_panels.append((za, zb))
            fine_blocks.append(
                (
                    np.eye(n_gl, dtype=np.float64),
                    list(range(p * n_gl, (p + 1) * n_gl)),
                )
            )

    n_f = len(fine_panels) * n_gl
    reconstruct_mat = np.zeros((n_f, n_c), dtype=np.float64)
    for fp_idx, (blk, cols) in enumerate(fine_blocks):
        reconstruct_mat[fp_idx * n_gl : (fp_idx + 1) * n_gl, cols] = blk

    z_fine = np.concatenate(
        [0.5 * (a + b) + 0.5 * (b - a) * xi for a, b in fine_panels]
    )
    w_fine = np.concatenate([0.5 * abs(b - a) * wi for a, b in fine_panels])
    t_fine = np.concatenate(
        [np.full(n_gl, (b - a) / abs(b - a)) for a, b in fine_panels]
    )
    n_fine = np.imag(t_fine) - 1j * np.real(t_fine)

    # Build exact Cauchy boundary trace operator F^- = (-0.5 I + C) @ B_rcip
    # directly into shape (N_f, N_c) in column blocks to keep memory low & fast.
    dz_f = t_fine * w_fine
    diff_f = z_fine[None, :] - z_fine[:, None]
    np.fill_diagonal(diff_f, 1.0)
    c_mat = (-1.0 / (2j * np.pi)) * (dz_f[None, :] / diff_f)
    for j, (za, zb) in enumerate(fine_panels):
        z_mid = 0.5 * (za + zb)
        z_half = 0.5 * (zb - za)
        t_all = (z_fine - z_mid) / z_half
        sl_j = slice(j * n_gl, (j + 1) * n_gl)
        c_mat[sl_j, sl_j] = (-1.0 / (2j * np.pi)) * _cauchy_panel_weights_leg(
            za, zb, z_fine[sl_j], leg_inv, is_self=True
        )
        mask = np.abs(t_all) < 1.8
        mask[sl_j] = False
        idx_close = np.where(mask)[0]
        if len(idx_close) > 0:
            c_mat[idx_close, sl_j] = (
                -1.0 / (2j * np.pi)
            ) * _cauchy_panel_weights_leg(
                za, zb, z_fine[idx_close], leg_inv, is_self=False
            )

    trace_mat = -0.5 * reconstruct_mat + c_mat @ reconstruct_mat

    bdy = LShapeRCIPBoundary(
        n_gl=n_gl,
        n_coarse_dofs=n_c,
        n_fine_dofs=n_f,
        z_coarse=z_coarse,
        w_coarse=w_coarse,
        n_coarse=n_coarse,
        z_fine=z_fine,
        w_fine=w_fine,
        t_fine=t_fine,
        n_fine=n_fine,
        fine_panels=tuple(fine_panels),
        rcip_operator=rcip_op,
        reconstruct_mat=reconstruct_mat,
        trace_mat=trace_mat,
        leg_inv=leg_inv,
    )
    _LSHAPE_BDY_CACHE[key] = bdy
    return bdy


def _eval_lshape_dl_potential(
    bdy: LShapeRCIPBoundary,
    z_targets: np.ndarray,
    sigma_fine: np.ndarray,
) -> np.ndarray:
    """Evaluate double-layer potential ``w = D[sigma]`` at interior targets."""
    dz_f = bdy.t_fine * bdy.w_fine
    val = np.real(
        (-1.0 / (2j * np.pi))
        * (
            (dz_f[None, :] / (bdy.z_fine[None, :] - z_targets[:, None]))
            @ sigma_fine
        )
    )
    n_gl = bdy.n_gl
    for j, (za, zb) in enumerate(bdy.fine_panels):
        z_mid = 0.5 * (za + zb)
        z_half = 0.5 * (zb - za)
        t_all = (z_targets - z_mid) / z_half
        idx_c = np.where(np.abs(t_all) < 1.8)[0]
        if len(idx_c) > 0:
            sl_j = slice(j * n_gl, (j + 1) * n_gl)
            w_gl = dz_f[None, sl_j] / (
                bdy.z_fine[None, sl_j] - z_targets[idx_c, None]
            )
            w_ho = _cauchy_panel_weights_leg(
                za, zb, z_targets[idx_c], bdy.leg_inv, is_self=False
            )
            val[idx_c] += np.real(
                (-1.0 / (2j * np.pi)) * ((w_ho - w_gl) @ sigma_fine[sl_j])
            )
    return val


def _almansi_2d_grad_kernels(
    dx: np.ndarray,
    dy: np.ndarray,
    a0: np.ndarray,
    a1x: np.ndarray,
    a1y: np.ndarray,
    a2: float,
    level: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``grad_y K_c^(level)(x, y)`` for 2D Laplace Almansi peeling."""
    r2 = dx * dx + dy * dy
    r2_safe = np.maximum(r2, 1e-300)
    logr = 0.5 * np.log(r2_safe)

    if level == 1:
        c_h = (2.0 * logr - 1.0) / (8.0 * np.pi)
        gh_x = dx * c_h
        gh_y = dy * c_h

        f_lin = r2 * (-4.0 * logr + 3.0) / (64.0 * np.pi)
        df_lin_r = (-4.0 * logr + 1.0) / (32.0 * np.pi)
        gkx_x = -(f_lin + dx * dx * df_lin_r)
        gkx_y = -(dx * dy * df_lin_r)
        gky_x = gkx_y
        gky_y = -(f_lin + dy * dy * df_lin_r)

        c_iso = -r2 * (-4.0 * logr + 1.0) / (32.0 * np.pi)
        giso_x = dx * c_iso
        giso_y = dy * c_iso
    elif level == 2:
        c_h = r2 * (4.0 * logr - 5.0) / (128.0 * np.pi)
        gh_x = dx * c_h
        gh_y = dy * c_h

        f_lin = (r2 * r2) * (-12.0 * logr + 17.0) / (2304.0 * np.pi)
        df_lin_r = r2 * (-6.0 * logr + 7.0) / (288.0 * np.pi)
        gkx_x = -(f_lin + dx * dx * df_lin_r)
        gkx_y = -(dx * dy * df_lin_r)
        gky_x = gkx_y
        gky_y = -(f_lin + dy * dy * df_lin_r)

        c_iso = -(r2 * r2) * (-6.0 * logr + 7.0) / (288.0 * np.pi)
        giso_x = dx * c_iso
        giso_y = dy * c_iso
    else:
        raise ValueError(f"level must be 1 or 2, got {level}")

    gx = a0 * gh_x + a1x * gkx_x + a1y * gky_x + a2 * giso_x
    gy = a0 * gh_y + a1x * gkx_y + a1y * gky_y + a2 * giso_y
    zero_mask = r2 < 1e-28
    if np.any(zero_mask):
        gx = np.where(zero_mask, 0.0, gx)
        gy = np.where(zero_mask, 0.0, gy)
    return gx, gy


def _eval_almansi_panel_close(
    za: complex,
    zb: complex,
    x_t: np.ndarray,
    y_t: np.ndarray,
    coeff: QuadraticCoeff,
    leg_inv: np.ndarray,
    *,
    level: int = 1,
    n_q: int = 16,
) -> tuple[np.ndarray, np.ndarray]:
    """Cubic-graded split-panel quadrature for near/on-panel Almansi lifting.

    Eliminates the ``r log r`` weak singularity for targets lying on or near
    panel ``[za, zb]`` to 15-digit precision.
    """
    z_mid = 0.5 * (za + zb)
    z_half = 0.5 * (zb - za)
    ds_half = abs(z_half)
    t_dir = (zb - za) / abs(zb - za)
    n_dir = t_dir.imag - 1j * t_dir.real
    z_t = x_t + 1j * y_t
    t_proj = np.clip(np.real((z_t - z_mid) / z_half), -1.0, 1.0)

    xi_q, wi_q = _get_gl(n_q)
    u_q = 0.5 * (xi_q + 1.0)
    w_q = 0.5 * wi_q
    s_g = u_q**3
    ws_g = 3.0 * (u_q * u_q) * w_q

    n_tgt = len(x_t)
    n_gl = leg_inv.shape[0]
    mw_out = np.zeros((n_tgt, n_gl), dtype=np.float64)
    ms_out = np.zeros((n_tgt, n_gl), dtype=np.float64)

    a0 = coeff.eval_2d(x_t, y_t)
    a1x = -(coeff.c1[0] + 2.0 * coeff.c2 * x_t)
    a1y = -(coeff.c1[1] + 2.0 * coeff.c2 * y_t)
    a2 = coeff.c2

    for side in (-1.0, 1.0):
        len_s = (1.0 + t_proj) if side < 0.0 else (1.0 - t_proj)
        active = len_s > 1e-15
        if not np.any(active):
            continue
        la = len_s[active, None]
        tpa = t_proj[active, None]
        t_val = tpa + side * la * s_g[None, :]
        w_val = (la * ds_half) * ws_g[None, :]
        z_y = z_mid + z_half * t_val
        dx = x_t[active, None] - z_y.real
        dy = y_t[active, None] - z_y.imag
        gx, gy = _almansi_2d_grad_kernels(
            dx,
            dy,
            a0[active, None],
            a1x[active, None],
            a1y[active, None],
            a2,
            level=level,
        )
        dn = (gx * n_dir.real + gy * n_dir.imag) * w_val
        dt = (gx * t_dir.real + gy * t_dir.imag) * w_val
        p_t = np.empty((t_val.shape[0], n_q, n_gl), dtype=np.float64)
        p_t[:, :, 0] = 1.0
        if n_gl > 1:
            p_t[:, :, 1] = t_val
        for k in range(1, n_gl - 1):
            p_t[:, :, k + 1] = (
                (2 * k + 1) * t_val * p_t[:, :, k] - k * p_t[:, :, k - 1]
            ) / (k + 1)
        mw_out[active] += np.einsum("mq,mqk->mk", dn, p_t) @ leg_inv
        ms_out[active] += np.einsum("mq,mqk->mk", dt, p_t) @ leg_inv
    return mw_out, ms_out


def _build_lshape_almansi_lift_matrices(
    bdy: LShapeRCIPBoundary,
    x_tgt: np.ndarray,
    y_tgt: np.ndarray,
    coeff: QuadraticCoeff,
    *,
    level: int = 1,
    patch_close: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Build boundary-to-target Almansi Green-lift matrices ``(M_w, M_wstar)``."""
    xf = np.real(bdy.z_fine)[None, :]
    yf = np.imag(bdy.z_fine)[None, :]
    dx = x_tgt[:, None] - xf
    dy = y_tgt[:, None] - yf

    a0 = coeff.eval_2d(x_tgt, y_tgt)[:, None]
    a1x = -(coeff.c1[0] + 2.0 * coeff.c2 * x_tgt)[:, None]
    a1y = -(coeff.c1[1] + 2.0 * coeff.c2 * y_tgt)[:, None]
    gx, gy = _almansi_2d_grad_kernels(
        dx, dy, a0, a1x, a1y, coeff.c2, level=level
    )

    nfx = np.real(bdy.n_fine)[None, :]
    nfy = np.imag(bdy.n_fine)[None, :]
    tfx = np.real(bdy.t_fine)[None, :]
    tfy = np.imag(bdy.t_fine)[None, :]
    wf = bdy.w_fine[None, :]

    m_w = wf * (gx * nfx + gy * nfy)
    m_wstar = wf * (gx * tfx + gy * tfy)

    if patch_close:
        z_tgt = x_tgt + 1j * y_tgt
        n_gl = bdy.n_gl
        for j, (za, zb) in enumerate(bdy.fine_panels):
            z_mid = 0.5 * (za + zb)
            z_half = 0.5 * (zb - za)
            idx_c = np.where(np.abs((z_tgt - z_mid) / z_half) < 1.6)[0]
            if len(idx_c) > 0:
                sl_j = slice(j * n_gl, (j + 1) * n_gl)
                mw_c, ms_c = _eval_almansi_panel_close(
                    za,
                    zb,
                    x_tgt[idx_c],
                    y_tgt[idx_c],
                    coeff,
                    bdy.leg_inv,
                    level=level,
                )
                m_w[idx_c, sl_j] = mw_c
                m_wstar[idx_c, sl_j] = ms_c

    return m_w, m_wstar

