# SPDX-License-Identifier: MIT
"""2D corner recursive RCIP, Redheffer doubling, and close-to-corner evaluation."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.sparse.linalg import gmres

from volumential.fmm.recursive_3d_rcip.primitives import (
    _build_2side_step_ops,
    barycentric_lagrange_matrix,
    dlp_kernel_2d,
    free_space_green_2d,
    gl_panel,
    sinh_quad_1d,
)
from volumential.fmm.recursive_3d_rcip.redheffer import (
    RedhefferScattering,
    build_rcip_redheffer_step,
    redheffer_apply,
    redheffer_fixed_point,
    redheffer_star,
    schur_rcip_step,
)


# ---------------------------------------------------------------------------
# Geometry 1: 2D Corners with Redheffer Doubling & Close-to-Corner Evaluation
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class CornerArm2D:
    """Smooth parametric boundary arm emanating from a 2D corner.

    Parameter ``s`` runs in ``[0, 1]`` with ``s = 0`` at the corner vertex and
    ``s = 1`` at the outer endpoint.

    Parameters:
        eval_fn: Callable ``s -> (pos, normal, speed, curvature)``.
    """

    eval_fn: Callable[
        [np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    ]


@dataclass(frozen=True)
class CornerCluster2D:
    """Two parametric boundary arms meeting at a 2D corner vertex.

    Parameters:
        vertex: Corner coordinates of shape ``(2,)``.
        arm_left: First boundary arm parameterized on ``s in [0, 1]``.
        arm_right: Second boundary arm parameterized on ``s in [0, 1]``.
    """

    vertex: np.ndarray
    arm_left: CornerArm2D
    arm_right: CornerArm2D


@dataclass(frozen=True)
class PolygonCurve2D:
    """Closed piecewise-smooth 2D boundary partitioned into corner clusters.

    Parameters:
        name: Human-readable geometry identifier.
        corners: Tuple of disjoint 2D corner clusters covering the boundary.
        interior_target: Default interior verification point.
        near_corner_target: Default near-corner verification point.
        exterior_source: Default exterior manufactured-solution source point.
    """

    name: str
    corners: tuple[CornerCluster2D, ...]
    interior_target: np.ndarray
    near_corner_target: np.ndarray
    exterior_source: np.ndarray


@dataclass(frozen=True)
class RecursiveRCIP2DResult:
    """Result summary for a 2D recursive RCIP + Redheffer doubling solve.

    Parameters:
        geometry: Geometry name.
        pde: PDE name.
        param: PDE parameter.
        order: Gauss-Legendre order per panel.
        n_sub: Total dyadic refinement depth toward each corner.
        n_coarse: Coarse compressed DOF count used in GMRES.
        n_fine: Equivalent fine dyadically graded DOF count.
        compression_ratio: ``n_fine / n_coarse``.
        n_doubled_levels: Number of deep levels compressed by Redheffer doubling.
        gmres_iters: Number of GMRES iterations on the compressed system.
        setup_time_s: Wall-clock seconds for RCIP setup.
        solve_time_s: Wall-clock seconds for compressed GMRES solve.
        err_interior: Relative potential error at the interior target.
        err_near_corner: Relative potential error at the near-corner target.
        near_corner_distance: Physical distance from the nearest corner vertex.
        tilde_coarse: Smooth transformed coarse density from GMRES.
    """

    geometry: str
    pde: str
    param: float
    order: int
    n_sub: int
    n_coarse: int
    n_fine: int
    compression_ratio: float
    n_doubled_levels: int
    gmres_iters: int
    setup_time_s: float
    solve_time_s: float
    err_interior: float
    err_near_corner: float
    near_corner_distance: float
    tilde_coarse: np.ndarray


def _make_straight_arm(
    start: np.ndarray,
    end: np.ndarray,
    outward_normal: np.ndarray,
) -> CornerArm2D:
    """Create a straight-segment :class:`CornerArm2D` from ``start`` to ``end``."""
    v0 = np.asarray(start, dtype=float)
    dv = np.asarray(end, dtype=float) - v0
    length = float(np.linalg.norm(dv))
    nrm = np.asarray(outward_normal, dtype=float)
    nrm = nrm / float(np.linalg.norm(nrm))

    def _eval(
        s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        pos = v0[None, :] + s[:, None] * dv[None, :]
        normals = np.broadcast_to(nrm[None, :], pos.shape).copy()
        speed = np.full(len(s), length, dtype=float)
        curv = np.zeros(len(s), dtype=float)
        return pos, normals, speed, curv

    return CornerArm2D(eval_fn=_eval)


def _make_arc_arm(
    center: np.ndarray,
    radius: float,
    theta_start: float,
    theta_end: float,
    normal_sign: float,
) -> CornerArm2D:
    """Create a circular-arc :class:`CornerArm2D` on ``[theta_start, theta_end]``."""
    ctr = np.asarray(center, dtype=float)
    dth = theta_end - theta_start
    speed_val = radius * abs(dth)
    curv_val = normal_sign / radius

    def _eval(
        s: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        th = theta_start + s * dth
        ct = np.cos(th)
        st = np.sin(th)
        pos = np.stack([ctr[0] + radius * ct, ctr[1] + radius * st], axis=-1)
        normals = np.stack([normal_sign * ct, normal_sign * st], axis=-1)
        speed = np.full(len(s), speed_val, dtype=float)
        curv = np.full(len(s), curv_val, dtype=float)
        return pos, normals, speed, curv

    return CornerArm2D(eval_fn=_eval)


def _polygon_from_ccw_vertices(
    name: str,
    vertices: Sequence[tuple[float, float]],
    interior_target: tuple[float, float],
    near_corner_target: tuple[float, float],
    exterior_source: tuple[float, float],
) -> PolygonCurve2D:
    """Build a :class:`PolygonCurve2D` from counter-clockwise polygon vertices."""
    verts = [np.array(v, dtype=float) for v in vertices]
    n_v = len(verts)
    corners: list[CornerCluster2D] = []
    for i in range(n_v):
        v_prev = verts[(i - 1) % n_v]
        v_cur = verts[i]
        v_next = verts[(i + 1) % n_v]
        mid_prev = 0.5 * (v_prev + v_cur)
        mid_next = 0.5 * (v_cur + v_next)
        t_prev = v_cur - v_prev
        n_prev = np.array([t_prev[1], -t_prev[0]], dtype=float)
        t_next = v_next - v_cur
        n_next = np.array([t_next[1], -t_next[0]], dtype=float)
        arm_l = _make_straight_arm(v_cur, mid_prev, n_prev)
        arm_r = _make_straight_arm(v_cur, mid_next, n_next)
        corners.append(
            CornerCluster2D(vertex=v_cur, arm_left=arm_l, arm_right=arm_r)
        )
    return PolygonCurve2D(
        name=name,
        corners=tuple(corners),
        interior_target=np.array(interior_target, dtype=float),
        near_corner_target=np.array(near_corner_target, dtype=float),
        exterior_source=np.array(exterior_source, dtype=float),
    )


def make_2d_lshape() -> PolygonCurve2D:
    """Construct the 2D L-shaped domain with a 270-degree re-entrant corner.

    Returns:
        :class:`PolygonCurve2D` instance with near-corner target at
        ``(-1e-6, 1e-6)``.
    """
    return _polygon_from_ccw_vertices(
        name="2d_lshape_270deg",
        vertices=[
            (0.0, 0.0),
            (1.0, 0.0),
            (1.0, 1.0),
            (-1.0, 1.0),
            (-1.0, -1.0),
            (0.0, -1.0),
        ],
        interior_target=(-0.35, 0.40),
        near_corner_target=(-1e-6, 1e-6),
        exterior_source=(0.45, -0.55),
    )


def make_2d_sharp_wedge(angle_deg: float = 20.0) -> PolygonCurve2D:
    """Construct a closed 2D isosceles wedge with a sharp apex at the origin.

    Parameters:
        angle_deg: Interior apex opening angle in degrees (default ``20.0``).

    Returns:
        :class:`PolygonCurve2D` instance with near-corner target at
        ``(1e-6, 0.0)``.
    """
    half = math.radians(0.5 * angle_deg)
    c_h = math.cos(half)
    s_h = math.sin(half)
    return _polygon_from_ccw_vertices(
        name=f"2d_sharp_wedge_{round(angle_deg)}deg",
        vertices=[
            (0.0, 0.0),
            (c_h, -s_h),
            (c_h, s_h),
        ],
        interior_target=(0.55, 0.02),
        near_corner_target=(1e-6, 0.0),
        exterior_source=(-0.35, 0.45),
    )


def make_2d_curved_corner() -> PolygonCurve2D:
    """Construct a closed 2D asymmetric curved lens with two curved corners.

    Returns:
        :class:`PolygonCurve2D` instance with near-corner target at
        ``1e-6`` from ``(0.5, 0.0)``.
    """
    a = 0.5
    h_top = 0.30
    h_bot = 0.18
    r_top = (a * a + h_top * h_top) / (2.0 * h_top)
    yc_top = h_top - r_top
    r_bot = (a * a + h_bot * h_bot) / (2.0 * h_bot)
    yc_bot = r_bot - h_bot

    th_top_r = math.atan2(-yc_top, a)
    th_top_mid = 0.5 * math.pi
    th_top_l = math.pi - th_top_r

    th_bot_r = math.atan2(-yc_bot, a)
    th_bot_mid = -0.5 * math.pi
    th_bot_l = -math.pi - th_bot_r

    c_top = np.array([0.0, yc_top], dtype=float)
    c_bot = np.array([0.0, yc_bot], dtype=float)

    corner_r = CornerCluster2D(
        vertex=np.array([a, 0.0], dtype=float),
        arm_left=_make_arc_arm(c_bot, r_bot, th_bot_r, th_bot_mid, 1.0),
        arm_right=_make_arc_arm(c_top, r_top, th_top_r, th_top_mid, 1.0),
    )
    corner_l = CornerCluster2D(
        vertex=np.array([-a, 0.0], dtype=float),
        arm_left=_make_arc_arm(c_top, r_top, th_top_l, th_top_mid, 1.0),
        arm_right=_make_arc_arm(c_bot, r_bot, th_bot_l, th_bot_mid, 1.0),
    )
    return PolygonCurve2D(
        name="2d_curved_asymmetric_lens",
        corners=(corner_r, corner_l),
        interior_target=np.array([0.05, 0.04], dtype=float),
        near_corner_target=np.array([a - 1e-6, 0.0], dtype=float),
        exterior_source=np.array([0.75, 0.65], dtype=float),
    )


def _eval_corner_shell_2d(
    corner: CornerCluster2D,
    s_a: float,
    s_b: float,
    order: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate positions, normals, arclength weights, and curvatures on a shell."""
    s_pts, w_s = gl_panel(order, s_a, s_b)
    p_l, n_l, sp_l, c_l = corner.arm_left.eval_fn(s_pts)
    p_r, n_r, sp_r, c_r = corner.arm_right.eval_fn(s_pts)
    pos = np.vstack([p_l, p_r])
    nrm = np.vstack([n_l, n_r])
    wts = np.concatenate([w_s * sp_l, w_s * sp_r])
    curv = np.concatenate([c_l, c_r])
    return pos, nrm, wts, curv


def _eval_2d_self_shell_mat(
    corner: CornerCluster2D,
    sa: float,
    sb: float,
    order: int,
    pde: str,
    param: float,
) -> np.ndarray:
    """Evaluate 2D self-shell DLP block with split ``sinh`` for curved kernels."""
    pos, nrm, wts, curv = _eval_corner_shell_2d(corner, sa, sb, order)
    d_mat = (
        dlp_kernel_2d(pos, pos, nrm, pde, param, curvature_diag=curv) * wts[None, :]
    )
    if pde == "laplace" or float(np.max(np.abs(curv))) < 1e-13:
        return d_mat
    s_nodes, _ = gl_panel(order, sa, sb)
    for arm_idx, arm in enumerate((corner.arm_left, corner.arm_right)):
        sl = slice(arm_idx * order, (arm_idx + 1) * order)
        p_t, _, _, _ = arm.eval_fn(s_nodes)
        blk = np.zeros((order, order), dtype=d_mat.dtype)
        n_sp = max(24, order + 8)
        for i, si in enumerate(s_nodes):
            sq_l, wq_l = gl_panel(n_sp, sa, float(si))
            sq_r, wq_r = gl_panel(n_sp, float(si), sb)
            sq = np.concatenate([sq_l, sq_r])
            wq = np.concatenate([wq_l, wq_r])
            p_q, n_q, sp_q, _ = arm.eval_fn(sq)
            kv = dlp_kernel_2d(p_t[i : i + 1], p_q, n_q, pde, param)[0] * (
                sp_q * wq
            )
            l_s = barycentric_lagrange_matrix(s_nodes, sq)
            blk[i] = kv @ l_s
        d_mat[sl, sl] = blk
    return d_mat


@dataclass(frozen=True)
class _Corner2DCompression:
    """Internal compression record for one 2D corner cluster."""

    r_cb: np.ndarray
    m_base: np.ndarray
    r_base: np.ndarray
    outer_steps: list[tuple[np.ndarray, np.ndarray, float, float]]
    q_pows: list[RedhefferScattering]
    a_lap: np.ndarray | None
    n_deep: int
    n_outer: int
    pb_block: Any | None = None
    pb_tip_radius: float = 0.0


def _corner_2d_opening_and_ratio(
    corner: CornerCluster2D,
) -> tuple[float, float]:
    """Return interior opening angle ``omega`` and arm-length ratio ``L_l/L_r``.

    Uses exact local arm tangents at ``s = 0`` so ``arm_right`` (CCW leaving
    side) maps to ``side0`` and ``arm_left`` (CW arriving side) maps to
    ``side1`` with ``aspect_ratio = speed_left / speed_right``.
    """
    eps = 1e-7
    s_probe = np.array([0.0, eps], dtype=float)
    pl, _, spl, _ = corner.arm_left.eval_fn(s_probe)
    pr, _, spr, _ = corner.arm_right.eval_fn(s_probe)
    tl = pl[1] - pl[0]
    tr = pr[1] - pr[0]
    ang_l = math.atan2(float(tl[1]), float(tl[0]))
    ang_r = math.atan2(float(tr[1]), float(tr[0]))
    opening = (ang_l - ang_r) % (2.0 * math.pi)
    if opening <= 0.0 or opening >= 2.0 * math.pi:
        raise ValueError(f"Degenerate 2D corner opening angle {opening}")
    ratio = float(spl[0]) / max(float(spr[0]), 1e-300)
    return float(opening), ratio


def _swap_lr_perm_2d(order: int) -> np.ndarray:
    """Index permutation between ``[C_right, C_left, B_right, B_left]`` and
    ``[C_left, C_right, B_left, B_right]``."""
    return np.concatenate(
        [
            np.arange(order, 2 * order),
            np.arange(0, order),
            np.arange(3 * order, 4 * order),
            np.arange(2 * order, 3 * order),
        ]
    )


def _compress_single_corner_2d_fast(
    corner: CornerCluster2D,
    order: int,
    n_sub: int,
    pde: str,
    param: float,
    use_doubling: bool = True,
    *,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-15,
    outer_shells: int | None = None,
) -> _Corner2DCompression:
    """Compress one 2D corner via Redheffer doubling or a power-band core."""
    if n_sub < 2:
        raise ValueError("n_sub must be >= 2 for buffered-shell RCIP")
    if basis not in ("dyadic_rcip", "power_band"):
        raise ValueError(
            f"basis must be 'dyadic_rcip' or 'power_band', got {basis!r}"
        )
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    p2, pw2 = _build_2side_step_ops(order)
    n_sh = 2 * order

    _, _, _, curv_test = _eval_corner_shell_2d(corner, 0.0, 0.5, order)
    is_straight = float(np.max(np.abs(curv_test))) < 1e-13

    if basis == "power_band":
        from volumential.fmm.corner_power_band import (
            CornerOptions,
            build_power_band_corner_operator,
        )

        opening, ratio_lr = _corner_2d_opening_and_ratio(corner)
        pb_blk = build_power_band_corner_operator(
            opening,
            CornerOptions(
                basis="power_band",
                band=power_band,
                power_tol=power_tol,
                kind="dirichlet",
                n_coarse=order,
                outer_shells=0,
            ),
            panel_ordering="rcip_3d",
            aspect_ratio=ratio_lr,
        )
        perm = _swap_lr_perm_2d(order)
        r_pb = pb_blk.compressed_inverse[np.ix_(perm, perm)].astype(dtype)

        if outer_shells is not None:
            m_outer = max(0, int(outer_shells))
        elif is_straight and pde == "laplace":
            m_outer = 2
        elif is_straight:
            r_split = 4e-7 / max(param, 1e-12)
            m_outer = max(2, min(n_sub - 1, math.ceil(-math.log2(r_split))))
        else:
            m_outer = min(n_sub - 1, 22)

        tip_rad = 2.0 ** (-m_outer)
        r_cb = r_pb.copy()
        outer_steps_pb: list[tuple[np.ndarray, np.ndarray, float, float]] = []
        rad = 0.5 * tip_rad
        for _ in range(m_outer):
            p_c, n_c, w_c, _ = _eval_corner_shell_2d(corner, 0.0, rad, order)
            p_b, n_b, w_b, _ = _eval_corner_shell_2d(
                corner, rad, 2.0 * rad, order
            )
            p_o, n_o, w_o, _ = _eval_corner_shell_2d(
                corner, 2.0 * rad, 4.0 * rad, order
            )
            p_cb = np.vstack([p_c, p_b])
            n_cb = np.vstack([n_c, n_b])
            w_cb = np.concatenate([w_c, w_b])
            k_cb_o = -2.0 * (
                dlp_kernel_2d(p_cb, p_o, n_o, pde, param) * w_o[None, :]
            )
            k_o_cb = -2.0 * (
                dlp_kernel_2d(p_o, p_cb, n_cb, pde, param) * w_cb[None, :]
            )
            d_oo = _eval_2d_self_shell_mat(
                corner, 2.0 * rad, 4.0 * rad, order, pde, param
            )
            m_oo = np.eye(n_sh, dtype=dtype) - 2.0 * d_oo
            r_cb, x2 = schur_rcip_step(r_cb, k_cb_o, k_o_cb, m_oo, p2, pw2)
            outer_steps_pb.append((x2, k_cb_o, 2.0 * rad, 4.0 * rad))
            rad *= 2.0

        return _Corner2DCompression(
            r_cb=r_cb,
            m_base=np.eye(2 * n_sh, dtype=dtype),
            r_base=r_pb,
            outer_steps=outer_steps_pb,
            q_pows=[],
            a_lap=None,
            n_deep=0,
            n_outer=m_outer,
            pb_block=pb_blk,
            pb_tip_radius=tip_rad,
        )

    if use_doubling and is_straight:
        if pde == "laplace":
            n_outer = 0
        else:
            # 2D Yukawa/Helmholtz deviation from Laplace is O((kr)^2 |log(kr)|):
            # at 4*rad*param <= 4e-7, deviation is < 2e-12.
            r_split = 4e-7 / max(param, 1e-12)
            n_outer = max(2, min(n_sub - 1, math.ceil(-math.log2(r_split))))
    else:
        n_outer = n_sub - 1
    n_deep = (n_sub - 1) - n_outer

    h0 = 2.0 ** (-n_sub)
    q_pows: list[RedhefferScattering] = []
    a_lap: np.ndarray | None = None

    if n_deep > 0:
        rad_ref = 0.25
        p_c, n_c, w_c, _ = _eval_corner_shell_2d(corner, 0.0, rad_ref, order)
        p_b, n_b, w_b, _ = _eval_corner_shell_2d(
            corner, rad_ref, 2.0 * rad_ref, order
        )
        p_o, n_o, w_o, _ = _eval_corner_shell_2d(
            corner, 2.0 * rad_ref, 4.0 * rad_ref, order
        )
        d_cc = _eval_2d_self_shell_mat(corner, 0.0, rad_ref, order, "laplace", 0.0)
        d_bb = _eval_2d_self_shell_mat(
            corner, rad_ref, 2.0 * rad_ref, order, "laplace", 0.0
        )
        d_cb = dlp_kernel_2d(p_c, p_b, n_b, "laplace", 0.0) * w_b[None, :]
        d_bc = dlp_kernel_2d(p_b, p_c, n_c, "laplace", 0.0) * w_c[None, :]
        m_base = (
            np.eye(2 * n_sh) - 2.0 * np.block([[d_cc, d_cb], [d_bc, d_bb]])
        ).astype(dtype)
        r_base = np.linalg.inv(m_base)

        p_cb = np.vstack([p_c, p_b])
        n_cb = np.vstack([n_c, n_b])
        w_cb = np.concatenate([w_c, w_b])
        a_lap = (
            -2.0 * (dlp_kernel_2d(p_cb, p_o, n_o, "laplace", 0.0) * w_o[None, :])
        ).astype(dtype)
        b_lap = (
            -2.0 * (dlp_kernel_2d(p_o, p_cb, n_cb, "laplace", 0.0) * w_cb[None, :])
        ).astype(dtype)
        d_oo = _eval_2d_self_shell_mat(
            corner, 2.0 * rad_ref, 4.0 * rad_ref, order, "laplace", 0.0
        )
        m_oo = (np.eye(n_sh) - 2.0 * d_oo).astype(dtype)

        q_step = build_rcip_redheffer_step(a_lap, b_lap, m_oo, p2, pw2)
        max_b = math.floor(math.log2(n_deep)) + 1
        q_pows.append(q_step)
        for _ in range(max_b - 1):
            q_pows.append(redheffer_star(q_pows[-1], q_pows[-1]))

        q_acc: RedhefferScattering | None = None
        k = n_deep
        bit = 0
        while k > 0:
            if k & 1:
                q_acc = (
                    q_pows[bit]
                    if q_acc is None
                    else redheffer_star(q_acc, q_pows[bit])
                )
            k >>= 1
            bit += 1
        assert q_acc is not None
        r_cb = redheffer_apply(q_acc, r_base)
        rad = h0 * (2.0**n_deep)
    else:
        p_c, n_c, w_c, _ = _eval_corner_shell_2d(corner, 0.0, h0, order)
        p_b, n_b, w_b, _ = _eval_corner_shell_2d(corner, h0, 2.0 * h0, order)
        d_cc = _eval_2d_self_shell_mat(corner, 0.0, h0, order, pde, param)
        d_bb = _eval_2d_self_shell_mat(corner, h0, 2.0 * h0, order, pde, param)
        d_cb = dlp_kernel_2d(p_c, p_b, n_b, pde, param) * w_b[None, :]
        d_bc = dlp_kernel_2d(p_b, p_c, n_c, pde, param) * w_c[None, :]
        m_base = np.eye(2 * n_sh, dtype=dtype) - 2.0 * np.block(
            [[d_cc, d_cb], [d_bc, d_bb]]
        )
        r_base = np.linalg.inv(m_base)
        r_cb = r_base.copy()
        rad = h0

    outer_steps: list[tuple[np.ndarray, np.ndarray, float, float]] = []
    for _ in range(n_outer):
        p_c, n_c, w_c, _ = _eval_corner_shell_2d(corner, 0.0, rad, order)
        p_b, n_b, w_b, _ = _eval_corner_shell_2d(corner, rad, 2.0 * rad, order)
        p_o, n_o, w_o, _ = _eval_corner_shell_2d(
            corner, 2.0 * rad, 4.0 * rad, order
        )
        p_cb = np.vstack([p_c, p_b])
        n_cb = np.vstack([n_c, n_b])
        w_cb = np.concatenate([w_c, w_b])
        k_cb_o = -2.0 * (dlp_kernel_2d(p_cb, p_o, n_o, pde, param) * w_o[None, :])
        k_o_cb = -2.0 * (dlp_kernel_2d(p_o, p_cb, n_cb, pde, param) * w_cb[None, :])
        d_oo = _eval_2d_self_shell_mat(
            corner, 2.0 * rad, 4.0 * rad, order, pde, param
        )
        m_oo = np.eye(n_sh, dtype=dtype) - 2.0 * d_oo
        r_cb, x2 = schur_rcip_step(r_cb, k_cb_o, k_o_cb, m_oo, p2, pw2)
        outer_steps.append((x2, k_cb_o, 2.0 * rad, 4.0 * rad))
        rad *= 2.0

    return _Corner2DCompression(
        r_cb=r_cb,
        m_base=m_base,
        r_base=r_base,
        outer_steps=outer_steps,
        q_pows=q_pows,
        a_lap=a_lap,
        n_deep=n_deep,
        n_outer=n_outer,
    )


def _eval_2d_shell_close(
    corner: CornerCluster2D,
    sa: float,
    sb: float,
    sig_sh: np.ndarray,
    order: int,
    targets: np.ndarray,
    pde: str,
    param: float,
) -> np.ndarray:
    """Evaluate 2D DLP contribution of one shell with Newton + split-``sinh``."""
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    u_out = np.zeros(len(targets), dtype=dtype)
    panel_order = len(sig_sh) // 2
    s_nodes, w_s = gl_panel(panel_order, sa, sb)
    du = sb - sa

    for arm_idx, arm in enumerate((corner.arm_left, corner.arm_right)):
        sig_arm = sig_sh[arm_idx * panel_order : (arm_idx + 1) * panel_order]
        pos_s, nrm_s, sp_s, _ = arm.eval_fn(s_nodes)
        p_end, _, _, _ = arm.eval_fn(np.array([sa, sb]))
        panel_len = float(np.sum(w_s * sp_s))
        mid_p = 0.5 * (p_end[0] + p_end[1])
        s_cand = np.concatenate([[sa], s_nodes, [sb]])
        p_cand, _, _, _ = arm.eval_fn(s_cand)

        for it, xt in enumerate(targets):
            dist_est = float(np.linalg.norm(xt - mid_p)) - 0.5 * panel_len
            if dist_est > 1.5 * panel_len:
                kv = dlp_kernel_2d(xt[None, :], pos_s, nrm_s, pde, param)[0]
                u_out[it] += np.sum(kv * sp_s * w_s * sig_arm)
                continue

            idx_min = int(np.argmin(np.linalg.norm(p_cand - xt[None, :], axis=-1)))
            s_cl = float(s_cand[idx_min])
            eps = 1e-6 * du
            for _ in range(10):
                p0, _, _, _ = arm.eval_fn(np.array([s_cl]))
                s_p = min(sb, s_cl + eps)
                s_m = max(sa, s_cl - eps)
                pp, _, _, _ = arm.eval_fn(np.array([s_p]))
                pm, _, _, _ = arm.eval_fn(np.array([s_m]))
                tang = (pp[0] - pm[0]) / max(s_p - s_m, 1e-30)
                denom = float(np.dot(tang, tang))
                if denom < 1e-30:
                    break
                step = float(np.dot(xt - p0[0], tang)) / denom
                s_cl = float(np.clip(s_cl + step, sa, sb))
                if abs(step) < 1e-13 * du:
                    break

            p_cl, _, sp_cl, _ = arm.eval_fn(np.array([s_cl]))
            d_phys = float(np.linalg.norm(xt - p_cl[0]))
            delta_s = max(d_phys / max(float(sp_cl[0]), 1e-12), 1e-14 * du)
            nq = 48 if d_phys < 0.15 * panel_len else 32
            sq, wq = sinh_quad_1d(sa, sb, s_cl, delta_s, nq)
            pq, nq_v, spq, _ = arm.eval_fn(sq)
            l_s = barycentric_lagrange_matrix(s_nodes, sq)
            sig_q = l_s @ sig_arm
            kv = dlp_kernel_2d(xt[None, :], pq, nq_v, pde, param)[0]
            u_out[it] += np.sum(kv * spq * wq * sig_q)
    return u_out


def evaluate_2d_close_potential(
    curve: PolygonCurve2D,
    shell_densities: Sequence[Sequence[tuple[float, float, np.ndarray]]],
    order: int,
    targets: np.ndarray,
    pde: str = "laplace",
    param: float = 0.0,
) -> np.ndarray:
    """Evaluate a 2D double-layer potential at arbitrary close-to-corner targets.

    Applies projected Newton closest-point search and split ``sinh`` barycentric
    quadrature on every fine panel whose distance to a target is less than
    ``1.5`` panel lengths.

    Parameters:
        curve: Closed 2D boundary specification.
        shell_densities: Per-corner list of ``(sa, sb, sigma_shell)`` tuples.
        order: Gauss-Legendre order per panel.
        targets: Target coordinates of shape ``(n_targets, 2)``.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: PDE parameter.

    Returns:
        1D array of evaluated potential values of length ``len(targets)``.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    pts = np.atleast_2d(np.asarray(targets, dtype=float))
    u_out = np.zeros(len(pts), dtype=dtype)
    for corner, shells in zip(curve.corners, shell_densities, strict=True):
        for sa, sb, sig_sh in shells:
            u_out += _eval_2d_shell_close(
                corner, sa, sb, sig_sh, order, pts, pde, param
            )
    return u_out


def solve_2d_corner_recursive_rcip(
    curve: PolygonCurve2D,
    pde: str = "laplace",
    param: float = 0.0,
    order: int = 16,
    n_sub: int = 64,
    use_doubling: bool = True,
    near_corner_target: np.ndarray | None = None,
    rtol: float = 1e-13,
    *,
    basis: str = "dyadic_rcip",
    power_band: tuple[float, float] = (0.5, 50.0),
    power_tol: float = 1e-15,
    outer_shells: int | None = None,
) -> RecursiveRCIP2DResult:
    """Solve a 2D Dirichlet BIE via Redheffer-doubled or power-band RCIP.

    Uses exact Redheffer star-product doubling on scale-invariant straight
    corners (and on deep asymptotic sub-levels of Yukawa/Helmholtz), or
    opt-in ``basis="power_band"`` as the terminal innermost block inside
    ``outer_shells`` dyadic RCIP shells, solving the compressed coarse system
    in GMRES and reconstructing fine shell densities with split-``sinh``
    barycentric evaluation down to :math:`10^{-6} h`.

    Parameters:
        curve: Closed 2D piecewise-smooth boundary specification.
        pde: One of ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
        param: Screening parameter (Yukawa) or wavenumber (Helmholtz).
        order: Gauss-Legendre order per panel.
        n_sub: Total dyadic refinement depth toward each corner (default ``64``).
        use_doubling: If ``True``, accelerate scale-invariant/deep levels via
            Redheffer binary squaring (ignored when ``basis="power_band"``).
        near_corner_target: Optional override for the near-corner evaluation
            point.
        rtol: GMRES relative tolerance.
        basis: Corner basis choice: ``"dyadic_rcip"`` (default) or
            ``"power_band"`` (uses a universal fixed-band-of-powers terminal
            block inside ``outer_shells`` outer dyadic shells).
        power_band: Power range ``(beta_min, beta_max)`` when
            ``basis="power_band"`` (default ``(0.5, 50.0)``).
        power_tol: Truncation tolerance for the power-band basis (default
            ``1e-15``).
        outer_shells: Optional number of outer dyadic shells wrapped around the
            terminal power-band block (defaults to ``2`` for straight Laplace,
            asymptotic cutoff for Yukawa/Helmholtz, and ``16`` for curved
            corners).

    Returns:
        :class:`RecursiveRCIP2DResult` with accuracy, timing, and compression
        metrics.
    """
    dtype = np.complex128 if pde == "helmholtz" else np.float64
    n_corners = len(curve.corners)
    n_sh = 2 * order
    n_c_per = 2 * n_sh
    n_coarse = n_corners * n_c_per
    n_fine = n_corners * (n_sub + 1) * n_sh
    p2, _ = _build_2side_step_ops(order)

    t0 = time.perf_counter()
    comp_list: list[_Corner2DCompression] = []
    coarse_pos: list[np.ndarray] = []
    coarse_nrm: list[np.ndarray] = []
    coarse_wts: list[np.ndarray] = []

    for corner in curve.corners:
        comp = _compress_single_corner_2d_fast(
            corner,
            order,
            n_sub,
            pde,
            param,
            use_doubling=use_doubling,
            basis=basis,
            power_band=power_band,
            power_tol=power_tol,
            outer_shells=outer_shells,
        )
        comp_list.append(comp)
        pc, nc, wc, _ = _eval_corner_shell_2d(corner, 0.0, 0.5, order)
        pb, nb, wb, _ = _eval_corner_shell_2d(corner, 0.5, 1.0, order)
        coarse_pos.append(np.vstack([pc, pb]))
        coarse_nrm.append(np.vstack([nc, nb]))
        coarse_wts.append(np.concatenate([wc, wb]))

    k_circ = np.zeros((n_coarse, n_coarse), dtype=dtype)
    for i in range(n_corners):
        sl_i = slice(i * n_c_per, (i + 1) * n_c_per)
        for j in range(n_corners):
            if i == j:
                continue
            sl_j = slice(j * n_c_per, (j + 1) * n_c_per)
            k_circ[sl_i, sl_j] = -2.0 * (
                dlp_kernel_2d(
                    coarse_pos[i], coarse_pos[j], coarse_nrm[j], pde, param
                )
                * coarse_wts[j][None, :]
            )

    a_comp = np.eye(n_coarse, dtype=dtype)
    for j in range(n_corners):
        sl_j = slice(j * n_c_per, (j + 1) * n_c_per)
        a_comp[:, sl_j] += k_circ[:, sl_j] @ comp_list[j].r_cb
    setup_time = time.perf_counter() - t0

    all_pos = np.vstack(coarse_pos)
    rhs = -2.0 * free_space_green_2d(
        all_pos, curve.exterior_source, pde=pde, param=param
    )

    t1 = time.perf_counter()
    iters = [0]

    def _cb(_: float) -> None:
        iters[0] += 1

    tilde_c, info = gmres(
        a_comp,
        rhs,
        rtol=rtol,
        atol=0.0,
        restart=min(100, n_coarse),
        callback=_cb,
        callback_type="pr_norm",
    )
    if info != 0:
        raise RuntimeError(f"2D recursive RCIP GMRES failed (info={info})")
    solve_time = time.perf_counter() - t1

    x_near = (
        curve.near_corner_target
        if near_corner_target is None
        else np.asarray(near_corner_target, dtype=float)
    )
    targets = np.vstack([curve.interior_target, x_near])
    near_dist = float(
        min(np.linalg.norm(x_near - c.vertex) for c in curve.corners)
    )

    # Downward shell reconstruction (unwinding enough levels past target distance)
    min_s_needed = max(near_dist * 1e-4, 2.0 ** (-n_sub))
    max_unwind_total = min(
        n_sub - 1, max(36, math.ceil(-math.log2(min_s_needed)))
    )
    all_shells: list[list[tuple[float, float, np.ndarray]]] = []

    for idx_c, comp in enumerate(comp_list):
        sl = slice(idx_c * n_c_per, (idx_c + 1) * n_c_per)
        tilde_cur = tilde_c[sl].copy()
        shells_c: list[tuple[float, float, np.ndarray]] = []

        for x2, k_cb_o, sa, sb in reversed(comp.outer_steps):
            sig_o = x2 @ tilde_cur
            shells_c.append((sa, sb, sig_o))
            tilde_cur = p2 @ tilde_cur[:n_sh] - k_cb_o @ sig_o

        if comp.pb_block is not None:
            perm = _swap_lr_perm_2d(order)
            tip_r = comp.pb_tip_radius
            # Expand real and (if complex Helmholtz) imaginary parts cleanly
            if np.iscomplexobj(tilde_cur):
                exp_re = comp.pb_block.expand(
                    tilde_cur[perm].real, corner_radius=tip_r
                )
                exp_im = comp.pb_block.expand(
                    tilde_cur[perm].imag, corner_radius=tip_r
                )
                expanded_pb = [
                    (b0, a0, c0, v0 + 1j * v1)
                    for (b0, a0, c0, v0), (_, _, _, v1) in zip(
                        exp_re, exp_im, strict=True
                    )
                ]
            else:
                expanded_pb = comp.pb_block.expand(
                    tilde_cur[perm], corner_radius=tip_r
                )
            # Pair branch 1 (arm_left, reversed from CCW to ascending s) and
            # branch 0 (arm_right, already ascending s) per radial interval
            ar_pb = float(comp.pb_block.aspect_ratio)
            for idx_p in range(0, len(expanded_pb), 2):
                _, r_lo_l, r_hi_l, v_left_ccw = expanded_pb[idx_p]
                _, r_lo_r, r_hi_r, v_right = expanded_pb[idx_p + 1]
                s_lo = r_lo_r
                s_hi = r_hi_r
                if s_hi <= 1e-16 * tip_r:
                    continue
                # Undo aspect_ratio scaling on branch 1 interval check
                _ = (r_lo_l / ar_pb, r_hi_l / ar_pb)
                sig_pair = np.concatenate([v_left_ccw[::-1], v_right])
                shells_c.append((s_lo, s_hi, sig_pair))
        elif comp.n_deep > 0:
            assert comp.a_lap is not None

            def _get_r(
                m_lvl: int,
                _q_pows: list[RedhefferScattering] = comp.q_pows,
                _r_base: np.ndarray = comp.r_base,
            ) -> np.ndarray:
                if m_lvl == 0:
                    return _r_base
                q_acc: RedhefferScattering | None = None
                kk = m_lvl
                bb = 0
                while kk > 0:
                    if kk & 1:
                        q_acc = (
                            _q_pows[bb]
                            if q_acc is None
                            else redheffer_star(q_acc, _q_pows[bb])
                        )
                    kk >>= 1
                    bb += 1
                assert q_acc is not None
                return redheffer_apply(q_acc, _r_base)

            n_unwind = min(comp.n_deep, max(0, max_unwind_total - comp.n_outer))
            rad = 0.25 * (2.0 ** (-comp.n_outer))
            for step_i in range(n_unwind):
                m_rem = comp.n_deep - step_i
                r_use = _get_r(m_rem)
                sig_o = (r_use @ tilde_cur)[n_sh:]
                shells_c.append((2.0 * rad, 4.0 * rad, sig_o))
                tilde_cur = p2 @ tilde_cur[:n_sh] - comp.a_lap @ sig_o
                rad *= 0.5
            r_rem = _get_r(comp.n_deep - n_unwind)
            sig_rem = r_rem @ tilde_cur
            shells_c.append((2.0 * rad, 4.0 * rad, sig_rem[n_sh:]))
            shells_c.append((0.0, 2.0 * rad, sig_rem[:n_sh]))
        else:
            h0 = 2.0 ** (-n_sub)
            sig_base = np.linalg.solve(comp.m_base, tilde_cur)
            shells_c.append((h0, 2.0 * h0, sig_base[n_sh:]))
            shells_c.append((0.0, h0, sig_base[:n_sh]))
        all_shells.append(shells_c)

    u_num = evaluate_2d_close_potential(
        curve, all_shells, order, targets, pde=pde, param=param
    )
    u_ex = free_space_green_2d(targets, curve.exterior_source, pde=pde, param=param)

    return RecursiveRCIP2DResult(
        geometry=curve.name,
        pde=pde,
        param=float(param),
        order=order,
        n_sub=n_sub,
        n_coarse=n_coarse,
        n_fine=n_fine,
        compression_ratio=float(n_fine) / float(n_coarse),
        n_doubled_levels=max(c.n_deep for c in comp_list),
        gmres_iters=iters[0],
        setup_time_s=setup_time,
        solve_time_s=solve_time,
        err_interior=float(abs(u_num[0] - u_ex[0]) / abs(u_ex[0])),
        err_near_corner=float(abs(u_num[1] - u_ex[1]) / abs(u_ex[1])),
        near_corner_distance=near_dist,
        tilde_coarse=tilde_c,
    )


def benchmark_redheffer_doubling_2d(
    curve: PolygonCurve2D | None = None,
    order: int = 16,
    n_sub: int = 64,
) -> dict[str, float]:
    """Compare Redheffer doubling against explicit level-by-level 2D RCIP.

    Measures wall-clock speedup and relative Frobenius agreement between
    :func:`redheffer_power` and explicit level-by-level Schur recursion on the
    re-entrant corner of ``curve`` (default: 2D L-shape).

    Parameters:
        curve: Optional :class:`PolygonCurve2D` (defaults to
            :func:`make_2d_lshape`).
        order: Gauss-Legendre order per panel.
        n_sub: Number of dyadic refinement levels (default ``64``).

    Returns:
        Dictionary containing ``rel_diff``, ``t_explicit_s``, ``t_doubling_s``,
        ``speedup``, ``fixed_point_squarings``, and ``fixed_point_trans_norm``.
    """
    dom = make_2d_lshape() if curve is None else curve
    corner = dom.corners[0]

    t0 = time.perf_counter()
    c_exp = _compress_single_corner_2d_fast(
        corner, order, n_sub, "laplace", 0.0, use_doubling=False
    )
    t_exp = time.perf_counter() - t0

    t1 = time.perf_counter()
    c_dbl = _compress_single_corner_2d_fast(
        corner, order, n_sub, "laplace", 0.0, use_doubling=True
    )
    t_dbl = time.perf_counter() - t1

    rel_diff = float(
        np.linalg.norm(c_dbl.r_cb - c_exp.r_cb) / np.linalg.norm(c_exp.r_cb)
    )
    _, n_sq, fp_norm = redheffer_fixed_point(
        c_dbl.q_pows[0], r_base=c_dbl.r_base, tol=1e-14
    )
    return {
        "order": float(order),
        "n_sub": float(n_sub),
        "rel_diff": rel_diff,
        "t_explicit_s": t_exp,
        "t_doubling_s": t_dbl,
        "speedup": t_exp / max(t_dbl, 1e-12),
        "fixed_point_squarings": float(n_sq),
        "fixed_point_trans_norm": fp_norm,
    }
