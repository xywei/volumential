# SPDX-License-Identifier: MIT
"""Closest-point surface projection (toroidal Newton and KKT) and validation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm.cutcell_high_order_bvp._basis import (
    _orthonormal_frame_from_normal,
)
from volumential.fmm.cutcell_high_order_bvp.domains import (
    SmoothDomain3D,
    _eval_torus_surface,
    _eval_torus_surface_scalar_deriv2,
    _verify_analytic_geometry,
)


if TYPE_CHECKING:
    from collections.abc import Callable

@lru_cache(maxsize=32)
def _torus_coarse_seed_grid(
    major_radius: float,
    minor_radius: float,
    wave_amp: float,
    m: int,
    n: int,
    center: tuple[float, float, float],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return cached coarse surface sample grid for wavy-torus global seeding."""
    n_phi = max(24, 6 * abs(int(m)))
    n_th = max(16, 6 * abs(int(n)))
    p_1d = (np.arange(n_phi, dtype=np.float64) + 0.5) * (2.0 * math.pi / n_phi)
    t_1d = (np.arange(n_th, dtype=np.float64) + 0.5) * (2.0 * math.pi / n_th)
    pp, tt = np.meshgrid(p_1d, t_1d, indexing="ij")
    pf = pp.ravel()
    tf = tt.ravel()
    ctr = np.asarray(center, dtype=np.float64)
    pts, _, _, _, _ = _eval_torus_surface(
        pf, tf, major_radius, minor_radius, wave_amp, m, n, ctr
    )
    pts.setflags(write=False)
    pf.setflags(write=False)
    tf.setflags(write=False)
    return pts, pf, tf


_FP64_UNIT_ROUNDOFF: float = 2.0**-53


def _sqdist_rounding_tolerance(q_old: float, coord_scale: float) -> float:
    """Return FP64 rounding-aware upper bound ``eps_q`` on squared distance."""
    u = _FP64_UNIT_ROUNDOFF
    eta_x = 16.0 * u * max(float(coord_scale), 1e-30)
    s = math.sqrt(max(float(q_old), 0.0)) * (1.0 + 4.0 * u) + eta_x
    return 2.02 * (
        2.0 * eta_x * s + eta_x * eta_x + 6.0 * u * (s + eta_x) ** 2
    )


def _solve_2x2_abs_eig_step(
    h11: float,
    h12: float,
    h22: float,
    g1: float,
    g2: float,
    floor_ev: float,
) -> tuple[float, float]:
    """Solve regularized 2x2 Newton system using absolute-eigenvalue Hessian."""
    h_mat = np.array([[h11, h12], [h12, h22]], dtype=np.float64)
    eigvals, eigvecs = np.linalg.eigh(h_mat)
    abs_eigs = np.maximum(np.abs(eigvals), max(floor_ev, 1e-30))
    rhs = np.array([-g1, -g2], dtype=np.float64)
    step = eigvecs @ ((eigvecs.T @ rhs) / abs_eigs)
    return float(step[0]), float(step[1])


def _refine_torus_newton_2d(
    target: np.ndarray,
    phi_init: float,
    theta_init: float,
    major_radius: float,
    minor_radius: float,
    wave_amp: float,
    m: int,
    n: int,
    center: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, float, float, float]:
    """Run safeguarded 2D Newton minimization for ``||p(phi, theta) - x||^2``."""
    two_pi = 2.0 * math.pi
    ps = float(phi_init) % two_pi
    ts = float(theta_init) % two_pi

    pt, nrm, tp, tt, tpp, tpt, ttt = _eval_torus_surface_scalar_deriv2(
        ps, ts, major_radius, minor_radius, wave_amp, m, n, center
    )
    res = pt - target
    q_cur = float(np.dot(res, res))

    def _tang_miss(r_vec: np.ndarray, n_vec: np.ndarray) -> float:
        r_tan = r_vec - float(np.dot(r_vec, n_vec)) * n_vec
        return float(np.linalg.norm(r_tan))

    for _ in range(24):
        g1 = float(np.dot(res, tp))
        g2 = float(np.dot(res, tt))
        g11 = float(np.dot(tp, tp))
        g22 = float(np.dot(tt, tt))
        dist = math.sqrt(max(q_cur, 0.0))
        grad_rel = abs(g1) / max(math.sqrt(g11), 1e-30) + abs(g2) / max(
            math.sqrt(g22), 1e-30
        )
        coord_s = max(
            float(np.linalg.norm(pt)),
            float(np.linalg.norm(target)),
            abs(major_radius),
        )
        if grad_rel <= 1e-14 * dist + 1e-15 * coord_s:
            break

        h11 = g11 + float(np.dot(res, tpp))
        h12 = float(np.dot(tp, tt)) + float(np.dot(res, tpt))
        h22 = g22 + float(np.dot(res, ttt))

        # Ensure SPD Hessian via minimal spectral shift
        trace_g = max(g11 + g22, 1e-30)
        lam_min = 0.5 * ((h11 + h22) - math.hypot(h11 - h22, 2.0 * h12))
        floor_ev = 1e-12 * trace_g
        if lam_min < floor_ev:
            shift = (floor_ev - lam_min) + 1e-6 * trace_g
            h11 += shift
            h22 += shift

        det = h11 * h22 - h12 * h12
        if det <= 1e-30 * trace_g * trace_g:
            dp = -g1 / max(g11, 1e-30)
            dt = -g2 / max(g22, 1e-30)
        else:
            dp = -(h22 * g1 - h12 * g2) / det
            dt = -(-h12 * g1 + h11 * g2) / det

        # Trust-region step cap to stay within local basin
        max_step = max(abs(dp), abs(dt))
        if max_step > 0.5:
            scale_step = 0.5 / max_step
            dp *= scale_step
            dt *= scale_step

        slope = g1 * dp + g2 * dt
        if slope >= 0.0:
            dp = -g1 / max(g11, 1e-30)
            dt = -g2 / max(g22, 1e-30)
            max_step = max(abs(dp), abs(dt))
            if max_step > 0.25:
                scale_step = 0.25 / max_step
                dp *= scale_step
                dt *= scale_step
            slope = g1 * dp + g2 * dt

        eps_q = _sqdist_rounding_tolerance(q_cur, coord_s)
        alpha = 1.0
        accepted = False
        for _ in range(14):
            ps_try = (ps + alpha * dp) % two_pi
            ts_try = (ts + alpha * dt) % two_pi
            pt_t, nrm_t, tp_t, tt_t, tpp_t, tpt_t, ttt_t = (
                _eval_torus_surface_scalar_deriv2(
                    ps_try,
                    ts_try,
                    major_radius,
                    minor_radius,
                    wave_amp,
                    m,
                    n,
                    center,
                )
            )
            res_t = pt_t - target
            q_t = float(np.dot(res_t, res_t))
            g1_t = float(np.dot(res_t, tp_t))
            g2_t = float(np.dot(res_t, tt_t))
            grad_rel_t = abs(g1_t) / max(
                float(np.linalg.norm(tp_t)), 1e-30
            ) + abs(g2_t) / max(float(np.linalg.norm(tt_t)), 1e-30)
            # Rounding-aware acceptance: never refuse a final stationarity step
            # whose squared-distance delta lies within FP64 rounding noise eps_q.
            q_ok = q_t <= q_cur + 2e-4 * alpha * slope or q_t < q_cur
            stat_ok = grad_rel_t < grad_rel and q_t <= q_cur + eps_q
            if q_ok or stat_ok:
                ps, ts = ps_try, ts_try
                pt, nrm, tp, tt, tpp, tpt, ttt = (
                    pt_t,
                    nrm_t,
                    tp_t,
                    tt_t,
                    tpp_t,
                    tpt_t,
                    ttt_t,
                )
                res, q_cur = res_t, q_t
                accepted = True
                break
            alpha *= 0.5

        if not accepted or alpha * (abs(dp) + abs(dt)) < 1e-15:
            break

    # Post-convergence tangential miss check + absolute-eigenvalue Hessian fallback
    dist = math.sqrt(max(q_cur, 0.0))
    coord_s = max(
        float(np.linalg.norm(pt)),
        float(np.linalg.norm(target)),
        abs(major_radius),
    )
    cur_miss = _tang_miss(res, nrm)
    if cur_miss > 1e-13 * dist + 1e-14 * coord_s:
        for _ in range(12):
            g1 = float(np.dot(res, tp))
            g2 = float(np.dot(res, tt))
            g11 = float(np.dot(tp, tp))
            g22 = float(np.dot(tt, tt))
            h11 = g11 + float(np.dot(res, tpp))
            h12 = float(np.dot(tp, tt)) + float(np.dot(res, tpt))
            h22 = g22 + float(np.dot(res, ttt))
            trace_g = max(g11 + g22, 1e-30)
            dp, dt = _solve_2x2_abs_eig_step(
                h11, h12, h22, g1, g2, 1e-12 * trace_g
            )
            max_step = max(abs(dp), abs(dt))
            if max_step > 0.25:
                scale_step = 0.25 / max_step
                dp *= scale_step
                dt *= scale_step

            eps_q = _sqdist_rounding_tolerance(q_cur, coord_s)
            alpha = 1.0
            accepted = False
            for _ in range(12):
                ps_try = (ps + alpha * dp) % two_pi
                ts_try = (ts + alpha * dt) % two_pi
                pt_t, nrm_t, tp_t, tt_t, tpp_t, tpt_t, ttt_t = (
                    _eval_torus_surface_scalar_deriv2(
                        ps_try,
                        ts_try,
                        major_radius,
                        minor_radius,
                        wave_amp,
                        m,
                        n,
                        center,
                    )
                )
                res_t = pt_t - target
                q_t = float(np.dot(res_t, res_t))
                miss_t = _tang_miss(res_t, nrm_t)
                if miss_t < cur_miss and q_t <= q_cur + eps_q:
                    ps, ts = ps_try, ts_try
                    pt, nrm, tp, tt, tpp, tpt, ttt = (
                        pt_t,
                        nrm_t,
                        tp_t,
                        tt_t,
                        tpp_t,
                        tpt_t,
                        ttt_t,
                    )
                    res, q_cur, cur_miss = res_t, q_t, miss_t
                    dist = math.sqrt(max(q_cur, 0.0))
                    coord_s = max(
                        float(np.linalg.norm(pt)),
                        float(np.linalg.norm(target)),
                        abs(major_radius),
                    )
                    accepted = True
                    break
                alpha *= 0.5

            if not accepted or cur_miss <= 1e-13 * dist + 1e-14 * coord_s:
                break

    return pt, nrm, ps, ts, math.sqrt(max(q_cur, 0.0))


def _project_torus_closest_point(
    target: np.ndarray,
    major_radius: float,
    minor_radius: float,
    wave_amp: float,
    m: int,
    n: int,
    center: np.ndarray,
    *,
    seed_pts: np.ndarray | None = None,
    seed_phi: np.ndarray | None = None,
    seed_theta: np.ndarray | None = None,
    tie_break_point: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """Find globally closest surface point on a torus or wavy torus."""
    two_pi = 2.0 * math.pi
    rel = target - center
    rho = math.hypot(float(rel[0]), float(rel[1]))
    if rho > 1e-14 * major_radius:
        phi_a = math.atan2(float(rel[1]), float(rel[0])) % two_pi
    elif tie_break_point is not None:
        tb = tie_break_point - center
        if math.hypot(float(tb[0]), float(tb[1])) > 1e-14 * major_radius:
            phi_a = math.atan2(float(tb[1]), float(tb[0])) % two_pi
        else:
            phi_a = 0.0
    else:
        phi_a = 0.0

    xi = rho - major_radius
    r_tube = math.hypot(xi, float(rel[2]))
    if r_tube > 1e-14 * minor_radius:
        th_a = math.atan2(float(rel[2]), xi) % two_pi
    elif tie_break_point is not None:
        tb = tie_break_point - center
        tb_rho = math.hypot(float(tb[0]), float(tb[1]))
        tb_xi = tb_rho - major_radius
        if math.hypot(tb_xi, float(tb[2])) > 1e-14 * minor_radius:
            th_a = math.atan2(float(tb[2]), tb_xi) % two_pi
        else:
            th_a = 0.0
    else:
        th_a = 0.0

    if wave_amp == 0.0:
        cp, sp = math.cos(phi_a), math.sin(phi_a)
        ct, st = math.cos(th_a), math.sin(th_a)
        rho_s = major_radius + minor_radius * ct
        pt = np.array(
            [
                float(center[0]) + rho_s * cp,
                float(center[1]) + rho_s * sp,
                float(center[2]) + minor_radius * st,
            ],
            dtype=np.float64,
        )
        nrm = np.array([ct * cp, ct * sp, st], dtype=np.float64)
        return pt, nrm, phi_a, th_a

    # Wavy torus: combine coarse global seed + analytic smooth-torus seed
    if seed_pts is not None and seed_phi is not None and seed_theta is not None:
        s_pts, s_phi, s_th = seed_pts, seed_phi, seed_theta
    else:
        c_tup = (float(center[0]), float(center[1]), float(center[2]))
        s_pts, s_phi, s_th = _torus_coarse_seed_grid(
            major_radius, minor_radius, wave_amp, m, n, c_tup
        )

    d2_grid = np.sum((s_pts - target[None, :]) ** 2, axis=1)
    idx0 = int(np.argmin(d2_grid))
    phi_g = float(s_phi[idx0]) % two_pi
    th_g = float(s_th[idx0]) % two_pi

    best_pt, best_nrm, best_p, best_t, best_d = _refine_torus_newton_2d(
        target, phi_g, th_g, major_radius, minor_radius, wave_amp, m, n, center
    )

    def _ang_dist(a: float, b: float) -> float:
        delta = abs(a - b) % two_pi
        return min(delta, two_pi - delta)

    if _ang_dist(phi_a, best_p) + _ang_dist(th_a, best_t) > 0.25:
        cand_pt, cand_nrm, cand_p, cand_t, cand_d = _refine_torus_newton_2d(
            target, phi_a, th_a, major_radius, minor_radius, wave_amp, m, n, center
        )
        if cand_d < best_d:
            best_pt, best_nrm, best_p, best_t, best_d = (
                cand_pt,
                cand_nrm,
                cand_p,
                cand_t,
                cand_d,
            )

    return best_pt, best_nrm, best_p, best_t


# }}}


# {{{ Standalone closest-point / foot-point validation


@lru_cache(maxsize=32)
def _sample_surface_param_cached(
    surf_param: Callable[
        [np.ndarray, np.ndarray],
        tuple[np.ndarray, np.ndarray, np.ndarray],
    ],
    n_per_axis: int,
) -> np.ndarray:
    """Return cached ``(n_per_axis**2, 3)`` reference nodes from parametrization."""
    t_1d = (np.arange(int(n_per_axis), dtype=np.float64) + 0.5) / float(n_per_axis)
    uu, vv = np.meshgrid(t_1d, t_1d, indexing="ij")
    pts, _, _ = surf_param(uu.ravel(), vv.ravel())
    arr = np.asarray(pts, dtype=np.float64).copy()
    arr.setflags(write=False)
    return arr


@dataclass(frozen=True)
class ClosestPointValidationReport:
    """Structured diagnostic report for closest-point / foot-point validation.

    Args:
        valid: ``True`` if and only if every enabled check passed for all targets.
        n_targets: Total number of target/foot-point pairs validated.
        on_surface_ok: ``True`` if every foot point satisfies the on-surface
            level-set residual (and optional parametric consistency) tolerance.
        orthogonality_ok: ``True`` if every non-coincident smooth surface foot
            point satisfies stationarity / normal alignment.
        global_min_ok: ``True`` if every foot point passes the global-minimum
            distance sanity check against reference surface nodes (or ``True``
            when no surface nodes are supplied and sampling is unavailable or
            disabled).
        sign_ok: ``True`` if every non-boundary target satisfies outward-normal
            inside/outside sign consistency (and optional normal alignment).
        global_min_checked: ``True`` if the global-minimum check was executed.
        max_surface_residual: Maximum normalized on-surface residual
            ``|phi(x*)| / max(||grad_phi(x*)||, 1e-30)``.
        max_phi_residual: Maximum raw ``|phi(x*)|`` across foot points.
        max_parametric_residual: Maximum ``||x* - S(u, v)||`` when
            ``parametric_uv`` is supplied (``0.0`` otherwise).
        max_orthogonality_residual: Maximum relative tangential residual
            ``||(x - x*)_tan|| / ||x - x*||`` over targets with
            ``||x - x*|| > dist_eps``.
        max_global_excess: Maximum positive relative excess of ``||x - x*||``
            above the nearest reference surface node distance.
        max_sign_violation: Maximum positive inside/outside sign-consistency
            violation ratio across non-boundary targets.
        failing_indices: Sorted tuple of target indices failing any check.
        surface_failing_indices: Tuple of indices failing the on-surface check.
        orthogonality_failing_indices: Tuple of indices failing stationarity.
        global_min_failing_indices: Tuple of indices failing global-min sanity.
        sign_failing_indices: Tuple of indices failing sign consistency.
        message: Human-readable status or diagnostic failure summary.
    """

    valid: bool
    n_targets: int
    on_surface_ok: bool
    orthogonality_ok: bool
    global_min_ok: bool
    sign_ok: bool
    global_min_checked: bool
    max_surface_residual: float
    max_phi_residual: float
    max_parametric_residual: float
    max_orthogonality_residual: float
    max_global_excess: float
    max_sign_violation: float
    failing_indices: tuple[int, ...]
    surface_failing_indices: tuple[int, ...]
    orthogonality_failing_indices: tuple[int, ...]
    global_min_failing_indices: tuple[int, ...]
    sign_failing_indices: tuple[int, ...]
    message: str


def _as_points_3d(arr: np.ndarray, name: str) -> np.ndarray:
    """Convert a ``(3,)`` or ``(n, 3)`` array-like input to a 2D float64 array."""
    pts = np.asarray(arr, dtype=np.float64)
    if pts.ndim == 1:
        if pts.shape[0] != 3:
            raise ValueError(
                f"{name} must have shape (3,) or (n, 3); got {pts.shape}"
            )
        return pts[None, :]
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"{name} must have shape (3,) or (n, 3); got {pts.shape}")
    return pts


def validate_closest_points(
    targets: np.ndarray,
    foot_points: np.ndarray,
    domain: SmoothDomain3D,
    *,
    normals: np.ndarray | None = None,
    surface_nodes: np.ndarray | None = None,
    parametric_uv: np.ndarray | None = None,
    sample_surface_if_missing: bool = True,
    n_surface_samples_per_axis: int = 24,
    tol_surf: float = 1e-10,
    tol_orth: float = 1e-10,
    tol_orth_abs: float = 1e-14,
    tol_global: float = 1e-3,
    tol_global_abs: float = 1e-10,
    tol_sign: float = 1e-7,
    dist_eps: float = 1e-13,
    phi_eps: float = 1e-14,
    raise_on_failure: bool = True,
) -> ClosestPointValidationReport:
    """Independently validate closest-point / foot-point projections on ``domain``.

    Checks every pair ``(x, x*)`` against four independent geometric invariants:

    1. **On-surface residual**:
       ``|phi(x*)| / max(||grad_phi(x*)||, 1e-30) <= tol_surf`` (and, when
       ``parametric_uv`` is supplied, ``||x* - S(u, v)|| <= tol_surf``).
    2. **Stationarity / normal alignment**:
       ``||(x - x*) - ((x - x*) . n_hat(x*)) n_hat(x*)|| <= tol_orth * ||x - x*||
       + tol_orth_abs * scale`` for smooth surface points with
       ``||x - x*|| > dist_eps``.
    3. **Global-minimum sanity**:
       When ``surface_nodes`` are supplied or sampled from
       ``domain.surface_parametrization``, verifies
       ``||x - x*|| <= (1 + tol_global) * min_node_dist + tol_global_abs``.
    4. **Inside/outside sign consistency**:
       Verifies outward normal sign matches ``phi(x)`` classification:
       ``phi(x) < 0`` (interior) implies ``(x - x*) . n_hat(x*) <= tol_sign *
       ||x - x*|| + tol_orth_abs * scale``; ``phi(x) > 0`` (exterior) implies
       ``(x - x*) . n_hat(x*) >= -(tol_sign * ||x - x*|| + tol_orth_abs * scale)``.

    Args:
        targets: Target coordinates of shape ``(3,)`` or ``(n, 3)``.
        foot_points: Candidate closest surface points of shape ``(3,)`` or
            ``(n, 3)``.
        domain: Smooth 3D implicit domain defining ``phi``, ``grad_phi``, and
            optional ``surface_parametrization``.
        normals: Optional unit outward normals at ``foot_points`` of shape
            ``(3,)`` or ``(n, 3)``. When provided, they are used for normal
            alignment and sign checks and checked against
            ``domain.outward_normal(foot_points)``.
        surface_nodes: Optional reference nodes on ``partial Omega`` of shape
            ``(m, 3)`` used for the global-minimum distance check.
        parametric_uv: Optional parametric coordinates ``(u, v)`` of shape
            ``(2,)`` or ``(n, 2)`` in ``[0, 1]^2`` checked against
            ``domain.surface_parametrization``.
        sample_surface_if_missing: If ``True`` and ``surface_nodes is None``,
            sample reference nodes from ``domain.surface_parametrization`` when
            available.
        n_surface_samples_per_axis: Grid resolution per parametric axis when
            sampling ``domain.surface_parametrization``.
        tol_surf: Maximum allowed normalized on-surface (and parametric) residual.
        tol_orth: Maximum allowed relative tangential orthogonality residual.
        tol_orth_abs: Absolute FP64 rounding floor multiplied by coordinate scale
            ``max(||x||, ||x*||, 1)`` for near-coincident targets.
        tol_global: Relative tolerance on global-minimum distance comparison.
        tol_global_abs: Absolute tolerance on global-minimum distance comparison.
        tol_sign: Relative tolerance on outward-normal sign consistency.
        dist_eps: Distance threshold below which target and foot point are treated
            as coincident (skipping division by ``||x - x*||``).
        phi_eps: Normalized signed-distance threshold below which a target is
            treated as lying on ``partial Omega`` for the sign check.
        raise_on_failure: If ``True``, raise :class:`ValueError` with a detailed
            diagnostic summary when validation fails.

    Returns:
        A frozen :class:`ClosestPointValidationReport`.

    Raises:
        ValueError: If input shapes or tolerances are invalid, or if validation
            fails and ``raise_on_failure`` is ``True``.
    """
    tgts = _as_points_3d(targets, "targets")
    fps = _as_points_3d(foot_points, "foot_points")
    if fps.shape != tgts.shape:
        raise ValueError(
            f"foot_points shape {fps.shape} does not match targets shape "
            f"{tgts.shape}"
        )

    for tol_name, tol_val in (
        ("tol_surf", tol_surf),
        ("tol_orth", tol_orth),
        ("tol_orth_abs", tol_orth_abs),
        ("tol_global", tol_global),
        ("tol_global_abs", tol_global_abs),
        ("tol_sign", tol_sign),
        ("dist_eps", dist_eps),
        ("phi_eps", phi_eps),
    ):
        if tol_val < 0.0 or not math.isfinite(tol_val):
            raise ValueError(f"{tol_name} must be finite and non-negative")
    if n_surface_samples_per_axis < 2:
        raise ValueError("n_surface_samples_per_axis must be >= 2")

    n_pts = len(tgts)

    nrm_in: np.ndarray | None = None
    if normals is not None:
        nrm_checked = _as_points_3d(normals, "normals")
        if nrm_checked.shape != tgts.shape:
            raise ValueError(
                f"normals shape {nrm_checked.shape} does not match targets shape "
                f"{tgts.shape}"
            )
        nrm_in = nrm_checked

    uv_in: np.ndarray | None = None
    if parametric_uv is not None:
        if domain.surface_parametrization is None:
            raise ValueError(
                "parametric_uv requires domain.surface_parametrization to be set"
            )
        uv_arr = np.asarray(parametric_uv, dtype=np.float64)
        if uv_arr.ndim == 1:
            if uv_arr.shape[0] != 2:
                raise ValueError(
                    "parametric_uv must have shape (2,) or (n, 2); "
                    f"got {uv_arr.shape}"
                )
            uv_checked = uv_arr[None, :]
        elif uv_arr.ndim == 2 and uv_arr.shape[1] == 2:
            uv_checked = uv_arr
        else:
            raise ValueError(
                f"parametric_uv must have shape (2,) or (n, 2); got {uv_arr.shape}"
            )
        if uv_checked.shape[0] != n_pts:
            raise ValueError(
                f"parametric_uv length {uv_checked.shape[0]} does not match targets "
                f"length {n_pts}"
            )
        uv_in = uv_checked

    ref_nodes: np.ndarray | None = None
    if surface_nodes is not None:
        nodes_checked = _as_points_3d(surface_nodes, "surface_nodes")
        if len(nodes_checked) == 0:
            raise ValueError("surface_nodes must be non-empty when provided")
        if not bool(np.all(np.isfinite(nodes_checked))):
            raise ValueError("surface_nodes must contain finite coordinates")
        ref_nodes = nodes_checked
    elif sample_surface_if_missing and domain.surface_parametrization is not None:
        ref_nodes = _sample_surface_param_cached(
            domain.surface_parametrization, int(n_surface_samples_per_axis)
        )

    if n_pts == 0:
        return ClosestPointValidationReport(
            valid=True,
            n_targets=0,
            on_surface_ok=True,
            orthogonality_ok=True,
            global_min_ok=True,
            sign_ok=True,
            global_min_checked=ref_nodes is not None,
            max_surface_residual=0.0,
            max_phi_residual=0.0,
            max_parametric_residual=0.0,
            max_orthogonality_residual=0.0,
            max_global_excess=0.0,
            max_sign_violation=0.0,
            failing_indices=(),
            surface_failing_indices=(),
            orthogonality_failing_indices=(),
            global_min_failing_indices=(),
            sign_failing_indices=(),
            message="ok",
        )

    finite_mask = np.all(np.isfinite(tgts), axis=1) & np.all(
        np.isfinite(fps), axis=1
    )
    if nrm_in is not None:
        finite_mask = finite_mask & np.all(np.isfinite(nrm_in), axis=1)
    if uv_in is not None:
        finite_mask = finite_mask & np.all(np.isfinite(uv_in), axis=1)

    tgts_safe = np.where(finite_mask[:, None], tgts, 0.0)
    fps_safe = np.where(finite_mask[:, None], fps, 0.0)

    bbox_span = float(np.max(domain.bbox_max - domain.bbox_min))
    domain_scale = (
        0.5 * bbox_span
        if math.isfinite(bbox_span) and bbox_span > 0.0
        else 1.0
    )
    coord_norm = np.maximum(
        np.linalg.norm(tgts_safe, axis=1), np.linalg.norm(fps_safe, axis=1)
    )
    coord_scale = np.maximum(coord_norm, domain_scale)
    eps_fp64 = 2.0 * _FP64_UNIT_ROUNDOFF
    surf_limit = tol_surf * domain_scale + 64.0 * eps_fp64 * coord_norm
    dist_eps_eff = dist_eps * domain_scale
    phi_eps_eff = phi_eps * domain_scale + 16.0 * eps_fp64 * coord_norm
    tol_global_abs_eff = (
        tol_global_abs * domain_scale + 64.0 * eps_fp64 * coord_norm
    )

    # 1. On-surface level-set (and optional parametric consistency) check
    phi_fp = domain.phi(fps_safe)
    grad_fp = domain.grad_phi(fps_safe)
    grad_mag = np.linalg.norm(grad_fp, axis=1)
    phi_abs = np.where(finite_mask, np.abs(phi_fp), np.inf)
    surf_res = np.where(
        finite_mask & (grad_mag >= 1e-30),
        np.abs(phi_fp) / np.maximum(grad_mag, 1e-300),
        np.inf,
    )
    if uv_in is not None and domain.surface_parametrization is not None:
        uv_safe = np.where(finite_mask[:, None], uv_in, 0.0)
        p_param, _, _ = domain.surface_parametrization(uv_safe[:, 0], uv_safe[:, 1])
        param_res = np.where(
            finite_mask, np.linalg.norm(fps_safe - p_param, axis=1), np.inf
        )
        surf_fail = (
            (~finite_mask)
            | (~np.isfinite(surf_res))
            | (surf_res > surf_limit)
            | (~np.isfinite(param_res))
            | (param_res > surf_limit)
        )
    else:
        param_res = np.zeros(n_pts, dtype=np.float64)
        surf_fail = (
            (~finite_mask) | (~np.isfinite(surf_res)) | (surf_res > surf_limit)
        )

    # Unit outward normal at x*
    n_dom = grad_fp / np.maximum(grad_mag[:, None], 1e-300)
    if nrm_in is None:
        n_hat = n_dom
        n_valid_mag = grad_mag >= 1e-30
        normal_align_viol = np.zeros(n_pts, dtype=np.float64)
    else:
        nrm_safe = np.where(finite_mask[:, None], nrm_in, 0.0)
        n_sup_mag = np.linalg.norm(nrm_safe, axis=1)
        n_hat = nrm_safe / np.maximum(n_sup_mag[:, None], 1e-300)
        n_valid_mag = (n_sup_mag >= 1e-30) & (grad_mag >= 1e-30)
        normal_align_viol = np.where(
            finite_mask & n_valid_mag,
            np.maximum(0.0, 1.0 - np.sum(n_hat * n_dom, axis=1)),
            np.inf,
        )

    # 2. Stationarity / normal alignment check
    diff = tgts_safe - fps_safe
    dist = np.linalg.norm(diff, axis=1)
    proj_n = np.sum(diff * n_hat, axis=1)
    tang = diff - proj_n[:, None] * n_hat
    tang_norm = np.linalg.norm(tang, axis=1)
    active_orth = finite_mask & (dist > dist_eps_eff)
    orth_rel = np.where(active_orth, tang_norm / np.maximum(dist, 1e-300), 0.0)
    orth_rel = np.where(finite_mask, orth_rel, np.inf)
    orth_limit = tol_orth * dist + tol_orth_abs * coord_scale
    orth_fail = (
        (~finite_mask)
        | (active_orth & ((~n_valid_mag) | (tang_norm > orth_limit)))
    )

    # 3. Global-minimum distance sanity check against reference surface nodes
    if ref_nodes is not None:
        global_min_checked = True
        min_node_dist = np.empty(n_pts, dtype=np.float64)
        chunk = 128
        for s0 in range(0, n_pts, chunk):
            s1 = min(n_pts, s0 + chunk)
            delta = tgts_safe[s0:s1, None, :] - ref_nodes[None, :, :]
            d2 = np.sum(delta * delta, axis=2)
            min_node_dist[s0:s1] = np.sqrt(np.maximum(np.min(d2, axis=1), 0.0))
        dist_limit = (1.0 + tol_global) * min_node_dist + tol_global_abs_eff
        global_fail = (~finite_mask) | (dist > dist_limit)
        denom_g = np.maximum(min_node_dist, np.maximum(tol_global_abs_eff, 1e-30))
        global_excess = np.where(
            finite_mask, np.maximum(0.0, (dist - min_node_dist) / denom_g), np.inf
        )
    else:
        global_min_checked = False
        global_fail = np.zeros(n_pts, dtype=bool)
        global_excess = np.zeros(n_pts, dtype=np.float64)

    # 4. Consistency / inside-outside sign check
    phi_t = domain.phi(tgts_safe)
    grad_t_mag = np.linalg.norm(domain.grad_phi(tgts_safe), axis=1)
    signed_est = phi_t / np.maximum(grad_t_mag, 1e-300)
    is_int_t = finite_mask & (signed_est < -phi_eps_eff) & (dist > dist_eps_eff)
    is_ext_t = finite_mask & (signed_est > phi_eps_eff) & (dist > dist_eps_eff)
    sign_tol_eff = tol_sign * dist + tol_orth_abs * coord_scale
    int_viol = np.where(is_int_t, np.maximum(0.0, proj_n), 0.0)
    ext_viol = np.where(is_ext_t, np.maximum(0.0, -proj_n), 0.0)
    sign_viol_abs = int_viol + ext_viol
    sign_viol_rel = np.where(
        finite_mask & (is_int_t | is_ext_t),
        sign_viol_abs / np.maximum(dist, 1e-300),
        0.0,
    )
    sign_viol_rel = np.where(
        finite_mask, np.maximum(sign_viol_rel, normal_align_viol), np.inf
    )
    sign_fail = (
        (~finite_mask)
        | (is_int_t & ((~n_valid_mag) | (proj_n > sign_tol_eff)))
        | (is_ext_t & ((~n_valid_mag) | (proj_n < -sign_tol_eff)))
    )
    if nrm_in is not None:
        sign_fail = (
            sign_fail
            | (~n_valid_mag)
            | (normal_align_viol > max(tol_sign, 1e-7))
        )

    surf_idx = tuple(int(i) for i in np.nonzero(surf_fail)[0])
    orth_idx = tuple(int(i) for i in np.nonzero(orth_fail)[0])
    glob_idx = tuple(int(i) for i in np.nonzero(global_fail)[0])
    sign_idx = tuple(int(i) for i in np.nonzero(sign_fail)[0])
    any_fail = surf_fail | orth_fail | global_fail | sign_fail
    all_idx = tuple(int(i) for i in np.nonzero(any_fail)[0])

    on_surface_ok = len(surf_idx) == 0
    orthogonality_ok = len(orth_idx) == 0
    global_min_ok = len(glob_idx) == 0
    sign_ok = len(sign_idx) == 0
    valid = on_surface_ok and orthogonality_ok and global_min_ok and sign_ok

    max_surf = float(np.max(surf_res))
    max_phi = float(np.max(phi_abs))
    max_param = float(np.max(param_res))
    max_orth = float(np.max(orth_rel))
    max_glob = float(np.max(global_excess))
    max_sign = float(np.max(sign_viol_rel))

    if valid:
        msg = "ok"
    else:
        parts: list[str] = []
        if not on_surface_ok:
            if uv_in is not None:
                parts.append(
                    f"on_surface (max_surf={max_surf:.3e}, "
                    f"max_param={max_param:.3e} > tol={tol_surf:.1e}, "
                    f"count={len(surf_idx)})"
                )
            else:
                parts.append(
                    f"on_surface (max={max_surf:.3e} > tol={tol_surf:.1e}, "
                    f"count={len(surf_idx)})"
                )
        if not orthogonality_ok:
            parts.append(
                f"orthogonality (max={max_orth:.3e} > tol={tol_orth:.1e}, "
                f"count={len(orth_idx)})"
            )
        if not global_min_ok:
            parts.append(
                f"global_min (max_excess={max_glob:.3e} > tol={tol_global:.1e}, "
                f"count={len(glob_idx)})"
            )
        if not sign_ok:
            parts.append(
                f"sign (max_viol={max_sign:.3e} > tol={tol_sign:.1e}, "
                f"count={len(sign_idx)})"
            )
        sample_idx = all_idx[:8]
        msg = (
            f"Closest-point validation failed on domain {domain.name!r} "
            f"({len(all_idx)}/{n_pts} targets, first failing={sample_idx}): "
            + "; ".join(parts)
        )

    report = ClosestPointValidationReport(
        valid=valid,
        n_targets=n_pts,
        on_surface_ok=on_surface_ok,
        orthogonality_ok=orthogonality_ok,
        global_min_ok=global_min_ok,
        sign_ok=sign_ok,
        global_min_checked=global_min_checked,
        max_surface_residual=max_surf,
        max_phi_residual=max_phi,
        max_parametric_residual=max_param,
        max_orthogonality_residual=max_orth,
        max_global_excess=max_glob,
        max_sign_violation=max_sign,
        failing_indices=all_idx,
        surface_failing_indices=surf_idx,
        orthogonality_failing_indices=orth_idx,
        global_min_failing_indices=glob_idx,
        sign_failing_indices=sign_idx,
        message=msg,
    )
    if not valid and raise_on_failure:
        raise ValueError(msg)
    return report


def _project_general_kkt_newton(
    target: np.ndarray,
    seed: np.ndarray,
    domain: SmoothDomain3D,
) -> np.ndarray:
    """Solve closest-point KKT system on an arbitrary smooth implicit surface."""
    y = np.asarray(seed, dtype=np.float64).copy()
    bbox_span = float(np.max(domain.bbox_max - domain.bbox_min))
    dom_s = (
        0.5 * bbox_span
        if math.isfinite(bbox_span) and bbox_span > 0.0
        else 1.0
    )

    # Initial normal projection onto phi = 0
    for _ in range(12):
        pv = float(domain.phi(y[None, :])[0])
        g = domain.grad_phi(y[None, :])[0]
        g2 = float(np.dot(g, g))
        if g2 < 1e-60:
            break
        gn = math.sqrt(g2)
        y_s = max(float(np.linalg.norm(y)), dom_s)
        if abs(pv) <= (1e-13 * dom_s + 1e-14 * y_s) * gn:
            break
        y = y - (pv / g2) * g

    g = domain.grad_phi(y[None, :])[0]
    g2 = float(np.dot(g, g))
    lam = -float(np.dot(y - target, g)) / max(g2, 1e-300)

    def _kkt_residual(
        yc: np.ndarray, lc: float
    ) -> tuple[np.ndarray, float, np.ndarray]:
        pvc = float(domain.phi(yc[None, :])[0])
        gc = domain.grad_phi(yc[None, :])[0]
        r_stat = (yc - target) + lc * gc
        res_arr = np.array(
            [r_stat[0], r_stat[1], r_stat[2], pvc], dtype=np.float64
        )
        return res_arr, pvc, gc

    eye3 = np.eye(3, dtype=np.float64)
    for _ in range(25):
        f_vec, pv, g = _kkt_residual(y, lam)
        g2 = float(np.dot(g, g))
        if g2 < 1e-60:
            break
        gn = math.sqrt(g2)
        n_vec = g / gn
        r_vec = y - target
        r_tan = r_vec - float(np.dot(r_vec, n_vec)) * n_vec
        dist = float(np.linalg.norm(r_vec))
        y_scale = max(float(np.linalg.norm(y)), float(np.linalg.norm(target)), dom_s)
        if (
            abs(pv) <= (1e-14 * dom_s + 1e-15 * y_scale) * gn
            and float(np.linalg.norm(r_tan)) <= 1e-14 * dist + 1e-15 * y_scale
        ):
            break

        # Central finite-difference Hessian of phi in one vectorized batch call
        eps_fd = 1e-6 * dom_s
        probe = np.repeat(y[None, :], 6, axis=0)
        for ax in range(3):
            probe[2 * ax, ax] += eps_fd
            probe[2 * ax + 1, ax] -= eps_fd
        g_probe = domain.grad_phi(probe)
        hess = np.empty((3, 3), dtype=np.float64)
        for ax in range(3):
            hess[:, ax] = (g_probe[2 * ax] - g_probe[2 * ax + 1]) / (2.0 * eps_fd)
        hess = 0.5 * (hess + hess.T)

        kkt = np.zeros((4, 4), dtype=np.float64)
        kkt[:3, :3] = eye3 + lam * hess
        kkt[:3, 3] = g
        kkt[3, :3] = g

        try:
            step = np.linalg.solve(kkt, -f_vec)
        except np.linalg.LinAlgError:
            kkt[:3, :3] += 1e-3 * eye3
            step = np.linalg.lstsq(kkt, -f_vec, rcond=None)[0]

        dy = step[:3]
        dlam = float(step[3])
        max_dy = max(0.5 * dist, 0.2 * dom_s)
        dy_norm = float(np.linalg.norm(dy))
        if dy_norm > max_dy:
            scale_dy = max_dy / dy_norm
            dy = dy * scale_dy
            dlam *= scale_dy
        norm_f = float(np.linalg.norm(f_vec))
        alpha = 1.0
        accepted = False
        for _ in range(10):
            y_try = y + alpha * dy
            lam_try = lam + alpha * dlam
            f_try, _, _ = _kkt_residual(y_try, lam_try)
            if float(np.linalg.norm(f_try)) < norm_f:
                y, lam = y_try, lam_try
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            # Fallback safeguarded normal + damped tangential descent step
            tan_norm = float(np.linalg.norm(r_tan))
            tan_step = (
                r_tan * min(0.5, max_dy / max(tan_norm, 1e-300))
                if tan_norm > 0.0
                else r_tan
            )
            y = y - (pv / g2) * g - tan_step
            g_new = domain.grad_phi(y[None, :])[0]
            g2_new = float(np.dot(g_new, g_new))
            lam = -float(np.dot(y - target, g_new)) / max(g2_new, 1e-300)

    # Final pure normal polish if needed
    def _normal_polish(yc: np.ndarray) -> np.ndarray:
        yp = yc.copy()
        for _ in range(8):
            pvp = float(domain.phi(yp[None, :])[0])
            gp = domain.grad_phi(yp[None, :])[0]
            gp2 = float(np.dot(gp, gp))
            ys_p = max(float(np.linalg.norm(yp)), dom_s)
            if gp2 < 1e-60 or abs(pvp) <= (
                1e-14 * dom_s + 1e-15 * ys_p
            ) * math.sqrt(gp2):
                break
            yp = yp - (pvp / gp2) * gp
        return yp

    y = _normal_polish(y)

    # Post-convergence tangential miss check + absolute-eigenvalue Hessian fallback
    g = domain.grad_phi(y[None, :])[0]
    g2 = float(np.dot(g, g))
    if g2 >= 1e-60:
        gn = math.sqrt(g2)
        n_vec = g / gn
        r_vec = y - target
        cur_miss = float(
            np.linalg.norm(r_vec - float(np.dot(r_vec, n_vec)) * n_vec)
        )
        q_cur = float(np.dot(r_vec, r_vec))
        dist = math.sqrt(max(q_cur, 0.0))
        coord_s = max(
            float(np.linalg.norm(y)), float(np.linalg.norm(target)), dom_s
        )
        if cur_miss > 1e-13 * dist + 1e-14 * coord_s:
            for _ in range(30):
                g = domain.grad_phi(y[None, :])[0]
                g2 = float(np.dot(g, g))
                if g2 < 1e-60:
                    break
                gn = math.sqrt(g2)
                n_vec = g / gn
                frame = _orthonormal_frame_from_normal(n_vec)
                t_basis = frame[:, 1:3]
                lam = -float(np.dot(y - target, g)) / g2
                eps_fd = 1e-6 * dom_s
                probe = np.repeat(y[None, :], 6, axis=0)
                for ax in range(3):
                    probe[2 * ax, ax] += eps_fd
                    probe[2 * ax + 1, ax] -= eps_fd
                g_probe = domain.grad_phi(probe)
                hess = np.empty((3, 3), dtype=np.float64)
                for ax in range(3):
                    hess[:, ax] = (g_probe[2 * ax] - g_probe[2 * ax + 1]) / (
                        2.0 * eps_fd
                    )
                hess = 0.5 * (hess + hess.T)
                h_tan = t_basis.T @ (eye3 + lam * hess) @ t_basis
                g_tan = t_basis.T @ (y - target)
                dt1, dt2 = _solve_2x2_abs_eig_step(
                    float(h_tan[0, 0]),
                    float(h_tan[0, 1]),
                    float(h_tan[1, 1]),
                    float(g_tan[0]),
                    float(g_tan[1]),
                    1e-12,
                )
                dy_tan = dt1 * t_basis[:, 0] + dt2 * t_basis[:, 1]
                max_tstep = max(0.35 * dist, 0.1 * dom_s)
                dy_t_norm = float(np.linalg.norm(dy_tan))
                if dy_t_norm > max_tstep:
                    dy_tan = dy_tan * (max_tstep / dy_t_norm)
                eps_q = _sqdist_rounding_tolerance(q_cur, coord_s)
                accepted = False
                # Try quasi-Newton tangent direction, then projected steepest descent
                sd_tan = -(
                    float(g_tan[0]) * t_basis[:, 0]
                    + float(g_tan[1]) * t_basis[:, 1]
                )
                sd_norm = float(np.linalg.norm(sd_tan))
                if sd_norm > max_tstep:
                    sd_tan = sd_tan * (max_tstep / sd_norm)
                for cand_dir in (dy_tan, sd_tan):
                    alpha = 1.0
                    for _ in range(14):
                        y_try = _normal_polish(y + alpha * cand_dir)
                        g_t = domain.grad_phi(y_try[None, :])[0]
                        g2_t = float(np.dot(g_t, g_t))
                        if g2_t < 1e-60:
                            alpha *= 0.5
                            continue
                        n_t = g_t / math.sqrt(g2_t)
                        r_t = y_try - target
                        q_t = float(np.dot(r_t, r_t))
                        miss_t = float(
                            np.linalg.norm(r_t - float(np.dot(r_t, n_t)) * n_t)
                        )
                        if (q_t < q_cur) or (
                            miss_t < cur_miss and q_t <= q_cur + eps_q
                        ):
                            y, q_cur, cur_miss = y_try, q_t, miss_t
                            dist = math.sqrt(max(q_cur, 0.0))
                            coord_s = max(
                                float(np.linalg.norm(y)),
                                float(np.linalg.norm(target)),
                                dom_s,
                            )
                            accepted = True
                            break
                        alpha *= 0.5
                    if accepted:
                        break
                if not accepted or cur_miss <= 1e-13 * dist + 1e-14 * coord_s:
                    break
    return y


def _closest_point_on_surface(
    target: np.ndarray,
    domain: SmoothDomain3D,
    box_min: np.ndarray,
    box_max: np.ndarray,
    *,
    validate: bool = True,
) -> tuple[np.ndarray, float]:
    """Find accurate global closest point ``y* in partial Omega`` to ``target``."""
    tgt = np.asarray(target, dtype=np.float64)
    b_mid = 0.5 * (
        np.asarray(box_min, dtype=np.float64) + np.asarray(box_max, dtype=np.float64)
    )
    params = domain.geometry_params
    verified_kind = _verify_analytic_geometry(domain)
    y: np.ndarray | None = None

    if verified_kind == "halfspace" and "normal" in params and "offset" in params:
        n_vec = np.asarray(params["normal"], dtype=np.float64)
        n_mag = float(np.linalg.norm(n_vec))
        off_raw = params["offset"]
        if n_mag > 1e-14 and isinstance(off_raw, int | float):
            n_hat = n_vec / n_mag
            y = tgt - (float(np.dot(tgt, n_hat)) - float(off_raw)) * n_hat

    elif verified_kind == "ball" and "radius" in params and "center" in params:
        rad_raw = params["radius"]
        if isinstance(rad_raw, int | float):
            rad = float(rad_raw)
            ctr = np.asarray(params["center"], dtype=np.float64)
            rel = tgt - ctr
            r_mag = float(np.linalg.norm(rel))
            if r_mag > 1e-14 * rad:
                y = ctr + rad * (rel / r_mag)
            else:
                dir_v = b_mid - ctr
                d_mag = float(np.linalg.norm(dir_v))
                if d_mag <= 1e-14:
                    dir_v = np.array([1.0, 0.0, 0.0], dtype=np.float64)
                    d_mag = 1.0
                y = ctr + rad * (dir_v / d_mag)

    elif (
        verified_kind in {"torus", "wavy_torus"}
        and "major_radius" in params
        and "minor_radius" in params
    ):
        rmaj_raw = params["major_radius"]
        rmin_raw = params["minor_radius"]
        amp_raw = params.get("wave_amp", 0.0)
        m_raw = params.get("m", 0)
        n_raw = params.get("n", 0)
        if (
            isinstance(rmaj_raw, int | float)
            and isinstance(rmin_raw, int | float)
            and isinstance(amp_raw, int | float)
            and isinstance(m_raw, int | float)
            and isinstance(n_raw, int | float)
        ):
            ctr = np.asarray(params.get("center", (0.0, 0.0, 0.0)), dtype=np.float64)
            y, _, _, _ = _project_torus_closest_point(
                tgt,
                float(rmaj_raw),
                float(rmin_raw),
                float(amp_raw),
                int(m_raw),
                int(n_raw),
                ctr,
                tie_break_point=b_mid,
            )

    if y is None:
        # General smooth implicit domain: multi-seed safeguarded KKT Newton
        seeds: list[np.ndarray] = [tgt.copy()]
        clipped = np.clip(tgt, box_min, box_max).astype(np.float64, copy=True)
        if float(np.linalg.norm(clipped - tgt)) > 1e-12:
            seeds.append(clipped)
        if float(np.linalg.norm(b_mid - tgt)) > 1e-12:
            seeds.append(b_mid.copy())
        if domain.surface_parametrization is not None:
            ref_nodes = _sample_surface_param_cached(
                domain.surface_parametrization, 24
            )
            idx0 = int(np.argmin(np.sum((ref_nodes - tgt[None, :]) ** 2, axis=1)))
            seeds.append(ref_nodes[idx0].copy())

        bbox_span_g = float(np.max(domain.bbox_max - domain.bbox_min))
        dom_s_g = (
            0.5 * bbox_span_g
            if math.isfinite(bbox_span_g) and bbox_span_g > 0.0
            else 1.0
        )
        best_y: np.ndarray | None = None
        best_dist = math.inf
        best_miss = math.inf
        for seed in seeds:
            cand = _project_general_kkt_newton(tgt, seed, domain)
            pv_c = abs(float(domain.phi(cand[None, :])[0]))
            g_c = domain.grad_phi(cand[None, :])[0]
            gn_c = float(np.linalg.norm(g_c))
            cand_lim = (
                1e-8 * dom_s_g + 1e-13 * float(np.linalg.norm(cand))
            ) * gn_c
            if gn_c < 1e-30 or pv_c > cand_lim:
                continue
            r_c = cand - tgt
            d_c = float(np.linalg.norm(r_c))
            n_c = g_c / gn_c
            miss_c = float(
                np.linalg.norm(r_c - float(np.dot(r_c, n_c)) * n_c)
            ) / max(d_c, 1e-14 * dom_s_g)
            if (
                miss_c <= 1e-9 and (best_miss > 1e-9 or d_c < best_dist)
            ) or (best_miss > 1e-9 and miss_c < best_miss):
                best_dist = d_c
                best_miss = miss_c
                best_y = cand
        y = best_y if best_y is not None else _project_general_kkt_newton(
            tgt, seeds[0], domain
        )

    if validate:
        validate_closest_points(tgt, y, domain, raise_on_failure=True)

    dist = float(np.linalg.norm(y - tgt))
    return y, dist
