# SPDX-License-Identifier: MIT
"""Multi-constraint 2D implicit-domain quadrature with composite-sinh clustering."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm._cutcell_core.basis import _cached_leggauss
from volumential.fmm._cutcell_core.sinh_duffy import (
    _duffy_rect_quadrature,
    _find_1d_roots_with_extrema_vec,
    _sinh_1d_bucketed,
    _sinh_1d_composite_scalar,
    _solve_1d_root_indexed,
    _solve_1d_root_secant_2d,
    _solve_1d_root_secant_vec,
)


if TYPE_CHECKING:
    from collections.abc import Callable

_u5 = np.linspace(0.0, 1.0, 5)
_U5, _V5 = np.meshgrid(_u5, _u5, indexing="ij")
_UNIT_5_UF = _U5.ravel()
_UNIT_5_VF = _V5.ravel()


def _is_unimodal_axis(
    gu: np.ndarray, gv: np.ndarray, *, axis: int
) -> tuple[bool, float]:
    """Return ``(True, sign_d2)`` if ``g`` along ``axis`` is strictly monotone."""
    gu2 = gu.reshape(5, 5)
    gv2 = gv.reshape(5, 5)
    dgu = np.diff(gu2, axis=0)
    dgv = np.diff(gv2, axis=1)
    target_d = dgu if axis == 0 else dgv
    if not (np.all(target_d > 0.0) or np.all(target_d < 0.0)):
        return False, 0.0
    abs_d = np.abs(target_d)
    min_d = float(np.min(abs_d))
    max_d = float(np.max(abs_d))
    max_d2 = max(
        float(np.max(np.abs(dgu))), float(np.max(np.abs(dgv))), 1e-30
    )
    gmax = float(np.max(np.hypot(gu, gv)))
    if max_d <= 1e-12 * max(gmax, 1e-300):
        return False, 0.0
    if min_d <= 0.20 * max_d or min_d <= 0.15 * max_d2:
        return False, 0.0
    return True, (1.0 if float(np.mean(target_d)) > 0.0 else -1.0)


def _quad_2d_implicit_domain(
    psi_list: list[
        tuple[
            Callable[[np.ndarray, np.ndarray], np.ndarray],
            Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
        ]
    ],
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    *,
    ng: int = 10,
    sinh_center: tuple[float, float, float] | None = None,
    sinh_n_per: int = 14,
    depth: int = 0,
    max_depth: int = 6,
    hit_max_depth: list[bool] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """High-order quadrature on ``{(u,v) in [u0,u1]x[v0,v1] : psi(u,v) >= 0}``.

    Handles both monotone constraints and strictly unimodal constraints (0D
    grazing caps/holes and 1D critical ridges/rings down to ``1e-8 h``) in a
    single unified slice-quadrature pass, applying ``u = u_tan +/- s^2`` at
    square-root branch points and distance-adaptive 2D separable composite-sinh
    quadrature when ``sinh_center = (u_star, v_star, d_perp)`` is provided.
    """
    uf = u0 + (u1 - u0) * _UNIT_5_UF
    vf = v0 + (v1 - v0) * _UNIT_5_VF

    active: list[
        tuple[
            Callable[[np.ndarray, np.ndarray], np.ndarray],
            Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]],
            np.ndarray,
            np.ndarray,
            np.ndarray,
        ]
    ] = []
    diag_step = 0.5 * math.hypot(u1 - u0, v1 - v0) / 4.0

    for fn, gfn in psi_list:
        vals = fn(uf, vf)
        gu, gv = gfn(uf, vf)
        gmax = float(np.max(np.hypot(gu, gv)))
        val_max = float(np.max(np.abs(vals)))
        if gmax * diag_step <= 1e-14 * max(val_max, 1e-300):
            if float(np.mean(vals)) < -1e-15 * max(val_max, 1e-300):
                return np.empty(0), np.empty(0), np.empty(0)
            continue
        has_crit_sign = (
            bool(np.any(gu > 0.0))
            and bool(np.any(gu < 0.0))
            and bool(np.any(gv > 0.0))
            and bool(np.any(gv < 0.0))
        )
        margin_fac = 3.0 if has_crit_sign else 1.6
        margin = margin_fac * gmax * diag_step + 1e-14 * max(
            val_max, gmax * diag_step
        )
        if np.all(vals < -margin):
            return np.empty(0), np.empty(0), np.empty(0)
        if np.all(vals > margin):
            continue
        active.append((fn, gfn, vals, gu, gv))

    if not active:
        # Unclipped sub-rectangle!
        if sinh_center is not None:
            u_s, v_s, d_p = sinh_center
            du_box = max(u0 - u_s, 0.0, u_s - u1)
            dv_box = max(v0 - v_s, 0.0, v_s - v1)
            dist_rect = math.sqrt(du_box * du_box + dv_box * dv_box + d_p * d_p)
            diam = math.hypot(u1 - u0, v1 - v0)
            if dist_rect < 1.5 * diam:
                if d_p < 1e-8 * diam and du_box == 0.0 and dv_box == 0.0:
                    return _duffy_rect_quadrature(
                        u0, u1, v0, v1, u_s, v_s, n_duffy=sinh_n_per
                    )
                delta_u = max(math.hypot(dv_box, d_p), 0.5 * du_box, 1e-12 * diam)
                ug, wu = _sinh_1d_composite_scalar(
                    u0, u1, u_s, delta_u, n_per=sinh_n_per, ds_max=2.4
                )
                dv_arr = np.hypot(ug - u_s, d_p)
                r_idx, vg, wv = _sinh_1d_bucketed(
                    np.full(len(ug), v0),
                    np.full(len(ug), v1),
                    v_s,
                    dv_arr,
                    n_per=sinh_n_per,
                    ds_max=2.4,
                )
                return ug[r_idx], vg, wu[r_idx] * wv
        t, w = _cached_leggauss(ng)
        ug = 0.5 * (u1 - u0) * t + 0.5 * (u0 + u1)
        wu = 0.5 * (u1 - u0) * w
        vg = 0.5 * (v1 - v0) * t + 0.5 * (v0 + v1)
        wv = 0.5 * (v1 - v0) * w
        ug2, vg2 = np.meshgrid(ug, vg, indexing="ij")
        return ug2.ravel(), vg2.ravel(), np.outer(wu, wv).ravel()

    def _is_mono(g: np.ndarray, gnorm: np.ndarray) -> bool:
        if not (np.all(g > 0.0) or np.all(g < 0.0)):
            return False
        return float(np.min(np.abs(g))) > 0.15 * float(np.max(gnorm) + 1e-30)

    mono_v_flags = [_is_mono(gv, np.hypot(gu, gv)) for _, _, _, gu, gv in active]
    mono_u_flags = [_is_mono(gu, np.hypot(gu, gv)) for _, _, _, gu, gv in active]
    mono_v = all(mono_v_flags)
    mono_u = all(mono_u_flags)

    # A rectangle is directly slice-integrable along v (or u via transpose)
    # whenever every active constraint is either monotone or strictly unimodal
    # along that axis (subsuming both 0D grazing caps/holes and 1D ridges).
    # Requiring depth >= 1 before invoking the unimodal solver ensures curved
    # coarse boxes (h ~ r) get at least one 2x2 split so fixed low quad_order
    # retains spectral accuracy while keeping ridge cost strictly O(1) in t.
    uni_v_info = [
        (True, 0.0) if mv else _is_unimodal_axis(gu, gv, axis=1)
        for mv, (_, _, _, gu, gv) in zip(mono_v_flags, active, strict=True)
    ]
    uni_u_info = [
        (True, 0.0) if mu else _is_unimodal_axis(gu, gv, axis=0)
        for mu, (_, _, _, gu, gv) in zip(mono_u_flags, active, strict=True)
    ]
    allow_uni = depth >= 1 or max_depth == 0
    can_uni_v = (
        allow_uni and (not mono_v and not mono_u) and all(ok for ok, _ in uni_v_info)
    )
    can_uni_u = (
        allow_uni and (not mono_v and not mono_u) and all(ok for ok, _ in uni_u_info)
    )

    if (not mono_v and not mono_u and not can_uni_v and not can_uni_u) and (
        depth < max_depth
    ):
        um = 0.5 * (u0 + u1)
        vm = 0.5 * (v0 + v1)
        us, vs, ws = [], [], []
        for ua, ub in ((u0, um), (um, u1)):
            for va, vb in ((v0, vm), (vm, v1)):
                uq, vq, wq = _quad_2d_implicit_domain(
                    psi_list,
                    ua,
                    ub,
                    va,
                    vb,
                    ng=ng,
                    sinh_center=sinh_center,
                    sinh_n_per=sinh_n_per,
                    depth=depth + 1,
                    max_depth=max_depth,
                    hit_max_depth=hit_max_depth,
                )
                if len(wq) > 0:
                    us.append(uq)
                    vs.append(vq)
                    ws.append(wq)
        if not ws:
            return np.empty(0), np.empty(0), np.empty(0)
        return np.concatenate(us), np.concatenate(vs), np.concatenate(ws)

    if (
        not mono_v
        and not mono_u
        and not can_uni_v
        and not can_uni_u
        and hit_max_depth is not None
    ):
        hit_max_depth[0] = True

    swap = False
    if mono_v or mono_u:
        if not mono_v and mono_u:
            swap = True
        elif mono_v and mono_u:
            sv_score = min(
                float(np.min(np.abs(gv)) / (np.max(np.hypot(gu, gv)) + 1e-30))
                for _, _, _, gu, gv in active
            )
            su_score = min(
                float(np.min(np.abs(gu)) / (np.max(np.hypot(gu, gv)) + 1e-30))
                for _, _, _, gu, gv in active
            )
            if su_score > sv_score:
                swap = True
    elif can_uni_v or can_uni_u:
        if not can_uni_v and can_uni_u:
            swap = True
        elif can_uni_v and can_uni_u:
            sv_d2 = min(
                float(np.min(np.abs(np.diff(gv.reshape(5, 5), axis=1))))
                for _, _, _, _, gv in active
            )
            su_d2 = min(
                float(np.min(np.abs(np.diff(gu.reshape(5, 5), axis=0))))
                for _, _, _, gu, _ in active
            )
            if su_d2 > sv_d2:
                swap = True

    if swap:
        swapped = [
            (
                lambda a, b, f=fn: f(b, a),
                lambda a, b, g=gfn: (g(b, a)[1], g(b, a)[0]),
            )
            for fn, gfn in psi_list
        ]
        sc_swap = (
            (sinh_center[1], sinh_center[0], sinh_center[2])
            if sinh_center is not None
            else None
        )
        uq, vq, wq = _quad_2d_implicit_domain(
            swapped,
            v0,
            v1,
            u0,
            u1,
            ng=ng,
            sinh_center=sc_swap,
            sinh_n_per=sinh_n_per,
            depth=depth,
            max_depth=max_depth,
            hit_max_depth=hit_max_depth,
        )
        return vq, uq, wq

    # Unified slice quadrature along u, integrating height intervals along v
    # (s2 == 0.0 for monotone constraints, s2 == +/-1.0 for unimodal constraints).
    s2_list = [
        (uni_v_info[i][1] if (can_uni_v and uni_v_info[i][0]) else 0.0)
        for i in range(len(active))
    ]
    breaks_u: list[float] = [u0, u1]
    tan_roots: list[float] = []
    v_ext_fns: list[Callable[[np.ndarray], np.ndarray] | None] = []
    for idx_c, (fn, gfn, _, _, _) in enumerate(active):
        for v_edge in (v0, v1):
            breaks_u.extend(
                _find_1d_roots_with_extrema_vec(
                    lambda xs, f=fn, ve=v_edge: f(xs, np.full_like(xs, ve)),
                    lambda xs, g=gfn, ve=v_edge: g(
                        xs, np.full_like(xs, ve)
                    )[0],
                    u0,
                    u1,
                )
            )
        s2 = s2_list[idx_c]
        if s2 == 0.0:
            v_ext_fns.append(None)
            continue

        def _make_v_ext(
            g_local: Callable[
                [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]
            ],
            s2_local: float,
            v_lo_b: float,
            v_hi_b: float,
        ) -> Callable[[np.ndarray], np.ndarray]:
            cache: list[tuple[np.ndarray, np.ndarray]] = []

            def _v_ext(uu: np.ndarray) -> np.ndarray:
                if cache and cache[0][0].shape == uu.shape and np.array_equal(
                    cache[0][0], uu
                ):
                    return cache[0][1]
                n_uu = len(uu)
                gv0 = g_local(uu, np.full(n_uu, v_lo_b))[1]
                gv1 = g_local(uu, np.full(n_uu, v_hi_b))[1]
                if s2_local > 0.0:
                    ve = np.where(
                        gv0 >= 0.0,
                        v_lo_b,
                        np.where(
                            gv1 <= 0.0, v_hi_b, 0.5 * (v_lo_b + v_hi_b)
                        ),
                    )
                    mid_m = (gv0 < 0.0) & (gv1 > 0.0)
                else:
                    ve = np.where(
                        gv0 <= 0.0,
                        v_lo_b,
                        np.where(
                            gv1 >= 0.0, v_hi_b, 0.5 * (v_lo_b + v_hi_b)
                        ),
                    )
                    mid_m = (gv0 > 0.0) & (gv1 < 0.0)
                if np.any(mid_m):
                    um = uu[mid_m]
                    ve[mid_m] = _solve_1d_root_secant_2d(
                        lambda u_a, vv, g=g_local: g(u_a, vv)[1],
                        um,
                        np.full(len(um), v_lo_b),
                        np.full(len(um), v_hi_b),
                        tol=1e-9,
                        max_iter=16,
                    )
                cache.clear()
                cache.append((uu.copy(), ve))
                return ve

            return _v_ext

        v_ext_fn = _make_v_ext(gfn, s2, v0, v1)
        v_ext_fns.append(v_ext_fn)
        xs_scan = np.linspace(u0, u1, 13)
        for v_edge in (v0, v1):
            gve = gfn(xs_scan, np.full_like(xs_scan, v_edge))[1]
            sc_e = np.nonzero(gve[:-1] * gve[1:] < 0.0)[0]
            if len(sc_e) > 0:
                rc = _solve_1d_root_secant_vec(
                    lambda uu, g=gfn, ve=v_edge: g(
                        uu, np.full_like(uu, ve)
                    )[1],
                    xs_scan[sc_e],
                    xs_scan[sc_e + 1],
                    tol=1e-9,
                    max_iter=16,
                )
                breaks_u.extend(float(r) for r in rc if u0 < r < u1)
        ve_scan = v_ext_fn(xs_scan)
        hr_scan = fn(xs_scan, ve_scan)
        hr_span = float(np.max(hr_scan) - np.min(hr_scan))
        hr_min_abs = float(np.min(np.abs(hr_scan)))
        hr_scale = max(float(np.max(np.abs(hr_scan))), 1e-300)
        if hr_span > 1e-12 * hr_scale and (
            hr_min_abs <= 1.5 * hr_span
            or bool(np.any(hr_scan[:-1] * hr_scan[1:] <= 0.0))
        ):
            r_tan = _find_1d_roots_with_extrema_vec(
                lambda uu, f=fn, vf_fn=v_ext_fn: f(uu, vf_fn(uu)),
                lambda uu, g=gfn, vf_fn=v_ext_fn: g(uu, vf_fn(uu))[0],
                u0,
                u1,
            )
            breaks_u.extend(r_tan)
            tan_roots.extend(r_tan)
            du_pad = 0.2 * (u1 - u0)
            dv_pad = 0.25 * (v1 - v0)
            need_left = abs(float(hr_scan[0])) <= 0.6 * hr_span
            need_right = abs(float(hr_scan[-1])) <= 0.6 * hr_span
            if need_left or need_right:
                v_ext_ext = _make_v_ext(gfn, s2, v0 - dv_pad, v1 + dv_pad)
                ext_pairs: list[tuple[float, float]] = []
                if need_left:
                    ext_pairs.append((u0 - du_pad, u0))
                if need_right:
                    ext_pairs.append((u1, u1 + du_pad))
                for ua_out, ub_out in ext_pairs:
                    u_pair = np.array([ua_out, ub_out], dtype=np.float64)
                    f_ab = fn(u_pair, v_ext_ext(u_pair))
                    if float(f_ab[0]) * float(f_ab[1]) <= 0.0:
                        rt_out = float(
                            _solve_1d_root_secant_vec(
                                lambda uu, f=fn, ve_fn=v_ext_ext: f(
                                    uu, ve_fn(uu)
                                ),
                                np.array([ua_out]),
                                np.array([ub_out]),
                                tol=1e-10,
                                max_iter=18,
                            )[0]
                        )
                        tan_roots.append(rt_out)

    breaks_u = sorted(breaks_u)
    uniq_u = [breaks_u[0]]
    for b in breaks_u[1:]:
        if b - uniq_u[-1] > 1e-13 * (u1 - u0):
            uniq_u.append(b)
    uniq_u[-1] = u1

    t_gl, w_gl = _cached_leggauss(ng)
    s_01 = 0.5 * (t_gl + 1.0)
    ws_01 = 0.5 * w_gl
    us_u, vs_u, ws_u = [], [], []
    tan_tol = 1e-11 * (u1 - u0)

    for a_sub, b_sub in itertools.pairwise(uniq_u):
        span_sub = b_sub - a_sub
        left_cands = [
            tr
            for tr in tan_roots
            if tr <= a_sub + tan_tol and (a_sub - tr) <= 0.5 * span_sub
        ]
        right_cands = [
            tr
            for tr in tan_roots
            if tr >= b_sub - tan_tol and (tr - b_sub) <= 0.5 * span_sub
        ]
        left_tr = max(left_cands) if left_cands else None
        right_tr = min(right_cands) if right_cands else None

        use_sinh = False
        u_s = 0.0
        delta_u = 1.0
        if sinh_center is not None:
            u_s, v_s, d_p = sinh_center
            du_sub = max(a_sub - u_s, 0.0, u_s - b_sub)
            dv_sub = max(v0 - v_s, 0.0, v_s - v1)
            dist_sub = math.sqrt(
                du_sub * du_sub + dv_sub * dv_sub + d_p * d_p
            )
            diam_sub = math.hypot(span_sub, v1 - v0)
            if dist_sub < 1.5 * diam_sub:
                use_sinh = True
                delta_u = max(
                    math.hypot(dv_sub, d_p),
                    0.5 * du_sub,
                    1e-12 * diam_sub,
                )

        def _quad_s_interval(
            s_a: float,
            s_b: float,
            u_branch: float,
            sign_u: float,
            *,
            sinh_flag: bool = use_sinh,
            u_star: float = u_s,
            d_u: float = delta_u,
        ) -> tuple[np.ndarray, np.ndarray]:
            if sinh_flag:
                dist_b = sign_u * (u_star - u_branch)
                s_star = math.sqrt(max(dist_b, 0.0))
                d_eff = d_u if dist_b >= 0.0 else math.hypot(d_u, -dist_b)
                delta_s = math.sqrt(max(dist_b, 0.0) + d_eff) - s_star
                delta_s = max(delta_s, 1e-12 * max(s_b - s_a, 1e-30))
                sg, wsg = _sinh_1d_composite_scalar(
                    s_a, s_b, s_star, delta_s, n_per=sinh_n_per, ds_max=2.4
                )
            else:
                sg = s_a + (s_b - s_a) * s_01
                wsg = (s_b - s_a) * ws_01
            return u_branch + sign_u * sg * sg, 2.0 * sg * wsg

        if left_tr is not None and right_tr is not None:
            mid_sub = 0.5 * (a_sub + b_sub)
            ug_l, wu_l = _quad_s_interval(
                math.sqrt(max(a_sub - left_tr, 0.0)),
                math.sqrt(max(mid_sub - left_tr, 0.0)),
                left_tr,
                +1.0,
            )
            ug_r, wu_r = _quad_s_interval(
                math.sqrt(max(right_tr - b_sub, 0.0)),
                math.sqrt(max(right_tr - mid_sub, 0.0)),
                right_tr,
                -1.0,
            )
            ug = np.concatenate([ug_l, ug_r])
            wu = np.concatenate([wu_l, wu_r])
        elif left_tr is not None:
            ug, wu = _quad_s_interval(
                math.sqrt(max(a_sub - left_tr, 0.0)),
                math.sqrt(max(b_sub - left_tr, 0.0)),
                left_tr,
                +1.0,
            )
        elif right_tr is not None:
            ug, wu = _quad_s_interval(
                math.sqrt(max(right_tr - b_sub, 0.0)),
                math.sqrt(max(right_tr - a_sub, 0.0)),
                right_tr,
                -1.0,
            )
        elif use_sinh:
            ug, wu = _sinh_1d_composite_scalar(
                a_sub, b_sub, u_s, delta_u, n_per=sinh_n_per, ds_max=2.4
            )
        else:
            ug = 0.5 * span_sub * t_gl + 0.5 * (a_sub + b_sub)
            wu = 0.5 * span_sub * w_gl

        n_u = len(ug)
        intervals: list[tuple[np.ndarray, np.ndarray]] = [
            (
                np.full(n_u, v0, dtype=np.float64),
                np.full(n_u, v1, dtype=np.float64),
            )
        ]
        for idx_c, (fn, gfn, _, _, gv) in enumerate(active):
            s2 = s2_list[idx_c]
            f0 = fn(ug, np.full(n_u, v0))
            f1 = fn(ug, np.full(n_u, v1))
            if s2 == 0.0:
                inc = float(np.mean(gv)) > 0.0
                c_lo = np.full(n_u, v0, dtype=np.float64)
                c_hi = np.full(n_u, v1, dtype=np.float64)
                if inc:
                    need = (f0 < 0.0) & (f1 > 0.0)
                    if np.any(need):
                        u_need = ug[need]
                        c_lo[need] = _solve_1d_root_indexed(
                            lambda idx_s, vv, uu=u_need, f=fn: f(uu[idx_s], vv),
                            lambda idx_s, vv, uu=u_need, g=gfn: g(uu[idx_s], vv)[1],
                            np.full(len(u_need), v0),
                            np.full(len(u_need), v1),
                        )
                    c_lo = np.where(f1 <= 0.0, v1 + 1.0, c_lo)
                else:
                    need = (f0 > 0.0) & (f1 < 0.0)
                    if np.any(need):
                        u_need = ug[need]
                        c_hi[need] = _solve_1d_root_indexed(
                            lambda idx_s, vv, uu=u_need, f=fn: f(uu[idx_s], vv),
                            lambda idx_s, vv, uu=u_need, g=gfn: g(uu[idx_s], vv)[1],
                            np.full(len(u_need), v0),
                            np.full(len(u_need), v1),
                        )
                    c_hi = np.where(f0 <= 0.0, v0 - 1.0, c_hi)
                intervals = [
                    (np.maximum(lo_i, c_lo), np.minimum(hi_i, c_hi))
                    for lo_i, hi_i in intervals
                ]
            elif s2 < 0.0:
                v_ext_fn_c = v_ext_fns[idx_c]
                assert v_ext_fn_c is not None
                v_ext = v_ext_fn_c(ug)
                f_ext = fn(ug, v_ext)
                c_lo = np.full(n_u, v0, dtype=np.float64)
                c_hi = np.full(n_u, v1, dtype=np.float64)
                need_lo = (f_ext > 0.0) & (f0 < 0.0)
                if np.any(need_lo):
                    u_nl = ug[need_lo]
                    c_lo[need_lo] = _solve_1d_root_indexed(
                        lambda idx_s, vv, uu=u_nl, f=fn: f(uu[idx_s], vv),
                        lambda idx_s, vv, uu=u_nl, g=gfn: g(uu[idx_s], vv)[1],
                        np.full(len(u_nl), v0),
                        v_ext[need_lo],
                    )
                need_hi = (f_ext > 0.0) & (f1 < 0.0)
                if np.any(need_hi):
                    u_nh = ug[need_hi]
                    c_hi[need_hi] = _solve_1d_root_indexed(
                        lambda idx_s, vv, uu=u_nh, f=fn: f(uu[idx_s], vv),
                        lambda idx_s, vv, uu=u_nh, g=gfn: g(uu[idx_s], vv)[1],
                        v_ext[need_hi],
                        np.full(len(u_nh), v1),
                    )
                c_lo = np.where(f_ext <= 0.0, v1 + 1.0, c_lo)
                intervals = [
                    (np.maximum(lo_i, c_lo), np.minimum(hi_i, c_hi))
                    for lo_i, hi_i in intervals
                ]
            else:
                v_ext_fn_c = v_ext_fns[idx_c]
                assert v_ext_fn_c is not None
                v_ext = v_ext_fn_c(ug)
                f_ext = fn(ug, v_ext)
                if np.all(f_ext >= 0.0):
                    continue
                c1_hi = np.where(f_ext >= 0.0, v_ext, v0 - 1.0)
                need_1 = (f_ext < 0.0) & (f0 > 0.0)
                if np.any(need_1):
                    u_n1 = ug[need_1]
                    c1_hi[need_1] = _solve_1d_root_indexed(
                        lambda idx_s, vv, uu=u_n1, f=fn: f(uu[idx_s], vv),
                        lambda idx_s, vv, uu=u_n1, g=gfn: g(uu[idx_s], vv)[1],
                        np.full(len(u_n1), v0),
                        v_ext[need_1],
                    )
                c2_lo = np.where(f_ext >= 0.0, v_ext, v1 + 1.0)
                need_2 = (f_ext < 0.0) & (f1 > 0.0)
                if np.any(need_2):
                    u_n2 = ug[need_2]
                    c2_lo[need_2] = _solve_1d_root_indexed(
                        lambda idx_s, vv, uu=u_n2, f=fn: f(uu[idx_s], vv),
                        lambda idx_s, vv, uu=u_n2, g=gfn: g(uu[idx_s], vv)[1],
                        v_ext[need_2],
                        np.full(len(u_n2), v1),
                    )
                new_ivs: list[tuple[np.ndarray, np.ndarray]] = []
                for lo_i, hi_i in intervals:
                    lo1, hi1 = lo_i, np.minimum(hi_i, c1_hi)
                    if np.any(hi1 > lo1 + 1e-15 * (v1 - v0)):
                        new_ivs.append((lo1, hi1))
                    lo2, hi2 = np.maximum(lo_i, c2_lo), hi_i
                    if np.any(hi2 > lo2 + 1e-15 * (v1 - v0)):
                        new_ivs.append((lo2, hi2))
                intervals = new_ivs
                if not intervals:
                    break

        for lo_arr, hi_arr in intervals:
            valid = hi_arr > lo_arr + 1e-15 * (v1 - v0)
            if not np.any(valid):
                continue
            ug_v = ug[valid]
            wu_v = wu[valid]
            lo_v = lo_arr[valid]
            hi_v = hi_arr[valid]
            if use_sinh and sinh_center is not None:
                u_s, v_s, d_p = sinh_center
                dv_arr = np.hypot(ug_v - u_s, d_p)
                r_idx, vg_f, wv_f = _sinh_1d_bucketed(
                    lo_v, hi_v, v_s, dv_arr, n_per=sinh_n_per, ds_max=2.4
                )
                us_u.append(ug_v[r_idx])
                vs_u.append(vg_f)
                ws_u.append(wu_v[r_idx] * wv_f)
            else:
                vg_2d = (
                    0.5 * (hi_v - lo_v)[:, None] * t_gl[None, :]
                    + 0.5 * (lo_v + hi_v)[:, None]
                )
                wv_2d = 0.5 * (hi_v - lo_v)[:, None] * w_gl[None, :]
                us_u.append(
                    np.broadcast_to(ug_v[:, None], vg_2d.shape).ravel()
                )
                vs_u.append(vg_2d.ravel())
                ws_u.append((wu_v[:, None] * wv_2d).ravel())

    if not ws_u:
        return np.empty(0), np.empty(0), np.empty(0)
    return np.concatenate(us_u), np.concatenate(vs_u), np.concatenate(ws_u)
