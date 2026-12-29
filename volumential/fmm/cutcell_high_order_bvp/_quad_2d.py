# SPDX-License-Identifier: MIT
"""1D root-finders, composite-sinh rules, and 2D implicit-domain quadrature."""

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm.cutcell_high_order_bvp._basis import (
    _UNIT_5_UF,
    _UNIT_5_VF,
    _cached_leggauss,
    _composite_gl,
)


if TYPE_CHECKING:
    from collections.abc import Callable

def _solve_1d_root_vec(
    f: Callable[[np.ndarray], np.ndarray],
    df: Callable[[np.ndarray], np.ndarray],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-15,
    max_iter: int = 60,
) -> np.ndarray:
    """Vectorized safeguarded Newton-bisection root solver on ``[lo, hi]``."""
    a = lo.astype(np.float64, copy=True)
    b = hi.astype(np.float64, copy=True)
    n_tot = len(a)
    if n_tot == 0:
        return a
    fa = f(a)
    fb = f(b)
    init_span = np.abs(b - a)
    x_scale = np.maximum(init_span, np.maximum(np.abs(a), np.abs(b)))
    f_scale = np.maximum(np.abs(fa), np.abs(fb))
    eff_ftol = max(tol, 8e-15)
    eff_xtol = max(tol, 4e-15)
    f_tol = eff_ftol * np.maximum(f_scale, 1e-300)
    x_tol = eff_xtol * np.maximum(x_scale, 1e-300)
    step_ftol = 1e-11 * np.maximum(f_scale, 1e-300)

    x = np.where(
        np.abs(fa) <= f_tol,
        a,
        np.where(np.abs(fb) <= f_tol, b, 0.5 * (a + b)),
    )
    converged = (
        (np.abs(fa) <= f_tol)
        | (np.abs(fb) <= f_tol)
        | ((b - a) <= x_tol)
    )
    for _ in range(max_iter):
        if np.all(converged):
            break
        fx = f(x)
        newly_conv = (~converged) & (
            (np.abs(fx) <= f_tol) | ((b - a) <= x_tol)
        )
        converged = converged | newly_conv
        if np.all(converged):
            dfx = df(x)
            valid_n = np.abs(dfx) > 0.0
            x_pol = np.where(valid_n, x - fx / np.where(valid_n, dfx, 1.0), x)
            in_b = (x_pol >= a) & (x_pol <= b)
            x = np.where(in_b, x_pol, x)
            break
        same_as_a = (fa > 0.0) == (fx > 0.0)
        a = np.where(~converged & same_as_a, x, a)
        fa = np.where(~converged & same_as_a, fx, fa)
        b = np.where(~converged & ~same_as_a, x, b)
        dfx = df(x)
        valid_n = np.abs(dfx) > 0.0
        dx_n = np.where(valid_n, fx / np.where(valid_n, dfx, 1.0), np.inf)
        x_new = x - dx_n
        in_bracket = (x_new > a) & (x_new < b)
        step_conv = (
            (~converged)
            & valid_n
            & (np.abs(dx_n) <= x_tol)
            & (np.abs(fx) <= step_ftol)
        )
        x_clamped = np.clip(x_new, a, b)
        x_step = np.where(
            step_conv,
            x_clamped,
            np.where(in_bracket, x_new, 0.5 * (a + b)),
        )
        x = np.where(converged, x, x_step)
        converged = converged | step_conv
    return x


def _solve_1d_root_indexed(
    f_idx: Callable[[np.ndarray, np.ndarray], np.ndarray],
    df_idx: Callable[[np.ndarray, np.ndarray], np.ndarray],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-15,
    max_iter: int = 60,
) -> np.ndarray:
    """Active-masked Newton-bisection solver passing ``(active_idx, x_sub)``."""
    a = lo.astype(np.float64, copy=True)
    b = hi.astype(np.float64, copy=True)
    n_tot = len(a)
    if n_tot == 0:
        return a
    all_idx = np.arange(n_tot)
    fa = f_idx(all_idx, a)
    fb = f_idx(all_idx, b)
    init_span = np.abs(b - a)
    x_scale = np.maximum(init_span, np.maximum(np.abs(a), np.abs(b)))
    f_scale = np.maximum(np.abs(fa), np.abs(fb))
    eff_ftol = max(tol, 8e-15)
    eff_xtol = max(tol, 4e-15)
    f_tol = eff_ftol * np.maximum(f_scale, 1e-300)
    x_tol = eff_xtol * np.maximum(x_scale, 1e-300)
    step_ftol = 1e-11 * np.maximum(f_scale, 1e-300)

    x = np.where(
        np.abs(fa) <= f_tol,
        a,
        np.where(np.abs(fb) <= f_tol, b, 0.5 * (a + b)),
    )
    active = (
        (np.abs(fa) > f_tol)
        & (np.abs(fb) > f_tol)
        & ((b - a) > x_tol)
    )
    for _ in range(max_iter):
        if not np.any(active):
            break
        idx = np.nonzero(active)[0]
        xa = x[idx]
        fx = f_idx(idx, xa)
        aa = a[idx]
        ba = b[idx]
        faa = fa[idx]
        conv = (np.abs(fx) <= f_tol[idx]) | ((ba - aa) <= x_tol[idx])
        if np.any(conv):
            c_idx = idx[conv]
            xc = xa[conv]
            fxc = fx[conv]
            dfxc = df_idx(c_idx, xc)
            valid_c = np.abs(dfxc) > 0.0
            x_pol = np.where(
                valid_c, xc - fxc / np.where(valid_c, dfxc, 1.0), xc
            )
            in_b = (x_pol >= a[c_idx]) & (x_pol <= b[c_idx])
            x[c_idx] = np.where(in_b, x_pol, xc)
            active[c_idx] = False
        rem = ~conv
        if not np.any(rem):
            break
        r_idx = idx[rem]
        xr = xa[rem]
        fxr = fx[rem]
        ar = aa[rem]
        br = ba[rem]
        far = faa[rem]
        same_as_a = (far > 0.0) == (fxr > 0.0)
        ar = np.where(same_as_a, xr, ar)
        far = np.where(same_as_a, fxr, far)
        br = np.where(~same_as_a, xr, br)
        a[r_idx] = ar
        fa[r_idx] = far
        b[r_idx] = br
        dfxr = df_idx(r_idx, xr)
        valid_n = np.abs(dfxr) > 0.0
        dx_n = np.where(valid_n, fxr / np.where(valid_n, dfxr, 1.0), np.inf)
        x_new = xr - dx_n
        in_bracket = (x_new > ar) & (x_new < br)
        step_conv = (
            valid_n
            & (np.abs(dx_n) <= x_tol[r_idx])
            & (np.abs(fxr) <= step_ftol[r_idx])
        )
        x[r_idx] = np.where(
            step_conv,
            np.clip(x_new, ar, br),
            np.where(in_bracket, x_new, 0.5 * (ar + br)),
        )
        if np.any(step_conv):
            active[r_idx[step_conv]] = False
    return x


def _solve_1d_root_secant_vec(
    f: Callable[[np.ndarray], np.ndarray],
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-14,
    max_iter: int = 40,
) -> np.ndarray:
    """Vectorized safeguarded Illinois-secant/bisection solver on ``[lo, hi]``."""
    a = lo.astype(np.float64, copy=True)
    b = hi.astype(np.float64, copy=True)
    n_tot = len(a)
    if n_tot == 0:
        return a
    fa = f(a)
    fb = f(b)
    init_span = np.abs(b - a)
    x_scale = np.maximum(init_span, np.abs(a) + np.abs(b))
    f_scale = np.maximum(np.abs(fa), np.abs(fb))
    f_tol = tol * np.maximum(f_scale, 1e-300)
    x_tol = tol * np.maximum(x_scale, 1e-300)
    denom_tol = 1e-30 * np.maximum(f_scale, 1e-300)
    fa_w = fa.copy()
    fb_w = fb.copy()
    last_side = np.zeros(n_tot, dtype=np.int8)
    x_best = np.where(np.abs(fa) <= np.abs(fb), a, b)
    f_best = np.minimum(np.abs(fa), np.abs(fb))
    for it in range(max_iter):
        span = b - a
        converged = (span <= x_tol) | (f_best <= f_tol)
        if np.all(converged):
            break
        mid = 0.5 * (a + b)
        if it % 6 == 5:
            x = mid
        else:
            denom = fb_w - fa_w
            good_d = np.abs(denom) > denom_tol
            safe_d = np.where(good_d, denom, 1.0)
            x_sec = np.where(good_d, a - fa_w * span / safe_d, mid)
            margin = 0.02 * span
            in_b = (x_sec > a + margin) & (x_sec < b - margin)
            x = np.where(in_b, x_sec, mid)
        x = np.where(converged, x_best, x)
        fx = f(x)
        abs_fx = np.abs(fx)
        better = (~converged) & (abs_fx < f_best)
        x_best = np.where(better, x, x_best)
        f_best = np.where(better, abs_fx, f_best)
        same_a = (~converged) & ((fa > 0.0) == (fx > 0.0))
        same_b = (~converged) & (~same_a)
        a = np.where(same_a, x, a)
        fa = np.where(same_a, fx, fa)
        fa_w = np.where(same_a, fx, fa_w)
        fb_w = np.where(same_a & (last_side == -1), 0.5 * fb_w, fb_w)
        b = np.where(same_b, x, b)
        fb = np.where(same_b, fx, fb)
        fb_w = np.where(same_b, fx, fb_w)
        fa_w = np.where(same_b & (last_side == 1), 0.5 * fa_w, fa_w)
        last_side = np.where(same_a, -1, np.where(same_b, 1, last_side))
    return x_best


def _solve_1d_root_secant_2d(
    f2: Callable[[np.ndarray, np.ndarray], np.ndarray],
    u_fixed: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    *,
    tol: float = 1e-14,
    max_iter: int = 40,
) -> np.ndarray:
    """Active-masked Illinois-secant solver for ``f2(u_fixed, v) = 0``."""
    a = lo.astype(np.float64, copy=True)
    b = hi.astype(np.float64, copy=True)
    n_tot = len(a)
    if n_tot == 0:
        return a
    fa = f2(u_fixed, a)
    fb = f2(u_fixed, b)
    init_span = np.abs(b - a)
    x_scale = np.maximum(init_span, np.abs(a) + np.abs(b))
    f_scale = np.maximum(np.abs(fa), np.abs(fb))
    f_tol = tol * np.maximum(f_scale, 1e-300)
    x_tol = tol * np.maximum(x_scale, 1e-300)
    denom_tol = 1e-30 * np.maximum(f_scale, 1e-300)
    fa_w = fa.copy()
    fb_w = fb.copy()
    last_side = np.zeros(n_tot, dtype=np.int8)
    x_best = np.where(np.abs(fa) <= np.abs(fb), a, b)
    f_best = np.minimum(np.abs(fa), np.abs(fb))
    active = ((b - a) > x_tol) & (f_best > f_tol)
    for it in range(max_iter):
        if not np.any(active):
            break
        idx = np.nonzero(active)[0]
        aa = a[idx]
        ba = b[idx]
        span = ba - aa
        mid = 0.5 * (aa + ba)
        if it % 6 == 5:
            xa = mid
        else:
            faw = fa_w[idx]
            fbw = fb_w[idx]
            denom = fbw - faw
            good_d = np.abs(denom) > denom_tol[idx]
            safe_d = np.where(good_d, denom, 1.0)
            x_sec = np.where(good_d, aa - faw * span / safe_d, mid)
            margin = 0.02 * span
            in_b = (x_sec > aa + margin) & (x_sec < ba - margin)
            xa = np.where(in_b, x_sec, mid)
        fx = f2(u_fixed[idx], xa)
        abs_fx = np.abs(fx)
        fb_cur = f_best[idx]
        better = abs_fx < fb_cur
        x_best[idx] = np.where(better, xa, x_best[idx])
        new_fb = np.where(better, abs_fx, fb_cur)
        f_best[idx] = new_fb
        same_a = (fa[idx] > 0.0) == (fx > 0.0)
        same_b = ~same_a
        ls = last_side[idx]
        a[idx] = np.where(same_a, xa, aa)
        fa[idx] = np.where(same_a, fx, fa[idx])
        fa_w[idx] = np.where(
            same_a, fx, np.where(same_b & (ls == 1), 0.5 * fa_w[idx], fa_w[idx])
        )
        b[idx] = np.where(same_b, xa, ba)
        fb[idx] = np.where(same_b, fx, fb[idx])
        fb_w[idx] = np.where(
            same_b, fx, np.where(same_a & (ls == -1), 0.5 * fb_w[idx], fb_w[idx])
        )
        last_side[idx] = np.where(same_a, -1, 1)
        active[idx] = ((b[idx] - a[idx]) > x_tol[idx]) & (new_fb > f_tol[idx])
    return x_best


def _find_1d_roots_with_extrema_vec(
    f: Callable[[np.ndarray], np.ndarray],
    df: Callable[[np.ndarray], np.ndarray],
    a: float,
    b: float,
    n_scan: int = 12,
) -> list[float]:
    """Find all 1D roots of ``f`` on ``[a, b]`` including tangent extrema."""
    xs = np.linspace(a, b, n_scan + 1)
    dfs = df(xs)
    cand_pts: list[float] = [float(xs[0])]
    # Solve extrema (df = 0) to machine precision so narrow ridges/slivers are
    # always bracketed cleanly on both sides, ignoring pure roundoff flips
    # along a flat/constant ridge where |df| ~ 1e-16.
    df_scale = float(np.max(np.abs(dfs)))
    if df_scale > 0.0:
        df_sc = np.nonzero(
            (dfs[:-1] * dfs[1:] < 0.0)
            & (np.maximum(np.abs(dfs[:-1]), np.abs(dfs[1:])) > 1e-12 * df_scale)
        )[0]
        if len(df_sc) > 0:
            ext_pts = _solve_1d_root_secant_vec(
                df, xs[df_sc], xs[df_sc + 1], tol=1e-8, max_iter=16
            )
            cand_pts.extend(float(v) for v in ext_pts)
    cand_pts.extend(float(v) for v in xs[1:])
    grid = np.array(sorted(cand_pts), dtype=np.float64)
    fg = f(grid)
    sc = np.nonzero(fg[:-1] * fg[1:] <= 0.0)[0]
    if len(sc) == 0:
        return []
    roots = _solve_1d_root_vec(f, df, grid[sc], grid[sc + 1])
    return [float(r) for r in roots if a < r < b]


def _assemble_3d_points(
    axis: int,
    const_val: float | np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
) -> np.ndarray:
    """Place ``(u, v)`` on non-``axis`` coordinates and ``const_val`` on ``axis``."""
    n = len(u)
    other = [d for d in range(3) if d != axis]
    pts = np.empty((n, 3), dtype=np.float64)
    pts[:, axis] = const_val
    pts[:, other[0]] = u
    pts[:, other[1]] = v
    return pts


def _sinh_1d_composite_scalar(
    a: float,
    b: float,
    x_star: float,
    delta: float,
    *,
    n_per: int = 14,
    ds_max: float = 2.4,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite sinh-transformed Gauss-Legendre rule on ``[a, b]`` near ``x_star``.

    Maps ``x(s) = x_star + delta * sinh(s)`` with ``s`` partitioned into uniform
    panels of width ``<= ds_max`` (split at ``s = 0`` if inside) so the complex
    poles at ``s = +/- i * pi / 2`` remain strictly outside a wide Bernstein
    ellipse for all ``delta > 0`` down to ``1e-12``.
    """
    span = b - a
    if span <= 0.0:
        return np.empty(0, dtype=np.float64), np.empty(0, dtype=np.float64)
    if delta >= 0.9 * span:
        t, w = _cached_leggauss(n_per)
        return 0.5 * span * t + 0.5 * (a + b), 0.5 * span * w

    d_eff = max(float(delta), 1e-13 * span)
    s_lo = math.asinh((a - x_star) / d_eff)
    s_hi = math.asinh((b - x_star) / d_eff)

    if s_lo < -0.25 and s_hi > 0.25:
        n1 = max(1, math.ceil(-s_lo / ds_max))
        n2 = max(1, math.ceil(s_hi / ds_max))
        e1 = np.linspace(s_lo, 0.0, n1 + 1)
        e2 = np.linspace(0.0, s_hi, n2 + 1)
        edges = np.concatenate([e1[:-1], e2])
    else:
        n_seg = max(1, math.ceil((s_hi - s_lo) / ds_max))
        edges = np.linspace(s_lo, s_hi, n_seg + 1)

    s, ws = _composite_gl(edges, n_per)
    x = np.clip(x_star + d_eff * np.sinh(s), a, b)
    wx = ws * d_eff * np.cosh(s)
    return x, wx


def _sinh_1d_bucketed(
    a_arr: np.ndarray,
    b_arr: np.ndarray,
    x_star: float,
    delta_arr: np.ndarray,
    *,
    n_per: int = 14,
    ds_max: float = 2.4,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 1D composite-sinh quadrature across ``M`` intervals by ``n_seg``.

    Returns ``(row_idx, x_flat, w_flat)`` so each interval ``i`` gets its own
    minimal segment count ``n_seg_i`` without wasting points on far rows.
    """
    m = len(a_arr)
    if m == 0:
        empty_i = np.empty(0, dtype=np.int64)
        empty_f = np.empty(0, dtype=np.float64)
        return empty_i, empty_f, empty_f

    spans = b_arr - a_arr
    dist_outside = np.maximum(np.maximum(a_arr - x_star, 0.0), x_star - b_arr)
    d_eff = np.maximum(
        np.maximum(delta_arr, 0.5 * dist_outside),
        1e-12 * np.maximum(spans, 1e-300),
    )
    # Intervals where delta >= 0.9 * span just use plain GL!
    plain_mask = d_eff >= 0.9 * spans

    idx_out: list[np.ndarray] = []
    x_out: list[np.ndarray] = []
    w_out: list[np.ndarray] = []

    if np.any(plain_mask):
        p_idx = np.nonzero(plain_mask)[0]
        t, w = _cached_leggauss(n_per)
        a_p = a_arr[p_idx, None]
        b_p = b_arr[p_idx, None]
        xp = 0.5 * (b_p - a_p) * t[None, :] + 0.5 * (a_p + b_p)
        wp = 0.5 * (b_p - a_p) * w[None, :]
        idx_out.append(np.repeat(p_idx, n_per))
        x_out.append(xp.ravel())
        w_out.append(wp.ravel())

    sinh_mask = ~plain_mask
    if np.any(sinh_mask):
        s_idx = np.nonzero(sinh_mask)[0]
        a_s = a_arr[s_idx]
        b_s = b_arr[s_idx]
        d_s = d_eff[s_idx]
        s_lo = np.arcsinh((a_s - x_star) / d_s)
        s_hi = np.arcsinh((b_s - x_star) / d_s)
        # Split at 0 when strictly inside, preserving exact per-side panel counts
        # (n1 on [s_lo, 0], n2 on [0, s_hi]) so asymmetric near-seam intervals
        # never exceed ds_max on either side of s = 0.
        has_zero = (s_lo < -0.25) & (s_hi > 0.25)
        n1_arr = np.maximum(1, np.ceil(-s_lo / ds_max).astype(np.int64))
        n2_arr = np.maximum(1, np.ceil(s_hi / ds_max).astype(np.int64))
        n_single = np.maximum(1, np.ceil((s_hi - s_lo) / ds_max).astype(np.int64))
        # Group into buckets by (has_zero, n_seg_key) for vectorized evaluation
        for hz_flag in (False, True):
            sub_mask = has_zero == hz_flag
            sub = s_idx[sub_mask]
            if len(sub) == 0:
                continue
            a_b = a_s[sub_mask]
            b_b = b_s[sub_mask]
            d_b = d_s[sub_mask]
            lo_b = s_lo[sub_mask]
            hi_b = s_hi[sub_mask]
            if not hz_flag:
                ns_b = n_single[sub_mask]
                for ns_val in np.unique(ns_b):
                    k_m = ns_b == ns_val
                    rows = sub[k_m]
                    u_q, wu_q = _composite_gl(
                        np.linspace(0.0, 1.0, int(ns_val) + 1), n_per
                    )
                    ds = (hi_b[k_m] - lo_b[k_m])[:, None]
                    s_pts = lo_b[k_m, None] + ds * u_q[None, :]
                    ws_pts = ds * wu_q[None, :]
                    x_pts = np.clip(
                        x_star + d_b[k_m, None] * np.sinh(s_pts),
                        a_b[k_m, None],
                        b_b[k_m, None],
                    )
                    w_pts = ws_pts * d_b[k_m, None] * np.cosh(s_pts)
                    idx_out.append(np.repeat(rows, s_pts.shape[1]))
                    x_out.append(x_pts.ravel())
                    w_out.append(w_pts.ravel())
            else:
                pairs_b = np.column_stack([n1_arr[sub_mask], n2_arr[sub_mask]])
                for n1_val, n2_val in np.unique(pairs_b, axis=0):
                    k_m = (pairs_b[:, 0] == n1_val) & (pairs_b[:, 1] == n2_val)
                    rows = sub[k_m]
                    n_half1 = max(1, int(n1_val))
                    n_half2 = max(1, int(n2_val))
                    u1, wu1 = _composite_gl(
                        np.linspace(0.0, 1.0, n_half1 + 1), n_per
                    )
                    u2, wu2 = _composite_gl(
                        np.linspace(0.0, 1.0, n_half2 + 1), n_per
                    )
                    ds1 = (-lo_b[k_m])[:, None]
                    ds2 = hi_b[k_m][:, None]
                    s1 = lo_b[k_m, None] + ds1 * u1[None, :]
                    ws1 = ds1 * wu1[None, :]
                    s2 = ds2 * u2[None, :]
                    ws2 = ds2 * wu2[None, :]
                    s_pts = np.concatenate([s1, s2], axis=1)
                    ws_pts = np.concatenate([ws1, ws2], axis=1)
                    x_pts = np.clip(
                        x_star + d_b[k_m, None] * np.sinh(s_pts),
                        a_b[k_m, None],
                        b_b[k_m, None],
                    )
                    w_pts = ws_pts * d_b[k_m, None] * np.cosh(s_pts)
                    idx_out.append(np.repeat(rows, s_pts.shape[1]))
                    x_out.append(x_pts.ravel())
                    w_out.append(w_pts.ravel())

    return np.concatenate(idx_out), np.concatenate(x_out), np.concatenate(w_out)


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


def _duffy_rect_quadrature(
    u0: float,
    u1: float,
    v0: float,
    v1: float,
    u_star: float,
    v_star: float,
    n_duffy: int = 12,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact 8-right-triangle polar Duffy rule on ``[u0, u1] x [v0, v1]``.

    Splits ``[u0, u1] x [v0, v1]`` into up to 4 axis-aligned quadrants around
    ``(u_star, v_star)``, splits each quadrant along its diagonal into two right
    triangles, and integrates in exact polar coordinates ``(theta, rho)`` so
    even ``10^6 : 1`` skinny triangles near an edge integrate ``1/r`` to full
    machine precision.
    """
    t, w = _cached_leggauss(n_duffy)
    s_ref = 0.5 * (t + 1.0)
    ws_ref = 0.5 * w
    u_side = max(u1 - u0, 1e-30)
    v_side = max(v1 - v0, 1e-30)
    du_tol = max(1e-13 * u_side, 1e-13 * max(abs(u0), abs(u1)))
    dv_tol = max(1e-13 * v_side, 1e-13 * max(abs(v0), abs(v1)))
    area_tol = 1e-26 * u_side * v_side

    us, vs, ws = [], [], []
    quadrants = (
        (u1 - u_star, v1 - v_star, +1.0, +1.0),
        (u_star - u0, v1 - v_star, -1.0, +1.0),
        (u_star - u0, v_star - v0, -1.0, -1.0),
        (u1 - u_star, v_star - v0, +1.0, -1.0),
    )
    for du, dv, su, sv in quadrants:
        if du <= du_tol or dv <= dv_tol or du * dv <= area_tol:
            continue
        # Right triangle 1: leg du along u, tan(theta) = sinh(eta), eta in [0, asinh]
        # R = du*cosh(eta), dth = deta/cosh(eta) => (r dr dth)/r = du drho deta
        # is CONSTANT 1.0 with ZERO pole even for 10^12 : 1 skinny triangles!
        eta1_max = math.asinh(dv / du)
        eta1 = eta1_max * s_ref
        weta1 = eta1_max * ws_ref
        c1 = np.cosh(eta1)
        sh1 = np.sinh(eta1)
        # r = s_ref * du * cosh(eta); u-u* = s_ref*du, v-v* = s_ref*du*sinh(eta)
        # Area Jacobian = r * dr * dtheta = (s_ref * du^2 * cosh(eta)) ds d(eta)
        w1 = (ws_ref * s_ref)[:, None] * (du * du * c1 * weta1)[None, :]
        us.append(
            (
                u_star + su * (s_ref * du)[:, None] * np.ones_like(eta1)[None, :]
            ).ravel()
        )
        vs.append((v_star + sv * (s_ref * du)[:, None] * sh1[None, :]).ravel())
        ws.append(w1.ravel())

        # Right triangle 2: leg dv along v, tan(alpha) = sinh(eta), eta in [0, asinh]
        eta2_max = math.asinh(du / dv)
        eta2 = eta2_max * s_ref
        weta2 = eta2_max * ws_ref
        c2 = np.cosh(eta2)
        sh2 = np.sinh(eta2)
        w2 = (ws_ref * s_ref)[:, None] * (dv * dv * c2 * weta2)[None, :]
        us.append((u_star + su * (s_ref * dv)[:, None] * sh2[None, :]).ravel())
        vs.append(
            (
                v_star + sv * (s_ref * dv)[:, None] * np.ones_like(eta2)[None, :]
            ).ravel()
        )
        ws.append(w2.ravel())

    if not ws:
        return np.empty(0), np.empty(0), np.empty(0)
    return np.concatenate(us), np.concatenate(vs), np.concatenate(ws)
