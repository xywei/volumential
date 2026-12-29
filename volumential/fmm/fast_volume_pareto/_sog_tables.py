# SPDX-License-Identifier: MIT
"""Cached 1D Gaussian matrix and Sum-of-Gaussians expansion builders."""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import gammainc

from volumential.fmm.fast_volume_pareto.types import (
    _MAX_C_Q,
    ParetoKernelKind,
    pareto_native_c_available,
)
from volumential.fmm.list1_sog_table import (
    SOGKernelExpansion,
    _centrosymmetric_parity_blocks,
    _gl_second_derivative_1d,
    _pack_term_group,
    _PackedTermGroup,
    build_sog_kernel_expansion,
)
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


def _build_1d_gauss_mats_fast(
    q: int,
    alphas: np.ndarray,
    shifts: tuple[float, ...],
    scale_t: float,
    scale_s: float,
    *,
    use_c: bool = True,
) -> np.ndarray:
    """Build 1D Gaussian box-integral matrices ``(n_shifts, n_alphas, q, q)``."""
    al_arr = np.ascontiguousarray(alphas, dtype=np.float64)
    sh_arr = np.ascontiguousarray(shifts, dtype=np.float64)
    n_s = int(sh_arr.size)
    n_a = int(al_arr.size)
    out = np.zeros((n_s, n_a, q, q), dtype=np.float64)
    if n_s == 0 or n_a == 0:
        return out

    xi_raw, _ = leggauss(q)
    xi = np.ascontiguousarray(0.5 * xi_raw, dtype=np.float64)
    bw = np.ascontiguousarray(barycentric_lagrange_weights(xi), dtype=np.float64)
    n_gl = max(24, 2 * q + 10)
    gx, gw = leggauss(n_gl)
    gx_c = np.ascontiguousarray(gx, dtype=np.float64)
    gw_c = np.ascontiguousarray(gw, dtype=np.float64)

    if use_c and q <= _MAX_C_Q and pareto_native_c_available():
        from volumential.fmm._pareto_kernels import native_c_pareto_kernel

        kern = native_c_pareto_kernel(
            "build_1d_gauss_mats", "<f8", parallel=(n_s > 1)
        )
        kern(
            al_arr,
            sh_arr,
            float(scale_t),
            float(scale_s),
            xi,
            bw,
            gx_c,
            gw_c,
            out,
        )
        return out

    # Pure-NumPy fallback
    for is_idx, sh in enumerate(shifts):
        for m in range(n_a):
            alpha = float(al_arr[m])
            eff_a = alpha * scale_s * scale_s
            sigma = (1.0 / math.sqrt(eff_a)) if eff_a > 1.0e-12 else 1.0e6
            r_cut = 6.5 * sigma
            for i in range(q):
                c_y = (sh + scale_t * float(xi[i])) / scale_s
                lo = max(-0.5, c_y - r_cut)
                hi = min(0.5, c_y + r_cut)
                if hi <= lo:
                    continue
                cuts = [lo]
                if eff_a > 1.5:
                    for p_cut in (c_y - 2.0 * sigma, c_y, c_y + 2.0 * sigma):
                        if lo < p_cut < hi:
                            cuts.append(p_cut)
                cuts.append(hi)
                a_arr = np.asarray(cuts[:-1], dtype=np.float64)
                b_arr = np.asarray(cuts[1:], dtype=np.float64)
                mid = 0.5 * (a_arr + b_arr)[:, None]
                half = 0.5 * (b_arr - a_arr)[:, None]
                y_q = (mid + half * gx_c[None, :]).ravel()
                w_q = (half * gw_c[None, :]).ravel() * scale_s
                diff = (sh + scale_t * float(xi[i])) - scale_s * y_q
                g_val = np.exp(-alpha * (diff * diff))
                l_vals = evaluate_lagrange_basis_1d_all(xi, y_q, weights=bw)
                out[is_idx, m, i, :] = l_vals @ (g_val * w_q)
    return out


@lru_cache(maxsize=64)
def _build_cached_sog_expansion(
    kernel: ParetoKernelKind,
    param_q: float,
    quad_order: int,
    tol: float,
    cross_level_margin: bool,
) -> SOGKernelExpansion:
    """Cached SOG kernel expansion on unit box ``h = 1.0``.

    When *cross_level_margin* is ``True``, extends ``t_max`` by ``2x`` so the
    large-:math:`\\alpha` tail also vanishes before the nearest face of a
    half-width fine box touching a unit coarse box.
    """
    exp = build_sog_kernel_expansion(
        kernel, param_q, quad_order, box_extent=1.0, tol=tol
    )
    if not cross_level_margin:
        return exp
    # Extend upper k_max by ceil(log(2) / h_s) for half-size fine boxes
    h_s = exp.h_s
    extra_k = math.ceil(math.log(2.0) / h_s)
    k_cur = round(math.log(exp.t_max) / h_s)
    ks_ext = np.arange(k_cur + 1, k_cur + extra_k + 1, dtype=np.float64)
    t_ext = np.exp(ks_ext * h_s)
    a_ext = t_ext * t_ext
    if kernel == "laplace":
        w_ext = (h_s * t_ext) / (2.0 * math.pi**1.5)
        s_next = (k_cur + extra_k + 1) * h_s
        c0 = 0.5 * h_s * math.exp(-2.0 * s_next) / (1.0 - math.exp(-2.0 * h_s))
        c1 = 0.125 * h_s * math.exp(-4.0 * s_next) / (1.0 - math.exp(-4.0 * h_s))
        c2 = (
            (1.0 / 64.0)
            * h_s
            * math.exp(-6.0 * s_next)
            / (1.0 - math.exp(-6.0 * h_s))
        )
    else:
        w_ext = (
            (h_s * t_ext)
            * np.exp(-0.25 * (param_q * param_q) / a_ext)
            / (2.0 * math.pi**1.5)
        )
        k_hi = np.arange(
            k_cur + extra_k + 1, k_cur + extra_k + 221, dtype=np.float64
        )
        t_hi = np.exp(k_hi * h_s)
        a_hi = t_hi * t_hi
        w_hi = (
            (h_s * t_hi)
            * np.exp(-0.25 * (param_q * param_q) / a_hi)
            / (2.0 * math.pi**1.5)
        )
        m_base = w_hi * (math.pi / a_hi) ** 1.5
        c0 = float(np.sum(m_base))
        c1 = float(np.sum(m_base / (4.0 * a_hi)))
        c2 = float(np.sum(m_base / (32.0 * a_hi * a_hi)))
    return SOGKernelExpansion(
        real_weights=np.ascontiguousarray(
            np.concatenate([exp.real_weights, w_ext]), dtype=np.float64
        ),
        real_alphas=np.ascontiguousarray(
            np.concatenate([exp.real_alphas, a_ext]), dtype=np.float64
        ),
        complex_weights=exp.complex_weights,
        complex_alphas=exp.complex_alphas,
        tail_moments=(c0, c1, c2),
        h_s=h_s,
        t_max=math.exp((k_cur + extra_k) * h_s),
    )


def _build_dmk_local_sog_expansion(
    quad_order: int,
    sigma_over_b: float,
    kappa_b: float,
    tol: float,
    *,
    cross_level_margin: bool = False,
) -> SOGKernelExpansion:
    """Build compact SOG expansion for DMK local residual :math:`G_{\\mathrm{loc}}`.

    Discretizes :math:`G_{\\mathrm{loc}}(r; \\sigma) = \\int_0^{\\sigma^2/2}
    (4\\pi t)^{-3/2} e^{-r^2/(4t) - \\kappa^2 t} dt` on a unit box ``b = 1``
    using log-scale Gauss--Legendre quadrature over :math:`[t_{\\min}, \\sigma^2/2]`
    plus exact analytic heat-semigroup tail moments ``(c0, c1, c2)`` over
    :math:`(0, t_{\\min}]`.
    """
    q = int(quad_order)
    xi_raw, _ = leggauss(q)
    d_bdy = 0.5 * (1.0 - float(xi_raw[-1]))
    if cross_level_margin:
        d_bdy *= 0.5
    x_cut = math.sqrt(math.log(25.0 / tol))
    t_max_inv = max(1.6 * x_cut / d_bdy, 50.0 * q)
    t_min = 0.25 / (t_max_inv * t_max_inv)
    t_max = 0.5 * sigma_over_b * sigma_over_b
    if kappa_b > 0.0:
        t_max = min(t_max, math.log(100.0 / tol) / (kappa_b * kappa_b))
    t_min = min(t_min, t_max)

    # Exact heat-semigroup tail moments on (0, t_min]
    if kappa_b == 0.0:
        c0 = t_min
        c1 = 0.5 * t_min * t_min
        c2 = (t_min**3) / 6.0
    else:
        lam2 = kappa_b * kappa_b
        z = lam2 * t_min
        if z >= 1.0e-3:
            c0 = float(gammainc(1, z)) / lam2
            c1 = float(gammainc(2, z)) / (lam2 * lam2)
            c2 = float(gammainc(3, z)) / (lam2 * lam2 * lam2)
        else:
            ux, uw = leggauss(24)
            u = 0.5 * (ux + 1.0)
            w = 0.5 * uw
            dec = np.exp(-z * u)
            c0 = t_min * float(np.sum(w * dec))
            c1 = (t_min**2) * float(np.sum(w * u * dec))
            c2 = 0.5 * (t_min**3) * float(np.sum(w * (u * u) * dec))

    if t_max <= t_min * (1.0 + 1.0e-12):
        return SOGKernelExpansion(
            real_weights=np.zeros(0, dtype=np.float64),
            real_alphas=np.zeros(0, dtype=np.float64),
            complex_weights=np.zeros(0, dtype=np.complex128),
            complex_alphas=np.zeros(0, dtype=np.complex128),
            tail_moments=(c0, c1, c2),
            h_s=0.0,
            t_max=1.0 / math.sqrt(max(4.0 * t_min, 1.0e-300)),
        )

    s_min = math.log(t_min)
    s_max = math.log(t_max)
    pref = (4.0 * math.pi) ** (-1.5)
    r_test = np.concatenate([[0.0], np.geomspace(1.0e-4, 2.5, 140)])
    r_vol_w = 4.0 * math.pi * (r_test * r_test)

    def _rule(m_c: int) -> tuple[np.ndarray, np.ndarray]:
        sx, sw = leggauss(m_c)
        s = 0.5 * (s_max - s_min) * sx + 0.5 * (s_max + s_min)
        t = np.exp(s)
        alphas = 0.25 / t
        weights = pref * (0.5 * (s_max - s_min) * sw) * (t ** (-0.5))
        if kappa_b > 0.0:
            weights = weights * np.exp(-(kappa_b * kappa_b) * t)
        return alphas, weights

    a_ref, w_ref = _rule(112)
    val_ref = w_ref @ np.exp(-np.outer(a_ref, r_test * r_test))
    vn = max(float(np.trapezoid(val_ref * r_vol_w, r_test)), 1.0e-300)

    chosen_a, chosen_w = a_ref, w_ref
    for m_c in range(8, 81, 2):
        ac, wc = _rule(m_c)
        val_c = wc @ np.exp(-np.outer(ac, r_test * r_test))
        diff = np.abs(val_c - val_ref)
        err = max(
            float(np.trapezoid(diff * r_vol_w, r_test)) / vn,
            float(np.max(diff * r_vol_w * r_test)) / vn,
        )
        if err <= 0.05 * tol:
            chosen_a, chosen_w = ac, wc
            break

    return SOGKernelExpansion(
        real_weights=np.ascontiguousarray(chosen_w, dtype=np.float64),
        real_alphas=np.ascontiguousarray(chosen_a, dtype=np.float64),
        complex_weights=np.zeros(0, dtype=np.complex128),
        complex_alphas=np.zeros(0, dtype=np.complex128),
        tail_moments=(c0, c1, c2),
        h_s=(s_max - s_min) / max(int(chosen_a.size), 1),
        t_max=1.0 / math.sqrt(max(4.0 * t_min, 1.0e-300)),
    )


@lru_cache(maxsize=64)
def _build_cached_packed_sog_group(
    kernel: ParetoKernelKind,
    param_unit: float,
    quad_order: int,
    tol: float,
    compress_offbox_svd: bool,
    cross_level_margin: bool,
) -> tuple[SOGKernelExpansion, _PackedTermGroup, np.ndarray, np.ndarray]:
    """Cached unit-box SOG expansion, packed 1D factors, and parity ``D2``."""
    unit_exp = _build_cached_sog_expansion(
        kernel, param_unit, quad_order, tol, cross_level_margin
    )
    mats_same = _build_1d_gauss_mats_fast(
        quad_order, unit_exp.real_alphas, (0.0, 1.0), 1.0, 1.0
    )
    grp = _pack_term_group(
        quad_order,
        unit_exp.real_weights,
        mats_same[0],
        mats_same[1],
        svd_tol=0.001 * tol,
        compress_offbox_svd=compress_offbox_svd,
    )
    d2 = _gl_second_derivative_1d(quad_order)
    d2_e, d2_o = _centrosymmetric_parity_blocks(d2)
    return unit_exp, grp, d2_e, d2_o
