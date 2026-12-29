# SPDX-License-Identifier: MIT
"""Sum-of-Gaussians kernel expansion, 1D box integrals, and term packing."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import lstsq, svd

from volumential.fmm.list1_sog_table._types import (
    MAX_HELMHOLTZ_KH,
    KernelKind,
    SOGKernelExpansion,
    _centrosymmetric_parity_blocks,
    _DenseBatch,
    _LooptyGroupCache,
    _LowrankBatch,
    _PackedTermGroup,
    _validate_kernel_and_param,
)
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


def _hsvd_exponential_fit(
    f_samples: np.ndarray,
    u_max: float,
    tol: float,
    *,
    real_only: bool,
    sample_weights: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Fit smooth uniform samples ``F(u_n)`` by a compact sum of exponentials.

    Uses the Hankel singular value decomposition / matrix-pencil method of
    Beylkin & Monzon (2005) on uniform samples over ``[0, u_max]``. Clamps the
    singular-value cutoff above the IEEE-754 Hankel noise floor and selects the
    best-conditioned rank around the threshold by minimizing the (optionally
    weighted) residual.
    """
    n = int(f_samples.size)
    l_rows = n // 2
    idx = np.arange(l_rows)[:, None] + np.arange(n - l_rows + 1)[None, :]
    hankel = f_samples[idx]
    u_mat, s_vals, _ = svd(hankel, full_matrices=False)
    if s_vals.size == 0 or float(s_vals[0]) == 0.0:
        dt = np.float64 if real_only else np.complex128
        return np.zeros(0, dtype=dt), np.zeros(0, dtype=dt)

    s0 = float(s_vals[0])
    # Never enter the IEEE-754 Hankel singular-value noise floor (~1e-15).
    eff_tol = max(float(tol), 2.0e-14)
    r0 = int(np.sum(s_vals > s0 * eff_tol))
    r0 = max(1, min(r0, l_rows - 1))
    # Cap candidate ranks to those clearly above numerical noise (~5e-15)
    r_max_clean = max(1, min(int(np.sum(s_vals > s0 * 5.0e-15)), l_rows - 1))
    candidates = sorted(
        {
            max(1, min(r, r_max_clean))
            for r in (r0 - 1, r0, r0 + 1)
            if 1 <= r <= r_max_clean
        }
    )

    du = float(u_max) / float(n - 1)
    u_grid = np.linspace(0.0, float(u_max), n)
    rw = (
        np.asarray(sample_weights, dtype=np.float64)
        if sample_weights is not None
        else np.ones(n, dtype=np.float64)
    )

    best_err = math.inf
    best_coeffs: np.ndarray | None = None
    best_betas: np.ndarray | None = None

    for rank in candidates:
        u_r = u_mat[:, :rank]
        shift_res: Any = lstsq(u_r[:-1, :], u_r[1:, :])
        shift_op = np.asarray(shift_res[0])
        poles = np.linalg.eigvals(shift_op)

        keep = (np.abs(poles) > 1.0e-12) & (np.abs(poles) < 1.05)
        poles = poles[keep]
        betas = -np.log(poles) / du
        if real_only:
            is_real = np.abs(np.imag(betas)) < 1.0e-5 * np.maximum(
                1.0, np.abs(betas)
            )
            betas = np.real(betas[is_real])
            betas = np.clip(betas, 0.0, None)
            betas = np.sort(betas)
            if betas.size > 1:
                unique_b = [float(betas[0])]
                for val in betas[1:]:
                    if abs(float(val) - unique_b[-1]) > 1.0e-7 * max(
                        1.0, abs(unique_b[-1])
                    ):
                        unique_b.append(float(val))
                betas = np.asarray(unique_b, dtype=np.float64)
            else:
                betas = np.asarray(betas, dtype=np.float64)
            if betas.size == 0:
                betas = np.asarray([0.0], dtype=np.float64)
        else:
            betas = np.asarray(betas, dtype=np.complex128)
            if betas.size == 0:
                betas = np.asarray([0.0 + 0.0j], dtype=np.complex128)

        vand = np.exp(-np.outer(u_grid, betas))
        coeff_res: Any = lstsq(vand * rw[:, None], f_samples * rw)
        coeffs = np.asarray(coeff_res[0])
        fit_err = float(np.max(np.abs((vand @ coeffs - f_samples) * rw)))
        if fit_err < best_err:
            best_err = fit_err
            best_coeffs = coeffs
            best_betas = betas

    assert best_coeffs is not None and best_betas is not None
    if real_only:
        return (
            np.ascontiguousarray(np.real(best_coeffs), dtype=np.float64),
            np.ascontiguousarray(np.real(best_betas), dtype=np.float64),
        )
    return (
        np.ascontiguousarray(best_coeffs, dtype=np.complex128),
        np.ascontiguousarray(best_betas, dtype=np.complex128),
    )




def build_sog_kernel_expansion(
    kernel: KernelKind,
    param: float,
    quad_order: int,
    *,
    box_extent: float = 1.0,
    tol: float = 1.0e-10,
) -> SOGKernelExpansion:
    """Construct a compact Sum-of-Gaussians expansion for 3D List 1 integrals.

    Credits published Gaussian-sum representations (Beylkin & Monzon 2005,
    2010; Askham & Cerfon 2017; Greengard & Jiang 2018): discretizes the
    exact log-scale Gaussian integral with Poisson-summation spacing
    :math:`h_s`, compresses smooth low-:math:`\\alpha` or Helmholtz remainder
    tails via HSVD, and sums the large-:math:`\\alpha` tail analytically into
    ``(c0, c1, c2)``.

    :arg kernel: ``"laplace"``, ``"yukawa"``, or ``"helmholtz"``.
    :arg param: Kernel parameter (:math:`\\kappa > 0` for Yukawa,
        :math:`k > 0` for Helmholtz, ``0.0`` for Laplace).
    :arg quad_order: 1D Gauss--Legendre order :math:`q \\ge 2`.
    :arg box_extent: Physical box width :math:`h > 0`.
    :arg tol: Target relative accuracy in ``(0, 1)``.
    :returns: :class:`SOGKernelExpansion` with weights and tail moments scaled
        to *box_extent*.
    """
    kind, p_val, _ = _validate_kernel_and_param(kernel, param)
    q = int(quad_order)
    if q < 2:
        raise ValueError(f"quad_order must be >= 2, got {quad_order!r}")
    h = float(box_extent)
    if not math.isfinite(h) or h <= 0.0:
        raise ValueError(f"box_extent must be finite and > 0, got {box_extent!r}")
    tol_f = float(tol)
    if not math.isfinite(tol_f) or not (0.0 < tol_f < 1.0):
        raise ValueError(f"tol must lie in (0, 1), got {tol!r}")

    scaled_p = p_val * h
    if kind == "helmholtz" and scaled_p > MAX_HELMHOLTZ_KH:
        raise ValueError(
            f"helmholtz SOG tables require param * box_extent <= "
            f"{MAX_HELMHOLTZ_KH}, got {scaled_p!r}"
        )
    r_max = 2.0 * math.sqrt(3.0)
    u_max = r_max * r_max
    xi_raw, _ = leggauss(q)
    d_bdy = 0.5 * (1.0 - float(xi_raw[-1]))

    # Choose log-scale trapezoidal step h_s from Poisson summation bound
    # 2 * exp(-pi^2 / (2 h_s)) <= tol / safety_factor.
    safety = 1000.0 if kind == "helmholtz" else 100.0
    h_s = (math.pi * math.pi) / (2.0 * math.log(safety / tol_f))

    # Choose t_max so tail Gaussians decay below tol before the nearest face
    # from the outermost GL node AND the k=3 Laplacian tail is negligible even
    # at corner nodes of full-degree high-order polynomials.
    x_cut = math.sqrt(math.log(25.0 / tol_f))
    t_max = max(1.6 * x_cut / d_bdy, 50.0 * q)
    k_max = math.ceil(math.log(t_max) / h_s)
    scale_h2 = h * h

    if kind == "laplace":
        k_min = math.floor(math.log(1.0 / r_max) / h_s)
        ks = np.arange(k_min, k_max + 1, dtype=np.float64)
        t_mid = np.exp(ks * h_s)
        a_mid = t_mid * t_mid
        w_mid = (h_s * t_mid) / (2.0 * math.pi**1.5)

        # Compress infinite lower discrete tail k < k_min via real HSVD
        u_grid = np.linspace(0.0, u_max, 121)
        k_lo = np.arange(k_min - 220, k_min, dtype=np.float64)
        t_lo = np.exp(k_lo * h_s)
        w_lo = (h_s * t_lo) / (2.0 * math.pi**1.5)
        f_lo = np.exp(-np.outer(u_grid, t_lo * t_lo)) @ w_lo
        c_lo, b_lo = _hsvd_exponential_fit(
            f_lo, u_max, tol_f * 0.05, real_only=True
        )

        r_alphas = np.ascontiguousarray(
            np.concatenate([b_lo, a_mid]), dtype=np.float64
        )
        r_weights = np.ascontiguousarray(
            scale_h2 * np.concatenate([c_lo, w_mid]), dtype=np.float64
        )
        c_alphas = np.zeros(0, dtype=np.complex128)
        c_weights = np.zeros(0, dtype=np.complex128)

        s_next = (k_max + 1) * h_s
        c0 = 0.5 * h_s * math.exp(-2.0 * s_next) / (1.0 - math.exp(-2.0 * h_s))
        c1 = 0.125 * h_s * math.exp(-4.0 * s_next) / (1.0 - math.exp(-4.0 * h_s))
        c2 = (
            (1.0 / 64.0)
            * h_s
            * math.exp(-6.0 * s_next)
            / (1.0 - math.exp(-6.0 * h_s))
        )
        tail = (scale_h2 * c0, scale_h2 * c1, scale_h2 * c2)
        return SOGKernelExpansion(
            real_weights=r_weights,
            real_alphas=r_alphas,
            complex_weights=c_weights,
            complex_alphas=c_alphas,
            tail_moments=tail,
            h_s=h_s,
            t_max=math.exp(k_max * h_s),
        )

    if kind == "yukawa":
        t_min = scaled_p / math.sqrt(4.0 * math.log(120.0 / tol_f))
        k_split = math.floor(math.log(1.0 / r_max) / h_s)
        k_min = (
            max(math.floor(math.log(t_min) / h_s), k_split - 220)
            if t_min > 0.0
            else k_split - 220
        )
        if k_min < k_split:
            ks = np.arange(k_split, k_max + 1, dtype=np.float64)
            k_lo = np.arange(k_min, k_split, dtype=np.float64)
            t_lo = np.exp(k_lo * h_s)
            a_lo = t_lo * t_lo
            w_lo = (
                (h_s * t_lo)
                * np.exp(-0.25 * (scaled_p * scaled_p) / a_lo)
                / (2.0 * math.pi**1.5)
            )
            u_grid = np.linspace(0.0, u_max, 121)
            f_lo = np.exp(-np.outer(u_grid, a_lo)) @ w_lo
            c_lo, b_lo = _hsvd_exponential_fit(
                f_lo, u_max, tol_f * 0.05, real_only=True
            )
        else:
            ks = np.arange(k_min, k_max + 1, dtype=np.float64)
            c_lo = np.zeros(0, dtype=np.float64)
            b_lo = np.zeros(0, dtype=np.float64)

        t_mid = np.exp(ks * h_s)
        a_mid = t_mid * t_mid
        w_mid = (
            (h_s * t_mid)
            * np.exp(-0.25 * (scaled_p * scaled_p) / a_mid)
            / (2.0 * math.pi**1.5)
        )
        r_alphas = np.ascontiguousarray(
            np.concatenate([b_lo, a_mid]), dtype=np.float64
        )
        r_weights = np.ascontiguousarray(
            scale_h2 * np.concatenate([c_lo, w_mid]), dtype=np.float64
        )
        c_alphas = np.zeros(0, dtype=np.complex128)
        c_weights = np.zeros(0, dtype=np.complex128)

        k_hi = np.arange(k_max + 1, k_max + 221, dtype=np.float64)
        t_hi = np.exp(k_hi * h_s)
        a_hi = t_hi * t_hi
        w_hi = (
            (h_s * t_hi)
            * np.exp(-0.25 * (scaled_p * scaled_p) / a_hi)
            / (2.0 * math.pi**1.5)
        )
        m_base = w_hi * (math.pi / a_hi) ** 1.5
        c0 = float(np.sum(m_base))
        c1 = float(np.sum(m_base / (4.0 * a_hi)))
        c2 = float(np.sum(m_base / (32.0 * a_hi * a_hi)))
        tail = (scale_h2 * c0, scale_h2 * c1, scale_h2 * c2)
        return SOGKernelExpansion(
            real_weights=r_weights,
            real_alphas=r_alphas,
            complex_weights=c_weights,
            complex_alphas=c_alphas,
            tail_moments=tail,
            h_s=h_s,
            t_max=math.exp(k_max * h_s),
        )

    # Helmholtz: keep real singular part for t >= t_min and fit smooth even
    # remainder R_disc(r) = exp(i kh r) / (4 pi r) - G_sing(r) via complex HSVD.
    t_min = max(0.85, 0.72 * scaled_p)
    k_min = math.floor(math.log(t_min) / h_s)
    ks = np.arange(k_min, k_max + 1, dtype=np.float64)
    t_mid = np.exp(ks * h_s)
    a_mid = t_mid * t_mid
    w_mid = (
        (h_s * t_mid)
        * np.exp(0.25 * (scaled_p * scaled_p) / a_mid)
        / (2.0 * math.pi**1.5)
    )

    u_0 = 1.0e-3
    n_samp = max(181, math.ceil(18.0 * t_min * t_min) | 1)
    u_grid = np.linspace(u_0, u_max, n_samp)
    r_grid = np.sqrt(u_grid)
    k_inf = math.ceil(math.log(8.5 / math.sqrt(u_0)) / h_s)
    k_all = np.arange(k_min, k_inf + 1, dtype=np.float64)
    t_all = np.exp(k_all * h_s)
    a_all = t_all * t_all
    w_all = (
        (h_s * t_all)
        * np.exp(0.25 * (scaled_p * scaled_p) / a_all)
        / (2.0 * math.pi**1.5)
    )
    g_sing = np.exp(-np.outer(u_grid, a_all)) @ w_all
    g_exact = np.exp(1j * scaled_p * r_grid) / (4.0 * math.pi * r_grid)
    rem_vals = g_exact - g_sing

    # Weight least-squares by 1/|G(r)| = 4 pi r so relative accuracy holds out
    # to r_max = 2*sqrt(3), while staying above the float64 Hankel noise floor.
    c_rem, b_rem = _hsvd_exponential_fit(
        rem_vals,
        u_max - u_0,
        max(tol_f * 1.0e-2, 2.0e-14),
        real_only=False,
        sample_weights=4.0 * math.pi * r_grid,
    )
    c_rem = c_rem * np.exp(b_rem * u_0)

    k_hi = np.arange(k_max + 1, k_max + 221, dtype=np.float64)
    t_hi = np.exp(k_hi * h_s)
    a_hi = t_hi * t_hi
    w_hi = (
        (h_s * t_hi)
        * np.exp(0.25 * (scaled_p * scaled_p) / a_hi)
        / (2.0 * math.pi**1.5)
    )
    m_base = w_hi * (math.pi / a_hi) ** 1.5
    c0 = float(np.sum(m_base))
    c1 = float(np.sum(m_base / (4.0 * a_hi)))
    c2 = float(np.sum(m_base / (32.0 * a_hi * a_hi)))
    tail = (scale_h2 * c0, scale_h2 * c1, scale_h2 * c2)

    return SOGKernelExpansion(
        real_weights=np.ascontiguousarray(scale_h2 * w_mid, dtype=np.float64),
        real_alphas=np.ascontiguousarray(a_mid, dtype=np.float64),
        complex_weights=np.ascontiguousarray(scale_h2 * c_rem, dtype=np.complex128),
        complex_alphas=np.ascontiguousarray(b_rem, dtype=np.complex128),
        tail_moments=tail,
        h_s=h_s,
        t_max=math.exp(k_max * h_s),
    )


def _build_1d_gaussian_matrices(
    q_order: int, alphas: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Build exact 1D box-integral matrices ``(G_0, G_{+1})`` on ``[-0.5, 0.5]``.

    Uses localized adaptive Gauss--Legendre quadrature centered at
    :math:`x_i + \\Delta` with width :math:`O(\\alpha^{-1/2})` so integrals are
    accurate to ~15 digits even for very large :math:`\\alpha`. Exploits exact
    centrosymmetry of ``G_0`` to compute only ``ceil(q/2)`` rows.
    """
    q = int(q_order)
    alphas_arr = np.asarray(alphas)
    is_complex = np.iscomplexobj(alphas_arr)
    dtype = np.complex128 if is_complex else np.float64
    n_m = int(alphas_arr.size)
    g0 = np.zeros((n_m, q, q), dtype=dtype)
    gp = np.zeros((n_m, q, q), dtype=dtype)
    if n_m == 0:
        return g0, gp

    xi_raw, _ = leggauss(q)
    xi = 0.5 * xi_raw
    bary_w = barycentric_lagrange_weights(xi)

    n_sub = max(24, 2 * q + 10)
    gx, gw = leggauss(n_sub)
    # Pre-evaluate Lagrange basis on [-0.5, 0.5] for smooth terms (single panel)
    x_full = 0.5 * gx
    w_full = 0.5 * gw
    l_full = evaluate_lagrange_basis_1d_all(xi, x_full, weights=bary_w)
    half_q = (q + 1) // 2

    for m in range(n_m):
        alpha = alphas_arr[m]
        re_a = float(np.real(alpha))
        im_a = float(np.imag(alpha)) if is_complex else 0.0

        # Smooth terms with moderate |alpha|: vectorized single-panel GL!
        if re_a <= 1.5 and abs(im_a) <= 2.0:
            diff0 = xi[:, None] - x_full[None, :]
            g0[m] = (np.exp(-alpha * (diff0 * diff0)) * w_full[None, :]) @ l_full.T
            diffp = (xi[:, None] + 1.0) - x_full[None, :]
            gp[m] = (np.exp(-alpha * (diffp * diffp)) * w_full[None, :]) @ l_full.T
            continue

        sigma = (1.0 / math.sqrt(re_a)) if re_a > 1.0e-12 else 1.0e6
        r_cut = 6.5 * sigma

        # delta = 0 (first half of rows via centrosymmetry)
        for i in range(half_q):
            c = float(xi[i])
            lo = max(-0.5, c - r_cut)
            hi = min(0.5, c + r_cut)
            if hi <= lo:
                continue
            if re_a > 1.5:
                cuts = [lo]
                for p_cut in (c - 2.0 * sigma, c, c + 2.0 * sigma):
                    if lo < p_cut < hi:
                        cuts.append(p_cut)
                cuts.append(hi)
            else:
                n_pan = max(2, math.ceil(abs(im_a) / 1.5))
                cuts = np.linspace(lo, hi, n_pan + 1).tolist()
            a_arr = np.asarray(cuts[:-1], dtype=np.float64)
            b_arr = np.asarray(cuts[1:], dtype=np.float64)
            mid = 0.5 * (a_arr + b_arr)[:, None]
            half = 0.5 * (b_arr - a_arr)[:, None]
            x_q = (mid + half * gx[None, :]).ravel()
            w_q = (half * gw[None, :]).ravel()
            g_val = np.exp(-alpha * ((x_q - c) ** 2))
            l_vals = evaluate_lagrange_basis_1d_all(xi, x_q, weights=bary_w)
            row = l_vals @ (g_val * w_q)
            g0[m, i, :] = row
            if q - 1 - i != i:
                g0[m, q - 1 - i, :] = row[::-1]

        # delta = +1
        for i in range(q):
            c = float(xi[i]) + 1.0
            lo = max(-0.5, c - r_cut)
            hi = min(0.5, c + r_cut)
            if hi <= lo:
                continue
            if re_a > 1.5:
                cuts = [lo]
                p_cut = hi - 2.0 * sigma
                if lo < p_cut < hi:
                    cuts.append(p_cut)
                cuts.append(hi)
            else:
                n_pan = max(2, math.ceil(abs(im_a) / 1.5))
                cuts = np.linspace(lo, hi, n_pan + 1).tolist()
            a_arr = np.asarray(cuts[:-1], dtype=np.float64)
            b_arr = np.asarray(cuts[1:], dtype=np.float64)
            mid = 0.5 * (a_arr + b_arr)[:, None]
            half = 0.5 * (b_arr - a_arr)[:, None]
            x_q = (mid + half * gx[None, :]).ravel()
            w_q = (half * gw[None, :]).ravel()
            g_val = np.exp(-alpha * ((x_q - c) ** 2))
            l_vals = evaluate_lagrange_basis_1d_all(xi, x_q, weights=bary_w)
            gp[m, i, :] = l_vals @ (g_val * w_q)

    return g0, gp




def _pack_term_group(
    q: int,
    weights: np.ndarray,
    g0: np.ndarray,
    gp: np.ndarray,
    *,
    svd_tol: float,
    compress_offbox_svd: bool,
) -> _PackedTermGroup:
    """Pack ``(G_0, G_{+1})`` into parity blocks and compressed off-box factors."""
    is_c = np.iscomplexobj(weights) or np.iscomplexobj(g0)
    dt = np.complex128 if is_c else np.float64
    w_arr = np.ascontiguousarray(weights, dtype=dt)
    n_m = int(w_arr.size)
    q_ev = (q + 1) // 2
    q_od = q // 2

    e_blocks = np.zeros((n_m, q_ev, q_ev), dtype=dt)
    o_blocks = np.zeros((n_m, q_od, q_od), dtype=dt)
    off_mode = np.zeros(n_m, dtype=np.int32)
    off_rank = np.zeros(n_m, dtype=np.int32)
    off_u_pos = np.zeros(n_m, dtype=np.int32)
    off_v_pos = np.zeros(n_m, dtype=np.int32)
    off_d_pos = np.zeros(n_m, dtype=np.int32)

    u_chunks: list[np.ndarray] = []
    v_chunks: list[np.ndarray] = []
    d_chunks: list[np.ndarray] = []
    u_cur = 0
    v_cur = 0
    d_cur = 0

    for m in range(n_m):
        eb, ob = _centrosymmetric_parity_blocks(g0[m])
        e_blocks[m] = eb
        o_blocks[m] = ob

        # Reference scale for off-box truncation
        s0_max = float(np.linalg.norm(g0[m], 2))
        sp_norm = float(np.linalg.norm(gp[m], 2))
        ref_scale = max(s0_max, sp_norm, 1.0e-30)

        if sp_norm <= svd_tol * ref_scale:
            off_mode[m] = 0
            off_rank[m] = 0
            continue

        if compress_offbox_svd:
            u_m, s_m, vh_m = svd(gp[m], full_matrices=False)
            rank = int(np.sum(s_m > svd_tol * ref_scale))
            if rank == 0:
                off_mode[m] = 0
                off_rank[m] = 0
                continue
            if 2 * rank < q:
                sqrt_s = np.sqrt(s_m[:rank])
                u_fac = np.ascontiguousarray(
                    u_m[:, :rank] * sqrt_s[None, :], dtype=dt
                )
                v_fac = np.ascontiguousarray(
                    sqrt_s[:, None] * vh_m[:rank, :], dtype=dt
                )
                off_mode[m] = 1
                off_rank[m] = rank
                off_u_pos[m] = u_cur
                off_v_pos[m] = v_cur
                u_chunks.append(u_fac.ravel())
                v_chunks.append(v_fac.ravel())
                u_cur += q * rank
                v_cur += rank * q
                continue

        off_mode[m] = 2
        off_rank[m] = q
        off_d_pos[m] = d_cur
        d_chunks.append(np.ascontiguousarray(gp[m], dtype=dt).ravel())
        d_cur += q * q

    u_flat = (
        np.ascontiguousarray(np.concatenate(u_chunks), dtype=dt)
        if u_chunks
        else np.zeros(0, dtype=dt)
    )
    v_flat = (
        np.ascontiguousarray(np.concatenate(v_chunks), dtype=dt)
        if v_chunks
        else np.zeros(0, dtype=dt)
    )
    d_flat = (
        np.ascontiguousarray(np.concatenate(d_chunks), dtype=dt)
        if d_chunks
        else np.zeros(0, dtype=dt)
    )
    return _PackedTermGroup(
        is_complex=is_c,
        q=q,
        q_ev=q_ev,
        q_od=q_od,
        n_terms=n_m,
        weights=w_arr,
        e_blocks=np.ascontiguousarray(e_blocks, dtype=dt),
        o_blocks=np.ascontiguousarray(o_blocks, dtype=dt),
        off_mode=off_mode,
        off_rank=off_rank,
        off_u_pos=off_u_pos,
        off_v_pos=off_v_pos,
        off_d_pos=off_d_pos,
        u_flat=u_flat,
        v_flat=v_flat,
        d_flat=d_flat,
    )



# ---------------------------------------------------------------------------
# Compiled Loopty Native-C 3-stage separable SOG List-1 backend
# ---------------------------------------------------------------------------


def sog_native_c_available() -> bool:
    """Return ``True`` when the compiled Loopty Native-C SOG kernels are usable."""
    try:
        from volumential._runtime.native_c_backend import native_c_available
    except ImportError:
        return False
    return native_c_available()




def _prepare_loopty_group(grp: _PackedTermGroup) -> _LooptyGroupCache:
    """Split *_PackedTermGroup* into self-only, dense, and rank-batched arrays."""
    dt = np.dtype(np.complex128 if grp.is_complex else np.float64)
    q = grp.q
    self_idx = np.flatnonzero(grp.off_mode == 0)
    if self_idx.size > 0:
        s_w = np.ascontiguousarray(grp.weights[self_idx], dtype=dt)
        s_e = np.ascontiguousarray(grp.e_blocks[self_idx], dtype=dt)
        s_o = np.ascontiguousarray(grp.o_blocks[self_idx], dtype=dt)
    else:
        s_w = np.zeros(0, dtype=dt)
        s_e = np.zeros((0, grp.q_ev, grp.q_ev), dtype=dt)
        s_o = np.zeros((0, grp.q_od, grp.q_od), dtype=dt)

    dense_idx = np.flatnonzero(grp.off_mode == 2)
    dense_batch: _DenseBatch | None = None
    if dense_idx.size > 0:
        n_d = int(dense_idx.size)
        g_pos = np.empty((n_d, q, q), dtype=dt)
        g_neg = np.empty((n_d, q, q), dtype=dt)
        for k_i, m in enumerate(dense_idx):
            d0 = int(grp.off_d_pos[m])
            gp_m = grp.d_flat[d0 : d0 + q * q].reshape(q, q)
            g_pos[k_i] = gp_m
            g_neg[k_i] = gp_m[::-1, ::-1]
        dense_batch = _DenseBatch(
            weights=np.ascontiguousarray(grp.weights[dense_idx], dtype=dt),
            e_blocks=np.ascontiguousarray(grp.e_blocks[dense_idx], dtype=dt),
            o_blocks=np.ascontiguousarray(grp.o_blocks[dense_idx], dtype=dt),
            g_pos=np.ascontiguousarray(g_pos, dtype=dt),
            g_neg=np.ascontiguousarray(g_neg, dtype=dt),
        )

    lr_by_rank: dict[int, list[int]] = {}
    for m in np.flatnonzero(grp.off_mode == 1):
        r = int(grp.off_rank[m])
        lr_by_rank.setdefault(r, []).append(int(m))

    lr_batches: list[_LowrankBatch] = []
    for r in sorted(lr_by_rank):
        ms = np.asarray(lr_by_rank[r], dtype=np.int64)
        n_r = int(ms.size)
        u_pos = np.empty((n_r, q, r), dtype=dt)
        v_pos = np.empty((n_r, r, q), dtype=dt)
        u_neg = np.empty((n_r, q, r), dtype=dt)
        v_neg = np.empty((n_r, r, q), dtype=dt)
        for k_i, m in enumerate(ms):
            u0 = int(grp.off_u_pos[m])
            v0 = int(grp.off_v_pos[m])
            up_m = grp.u_flat[u0 : u0 + q * r].reshape(q, r)
            vp_m = grp.v_flat[v0 : v0 + r * q].reshape(r, q)
            u_pos[k_i] = up_m
            v_pos[k_i] = vp_m
            u_neg[k_i] = up_m[::-1, :]
            v_neg[k_i] = vp_m[:, ::-1]
        lr_batches.append(
            _LowrankBatch(
                rank=r,
                weights=np.ascontiguousarray(grp.weights[ms], dtype=dt),
                e_blocks=np.ascontiguousarray(grp.e_blocks[ms], dtype=dt),
                o_blocks=np.ascontiguousarray(grp.o_blocks[ms], dtype=dt),
                u_pos=np.ascontiguousarray(u_pos, dtype=dt),
                v_pos=np.ascontiguousarray(v_pos, dtype=dt),
                u_neg=np.ascontiguousarray(u_neg, dtype=dt),
                v_neg=np.ascontiguousarray(v_neg, dtype=dt),
            )
        )

    return _LooptyGroupCache(
        dtype=dt,
        self_weights=s_w,
        self_e_blocks=s_e,
        self_o_blocks=s_o,
        dense_batch=dense_batch,
        lowrank_batches=tuple(lr_batches),
    )


