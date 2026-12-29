# SPDX-License-Identifier: MIT
"""Box-DMK window, radial Fourier, Chebyshev, transfer, and plane-wave tables."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.special import erf, erfc, erfcinv, erfcx

from volumential.fmm.fast_volume_pareto.types import (
    _INV_4PI,
    ParetoKernelKind,
)
from volumential.mesh.lagrange import (
    barycentric_lagrange_weights,
    evaluate_lagrange_basis_1d_all,
)


_SQRT2: float = math.sqrt(2.0)


_INV_PI: float = 1.0 / math.pi


_INV_8PI: float = 1.0 / (8.0 * math.pi)


_INV_2PI_32: float = 1.0 / ((2.0 * math.pi) ** 1.5)
_DMK_GL32_X, _DMK_GL32_W = leggauss(32)


_DMK_CHEB_DEG: int = 24


_DMK_CHEB_THETA = (2.0 * np.arange(_DMK_CHEB_DEG, dtype=np.float64) + 1.0) * (
    math.pi / (2.0 * _DMK_CHEB_DEG)
)


_DMK_CHEB_X = np.cos(_DMK_CHEB_THETA)


_DMK_CHEB_COS_MAT_T = np.ascontiguousarray(
    np.cos(
        np.arange(_DMK_CHEB_DEG, dtype=np.float64)[:, None]
        * _DMK_CHEB_THETA[None, :]
    ).T
)


@dataclass(frozen=True)
class _ParetoDMKLevelSpec:
    """Fourier plane-wave and Gaussian-scale specification for one 3D DMK level."""

    level: int
    box_extent: float
    sigma_fine: float
    sigma_coarse: float
    n_pw: int
    k_max: float
    h_pw: float
    k_1d: np.ndarray
    w_1d: np.ndarray


@dataclass(frozen=True)
class _ParetoDMKPlanSpec:
    """Complete multilevel 3D DMK kernel-splitting plan across tree levels."""

    dim: int
    root_extent: float
    nlevels: int
    eps: float
    sigma_leaf: float
    sigma_root: float
    root_level: _ParetoDMKLevelSpec
    diff_levels: tuple[_ParetoDMKLevelSpec, ...]


def _pareto_root_window_params(
    sigma_root: float, r_trunc: float
) -> tuple[float, float, float]:
    """Return ``(r_mid, s_win, r_support)`` for the smooth 3D root taper."""
    beta_est = r_trunc / (math.sqrt(3.0) * sigma_root)
    beta_win = min(max(beta_est + 0.5, 6.0), 9.0)
    s_win = sigma_root
    r_mid = r_trunc + beta_win * s_win
    r_support = r_mid + beta_win * s_win
    return r_mid, s_win, r_support


def _pareto_smooth_even_window(
    r: np.ndarray, r_mid: float, s_win: float
) -> np.ndarray:
    """Evaluate the cancellation-free even ``erfc`` taper window."""
    inv = 1.0 / (_SQRT2 * s_win)
    return 0.5 * (erfc((r - r_mid) * inv) - erfc((r + r_mid) * inv))


def _pareto_make_trapezoidal_grid(
    h_pw: float, k_target: float
) -> tuple[int, float, np.ndarray, np.ndarray]:
    """Construct a symmetric odd-length 1D trapezoidal Fourier grid."""
    m = max(1, math.ceil(k_target / h_pw))
    n_pw = 2 * m + 1
    k_1d = np.arange(-m, m + 1, dtype=np.float64) * h_pw
    w_1d = np.full(n_pw, h_pw, dtype=np.float64)
    k_max = float(m * h_pw)
    return n_pw, k_max, k_1d, w_1d


def _pareto_select_dmk_plan(
    root_extent: float, nlevels: int, eps: float
) -> _ParetoDMKPlanSpec:
    """Select 3D scalar DMK splitting scales and Fourier plane-wave grids."""
    root_ext = float(root_extent)
    if not math.isfinite(root_ext) or root_ext <= 0.0:
        raise ValueError(
            f"root_extent must be finite and positive, got {root_extent!r}"
        )
    eps_val = float(eps)
    if not math.isfinite(eps_val) or not (0.0 < eps_val < 1.0):
        raise ValueError(f"eps must satisfy 0 < eps < 1, got {eps!r}")

    beta_x = _SQRT2 * float(erfcinv(0.2 * eps_val))
    beta_k = max(beta_x, 2.0)
    for _ in range(6):
        arg = (2.0 / (3.0 * beta_k * beta_k)) / (0.1 * eps_val)
        beta_k = math.sqrt(2.0 * math.log(max(arg, math.e)))

    sigma_root = root_ext / beta_x
    sigma_leaf = sigma_root / (2**nlevels)

    r_trunc = math.sqrt(3.0) * root_ext
    _, _, r_supp = _pareto_root_window_params(sigma_root, r_trunc)
    h_root = (2.0 * math.pi) / (root_ext + r_supp)
    n_pw_r, k_max_r, k_1d_r, w_1d_r = _pareto_make_trapezoidal_grid(
        h_root, beta_k / sigma_root
    )
    root_level = _ParetoDMKLevelSpec(
        level=-1,
        box_extent=root_ext,
        sigma_fine=sigma_root,
        sigma_coarse=math.inf,
        n_pw=n_pw_r,
        k_max=k_max_r,
        h_pw=h_root,
        k_1d=k_1d_r,
        w_1d=w_1d_r,
    )

    diff_list: list[_ParetoDMKLevelSpec] = []
    for lev in range(nlevels):
        b_lev = root_ext * (0.5**lev)
        sigma_coarse = sigma_root * (0.5**lev)
        sigma_fine = 0.5 * sigma_coarse
        h_pw = (2.0 * math.pi) / (3.0 * b_lev)
        n_pw, k_max, k_1d, w_1d = _pareto_make_trapezoidal_grid(
            h_pw, beta_k / sigma_fine
        )
        diff_list.append(
            _ParetoDMKLevelSpec(
                level=lev,
                box_extent=b_lev,
                sigma_fine=sigma_fine,
                sigma_coarse=sigma_coarse,
                n_pw=n_pw,
                k_max=k_max,
                h_pw=h_pw,
                k_1d=k_1d,
                w_1d=w_1d,
            )
        )

    return _ParetoDMKPlanSpec(
        dim=3,
        root_extent=root_ext,
        nlevels=nlevels,
        eps=eps_val,
        sigma_leaf=sigma_leaf,
        sigma_root=sigma_root,
        root_level=root_level,
        diff_levels=tuple(diff_list),
    )


def _pareto_laplace_diff_symbol(
    k2: np.ndarray, sigma_fine: float, sigma_coarse: float
) -> np.ndarray:
    """Evaluate ``(exp(-sf^2 k^2 / 2) - exp(-sc^2 k^2 / 2)) / k^2`` stably."""
    ds2 = 0.5 * (sigma_coarse * sigma_coarse - sigma_fine * sigma_fine)
    u = ds2 * k2
    small = u < 1e-5
    u_safe = np.where(small, 1.0, u)
    ratio = np.where(
        small,
        1.0 - u * (0.5 - u * ((1.0 / 6.0) - u / 24.0)),
        -np.expm1(-u) / u_safe,
    )
    return ds2 * np.exp(-0.5 * sigma_fine * sigma_fine * k2) * ratio


def _pareto_laplace_smooth_radial_3d(r: np.ndarray, sigma: float) -> np.ndarray:
    """Evaluate 3D smooth Laplace kernel ``W_sigma(r)`` stably down to ``r = 0``."""
    xi = r / (_SQRT2 * sigma)
    small = xi < 1e-4
    r_safe = np.where(small, 1.0, r)
    xi2 = xi * xi
    return np.where(
        small,
        (_INV_2PI_32 / sigma) * (1.0 - xi2 * ((1.0 / 3.0) - xi2 / 10.0)),
        erf(xi) * (_INV_4PI / r_safe),
    )


def _pareto_yukawa_smooth_radial_3d(
    lam: float, r: np.ndarray, sigma: float
) -> np.ndarray:
    """Evaluate 3D smooth Yukawa kernel ``W_sigma(r)`` stably down to ``r = 0``."""
    x = r / (_SQRT2 * sigma)
    c = lam * sigma / _SQRT2
    small = x < 1e-2
    ec2 = math.exp(-c * c)
    two_inv_sqrt_pi = 2.0 / math.sqrt(math.pi)
    fp0 = ec2 * (two_inv_sqrt_pi - 2.0 * c * float(erfcx(c)))
    f3 = 4.0 * c * c * fp0 - 2.0 * two_inv_sqrt_pi * ec2
    f5 = 4.0 * c * c * f3 + 12.0 * two_inv_sqrt_pi * ec2
    x2 = x * x
    w_small = (_INV_4PI / (_SQRT2 * sigma)) * (
        fp0 + x2 * (f3 / 6.0 + x2 * (f5 / 120.0))
    )
    r_safe = np.where(small, 1.0, r)
    x_safe = np.where(small, 1.0, x)
    gauss_fac = np.exp(-(x_safe * x_safe + c * c))
    v_minus = c - x_safe
    pos = v_minus >= 0.0
    t_minus = np.where(
        pos,
        gauss_fac * erfcx(np.where(pos, v_minus, 0.0)),
        np.exp(-lam * r_safe) * erfc(np.where(pos, 0.0, v_minus)),
    )
    t_plus = gauss_fac * erfcx(c + x_safe)
    return np.where(small, w_small, (_INV_8PI / r_safe) * (t_minus - t_plus))


def _pareto_composite_gl_nodes(
    breakpoints: list[float], k_max: float, sigma_scale: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build composite 32-point Gauss--Legendre radial quadrature nodes/weights."""
    pts_sorted = sorted(set(breakpoints))
    all_r: list[np.ndarray] = []
    all_w: list[np.ndarray] = []
    for a, b in itertools.pairwise(pts_sorted):
        length = b - a
        if length <= 0.0:
            continue
        n_osc = max(1, math.ceil(length * max(k_max, 1.0) / 20.0))
        n_scl = max(1, math.ceil(length / max(6.0 * sigma_scale, 1e-12)))
        n_sub = max(n_osc, min(n_scl, 64))
        edges = np.linspace(a, b, n_sub + 1)
        left, right = edges[:-1, None], edges[1:, None]
        mid = 0.5 * (right + left)
        half = 0.5 * (right - left)
        all_r.append((half * _DMK_GL32_X[None, :] + mid).ravel())
        all_w.append((half * _DMK_GL32_W[None, :]).ravel())
    return np.concatenate(all_r), np.concatenate(all_w)


def _pareto_chunked_sinc_transform(
    k_arr: np.ndarray, r_nodes: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """Evaluate 3D isotropic radial FT ``sinc(k * r / pi) @ weights`` in chunks."""
    out = np.empty(k_arr.size, dtype=weights.dtype)
    for start in range(0, k_arr.size, 1024):
        kc = k_arr[start : start + 1024, None] * r_nodes[None, :]
        out[start : start + 1024] = np.sinc(kc * _INV_PI) @ weights
    return out


def _pareto_eval_cheb_table(
    k_flat: np.ndarray, k_hi: float, edges: np.ndarray, coeffs: np.ndarray
) -> np.ndarray:
    """Evaluate a piecewise degree-24 Chebyshev table on ``k_flat`` via Clenshaw."""
    n_panels = coeffs.shape[0]
    dk = k_hi / n_panels
    p_idx = np.clip((k_flat / dk).astype(np.int64), 0, n_panels - 1)
    u = 2.0 * (k_flat - edges[p_idx]) / dk - 1.0
    two_u = 2.0 * u
    b1 = np.zeros(k_flat.size, dtype=coeffs.dtype)
    b2 = np.zeros(k_flat.size, dtype=coeffs.dtype)
    for idx in range(_DMK_CHEB_DEG - 1, 0, -1):
        b0 = coeffs[p_idx, idx] + two_u * b1 - b2
        b2 = b1
        b1 = b0
    return coeffs[p_idx, 0] + u * b1 - b2


def _pareto_root_k_bucket(k_hi: float, r_supp: float) -> tuple[int, float]:
    """Return quantized panel count and upper bound ``k_hi_cap`` for caching."""
    n_min = max(1, math.ceil(max(k_hi, 0.0) * r_supp / 6.0))
    if n_min <= 16:
        n_panels = 1 << (n_min - 1).bit_length()
    else:
        step = 1 << max(2, (n_min - 1).bit_length() - 2)
        n_panels = ((n_min + step - 1) // step) * step
    return n_panels, (6.0 * n_panels) / r_supp


@lru_cache(maxsize=128)
def _cached_pareto_root_radial_quad(
    kernel: ParetoKernelKind, kappa: float, sig: float, rt: float, n_panels: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Build and cache 3D radial nodes and weighted integrand for the root kernel."""
    r_mid, s_win, r_supp = _pareto_root_window_params(sig, rt)
    k_hi_cap = (6.0 * n_panels) / r_supp
    breaks = [0.0, min(6.0 * sig, rt), rt, r_mid, r_supp]
    r_nodes, w_nodes = _pareto_composite_gl_nodes(breaks, k_hi_cap, sig)
    eta = _pareto_smooth_even_window(r_nodes, r_mid, s_win)
    if kernel == "laplace":
        vals = _pareto_laplace_smooth_radial_3d(r_nodes, sig) * eta
    else:
        vals = _pareto_yukawa_smooth_radial_3d(kappa, r_nodes, sig) * eta
    weighted = (4.0 * math.pi) * w_nodes * (r_nodes * r_nodes) * vals
    return k_hi_cap, r_nodes, weighted


@lru_cache(maxsize=128)
def _cached_pareto_root_cheb_table(
    kernel: ParetoKernelKind, kappa: float, sig: float, rt: float, n_panels: int
) -> tuple[float, np.ndarray, np.ndarray]:
    """Build and cache piecewise-Chebyshev 3D radial FT table for the root kernel."""
    k_hi_cap, r_nodes, weighted = _cached_pareto_root_radial_quad(
        kernel, kappa, sig, rt, n_panels
    )
    edges = np.linspace(0.0, k_hi_cap, n_panels + 1)
    a, b = edges[:-1, None], edges[1:, None]
    k_nodes = 0.5 * (b - a) * _DMK_CHEB_X[None, :] + 0.5 * (b + a)
    f_flat = _pareto_chunked_sinc_transform(k_nodes.ravel(), r_nodes, weighted)
    f_vals = f_flat.reshape(n_panels, _DMK_CHEB_DEG)
    coeffs = (2.0 / _DMK_CHEB_DEG) * (f_vals @ _DMK_CHEB_COS_MAT_T)
    coeffs[:, 0] *= 0.5
    return k_hi_cap, edges, coeffs


@lru_cache(maxsize=256)
def _cached_pareto_root_radial_direct(
    kernel: ParetoKernelKind,
    kappa: float,
    sig: float,
    rt: float,
    n_panels: int,
    u_k_bytes: bytes,
) -> np.ndarray:
    """Directly evaluate and cache 3D radial root FT on unique ``|k|`` nodes."""
    _, r_nodes, weighted = _cached_pareto_root_radial_quad(
        kernel, kappa, sig, rt, n_panels
    )
    u_k = np.frombuffer(u_k_bytes, dtype=np.float64)
    return _pareto_chunked_sinc_transform(u_k, r_nodes, weighted)


def _eval_pareto_root_fourier_3d(
    kernel: ParetoKernelKind,
    kappa: float,
    k_grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    sigma_root: float,
    r_trunc: float,
) -> np.ndarray:
    """Evaluate smoothly truncated 3D Laplace/Yukawa root Fourier symbol."""
    kx, ky, kz = k_grid
    kmag = np.sqrt(kx * kx + ky * ky + kz * kz)
    k_flat = kmag.ravel()
    if k_flat.size == 0:
        return np.empty(kmag.shape, dtype=np.float64)
    u_k, inv = np.unique(k_flat, return_inverse=True)
    _, _, r_supp = _pareto_root_window_params(sigma_root, r_trunc)
    n_panels, _ = _pareto_root_k_bucket(float(u_k[-1]), r_supp)
    if u_k.size <= min(384, n_panels * _DMK_CHEB_DEG):
        vals = _cached_pareto_root_radial_direct(
            kernel,
            kappa,
            sigma_root,
            r_trunc,
            n_panels,
            np.ascontiguousarray(u_k, dtype=np.float64).tobytes(),
        )
        return vals[inv].reshape(kmag.shape)
    k_hi_cap, edges, coeffs = _cached_pareto_root_cheb_table(
        kernel, kappa, sigma_root, r_trunc, n_panels
    )
    return _pareto_eval_cheb_table(u_k, k_hi_cap, edges, coeffs)[inv].reshape(
        kmag.shape
    )


def _eval_pareto_diff_fourier_3d(
    kernel: ParetoKernelKind,
    kappa: float,
    k_grid: tuple[np.ndarray, np.ndarray, np.ndarray],
    sigma_fine: float,
    sigma_coarse: float,
) -> np.ndarray:
    """Evaluate 3D Laplace/Yukawa DMK difference Fourier symbol."""
    kx, ky, kz = k_grid
    k2 = kx * kx + ky * ky + kz * kz
    if kernel == "yukawa":
        k2 = k2 + kappa * kappa
    return _pareto_laplace_diff_symbol(k2, sigma_fine, sigma_coarse)


@lru_cache(maxsize=64)
def _cached_unit_laplace_p2m_l2p(
    order: int, quad_order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Cached unit-cube Laplace ``(p2m_u, l2p_u)`` matrices for ``(order, q)``."""
    from volumential.fmm.exp_m2l import eval_regular_solid_harmonics

    xi_raw, w_raw = leggauss(int(quad_order))
    xi_u = 0.5 * xi_raw
    w_u = 0.5 * w_raw
    gx, gy, gz = np.meshgrid(xi_u, xi_u, xi_u, indexing="ij")
    pts = np.column_stack((gx.ravel(), gy.ravel(), gz.ravel()))
    uw = np.einsum("i,j,k->ijk", w_u, w_u, w_u).ravel()
    r_mat = eval_regular_solid_harmonics(
        int(order), pts[:, 0], pts[:, 1], pts[:, 2], kappa_b=0.0
    )
    return (
        np.ascontiguousarray(uw[:, None] * r_mat, dtype=np.float64),
        np.ascontiguousarray(r_mat.T, dtype=np.float64),
    )


@lru_cache(maxsize=64)
def _select_dmk_proxy_order(
    k_max_times_b: float, sigma_fine_over_b: float, tol: float
) -> int:
    """Select smallest even GL proxy order ``P`` for kernel-weighted plane waves.

    Weights the Gauss--Legendre interpolation error of ``e^{i k x}`` on
    ``[-b/2, b/2]`` by the Gaussian Fourier damping ``exp(-0.5 * (sigma_f * k)^2)``
    of the DMK difference kernel, matching optimal prolate/Chebyshev proxy orders
    (``P = 14, 24, 34, 44, 50`` for ``tol = 1e-3..1e-10``).
    """
    kb_max = float(k_max_times_b)
    sf_b = float(sigma_fine_over_b)
    u_test = np.linspace(-1.0, 1.0, 65)
    kbs = np.linspace(0.0, kb_max, 25)[1:]
    damp = np.exp(-0.5 * (sf_b * kbs) ** 2)
    target = 0.3 * float(tol)
    for p_even in range(8, 74, 2):
        xi, _ = leggauss(p_even)
        bw = barycentric_lagrange_weights(xi)
        l_mat = evaluate_lagrange_basis_1d_all(xi, u_test, weights=bw).T
        worst = 0.0
        for kb, d_fac in zip(kbs, damp, strict=True):
            om = 0.5 * float(kb)
            ec = float(np.max(np.abs(l_mat @ np.cos(om * xi) - np.cos(om * u_test))))
            es = float(np.max(np.abs(l_mat @ np.sin(om * xi) - np.sin(om * u_test))))
            worst = max(worst, float(d_fac) * max(ec, es))
            if worst > target:
                break
        if worst <= target:
            return p_even
    return 72


@lru_cache(maxsize=64)
def _build_dmk_1d_transfer_mats(
    q: int, p_proxy: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Cached 1D GL proxy transfer matrices ``(den2pc, pc2pot, c2p0..p2c1)``.

    Uses exact dual-space quadrature adjoints so ``den2pc = pc2pot.T * diag(w_q)``
    and ``c2p = p2c.T``, preserving exact integral moments of every plane wave
    to degree ``P - 1``.
    """
    xi_q, _ = leggauss(q)
    xq = 0.5 * xi_q
    bw_q = barycentric_lagrange_weights(xq)
    xi_p, w_p = leggauss(p_proxy)
    xp = 0.5 * xi_p
    wp = 0.5 * w_p
    bw_p = barycentric_lagrange_weights(xp)

    # pc2pot: interpolate from proxy nodes xp to leaf GL nodes xq -> shape (q, P)
    pc2pot = np.ascontiguousarray(
        evaluate_lagrange_basis_1d_all(xp, xq, weights=bw_p).T, dtype=np.float64
    )
    # den2pc: exact polynomial interpolation q -> P weighted by GL weights wp.
    # Integrates f(y) * exp(-i k y) to < tol even for coarse leaves at high k*b.
    q2p = evaluate_lagrange_basis_1d_all(xq, xp, weights=bw_q).T  # (P, q)
    den2pc = np.ascontiguousarray(wp[:, None] * q2p, dtype=np.float64)

    # p2c_0: parent [-0.5, 0.5] -> left child [-0.5, 0.0] (nodes 0.5*xp - 0.25)
    p2c_0 = np.ascontiguousarray(
        evaluate_lagrange_basis_1d_all(xp, 0.5 * xp - 0.25, weights=bw_p).T,
        dtype=np.float64,
    )
    # p2c_1: parent [-0.5, 0.5] -> right child [0.0, 0.5] (nodes 0.5*xp + 0.25)
    p2c_1 = np.ascontiguousarray(
        evaluate_lagrange_basis_1d_all(xp, 0.5 * xp + 0.25, weights=bw_p).T,
        dtype=np.float64,
    )
    c2p_0 = np.ascontiguousarray(p2c_0.T, dtype=np.float64)
    c2p_1 = np.ascontiguousarray(p2c_1.T, dtype=np.float64)
    return den2pc, pc2pot, c2p_0, c2p_1, p2c_0, p2c_1


@lru_cache(maxsize=64)
def _build_dmk_sym_pw_mats(
    p_proxy: int, n_pw: int, h_pw_times_b: float
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
]:
    """Cached real parity-folded PW transforms and 1D colleague shift tables."""
    xi_p, _ = leggauss(p_proxy)
    xp_half = 0.5 * xi_p[: p_proxy // 2]  # (P/2,)
    m_half = n_pw // 2
    nh = m_half + 1
    k_half_b = np.arange(nh, dtype=np.float64) * float(h_pw_times_b)  # (nh,)
    k_full_b = np.arange(-m_half, m_half + 1, dtype=np.float64) * float(h_pw_times_b)

    ang = k_half_b[:, None] * xp_half[None, :]  # (nh, P/2)
    c_fwd = np.ascontiguousarray(np.cos(ang), dtype=np.float64)
    s_fwd = np.ascontiguousarray(np.sin(ang), dtype=np.float64)
    c_inv = np.ascontiguousarray(c_fwd.T, dtype=np.float64)
    s_inv = np.ascontiguousarray(s_fwd.T, dtype=np.float64)

    sh_full_re = np.ascontiguousarray(np.cos(k_full_b), dtype=np.float64)
    sh_full_im = np.ascontiguousarray(np.sin(k_full_b), dtype=np.float64)
    sh_half_re = np.ascontiguousarray(np.cos(k_half_b), dtype=np.float64)
    sh_half_im = np.ascontiguousarray(np.sin(k_half_b), dtype=np.float64)
    return (
        c_fwd,
        s_fwd,
        c_inv,
        s_inv,
        sh_full_re,
        sh_full_im,
        sh_half_re,
        sh_half_im,
    )
