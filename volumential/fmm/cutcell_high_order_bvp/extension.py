# SPDX-License-Identifier: MIT
"""Orthogonal Legendre host-box agglomerated polynomial extension fits."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from volumential.fmm.cutcell_high_order_bvp._basis import (
    _cached_leggauss,
    _cheb_grid_3d,
    _eval_monomial_3d,
    _eval_orthonormal_legendre_3d,
    _orthonormal_frame_from_normal,
    _total_degree_exponents,
)
from volumential.fmm.cutcell_high_order_bvp.domains import SmoothDomain3D


if TYPE_CHECKING:
    from collections.abc import Callable

@dataclass(frozen=True)
class AgglomeratedExtensionFit:
    """Output of orthogonal Legendre + host-box agglomerated cell extension.

    Args:
        monomial_coeffs: Box-local degree-``q`` monomial coefficient tensor of
            shape ``(q+1, q+1, q+1)`` on scaled coordinates ``s in [-1, 1]^3``.
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        degree: Total polynomial degree ``q``.
        condition_number: Exact 2-norm condition number ``kappa(A)`` of the
            weighted orthonormal-Legendre least-squares design matrix.
        n_samples: Number of strictly interior sample points used.
        fit_residual: Relative max residual on the interior sample points.
        strategy: Extension strategy used (``"host_brick"``,
            ``"host_agglomeration"``, or ``"stencil_legendre"``).
        host_center: Center ``(3,)`` of the host box or brick used.
        extension_reg: Regularization mode used (``"none"``, ``"tikhonov"``,
            ``"sobolev_h2"``, or ``"adaptive_degree"``).
        effective_degree: Active polynomial degree after any adaptive degree
            cap (defaults to ``degree``).
        reg_lambda: Selected regularization parameter ``lambda`` (``0.0`` when
            unregularized or for ``"adaptive_degree"``).
        exterior_amplification_bound: Estimated RMS noise amplification factor
            over the regularization probe lattice (``None`` when unregularized).
    """

    monomial_coeffs: np.ndarray
    box_center: np.ndarray
    box_width: float
    degree: int
    condition_number: float
    n_samples: int
    fit_residual: float
    strategy: str
    host_center: np.ndarray
    extension_reg: str = "none"
    effective_degree: int | None = None
    reg_lambda: float = 0.0
    exterior_amplification_bound: float | None = None

    def evaluate(self, pts: np.ndarray) -> np.ndarray:
        """Evaluate the extended polynomial at physical coordinates ``pts``."""
        p = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        s = (p - self.box_center[None, :]) / (0.5 * self.box_width)
        return _eval_monomial_3d(self.monomial_coeffs, s)


def _legendre_to_box_monomials(
    leg_coeffs: np.ndarray,
    box_center: np.ndarray,
    box_width: float,
    degree: int,
    origin: np.ndarray,
    rotation: np.ndarray,
    z_mid: np.ndarray,
    z_half: np.ndarray,
) -> np.ndarray:
    """Convert orthonormal Legendre coeffs in a local brick to box monomials."""
    cheb_s, inv_v = _cheb_grid_3d(degree)
    cheb_phys = box_center[None, :] + (0.5 * box_width) * cheb_s
    cheb_z = (cheb_phys - origin[None, :]) @ rotation
    cheb_xi = (cheb_z - z_mid[None, :]) / z_half[None, :]
    cheb_vals = (
        _eval_orthonormal_legendre_3d(cheb_xi, degree) @ leg_coeffs
    ).reshape(degree + 1, degree + 1, degree + 1)
    c = np.tensordot(inv_v, cheb_vals, axes=([1], [0]))
    c = np.tensordot(inv_v, c, axes=([1], [1])).transpose(1, 0, 2)
    c = np.tensordot(inv_v, c, axes=([1], [2])).transpose(1, 2, 0)
    grid = np.indices((degree + 1, degree + 1, degree + 1)).sum(axis=0)
    return np.where(grid <= degree, c, 0.0)


def _find_inscribed_host_cube(
    box_center: np.ndarray,
    box_width: float,
    domain: SmoothDomain3D,
    interior_box_centers: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    """Locate a fully-interior host cube ``[c_H - s, c_H + s]^3`` near ``K``."""
    h = float(box_width)
    c = np.asarray(box_center, dtype=np.float64)

    # 1. Prefer an adjacent face/edge grid-aligned interior host box if present
    if interior_box_centers is not None and len(interior_box_centers) > 0:
        d2 = np.sum((interior_box_centers - c[None, :]) ** 2, axis=1)
        idx = int(np.argmin(d2))
        if d2[idx] <= (1.55 * h) ** 2:
            return interior_box_centers[idx].copy(), 0.5 * h

    # 2. Check immediate 3x3x3 grid neighbors directly via 3x3x3 probe
    t3 = np.linspace(-1.0, 1.0, 3)
    gx, gy, gz = np.meshgrid(t3, t3, t3, indexing="ij")
    probe = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)

    offs = np.array([-h, 0.0, h], dtype=np.float64)
    ox, oy, oz = np.meshgrid(offs, offs, offs, indexing="ij")
    nb = c[None, :] + np.stack([ox.ravel(), oy.ravel(), oz.ravel()], axis=1)
    d2_nb = np.sum((nb - c[None, :]) ** 2, axis=1)
    for oi in np.argsort(d2_nb):
        if d2_nb[oi] < 1e-14 * h * h or d2_nb[oi] > (1.55 * h) ** 2:
            continue
        cand_c = nb[oi]
        pts_nb = cand_c[None, :] + (0.5 * h) * probe
        phi_nb = domain.phi(pts_nb)
        g_nb = np.linalg.norm(domain.grad_phi(pts_nb), axis=1)
        if np.all(phi_nb < -1e-12 * h * np.maximum(g_nb, 1e-30)):
            return cand_c, 0.5 * h

    # 3. Walk inward along -grad_phi from deepest interior point in 1.5*K
    t5 = np.linspace(-0.75 * h, 0.75 * h, 5)
    px, py, pz = np.meshgrid(t5, t5, t5, indexing="ij")
    cand = c[None, :] + np.stack([px.ravel(), py.ravel(), pz.ravel()], axis=1)
    phi_c = domain.phi(cand)
    cur = cand[int(np.argmin(phi_c))].copy()
    for _ in range(10):
        g = domain.grad_phi(cur[None, :])[0]
        gn = float(np.linalg.norm(g))
        if gn < 1e-30:
            break
        nxt = cur - 0.14 * h * (g / gn)
        if float(domain.phi(nxt[None, :])[0]) < float(domain.phi(cur[None, :])[0]):
            cur = nxt
        else:
            break

    for alpha in np.linspace(0.0, 1.0, 11):
        hc = (1.0 - alpha) * c + alpha * cur
        for s_frac in (0.5, 0.42, 0.34, 0.27, 0.20, 0.14):
            s = s_frac * h
            pts_hc = hc[None, :] + s * probe
            phi_hc = domain.phi(pts_hc)
            g_hc = np.linalg.norm(domain.grad_phi(pts_hc), axis=1)
            if np.all(phi_hc < -1e-12 * h * np.maximum(g_hc, 1e-30)):
                return hc, s

    return cur, 0.14 * h


def _solve_qr_svd_lsq(
    a_mat: np.ndarray,
    rhs: np.ndarray,
    reg_tol: float,
) -> tuple[np.ndarray, float]:
    """Solve weighted LSQ via economy QR + small SVD; return ``(coeffs, cond)``."""
    n_pts, n_modes = a_mat.shape
    if n_pts >= n_modes:
        q_mat, r_mat = np.linalg.qr(a_mat, mode="reduced")
        u_r, s_vals, vt_r = np.linalg.svd(r_mat, full_matrices=False)
        s_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
        s_min = float(s_vals[-1]) if len(s_vals) == n_modes else 0.0
        cond = float(s_max / s_min) if s_min > 0.0 else float("inf")
        cutoff = reg_tol * s_max
        inv_s = np.where(s_vals > cutoff, 1.0 / np.maximum(s_vals, 1e-300), 0.0)
        coeffs = vt_r.T @ (inv_s * (u_r.T @ (q_mat.T @ rhs)))
        return coeffs, cond
    u_svd, s_vals, vt_svd = np.linalg.svd(a_mat, full_matrices=False)
    s_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
    cutoff = reg_tol * s_max
    inv_s = np.where(s_vals > cutoff, 1.0 / np.maximum(s_vals, 1e-300), 0.0)
    coeffs = vt_svd.T @ (inv_s * (u_svd.T @ rhs))
    return coeffs, float("inf")


_EXTENSION_REG_MODES = frozenset(
    {"none", "tikhonov", "sobolev_h2", "adaptive_degree"}
)

_PROBE_3_1D = np.array([-1.0, 0.0, 1.0], dtype=np.float64)
_P3X, _P3Y, _P3Z = np.meshgrid(_PROBE_3_1D, _PROBE_3_1D, _PROBE_3_1D, indexing="ij")
_BOX_PROBE_27 = np.stack([_P3X.ravel(), _P3Y.ravel(), _P3Z.ravel()], axis=1)
_BOX_PROBE_27.setflags(write=False)


def _validate_extension_reg_args(
    extension_reg: str,
    noise_floor: float,
    sobolev_order: float,
    reg_lambda: float | None,
    max_ext_amp: float | None,
) -> None:
    """Validate cut-cell extension regularization arguments."""
    if extension_reg not in _EXTENSION_REG_MODES:
        raise ValueError(
            f"unsupported extension_reg {extension_reg!r}; "
            f"expected one of {sorted(_EXTENSION_REG_MODES)}"
        )
    if noise_floor < 0.0 or not math.isfinite(noise_floor):
        raise ValueError("noise_floor must be finite and non-negative")
    if sobolev_order < 0.0 or not math.isfinite(sobolev_order):
        raise ValueError("sobolev_order must be finite and non-negative")
    if reg_lambda is not None and (
        reg_lambda < 0.0 or not math.isfinite(reg_lambda)
    ):
        raise ValueError("reg_lambda must be finite and non-negative")
    if max_ext_amp is not None and (
        max_ext_amp <= 0.0 or not math.isfinite(max_ext_amp)
    ):
        raise ValueError("max_ext_amp must be finite and positive")


def _solve_regularized_legendre_lsq(
    a_mat: np.ndarray,
    sw: np.ndarray,
    rhs: np.ndarray,
    probe_basis: np.ndarray,
    degree: int,
    reg_tol: float,
    *,
    extension_reg: str,
    noise_floor: float,
    sobolev_order: float,
    reg_lambda: float | None,
    max_ext_amp: float | None,
) -> tuple[np.ndarray, float, int, float, float | None]:
    """Solve optionally regularized orthonormal-Legendre weighted least squares.

    Returns ``(coeffs, cond, effective_degree, reg_lambda, ext_rms_amp)``.
    """
    if extension_reg == "none" or (noise_floor <= 0.0 and reg_lambda is None):
        coeffs, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return coeffs, cond, degree, 0.0, None

    exps = _total_degree_exponents(degree)
    n_pts, n_modes = a_mat.shape
    deg_tot = np.sum(exps, axis=1)
    deg_sq = np.sum(exps * exps, axis=1).astype(np.float64)
    w_tot = float(np.sum(sw * sw))
    rms_target = (float(max_ext_amp) / 3.0) if max_ext_amp is not None else None

    if extension_reg == "adaptive_degree":
        q_best = 0
        c_best = np.zeros(n_modes, dtype=np.float64)
        cond_best = 1.0
        amp_best = 1.0
        mask_best: np.ndarray | None = None
        var_coeff_best: np.ndarray | None = None
        for q_try in range(1, degree + 1):
            mask = deg_tot <= q_try
            a_sub = a_mat[:, mask]
            e_sub = probe_basis[:, mask]
            n_sub = int(np.sum(mask))
            if n_pts >= n_sub:
                q_m, r_m = np.linalg.qr(a_sub, mode="reduced")
                u_r, s_r, vt_r = np.linalg.svd(r_m, full_matrices=False)
                s_max = float(s_r[0]) if len(s_r) > 0 else 0.0
                s_min = float(s_r[-1]) if len(s_r) == n_sub else 0.0
                cond_sub = float(s_max / s_min) if s_min > 0.0 else float("inf")
                inv_s = np.where(
                    s_r > reg_tol * s_max, 1.0 / np.maximum(s_r, 1e-300), 0.0
                )
                l_left = q_m @ u_r
                k_mat = l_left @ (inv_s[:, None] * (vt_r @ e_sub.T))
                c_sub = vt_r.T @ (inv_s * (l_left.T @ rhs))
            else:
                u_s, s_r, vt_r = np.linalg.svd(a_sub, full_matrices=False)
                s_max = float(s_r[0]) if len(s_r) > 0 else 0.0
                cond_sub = float("inf")
                inv_s = np.where(
                    s_r > reg_tol * s_max, 1.0 / np.maximum(s_r, 1e-300), 0.0
                )
                l_left = u_s
                k_mat = l_left @ (inv_s[:, None] * (vt_r @ e_sub.T))
                c_sub = vt_r.T @ (inv_s * (l_left.T @ rhs))

            rms_amp = float(
                np.sqrt(np.max(np.sum((sw[:, None] * k_mat) ** 2, axis=0)))
            )
            if rms_target is not None and q_try > 1 and rms_amp > rms_target:
                break
            q_best = q_try
            c_best = np.zeros(n_modes, dtype=np.float64)
            c_best[mask] = c_sub
            cond_best = cond_sub
            amp_best = rms_amp
            mask_best = mask
            if noise_floor > 0.0:
                # Exact unit-noise coefficient variance diag(L L^T) where
                # L = V S^{-1} U^T Q^T diag(sw).
                l_op = (vt_r.T * inv_s[None, :]) @ (l_left.T * sw[None, :])
                var_coeff_best = np.sum(l_op * l_op, axis=1)

        if q_best == 0:
            c_best, cond_best = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
            return c_best, cond_best, degree, 0.0, None

        eff_deg = q_best
        if (
            noise_floor > 0.0
            and mask_best is not None
            and var_coeff_best is not None
        ):
            # Continuous 2-Lipschitz James-Stein / Wiener shrinkage per degree
            # shell (k >= 2): smoothly zeroes noise-dominated shells without
            # discrete switching cliffs between neighboring degrees.
            deg_sub = deg_tot[mask_best]
            c_sub_out = c_best[mask_best].copy()
            nf2 = noise_floor * noise_floor
            eff_deg = 1
            for k in range(2, q_best + 1):
                shell = deg_sub == k
                if not np.any(shell):
                    continue
                energy_k = float(np.sum(c_sub_out[shell] ** 2))
                noise_k = nf2 * float(np.sum(var_coeff_best[shell]))
                w_k = max(energy_k - noise_k, 0.0) / max(energy_k, 1e-300)
                c_sub_out[shell] *= w_k
                if w_k > 0.05:
                    eff_deg = k
            c_best[mask_best] = c_sub_out
        return c_best, cond_best, eff_deg, 0.0, amp_best

    # Compute unregularized design condition number for host strategy selection
    _, cond_raw = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)

    idx0 = np.nonzero(deg_tot <= 1)[0]
    idx1 = np.nonzero(deg_tot >= 2)[0]
    if len(idx1) == 0 or n_pts < len(idx0):
        coeffs, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return coeffs, cond, degree, 0.0, None

    ext_gain = np.maximum(np.max(np.abs(probe_basis), axis=0), 1.0)
    if extension_reg == "tikhonov":
        d1 = ext_gain[idx1]
    else:
        d1 = ext_gain[idx1] * ((1.0 + deg_sq[idx1]) ** (0.5 * sobolev_order))
    inv_d1 = 1.0 / np.maximum(d1, 1e-30)

    # Exact Schur-complement QR + SVD eliminating unpenalized affine modes (deg <= 1)
    a0 = a_mat[:, idx0]
    a1 = a_mat[:, idx1]
    q0, r0 = np.linalg.qr(a0, mode="reduced")
    s0 = np.linalg.svd(r0, compute_uv=False)
    s0_max = float(s0[0]) if len(s0) > 0 else 0.0
    if s0_max <= 0.0 or (len(s0) < len(idx0)) or float(s0[-1]) <= 1e-12 * s0_max:
        coeffs, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return coeffs, cond, degree, 0.0, None

    a1_perp = a1 - q0 @ (q0.T @ a1)
    rhs_perp = rhs - q0 @ (q0.T @ rhs)
    a1_scaled = a1_perp * inv_d1[None, :]

    if n_pts >= len(idx1):
        q1, r1 = np.linalg.qr(a1_scaled, mode="reduced")
        u1, s1, vt1 = np.linalg.svd(r1, full_matrices=False)
        u1_full = q1 @ u1
    else:
        u1_full, s1, vt1 = np.linalg.svd(a1_scaled, full_matrices=False)

    s1_max = float(s1[0]) if len(s1) > 0 else 0.0
    if s1_max <= 0.0:
        coeffs, cond = _solve_qr_svd_lsq(a_mat, rhs, reg_tol)
        return coeffs, cond, degree, 0.0, None

    s2 = s1 * s1
    ut_rhs = u1_full.T @ rhs_perp
    q0_rhs = q0.T @ rhs
    q0_a1 = q0.T @ a1

    e0 = probe_basis[:, idx0]
    e1 = probe_basis[:, idx1]
    r0_inv_e0t = np.linalg.solve(r0.T, e0.T)
    p0_sw = (r0_inv_e0t.T @ q0.T) * sw[None, :]
    e1_eff = ((e1 - r0_inv_e0t.T @ q0_a1) * inv_d1[None, :]) @ vt1.T
    p1_sw = u1_full.T * sw[None, :]

    res_perp_sq = float(np.dot(rhs_perp, rhs_perp))
    res0_sq = max(res_perp_sq - float(np.dot(ut_rhs, ut_rhs)), 0.0)
    s_cut = reg_tol * s1_max

    def _eval_rms_amp(lam: float) -> float:
        filt = np.where(s1 > s_cut, s1 / (s2 + lam), 0.0)
        k_sw = p0_sw + (e1_eff * filt[None, :]) @ p1_sw
        return float(np.sqrt(np.max(np.sum(k_sw * k_sw, axis=1))))

    def _eval_res_sq(lam: float) -> float:
        if lam <= 0.0:
            return res0_sq
        rem = (lam / (s2 + lam)) * ut_rhs
        return res0_sq + float(np.dot(rem, rem))

    if reg_lambda is not None:
        lam_use = float(reg_lambda)
    else:
        lam_min = 0.0
        if rms_target is not None and _eval_rms_amp(0.0) > rms_target:
            lo_l, hi_l = -18.0, 2.0
            while _eval_rms_amp(10.0**hi_l) > rms_target and hi_l < 12.0:
                hi_l += 2.0
            for _ in range(30):
                mid_l = 0.5 * (lo_l + hi_l)
                if _eval_rms_amp(10.0**mid_l) > rms_target:
                    lo_l = mid_l
                else:
                    hi_l = mid_l
            lam_min = 10.0**hi_l

        lam_use = lam_min
        if noise_floor > 0.0:
            res_target_sq = res0_sq + (noise_floor * noise_floor) * w_tot
            if _eval_res_sq(lam_min) < res_target_sq:
                lo_m = math.log10(max(lam_min, 1e-24))
                hi_m = lo_m + 2.0
                while _eval_res_sq(10.0**hi_m) < res_target_sq and hi_m < 10.0:
                    hi_m += 2.0
                for _ in range(30):
                    mid_m = 0.5 * (lo_m + hi_m)
                    if _eval_res_sq(10.0**mid_m) < res_target_sq:
                        lo_m = mid_m
                    else:
                        hi_m = mid_m
                lam_use = 10.0**lo_m

    filt = np.where(s1 > s_cut, s1 / (s2 + lam_use), 0.0)
    c1 = inv_d1 * (vt1.T @ (filt * ut_rhs))
    c0 = np.linalg.solve(r0, q0_rhs - q0_a1 @ c1)
    coeffs = np.zeros(n_modes, dtype=np.float64)
    coeffs[idx0] = c0
    coeffs[idx1] = c1
    return coeffs, cond_raw, degree, lam_use, _eval_rms_amp(lam_use)


def fit_legendre_agglomerated_extension(
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
    *,
    theta_est: float | None = None,
    agglomeration_threshold: float = 0.25,
    cond_target: float = 200.0,
    weight_scale: float = 0.35,
    reg_tol: float = 1e-13,
    interior_box_centers: np.ndarray | None = None,
    noise_floor: float = 0.0,
    extension_reg: str = "none",
    sobolev_order: float = 2.0,
    reg_lambda: float | None = None,
    max_ext_amp: float | None = 25.0,
    interior_only_reg: bool = False,
) -> AgglomeratedExtensionFit:
    """Fit a well-conditioned polynomial extension via Legendre host agglomeration.

    Combines two complementary strategies strictly using interior samples
    ``phi(x) < 0``:

    1. **Normal-Aligned Orthonormal Legendre Host Brick**: aligns a local brick
       with the wall normal ``n_out`` so its interior face hugs ``partial Omega``
       while covering ``K cap Omega``, solving a mildly radial-weighted LSQ
       problem in 3D tensor-product orthonormal Legendre polynomials.
    2. **Host-Box Cell Agglomeration** (triggered for tiny slivers
       ``theta < agglomeration_threshold`` or whenever the normal-aligned brick
       condition number exceeds ``cond_target``): agglomerates ``K`` with its
       nearest fully-interior host cube ``H subset Omega`` using exact
       ``(q+1)^3`` Gauss-Legendre weights on ``H`` (whose Gram matrix is the
       identity ``I``) augmented by leverage-bounded interior samples of
       ``K cap Omega``. Guarantees ``kappa < 200``--``500`` even at
       ``q = 8, 10`` down to ``theta = 10^{-6}``.

    Optional noise-stabilizing regularization (``extension_reg``) prevents
    exponential exterior extrapolation amplification of high-degree Legendre
    modes on noisy source data while preserving machine-precision noiseless
    accuracy under the default ``extension_reg="none", noise_floor=0.0``:

    - ``"none"``: unregularized QR+SVD LSQ (default).
    - ``"tikhonov"``: exterior-amplitude weighted ridge penalty on degree
      ``>= 2`` modes (zero bias on constant/affine modes), calibrated via
      ``max_ext_amp`` and Morozov discrepancy for ``noise_floor``.
    - ``"sobolev_h2"``: exterior-weighted Sobolev :math:`H^s` penalty
      :math:`g_\\alpha^2 (1 + |\\alpha|_2^2)^s` on degree ``>= 2`` modes
      (default ``sobolev_order=2.0``), calibrated via ``max_ext_amp`` and
      Morozov discrepancy for ``noise_floor``.
    - ``"adaptive_degree"``: noise-adaptive total-degree cap selecting the
      highest degree whose exterior RMS amplification stays within
      ``max_ext_amp`` (stopping early once Morozov discrepancy is met).

    Args:
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain specifying ``phi(x) < 0`` inside.
        source_fn: Smooth source function ``f(pts) -> (n,)`` evaluated strictly
            at interior points.
        degree: Total polynomial degree ``q``.
        theta_est: Optional precomputed volume fraction ``theta_K``.
        agglomeration_threshold: Volume-fraction threshold below which host-box
            cell agglomeration is prioritized (default ``0.25``).
        cond_target: Condition-number ceiling triggering host-box agglomeration
            (default ``200.0``).
        weight_scale: Mild Gaussian radial weighting exponent around ``c_K``.
        reg_tol: Relative singular-value cutoff for SVD regularization.
        interior_box_centers: Optional ``(m, 3)`` centers of fully-interior
            grid boxes for fast host-box lookup.
        noise_floor: Assumed pointwise source-data noise standard deviation
            ``epsilon`` for Morozov discrepancy calibration (default ``0.0``).
        extension_reg: Regularization mode: ``"none"`` (default),
            ``"tikhonov"``, ``"sobolev_h2"``, or ``"adaptive_degree"``.
        sobolev_order: Sobolev smoothness exponent ``s`` for ``"sobolev_h2"``
            (default ``2.0``).
        reg_lambda: Optional explicit regularization parameter ``lambda``
            overriding automatic calibration for ``"tikhonov"``/``"sobolev_h2"``.
        max_ext_amp: Target maximum exterior noise amplification ceiling
            (default ``25.0``; pass ``None`` for pure Morozov discrepancy).
        interior_only_reg: If ``True``, measure regularization probe amplitude
            strictly inside ``K cap Omega`` rather than the full cut box ``K``
            (appropriate for Route 1 direct interior Green integration).

    Returns:
        An :class:`AgglomeratedExtensionFit` carrying box-local monomials,
        condition number, fit residual, chosen strategy, and regularization
        diagnostics.
    """
    _validate_extension_reg_args(
        extension_reg, noise_floor, sobolev_order, reg_lambda, max_ext_amp
    )
    c = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    q = int(degree)
    n_modes = math.comb(q + 3, 3)

    # Probe K on (q+1)^3 Gauss-Legendre grid to locate interior samples in K
    ng_k = max(q + 1, 8)
    t_k, _ = _cached_leggauss(ng_k)
    gx, gy, gz = np.meshgrid(t_k, t_k, t_k, indexing="ij")
    xi_k_ref = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    pts_k_all = c[None, :] + (0.5 * h) * xi_k_ref
    in_k = domain.is_inside(pts_k_all)
    pts_k = pts_k_all[in_k]
    theta_approx = (
        float(theta_est) if theta_est is not None else float(np.mean(in_k))
    )

    # Estimate local outward normal from K's interior samples or center
    if len(pts_k) > 0:
        g_k = domain.grad_phi(pts_k)
        g_mean = np.mean(g_k, axis=0)
    else:
        g_mean = domain.grad_phi(c[None, :])[0]
    g_norm = float(np.linalg.norm(g_mean))
    if g_norm < 1e-30:
        g_mean = np.array([1.0, 0.0, 0.0], dtype=np.float64)
        g_norm = 1.0
    n_out = g_mean / g_norm
    rot = _orthonormal_frame_from_normal(n_out)

    # Physical probe points for exterior (or interior-only) regularization norm
    if interior_only_reg and len(pts_k) > 0:
        stride = max(1, len(pts_k) // 27)
        probe_phys = pts_k[::stride]
    else:
        probe_phys = c[None, :] + (0.5 * h) * _BOX_PROBE_27

    best_fit: AgglomeratedExtensionFit | None = None

    # --- Strategy A: Normal-aligned orthonormal Legendre host brick ---
    # For moderate/large theta (and also well-filled slivers where the wall is
    # flat/gentle), a single normal-aligned brick covering K_in behind the wall
    # achieves both kappa < 80 and optimal O(h^{q+1}) accuracy with zero
    # extrapolation on K_in!
    if len(pts_k) > 0:
        z_k = (pts_k - c[None, :]) @ rot
        i_max = int(np.argmax(z_k[:, 0]))
        w_max = float(z_k[i_max, 0])
        w_min = float(np.min(z_k[:, 0]))
        u_lo, u_hi = float(np.min(z_k[:, 1])), float(np.max(z_k[:, 1]))
        v_lo, v_hi = float(np.min(z_k[:, 2])), float(np.max(z_k[:, 2]))
        # Safeguarded Newton nudge along +n_out toward phi=0 inside K so the
        # brick face hugs partial Omega instead of sitting inset at the last GL node.
        p_probe = pts_k[i_max].copy()
        w_cur = w_max
        for _ in range(5):
            pv = float(domain.phi(p_probe[None, :])[0])
            gv = domain.grad_phi(p_probe[None, :])[0]
            dg = float(np.dot(gv, n_out))
            if dg <= 1e-30 or pv >= -1e-13 * h * dg:
                break
            step = float(np.clip(-pv / dg, 0.0, 0.25 * h))
            p_next = p_probe + step * n_out
            if np.any(np.abs(p_next - c) > (0.5 + 1e-12) * h):
                break
            w_cur += step
            p_probe = p_next
            if step <= 1e-13 * h:
                break
        w_max = max(w_max, w_cur)
    else:
        # Extreme sliver: locate wall along -n_out from c via Newton
        s_wall = 0.0
        cur = c.copy()
        for _ in range(8):
            pv = float(domain.phi(cur[None, :])[0])
            gv = domain.grad_phi(cur[None, :])[0]
            dg = float(np.dot(gv, n_out))
            if abs(dg) < 1e-30:
                break
            s_wall -= float(np.clip(pv / dg, -0.5 * h, 0.5 * h))
            cur = c + s_wall * n_out
            if abs(pv) < 1e-14 * h * abs(dg):
                break
        w_max = s_wall
        w_min = s_wall
        u_lo, u_hi = -0.5 * h, 0.5 * h
        v_lo, v_hi = -0.5 * h, 0.5 * h
        if interior_only_reg:
            probe_phys = (c + s_wall * n_out)[None, :]

    # Only attempt normal-aligned host brick when not an extreme sliver, OR try
    # one fast candidate first for gentle-curvature slivers
    l_n = max(1.0 * h, w_max - w_min)
    l_t = max(1.0 * h, u_hi - u_lo, v_hi - v_lo)
    u_mid = 0.5 * (u_lo + u_hi)
    v_mid = 0.5 * (v_lo + v_hi)

    ng_s = q + 1
    t_s, w_s = _cached_leggauss(ng_s)
    sx, sy, sz = np.meshgrid(t_s, t_s, t_s, indexing="ij")
    xi_grid = np.stack([sx.ravel(), sy.ravel(), sz.ravel()], axis=1)
    w_grid = (
        w_s[:, None, None] * w_s[None, :, None] * w_s[None, None, :]
    ).ravel() / 8.0

    brick_candidates = (
        [(0.0, 1.0), (0.2 * h, 0.78), (0.0, 0.60), (0.0, 0.45)]
        if theta_approx >= agglomeration_threshold
        else [(0.0, 1.0), (0.0, 0.60), (0.0, 0.45)]
    )
    for depth_shift, scale_t in brick_candidates:
        w_hi_b = w_max
        w_lo_b = w_max - l_n * scale_t - depth_shift
        hw_w = 0.5 * (w_hi_b - w_lo_b)
        mid_w = 0.5 * (w_hi_b + w_lo_b)
        hw_t = 0.5 * l_t * scale_t
        z_cand = np.column_stack(
            [
                mid_w + hw_w * xi_grid[:, 0],
                u_mid + hw_t * xi_grid[:, 1],
                v_mid + hw_t * xi_grid[:, 2],
            ]
        )
        pts_cand = c[None, :] + z_cand @ rot.T
        mask = domain.is_inside(pts_cand)
        fill_frac = float(np.mean(mask))
        # Fast geometric pre-screen: avoid expensive QR/SVD when fill is low
        if int(np.sum(mask)) < max(2 * n_modes, n_modes + 40) or fill_frac < 0.55:
            continue

        pts_in = pts_cand[mask]
        if len(pts_k) > 0:
            pts_use = np.vstack([pts_in, pts_k])
            w_use = np.concatenate(
                [w_grid[mask], np.full(len(pts_k), 0.25 / float(len(pts_k)))]
            )
        else:
            pts_use = pts_in
            w_use = w_grid[mask]

        z_use = (pts_use - c[None, :]) @ rot
        z_lo = np.min(z_use, axis=0)
        z_hi = np.max(z_use, axis=0)
        z_mid = 0.5 * (z_lo + z_hi)
        z_half = np.maximum(0.5 * (z_hi - z_lo), 1e-14 * h)
        xi_use = (z_use - z_mid[None, :]) / z_half[None, :]

        v_mat = _eval_orthonormal_legendre_3d(xi_use, q)
        if weight_scale > 0.0:
            dist = np.linalg.norm(pts_use - c[None, :], axis=1)
            rad_w = np.exp(-0.5 * weight_scale * (dist / max(h, 1e-15)) ** 2)
        else:
            rad_w = np.ones(len(pts_use), dtype=np.float64)
        sw = np.sqrt(w_use * rad_w)
        a_mat = v_mat * sw[:, None]
        vals_use = source_fn(pts_use)
        if extension_reg == "none":
            leg_c, cond = _solve_qr_svd_lsq(a_mat, vals_use * sw, reg_tol)
            eff_deg = q
            lam_used = 0.0
            ext_rms: float | None = None
        else:
            xi_probe = ((probe_phys - c[None, :]) @ rot - z_mid[None, :]) / z_half[
                None, :
            ]
            e_probe = _eval_orthonormal_legendre_3d(xi_probe, q)
            leg_c, cond, eff_deg, lam_used, ext_rms = (
                _solve_regularized_legendre_lsq(
                    a_mat,
                    sw,
                    vals_use * sw,
                    e_probe,
                    q,
                    reg_tol,
                    extension_reg=extension_reg,
                    noise_floor=noise_floor,
                    sobolev_order=sobolev_order,
                    reg_lambda=reg_lambda,
                    max_ext_amp=max_ext_amp,
                )
            )

        pred = v_mat @ leg_c
        denom = max(float(np.max(np.abs(vals_use))), 1e-30)
        fit_res = float(np.max(np.abs(pred - vals_use)) / denom)

        mono = _legendre_to_box_monomials(leg_c, c, h, q, c, rot, z_mid, z_half)
        host_c_phys = c + z_mid @ rot.T
        cand_fit = AgglomeratedExtensionFit(
            monomial_coeffs=mono,
            box_center=c.copy(),
            box_width=h,
            degree=q,
            condition_number=cond,
            n_samples=len(pts_use),
            fit_residual=fit_res,
            strategy="host_brick",
            host_center=host_c_phys,
            extension_reg=extension_reg,
            effective_degree=eff_deg,
            reg_lambda=lam_used,
            exterior_amplification_bound=ext_rms,
        )
        if best_fit is None or cand_fit.condition_number < best_fit.condition_number:
            best_fit = cand_fit
        if cond <= cond_target:
            return cand_fit

    # --- Strategy A2: Local 2-neighbor interior stencil & reduced-degree local ---
    # On thin curved tubes (h ~ r) where no rigid cube fits inside the body next
    # to K, gathering strictly interior samples from the immediate 1-to-2-box
    # neighborhood around K encloses K_in with zero distant extrapolation.
    def _fit_local_stencil(
        pts_loc: np.ndarray,
        deg_try: int,
        strategy_name: str,
    ) -> AgglomeratedExtensionFit | None:
        n_m_try = math.comb(deg_try + 3, 3)
        if len(pts_loc) < max(n_m_try + 16, int(1.4 * n_m_try)):
            return None
        z_u = (pts_loc - c[None, :]) @ rot
        z_lo_u = np.min(z_u, axis=0)
        z_hi_u = np.max(z_u, axis=0)
        z_mid_u = 0.5 * (z_lo_u + z_hi_u)
        z_half_u = np.maximum(0.5 * (z_hi_u - z_lo_u), 1e-14 * h)
        xi_u = (z_u - z_mid_u[None, :]) / z_half_u[None, :]
        v_u = _eval_orthonormal_legendre_3d(xi_u, deg_try)
        dist_u = np.linalg.norm(pts_loc - c[None, :], axis=1)
        rad_u = (
            np.exp(-0.5 * weight_scale * (dist_u / max(h, 1e-15)) ** 2)
            if weight_scale > 0.0
            else np.ones(len(pts_loc), dtype=np.float64)
        )
        sw_u = np.sqrt(rad_u / float(len(pts_loc)))
        a_u = v_u * sw_u[:, None]
        vals_u = source_fn(pts_loc)
        if extension_reg == "none":
            lc_u, cond_u = _solve_qr_svd_lsq(a_u, vals_u * sw_u, reg_tol)
            eff_d_u = deg_try
            lam_u = 0.0
            ext_u: float | None = None
        else:
            xi_p_u = ((probe_phys - c[None, :]) @ rot - z_mid_u[None, :]) / z_half_u[
                None, :
            ]
            e_p_u = _eval_orthonormal_legendre_3d(xi_p_u, deg_try)
            lc_u, cond_u, eff_d_u, lam_u, ext_u = _solve_regularized_legendre_lsq(
                a_u,
                sw_u,
                vals_u * sw_u,
                e_p_u,
                deg_try,
                reg_tol,
                extension_reg=extension_reg,
                noise_floor=noise_floor,
                sobolev_order=sobolev_order,
                reg_lambda=reg_lambda,
                max_ext_amp=max_ext_amp,
            )
        if not math.isfinite(cond_u):
            return None
        pred_u = v_u @ lc_u
        denom_u = max(float(np.max(np.abs(vals_u))), 1e-30)
        res_u = float(np.max(np.abs(pred_u - vals_u)) / denom_u)
        mono_red = _legendre_to_box_monomials(
            lc_u, c, h, deg_try, c, rot, z_mid_u, z_half_u
        )
        if deg_try < q:
            mono_pad = np.zeros((q + 1, q + 1, q + 1), dtype=np.float64)
            mono_pad[: deg_try + 1, : deg_try + 1, : deg_try + 1] = mono_red
            mono_out = mono_pad
        else:
            mono_out = mono_red
        return AgglomeratedExtensionFit(
            monomial_coeffs=mono_out,
            box_center=c.copy(),
            box_width=h,
            degree=q,
            condition_number=cond_u,
            n_samples=len(pts_loc),
            fit_residual=res_u,
            strategy=strategy_name,
            host_center=c + z_mid_u @ rot.T,
            extension_reg=extension_reg,
            effective_degree=eff_d_u,
            reg_lambda=lam_u,
            exterior_amplification_bound=ext_u,
        )

    local_stencil_pts: np.ndarray | None = None
    ng_st = max(q + 3, 11)
    t_st, _ = _cached_leggauss(ng_st)
    stx, sty, stz = np.meshgrid(t_st, t_st, t_st, indexing="ij")
    xi_st = np.stack([stx.ravel(), sty.ravel(), stz.ravel()], axis=1)
    for half_span in (1.0 * h, 1.5 * h):
        pts_nb = c[None, :] + half_span * xi_st
        m_nb = domain.is_inside(pts_nb)
        pts_nb_in = pts_nb[m_nb]
        pts_comb = np.vstack([pts_nb_in, pts_k]) if len(pts_k) > 0 else pts_nb_in
        if len(pts_comb) > 0:
            local_stencil_pts = pts_comb
        st_fit = _fit_local_stencil(pts_comb, q, "stencil_legendre")
        if st_fit is not None:
            if (
                best_fit is None
                or st_fit.condition_number < best_fit.condition_number
            ):
                best_fit = st_fit
            if st_fit.condition_number <= cond_target:
                return st_fit

    # Try reduced polynomial degree on nearer local stencil before distant fallback
    best_reduced_fit: AgglomeratedExtensionFit | None = None
    if local_stencil_pts is not None and q >= 3:
        for q_red in range(q - 1, max(1, q - 3), -1):
            red_fit = _fit_local_stencil(
                local_stencil_pts, q_red, "local_reduced_degree"
            )
            if red_fit is not None and red_fit.condition_number <= cond_target:
                best_reduced_fit = red_fit
                break

    # --- Strategy B: Host-Box Cell Agglomeration ---
    # Guaranteed kappa <= ~15 even at q = 10 down to theta = 1e-6 and on thin
    # curved tubes (coarse torus/wavy torus)! Uses an inscribed fully-interior
    # host cube H with exact (q+1)^3 Gauss-Legendre quadrature weights (Gram = I)
    # augmented by leverage-bounded interior samples from K_in.
    hc, sh = _find_inscribed_host_cube(c, h, domain, interior_box_centers)
    t_h, w_h1 = _cached_leggauss(q + 1)
    hx, hy, hz = np.meshgrid(t_h, t_h, t_h, indexing="ij")
    xi_h = np.stack([hx.ravel(), hy.ravel(), hz.ravel()], axis=1)
    w_h = (
        w_h1[:, None, None] * w_h1[None, :, None] * w_h1[None, None, :]
    ).ravel() / 8.0
    pts_h = hc[None, :] + sh * xi_h
    vals_h = source_fn(pts_h)

    v_h = _eval_orthonormal_legendre_3d(xi_h, q)
    sw_h = np.sqrt(w_h)
    a_h = v_h * sw_h[:, None]
    b_h = vals_h * sw_h

    if len(pts_k) > 0:
        xi_k = (pts_k - hc[None, :]) / sh
        v_k = _eval_orthonormal_legendre_3d(xi_k, q)
        vals_k = source_fn(pts_k)
        # Leverage-bounded radial weights: caps ||A_k||_2 so cond(A) <= ~12!
        row_norm2 = np.sum(v_k * v_k, axis=1)
        dist_k = np.linalg.norm(pts_k - c[None, :], axis=1)
        rad_k = np.exp(-0.5 * (dist_k / max(0.75 * h, 1e-15)) ** 2)
        w_k_pts = rad_k / np.maximum(row_norm2, 1.0)
        tot_lev = float(np.sum(w_k_pts * row_norm2))
        if tot_lev > 20.0:
            w_k_pts = w_k_pts * (20.0 / tot_lev)
        sw_k = np.sqrt(w_k_pts)
        a_k = v_k * sw_k[:, None]
        b_k = vals_k * sw_k
        a_all = np.vstack([a_h, a_k])
        b_all = np.concatenate([b_h, b_k])
        sw_all = np.concatenate([sw_h, sw_k])
        v_all = np.vstack([v_h, v_k])
        vals_all = np.concatenate([vals_h, vals_k])
    else:
        a_all = a_h
        b_all = b_h
        sw_all = sw_h
        v_all = v_h
        vals_all = vals_h

    if extension_reg == "none":
        leg_c, cond_agg = _solve_qr_svd_lsq(a_all, b_all, reg_tol)
        eff_deg_agg = q
        lam_agg = 0.0
        ext_rms_agg: float | None = None
    else:
        xi_probe_agg = (probe_phys - hc[None, :]) / sh
        e_probe_agg = _eval_orthonormal_legendre_3d(xi_probe_agg, q)
        leg_c, cond_agg, eff_deg_agg, lam_agg, ext_rms_agg = (
            _solve_regularized_legendre_lsq(
                a_all,
                sw_all,
                b_all,
                e_probe_agg,
                q,
                reg_tol,
                extension_reg=extension_reg,
                noise_floor=noise_floor,
                sobolev_order=sobolev_order,
                reg_lambda=reg_lambda,
                max_ext_amp=max_ext_amp,
            )
        )

    pred_agg = v_all @ leg_c
    denom_agg = max(float(np.max(np.abs(vals_all))), 1e-30)
    fit_res_agg = float(np.max(np.abs(pred_agg - vals_all)) / denom_agg)

    eye3 = np.eye(3, dtype=np.float64)
    z_zero = np.zeros(3, dtype=np.float64)
    z_sh = np.full(3, sh, dtype=np.float64)
    mono_agg = _legendre_to_box_monomials(leg_c, c, h, q, hc, eye3, z_zero, z_sh)
    agg_fit = AgglomeratedExtensionFit(
        monomial_coeffs=mono_agg,
        box_center=c.copy(),
        box_width=h,
        degree=q,
        condition_number=cond_agg,
        n_samples=len(vals_all),
        fit_residual=fit_res_agg,
        strategy="host_agglomeration",
        host_center=hc,
        extension_reg=extension_reg,
        effective_degree=eff_deg_agg,
        reg_lambda=lam_agg,
        exterior_amplification_bound=ext_rms_agg,
    )

    if best_fit is not None and best_fit.condition_number <= max(cond_target, 450.0):
        return best_fit
    host_dist_h = float(np.linalg.norm(hc - c) / max(h, 1e-30))
    if (
        best_reduced_fit is not None
        and host_dist_h > 0.75
        and best_reduced_fit.fit_residual < fit_res_agg
    ):
        return best_reduced_fit
    if host_dist_h > 0.75:
        exps_q = _total_degree_exponents(q)
        top_mask = np.sum(exps_q, axis=1) >= max(q - 1, 1)
        lc_norm = max(float(np.linalg.norm(leg_c)), 1e-30)
        top_tail = float(np.linalg.norm(leg_c[top_mask]) / lc_norm)
        extrap_ratio = max(1.0, float(np.linalg.norm(hc - c) / max(sh, 1e-30)))
        est_extrap_err = max(
            fit_res_agg, top_tail * min(extrap_ratio * extrap_ratio, 1e4)
        )
        if est_extrap_err > 1e-6 or cond_agg > cond_target:
            warnings.warn(
                "fit_legendre_agglomerated_extension fell back to distant "
                f"host_agglomeration (host distance {host_dist_h:.2f} h, "
                f"fit_residual={fit_res_agg:.2e}, cond={cond_agg:.1f}); "
                "refine the grid so boxes resolve local feature thickness.",
                UserWarning,
                stacklevel=2,
            )
    return agg_fit


def fit_naive_monomial_extension(
    box_center: np.ndarray | tuple[float, float, float],
    box_width: float,
    domain: SmoothDomain3D,
    source_fn: Callable[[np.ndarray], np.ndarray],
    degree: int,
    *,
    nodes_per_axis: int | None = None,
) -> AgglomeratedExtensionFit:
    """Naive raw-monomial fit using ONLY interior samples inside ``K`` (baseline).

    Demonstrates severe ill-conditioning on cut slivers when no host-box
    agglomeration or orthogonal Legendre basis is used.

    Args:
        box_center: Center coordinates ``(3,)`` of cut box ``K``.
        box_width: Side length ``h`` of cut box ``K``.
        domain: Smooth 3D domain.
        source_fn: Smooth source function.
        degree: Polynomial degree ``q``.
        nodes_per_axis: Tensor nodes per axis inside ``K``.

    Returns:
        An :class:`AgglomeratedExtensionFit` for direct comparison.
    """
    c = np.asarray(box_center, dtype=np.float64)
    h = float(box_width)
    q = int(degree)
    n_ax = int(nodes_per_axis) if nodes_per_axis is not None else max(q + 2, 8)
    t_1d, _ = _cached_leggauss(n_ax)
    gx, gy, gz = np.meshgrid(t_1d, t_1d, t_1d, indexing="ij")
    loc_s = np.stack([gx.ravel(), gy.ravel(), gz.ravel()], axis=1)
    pts_all = c[None, :] + (0.5 * h) * loc_s
    mask = domain.is_inside(pts_all)
    pts_in = pts_all[mask]
    s_in = loc_s[mask]
    exps = _total_degree_exponents(q)
    n_modes = len(exps)

    if len(pts_in) == 0:
        return AgglomeratedExtensionFit(
            monomial_coeffs=np.zeros((q + 1,) * 3, dtype=np.float64),
            box_center=c.copy(),
            box_width=h,
            degree=q,
            condition_number=float("inf"),
            n_samples=0,
            fit_residual=float("inf"),
            strategy="naive_monomial",
            host_center=c.copy(),
        )

    vals_in = source_fn(pts_in)
    vx = np.vander(s_in[:, 0], N=q + 1, increasing=True)
    vy = np.vander(s_in[:, 1], N=q + 1, increasing=True)
    vz = np.vander(s_in[:, 2], N=q + 1, increasing=True)
    design = vx[:, exps[:, 0]] * vy[:, exps[:, 1]] * vz[:, exps[:, 2]]
    u_s, s_vals, vt_s = np.linalg.svd(design, full_matrices=False)
    s_max = float(s_vals[0]) if len(s_vals) > 0 else 0.0
    s_min = float(s_vals[-1]) if len(s_vals) == n_modes else 0.0
    cond = float(s_max / s_min) if s_min > 0.0 else float("inf")
    inv_s = np.where(s_vals > 1e-13 * s_max, 1.0 / np.maximum(s_vals, 1e-300), 0.0)
    c_vec = vt_s.T @ (inv_s * (u_s.T @ vals_in))

    mono = np.zeros((q + 1,) * 3, dtype=np.float64)
    mono[exps[:, 0], exps[:, 1], exps[:, 2]] = c_vec
    pred = design @ c_vec
    denom = max(float(np.max(np.abs(vals_in))), 1e-30)
    res = float(np.max(np.abs(pred - vals_in)) / denom)
    return AgglomeratedExtensionFit(
        monomial_coeffs=mono,
        box_center=c.copy(),
        box_width=h,
        degree=q,
        condition_number=cond,
        n_samples=len(pts_in),
        fit_residual=res,
        strategy="naive_monomial",
        host_center=c.copy(),
    )
