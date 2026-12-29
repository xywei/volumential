# SPDX-License-Identifier: MIT
# ruff: noqa: E501
"""Compiled C99/OpenMP classical kernel & derivative matrix on adaptive 2D/3D trees.

Extends :mod:`volumential.fmm.adaptive_native_fmm` with full second-derivative
(Hessian, ``pg = 3``) evaluation across 2D & 3D Laplace, Yukawa, and low/mid-k
Helmholtz (real and complex wavenumbers with :math:`\\operatorname{Im} k \\ge 0`)
and adds compiled C99+OpenMP composite FMM evaluators for classical vector and
higher-order PDEs sharing a single adaptive quadtree/octree and fused List-1 P2P:

- :class:`AdaptiveClassicalFMM`: 2D & 3D Laplace, Yukawa, and low/mid-:math:`k`
  Helmholtz with ``pg in {1, 2, 3}`` (potential, gradient, symmetric Hessian:
  3 components ``(u_xx, u_xy, u_yy)`` in 2D and 6 components
  ``(u_xx, u_xy, u_xz, u_yy, u_yz, u_zz)`` in 3D), charges, dipoles, charges +
  dipoles, ``nd >= 1``, and ``sources == targets`` or ``sources != targets``.
- :class:`AdaptiveStokes3DFMM`: 3D Stokeslet + Stresslet to velocity, pressure,
  and velocity gradient via the exact 4-scalar 3D Laplace harmonic decomposition
  plus fused C99+OpenMP List-1 P2P.
- :class:`AdaptiveMaxwell3DFMM`: 3D time-harmonic Maxwell equations at real or
  complex wavenumber :math:`k` (:math:`\\operatorname{Im} k \\ge 0`, including
  the static :math:`k = 0` limit) supporting both physical electromagnetic fields
  :math:`(\\mathbf{E}, \\mathbf{H})` from electric/magnetic currents and charges
  and the ``emfmm3d`` interface :math:`(\\mathbf{E}, \\nabla\\times\\mathbf{E},
  \\nabla\\cdot\\mathbf{E})` via compiled 3D Helmholtz/Laplace far-field calls
  plus fused C99+OpenMP List-1 P2P.
- :class:`AdaptiveStokes2DFMM`: 2D Stokeslet + Stresslet to velocity, pressure,
  and velocity gradient via the exact 3-scalar 2D Laplace decomposition plus
  fused C99+OpenMP List-1 P2P.
- :class:`AdaptiveBiharmonic2DFMM`: 2D scalar biharmonic
  (:math:`r^2 \\log r` + dipoles to potential, gradient, and Hessian) and complex
  Goursat biharmonic (``bhfmm2d`` parity plus Hessian) via exact 2D Laplace /
  Cauchy decompositions plus fused C99+OpenMP List-1 P2P.

All evaluators default to compiled C99+OpenMP (cached privately under ``0o700``)
and automatically fall back to pure-NumPy/SciPy when no C99 compiler is present.
"""

from __future__ import annotations

import contextlib
import itertools
import math
import threading
import time
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.special import hankel1, iv, jv, kv, roots_legendre

from volumential._runtime.native_compile import (
    private_native_cache_dir,
)
from volumential.fmm.adaptive_native_fmm import (
    _CONE_AXIS,
    _LAPLACE_GGQ_TABLES,
    AdaptiveBackendMode,
    AdaptiveFMMTiming,
    AdaptiveKernelKind,
    AdaptiveTree,
    AdaptiveTreeConfig,
    KernelNormalization,
    PointsLayout,
    _build_3d_cone_plans,
    _build_m2l_3d_ops_cached,
    _build_octant_m2m_matrix_cached,
    _build_wigner_axis_rotations_cached,
    _canonical_list2_cone_tables,
    _default_max_leaf_size,
    _eval_reduced_bessel_i_np,
    _eval_reduced_bessel_k_np,
    _eval_schmidt_solid_harmonics_np,
    _kernel_scale,
    _Level3DConePlan,
    _normalize_densities,
    _normalize_points,
    _peak_rss_mb,
    _resolve_backend,
    _schmidt_diff_csr,
    _schmidt_mode_parities,
    _schmidt_recurrence_tables,
    adaptive_native_c_available,
    build_adaptive_tree,
)
from volumential.kernels.greens import (
    direct_scalar_eval_numpy as _direct_scalar_numpy,
)
from volumential.kernels.special_functions import (
    eval_reduced_bessel_h_3d as _eval_reduced_bessel_h_3d_np,
    eval_reduced_bessel_j_3d as _eval_reduced_bessel_j_3d_np,
)


_INV_4PI: float = 1.0 / (4.0 * math.pi)
_INV_2PI: float = 1.0 / (2.0 * math.pi)
_INV_8PI: float = 1.0 / (8.0 * math.pi)


# ---------------------------------------------------------------------------
# 1. Public Result Containers & Order Selection
# ---------------------------------------------------------------------------


@dataclass
class ClassicalScalarFMMResult:
    """Result container returned by :class:`AdaptiveClassicalFMM` and
    :func:`classical_fmm_eval`.

    Parameters
    ----------
    pot:
        Evaluated potential of shape ``(n_tgt,)`` or ``(nd, n_tgt)``.
    grad:
        Evaluated gradient of shape ``(dim, n_tgt)`` or ``(nd, dim, n_tgt)``
        when ``pg >= 2``, else ``None``.
    hess:
        Evaluated symmetric Hessian of shape ``(3, n_tgt)`` / ``(nd, 3, n_tgt)``
        in 2D (ordered ``[u_xx, u_xy, u_yy]``) or ``(6, n_tgt)`` /
        ``(nd, 6, n_tgt)`` in 3D (ordered ``[u_xx, u_xy, u_xz, u_yy, u_yz,
        u_zz]``) when ``pg == 3``, else ``None``.
    timing:
        Stage wall-clock timings and tree metadata.
    """

    pot: np.ndarray
    grad: np.ndarray | None
    hess: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class StokesFMMResult:
    """Result container returned by :class:`AdaptiveStokes3DFMM` and
    :class:`AdaptiveStokes2DFMM`.

    Parameters
    ----------
    vel:
        Velocity vector field of shape ``(dim, n_tgt)`` or ``(nd, dim, n_tgt)``.
    pressure:
        Scalar pressure field of shape ``(n_tgt,)`` or ``(nd, n_tgt)`` when
        requested, else ``None``.
    grad:
        Velocity gradient tensor of shape ``(dim, dim, n_tgt)`` or
        ``(nd, dim, dim, n_tgt)`` when ``pg == 2``, else ``None``. Entry
        ``grad[..., i, j, :]`` stores :math:`\\partial u_j / \\partial x_i`.
    timing:
        Stage wall-clock timings and tree metadata.
    """

    vel: np.ndarray
    pressure: np.ndarray | None
    grad: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class MaxwellFMMResult:
    """Result container returned by :class:`AdaptiveMaxwell3DFMM`.

    Parameters
    ----------
    e_field:
        Complex electric field :math:`\\mathbf{E}` of shape ``(3, n_tgt)`` or
        ``(nd, 3, n_tgt)`` when requested, else ``None``.
    h_field:
        Complex magnetic field :math:`\\mathbf{H}` of shape ``(3, n_tgt)`` or
        ``(nd, 3, n_tgt)`` when requested via :meth:`AdaptiveMaxwell3DFMM.evaluate`,
        else ``None``.
    curl_e:
        Complex curl :math:`\\nabla \\times \\mathbf{E}` of shape ``(3, n_tgt)``
        or ``(nd, 3, n_tgt)`` when requested via
        :meth:`AdaptiveMaxwell3DFMM.evaluate_em3d`, else ``None``.
    div_e:
        Complex divergence :math:`\\nabla \\cdot \\mathbf{E}` of shape
        ``(n_tgt,)`` or ``(nd, n_tgt)`` when requested via
        :meth:`AdaptiveMaxwell3DFMM.evaluate_em3d`, else ``None``.
    timing:
        Stage wall-clock timings and tree metadata.
    """

    e_field: np.ndarray | None
    h_field: np.ndarray | None
    curl_e: np.ndarray | None
    div_e: np.ndarray | None
    timing: AdaptiveFMMTiming


@dataclass
class Biharmonic2DFMMResult:
    """Result container returned by :class:`AdaptiveBiharmonic2DFMM`.

    Parameters
    ----------
    pot:
        Evaluated biharmonic potential of shape ``(n_tgt,)`` or ``(nd, n_tgt)``.
    grad:
        Evaluated gradient of shape ``(2, n_tgt)`` / ``(nd, 2, n_tgt)`` for
        scalar biharmonic or ``(3, n_tgt)`` / ``(nd, 3, n_tgt)`` for Goursat
        biharmonic when ``pg >= 2``, else ``None``.
    hess:
        Evaluated symmetric Hessian ``[u_xx, u_xy, u_yy]`` of shape
        ``(3, n_tgt)`` or ``(nd, 3, n_tgt)`` when ``pg == 3``, else ``None``.
    timing:
        Stage wall-clock timings and tree metadata.
    """

    pot: np.ndarray
    grad: np.ndarray | None
    hess: np.ndarray | None
    timing: AdaptiveFMMTiming


def _select_order_classical(
    dim: int,
    kernel: AdaptiveKernelKind,
    tol: float,
    *,
    kh_max: float = 0.0,
    has_dipoles: bool = False,
    pg: int = 1,
) -> int:
    """Select expansion order ``p`` achieving ``max_rel_err < tol`` for ``pg=1..3``."""
    tol_f = float(tol)
    if not math.isfinite(tol_f) or tol_f <= 0.0 or tol_f > 0.1:
        raise ValueError(f"tol must lie in (0, 0.1], got {tol!r}")
    extra_deriv = (1 if has_dipoles else 0) + max(0, int(pg) - 1)
    if dim == 2:
        if kernel == "laplace":
            base = math.ceil(math.log(0.25 * tol_f) / math.log(math.sqrt(2.0) / 3.0))
            return max(8, min(68, base + 2 + extra_deriv))
        base = math.ceil(math.log(0.25 * tol_f) / math.log(math.sqrt(2.0) / 3.0))
        wave_extra = (
            math.ceil(1.35 * kh_max + 2.5 * (kh_max ** (1.0 / 3.0)))
            if kh_max > 0.0
            else 0
        )
        return max(8, min(68, base + 2 + wave_extra + extra_deriv))

    # 3D Laplace, Yukawa, and low/mid-k Helmholtz
    base = math.ceil(math.log(0.20 * tol_f) / math.log(0.365))
    if kernel == "helmholtz":
        wave_extra = (
            math.ceil(1.0 * kh_max + 0.8 * (kh_max ** (1.0 / 3.0)))
            if kh_max > 0.0
            else 0
        )
        helm_deriv = (1 if has_dipoles else 0) + (1 if int(pg) >= 2 else 0)
        return max(6, min(37, base + wave_extra + helm_deriv))
    yuk_extra = math.ceil(0.35 * max(0.0, kh_max))
    return max(6, min(35, base + yuk_extra + extra_deriv))


# ---------------------------------------------------------------------------
# 2. 3D Helmholtz Reduced Spherical Bessel, M2M & 6-Cone Plane-Wave Tables
# ---------------------------------------------------------------------------


@lru_cache(maxsize=128)
def _build_octant_m2m_helm3d_cached(
    order: int, kh_re_key: float, kh_im_key: float
) -> tuple[np.ndarray, np.ndarray]:
    """Build canonical ``(+,+,+)`` child-to-parent M2M matrix for 3D Helmholtz."""
    p = int(order)
    kh_c = complex(float(kh_re_key), float(kh_im_key))
    ak = abs(kh_c)
    rho0 = 1.0 if ak == 0.0 else min(1.0, 2.5 / max(ak, 1.0))
    n_th = p + 6 + math.ceil(0.5 * ak)
    n_ph = 2 * n_th + 1
    u_gl, w_gl = roots_legendre(n_th)
    ph = 2.0 * math.pi * np.arange(n_ph, dtype=np.float64) / n_ph
    sin_th = np.sqrt(np.maximum(1.0 - u_gl * u_gl, 0.0))
    uu = np.repeat(u_gl, n_ph)
    ss = np.repeat(sin_th, n_ph)
    pp = np.tile(ph, n_th)
    ww = np.repeat(w_gl, n_ph) * (2.0 * math.pi / n_ph)
    ux, uy, uz = ss * np.cos(pp), ss * np.sin(pp), uu

    px = 0.5 * rho0 * ux + 0.25
    py = 0.5 * rho0 * uy + 0.25
    pz = 0.5 * rho0 * uz + 0.25
    r_p_h = _eval_schmidt_solid_harmonics_np(p, px, py, pz, 0.0).astype(
        np.complex128
    )
    r_p_rad = np.sqrt(px * px + py * py + pz * pz)
    fn_p = _eval_reduced_bessel_j_3d_np(p, (2.0 * kh_c) * r_p_rad)
    for n in range(p + 1):
        r_p_h[:, n * n : (n + 1) ** 2] *= fn_p[:, n : n + 1]

    s_c = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
    s_c_norm2 = np.sum((s_c * s_c) * ww[:, None], axis=0)
    fn_rho = _eval_reduced_bessel_j_3d_np(
        p, np.array([kh_c * rho0], dtype=np.complex128)
    )[0]
    scale_c = np.empty((p + 1) ** 2, dtype=np.complex128)
    for n in range(p + 1):
        scale_c[n * n : (n + 1) ** 2] = 1.0 / (
            s_c_norm2[n * n : (n + 1) ** 2] * fn_rho[n] * (rho0**n)
        )
    t_mat = ((r_p_h.T * ww[None, :]) @ s_c) * scale_c[None, :]
    t_re = np.ascontiguousarray(np.real(t_mat), dtype=np.float64)
    t_im = np.ascontiguousarray(np.imag(t_mat), dtype=np.float64)
    t_re.setflags(write=False)
    t_im.setflags(write=False)
    return t_re, t_im


def _build_helm3d_radial_rule(
    tol: float, kh: complex
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build verified Sommerfeld contour ``(s_nodes, k_tan, weights)`` for 3D Helmholtz."""
    rmax = 4.0 * math.sqrt(2.0)
    bdy_z = np.concatenate(
        [
            np.ones(24),
            np.linspace(1.0, 4.0, 14),
            np.full(16, 4.0),
            np.linspace(1.0, 4.0, 14),
        ]
    )
    bdy_rho = np.concatenate(
        [
            np.linspace(0.0, rmax, 24),
            np.full(14, rmax),
            np.linspace(0.0, rmax, 16),
            np.zeros(14),
        ]
    )
    bdy_r = np.sqrt(bdy_z * bdy_z + bdy_rho * bdy_rho)
    exact = np.exp(1j * kh * bdy_r) / bdy_r
    denom = np.maximum(np.abs(exact), 1.0e-300)

    kr, ki = float(kh.real), float(kh.imag)
    exp_k = max(2, min(12, math.ceil(-math.log10(tol) - 1.0e-12)))

    # Regime A: pure real or small-damping L-contour (propagating + GGQ evanescent)
    if ki <= 0.25 * abs(kr) and ki * rmax <= 3.0:
        lam_t, w_t, _, _, _ = _LAPLACE_GGQ_TABLES[exp_k]
        s_ev_ggq = np.asarray(lam_t, dtype=np.complex128)
        lam_ev_ggq = np.sqrt(s_ev_ggq * s_ev_ggq + kh * kh)
        w_ev_ggq = np.asarray(w_t, dtype=np.complex128)

        n_prop_base = max(
            8,
            math.ceil(2.0 * abs(kh) * rmax / math.pi + (-math.log10(tol)) * 1.1),
        )
        for extra in (0, 8, 20):
            n_prop = n_prop_base + extra
            ug, wg = roots_legendre(n_prop)
            u = 0.5 * (ug + 1.0)
            wu = 0.5 * wg
            s1 = -1j * kh * u
            lam1 = kh * np.sqrt(1.0 - u * u)
            w1 = 1j * kh * wu
            s_all = np.concatenate([s1, s_ev_ggq])
            lam_all = np.concatenate([lam1, lam_ev_ggq])
            w_all = np.concatenate([w1, w_ev_ggq])
            approx = (
                np.exp(-bdy_z[:, None] * s_all[None, :])
                * jv(0, bdy_rho[:, None] * lam_all[None, :])
            ) @ w_all
            err = float(np.max(np.abs(approx - exact) / denom))
            if err < 0.75 * tol:
                return (
                    np.ascontiguousarray(s_all, dtype=np.complex128),
                    np.ascontiguousarray(lam_all, dtype=np.complex128),
                    np.ascontiguousarray(w_all, dtype=np.complex128),
                )

        # Fallback: panel Gauss-Legendre evanescent segment
        t_max = math.log(12.0 / tol) + 4.0
        n_pan = max(2, math.ceil(t_max / 5.0))
        edges = np.linspace(0.0, t_max, n_pan + 1)
        xg, wg = roots_legendre(20)
        ts_l = [
            0.5 * (b - a) * xg + 0.5 * (b + a) for a, b in itertools.pairwise(edges)
        ]
        ws_l = [0.5 * (b - a) * wg for a, b in itertools.pairwise(edges)]
        s2 = np.concatenate(ts_l).astype(np.complex128)
        lam2 = np.sqrt(s2 * s2 + kh * kh)
        w2 = np.concatenate(ws_l).astype(np.complex128)
        n_prop = n_prop_base + 24
        ug, wg_p = roots_legendre(n_prop)
        u = 0.5 * (ug + 1.0)
        s1 = -1j * kh * u
        lam1 = kh * np.sqrt(1.0 - u * u)
        w1 = 1j * kh * (0.5 * wg_p)
        return (
            np.ascontiguousarray(np.concatenate([s1, s2]), dtype=np.complex128),
            np.ascontiguousarray(np.concatenate([lam1, lam2]), dtype=np.complex128),
            np.ascontiguousarray(np.concatenate([w1, w2]), dtype=np.complex128),
        )

    # Regime B: complex k with substantial Im(k) > 0 -> smooth real-lambda hyperbola!
    # alpha = ki + t, s(alpha) = alpha - i*(kr*ki)/alpha => lam(t) >= 0 is purely real!
    t_max = math.log(12.0 / tol) + 4.0
    for n_per_panel in (16, 24, 36):
        u_max = math.sqrt(min(2.0, t_max))
        xg, wg = roots_legendre(n_per_panel)
        u0 = 0.5 * u_max * (xg + 1.0)
        wu0 = 0.5 * u_max * wg
        t0 = u0 * u0
        wt0 = 2.0 * u0 * wu0
        ts_list = [t0]
        ws_list = [wt0]
        if t_max > u_max * u_max:
            n_rem = max(2, math.ceil((t_max - u_max * u_max) / 4.5))
            edges = np.linspace(u_max * u_max, t_max, n_rem + 1)
            for a, b in itertools.pairwise(edges):
                ts_list.append(0.5 * (b - a) * xg + 0.5 * (b + a))
                ws_list.append(0.5 * (b - a) * wg)
        t_all = np.concatenate(ts_list)
        wt_all = np.concatenate(ws_list)
        alpha = ki + t_all
        s_all = alpha - 1j * (kr * ki) / alpha
        ds_da = 1.0 + 1j * (kr * ki) / (alpha * alpha)
        lam_all = np.sqrt(
            np.maximum(t_all * (t_all + 2.0 * ki) * (1.0 + (kr / alpha) ** 2), 0.0)
        ).astype(np.complex128)
        w_all = ds_da * wt_all
        approx = (
            np.exp(-bdy_z[:, None] * s_all[None, :])
            * jv(0, bdy_rho[:, None] * lam_all[None, :])
        ) @ w_all
        err = float(np.max(np.abs(approx - exact) / denom))
        if err < 0.75 * tol or n_per_panel == 36:
            return (
                np.ascontiguousarray(s_all, dtype=np.complex128),
                np.ascontiguousarray(lam_all, dtype=np.complex128),
                np.ascontiguousarray(w_all, dtype=np.complex128),
            )

    raise RuntimeError("unreachable")


def _pick_azimuthal_rings_helm3d(
    s_nodes: np.ndarray,
    k_tan: np.ndarray,
    weights: np.ndarray,
    tol: float,
    kh: complex,
    rho_max: float,
) -> np.ndarray:
    """Select minimal half-circle trapezoidal ring counts ``H_j`` for 3D Helmholtz."""
    n_lam = int(s_nodes.size)
    rgrid = np.linspace(0.2, rho_max, 24)
    r3 = np.sqrt(1.0 + rgrid * rgrid)
    inv_exact = r3 * np.exp(kh.imag * r3)
    hs = np.empty(n_lam, dtype=np.int32)
    thresh = 0.25 * tol / math.sqrt(max(n_lam, 1))
    for i in range(n_lam):
        sk = s_nodes[i]
        kk = k_tan[i]
        wk = abs(weights[i])
        decay = math.exp(-float(sk.real))
        chosen = 96
        min_h = max(2, math.ceil(0.5 * abs(kk) * rho_max) + 1)
        for h_val in range(min_h, 140):
            err = (
                2.0
                * wk
                * decay
                * float(np.max(np.abs(jv(2 * h_val, kk * rgrid)) * inv_exact))
            )
            if err < thresh:
                chosen = h_val
                break
        hs[i] = chosen
    return hs


@dataclass(frozen=True)
class _M2L3DHelmOperators:
    """Cached complex 3D 6-cone plane-wave M2L operators for ``(order, kh, tol)``."""

    order: int
    n_sh: int
    n_ch: int
    n_ch_even: int
    n_ch_odd: int
    n_lam: int
    k_rad_even: int
    k_rad_odd: int
    rad_even_re: np.ndarray
    rad_even_im: np.ndarray
    rad_even_col: np.ndarray
    rad_odd_re: np.ndarray
    rad_odd_im: np.ndarray
    rad_odd_col: np.ndarray
    rad_e2l_re: np.ndarray
    rad_e2l_im: np.ndarray
    sh_to_ch: np.ndarray
    sh_z_par: np.ndarray
    mode_counts: tuple[int, int, int]
    ring_of_mode: tuple[np.ndarray, np.ndarray, np.ndarray]
    ring_starts: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_even: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_odd: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_w_re: tuple[np.ndarray, np.ndarray, np.ndarray]
    az_w_im: tuple[np.ndarray, np.ndarray, np.ndarray]
    shift_pos_re: tuple[np.ndarray, ...]
    shift_pos_im: tuple[np.ndarray, ...]
    shift_neg_re: tuple[np.ndarray, ...]
    shift_neg_im: tuple[np.ndarray, ...]
    w_z2y: np.ndarray
    w_z2x: np.ndarray
    w_y2z: np.ndarray
    w_x2z: np.ndarray
    deg_meta: np.ndarray


@lru_cache(maxsize=64)
def _build_m2l_3d_helm_ops_cached(
    order: int, kh_re_key: float, kh_im_key: float, tol_key: float
) -> _M2L3DHelmOperators:
    """Build and cache complex 3D Helmholtz 6-cone plane-wave M2L operators."""
    p = int(order)
    kh = complex(float(kh_re_key), float(kh_im_key))
    tol = float(tol_key)
    n_sh = (p + 1) ** 2
    n_ch = 2 * p + 1

    s_nodes, k_tan, weights = _build_helm3d_radial_rule(tol, kh)
    h_by_ax = (
        _pick_azimuthal_rings_helm3d(
            s_nodes, k_tan, weights, tol, kh, 4.0 * math.sqrt(2.0)
        ),
        _pick_azimuthal_rings_helm3d(
            s_nodes, k_tan, weights, tol, kh, math.sqrt(20.0)
        ),
        _pick_azimuthal_rings_helm3d(
            s_nodes, k_tan, weights, tol, kh, 2.0 * math.sqrt(2.0)
        ),
    )

    n_lam = int(s_nodes.size)
    c_tbl = np.zeros((p + 1, p + 1, n_lam), dtype=np.complex128)
    for k in range(p + 1):
        p_prev2 = np.zeros(n_lam, dtype=np.complex128)
        p_prev1 = np.power(k_tan, k)
        c_tbl[k, k, :] = math.exp(-0.5 * math.lgamma(2 * k + 1)) * p_prev1
        if k + 1 <= p:
            p_cur = s_nodes * p_prev1
            c_tbl[k + 1, k, :] = math.exp(-0.5 * math.lgamma(2 * k + 2)) * p_cur
            p_prev2, p_prev1 = p_prev1, p_cur
            for n in range(k + 2, p + 1):
                c2 = float(n + k - 1) * (-kh * kh) / float((2 * n - 1) * (2 * n - 3))
                p_cur = (s_nodes * p_prev1 - c2 * p_prev2) / float(n - k)
                norm_nk = math.exp(
                    0.5 * (math.lgamma(n - k + 1) - math.lgamma(n + k + 1))
                )
                c_tbl[n, k, :] = norm_nk * p_cur
                p_prev2, p_prev1 = p_prev1, p_cur

    k_rad_even = (p // 2) + 1
    k_rad_odd = max(1, (p + 1) // 2)
    rad_even = np.zeros((n_ch, n_lam, k_rad_even), dtype=np.complex128)
    rad_even_col = np.zeros((n_ch, k_rad_even), dtype=np.int32)
    rad_odd = np.zeros((n_ch, n_lam, k_rad_odd), dtype=np.complex128)
    rad_odd_col = np.zeros((n_ch, k_rad_odd), dtype=np.int32)
    rad_e2l = np.zeros((n_sh, n_lam), dtype=np.complex128)
    sh_to_ch = np.zeros(n_sh, dtype=np.int32)
    sh_z_par = np.zeros(n_sh, dtype=np.float64)

    ch_specs: list[tuple[int, bool]] = []
    for ch_raw in range(n_ch):
        k = (ch_raw + 1) // 2
        is_sin = (ch_raw > 0) and ((ch_raw & 1) == 0)
        if (k & 1) == 0:
            ch_specs.append((k, is_sin))
    n_ch_even = len(ch_specs)
    for ch_raw in range(n_ch):
        k = (ch_raw + 1) // 2
        is_sin = (ch_raw > 0) and ((ch_raw & 1) == 0)
        if (k & 1) == 1:
            ch_specs.append((k, is_sin))
    n_ch_odd = n_ch - n_ch_even

    for ch, (k, is_sin) in enumerate(ch_specs):
        phase = (-1j) ** k
        sqrt2 = 1.0 if k == 0 else math.sqrt(2.0)
        pref = sqrt2 * phase
        ie = 0
        io = 0
        for n in range(k, p + 1):
            sh_idx = (
                n * n if k == 0 else (n * n + 2 * k if is_sin else n * n + 2 * k - 1)
            )
            val_vec = pref * c_tbl[n, k, :]
            if ((n - k) & 1) == 0:
                rad_even[ch, :, ie] = val_vec
                rad_even_col[ch, ie] = sh_idx
                ie += 1
            else:
                rad_odd[ch, :, io] = val_vec
                rad_odd_col[ch, io] = sh_idx
                io += 1
            neg_n = -1.0 if (n & 1) else 1.0
            rad_e2l[sh_idx, :] = neg_n * val_vec
            sh_to_ch[sh_idx] = ch
            sh_z_par[sh_idx] = -1.0 if ((n - k) & 1) else 1.0

    mode_counts: list[int] = []
    ring_of_mode: list[np.ndarray] = []
    ring_starts: list[np.ndarray] = []
    s_mode: list[np.ndarray] = []
    k_u: list[np.ndarray] = []
    k_v: list[np.ndarray] = []
    az_even: list[np.ndarray] = []
    az_odd: list[np.ndarray] = []
    az_w_re: list[np.ndarray] = []
    az_w_im: list[np.ndarray] = []

    for ax in range(3):
        hs = h_by_ax[ax]
        starts = np.zeros(n_lam + 1, dtype=np.int32)
        np.cumsum(hs, out=starts[1:])
        n_exp = int(starts[-1])
        mode_counts.append(n_exp)
        ring_starts.append(np.ascontiguousarray(starts, dtype=np.int32))

        rm = np.empty(n_exp, dtype=np.int32)
        sm = np.empty(n_exp, dtype=np.complex128)
        ku_a = np.empty(n_exp, dtype=np.complex128)
        kv_a = np.empty(n_exp, dtype=np.complex128)
        al_a = np.empty(n_exp, dtype=np.float64)
        wm_a = np.empty(n_exp, dtype=np.complex128)
        for j in range(n_lam):
            p0, p1 = int(starts[j]), int(starts[j + 1])
            hj = int(hs[j])
            angs = math.pi * (np.arange(hj, dtype=np.float64) + 0.5) / hj
            rm[p0:p1] = j
            sm[p0:p1] = s_nodes[j]
            al_a[p0:p1] = angs
            ku_a[p0:p1] = k_tan[j] * np.cos(angs)
            kv_a[p0:p1] = k_tan[j] * np.sin(angs)
            # Full-circle weight is w_j / (2 * H_j) for each of alpha and alpha + pi
            wm_a[p0:p1] = weights[j] / float(2 * hj)

        ring_of_mode.append(rm)
        s_mode.append(sm)
        k_u.append(ku_a)
        k_v.append(kv_a)
        az_w_re.append(np.ascontiguousarray(np.real(wm_a), dtype=np.float64))
        az_w_im.append(np.ascontiguousarray(np.imag(wm_a), dtype=np.float64))

        a_ev = np.empty((n_exp, n_ch_even), dtype=np.float64)
        for idx_e in range(n_ch_even):
            k, is_sin = ch_specs[idx_e]
            a_ev[:, idx_e] = np.sin(k * al_a) if is_sin else np.cos(k * al_a)
        a_od = np.empty((n_exp, n_ch_odd), dtype=np.float64)
        for idx_o in range(n_ch_odd):
            k, is_sin = ch_specs[n_ch_even + idx_o]
            a_od[:, idx_o] = np.sin(k * al_a) if is_sin else np.cos(k * al_a)

        az_even.append(np.ascontiguousarray(a_ev, dtype=np.float64))
        az_odd.append(np.ascontiguousarray(a_od, dtype=np.float64))

    cone_offsets, _, _ = _canonical_list2_cone_tables()
    s_pos_re: list[np.ndarray] = []
    s_pos_im: list[np.ndarray] = []
    s_neg_re: list[np.ndarray] = []
    s_neg_im: list[np.ndarray] = []
    for cone_id in range(6):
        ax = _CONE_AXIS[cone_id]
        offs = cone_offsets[cone_id].astype(np.float64)
        decay = np.exp(-offs[:, 2:3] * s_mode[ax][None, :])
        phase = offs[:, 0:1] * k_u[ax][None, :] + offs[:, 1:2] * k_v[ax][None, :]
        sp = decay * np.exp(1j * phase)
        sn = decay * np.exp(-1j * phase)
        s_pos_re.append(np.ascontiguousarray(np.real(sp), dtype=np.float64))
        s_pos_im.append(np.ascontiguousarray(np.imag(sp), dtype=np.float64))
        s_neg_re.append(np.ascontiguousarray(np.real(sn), dtype=np.float64))
        s_neg_im.append(np.ascontiguousarray(np.imag(sn), dtype=np.float64))

    w_z2y, w_z2x, w_y2z, w_x2z, deg_meta = _build_wigner_axis_rotations_cached(p)
    return _M2L3DHelmOperators(
        order=p,
        n_sh=n_sh,
        n_ch=n_ch,
        n_ch_even=n_ch_even,
        n_ch_odd=n_ch_odd,
        n_lam=n_lam,
        k_rad_even=k_rad_even,
        k_rad_odd=k_rad_odd,
        rad_even_re=np.ascontiguousarray(np.real(rad_even), dtype=np.float64),
        rad_even_im=np.ascontiguousarray(np.imag(rad_even), dtype=np.float64),
        rad_even_col=np.ascontiguousarray(rad_even_col, dtype=np.int32),
        rad_odd_re=np.ascontiguousarray(np.real(rad_odd), dtype=np.float64),
        rad_odd_im=np.ascontiguousarray(np.imag(rad_odd), dtype=np.float64),
        rad_odd_col=np.ascontiguousarray(rad_odd_col, dtype=np.int32),
        rad_e2l_re=np.ascontiguousarray(np.real(rad_e2l), dtype=np.float64),
        rad_e2l_im=np.ascontiguousarray(np.imag(rad_e2l), dtype=np.float64),
        sh_to_ch=np.ascontiguousarray(sh_to_ch, dtype=np.int32),
        sh_z_par=np.ascontiguousarray(sh_z_par, dtype=np.float64),
        mode_counts=(mode_counts[0], mode_counts[1], mode_counts[2]),
        ring_of_mode=(ring_of_mode[0], ring_of_mode[1], ring_of_mode[2]),
        ring_starts=(ring_starts[0], ring_starts[1], ring_starts[2]),
        az_even=(az_even[0], az_even[1], az_even[2]),
        az_odd=(az_odd[0], az_odd[1], az_odd[2]),
        az_w_re=(az_w_re[0], az_w_re[1], az_w_re[2]),
        az_w_im=(az_w_im[0], az_w_im[1], az_w_im[2]),
        shift_pos_re=tuple(s_pos_re),
        shift_pos_im=tuple(s_pos_im),
        shift_neg_re=tuple(s_neg_re),
        shift_neg_im=tuple(s_neg_im),
        w_z2y=w_z2y,
        w_z2x=w_z2x,
        w_y2z=w_y2z,
        w_x2z=w_x2z,
        deg_meta=deg_meta,
    )


# ---------------------------------------------------------------------------
# 3. Private 0o700 Cache, Loopty AOT Library & Native-C Kernel Dispatchers
# ---------------------------------------------------------------------------

_P2P_W: int = 4
_EMPTY_F64: np.ndarray = np.zeros(1, dtype=np.float64)
_EMPTY_I32: np.ndarray = np.zeros(1, dtype=np.int32)
_EMPTY_U8: np.ndarray = np.zeros(1, dtype=np.uint8)

_CLASSICAL_AOT_HOLDER: list[Any] = [None]
_CLASSICAL_AOT_LOCK = threading.Lock()


def _classical_cache_dir() -> Path:
    """Return private ``0o700`` disk cache dir for classical kernels AOT library."""
    return private_native_cache_dir(
        "classical_kernels_native", prefer_home_cache=True
    )


def classical_kernels_c_available() -> bool:
    """Return ``True`` when a working C99 compiler / Loopty Native-C backend is available."""
    return adaptive_native_c_available()


def _get_classical_aot_lib() -> Any:
    """Lazily build/load the SHA-256 verified Loopty AOT classical library."""
    lib = _CLASSICAL_AOT_HOLDER[0]
    if lib is not None:
        return lib
    with _CLASSICAL_AOT_LOCK:
        lib = _CLASSICAL_AOT_HOLDER[0]
        if lib is None:
            from volumential.fmm._classical_kernels import load_classical_aot_library

            lib = load_classical_aot_library(
                _classical_cache_dir(), auto_build=True, verify_sha256=True
            )
            _CLASSICAL_AOT_HOLDER[0] = lib
    return lib


def _get_classical_native_kernel(kind: str, **kwargs: Any) -> Any:
    """Lazily fetch a compiled Loopty Native-C kernel from ``_classical_kernels``."""
    from volumential.fmm._classical_kernels import native_c_classical_kernel

    return native_c_classical_kernel(kind, "<f8", **kwargs)


def _f64(arr: np.ndarray | None) -> np.ndarray:
    """Return a C-contiguous ``float64`` array (or 1-element dummy when ``None``)."""
    if arr is None or arr.size == 0:
        return _EMPTY_F64
    return np.ascontiguousarray(arr, dtype=np.float64)


def _i32(arr: np.ndarray | None) -> np.ndarray:
    """Return a C-contiguous ``int32`` array (or 1-element dummy when ``None``)."""
    if arr is None or arr.size == 0:
        return _EMPTY_I32
    return np.ascontiguousarray(arr, dtype=np.int32)


def _u8(arr: np.ndarray | None) -> np.ndarray:
    """Return a C-contiguous ``uint8`` array (or 1-element dummy when ``None``)."""
    if arr is None or arr.size == 0:
        return _EMPTY_U8
    return np.ascontiguousarray(arr, dtype=np.uint8)


def _pad_targets_w4(coords: np.ndarray, dim: int) -> tuple[list[np.ndarray], int]:
    """Pad target coordinate arrays of shape ``(dim, n_tgt)`` to ``(n_tt, 4)``."""
    n_tgt = int(coords.shape[1])
    n_tt = (n_tgt + _P2P_W - 1) // _P2P_W
    pad_n = n_tt * _P2P_W
    out: list[np.ndarray] = []
    for ax in range(dim):
        buf = np.zeros(pad_n, dtype=np.float64)
        if n_tgt > 0:
            buf[:n_tgt] = coords[ax]
            if pad_n > n_tgt:
                buf[n_tgt:] = coords[ax, n_tgt - 1]
        out.append(buf.reshape(n_tt, _P2P_W))
    return out, n_tt


@dataclass(frozen=True)
class _List1TilePlan:
    """Cached ``W = 4`` SIMD tile plan for ragged Loopty List-1 P2P kernels."""

    n_tt: int
    n_st: int
    tx: np.ndarray
    ty: np.ndarray
    tz: np.ndarray | None
    sx: np.ndarray
    sy: np.ndarray
    sz: np.ndarray | None
    tgt_lane_of_pt: np.ndarray
    src_lane_of_pt: np.ndarray
    nbr_tiles_rows: Any
    has_pairs: bool
    is_all_to_all: bool = False
    bound_cache: dict[Any, Any] = field(default_factory=dict)


def _get_list1_tile_plan(tree: AdaptiveTree) -> _List1TilePlan:
    """Build (and cache on *tree*) a ``W = 4`` List-1 SIMD tile plan."""
    cached = getattr(tree, "_classical_l1_tile_plan", None)
    if cached is not None:
        return cached

    from loopty import Rows

    dim = int(tree.dim)
    n_boxes = int(tree.n_boxes)
    n_src = int(tree.n_src)
    n_tgt = int(tree.n_tgt)

    # 1. Assign source tiles per leaf box
    src_box_t0 = np.zeros(n_boxes, dtype=np.int32)
    src_box_t1 = np.zeros(n_boxes, dtype=np.int32)
    src_lane_of_pt = np.zeros(n_src, dtype=np.intp)
    st_cursor = 0
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        cnt = s1 - s0
        if cnt <= 0:
            continue
        nt = (cnt + _P2P_W - 1) // _P2P_W
        src_box_t0[bi] = st_cursor
        src_box_t1[bi] = st_cursor + nt
        src_lane_of_pt[s0:s1] = np.arange(cnt, dtype=np.intp) + st_cursor * _P2P_W
        st_cursor += nt
    n_st = st_cursor

    sx_flat = np.zeros(max(1, n_st) * _P2P_W, dtype=np.float64)
    sy_flat = np.zeros(max(1, n_st) * _P2P_W, dtype=np.float64)
    sz_flat = np.zeros(max(1, n_st) * _P2P_W, dtype=np.float64) if dim == 3 else None
    if n_src > 0 and n_st > 0:
        sx_flat[src_lane_of_pt] = tree.src_soa[0]
        sy_flat[src_lane_of_pt] = tree.src_soa[1]
        if sz_flat is not None:
            sz_flat[src_lane_of_pt] = tree.src_soa[2]

    # 2. Assign target tiles per leaf box and build ragged tile neighbor CSR
    tgt_lane_of_pt = np.zeros(n_tgt, dtype=np.intp)
    tt_cursor = 0
    nbr_chunks: list[np.ndarray] = []
    nbr_lens: list[int] = []
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        cnt = t1 - t0
        if cnt <= 0:
            continue
        nt = (cnt + _P2P_W - 1) // _P2P_W
        tgt_lane_of_pt[t0:t1] = np.arange(cnt, dtype=np.intp) + tt_cursor * _P2P_W
        tt_cursor += nt
        ls, le = int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
        box_st_list: list[np.ndarray] = []
        for ki in range(ls, le):
            sb = int(tree.list1_boxes[ki])
            st0, st1 = int(src_box_t0[sb]), int(src_box_t1[sb])
            if st1 > st0:
                box_st_list.append(np.arange(st0, st1, dtype=np.int32))
        row_arr = (
            np.concatenate(box_st_list)
            if box_st_list
            else np.empty(0, dtype=np.int32)
        )
        for _ in range(nt):
            nbr_chunks.append(row_arr)
            nbr_lens.append(int(row_arr.size))
    n_tt = tt_cursor

    tx_flat = np.zeros(max(1, n_tt) * _P2P_W, dtype=np.float64)
    ty_flat = np.zeros(max(1, n_tt) * _P2P_W, dtype=np.float64)
    tz_flat = np.zeros(max(1, n_tt) * _P2P_W, dtype=np.float64) if dim == 3 else None
    if n_tgt > 0 and n_tt > 0:
        tx_flat[tgt_lane_of_pt] = tree.tgt_soa[0]
        ty_flat[tgt_lane_of_pt] = tree.tgt_soa[1]
        if tz_flat is not None:
            tz_flat[tgt_lane_of_pt] = tree.tgt_soa[2]

    nbr_offsets = np.zeros(n_tt + 1, dtype=np.int64)
    if nbr_lens:
        np.cumsum(nbr_lens, out=nbr_offsets[1:])
    nbr_tiles = (
        np.concatenate(nbr_chunks) if nbr_chunks else np.empty(0, dtype=np.int32)
    )
    nbr_tiles = np.ascontiguousarray(nbr_tiles, dtype=np.int32)
    nbr_tiles.setflags(write=False)
    nbr_offsets.setflags(write=False)
    has_pairs = bool(n_tt > 0 and n_st > 0 and nbr_tiles.size > 0)
    nbr_rows = Rows(nbr_tiles, offsets=nbr_offsets) if has_pairs else None
    is_all_to_all = False
    if (
        has_pairs
        and n_src > 0
        and n_tgt > 0
        and tree.list2_boxes.size == 0
        and tree.list3_boxes.size == 0
        and tree.list4_boxes.size == 0
    ):
        l1_pt_pairs = 0
        for b_val in tree.leaf_boxes:
            bi = int(b_val)
            t_cnt = int(tree.tgt_end[bi]) - int(tree.tgt_start[bi])
            if t_cnt <= 0:
                continue
            for ki in range(
                int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
            ):
                sb = int(tree.list1_boxes[ki])
                l1_pt_pairs += t_cnt * (
                    int(tree.src_end[sb]) - int(tree.src_start[sb])
                )
        is_all_to_all = l1_pt_pairs == n_src * n_tgt

    plan = _List1TilePlan(
        n_tt=n_tt,
        n_st=n_st,
        tx=tx_flat[: n_tt * _P2P_W].reshape(n_tt, _P2P_W)
        if n_tt > 0
        else np.zeros((0, _P2P_W), dtype=np.float64),
        ty=ty_flat[: n_tt * _P2P_W].reshape(n_tt, _P2P_W)
        if n_tt > 0
        else np.zeros((0, _P2P_W), dtype=np.float64),
        tz=(
            tz_flat[: n_tt * _P2P_W].reshape(n_tt, _P2P_W)
            if (tz_flat is not None and n_tt > 0)
            else (np.zeros((0, _P2P_W), dtype=np.float64) if dim == 3 else None)
        ),
        sx=sx_flat[: n_st * _P2P_W].reshape(n_st, _P2P_W)
        if n_st > 0
        else np.zeros((0, _P2P_W), dtype=np.float64),
        sy=sy_flat[: n_st * _P2P_W].reshape(n_st, _P2P_W)
        if n_st > 0
        else np.zeros((0, _P2P_W), dtype=np.float64),
        sz=(
            sz_flat[: n_st * _P2P_W].reshape(n_st, _P2P_W)
            if (sz_flat is not None and n_st > 0)
            else (np.zeros((0, _P2P_W), dtype=np.float64) if dim == 3 else None)
        ),
        tgt_lane_of_pt=tgt_lane_of_pt,
        src_lane_of_pt=src_lane_of_pt,
        nbr_tiles_rows=nbr_rows,
        has_pairs=has_pairs,
        is_all_to_all=is_all_to_all,
    )
    with contextlib.suppress(AttributeError, TypeError):
        tree._classical_l1_tile_plan = plan  # type: ignore[attr-defined]
    return plan


def _pack_src_tiles(
    plan: _List1TilePlan, nd: int, n_comp: int, arrays: list[tuple[int, np.ndarray]]
) -> np.ndarray:
    """Pack ``(nd, n_src)`` density slices into zero-padded ``(nd, n_comp, n_st, 4)``."""
    buf = np.zeros((nd, n_comp, plan.n_st * _P2P_W), dtype=np.float64)
    lane = plan.src_lane_of_pt
    for slot, arr in arrays:
        buf[:, slot, lane] = arr
    return buf.reshape(nd, n_comp, plan.n_st, _P2P_W)


def _pack_src_tiles_into(
    plan: _List1TilePlan,
    buf_4d: np.ndarray,
    arrays: list[tuple[int, np.ndarray]],
) -> None:
    """Pack ``(nd, n_src)`` density slices in-place into pre-bound ``buf_4d``."""
    buf_4d.fill(0.0)
    flat = buf_4d.reshape(buf_4d.shape[0], buf_4d.shape[1], plan.n_st * _P2P_W)
    lane = plan.src_lane_of_pt
    for slot, arr in arrays:
        flat[:, slot, lane] = arr


@dataclass(frozen=True)
class _Stream2DList1Plan:
    """Cached load-balanced unpadded streaming List-1 plan for 2D Loopty kernels."""

    n_chunks: int
    n_tgt_active: int
    n_nbr_total: int
    tgt_idx: np.ndarray
    tgt_offs: np.ndarray
    nbr_src_idx: np.ndarray
    nbr_offs: np.ndarray
    tx_rows: Any
    ty_rows: Any
    sx_nbr_rows: Any
    sy_nbr_rows: Any
    has_pairs: bool
    bound_cache: dict[Any, Any] = field(default_factory=dict)


def _get_stream2d_list1_plan(
    tree: AdaptiveTree, *, chunk_size: int = 16
) -> _Stream2DList1Plan:
    """Build (and cache on *tree*) an unpadded streaming List-1 plan for 2D."""
    cached = getattr(tree, "_classical_stream2d_l1_plan", None)
    if cached is not None:
        return cached

    from loopty import Rows

    tgt_idx_chunks: list[np.ndarray] = []
    tgt_lens: list[int] = []
    nbr_idx_chunks: list[np.ndarray] = []
    nbr_lens: list[int] = []
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1 <= t0:
            continue
        ls, le = int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
        if le <= ls:
            continue
        src_parts: list[np.ndarray] = []
        for ki in range(ls, le):
            sb = int(tree.list1_boxes[ki])
            s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
            if s1 > s0:
                src_parts.append(np.arange(s0, s1, dtype=np.intp))
        if not src_parts:
            continue
        leaf_nbrs = (
            src_parts[0] if len(src_parts) == 1 else np.concatenate(src_parts)
        )
        for c0 in range(t0, t1, chunk_size):
            c1 = min(c0 + chunk_size, t1)
            tgt_idx_chunks.append(np.arange(c0, c1, dtype=np.intp))
            tgt_lens.append(c1 - c0)
            nbr_idx_chunks.append(leaf_nbrs)
            nbr_lens.append(int(leaf_nbrs.size))

    n_chunks = len(tgt_lens)
    has_pairs = n_chunks > 0
    tgt_offs = np.zeros(n_chunks + 1, dtype=np.int64)
    nbr_offs = np.zeros(n_chunks + 1, dtype=np.int64)
    if has_pairs:
        np.cumsum(tgt_lens, out=tgt_offs[1:])
        np.cumsum(nbr_lens, out=nbr_offs[1:])
        tgt_idx = np.ascontiguousarray(np.concatenate(tgt_idx_chunks), dtype=np.intp)
        nbr_src_idx = np.ascontiguousarray(
            np.concatenate(nbr_idx_chunks), dtype=np.intp
        )
        tx_cat = np.ascontiguousarray(tree.tgt_soa[0][tgt_idx], dtype=np.float64)
        ty_cat = np.ascontiguousarray(tree.tgt_soa[1][tgt_idx], dtype=np.float64)
        sx_cat = np.ascontiguousarray(tree.src_soa[0][nbr_src_idx], dtype=np.float64)
        sy_cat = np.ascontiguousarray(tree.src_soa[1][nbr_src_idx], dtype=np.float64)
        tgt_offs.setflags(write=False)
        nbr_offs.setflags(write=False)
        tx_rows = Rows(tx_cat, offsets=tgt_offs)
        ty_rows = Rows(ty_cat, offsets=tgt_offs)
        sx_nbr_rows = Rows(sx_cat, offsets=nbr_offs)
        sy_nbr_rows = Rows(sy_cat, offsets=nbr_offs)
    else:
        tgt_idx = np.empty(0, dtype=np.intp)
        nbr_src_idx = np.empty(0, dtype=np.intp)
        tx_rows = ty_rows = sx_nbr_rows = sy_nbr_rows = None

    plan = _Stream2DList1Plan(
        n_chunks=n_chunks,
        n_tgt_active=int(tgt_idx.size),
        n_nbr_total=int(nbr_src_idx.size),
        tgt_idx=tgt_idx,
        tgt_offs=tgt_offs,
        nbr_src_idx=nbr_src_idx,
        nbr_offs=nbr_offs,
        tx_rows=tx_rows,
        ty_rows=ty_rows,
        sx_nbr_rows=sx_nbr_rows,
        sy_nbr_rows=sy_nbr_rows,
        has_pairs=has_pairs,
    )
    with contextlib.suppress(AttributeError, TypeError):
        tree._classical_stream2d_l1_plan = plan  # type: ignore[attr-defined]
    return plan


@lru_cache(maxsize=64)
def _helm3d_wh_tables(order: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached ``(sgn_tbl, wh_m2m, wh_l2l, par_mask)`` for 3D Helmholtz M2M/L2L."""
    pars = _schmidt_mode_parities(order)
    n_sh = int(pars.size)
    sgn_tbl = np.ones((8, n_sh), dtype=np.float64)
    for q in range(8):
        neg = q ^ 7
        bits = pars & neg
        par = (bits & 1) ^ ((bits >> 1) & 1) ^ ((bits >> 2) & 1)
        sgn_tbl[q] = np.where(par != 0, -1.0, 1.0)
    wh_m2m = np.ones((8, 8), dtype=np.float64)
    for p_o in range(8):
        for q_o in range(8):
            bits = p_o & (q_o ^ 7)
            par = (bits & 1) ^ ((bits >> 1) & 1) ^ ((bits >> 2) & 1)
            wh_m2m[p_o, q_o] = -1.0 if par else 1.0
    wh_l2l = np.ascontiguousarray(wh_m2m.T, dtype=np.float64)
    par_mask = np.zeros((8, n_sh), dtype=np.float64)
    for p_o in range(8):
        par_mask[p_o, pars == p_o] = 1.0
    return sgn_tbl, wh_m2m, wh_l2l, par_mask


@lru_cache(maxsize=64)
def _binom_table_2d(
    order: int,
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
    """Return cached Pascal/index tables for 2D Laplace & Cauchy Loopty far-field."""
    p = int(order)
    bn = 2 * p + 2
    binom = np.zeros((bn, bn), dtype=np.float64)
    for n in range(bn):
        binom[n, 0] = 1.0
        for k in range(1, n + 1):
            binom[n, k] = binom[n - 1, k - 1] + binom[n - 1, k]
    binom_p = np.ascontiguousarray(binom[: p + 1, : p + 1], dtype=np.float64)
    binom_m2l = np.zeros((p + 1, p + 1), dtype=np.float64)
    for m in range(1, p + 1):
        for ell in range(1, p + 1):
            binom_m2l[m, ell] = binom[m + ell - 1, ell]
    inv_k = np.zeros(p + 1, dtype=np.float64)
    inv_k[1:] = 1.0 / np.arange(1, p + 1, dtype=np.float64)
    alt_sgn = np.where((np.arange(p + 1) & 1) == 1, -1.0, 1.0).astype(np.float64)
    rpow = (0.5 ** np.arange(p + 1, dtype=np.float64)).astype(np.float64)
    k_val = np.arange(p + 1, dtype=np.float64)
    k2_val = np.maximum(0.0, k_val * (k_val - 1.0))
    km1_val = np.maximum(0.0, k_val - 1.0)
    return binom_p, binom_m2l, inv_k, alt_sgn, rpow, k_val, k2_val, km1_val


@dataclass(frozen=True)
class _Lap2DTreePlan:
    """Cached 2D tree CSR & geometry tables for Loopty 2D Laplace/Cauchy far-field."""

    r_lvl: tuple[float, ...]
    cx: np.ndarray
    cy: np.ndarray
    rb: np.ndarray
    # Active leaf sources for P2M
    src_leaves: np.ndarray
    leaf_cx: np.ndarray
    leaf_cy: np.ndarray
    leaf_inv_r: np.ndarray
    leaf_sx_rows: Any
    leaf_sy_rows: Any
    leaf_idx_rows: Any
    # List-2 CSR for M2L
    list2_rows: Any
    has_list2: bool
    # Level parent-child edge tables for M2M & L2L
    m2m_levels: tuple[tuple[int, np.ndarray, np.ndarray, np.ndarray], ...]
    l2l_levels: tuple[tuple[int, np.ndarray, np.ndarray, np.ndarray], ...]
    # Target-indexed L2P tables
    tgt_box: np.ndarray
    tgt_wr: np.ndarray
    tgt_wi: np.ndarray
    tgt_inv_rb: np.ndarray
    bound_cache: dict[Any, Any] = field(default_factory=dict)


def _get_lap2d_tree_plan(tree: AdaptiveTree) -> _Lap2DTreePlan:
    """Build (and cache on *tree*) 2D Laplace/Cauchy Loopty far-field tables."""
    cached = getattr(tree, "_classical_lap2d_plan", None)
    if cached is not None:
        return cached

    from loopty import Rows

    r_lvl = tuple(
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    )
    r_lvl_arr = np.asarray(r_lvl, dtype=np.float64)
    cx = np.ascontiguousarray(tree.centers[:, 0], dtype=np.float64)
    cy = np.ascontiguousarray(tree.centers[:, 1], dtype=np.float64)
    rb = np.ascontiguousarray(r_lvl_arr[tree.level], dtype=np.float64)

    # Active source leaves for P2M
    src_leaves_list: list[int] = []
    sx_chunks: list[np.ndarray] = []
    sy_chunks: list[np.ndarray] = []
    idx_chunks: list[np.ndarray] = []
    lens: list[int] = []
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        src_leaves_list.append(bi)
        sx_chunks.append(sx[s0:s1])
        sy_chunks.append(sy[s0:s1])
        idx_chunks.append(np.arange(s0, s1, dtype=np.int32))
        lens.append(s1 - s0)
    src_leaves = np.asarray(src_leaves_list, dtype=np.intp)
    offs = np.zeros(len(lens) + 1, dtype=np.int64)
    if lens:
        np.cumsum(lens, out=offs[1:])
    offs.setflags(write=False)
    if src_leaves.size > 0:
        sx_cat = np.ascontiguousarray(np.concatenate(sx_chunks), dtype=np.float64)
        sy_cat = np.ascontiguousarray(np.concatenate(sy_chunks), dtype=np.float64)
        idx_cat = np.ascontiguousarray(np.concatenate(idx_chunks), dtype=np.int32)
        idx_cat.setflags(write=False)
        leaf_sx_rows = Rows(sx_cat, offsets=offs)
        leaf_sy_rows = Rows(sy_cat, offsets=offs)
        leaf_idx_rows = Rows(idx_cat, offsets=offs)
        leaf_cx = np.ascontiguousarray(cx[src_leaves], dtype=np.float64)
        leaf_cy = np.ascontiguousarray(cy[src_leaves], dtype=np.float64)
        leaf_inv_r = np.ascontiguousarray(1.0 / rb[src_leaves], dtype=np.float64)
    else:
        leaf_sx_rows = leaf_sy_rows = leaf_idx_rows = None
        leaf_cx = leaf_cy = leaf_inv_r = np.empty(0, dtype=np.float64)

    # List-2 CSR for M2L
    has_list2 = bool(tree.list2_boxes.size > 0)
    if has_list2:
        l2_b = np.ascontiguousarray(tree.list2_boxes, dtype=np.int32)
        l2_o = np.ascontiguousarray(tree.list2_offsets, dtype=np.int64)
        l2_b.setflags(write=False)
        l2_o.setflags(write=False)
        list2_rows = Rows(l2_b, offsets=l2_o)
    else:
        list2_rows = None

    # Per-level parent-child edges for M2M & L2L
    m2m_levels: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for lv in range(tree.max_depth - 1, 1, -1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb_lv = 1.0 / r_lvl[lv]
        p_list: list[int] = []
        c_list: list[int] = []
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for ch in range(4):
                ci = int(tree.children[bi, ch])
                if ci >= 0 and tree.src_end[ci] > tree.src_start[ci]:
                    p_list.append(bi)
                    c_list.append(ci)
        if p_list:
            pa = np.asarray(p_list, dtype=np.intp)
            ca = np.asarray(c_list, dtype=np.intp)
            z0 = ((cx[ca] - cx[pa]) + 1j * (cy[ca] - cy[pa])) * inv_rb_lv
            m2m_levels.append((lv, pa, ca, z0))

    l2l_levels: list[tuple[int, np.ndarray, np.ndarray, np.ndarray]] = []
    for lv in range(2, tree.max_depth):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb_lv = 1.0 / r_lvl[lv]
        p_list = []
        c_list = []
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for ch in range(4):
                ci = int(tree.children[bi, ch])
                if ci >= 0 and tree.tgt_end[ci] > tree.tgt_start[ci]:
                    p_list.append(bi)
                    c_list.append(ci)
        if p_list:
            pa = np.asarray(p_list, dtype=np.intp)
            ca = np.asarray(c_list, dtype=np.intp)
            e0 = ((cx[ca] - cx[pa]) + 1j * (cy[ca] - cy[pa])) * inv_rb_lv
            l2l_levels.append((lv, pa, ca, e0))

    # Target-indexed L2P tables
    n_tgt = int(tree.n_tgt)
    tgt_box = np.zeros(n_tgt, dtype=np.int32)
    tgt_wr = np.zeros(n_tgt, dtype=np.float64)
    tgt_wi = np.zeros(n_tgt, dtype=np.float64)
    tgt_inv_rb = np.zeros(n_tgt, dtype=np.float64)
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    for b_val in tree.leaf_boxes:
        bi = int(b_val)
        t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1 <= t0:
            continue
        ir = 1.0 / rb[bi]
        tgt_box[t0:t1] = bi
        tgt_inv_rb[t0:t1] = ir
        tgt_wr[t0:t1] = (tx[t0:t1] - cx[bi]) * ir
        tgt_wi[t0:t1] = (ty[t0:t1] - cy[bi]) * ir
    tgt_box.setflags(write=False)

    plan = _Lap2DTreePlan(
        r_lvl=r_lvl,
        cx=cx,
        cy=cy,
        rb=rb,
        src_leaves=src_leaves,
        leaf_cx=leaf_cx,
        leaf_cy=leaf_cy,
        leaf_inv_r=leaf_inv_r,
        leaf_sx_rows=leaf_sx_rows,
        leaf_sy_rows=leaf_sy_rows,
        leaf_idx_rows=leaf_idx_rows,
        list2_rows=list2_rows,
        has_list2=has_list2,
        m2m_levels=tuple(m2m_levels),
        l2l_levels=tuple(l2l_levels),
        tgt_box=tgt_box,
        tgt_wr=tgt_wr,
        tgt_wi=tgt_wi,
        tgt_inv_rb=tgt_inv_rb,
    )
    with contextlib.suppress(AttributeError, TypeError):
        tree._classical_lap2d_plan = plan  # type: ignore[attr-defined]
    return plan


def _group_m2m_parent_slots(pa: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """Partition child-to-parent indices into disjoint slots (no ``np.add.at``)."""
    slots_pa: list[list[int]] = []
    slots_idx: list[list[int]] = []
    seen_counts: dict[int, int] = {}
    for idx, p_raw in enumerate(pa.tolist()):
        p_id = int(p_raw)
        slot = seen_counts.get(p_id, 0)
        seen_counts[p_id] = slot + 1
        if slot == len(slots_pa):
            slots_pa.append([])
            slots_idx.append([])
        slots_pa[slot].append(p_id)
        slots_idx[slot].append(idx)
    return [
        (np.asarray(p_l, dtype=np.intp), np.asarray(i_l, dtype=np.intp))
        for p_l, i_l in zip(slots_pa, slots_idx, strict=True)
    ]


def _get_lap2d_far_workspace(
    tree: AdaptiveTree,
    plan: _Lap2DTreePlan,
    p: int,
    nd: int,
    scale: float,
    *,
    has_chg: bool = True,
    has_dip: bool = True,
) -> dict[str, Any]:
    """Return cached pre-bound 2D Laplace far-field Loopty kernel workspace."""
    key = ("lap2d", int(p), int(nd), float(scale), bool(has_chg), bool(has_dip))
    ws = plan.bound_cache.get(key)
    if ws is not None:
        return ws

    binom, binom_m2l, inv_k, alt_sgn, rpow, k_val, k2_val, _ = _binom_table_2d(p)
    mp_r = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    mp_i = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    loc_r = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    loc_i = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)

    src_den = np.zeros((nd, 3, tree.n_src), dtype=np.float64)
    mp_lr = np.zeros((plan.src_leaves.size, nd, p + 1), dtype=np.float64)
    mp_li = np.zeros((plan.src_leaves.size, nd, p + 1), dtype=np.float64)
    b_p2m = None
    if plan.src_leaves.size > 0:
        p2m_kern = _get_classical_native_kernel(
            "fmm2d_lap_p2m",
            has_chg=True,
            has_dip=bool(has_dip),
            parallel=plan.src_leaves.size >= 128,
        )
        b_p2m = p2m_kern.bind(
            cx=plan.leaf_cx,
            cy=plan.leaf_cy,
            inv_r=plan.leaf_inv_r,
            sx=plan.leaf_sx_rows,
            sy=plan.leaf_sy_rows,
            q_idx=plan.leaf_idx_rows,
            src_den=src_den,
            inv_k=inv_k,
            mp_r=mp_lr,
            mp_i=mp_li,
        )

    b_m2l = None
    if plan.has_list2:
        m2l_kern = _get_classical_native_kernel(
            "fmm2d_lap_m2l_ragged",
            is_cauchy=False,
            parallel=tree.n_boxes >= 32,
        )
        b_m2l = m2l_kern.bind(
            cx=plan.cx,
            cy=plan.cy,
            rb=plan.rb,
            list2_src=plan.list2_rows,
            mp_r=mp_r,
            mp_i=mp_i,
            inv_k=inv_k,
            alt_sgn=alt_sgn,
            binom_m2l=binom_m2l,
            loc_r=loc_r,
            loc_i=loc_i,
        )

    out_l2p = np.zeros((nd, 6, tree.n_tgt), dtype=np.float64)
    b_l2p = None
    if tree.n_tgt > 0:
        l2p_kern = _get_classical_native_kernel(
            "fmm2d_lap_l2p_indexed", parallel=tree.n_tgt >= 4096
        )
        b_l2p = l2p_kern.bind(
            wr=plan.tgt_wr,
            wi=plan.tgt_wi,
            inv_rb=plan.tgt_inv_rb,
            tgt_box=plan.tgt_box,
            loc_r=loc_r,
            loc_i=loc_i,
            k_val=k_val,
            k2_val=k2_val,
            scale=float(scale),
            out=out_l2p,
        )

    exps = np.arange(p + 1, dtype=np.int32)
    m2m_seq_kern = _get_classical_native_kernel(
        "fmm2d_lap_m2m", is_cauchy=False, parallel=False
    )
    l2l_seq_kern = _get_classical_native_kernel("fmm2d_lap_l2l", parallel=False)
    m2m_steps = []
    for _lv, pa, ca, z0 in plan.m2m_levels:
        zp = np.power(z0[:, None], exps[None, :])
        zp_r = np.ascontiguousarray(np.real(zp), dtype=np.float64)
        zp_i = np.ascontiguousarray(np.imag(zp), dtype=np.float64)
        in_r = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        in_i = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        out_r = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        out_i = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        b_m2m = (
            m2m_seq_kern.bind(
                in_r, in_i, zp_r, zp_i, rpow, inv_k, binom, out_r, out_i
            )
            if ca.size < 128
            else None
        )
        slots = _group_m2m_parent_slots(pa)
        m2m_steps.append((slots, ca, zp_r, zp_i, in_r, in_i, out_r, out_i, b_m2m))
    l2l_steps = []
    for _lv, pa, ca, e0 in plan.l2l_levels:
        ep = np.power(e0[:, None], exps[None, :])
        ep_r = np.ascontiguousarray(np.real(ep), dtype=np.float64)
        ep_i = np.ascontiguousarray(np.imag(ep), dtype=np.float64)
        in_r = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        in_i = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        out_r = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        out_i = np.empty((ca.size, nd, p + 1), dtype=np.float64)
        b_l2l = (
            l2l_seq_kern.bind(in_r, in_i, ep_r, ep_i, rpow, binom, out_r, out_i)
            if ca.size < 128
            else None
        )
        l2l_steps.append((pa, ca, ep_r, ep_i, in_r, in_i, out_r, out_i, b_l2l))

    ws = {
        "binom": binom,
        "inv_k": inv_k,
        "rpow": rpow,
        "mp_r": mp_r,
        "mp_i": mp_i,
        "loc_r": loc_r,
        "loc_i": loc_i,
        "src_den": src_den,
        "mp_lr": mp_lr,
        "mp_li": mp_li,
        "out_l2p": out_l2p,
        "b_p2m": b_p2m,
        "b_m2l": b_m2l,
        "b_l2p": b_l2p,
        "m2m_steps": m2m_steps,
        "l2l_steps": l2l_steps,
    }
    plan.bound_cache[key] = ws
    return ws


def _eval_lap2d_far_loopty(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    order: int,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> tuple[float, float, float, float, float, float, float]:
    """Run 2D Laplace far-field (P2M/M2M/M2L/L3/L4/L2L/L2P) via pre-bound Loopty kernels."""
    p = max(2, int(order))
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    plan = _get_lap2d_tree_plan(tree)
    aot_lib = _get_classical_aot_lib()
    ws = _get_lap2d_far_workspace(
        tree,
        plan,
        p,
        nd,
        float(scale),
        has_chg=(q_soa is not None),
        has_dip=(d_soa is not None),
    )
    mp_r = ws["mp_r"]
    mp_i = ws["mp_i"]
    loc_r = ws["loc_r"]
    loc_i = ws["loc_i"]
    binom = ws["binom"]
    inv_k = ws["inv_k"]
    rpow = ws["rpow"]
    mp_r.fill(0.0)
    mp_i.fill(0.0)
    loc_r.fill(0.0)
    loc_i.fill(0.0)

    # 1. P2M (pre-bound Loopty Native-C)
    t0 = time.perf_counter()
    if ws["b_p2m"] is not None:
        src_den = ws["src_den"]
        src_den.fill(0.0)
        if q_soa is not None:
            src_den[:, 0, :] = q_soa
        if d_soa is not None:
            src_den[:, 1, :] = d_soa[:, 0, :]
            src_den[:, 2, :] = d_soa[:, 1, :]
        ws["mp_lr"].fill(0.0)
        ws["mp_li"].fill(0.0)
        ws["b_p2m"]()
        mp_r[plan.src_leaves] = ws["mp_lr"]
        mp_i[plan.src_leaves] = ws["mp_li"]
    t1 = time.perf_counter()

    # 2. M2M (pre-bound sequential Loopty for small levels; LIR-AOT for large)
    for slots, ca, zp_r, zp_i, in_r, in_i, out_r, out_i, b_m2m in ws["m2m_steps"]:
        in_r[:] = mp_r[ca]
        in_i[:] = mp_i[ca]
        out_r.fill(0.0)
        out_i.fill(0.0)
        if b_m2m is not None:
            b_m2m()
        else:
            aot_lib.classical_fmm2d_lap_m2m_f64(
                in_r, in_i, zp_r, zp_i, rpow, inv_k, binom, out_r, out_i
            )
        for pa_s, idx_s in slots:
            mp_r[pa_s] += out_r[idx_s]
            mp_i[pa_s] += out_i[idx_s]
    t2 = time.perf_counter()

    # 3. M2L (pre-bound Loopty Native-C ragged, zero temporaries)
    if ws["b_m2l"] is not None:
        ws["b_m2l"]()
    t3 = time.perf_counter()

    # 4. List-3 M2P (only on adaptive non-uniform trees)
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)
    if tree.list3_boxes.size > 0:
        mp_c = mp_r + 1j * mp_i
        for b_val in tree.leaf_boxes:
            bi = int(b_val)
            ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
            t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
            if le <= ls or t1_b <= t0_b:
                continue
            zt = tx[t0_b:t1_b] + 1j * ty[t0_b:t1_b]
            for ki in range(ls, le):
                s = int(tree.list3_boxes[ki])
                rs = plan.r_lvl[int(tree.level[s])]
                inv_rs = 1.0 / rs
                zd = zt - (plan.cx[s] + 1j * plan.cy[s])
                w = rs / zd
                wp = np.power(w[:, None], np.arange(1, p + 1)[None, :])
                a0 = mp_c[s, :, 0]
                val = a0[:, None] * np.log(np.abs(zd))[None, :] + (mp_c[s, :, 1:] @ wp.T)
                pot[:, t0_b:t1_b] += scale * np.real(val)
                if grad is not None:
                    wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                    df = (mp_c[s, :, 1:] * ks[None, :]) @ wp_m1.T
                    fp = a0[:, None] / zd[None, :] - inv_rs * (w * w)[None, :] * df
                    grad[:, 0, t0_b:t1_b] += scale * np.real(fp)
                    grad[:, 1, t0_b:t1_b] += scale * (-np.imag(fp))
                if hess is not None:
                    wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                    d2f = (mp_c[s, :, 1:] * (ks * (ks + 1.0))[None, :]) @ wp_m1.T
                    fpp = (
                        -a0[:, None] / (zd * zd)[None, :]
                        + (inv_rs * inv_rs) * (w**3)[None, :] * d2f
                    )
                    fxx = scale * np.real(fpp)
                    fxy = scale * (-np.imag(fpp))
                    hess[:, 0, t0_b:t1_b] += fxx
                    hess[:, 1, t0_b:t1_b] += fxy
                    hess[:, 2, t0_b:t1_b] += -fxx
    t4 = time.perf_counter()

    # 5. List-4 P2L (only on adaptive non-uniform trees)
    if tree.list4_boxes.size > 0:
        sgn_l4 = np.where((np.arange(1, p + 1) & 1) == 1, 1.0, -1.0)
        for bi in range(tree.n_boxes):
            ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
            if le <= ls:
                continue
            rb_i = plan.r_lvl[int(tree.level[bi])]
            inv_rb_i = 1.0 / rb_i
            zb = plan.cx[bi] + 1j * plan.cy[bi]
            for ki in range(ls, le):
                s = int(tree.list4_boxes[ki])
                s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
                z0 = zb - (sx[s0:s1] + 1j * sy[s0:s1])
                u = rb_i / z0
                up = np.power(u[:, None], np.arange(1, p + 2)[None, :])
                if q_soa is not None:
                    qs = q_soa[:, s0:s1]
                    c0_add = qs @ np.log(np.abs(z0))
                    ck_add = (qs @ up[:, :p]) * (sgn_l4 / ks)[None, :]
                    loc_r[bi, :, 0] += c0_add
                    loc_r[bi, :, 1:] += np.real(ck_add)
                    loc_i[bi, :, 1:] += np.imag(ck_add)
                if d_soa is not None:
                    dc = (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]) * inv_rb_i
                    c0_d = dc @ u
                    ck_d = (dc @ up[:, 1 : p + 1]) * sgn_l4[None, :]
                    loc_r[bi, :, 0] -= np.real(c0_d)
                    loc_i[bi, :, 0] -= np.imag(c0_d)
                    loc_r[bi, :, 1:] += np.real(ck_d)
                    loc_i[bi, :, 1:] += np.imag(ck_d)
    t5 = time.perf_counter()

    # 6. L2L (pre-bound sequential Loopty for small levels; LIR-AOT for large)
    for pa, ca, ep_r, ep_i, in_r, in_i, out_r, out_i, b_l2l in ws["l2l_steps"]:
        in_r[:] = loc_r[pa]
        in_i[:] = loc_i[pa]
        out_r.fill(0.0)
        out_i.fill(0.0)
        if b_l2l is not None:
            b_l2l()
        else:
            aot_lib.classical_fmm2d_lap_l2l_f64(
                in_r, in_i, ep_r, ep_i, rpow, binom, out_r, out_i
            )
        loc_r[ca] += out_r
        loc_i[ca] += out_i
    t6 = time.perf_counter()

    # 7. L2P (pre-bound Loopty Native-C zero-copy indexed Horner)
    if ws["b_l2p"] is not None:
        out_l2p = ws["out_l2p"]
        out_l2p.fill(0.0)
        ws["b_l2p"]()
        pot += out_l2p[:, 0, :]
        if grad is not None:
            grad[:, 0, :] += out_l2p[:, 2, :]
            grad[:, 1, :] -= out_l2p[:, 3, :]
        if hess is not None:
            hess[:, 0, :] += out_l2p[:, 4, :]
            hess[:, 1, :] -= out_l2p[:, 5, :]
            hess[:, 2, :] -= out_l2p[:, 4, :]
    t7 = time.perf_counter()
    return (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6)


def _eval_cauchy2d_far_loopty(
    tree: AdaptiveTree,
    a_flat: np.ndarray,
    b_flat: np.ndarray,
    *,
    order: int,
    pg: int,
) -> tuple[
    np.ndarray,
    np.ndarray | None,
    np.ndarray | None,
    tuple[float, float, float, float, float, float, float],
]:
    """Run 2D holomorphic Cauchy far-field via Loopty kernels."""
    p = max(2, int(order))
    nd = int(a_flat.shape[0])
    plan = _get_lap2d_tree_plan(tree)
    aot_lib = _get_classical_aot_lib()
    binom, binom_m2l, inv_k, alt_sgn, rpow, k_val, k2_val, km1_val = _binom_table_2d(p)
    mp_r = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    mp_i = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    loc_r = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    loc_i = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.float64)
    f0 = np.zeros((nd, tree.n_tgt), dtype=np.complex128)
    f1 = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg >= 2 else None
    f2 = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg == 3 else None

    # 1. P2M
    t0 = time.perf_counter()
    if plan.src_leaves.size > 0:
        den_r = np.zeros((nd, 2, tree.n_src), dtype=np.float64)
        den_i = np.zeros((nd, 2, tree.n_src), dtype=np.float64)
        den_r[:, 0, :] = np.real(a_flat)
        den_i[:, 0, :] = np.imag(a_flat)
        den_r[:, 1, :] = np.real(b_flat)
        den_i[:, 1, :] = np.imag(b_flat)
        mp_lr = np.zeros((plan.src_leaves.size, nd, p + 1), dtype=np.float64)
        mp_li = np.zeros((plan.src_leaves.size, nd, p + 1), dtype=np.float64)
        p2m_kern = _get_classical_native_kernel("fmm2d_cauchy_p2m")
        p2m_kern(
            cx=plan.leaf_cx,
            cy=plan.leaf_cy,
            inv_r=plan.leaf_inv_r,
            sx=plan.leaf_sx_rows,
            sy=plan.leaf_sy_rows,
            q_idx=plan.leaf_idx_rows,
            den_r=den_r,
            den_i=den_i,
            km1_val=km1_val,
            mp_r=mp_lr,
            mp_i=mp_li,
        )
        mp_r[plan.src_leaves] = mp_lr
        mp_i[plan.src_leaves] = mp_li
    t1 = time.perf_counter()

    # 2. M2M
    exps = np.arange(p + 1, dtype=np.int32)
    for _lv, pa, ca, z0 in plan.m2m_levels:
        zp = np.power(z0[:, None], exps[None, :])
        out_r = np.zeros((ca.size, nd, p + 1), dtype=np.float64)
        out_i = np.zeros((ca.size, nd, p + 1), dtype=np.float64)
        aot_lib.classical_fmm2d_cauchy_m2m_f64(
            np.ascontiguousarray(mp_r[ca]),
            np.ascontiguousarray(mp_i[ca]),
            np.ascontiguousarray(np.real(zp)),
            np.ascontiguousarray(np.imag(zp)),
            rpow,
            inv_k,
            binom,
            out_r,
            out_i,
        )
        np.add.at(mp_r, pa, out_r)
        np.add.at(mp_i, pa, out_i)
    t2 = time.perf_counter()

    # 3. M2L
    if plan.has_list2:
        m2l_kern = _get_classical_native_kernel(
            "fmm2d_lap_m2l_ragged", is_cauchy=True
        )
        m2l_kern(
            cx=plan.cx,
            cy=plan.cy,
            rb=plan.rb,
            list2_src=plan.list2_rows,
            mp_r=mp_r,
            mp_i=mp_i,
            inv_k=inv_k,
            alt_sgn=alt_sgn,
            binom_m2l=binom_m2l,
            loc_r=loc_r,
            loc_i=loc_i,
        )
    t3 = time.perf_counter()

    # 4. List-3 M2P
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)
    if tree.list3_boxes.size > 0:
        mp_c = mp_r + 1j * mp_i
        for b_val in tree.leaf_boxes:
            bi = int(b_val)
            ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
            t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
            if le <= ls or t1_b <= t0_b:
                continue
            zt = tx[t0_b:t1_b] + 1j * ty[t0_b:t1_b]
            for ki in range(ls, le):
                s = int(tree.list3_boxes[ki])
                rs = plan.r_lvl[int(tree.level[s])]
                inv_rs = 1.0 / rs
                zd = zt - (plan.cx[s] + 1j * plan.cy[s])
                w = rs / zd
                wp = np.power(w[:, None], np.arange(1, p + 1)[None, :])
                f0[:, t0_b:t1_b] += mp_c[s, :, 1:] @ wp.T
                if f1 is not None:
                    wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                    f1[:, t0_b:t1_b] -= (
                        inv_rs
                        * (w * w)[None, :]
                        * ((mp_c[s, :, 1:] * ks[None, :]) @ wp_m1.T)
                    )
                if f2 is not None:
                    wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                    f2[:, t0_b:t1_b] += (
                        (inv_rs * inv_rs)
                        * (w**3)[None, :]
                        * ((mp_c[s, :, 1:] * (ks * (ks + 1.0))[None, :]) @ wp_m1.T)
                    )
    t4 = time.perf_counter()

    # 5. List-4 P2L
    if tree.list4_boxes.size > 0:
        ls_arr = np.arange(0, p + 1, dtype=np.float64)
        sgn_l4 = np.where((np.arange(0, p + 1) & 1) == 0, 1.0, -1.0)
        for bi in range(tree.n_boxes):
            ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
            if le <= ls:
                continue
            rb_i = plan.r_lvl[int(tree.level[bi])]
            inv_rb_i = 1.0 / rb_i
            zb = plan.cx[bi] + 1j * plan.cy[bi]
            for ki in range(ls, le):
                s = int(tree.list4_boxes[ki])
                s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
                z0 = zb - (sx[s0:s1] + 1j * sy[s0:s1])
                u = rb_i / z0
                up = np.power(u[:, None], np.arange(1, p + 3)[None, :])
                add_c = ((a_flat[:, s0:s1] * inv_rb_i) @ up[:, : p + 1]) * sgn_l4[None, :]
                add_c += (
                    (b_flat[:, s0:s1] * (inv_rb_i * inv_rb_i)) @ up[:, 1 : p + 2]
                ) * (sgn_l4 * (ls_arr + 1.0))[None, :]
                loc_r[bi] += np.real(add_c)
                loc_i[bi] += np.imag(add_c)
    t5 = time.perf_counter()

    # 6. L2L
    for _lv, pa, ca, e0 in plan.l2l_levels:
        ep = np.power(e0[:, None], exps[None, :])
        out_r = np.zeros((ca.size, nd, p + 1), dtype=np.float64)
        out_i = np.zeros((ca.size, nd, p + 1), dtype=np.float64)
        aot_lib.classical_fmm2d_lap_l2l_f64(
            np.ascontiguousarray(loc_r[pa]),
            np.ascontiguousarray(loc_i[pa]),
            np.ascontiguousarray(np.real(ep)),
            np.ascontiguousarray(np.imag(ep)),
            rpow,
            binom,
            out_r,
            out_i,
        )
        loc_r[ca] += out_r
        loc_i[ca] += out_i
    t6 = time.perf_counter()

    # 7. L2P
    if tree.n_tgt > 0:
        out_l2p = np.zeros((nd, 6, tree.n_tgt), dtype=np.float64)
        l2p_kern = _get_classical_native_kernel("fmm2d_lap_l2p_indexed")
        l2p_kern(
            wr=plan.tgt_wr,
            wi=plan.tgt_wi,
            inv_rb=plan.tgt_inv_rb,
            tgt_box=plan.tgt_box,
            loc_r=loc_r,
            loc_i=loc_i,
            k_val=k_val,
            k2_val=k2_val,
            scale=1.0,
            out=out_l2p,
        )
        f0 += out_l2p[:, 0, :] + 1j * out_l2p[:, 1, :]
        if f1 is not None:
            f1 += out_l2p[:, 2, :] + 1j * out_l2p[:, 3, :]
        if f2 is not None:
            f2 += out_l2p[:, 4, :] + 1j * out_l2p[:, 5, :]
    t7 = time.perf_counter()
    return f0, f1, f2, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t5 - t4, t6 - t5, t7 - t6)


def _run_list1_3d_real_loopty(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    is_yukawa: bool,
    kappa: float,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> None:
    """Execute 3D Laplace/Yukawa List-1 P2P on our pre-bound ragged ``W = 4`` Loopty kernel."""
    del pg
    plan = _get_list1_tile_plan(tree)
    if not plan.has_pairs:
        return
    assert plan.tz is not None and plan.sz is not None
    nd = int(pot.shape[0])
    has_dip = d_soa is not None
    entries: list[tuple[int, np.ndarray]] = []
    if q_soa is not None:
        entries.append((0, q_soa))
    if d_soa is not None:
        entries.append((1, d_soa[:, 0, :]))
        entries.append((2, d_soa[:, 1, :]))
        entries.append((3, d_soa[:, 2, :]))
    bkey = (
        "list1_3d_real",
        nd,
        bool(is_yukawa),
        has_dip,
        float(kappa),
        float(scale),
    )
    cached = plan.bound_cache.get(bkey)
    if cached is None:
        src_den = np.zeros((nd, 4, plan.n_st, _P2P_W), dtype=np.float64)
        out_tile = np.zeros((nd, 10, plan.n_tt, _P2P_W), dtype=np.float64)
        kern = _get_classical_native_kernel(
            "list1_3d_real",
            is_yukawa=is_yukawa,
            has_chg=True,
            has_dip=has_dip,
            pg=3,
            parallel=plan.n_tt >= 32,
        )
        bound = kern.bind(
            tx=plan.tx,
            ty=plan.ty,
            tz=plan.tz,
            sx=plan.sx,
            sy=plan.sy,
            sz=plan.sz,
            src_den=src_den,
            nbr_tile=plan.nbr_tiles_rows,
            kappa=float(kappa),
            scale=float(scale),
            out=out_tile,
        )
        cached = (src_den, out_tile, bound)
        plan.bound_cache[bkey] = cached
    src_den, out_tile, bound = cached
    _pack_src_tiles_into(plan, src_den, entries)
    out_tile.fill(0.0)
    bound()
    flat = out_tile.reshape(nd, 10, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
    pot += flat[:, 0, :]
    if grad is not None:
        grad += flat[:, 1:4, :]
    if hess is not None:
        hess += flat[:, 4:10, :]


def _run_list1_2d_lap_loopty(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> None:
    """Execute 2D Laplace List-1 P2P on our pre-bound ragged ``W = 4`` Loopty kernel."""
    del pg
    plan = _get_list1_tile_plan(tree)
    if not plan.has_pairs:
        return
    nd = int(pot.shape[0])
    entries: list[tuple[int, np.ndarray]] = []
    if q_soa is not None:
        entries.append((0, q_soa))
    if d_soa is not None:
        entries.append((1, d_soa[:, 0, :]))
        entries.append((2, d_soa[:, 1, :]))
    bkey = ("list1_2d_laplace", nd, float(scale))
    cached = plan.bound_cache.get(bkey)
    if cached is None:
        src_den = np.zeros((nd, 3, plan.n_st, _P2P_W), dtype=np.float64)
        out_tile = np.zeros((nd, 6, plan.n_tt, _P2P_W), dtype=np.float64)
        kern = _get_classical_native_kernel(
            "list1_2d_laplace",
            has_chg=True,
            has_dip=True,
            pg=3,
            parallel=plan.n_tt >= 32,
        )
        bound = kern.bind(
            tx=plan.tx,
            ty=plan.ty,
            sx=plan.sx,
            sy=plan.sy,
            src_den=src_den,
            nbr_tile=plan.nbr_tiles_rows,
            scale=float(scale),
            out=out_tile,
        )
        cached = (src_den, out_tile, bound)
        plan.bound_cache[bkey] = cached
    src_den, out_tile, bound = cached
    _pack_src_tiles_into(plan, src_den, entries)
    out_tile.fill(0.0)
    bound()
    flat = out_tile.reshape(nd, 6, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
    pot += flat[:, 0, :]
    if grad is not None:
        grad += flat[:, 1:3, :]
    if hess is not None:
        hess += flat[:, 3:6, :]


def _run_list1_3d_helm_loopty(
    tree: AdaptiveTree,
    qr: np.ndarray | None,
    qi: np.ndarray | None,
    dr: np.ndarray | None,
    di: np.ndarray | None,
    *,
    kr: float,
    ki: float,
    scale: float,
    pg: int,
    pot_r: np.ndarray,
    pot_i: np.ndarray,
    grad_r: np.ndarray | None,
    grad_i: np.ndarray | None,
    hess_r: np.ndarray | None,
    hess_i: np.ndarray | None,
) -> None:
    """Execute 3D Helmholtz List-1 P2P on our pre-bound ragged ``W = 4`` Loopty kernel."""
    del pg
    plan = _get_list1_tile_plan(tree)
    if not plan.has_pairs:
        return
    assert plan.tz is not None and plan.sz is not None
    nd = int(pot_r.shape[0])
    has_dip = dr is not None
    er_list: list[tuple[int, np.ndarray]] = []
    ei_list: list[tuple[int, np.ndarray]] = []
    if qr is not None and qi is not None:
        er_list.append((0, qr))
        ei_list.append((0, qi))
    if dr is not None and di is not None:
        for ax in range(3):
            er_list.append((1 + ax, dr[:, ax, :]))
            ei_list.append((1 + ax, di[:, ax, :]))
    bkey = (
        "list1_3d_helm",
        nd,
        has_dip,
        float(kr),
        float(ki),
        float(scale),
    )
    cached = plan.bound_cache.get(bkey)
    if cached is None:
        den_r = np.zeros((nd, 4, plan.n_st, _P2P_W), dtype=np.float64)
        den_i = np.zeros((nd, 4, plan.n_st, _P2P_W), dtype=np.float64)
        out_r = np.zeros((nd, 10, plan.n_tt, _P2P_W), dtype=np.float64)
        out_i = np.zeros((nd, 10, plan.n_tt, _P2P_W), dtype=np.float64)
        kern = _get_classical_native_kernel(
            "list1_3d_helm",
            has_chg=True,
            has_dip=has_dip,
            pg=3,
            is_real_k=(float(ki) == 0.0),
            parallel=plan.n_tt >= 32,
        )
        bound = kern.bind(
            tx=plan.tx,
            ty=plan.ty,
            tz=plan.tz,
            sx=plan.sx,
            sy=plan.sy,
            sz=plan.sz,
            den_r=den_r,
            den_i=den_i,
            nbr_tile=plan.nbr_tiles_rows,
            kr=float(kr),
            ki=float(ki),
            scale=float(scale),
            out_r=out_r,
            out_i=out_i,
        )
        cached = (den_r, den_i, out_r, out_i, bound)
        plan.bound_cache[bkey] = cached
    den_r, den_i, out_r, out_i, bound = cached
    _pack_src_tiles_into(plan, den_r, er_list)
    _pack_src_tiles_into(plan, den_i, ei_list)
    out_r.fill(0.0)
    out_i.fill(0.0)
    bound()
    fr = out_r.reshape(nd, 10, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
    fi = out_i.reshape(nd, 10, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
    pot_r += fr[:, 0, :]
    pot_i += fi[:, 0, :]
    if grad_r is not None and grad_i is not None:
        grad_r += fr[:, 1:4, :]
        grad_i += fi[:, 1:4, :]
    if hess_r is not None and hess_i is not None:
        hess_r += fr[:, 4:10, :]
        hess_i += fi[:, 4:10, :]


def _run_adaptive_fmm3d_p2m_compat(
    order: int,
    nd: int,
    has_chg: int,
    has_dip: int,
    kappa: float,
    root_extent: float,
    tree: AdaptiveTree,
    sx: np.ndarray,
    sy: np.ndarray,
    sz: np.ndarray,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    a_nm: np.ndarray,
    b_nm: np.ndarray,
    sec_c: np.ndarray,
    sub_c: np.ndarray,
    ox: np.ndarray,
    cx_d: np.ndarray,
    vx: np.ndarray,
    oy: np.ndarray,
    cy_d: np.ndarray,
    vy: np.ndarray,
    oz: np.ndarray,
    cz_d: np.ndarray,
    vz: np.ndarray,
    mp: np.ndarray,
) -> None:
    """Delegate 3D real P2M to ``adaptive_native_fmm._run_adaptive_fmm3d_p2m``."""
    from volumential.fmm.adaptive_native_fmm import _run_adaptive_fmm3d_p2m

    _run_adaptive_fmm3d_p2m(
        order, nd, has_chg, has_dip, kappa, root_extent, tree,
        sx, sy, sz, q_soa, d_soa,
        a_nm, b_nm, sec_c, sub_c,
        ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz, mp,
    )


def _run_adaptive_fmm3d_m2m_compat(
    order: int,
    nd: int,
    is_laplace: int,
    b0: int,
    b1: int,
    tree: AdaptiveTree,
    pars: np.ndarray,
    t_m2m: np.ndarray,
    mp: np.ndarray,
) -> None:
    """Delegate 3D real M2M level to ``adaptive_native_fmm._run_adaptive_fmm3d_m2m_level``."""
    from volumential.fmm.adaptive_native_fmm import _run_adaptive_fmm3d_m2m_level

    _run_adaptive_fmm3d_m2m_level(
        order, nd, is_laplace, b0, b1, tree, pars, t_m2m, mp
    )


def _run_adaptive_fmm3d_l2l_compat(
    order: int,
    nd: int,
    is_laplace: int,
    b0: int,
    b1: int,
    tree: AdaptiveTree,
    pars: np.ndarray,
    t_m2m: np.ndarray,
    loc: np.ndarray,
) -> None:
    """Delegate 3D real L2L level to ``adaptive_native_fmm._run_adaptive_fmm3d_l2l_level``."""
    from volumential.fmm.adaptive_native_fmm import _run_adaptive_fmm3d_l2l_level

    _run_adaptive_fmm3d_l2l_level(
        order, nd, is_laplace, b0, b1, tree, pars, t_m2m, loc
    )


def _run_adaptive_fmm3d_m2l_compat(
    ax: int,
    order: int,
    nd: int,
    inv_h: float,
    ops: Any,
    act_s: np.ndarray,
    act_t: np.ndarray,
    ps: np.ndarray,
    psi: np.ndarray,
    pci: np.ndarray,
    ns_a: np.ndarray,
    nsi: np.ndarray,
    nci: np.ndarray,
    mp: np.ndarray,
    loc: np.ndarray,
) -> int:
    """Delegate 3D real M2L axis pair to ``adaptive_native_fmm._run_adaptive_fmm3d_m2l_axis_pair``."""
    from volumential.fmm.adaptive_native_fmm import (
        _run_adaptive_fmm3d_m2l_axis_pair,
    )

    return int(
        _run_adaptive_fmm3d_m2l_axis_pair(
            ax, order, nd, inv_h, ops,
            act_s, act_t, ps, psi, pci, ns_a, nsi, nci, mp, loc,
        )
    )


# ---------------------------------------------------------------------------
# 5. Pure-NumPy/SciPy Reference Evaluators (Full pg = 1, 2, 3 Fallback)
# ---------------------------------------------------------------------------


def _kernel_scale_classical(
    dim: int, kernel: AdaptiveKernelKind, normalization: KernelNormalization
) -> complex:
    """Return kernel prefactor for 2D/3D Laplace, Yukawa, and Helmholtz."""
    if dim == 3 and kernel == "helmholtz":
        return (_INV_4PI + 0.0j) if normalization == "green" else (1.0 + 0.0j)
    return _kernel_scale(dim, kernel, normalization)


def _apply_csr_np(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, arr: np.ndarray
) -> np.ndarray:
    """Apply CSR differentiation matrix ``D`` along the last axis of *arr*."""
    out = np.zeros_like(arr)
    for r in range(offs.shape[0] - 1):
        s, e = int(offs[r]), int(offs[r + 1])
        if e > s:
            out[..., r] = np.tensordot(
                arr[..., cols[s:e]], vals[s:e], axes=([-1], [0])
            )
    return out


def _apply_csr_t_np(
    offs: np.ndarray, cols: np.ndarray, vals: np.ndarray, arr: np.ndarray
) -> np.ndarray:
    """Apply transpose ``D^T`` of CSR differentiation matrix along last axis."""
    out = np.zeros_like(arr)
    for r in range(offs.shape[0] - 1):
        s, e = int(offs[r]), int(offs[r + 1])
        if e > s:
            for k in range(s, e):
                out[..., int(cols[k])] += float(vals[k]) * arr[..., r]
    return out


def _eval_lap2d_far_np(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    order: int,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 2D Laplace far-field engine (Lists 2/3/4, ``pg in {1, 2, 3}``)."""
    p = int(order)
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    mp = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.complex128)
    lc = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.complex128)
    bn = 2 * p + 2
    binom = np.zeros((bn, bn), dtype=np.float64)
    for n in range(bn):
        binom[n, 0] = 1.0
        for k in range(1, n + 1):
            binom[n, k] = binom[n - 1, k - 1] + binom[n - 1, k]
    r_lvl = [
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ]
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)

    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        inv_r = 1.0 / r_lvl[int(tree.level[bi])]
        w = (
            sx[s0:s1] - tree.centers[bi, 0] + 1j * (sy[s0:s1] - tree.centers[bi, 1])
        ) * inv_r
        wp = np.power(w[:, None], np.arange(p + 1)[None, :])
        if q_soa is not None:
            mp[bi, :, 0] += np.sum(q_soa[:, s0:s1], axis=1)
            mp[bi, :, 1:] += -(q_soa[:, s0:s1] @ wp[:, 1:]) / ks[None, :]
        if d_soa is not None:
            dc = (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]) * inv_r
            mp[bi, :, 1:] -= dc @ wp[:, :p]
    t1 = time.perf_counter()

    for lv in range(tree.max_depth - 1, 1, -1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb = 1.0 / r_lvl[lv]
        rpow = 0.5 ** np.arange(p + 1, dtype=np.float64)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.src_end[c] <= tree.src_start[c]:
                    continue
                z0 = (
                    (tree.centers[c, 0] - tree.centers[bi, 0])
                    + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])
                ) * inv_rb
                zp = z0 ** np.arange(p + 1)
                a0 = mp[c, :, 0]
                mp[bi, :, 0] += a0
                for k in range(1, p + 1):
                    acc = -(a0 / float(k)) * zp[k]
                    for m in range(1, k + 1):
                        acc += (
                            binom[k - 1, m - 1] * rpow[m] * zp[k - m] * mp[c, :, m]
                        )
                    mp[bi, :, k] += acc
    t2 = time.perf_counter()

    for bi in range(tree.n_boxes):
        ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
        if le <= ls:
            continue
        rb = r_lvl[int(tree.level[bi])]
        for ki in range(ls, le):
            s = int(tree.list2_boxes[ki])
            z0 = (tree.centers[bi, 0] - tree.centers[s, 0]) + 1j * (
                tree.centers[bi, 1] - tree.centers[s, 1]
            )
            u = rb / z0
            up = u ** np.arange(p + 1)
            amu = mp[s, :, 1:] * up[None, 1:]
            a0 = mp[s, :, 0]
            lc[bi, :, 0] += a0 * math.log(abs(z0)) + np.sum(amu, axis=1)
            for l_i in range(1, p + 1):
                c_row = binom[np.arange(1, p + 1) + l_i - 1, l_i]
                sgn = -1.0 if (l_i & 1) else 1.0
                s_val = a0 * (-sgn / float(l_i)) + sgn * (amu @ c_row)
                lc[bi, :, l_i] += s_val * up[l_i]
    t3 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        zt = tx[t0_b:t1_b] + 1j * ty[t0_b:t1_b]
        for ki in range(ls, le):
            s = int(tree.list3_boxes[ki])
            rs = r_lvl[int(tree.level[s])]
            inv_rs = 1.0 / rs
            zd = zt - (tree.centers[s, 0] + 1j * tree.centers[s, 1])
            w = rs / zd
            wp = np.power(w[:, None], np.arange(1, p + 1)[None, :])
            a0 = mp[s, :, 0]
            val = a0[:, None] * np.log(np.abs(zd))[None, :] + (mp[s, :, 1:] @ wp.T)
            pot[:, t0_b:t1_b] += scale * np.real(val)
            if grad is not None:
                wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                df = (mp[s, :, 1:] * ks[None, :]) @ wp_m1.T
                fp = a0[:, None] / zd[None, :] - inv_rs * (w * w)[None, :] * df
                grad[:, 0, t0_b:t1_b] += scale * np.real(fp)
                grad[:, 1, t0_b:t1_b] += scale * (-np.imag(fp))
            if hess is not None:
                wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                d2f = (mp[s, :, 1:] * (ks * (ks + 1.0))[None, :]) @ wp_m1.T
                fpp = (
                    -a0[:, None] / (zd * zd)[None, :]
                    + (inv_rs * inv_rs) * (w**3)[None, :] * d2f
                )
                fxx = scale * np.real(fpp)
                fxy = scale * (-np.imag(fpp))
                hess[:, 0, t0_b:t1_b] += fxx
                hess[:, 1, t0_b:t1_b] += fxy
                hess[:, 2, t0_b:t1_b] += -fxx
    t4 = time.perf_counter()

    for bi in range(tree.n_boxes):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        rb = r_lvl[int(tree.level[bi])]
        inv_rb = 1.0 / rb
        zb = tree.centers[bi, 0] + 1j * tree.centers[bi, 1]
        for ki in range(ls, le):
            s = int(tree.list4_boxes[ki])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            z0 = zb - (sx[s0:s1] + 1j * sy[s0:s1])
            u = rb / z0
            up = np.power(u[:, None], np.arange(1, p + 2)[None, :])
            sgn = np.where((np.arange(1, p + 1) & 1) == 1, 1.0, -1.0)
            if q_soa is not None:
                qs = q_soa[:, s0:s1]
                lc[bi, :, 0] += qs @ np.log(np.abs(z0))
                lc[bi, :, 1:] += (qs @ up[:, :p]) * (sgn / ks)[None, :]
            if d_soa is not None:
                dc = (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1]) * inv_rb
                lc[bi, :, 0] -= dc @ u
                lc[bi, :, 1:] += (dc @ up[:, 1 : p + 1]) * sgn[None, :]
    t5 = time.perf_counter()

    for lv in range(2, tree.max_depth):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb = 1.0 / r_lvl[lv]
        rpow = 0.5 ** np.arange(p + 1, dtype=np.float64)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.tgt_end[c] <= tree.tgt_start[c]:
                    continue
                e0 = (
                    (tree.centers[c, 0] - tree.centers[bi, 0])
                    + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])
                ) * inv_rb
                ep = e0 ** np.arange(p + 1)
                for l_i in range(p + 1):
                    ks_r = np.arange(l_i, p + 1)
                    lc[c, :, l_i] += rpow[l_i] * (
                        lc[bi, :, l_i:] @ (binom[ks_r, l_i] * ep[: p + 1 - l_i])
                    )
    t6 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        inv_rb = 1.0 / r_lvl[int(tree.level[bi])]
        w = (
            (tx[t0_b:t1_b] - tree.centers[bi, 0])
            + 1j * (ty[t0_b:t1_b] - tree.centers[bi, 1])
        ) * inv_rb
        wp = np.power(w[:, None], np.arange(p + 1)[None, :])
        pot[:, t0_b:t1_b] += scale * np.real(lc[bi] @ wp.T)
        if grad is not None:
            fp = inv_rb * ((lc[bi, :, 1:] * ks[None, :]) @ wp[:, :p].T)
            grad[:, 0, t0_b:t1_b] += scale * np.real(fp)
            grad[:, 1, t0_b:t1_b] += scale * (-np.imag(fp))
        if hess is not None and p >= 2:
            k2 = np.arange(2, p + 1, dtype=np.float64)
            fpp = (inv_rb * inv_rb) * (
                (lc[bi, :, 2:] * (k2 * (k2 - 1.0))[None, :]) @ wp[:, : p - 1].T
            )
            fxx = scale * np.real(fpp)
            fxy = scale * (-np.imag(fpp))
            hess[:, 0, t0_b:t1_b] += fxx
            hess[:, 1, t0_b:t1_b] += fxy
            hess[:, 2, t0_b:t1_b] += -fxx
    t7 = time.perf_counter()
    return {
        "p2m_s": t1 - t0,
        "m2m_s": t2 - t1,
        "m2l_s": t3 - t2,
        "list3_s": t4 - t3,
        "list4_s": t5 - t4,
        "l2l_s": t6 - t5,
        "l2p_s": t7 - t6,
    }


def _eval_cauchy2d_far_np(
    tree: AdaptiveTree,
    a_soa: np.ndarray | None,
    b_soa: np.ndarray | None,
    *,
    order: int,
    pg: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, float]]:
    """Pure-NumPy 2D holomorphic Cauchy far-field (Lists 2/3/4, ``pg=1..3``)."""
    p = int(order)
    nd = int(a_soa.shape[0]) if a_soa is not None else int(b_soa.shape[0])  # type: ignore[union-attr]
    f0 = np.zeros((nd, tree.n_tgt), dtype=np.complex128)
    f1 = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg >= 2 else None
    f2 = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg == 3 else None
    mp = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.complex128)
    lc = np.zeros((tree.n_boxes, nd, p + 1), dtype=np.complex128)
    bn = 2 * p + 2
    binom = np.zeros((bn, bn), dtype=np.float64)
    for n in range(bn):
        binom[n, 0] = 1.0
        for k in range(1, n + 1):
            binom[n, k] = binom[n - 1, k - 1] + binom[n - 1, k]
    r_lvl = [
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ]
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    ks = np.arange(1, p + 1, dtype=np.float64)

    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        inv_r = 1.0 / r_lvl[int(tree.level[bi])]
        w = (
            (sx[s0:s1] - tree.centers[bi, 0])
            + 1j * (sy[s0:s1] - tree.centers[bi, 1])
        ) * inv_r
        wp = np.power(w[:, None], np.arange(p)[None, :])
        if a_soa is not None:
            mp[bi, :, 1:] += (a_soa[:, s0:s1] * inv_r) @ wp
        if b_soa is not None and p >= 2:
            km1 = np.arange(1, p, dtype=np.float64)
            mp[bi, :, 2:] += (
                (b_soa[:, s0:s1] * (inv_r * inv_r)) @ wp[:, : p - 1]
            ) * km1[None, :]
    t1 = time.perf_counter()

    for lv in range(tree.max_depth - 1, 1, -1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb = 1.0 / r_lvl[lv]
        rpow = 0.5 ** np.arange(p + 1, dtype=np.float64)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.src_end[c] <= tree.src_start[c]:
                    continue
                z0 = (
                    (tree.centers[c, 0] - tree.centers[bi, 0])
                    + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])
                ) * inv_rb
                zp = z0 ** np.arange(p + 1)
                for k in range(1, p + 1):
                    acc = np.zeros(nd, dtype=np.complex128)
                    for m in range(1, k + 1):
                        acc += (
                            binom[k - 1, m - 1] * rpow[m] * zp[k - m] * mp[c, :, m]
                        )
                    mp[bi, :, k] += acc
    t2 = time.perf_counter()

    for bi in range(tree.n_boxes):
        ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
        if le <= ls:
            continue
        rb = r_lvl[int(tree.level[bi])]
        for ki in range(ls, le):
            s = int(tree.list2_boxes[ki])
            z0 = (tree.centers[bi, 0] - tree.centers[s, 0]) + 1j * (
                tree.centers[bi, 1] - tree.centers[s, 1]
            )
            u = rb / z0
            up = u ** np.arange(p + 1)
            amu = mp[s, :, 1:] * up[None, 1:]
            lc[bi, :, 0] += np.sum(amu, axis=1)
            for l_i in range(1, p + 1):
                c_row = binom[np.arange(1, p + 1) + l_i - 1, l_i]
                sgn = -1.0 if (l_i & 1) else 1.0
                lc[bi, :, l_i] += (sgn * (amu @ c_row)) * up[l_i]
    t3 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        zt = tx[t0_b:t1_b] + 1j * ty[t0_b:t1_b]
        for ki in range(ls, le):
            s = int(tree.list3_boxes[ki])
            rs = r_lvl[int(tree.level[s])]
            inv_rs = 1.0 / rs
            zd = zt - (tree.centers[s, 0] + 1j * tree.centers[s, 1])
            w = rs / zd
            wp = np.power(w[:, None], np.arange(1, p + 1)[None, :])
            f0[:, t0_b:t1_b] += mp[s, :, 1:] @ wp.T
            if f1 is not None:
                wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                f1[:, t0_b:t1_b] -= (
                    inv_rs
                    * (w * w)[None, :]
                    * ((mp[s, :, 1:] * ks[None, :]) @ wp_m1.T)
                )
            if f2 is not None:
                wp_m1 = np.power(w[:, None], np.arange(0, p)[None, :])
                f2[:, t0_b:t1_b] += (
                    (inv_rs * inv_rs)
                    * (w**3)[None, :]
                    * ((mp[s, :, 1:] * (ks * (ks + 1.0))[None, :]) @ wp_m1.T)
                )
    t4 = time.perf_counter()

    for bi in range(tree.n_boxes):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        rb = r_lvl[int(tree.level[bi])]
        inv_rb = 1.0 / rb
        zb = tree.centers[bi, 0] + 1j * tree.centers[bi, 1]
        for ki in range(ls, le):
            s = int(tree.list4_boxes[ki])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            z0 = zb - (sx[s0:s1] + 1j * sy[s0:s1])
            u = rb / z0
            up = np.power(u[:, None], np.arange(1, p + 3)[None, :])
            ls_arr = np.arange(0, p + 1, dtype=np.float64)
            sgn = np.where((np.arange(0, p + 1) & 1) == 0, 1.0, -1.0)
            if a_soa is not None:
                lc[bi] += ((a_soa[:, s0:s1] * inv_rb) @ up[:, : p + 1]) * sgn[
                    None, :
                ]
            if b_soa is not None:
                lc[bi] += (
                    (b_soa[:, s0:s1] * (inv_rb * inv_rb)) @ up[:, 1 : p + 2]
                ) * (sgn * (ls_arr + 1.0))[None, :]
    t5 = time.perf_counter()

    for lv in range(2, tree.max_depth):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        inv_rb = 1.0 / r_lvl[lv]
        rpow = 0.5 ** np.arange(p + 1, dtype=np.float64)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c < 0 or tree.tgt_end[c] <= tree.tgt_start[c]:
                    continue
                e0 = (
                    (tree.centers[c, 0] - tree.centers[bi, 0])
                    + 1j * (tree.centers[c, 1] - tree.centers[bi, 1])
                ) * inv_rb
                ep = e0 ** np.arange(p + 1)
                for l_i in range(p + 1):
                    ks_r = np.arange(l_i, p + 1)
                    lc[c, :, l_i] += rpow[l_i] * (
                        lc[bi, :, l_i:] @ (binom[ks_r, l_i] * ep[: p + 1 - l_i])
                    )
    t6 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        inv_rb = 1.0 / r_lvl[int(tree.level[bi])]
        w = (
            (tx[t0_b:t1_b] - tree.centers[bi, 0])
            + 1j * (ty[t0_b:t1_b] - tree.centers[bi, 1])
        ) * inv_rb
        wp = np.power(w[:, None], np.arange(p + 1)[None, :])
        f0[:, t0_b:t1_b] += lc[bi] @ wp.T
        if f1 is not None:
            f1[:, t0_b:t1_b] += inv_rb * (
                (lc[bi, :, 1:] * ks[None, :]) @ wp[:, :p].T
            )
        if f2 is not None and p >= 2:
            k2 = np.arange(2, p + 1, dtype=np.float64)
            f2[:, t0_b:t1_b] += (inv_rb * inv_rb) * (
                (lc[bi, :, 2:] * (k2 * (k2 - 1.0))[None, :]) @ wp[:, : p - 1].T
            )
    t7 = time.perf_counter()
    return (
        f0,
        f1,
        f2,
        {
            "p2m_s": t1 - t0,
            "m2m_s": t2 - t1,
            "m2l_s": t3 - t2,
            "list3_s": t4 - t3,
            "list4_s": t5 - t4,
            "l2l_s": t6 - t5,
            "l2p_s": t7 - t6,
        },
    )


def _eval_bessel2d_far_np(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    is_helm: bool,
    order: int,
    k_val: complex,
    scale: complex,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 2D Yukawa/Helmholtz Graf far-field (Lists 2/3/4, ``pg=1..3``)."""
    p = int(order)
    n_m = 2 * p + 1
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    mp = np.zeros((tree.n_boxes, nd, n_m), dtype=np.complex128)
    lc = np.zeros((tree.n_boxes, nd, n_m), dtype=np.complex128)
    r_lvl = [
        0.5 * tree.root_extent / float(1 << lv) for lv in range(tree.max_depth + 2)
    ]
    s_lvl = [
        min(max(abs(k_val) * r_lvl[lv], 1.0e-12), 1.0)
        for lv in range(tree.max_depth + 2)
    ]
    sx, sy = tree.src_soa[0], tree.src_soa[1]
    tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
    pad = 2 if pg == 3 else 1
    lap2 = (-0.5 * k_val * k_val) if is_helm else (0.5 * k_val * k_val)

    def _reg_basis(
        nmax: int, x: np.ndarray, y: np.ndarray, sb: float, conj_ang: bool
    ) -> np.ndarray:
        rho = np.hypot(x, y)
        phi = np.arctan2(y, x)
        ns = np.arange(-nmax, nmax + 1)
        ans = np.abs(ns)
        z = k_val * rho
        vals = np.empty((x.shape[0], nmax + 1), dtype=np.complex128)
        for n in range(nmax + 1):
            b_n = jv(n, z) if is_helm else iv(n, np.real(z))
            vals[:, n] = b_n / (sb**n)
        out = vals[:, ans] * np.exp(
            (-1j if conj_ang else 1j) * phi[:, None] * ns[None, :]
        )
        if is_helm:
            neg_odd = (ns < 0) & ((ans & 1) == 1)
            out[:, neg_odd] *= -1.0
        return out

    def _irr_basis(nmax: int, x: np.ndarray, y: np.ndarray, sb: float) -> np.ndarray:
        rho = np.hypot(x, y)
        phi = np.arctan2(y, x)
        ns = np.arange(-nmax, nmax + 1)
        ans = np.abs(ns)
        z = k_val * rho
        vals = np.empty((x.shape[0], nmax + 1), dtype=np.complex128)
        for n in range(nmax + 1):
            u_n = hankel1(n, z) if is_helm else kv(n, np.real(z))
            vals[:, n] = u_n * (sb**n)
        out = vals[:, ans] * np.exp(1j * phi[:, None] * ns[None, :])
        if is_helm:
            neg_odd = (ns < 0) & ((ans & 1) == 1)
            out[:, neg_odd] *= -1.0
        return out

    t0 = time.perf_counter()
    ns_p = np.arange(-p, p + 1)
    an_p = np.abs(ns_p)
    am1_p = np.abs(ns_p - 1)
    ap1_p = np.abs(ns_p + 1)
    sign_p = -1.0 if is_helm else 1.0
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        sb = s_lvl[int(tree.level[bi])]
        f_b = _reg_basis(
            p + 1,
            sx[s0:s1] - tree.centers[bi, 0],
            sy[s0:s1] - tree.centers[bi, 1],
            sb,
            True,
        )
        if q_soa is not None:
            mp[bi] += q_soa[:, s0:s1] @ f_b[:, 1 : 2 * p + 2]
        if d_soa is not None:
            dp = 0.5 * (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1])
            dm = 0.5 * (d_soa[:, 0, s0:s1] - 1j * d_soa[:, 1, s0:s1])
            km = k_val * np.where(am1_p < an_p, 1.0 / sb, sb)
            kp = k_val * np.where(ap1_p < an_p, 1.0 / sb, sb)
            mp[bi] += (dm @ f_b[:, 0 : 2 * p + 1]) * km[None, :] + (
                sign_p * (dp @ f_b[:, 2 : 2 * p + 3]) * kp[None, :]
            )
    t1 = time.perf_counter()

    for lv in range(tree.max_depth - 1, 1, -1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        rp, sp, sc_l = r_lvl[lv], s_lvl[lv], s_lvl[lv + 1]
        ratio = sc_l / sp
        rho = 0.5 * math.sqrt(2.0) * rp
        z = k_val * rho
        rr = np.array(
            [
                (jv(k, z) if is_helm else iv(k, z.real)) / (sp**k)
                for k in range(2 * p + 1)
            ],
            dtype=np.complex128,
        )
        t_ch = []
        dnm = ns_p[:, None] - ns_p[None, :]
        ad = np.abs(dnm)
        sg = np.where((dnm < 0) & ((ad & 1) == 1), -1.0, 1.0) if is_helm else 1.0
        scf = (
            (ratio ** an_p[None, :])
            * (sp ** (an_p[None, :] + ad - an_p[:, None]))
            * sg
        )
        for ch in range(4):
            phi = math.atan2(
                0.5 * rp if (ch & 2) else -0.5 * rp,
                0.5 * rp if (ch & 1) else -0.5 * rp,
            )
            t_ch.append(scf * rr[ad] * np.exp(-1j * dnm * phi))
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c >= 0 and tree.src_end[c] > tree.src_start[c]:
                    mp[bi] += mp[c] @ t_ch[ch].T
    t2 = time.perf_counter()

    for lv in range(2, tree.max_depth + 1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        h_lv, sl = 2.0 * r_lvl[lv], s_lvl[lv]
        dnl = ns_p[None, :] - ns_p[:, None]
        ad = np.abs(dnl)
        sg = np.where((dnl < 0) & ((ad & 1) == 1), -1.0, 1.0) if is_helm else 1.0
        lsgn = 1.0 if is_helm else np.where((an_p & 1) == 1, -1.0, 1.0)[:, None]
        cf = lsgn * sg * (sl ** (an_p[:, None] + an_p[None, :] - ad))
        m2l_tbl: dict[tuple[int, int], np.ndarray] = {}
        for bi in range(b0, b1):
            ls, le = int(tree.list2_offsets[bi]), int(tree.list2_offsets[bi + 1])
            if le <= ls:
                continue
            bix, biy = int(tree.coords_int[bi, 0]), int(tree.coords_int[bi, 1])
            for ki_i in range(ls, le):
                s = int(tree.list2_boxes[ki_i])
                key = (
                    bix - int(tree.coords_int[s, 0]),
                    biy - int(tree.coords_int[s, 1]),
                )
                mat = m2l_tbl.get(key)
                if mat is None:
                    rx, ry = key[0] * h_lv, key[1] * h_lv
                    z = k_val * math.hypot(rx, ry)
                    uu = np.array(
                        [
                            (hankel1(k, z) if is_helm else kv(k, z.real)) * (sl**k)
                            for k in range(2 * p + 1)
                        ],
                        dtype=np.complex128,
                    )
                    mat = cf * uu[ad] * np.exp(1j * dnl * math.atan2(ry, rx))
                    m2l_tbl[key] = mat
                lc[bi] += mp[s] @ mat.T
    t3 = time.perf_counter()

    am2_p = np.abs(ns_p - 2)
    ap2_p = np.abs(ns_p + 2)
    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        for ki_i in range(ls, le):
            s = int(tree.list3_boxes[ki_i])
            ss = s_lvl[int(tree.level[s])]
            f_b = _irr_basis(
                p + pad,
                tx[t0_b:t1_b] - tree.centers[s, 0],
                ty[t0_b:t1_b] - tree.centers[s, 1],
                ss,
            )
            u_c = mp[s] @ f_b[:, pad : pad + n_m].T
            pot[:, t0_b:t1_b] += (scale * u_c) if is_helm else np.real(scale * u_c)
            if grad is not None:
                fm = 0.5 * k_val * np.where(am1_p > an_p, 1.0 / ss, ss)
                fp = 0.5 * k_val * np.where(ap1_p > an_p, 1.0 / ss, ss)
                tm = (mp[s] * fm[None, :]) @ f_b[:, pad - 1 : pad - 1 + n_m].T
                tp = (mp[s] * fp[None, :]) @ f_b[:, pad + 1 : pad + 1 + n_m].T
                if is_helm:
                    gx_c, gy_c = tm - tp, 1j * (tm + tp)
                else:
                    gx_c, gy_c = -(tm + tp), 1j * (tp - tm)
                grad[:, 0, t0_b:t1_b] += (
                    (scale * gx_c) if is_helm else np.real(scale * gx_c)
                )
                grad[:, 1, t0_b:t1_b] += (
                    (scale * gy_c) if is_helm else np.real(scale * gy_c)
                )
            if hess is not None:
                sm2 = np.where(
                    am2_p == an_p,
                    1.0,
                    np.where(am2_p > an_p, 1.0 / (ss * ss), ss * ss),
                )
                sp2 = np.where(
                    ap2_p == an_p,
                    1.0,
                    np.where(ap2_p > an_p, 1.0 / (ss * ss), ss * ss),
                )
                dz2 = (0.25 * k_val * k_val) * (
                    (mp[s] * sm2[None, :]) @ f_b[:, pad - 2 : pad - 2 + n_m].T
                )
                dzb2 = (0.25 * k_val * k_val) * (
                    (mp[s] * sp2[None, :]) @ f_b[:, pad + 2 : pad + 2 + n_m].T
                )
                hxx_c = dz2 + dzb2 + lap2 * u_c
                hxy_c = 1j * (dz2 - dzb2)
                hyy_c = -(dz2 + dzb2) + lap2 * u_c
                hess[:, 0, t0_b:t1_b] += (
                    (scale * hxx_c) if is_helm else np.real(scale * hxx_c)
                )
                hess[:, 1, t0_b:t1_b] += (
                    (scale * hxy_c) if is_helm else np.real(scale * hxy_c)
                )
                hess[:, 2, t0_b:t1_b] += (
                    (scale * hyy_c) if is_helm else np.real(scale * hyy_c)
                )
    t4 = time.perf_counter()

    lsgn_1d = np.ones(n_m) if is_helm else np.where((an_p & 1) == 1, -1.0, 1.0)
    for bi in range(tree.n_boxes):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        sb = s_lvl[int(tree.level[bi])]
        for ki_i in range(ls, le):
            s = int(tree.list4_boxes[ki_i])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            h_b = _irr_basis(
                p + 1,
                tree.centers[bi, 0] - sx[s0:s1],
                tree.centers[bi, 1] - sy[s0:s1],
                sb,
            )
            if q_soa is not None:
                lc[bi] += (q_soa[:, s0:s1] @ h_b[:, (-ns_p) + (p + 1)]) * lsgn_1d[
                    None, :
                ]
            if d_soa is not None:
                dp = 0.5 * (d_soa[:, 0, s0:s1] + 1j * d_soa[:, 1, s0:s1])
                dm = 0.5 * (d_soa[:, 0, s0:s1] - 1j * d_soa[:, 1, s0:s1])
                m1, m2 = 1 - ns_p, -1 - ns_p
                f1 = k_val * np.where(np.abs(m1) > an_p, 1.0 / sb, sb)
                f2 = k_val * np.where(np.abs(m2) > an_p, 1.0 / sb, sb)
                lc[bi] += lsgn_1d[None, :] * (
                    (dm @ h_b[:, m1 + (p + 1)]) * f1[None, :]
                    + sign_p * (dp @ h_b[:, m2 + (p + 1)]) * f2[None, :]
                )
    t5 = time.perf_counter()

    for lv in range(2, tree.max_depth):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        rp, sp, sc_l = r_lvl[lv], s_lvl[lv], s_lvl[lv + 1]
        ratio = sc_l / sp
        rho = 0.5 * math.sqrt(2.0) * rp
        z = k_val * rho
        rr = np.array(
            [
                (jv(k, z) if is_helm else iv(k, z.real)) / (sp**k)
                for k in range(2 * p + 1)
            ],
            dtype=np.complex128,
        )
        t_ch = []
        dml = ns_p[None, :] - ns_p[:, None]
        ad = np.abs(dml)
        sg = np.where((dml < 0) & ((ad & 1) == 1), -1.0, 1.0) if is_helm else 1.0
        scf = (
            (ratio ** an_p[:, None])
            * (sp ** (an_p[:, None] + ad - an_p[None, :]))
            * sg
        )
        for ch in range(4):
            phi = math.atan2(
                0.5 * rp if (ch & 2) else -0.5 * rp,
                0.5 * rp if (ch & 1) else -0.5 * rp,
            )
            t_ch.append(scf * rr[ad] * np.exp(1j * dml * phi))
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for ch in range(4):
                c = int(tree.children[bi, ch])
                if c >= 0 and tree.tgt_end[c] > tree.tgt_start[c]:
                    lc[c] += lc[bi] @ t_ch[ch].T
    t6 = time.perf_counter()

    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        sb = s_lvl[int(tree.level[bi])]
        f_b = _reg_basis(
            p + pad,
            tx[t0_b:t1_b] - tree.centers[bi, 0],
            ty[t0_b:t1_b] - tree.centers[bi, 1],
            sb,
            False,
        )
        u_c = lc[bi] @ f_b[:, pad : pad + n_m].T
        pot[:, t0_b:t1_b] += (scale * u_c) if is_helm else np.real(scale * u_c)
        if grad is not None:
            fm = 0.5 * k_val * np.where(am1_p < an_p, 1.0 / sb, sb)
            fp = 0.5 * k_val * np.where(ap1_p < an_p, 1.0 / sb, sb)
            tm = (lc[bi] * fm[None, :]) @ f_b[:, pad - 1 : pad - 1 + n_m].T
            tp = (lc[bi] * fp[None, :]) @ f_b[:, pad + 1 : pad + 1 + n_m].T
            if is_helm:
                gx_c, gy_c = tm - tp, 1j * (tm + tp)
            else:
                gx_c, gy_c = tm + tp, 1j * (tm - tp)
            grad[:, 0, t0_b:t1_b] += (
                (scale * gx_c) if is_helm else np.real(scale * gx_c)
            )
            grad[:, 1, t0_b:t1_b] += (
                (scale * gy_c) if is_helm else np.real(scale * gy_c)
            )
        if hess is not None:
            sm2 = np.where(
                am2_p == an_p, 1.0, np.where(am2_p < an_p, 1.0 / (sb * sb), sb * sb)
            )
            sp2 = np.where(
                ap2_p == an_p, 1.0, np.where(ap2_p < an_p, 1.0 / (sb * sb), sb * sb)
            )
            dz2 = (0.25 * k_val * k_val) * (
                (lc[bi] * sm2[None, :]) @ f_b[:, pad - 2 : pad - 2 + n_m].T
            )
            dzb2 = (0.25 * k_val * k_val) * (
                (lc[bi] * sp2[None, :]) @ f_b[:, pad + 2 : pad + 2 + n_m].T
            )
            hxx_c = dz2 + dzb2 + lap2 * u_c
            hxy_c = 1j * (dz2 - dzb2)
            hyy_c = -(dz2 + dzb2) + lap2 * u_c
            hess[:, 0, t0_b:t1_b] += (
                (scale * hxx_c) if is_helm else np.real(scale * hxx_c)
            )
            hess[:, 1, t0_b:t1_b] += (
                (scale * hxy_c) if is_helm else np.real(scale * hxy_c)
            )
            hess[:, 2, t0_b:t1_b] += (
                (scale * hyy_c) if is_helm else np.real(scale * hyy_c)
            )
    t7 = time.perf_counter()
    return {
        "p2m_s": t1 - t0,
        "m2m_s": t2 - t1,
        "m2l_s": t3 - t2,
        "list3_s": t4 - t3,
        "list4_s": t5 - t4,
        "l2l_s": t6 - t5,
        "l2p_s": t7 - t6,
    }


def _eval_fmm3d_far_np(
    tree: AdaptiveTree,
    q_soa: np.ndarray | None,
    d_soa: np.ndarray | None,
    *,
    kernel: AdaptiveKernelKind,
    order: int,
    tol: float,
    kappa: float,
    helmholtz_k: complex,
    scale: float,
    pg: int,
    pot: np.ndarray,
    grad: np.ndarray | None,
    hess: np.ndarray | None,
) -> dict[str, float]:
    """Pure-NumPy 3D Laplace/Yukawa/Helmholtz far-field (Lists 2/3/4, ``pg=1..3``)."""
    p = int(order)
    n_sh = (p + 1) ** 2
    is_helm = kernel == "helmholtz"
    is_yuk = kernel == "yukawa"
    dt = np.complex128 if is_helm else np.float64
    nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
    mp = np.zeros((tree.n_boxes, nd, n_sh), dtype=dt)
    loc = np.zeros((tree.n_boxes, nd, n_sh), dtype=dt)
    ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = _schmidt_diff_csr(p)
    pars = _schmidt_mode_parities(p)
    sx, sy, sz = tree.src_soa[0], tree.src_soa[1], tree.src_soa[2]
    tx, ty, tz = tree.tgt_soa[0], tree.tgt_soa[1], tree.tgt_soa[2]
    cone_plans = _build_3d_cone_plans(tree)

    def _fn_rad(pmax: int, r_phys: np.ndarray) -> np.ndarray:
        if is_helm:
            return _eval_reduced_bessel_j_3d_np(pmax, helmholtz_k * r_phys)
        if is_yuk:
            return _eval_reduced_bessel_i_np(pmax, kappa * r_phys)
        return np.ones((r_phys.shape[0], pmax + 1), dtype=np.float64)

    def _gn_rad(pmax: int, r_phys: np.ndarray) -> np.ndarray:
        if is_helm:
            return _eval_reduced_bessel_h_3d_np(pmax, helmholtz_k * r_phys)
        if is_yuk:
            return _eval_reduced_bessel_k_np(pmax, kappa * r_phys)
        return np.ones((r_phys.shape[0], pmax + 1), dtype=np.float64)

    # 1. P2M
    t0 = time.perf_counter()
    for b in tree.leaf_boxes:
        bi = int(b)
        s0, s1 = int(tree.src_start[bi]), int(tree.src_end[bi])
        if s1 <= s0:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_h = 1.0 / hb
        dx = sx[s0:s1] - tree.centers[bi, 0]
        dy = sy[s0:s1] - tree.centers[bi, 1]
        dz = sz[s0:s1] - tree.centers[bi, 2]
        xh, yh, zh = dx * inv_h, dy * inv_h, dz * inv_h
        h_sh = _eval_schmidt_solid_harmonics_np(p, xh, yh, zh, 0.0)
        fn = _fn_rad(
            p + (1 if d_soa is not None else 0), np.sqrt(dx * dx + dy * dy + dz * dz)
        )
        r_sh = h_sh.astype(dt, copy=True)
        for n in range(p + 1):
            r_sh[:, n * n : (n + 1) ** 2] *= fn[:, n : n + 1]
        if q_soa is not None:
            mp[bi] += q_soa[:, s0:s1] @ r_sh
        if d_soa is not None:
            dhx = _apply_csr_np(ox, cx_d, vx, h_sh)
            dhy = _apply_csr_np(oy, cy_d, vy, h_sh)
            dhz = _apply_csr_np(oz, cz_d, vz, h_sh)
            g2 = (
                (-((helmholtz_k * hb) ** 2))
                if is_helm
                else ((kappa * hb) ** 2 if is_yuk else 0.0)
            )
            dr_x = dhx.astype(dt, copy=True)
            dr_y = dhy.astype(dt, copy=True)
            dr_z = dhz.astype(dt, copy=True)
            for n in range(p + 1):
                sl = slice(n * n, (n + 1) ** 2)
                dr_x[:, sl] *= fn[:, n : n + 1]
                dr_y[:, sl] *= fn[:, n : n + 1]
                dr_z[:, sl] *= fn[:, n : n + 1]
                if is_helm or is_yuk:
                    rf = (g2 / float(2 * n + 3)) * fn[:, n + 1 : n + 2]
                    dr_x[:, sl] += (rf * xh[:, None]) * h_sh[:, sl]
                    dr_y[:, sl] += (rf * yh[:, None]) * h_sh[:, sl]
                    dr_z[:, sl] += (rf * zh[:, None]) * h_sh[:, sl]
            mp[bi] += inv_h * (
                d_soa[:, 0, s0:s1] @ dr_x
                + d_soa[:, 1, s0:s1] @ dr_y
                + d_soa[:, 2, s0:s1] @ dr_z
            )
    t1 = time.perf_counter()

    # 2. M2M
    for lv in range(tree.max_depth - 1, 1, -1):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        h_c = tree.root_extent / float(1 << (lv + 1))
        if is_helm:
            kh_c = helmholtz_k * h_c
            t_r, t_i = _build_octant_m2m_helm3d_cached(
                p, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}")
            )
            t_mat = t_r + 1j * t_i
        else:
            g_c = 0.0 if not is_yuk else float(f"{kappa * h_c:.12g}")
            t_mat = _build_octant_m2m_matrix_cached(p, g_c)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.src_end[bi] <= tree.src_start[bi]:
                continue
            for q in range(8):
                c = int(tree.children[bi, q])
                if c < 0 or tree.src_end[c] <= tree.src_start[c]:
                    continue
                neg_mask = q ^ 7
                bits = pars & neg_mask
                sgn = np.where(
                    (((bits & 1) ^ ((bits >> 1) & 1) ^ ((bits >> 2) & 1)) != 0),
                    -1.0,
                    1.0,
                )
                mp[bi] += ((mp[c] * sgn[None, :]) @ t_mat.T) * sgn[None, :]
    t2 = time.perf_counter()

    # 3. List-2 M2L (6-cone plane-wave)
    def _rot_sh(
        w_packed: np.ndarray, deg_meta: np.ndarray, arr: np.ndarray
    ) -> np.ndarray:
        out = np.zeros_like(arr)
        for n in range(p + 1):
            s0_n, w_n = n * n, 2 * n + 1
            out[..., s0_n : s0_n + w_n] = (
                arr[..., s0_n : s0_n + w_n] @ w_packed[s0_n : s0_n + w_n, :w_n].T
            )
        return out

    for plan in cone_plans:
        h_lv = tree.root_extent / float(1 << plan.level)
        inv_h = 1.0 / h_lv
        if is_helm:
            kh_lv = helmholtz_k * h_lv
            ops_h = _build_m2l_3d_helm_ops_cached(
                p, float(f"{kh_lv.real:.12g}"), float(f"{kh_lv.imag:.12g}"), tol
            )
            rad_e = ops_h.rad_even_re + 1j * ops_h.rad_even_im
            rad_o = ops_h.rad_odd_re + 1j * ops_h.rad_odd_im
            rad_e2l = ops_h.rad_e2l_re + 1j * ops_h.rad_e2l_im
            for ax in range(3):
                entry = plan.axes[ax]
                if entry is None:
                    continue
                act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
                w_fwd = (
                    None if ax == 0 else (ops_h.w_z2y if ax == 1 else ops_h.w_z2x)
                )
                w_bwd = (
                    None if ax == 0 else (ops_h.w_y2z if ax == 1 else ops_h.w_x2z)
                )
                n_exp = ops_h.mode_counts[ax]
                ep = np.zeros((act_s.size, nd, 2 * n_exp), dtype=np.complex128)
                en = np.zeros((act_s.size, nd, 2 * n_exp), dtype=np.complex128)
                aev, aod = ops_h.az_even[ax], ops_h.az_odd[ax]
                az_w = ops_h.az_w_re[ax] + 1j * ops_h.az_w_im[ax]
                rm = ops_h.ring_of_mode[ax]
                for si, sb in enumerate(act_s):
                    ms = mp[int(sb)]
                    if w_fwd is not None:
                        ms = _rot_sh(w_fwd, ops_h.deg_meta, ms)
                    ev = np.einsum("dck,clk->dcl", ms[:, ops_h.rad_even_col], rad_e)
                    od = np.einsum("dck,clk->dcl", ms[:, ops_h.rad_odd_col], rad_o)
                    up_c, dn_c = ev + od, ev - od
                    peu = np.einsum(
                        "mc,dcm->dm", aev, up_c[:, : ops_h.n_ch_even, rm]
                    )
                    pou = np.einsum(
                        "mc,dcm->dm", aod, up_c[:, ops_h.n_ch_even :, rm]
                    )
                    ped = np.einsum(
                        "mc,dcm->dm", aev, dn_c[:, : ops_h.n_ch_even, rm]
                    )
                    pod = np.einsum(
                        "mc,dcm->dm", aod, dn_c[:, ops_h.n_ch_even :, rm]
                    )
                    ep[si, :, :n_exp] = peu + pou
                    ep[si, :, n_exp:] = peu - pou
                    en[si, :, :n_exp] = ped + pod
                    en[si, :, n_exp:] = ped - pod

                sp_p = ops_h.shift_pos_re[2 * ax] + 1j * ops_h.shift_pos_im[2 * ax]
                sp_n = ops_h.shift_neg_re[2 * ax] + 1j * ops_h.shift_neg_im[2 * ax]
                sn_p = (
                    ops_h.shift_pos_re[2 * ax + 1]
                    + 1j * ops_h.shift_pos_im[2 * ax + 1]
                )
                sn_n = (
                    ops_h.shift_neg_re[2 * ax + 1]
                    + 1j * ops_h.shift_neg_im[2 * ax + 1]
                )
                for ti, tb in enumerate(act_t):
                    ap = np.zeros((nd, 2 * n_exp), dtype=np.complex128)
                    an = np.zeros((nd, 2 * n_exp), dtype=np.complex128)
                    for k in range(int(ps[ti]), int(ps[ti + 1])):
                        si, cid = int(psi[k]), int(pci[k])
                        ap[:, :n_exp] += ep[si, :, :n_exp] * sp_p[cid][None, :]
                        ap[:, n_exp:] += ep[si, :, n_exp:] * sp_n[cid][None, :]
                    for k in range(int(ns_a[ti]), int(ns_a[ti + 1])):
                        si, cid = int(nsi[k]), int(nci[k])
                        an[:, :n_exp] += en[si, :, :n_exp] * sn_p[cid][None, :]
                        an[:, n_exp:] += en[si, :, n_exp:] * sn_n[cid][None, :]
                    cp_c = np.zeros(
                        (nd, ops_h.n_ch, ops_h.n_lam), dtype=np.complex128
                    )
                    cn_c = np.zeros(
                        (nd, ops_h.n_ch, ops_h.n_lam), dtype=np.complex128
                    )
                    wpev = (ap[:, :n_exp] + ap[:, n_exp:]) * az_w[None, :]
                    wpod = (ap[:, :n_exp] - ap[:, n_exp:]) * az_w[None, :]
                    wnev = (an[:, :n_exp] + an[:, n_exp:]) * az_w[None, :]
                    wnod = (an[:, :n_exp] - an[:, n_exp:]) * az_w[None, :]
                    for j in range(ops_h.n_lam):
                        p0, p1 = (
                            int(ops_h.ring_starts[ax][j]),
                            int(ops_h.ring_starts[ax][j + 1]),
                        )
                        cp_c[:, : ops_h.n_ch_even, j] = wpev[:, p0:p1] @ aev[p0:p1]
                        cp_c[:, ops_h.n_ch_even :, j] = wpod[:, p0:p1] @ aod[p0:p1]
                        cn_c[:, : ops_h.n_ch_even, j] = wnev[:, p0:p1] @ aev[p0:p1]
                        cn_c[:, ops_h.n_ch_even :, j] = wnod[:, p0:p1] @ aod[p0:p1]
                    l_box = inv_h * np.sum(
                        (
                            cp_c[:, ops_h.sh_to_ch, :]
                            + ops_h.sh_z_par[None, :, None]
                            * cn_c[:, ops_h.sh_to_ch, :]
                        )
                        * rad_e2l[None, :, :],
                        axis=2,
                    )
                    if w_bwd is not None:
                        l_box = _rot_sh(w_bwd, ops_h.deg_meta, l_box)
                    loc[int(tb)] += l_box
        else:
            g_k = 0.0 if not is_yuk else float(f"{kappa * h_lv:.12g}")
            ops = _build_m2l_3d_ops_cached(p, g_k, tol)
            for ax in range(3):
                entry = plan.axes[ax]
                if entry is None:
                    continue
                act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
                w_fwd = None if ax == 0 else (ops.w_z2y if ax == 1 else ops.w_z2x)
                w_bwd = None if ax == 0 else (ops.w_y2z if ax == 1 else ops.w_x2z)
                n_exp = ops.mode_counts[ax]
                ep = np.zeros((act_s.size, nd, n_exp), dtype=np.complex128)
                en = np.zeros((act_s.size, nd, n_exp), dtype=np.complex128)
                rm = ops.ring_of_mode[ax]
                a_re, a_im, a_adj = (
                    ops.az_m2e_re[ax],
                    ops.az_m2e_im[ax],
                    ops.az_e2l[ax],
                )
                for si, sb in enumerate(act_s):
                    ms = mp[int(sb)]
                    if w_fwd is not None:
                        ms = _rot_sh(w_fwd, ops.deg_meta, ms)
                    ev = np.einsum(
                        "dck,clk->dcl", ms[:, ops.rad_even_col], ops.rad_even_val
                    )
                    od = np.einsum(
                        "dck,clk->dcl", ms[:, ops.rad_odd_col], ops.rad_odd_val
                    )
                    up_c, dn_c = ev + od, ev - od
                    ep[si] = np.einsum(
                        "mc,dcm->dm", a_re, up_c[:, : ops.n_ch_re, rm]
                    ) + 1j * np.einsum(
                        "mc,dcm->dm", a_im, up_c[:, ops.n_ch_re :, rm]
                    )
                    en[si] = np.einsum(
                        "mc,dcm->dm", a_re, dn_c[:, : ops.n_ch_re, rm]
                    ) + 1j * np.einsum(
                        "mc,dcm->dm", a_im, dn_c[:, ops.n_ch_re :, rm]
                    )
                sp_c = ops.shift_re[2 * ax] + 1j * ops.shift_im[2 * ax]
                sn_c = ops.shift_re[2 * ax + 1] + 1j * ops.shift_im[2 * ax + 1]
                for ti, tb in enumerate(act_t):
                    ap = np.zeros((nd, n_exp), dtype=np.complex128)
                    an = np.zeros((nd, n_exp), dtype=np.complex128)
                    for k in range(int(ps[ti]), int(ps[ti + 1])):
                        ap += ep[int(psi[k])] * sp_c[int(pci[k])][None, :]
                    for k in range(int(ns_a[ti]), int(ns_a[ti + 1])):
                        an += en[int(nsi[k])] * sn_c[int(nci[k])][None, :]
                    cp_c = np.zeros((nd, ops.n_ch, ops.n_lam), dtype=np.float64)
                    cn_c = np.zeros((nd, ops.n_ch, ops.n_lam), dtype=np.float64)
                    for j in range(ops.n_lam):
                        p0, p1 = (
                            int(ops.ring_starts[ax][j]),
                            int(ops.ring_starts[ax][j + 1]),
                        )
                        cp_c[:, : ops.n_ch_re, j] = (
                            np.real(ap[:, p0:p1]) @ a_adj[p0:p1, : ops.n_ch_re]
                        )
                        cp_c[:, ops.n_ch_re :, j] = (
                            np.imag(ap[:, p0:p1]) @ a_adj[p0:p1, ops.n_ch_re :]
                        )
                        cn_c[:, : ops.n_ch_re, j] = (
                            np.real(an[:, p0:p1]) @ a_adj[p0:p1, : ops.n_ch_re]
                        )
                        cn_c[:, ops.n_ch_re :, j] = (
                            np.imag(an[:, p0:p1]) @ a_adj[p0:p1, ops.n_ch_re :]
                        )
                    l_box = inv_h * np.sum(
                        (
                            cp_c[:, ops.sh_to_ch, :]
                            + ops.sh_z_par[None, :, None] * cn_c[:, ops.sh_to_ch, :]
                        )
                        * ops.rad_e2l_val[None, :, :],
                        axis=2,
                    )
                    if w_bwd is not None:
                        l_box = _rot_sh(w_bwd, ops.deg_meta, l_box)
                    loc[int(tb)] += l_box
    t3 = time.perf_counter()

    # 4. List-3 M2P (pg = 1, 2, 3)
    for b in tree.leaf_boxes:
        bi = int(b)
        ls, le = int(tree.list3_offsets[bi]), int(tree.list3_offsets[bi + 1])
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if le <= ls or t1_b <= t0_b:
            continue
        for ki_i in range(ls, le):
            s = int(tree.list3_boxes[ki_i])
            hs = tree.root_extent / float(1 << int(tree.level[s]))
            inv_hs = 1.0 / hs
            dx = tx[t0_b:t1_b] - tree.centers[s, 0]
            dy = ty[t0_b:t1_b] - tree.centers[s, 1]
            dz = tz[t0_b:t1_b] - tree.centers[s, 2]
            r_phys = np.sqrt(dx * dx + dy * dy + dz * dz)
            r = r_phys * inv_hs
            inv_r = 1.0 / r
            ux, uy, uz = (
                (dx * inv_hs) * inv_r,
                (dy * inv_hs) * inv_r,
                (dz * inv_hs) * inv_r,
            )
            h_sh = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
            gn = _gn_rad(p + (pg - 1), r_phys)
            if pg >= 2:
                dhx = _apply_csr_np(ox, cx_d, vx, h_sh)
                dhy = _apply_csr_np(oy, cy_d, vy, h_sh)
                dhz = _apply_csr_np(oz, cz_d, vz, h_sh)
            if pg == 3:
                dhxx = _apply_csr_np(ox, cx_d, vx, dhx)
                dhxy = _apply_csr_np(oy, cy_d, vy, dhx)
                dhxz = _apply_csr_np(oz, cz_d, vz, dhx)
                dhyy = _apply_csr_np(oy, cy_d, vy, dhy)
                dhyz = _apply_csr_np(oz, cz_d, vz, dhy)
                dhzz = _apply_csr_np(oz, cz_d, vz, dhz)
            sm = mp[s]
            fac_p = scale * inv_hs
            fac_g = fac_p * inv_hs
            fac_h = fac_g * inv_hs
            rp = inv_r.copy()
            for n in range(p + 1):
                sl = slice(n * n, (n + 1) ** 2)
                gn_n = gn[:, n]
                sh_n = sm[:, sl] @ h_sh[:, sl].T
                pot[:, t0_b:t1_b] += fac_p * (sh_n * (gn_n * rp)[None, :])
                rp_g = rp * inv_r
                if grad is not None:
                    c1 = -(2 * n + 1) * gn[:, n + 1]
                    sdx = sm[:, sl] @ dhx[:, sl].T
                    sdy = sm[:, sl] @ dhy[:, sl].T
                    sdz = sm[:, sl] @ dhz[:, sl].T
                    grad[:, 0, t0_b:t1_b] += (
                        fac_g
                        * rp_g[None, :]
                        * (gn_n[None, :] * sdx + (c1 * ux)[None, :] * sh_n)
                    )
                    grad[:, 1, t0_b:t1_b] += (
                        fac_g
                        * rp_g[None, :]
                        * (gn_n[None, :] * sdy + (c1 * uy)[None, :] * sh_n)
                    )
                    grad[:, 2, t0_b:t1_b] += (
                        fac_g
                        * rp_g[None, :]
                        * (gn_n[None, :] * sdz + (c1 * uz)[None, :] * sh_n)
                    )
                if hess is not None:
                    rp_h = rp_g * inv_r
                    c1 = -(2 * n + 1) * gn[:, n + 1]
                    c2 = ((2 * n + 1) * (2 * n + 3)) * gn[:, n + 2]
                    hess[:, 0, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhxx[:, sl].T)
                            + c1[None, :] * (2.0 * ux[None, :] * sdx + sh_n)
                            + (c2 * ux * ux)[None, :] * sh_n
                        )
                    )
                    hess[:, 1, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhxy[:, sl].T)
                            + c1[None, :] * (ux[None, :] * sdy + uy[None, :] * sdx)
                            + (c2 * ux * uy)[None, :] * sh_n
                        )
                    )
                    hess[:, 2, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhxz[:, sl].T)
                            + c1[None, :] * (ux[None, :] * sdz + uz[None, :] * sdx)
                            + (c2 * ux * uz)[None, :] * sh_n
                        )
                    )
                    hess[:, 3, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhyy[:, sl].T)
                            + c1[None, :] * (2.0 * uy[None, :] * sdy + sh_n)
                            + (c2 * uy * uy)[None, :] * sh_n
                        )
                    )
                    hess[:, 4, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhyz[:, sl].T)
                            + c1[None, :] * (uy[None, :] * sdz + uz[None, :] * sdy)
                            + (c2 * uy * uz)[None, :] * sh_n
                        )
                    )
                    hess[:, 5, t0_b:t1_b] += (
                        fac_h
                        * rp_h[None, :]
                        * (
                            gn_n[None, :] * (sm[:, sl] @ dhzz[:, sl].T)
                            + c1[None, :] * (2.0 * uz[None, :] * sdz + sh_n)
                            + (c2 * uz * uz)[None, :] * sh_n
                        )
                    )
                rp = rp_g
    t4 = time.perf_counter()

    # 5. List-4 P2L
    for bi in range(tree.n_boxes):
        ls, le = int(tree.list4_offsets[bi]), int(tree.list4_offsets[bi + 1])
        if le <= ls:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_hb = 1.0 / hb
        for ki_i in range(ls, le):
            s = int(tree.list4_boxes[ki_i])
            s0, s1 = int(tree.src_start[s]), int(tree.src_end[s])
            dx = sx[s0:s1] - tree.centers[bi, 0]
            dy = sy[s0:s1] - tree.centers[bi, 1]
            dz = sz[s0:s1] - tree.centers[bi, 2]
            r_phys = np.sqrt(dx * dx + dy * dy + dz * dz)
            r = r_phys * inv_hb
            inv_r = 1.0 / r
            ux, uy, uz = (
                (dx * inv_hb) * inv_r,
                (dy * inv_hb) * inv_r,
                (dz * inv_hb) * inv_r,
            )
            h_sh = _eval_schmidt_solid_harmonics_np(p, ux, uy, uz, 0.0)
            gn = _gn_rad(p + (1 if d_soa is not None else 0), r_phys)
            if d_soa is not None:
                dhx = _apply_csr_np(ox, cx_d, vx, h_sh)
                dhy = _apply_csr_np(oy, cy_d, vy, h_sh)
                dhz = _apply_csr_np(oz, cz_d, vz, h_sh)
            rp = inv_r.copy()
            for n in range(p + 1):
                sl = slice(n * n, (n + 1) ** 2)
                gn_n = gn[:, n]
                if q_soa is not None:
                    loc[bi, :, sl] += (
                        q_soa[:, s0:s1] * (inv_hb * gn_n * rp)[None, :]
                    ) @ h_sh[:, sl]
                rp_g = rp * inv_r
                if d_soa is not None:
                    ih2 = inv_hb * inv_hb
                    dpx, dpy, dpz = (
                        d_soa[:, 0, s0:s1] * ih2,
                        d_soa[:, 1, s0:s1] * ih2,
                        d_soa[:, 2, s0:s1] * ih2,
                    )
                    ddotu = dpx * ux[None, :] + dpy * uy[None, :] + dpz * uz[None, :]
                    w_dh = (gn_n * rp_g)[None, :]
                    w_dr = (-(2 * n + 1) * gn[:, n + 1] * rp_g)[None, :] * ddotu
                    loc[bi, :, sl] += (
                        (dpx * w_dh) @ dhx[:, sl]
                        + (dpy * w_dh) @ dhy[:, sl]
                        + (dpz * w_dh) @ dhz[:, sl]
                        + w_dr @ h_sh[:, sl]
                    )
                rp = rp_g
    t5 = time.perf_counter()

    # 6. L2L
    for lv in range(2, tree.max_depth):
        b0, b1 = int(tree.level_box_starts[lv]), int(tree.level_box_starts[lv + 1])
        if b1 <= b0:
            continue
        h_c = tree.root_extent / float(1 << (lv + 1))
        if is_helm:
            kh_c = helmholtz_k * h_c
            t_r, t_i = _build_octant_m2m_helm3d_cached(
                p, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}")
            )
            t_mat = t_r + 1j * t_i
        else:
            g_c = 0.0 if not is_yuk else float(f"{kappa * h_c:.12g}")
            t_mat = _build_octant_m2m_matrix_cached(p, g_c)
        for bi in range(b0, b1):
            if tree.is_leaf[bi] or tree.tgt_end[bi] <= tree.tgt_start[bi]:
                continue
            for q in range(8):
                c = int(tree.children[bi, q])
                if c < 0 or tree.tgt_end[c] <= tree.tgt_start[c]:
                    continue
                neg_mask = q ^ 7
                bits = pars & neg_mask
                sgn = np.where(
                    (((bits & 1) ^ ((bits >> 1) & 1) ^ ((bits >> 2) & 1)) != 0),
                    -1.0,
                    1.0,
                )
                loc[c] += ((loc[bi] * sgn[None, :]) @ t_mat) * sgn[None, :]
    t6 = time.perf_counter()

    # 7. L2P (pg = 1, 2, 3)
    for b in tree.leaf_boxes:
        bi = int(b)
        t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
        if t1_b <= t0_b:
            continue
        hb = tree.root_extent / float(1 << int(tree.level[bi]))
        inv_h = 1.0 / hb
        sc_g = scale * inv_h
        sc_h = sc_g * inv_h
        dx = tx[t0_b:t1_b] - tree.centers[bi, 0]
        dy = ty[t0_b:t1_b] - tree.centers[bi, 1]
        dz = tz[t0_b:t1_b] - tree.centers[bi, 2]
        xh, yh, zh = dx * inv_h, dy * inv_h, dz * inv_h
        h_sh = _eval_schmidt_solid_harmonics_np(p, xh, yh, zh, 0.0)
        tl = loc[bi]
        if not is_yuk and not is_helm:
            pot[:, t0_b:t1_b] += scale * (tl @ h_sh.T)
            if grad is not None:
                lx = _apply_csr_t_np(ox, cx_d, vx, tl)
                ly = _apply_csr_t_np(oy, cy_d, vy, tl)
                lz = _apply_csr_t_np(oz, cz_d, vz, tl)
                grad[:, 0, t0_b:t1_b] += sc_g * (lx @ h_sh.T)
                grad[:, 1, t0_b:t1_b] += sc_g * (ly @ h_sh.T)
                grad[:, 2, t0_b:t1_b] += sc_g * (lz @ h_sh.T)
                if hess is not None:
                    hess[:, 0, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(ox, cx_d, vx, lx) @ h_sh.T
                    )
                    hess[:, 1, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(oy, cy_d, vy, lx) @ h_sh.T
                    )
                    hess[:, 2, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(oz, cz_d, vz, lx) @ h_sh.T
                    )
                    hess[:, 3, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(oy, cy_d, vy, ly) @ h_sh.T
                    )
                    hess[:, 4, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(oz, cz_d, vz, ly) @ h_sh.T
                    )
                    hess[:, 5, t0_b:t1_b] += sc_h * (
                        _apply_csr_t_np(oz, cz_d, vz, lz) @ h_sh.T
                    )
            continue

        fn = _fn_rad(p + (pg - 1), np.sqrt(dx * dx + dy * dy + dz * dz))
        g2 = (-((helmholtz_k * hb) ** 2)) if is_helm else ((kappa * hb) ** 2)
        g4 = g2 * g2
        if pg >= 2:
            dhx = _apply_csr_np(ox, cx_d, vx, h_sh)
            dhy = _apply_csr_np(oy, cy_d, vy, h_sh)
            dhz = _apply_csr_np(oz, cz_d, vz, h_sh)
        if pg == 3:
            dhxx = _apply_csr_np(ox, cx_d, vx, dhx)
            dhxy = _apply_csr_np(oy, cy_d, vy, dhx)
            dhxz = _apply_csr_np(oz, cz_d, vz, dhx)
            dhyy = _apply_csr_np(oy, cy_d, vy, dhy)
            dhyz = _apply_csr_np(oz, cz_d, vz, dhy)
            dhzz = _apply_csr_np(oz, cz_d, vz, dhz)
        for n in range(p + 1):
            sl = slice(n * n, (n + 1) ** 2)
            fn_n = fn[:, n]
            sh_n = tl[:, sl] @ h_sh[:, sl].T
            pot[:, t0_b:t1_b] += scale * (fn_n[None, :] * sh_n)
            if grad is not None:
                c1 = (g2 / float(2 * n + 3)) * fn[:, n + 1]
                sdx = tl[:, sl] @ dhx[:, sl].T
                sdy = tl[:, sl] @ dhy[:, sl].T
                sdz = tl[:, sl] @ dhz[:, sl].T
                grad[:, 0, t0_b:t1_b] += sc_g * (
                    fn_n[None, :] * sdx + (c1 * xh)[None, :] * sh_n
                )
                grad[:, 1, t0_b:t1_b] += sc_g * (
                    fn_n[None, :] * sdy + (c1 * yh)[None, :] * sh_n
                )
                grad[:, 2, t0_b:t1_b] += sc_g * (
                    fn_n[None, :] * sdz + (c1 * zh)[None, :] * sh_n
                )
            if hess is not None:
                c1 = (g2 / float(2 * n + 3)) * fn[:, n + 1]
                c2 = (g4 / float((2 * n + 3) * (2 * n + 5))) * fn[:, n + 2]
                hess[:, 0, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhxx[:, sl].T)
                    + c1[None, :] * (2.0 * xh[None, :] * sdx + sh_n)
                    + (c2 * xh * xh)[None, :] * sh_n
                )
                hess[:, 1, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhxy[:, sl].T)
                    + c1[None, :] * (xh[None, :] * sdy + yh[None, :] * sdx)
                    + (c2 * xh * yh)[None, :] * sh_n
                )
                hess[:, 2, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhxz[:, sl].T)
                    + c1[None, :] * (xh[None, :] * sdz + zh[None, :] * sdx)
                    + (c2 * xh * zh)[None, :] * sh_n
                )
                hess[:, 3, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhyy[:, sl].T)
                    + c1[None, :] * (2.0 * yh[None, :] * sdy + sh_n)
                    + (c2 * yh * yh)[None, :] * sh_n
                )
                hess[:, 4, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhyz[:, sl].T)
                    + c1[None, :] * (yh[None, :] * sdz + zh[None, :] * sdy)
                    + (c2 * yh * zh)[None, :] * sh_n
                )
                hess[:, 5, t0_b:t1_b] += sc_h * (
                    fn_n[None, :] * (tl[:, sl] @ dhzz[:, sl].T)
                    + c1[None, :] * (2.0 * zh[None, :] * sdz + sh_n)
                    + (c2 * zh * zh)[None, :] * sh_n
                )
    t7 = time.perf_counter()
    return {
        "p2m_s": t1 - t0,
        "m2m_s": t2 - t1,
        "m2l_s": t3 - t2,
        "list3_s": t4 - t3,
        "list4_s": t5 - t4,
        "l2l_s": t6 - t5,
        "l2p_s": t7 - t6,
    }


# ---------------------------------------------------------------------------
# 6. Pillar 1: AdaptiveClassicalFMM (2D & 3D, Laplace/Yukawa/Helmholtz, pg=1..3)
# ---------------------------------------------------------------------------


class AdaptiveClassicalFMM:
    """Reusable compiled C99+OpenMP adaptive 2D/3D scalar FMM with ``pg = 1, 2, 3``.

    Supports 2D and 3D Laplace, Yukawa, and low/mid-:math:`k` Helmholtz (real
    and complex wavenumbers with :math:`\\operatorname{Im} k \\ge 0`), charges,
    dipoles, charges + dipoles, ``nd >= 1`` multi-density batches, separate
    ``sources != targets``, and full symmetric Hessian evaluation (``pg = 3``)
    without polar/z-axis singularities.

    Parameters
    ----------
    sources:
        Source coordinates of shape ``(dim, N_s)`` or ``(N_s, dim)``.
    targets:
        Optional target coordinates of shape ``(dim, N_t)`` or ``(N_t, dim)``.
        When ``None``, targets coincide with *sources* (excluding self-terms).
    kernel:
        ``'laplace'``, ``'yukawa'``, or ``'helmholtz'``.
    tol:
        Target relative tolerance in ``(0, 0.1]``.
    kappa:
        Positive screening parameter for ``kernel='yukawa'``.
    helmholtz_k:
        Non-zero real or complex wavenumber (:math:`\\operatorname{Im} k \\ge 0`)
        for ``kernel='helmholtz'``.
    normalization:
        ``'green'`` or ``'raw'``.
    config:
        Optional :class:`~volumential.tree.adaptive.AdaptiveTreeConfig`.
    layout:
        Coordinate layout selector (``'auto'``, ``'dxN'``, or ``'Nxd'``).
    tree:
        Optional prebuilt :class:`~volumential.tree.adaptive.AdaptiveTree` to share across composite FMMs.
    """

    def __init__(
        self,
        sources: Any,
        targets: Any | None = None,
        *,
        kernel: AdaptiveKernelKind = "laplace",
        tol: float = 1.0e-6,
        kappa: float = 0.0,
        helmholtz_k: complex = 0.0,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None,
        layout: PointsLayout = "auto",
        tree: AdaptiveTree | None = None,
        cone_plans_3d: list[_Level3DConePlan] | None = None,
    ) -> None:
        cfg = AdaptiveTreeConfig() if config is None else config
        if kernel not in ("laplace", "yukawa", "helmholtz"):
            raise ValueError(
                f"unknown kernel={kernel!r}; expected 'laplace', 'yukawa', or 'helmholtz'"
            )
        if kernel == "yukawa" and (
            not math.isfinite(float(kappa)) or float(kappa) <= 0.0
        ):
            raise ValueError(f"kernel='yukawa' requires kappa > 0, got {kappa!r}")
        if kernel == "helmholtz":
            k_c = complex(helmholtz_k)
            if abs(k_c) == 0.0 or k_c.imag < 0.0:
                raise ValueError(
                    f"kernel='helmholtz' requires non-zero k with Im(k) >= 0, got {helmholtz_k!r}"
                )
        else:
            k_c = 0.0 + 0.0j

        self.kernel: AdaptiveKernelKind = kernel
        self.tol: float = float(tol)
        self.kappa: float = float(kappa) if kernel == "yukawa" else 0.0
        self.helmholtz_k: complex = k_c
        self.normalization: KernelNormalization = normalization
        self.config: AdaptiveTreeConfig = cfg
        self.backend: Literal["c", "numpy"] = _resolve_backend(cfg.backend)

        if tree is not None:
            self.tree: AdaptiveTree = tree
            self.dim: int = tree.dim
        else:
            src_arr, dim = _normalize_points(sources, layout=layout, name="sources")
            self.dim = dim
            leaf_sz = (
                cfg.max_leaf_size
                if cfg.max_leaf_size is not None
                else _default_max_leaf_size(dim, kernel, self.tol)
            )
            tgt_arr = (
                None
                if targets is None
                else _normalize_points(
                    targets, dim=dim, layout=layout, name="targets"
                )[0]
            )
            self.tree = build_adaptive_tree(
                src_arr,
                tgt_arr,
                max_leaf_size=leaf_sz,
                max_level=cfg.max_level,
                max_memory_bytes=cfg.max_memory_bytes,
                backend=self.backend,
                layout="dxN",
            )

        self.scale: complex = _kernel_scale_classical(
            self.dim, kernel, normalization
        )
        if cone_plans_3d is not None:
            self._cone_plans_3d: list[_Level3DConePlan] | None = cone_plans_3d
        elif self.dim == 3 and self.backend == "c":
            self._cone_plans_3d = _build_3d_cone_plans(self.tree)
        else:
            self._cone_plans_3d = None
        self._fmm3d_far_ws_cache: dict[Any, dict[str, Any]] = {}

    def _get_fmm3d_far_workspace(self, order: int, nd: int) -> dict[str, Any]:
        """Build or return cached batched multi-``nd`` 3D real FMM far-field workspace."""
        key = (int(order), int(nd))
        cached = self._fmm3d_far_ws_cache.get(key)
        if cached is not None:
            return cached

        from loopty import Rows

        from volumential.fmm.adaptive_native_fmm import _get_adaptive_kernels_mod

        af_k = _get_adaptive_kernels_mod()
        tree = self.tree
        n_sh = (order + 1) ** 2
        is_yuk = 1 if self.kappa > 0.0 else 0
        pars_i32 = np.ascontiguousarray(_schmidt_mode_parities(order), dtype=np.int32)
        wh8, xor8 = af_k.wh8_and_xor8_tables()

        mp_d = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)
        mp_src = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)
        loc_d = np.zeros((tree.n_boxes, n_sh), dtype=np.float64)

        # 1. M2M levels (pre-bound per-d; skipped automatically when empty)
        m2m_levels: list[Any] = []
        for lv in range(tree.max_depth - 1, 1, -1):
            b0 = int(tree.level_box_starts[lv])
            b1 = int(tree.level_box_starts[lv + 1])
            if b1 <= b0:
                continue
            cands = np.arange(b0, b1, dtype=np.int32)
            par_boxes = np.ascontiguousarray(
                cands[
                    (tree.is_leaf[cands] == 0)
                    & (tree.src_end[cands] > tree.src_start[cands])
                ],
                dtype=np.int32,
            )
            if par_boxes.size == 0:
                continue
            ch = tree.children[par_boxes]
            valid = ch >= 0
            ch_safe = np.where(valid, ch, 0).astype(np.int32, copy=False)
            has_src = valid & (tree.src_end[ch_safe] > tree.src_start[ch_safe])
            if not np.any(has_src):
                continue
            h_c = tree.root_extent / float(1 << (lv + 1))
            g_c = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_c:.12g}")
            t_mat = np.ascontiguousarray(
                _build_octant_m2m_matrix_cached(order, g_c), dtype=np.float64
            )
            kn_m2m = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_m2m_level", "<f8", parallel=par_boxes.size >= 32
            )
            m2m_levels.append(
                kn_m2m.bind(
                    par_boxes,
                    np.ascontiguousarray(ch_safe, dtype=np.int32),
                    np.ascontiguousarray(has_src.astype(np.float64)),
                    wh8,
                    xor8,
                    pars_i32,
                    t_mat,
                    mp_src,
                    mp_d,
                )
            )

        # 2. List-2 M2L steps (W=4 SIMD-batched, L1-hot, branchless Loopty!)
        m2l_steps: list[dict[str, Any]] = []
        assert self._cone_plans_3d is not None
        for cone_plan in self._cone_plans_3d:
            h_lv = tree.root_extent / float(1 << cone_plan.level)
            inv_h_f = 1.0 / h_lv
            g_k = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_lv:.12g}")
            ops = _build_m2l_3d_ops_cached(order, g_k, self.tol)
            n_ch_re = int(ops.n_ch_re)
            n_ch_im = int(ops.n_ch) - n_ch_re
            rad_ev_re = np.ascontiguousarray(
                ops.rad_even_val[:n_ch_re].transpose(1, 0, 2), dtype=np.float64
            )
            rad_ec_re = np.ascontiguousarray(ops.rad_even_col[:n_ch_re], dtype=np.int32)
            rad_ov_re = np.ascontiguousarray(
                ops.rad_odd_val[:n_ch_re].transpose(1, 0, 2), dtype=np.float64
            )
            rad_oc_re = np.ascontiguousarray(ops.rad_odd_col[:n_ch_re], dtype=np.int32)
            rad_ev_im = np.ascontiguousarray(
                ops.rad_even_val[n_ch_re:].transpose(1, 0, 2), dtype=np.float64
            )
            rad_ec_im = np.ascontiguousarray(ops.rad_even_col[n_ch_re:], dtype=np.int32)
            rad_ov_im = np.ascontiguousarray(
                ops.rad_odd_val[n_ch_re:].transpose(1, 0, 2), dtype=np.float64
            )
            rad_oc_im = np.ascontiguousarray(ops.rad_odd_col[n_ch_re:], dtype=np.int32)
            is_im_sh = ops.ch_is_imag[ops.sh_to_ch] >= 0.5
            is_odd_sh = ops.sh_z_par <= 0.0
            sh_slot = np.ascontiguousarray(
                is_im_sh.astype(np.int32) * 2 + is_odd_sh.astype(np.int32),
                dtype=np.int32,
            )
            sh_c = np.ascontiguousarray(
                np.where(is_im_sh, ops.sh_to_ch - n_ch_re, ops.sh_to_ch),
                dtype=np.int32,
            )
            # Pack block-diagonal Wigner matrices as exact ragged Rows (zero padding!)
            w_offs = np.empty(n_sh + 1, dtype=np.int64)
            w_offs[0] = 0
            w_cols_list: list[np.ndarray] = []
            for r_i in range(n_sh):
                s0_i = int(ops.deg_meta[r_i, 0])
                w_i = int(ops.deg_meta[r_i, 1])
                w_offs[r_i + 1] = w_offs[r_i] + w_i
                w_cols_list.append(np.arange(s0_i, s0_i + w_i, dtype=np.int32))
            w_col_rows = Rows(
                np.ascontiguousarray(np.concatenate(w_cols_list), dtype=np.int32),
                offsets=w_offs,
            )

            def _pack_w_rows(
                w_dense: np.ndarray,
                deg_meta: np.ndarray = ops.deg_meta,
                offs: np.ndarray = w_offs,
            ) -> Any:
                vals = [
                    w_dense[r_i, : int(deg_meta[r_i, 1])]
                    for r_i in range(n_sh)
                ]
                return Rows(
                    np.ascontiguousarray(np.concatenate(vals), dtype=np.float64),
                    offsets=offs,
                )

            w_rows_fwd = (None, _pack_w_rows(ops.w_z2y), _pack_w_rows(ops.w_z2x))
            w_rows_bwd = (None, _pack_w_rows(ops.w_y2z), _pack_w_rows(ops.w_x2z))

            for ax in range(3):
                entry = cone_plan.axes[ax]
                if entry is None:
                    continue
                act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
                n_act_s = int(act_s.size)
                n_act_t = int(act_t.size)
                if n_act_s == 0 or n_act_t == 0:
                    continue
                n_act_s_pad = ((n_act_s + 3) // 4) * 4
                n_bt_s_per_d = n_act_s_pad // 4
                n_bt_s = nd * n_bt_s_per_d
                par_s = n_bt_s >= 8
                kn_wrot_s = _get_classical_native_kernel(
                    "fmm3d_real_wrot_nd", parallel=par_s
                )
                kn_m2e = _get_classical_native_kernel(
                    "fmm3d_real_m2e_nd", parallel=par_s
                )
                n_exp = int(ops.mode_counts[ax])
                w_fwd_r = w_rows_fwd[ax]
                w_bwd_r = w_rows_bwd[ax]
                ring_modes_rows = Rows(
                    np.arange(n_exp, dtype=np.int32),
                    offsets=np.ascontiguousarray(
                        ops.ring_starts[ax], dtype=np.int64
                    ),
                )
                n_ch_pad = max(n_ch_re, n_ch_im)
                az_e2l_re_pad = np.zeros((n_exp, n_ch_pad), dtype=np.float64)
                az_e2l_re_pad[:, :n_ch_re] = ops.az_e2l[ax][:, :n_ch_re]
                az_e2l_im_pad = np.zeros((n_exp, n_ch_pad), dtype=np.float64)
                az_e2l_im_pad[:, :n_ch_im] = ops.az_e2l[ax][:, n_ch_re:]

                m_pad = (
                    np.zeros((n_act_s_pad, nd, n_sh), dtype=np.float64)
                    if n_act_s_pad != n_act_s
                    else None
                )
                m_sub = np.empty((n_bt_s, n_sh, 4), dtype=np.float64)
                m_rot = (
                    np.empty((n_bt_s, n_sh, 4), dtype=np.float64)
                    if ax != 0
                    else None
                )
                b_wrot_fwd = (
                    kn_wrot_s.bind(w_fwd_r, w_col_rows, m_sub, m_rot)
                    if ax != 0
                    else None
                )
                m_use = m_rot if m_rot is not None else m_sub
                ep_re = np.empty((nd, n_act_s_pad, n_exp), dtype=np.float64)
                ep_im = np.empty((nd, n_act_s_pad, n_exp), dtype=np.float64)
                en_re = np.empty((nd, n_act_s_pad, n_exp), dtype=np.float64)
                en_im = np.empty((nd, n_act_s_pad, n_exp), dtype=np.float64)
                b_m2e = kn_m2e.bind(
                    m_use,
                    rad_ev_re,
                    rad_ec_re,
                    rad_ov_re,
                    rad_oc_re,
                    rad_ev_im,
                    rad_ec_im,
                    rad_ov_im,
                    rad_oc_im,
                    ring_modes_rows,
                    ops.az_m2e_re[ax],
                    ops.az_m2e_im[ax],
                    ep_re.reshape(n_bt_s, 4, n_exp),
                    ep_im.reshape(n_bt_s, 4, n_exp),
                    en_re.reshape(n_bt_s, 4, n_exp),
                    en_im.reshape(n_bt_s, 4, n_exp),
                )
                sh_pos_re = ops.shift_re[2 * ax]
                sh_pos_im = ops.shift_im[2 * ax]
                sh_neg_re = ops.shift_re[2 * ax + 1]
                sh_neg_im = ops.shift_im[2 * ax + 1]
                chunks: list[dict[str, Any]] = []
                chunk_t = min(n_act_t, 256)
                for t0 in range(0, n_act_t, chunk_t):
                    t1 = min(t0 + chunk_t, n_act_t)
                    nt_c = t1 - t0
                    nt_c_pad = ((nt_c + 3) // 4) * 4
                    n_bt_t_per_d = nt_c_pad // 4
                    n_bt_t = nd * n_bt_t_per_d
                    par_t_e2e = (nt_c_pad * nd) >= 32
                    par_t_w4 = n_bt_t >= 8
                    kn_e2e = _get_classical_native_kernel(
                        "fmm3d_real_e2e_nd", parallel=par_t_e2e
                    )
                    kn_e2l = _get_classical_native_kernel(
                        "fmm3d_real_e2l_nd", parallel=par_t_w4
                    )
                    kn_wrot_t = _get_classical_native_kernel(
                        "fmm3d_real_wrot_nd", parallel=par_t_w4
                    )
                    ps0, ps1 = int(ps[t0]), int(ps[t1])
                    ns0, ns1 = int(ns_a[t0]), int(ns_a[t1])
                    ps_loc_raw = np.ascontiguousarray(
                        ps[t0 : t1 + 1] - ps0, dtype=np.int64
                    )
                    ns_loc_raw = np.ascontiguousarray(
                        ns_a[t0 : t1 + 1] - ns0, dtype=np.int64
                    )
                    if nt_c_pad != nt_c:
                        pad_n = nt_c_pad - nt_c
                        ps_loc = np.concatenate(
                            [ps_loc_raw, np.full(pad_n, ps_loc_raw[-1], dtype=np.int64)]
                        )
                        ns_loc = np.concatenate(
                            [ns_loc_raw, np.full(pad_n, ns_loc_raw[-1], dtype=np.int64)]
                        )
                    else:
                        ps_loc = ps_loc_raw
                        ns_loc = ns_loc_raw
                    psi_loc = np.ascontiguousarray(psi[ps0:ps1], dtype=np.int32)
                    pci_loc = np.ascontiguousarray(pci[ps0:ps1], dtype=np.int32)
                    nsi_loc = np.ascontiguousarray(nsi[ns0:ns1], dtype=np.int32)
                    nci_loc = np.ascontiguousarray(nci[ns0:ns1], dtype=np.int32)
                    vp_r = np.empty((nd, nt_c_pad, n_exp), dtype=np.float64)
                    vp_i = np.empty((nd, nt_c_pad, n_exp), dtype=np.float64)
                    vn_r = np.empty((nd, nt_c_pad, n_exp), dtype=np.float64)
                    vn_i = np.empty((nd, nt_c_pad, n_exp), dtype=np.float64)
                    l_rot = np.empty((n_bt_t, n_sh, 4), dtype=np.float64)
                    l_out = (
                        np.empty((n_bt_t, n_sh, 4), dtype=np.float64)
                        if ax != 0
                        else None
                    )
                    b_e2e = kn_e2e.bind(
                        ep_re,
                        ep_im,
                        en_re,
                        en_im,
                        sh_pos_re,
                        sh_pos_im,
                        sh_neg_re,
                        sh_neg_im,
                        Rows(psi_loc, offsets=ps_loc),
                        Rows(pci_loc, offsets=ps_loc),
                        Rows(nsi_loc, offsets=ns_loc),
                        Rows(nci_loc, offsets=ns_loc),
                        vp_r,
                        vp_i,
                        vn_r,
                        vn_i,
                    )
                    b_e2l = kn_e2l.bind(
                        vp_r.reshape(n_bt_t, 4, n_exp),
                        vp_i.reshape(n_bt_t, 4, n_exp),
                        vn_r.reshape(n_bt_t, 4, n_exp),
                        vn_i.reshape(n_bt_t, 4, n_exp),
                        ring_modes_rows,
                        az_e2l_re_pad,
                        az_e2l_im_pad,
                        ops.rad_e2l_val,
                        sh_slot,
                        sh_c,
                        l_rot,
                    )
                    b_wrot_bwd = (
                        kn_wrot_t.bind(w_bwd_r, w_col_rows, l_rot, l_out)
                        if ax != 0
                        else None
                    )
                    chunks.append(
                        {
                            "b_e2e": b_e2e,
                            "b_e2l": b_e2l,
                            "b_wrot_bwd": b_wrot_bwd,
                            "out_buf": l_out if l_out is not None else l_rot,
                            "act_t": act_t[t0:t1],
                            "nt_c": nt_c,
                            "nt_c_pad": nt_c_pad,
                            "n_bt_t_per_d": n_bt_t_per_d,
                        }
                    )
                m2l_steps.append(
                    {
                        "act_s": act_s,
                        "n_act_s": n_act_s,
                        "n_bt_s_per_d": n_bt_s_per_d,
                        "n_bt_s": n_bt_s,
                        "inv_h": inv_h_f,
                        "m_pad": m_pad,
                        "m_sub": m_sub,
                        "b_wrot_fwd": b_wrot_fwd,
                        "b_m2e": b_m2e,
                        "chunks": chunks,
                    }
                )

        # 3. L2L levels (pre-bound per-d; skipped automatically when empty)
        l2l_levels: list[tuple[np.ndarray, np.ndarray, np.ndarray, Any]] = []
        for lv in range(2, tree.max_depth):
            b0 = int(tree.level_box_starts[lv])
            b1 = int(tree.level_box_starts[lv + 1])
            if b1 <= b0:
                continue
            cands = np.arange(b0, b1, dtype=np.int32)
            par_boxes = np.ascontiguousarray(
                cands[
                    (tree.is_leaf[cands] == 0)
                    & (tree.tgt_end[cands] > tree.tgt_start[cands])
                ],
                dtype=np.int32,
            )
            if par_boxes.size == 0:
                continue
            ch = tree.children[par_boxes]
            valid = ch >= 0
            ch_safe = np.where(valid, ch, 0).astype(np.int32, copy=False)
            has_tgt = valid & (tree.tgt_end[ch_safe] > tree.tgt_start[ch_safe])
            if not np.any(has_tgt):
                continue
            h_c = tree.root_extent / float(1 << (lv + 1))
            g_c = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_c:.12g}")
            t_mat = np.ascontiguousarray(
                _build_octant_m2m_matrix_cached(order, g_c), dtype=np.float64
            )
            ch_out = np.empty((par_boxes.size, 8, n_sh), dtype=np.float64)
            valid_c = ch_safe[has_tgt]
            kn_l2l = af_k.native_c_adaptive_fmm_kernel(
                "fmm3d_l2l_level", "<f8", parallel=par_boxes.size >= 32
            )
            b_l2l = kn_l2l.bind(
                par_boxes, wh8, xor8, pars_i32, t_mat, loc_d, ch_out
            )
            l2l_levels.append((valid_c, has_tgt, ch_out, b_l2l))

        ws = {
            "mp_d": mp_d,
            "mp_src": mp_src,
            "loc_d": loc_d,
            "m2m_levels": m2m_levels,
            "m2l_steps": m2l_steps,
            "l2l_levels": l2l_levels,
        }
        self._fmm3d_far_ws_cache[key] = ws
        return ws

    def evaluate(
        self,
        charges: Any | None = None,
        dipoles: Any | None = None,
        *,
        pg: int = 1,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
        skip_list1: bool = False,
        _pre_permuted: bool = False,
        _extra_order: int = 0,
    ) -> ClassicalScalarFMMResult:
        """Evaluate potential (``pg=1``), gradient (``pg=2``), and Hessian (``pg=3``).

        Parameters
        ----------
        charges:
            Optional charge strengths of shape ``(N_s,)`` or ``(nd, N_s)``.
        dipoles:
            Optional dipole vectors of shape ``(dim, N_s)`` or ``(nd, dim, N_s)``.
        pg:
            ``1`` for potential, ``2`` for potential + gradient, ``3`` for
            potential + gradient + symmetric Hessian.
        list3_p2p_threshold:
            Optional List-3 P2P threshold (``0`` forces pure M2P).
        list4_p2p_threshold:
            Optional List-4 P2P threshold (``0`` forces pure P2L).
        skip_list1:
            When ``True``, skips List-1 near-field P2P (used by composite
            Stokes/Maxwell/Biharmonic engines with fused C99 List-1 P2P).
        _pre_permuted:
            Internal flag indicating *charges* / *dipoles* are already in leaf
            SoA order and outputs should be returned in leaf SoA order.

        Returns
        -------
        ClassicalScalarFMMResult
            Evaluated fields and stage timings.
        """
        if pg not in (1, 2, 3):
            raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
        t_all0 = time.perf_counter()
        tree = self.tree
        is_cplx = self.kernel == "helmholtz"
        q_in, d_in, nd, squeezed = _normalize_densities(
            self.dim, tree.n_src, charges, dipoles, is_complex=is_cplx
        )

        h_lv2 = tree.root_extent / 4.0
        kh_max = (
            abs(self.helmholtz_k) * h_lv2
            if self.kernel == "helmholtz"
            else (self.kappa * h_lv2 if self.kernel == "yukawa" else 0.0)
        )
        order = _select_order_classical(
            self.dim,
            self.kernel,
            self.tol,
            kh_max=kh_max,
            has_dipoles=d_in is not None,
            pg=pg,
        )
        if _extra_order > 0:
            max_ord = (
                68 if self.dim == 2 else (37 if self.kernel == "helmholtz" else 35)
            )
            order = min(max_ord, order + int(_extra_order))

        if _pre_permuted:
            q_soa = None if q_in is None else np.ascontiguousarray(q_in)
            d_soa = None if d_in is None else np.ascontiguousarray(d_in)
        else:
            q_soa = (
                None
                if q_in is None
                else np.ascontiguousarray(q_in[:, tree.src_perm])
            )
            d_soa = (
                None
                if d_in is None
                else np.ascontiguousarray(d_in[:, :, tree.src_perm])
            )

        if self.backend == "numpy":
            pot_soa, grad_soa, hess_soa, st = self._evaluate_numpy(
                q_soa, d_soa, nd=nd, order=order, pg=pg, skip_list1=skip_list1
            )
        else:
            pot_soa, grad_soa, hess_soa, st = self._evaluate_c(
                q_soa,
                d_soa,
                nd=nd,
                order=order,
                pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
                skip_list1=skip_list1,
            )
        p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s = st

        if _pre_permuted:
            pot_out, grad_out, hess_out = pot_soa, grad_soa, hess_soa
        else:
            pot_out = np.ascontiguousarray(pot_soa[:, tree.tgt_inv_perm])
            grad_out = (
                None
                if grad_soa is None
                else np.ascontiguousarray(grad_soa[:, :, tree.tgt_inv_perm])
            )
            hess_out = (
                None
                if hess_soa is None
                else np.ascontiguousarray(hess_soa[:, :, tree.tgt_inv_perm])
            )
            if squeezed:
                pot_out = pot_out[0]
                if grad_out is not None:
                    grad_out = grad_out[0]
                if hess_out is not None:
                    hess_out = hess_out[0]

        total_s = time.perf_counter() - t_all0
        far_s = p2m_s + m2m_s + m2l_s + list3_s + list4_s + l2l_s + l2p_s
        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=p2m_s,
            m2m_s=m2m_s,
            m2l_s=m2l_s,
            list3_s=list3_s,
            list4_s=list4_s,
            l2l_s=l2l_s,
            l2p_s=l2p_s,
            near_list1_s=near_s,
            far_list234_s=far_s,
            total_s=total_s,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=order,
            backend=self.backend,
        )
        return ClassicalScalarFMMResult(
            pot=pot_out, grad=grad_out, hess=hess_out, timing=timing
        )

    def _evaluate_numpy(
        self,
        q_soa: np.ndarray | None,
        d_soa: np.ndarray | None,
        *,
        nd: int,
        order: int,
        pg: int,
        skip_list1: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[float, ...]]:
        """Execute near-field and far-field stages in pure NumPy/SciPy."""
        tree = self.tree
        is_cplx = self.kernel == "helmholtz"
        dt = np.complex128 if is_cplx else np.float64
        n_h = 3 if self.dim == 2 else 6
        pot = np.zeros((nd, tree.n_tgt), dtype=dt)
        grad = np.zeros((nd, self.dim, tree.n_tgt), dtype=dt) if pg >= 2 else None
        hess = np.zeros((nd, n_h, tree.n_tgt), dtype=dt) if pg == 3 else None

        near_s = 0.0
        if not skip_list1:
            tn0 = time.perf_counter()
            for b in tree.leaf_boxes:
                bi = int(b)
                t0, t1 = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
                if t1 <= t0:
                    continue
                for ki in range(
                    int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
                ):
                    sb = int(tree.list1_boxes[ki])
                    s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                    if s1 <= s0:
                        continue
                    pb, gb, hb = _direct_scalar_numpy(
                        self.dim,
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0:t1],
                        None if q_soa is None else q_soa[:, s0:s1],
                        None if d_soa is None else d_soa[:, :, s0:s1],
                        kernel=self.kernel,
                        kappa=self.kappa,
                        helmholtz_k=self.helmholtz_k,
                        scale=self.scale,
                        pg=pg,
                    )
                    pot[:, t0:t1] += pb
                    if grad is not None and gb is not None:
                        grad[:, :, t0:t1] += gb
                    if hess is not None and hb is not None:
                        hess[:, :, t0:t1] += hb
            near_s = time.perf_counter() - tn0

        if self.dim == 2 and self.kernel == "laplace":
            tmap = _eval_lap2d_far_np(
                tree,
                q_soa,
                d_soa,
                order=order,
                scale=float(self.scale.real),
                pg=pg,
                pot=pot,
                grad=grad,
                hess=hess,
            )
        elif self.dim == 2:
            k_val = self.helmholtz_k if is_cplx else complex(self.kappa, 0.0)
            tmap = _eval_bessel2d_far_np(
                tree,
                q_soa,
                d_soa,
                is_helm=is_cplx,
                order=order,
                k_val=k_val,
                scale=self.scale,
                pg=pg,
                pot=pot,
                grad=grad,
                hess=hess,
            )
        else:
            tmap = _eval_fmm3d_far_np(
                tree,
                q_soa,
                d_soa,
                kernel=self.kernel,
                order=order,
                tol=self.tol,
                kappa=self.kappa,
                helmholtz_k=self.helmholtz_k,
                scale=float(self.scale.real),
                pg=pg,
                pot=pot,
                grad=grad,
                hess=hess,
            )
        return (
            pot,
            grad,
            hess,
            (
                tmap["p2m_s"],
                tmap["m2m_s"],
                tmap["m2l_s"],
                tmap["list3_s"],
                tmap["list4_s"],
                tmap["l2l_s"],
                tmap["l2p_s"],
                near_s,
            ),
        )

    def _evaluate_c(
        self,
        q_soa: np.ndarray | None,
        d_soa: np.ndarray | None,
        *,
        nd: int,
        order: int,
        pg: int,
        list3_p2p_threshold: int | None,
        list4_p2p_threshold: int | None,
        skip_list1: bool,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None, tuple[float, ...]]:
        """Execute all stages via verified Loopty AOT / Native-C kernels."""
        aot_lib = _get_classical_aot_lib()
        tree = self.tree
        has_chg = 1 if q_soa is not None else 0
        has_dip = 1 if d_soa is not None else 0

        if self.dim == 2:
            l3_th = (
                int(list3_p2p_threshold)
                if list3_p2p_threshold is not None
                else max(8, order // 2)
            )
            l4_th = (
                int(list4_p2p_threshold)
                if list4_p2p_threshold is not None
                else max(8, order // 2)
            )
            sx, sy = tree.src_soa[0], tree.src_soa[1]
            tx, ty = tree.tgt_soa[0], tree.tgt_soa[1]
            t_arr = np.zeros(7, dtype=np.float64)

            if self.kernel == "helmholtz":
                qr = (
                    None
                    if q_soa is None
                    else np.ascontiguousarray(np.real(q_soa), dtype=np.float64)
                )
                qi = (
                    None
                    if q_soa is None
                    else np.ascontiguousarray(np.imag(q_soa), dtype=np.float64)
                )
                dr = (
                    None
                    if d_soa is None
                    else np.ascontiguousarray(np.real(d_soa), dtype=np.float64)
                )
                di = (
                    None
                    if d_soa is None
                    else np.ascontiguousarray(np.imag(d_soa), dtype=np.float64)
                )
                pot_r = np.zeros((nd, tree.n_tgt), dtype=np.float64)
                pot_i = np.zeros((nd, tree.n_tgt), dtype=np.float64)
                grad_r = (
                    np.zeros((nd, 2, tree.n_tgt), dtype=np.float64)
                    if pg >= 2
                    else None
                )
                grad_i = (
                    np.zeros((nd, 2, tree.n_tgt), dtype=np.float64)
                    if pg >= 2
                    else None
                )
                hess_r = (
                    np.zeros((nd, 3, tree.n_tgt), dtype=np.float64)
                    if pg == 3
                    else None
                )
                hess_i = (
                    np.zeros((nd, 3, tree.n_tgt), dtype=np.float64)
                    if pg == 3
                    else None
                )

                near_s = 0.0
                if not skip_list1:
                    tn0 = time.perf_counter()
                    aot_lib.classical_ext_list1_2d_helm(
                        nd, has_chg, has_dip, pg,
                        float(self.helmholtz_k.real), float(self.helmholtz_k.imag),
                        float(self.scale.real), float(self.scale.imag),
                        tree.n_leaves, tree.n_src, tree.n_tgt,
                        _i32(tree.leaf_boxes), _i32(tree.src_start), _i32(tree.src_end),
                        _i32(tree.tgt_start), _i32(tree.tgt_end),
                        _i32(tree.list1_offsets), _i32(tree.list1_boxes),
                        _f64(sx), _f64(sy), _f64(tx), _f64(ty),
                        _f64(qr), _f64(qi), _f64(dr), _f64(di),
                        _f64(pot_r), _f64(pot_i),
                        _f64(grad_r), _f64(grad_i),
                        _f64(hess_r), _f64(hess_i),
                    )
                    near_s = time.perf_counter() - tn0

                rc = aot_lib.classical_ext_bessel2d_far_eval(
                    1, order, nd, has_chg, has_dip, pg,
                    float(self.helmholtz_k.real), float(self.helmholtz_k.imag),
                    float(self.scale.real), float(self.scale.imag),
                    tree.root_extent, tree.n_boxes, tree.n_leaves,
                    tree.max_depth, tree.n_src, tree.n_tgt, l3_th, l4_th,
                    _i32(tree.level), _i32(tree.children), _i32(tree.is_leaf),
                    _i32(tree.coords_int), _f64(tree.centers),
                    _i32(tree.level_box_starts), _i32(tree.leaf_boxes),
                    _i32(tree.src_start), _i32(tree.src_end),
                    _i32(tree.tgt_start), _i32(tree.tgt_end),
                    _i32(tree.list2_offsets), _i32(tree.list2_boxes),
                    _i32(tree.list3_offsets), _i32(tree.list3_boxes),
                    _i32(tree.list4_offsets), _i32(tree.list4_boxes),
                    _f64(sx), _f64(sy), _f64(tx), _f64(ty),
                    _f64(qr), _f64(qi), _f64(dr), _f64(di),
                    _f64(pot_r), _f64(pot_i),
                    _f64(grad_r), _f64(grad_i),
                    _f64(hess_r), _f64(hess_i),
                    t_arr,
                )
                if rc != 0:
                    raise MemoryError("2D Helmholtz AOT far-field allocation failed")
                pot_out = pot_r + 1j * pot_i
                grad_out = None if pg == 1 else (grad_r + 1j * grad_i)  # type: ignore[operator]
                hess_out = None if pg < 3 else (hess_r + 1j * hess_i)  # type: ignore[operator]
                return (
                    pot_out,
                    grad_out,
                    hess_out,
                    (*[float(v) for v in t_arr], near_s),
                )

            # 2D Laplace or Yukawa (real)
            pot = np.zeros((nd, tree.n_tgt), dtype=np.float64)
            grad = (
                np.zeros((nd, 2, tree.n_tgt), dtype=np.float64) if pg >= 2 else None
            )
            hess = (
                np.zeros((nd, 3, tree.n_tgt), dtype=np.float64) if pg == 3 else None
            )
            sc = float(self.scale.real)
            near_s = 0.0
            if self.kernel == "laplace":
                if not skip_list1:
                    tn0 = time.perf_counter()
                    _run_list1_2d_lap_loopty(
                        tree, q_soa, d_soa,
                        scale=sc, pg=pg, pot=pot, grad=grad, hess=hess,
                    )
                    near_s = time.perf_counter() - tn0
                far_t = _eval_lap2d_far_loopty(
                    tree, q_soa, d_soa,
                    order=order, scale=sc, pg=pg, pot=pot, grad=grad, hess=hess,
                )
                return pot, grad, hess, (*far_t, near_s)

            # 2D Yukawa (special-function K0/K1 + scaled I/K Miller recurrence via AOT)
            if not skip_list1:
                tn0 = time.perf_counter()
                aot_lib.classical_ext_list1_2d_yukawa(
                    1, nd, has_chg, has_dip, pg, self.kappa, sc,
                    tree.n_leaves, tree.n_src, tree.n_tgt,
                    _i32(tree.leaf_boxes), _i32(tree.src_start), _i32(tree.src_end),
                    _i32(tree.tgt_start), _i32(tree.tgt_end),
                    _i32(tree.list1_offsets), _i32(tree.list1_boxes),
                    _f64(sx), _f64(sy), _f64(tx), _f64(ty),
                    _f64(q_soa), _f64(d_soa),
                    _f64(pot), _f64(grad), _f64(hess),
                )
                near_s = time.perf_counter() - tn0
            rc = aot_lib.classical_ext_bessel2d_far_eval(
                0, order, nd, has_chg, has_dip, pg,
                self.kappa, 0.0, sc, 0.0,
                tree.root_extent, tree.n_boxes, tree.n_leaves,
                tree.max_depth, tree.n_src, tree.n_tgt, l3_th, l4_th,
                _i32(tree.level), _i32(tree.children), _i32(tree.is_leaf),
                _i32(tree.coords_int), _f64(tree.centers),
                _i32(tree.level_box_starts), _i32(tree.leaf_boxes),
                _i32(tree.src_start), _i32(tree.src_end),
                _i32(tree.tgt_start), _i32(tree.tgt_end),
                _i32(tree.list2_offsets), _i32(tree.list2_boxes),
                _i32(tree.list3_offsets), _i32(tree.list3_boxes),
                _i32(tree.list4_offsets), _i32(tree.list4_boxes),
                _f64(sx), _f64(sy), _f64(tx), _f64(ty),
                _f64(q_soa), _EMPTY_F64, _f64(d_soa), _EMPTY_F64,
                _f64(pot), _EMPTY_F64, _f64(grad), _EMPTY_F64,
                _f64(hess), _EMPTY_F64, t_arr,
            )
            if rc != 0:
                raise MemoryError("2D Yukawa AOT far-field allocation failed")
            return pot, grad, hess, (*[float(v) for v in t_arr], near_s)

        # 3D Kernels
        n_sh = (order + 1) ** 2
        l3_th = (
            int(list3_p2p_threshold)
            if list3_p2p_threshold is not None
            else max(16, n_sh // 4)
        )
        l4_th = (
            int(list4_p2p_threshold)
            if list4_p2p_threshold is not None
            else max(16, n_sh // 4)
        )
        sx, sy, sz = tree.src_soa[0], tree.src_soa[1], tree.src_soa[2]
        tx, ty, tz = tree.tgt_soa[0], tree.tgt_soa[1], tree.tgt_soa[2]
        sc = float(self.scale.real)
        a_nm, b_nm, sec_c, sub_c = _schmidt_recurrence_tables(order)
        ox, cx_d, vx, oy, cy_d, vy, oz, cz_d, vz = _schmidt_diff_csr(order)
        assert self._cone_plans_3d is not None

        if self.kernel == "helmholtz":
            kr, ki = float(self.helmholtz_k.real), float(self.helmholtz_k.imag)
            qr = (
                None
                if q_soa is None
                else np.ascontiguousarray(np.real(q_soa), dtype=np.float64)
            )
            qi = (
                None
                if q_soa is None
                else np.ascontiguousarray(np.imag(q_soa), dtype=np.float64)
            )
            dr = (
                None
                if d_soa is None
                else np.ascontiguousarray(np.real(d_soa), dtype=np.float64)
            )
            di = (
                None
                if d_soa is None
                else np.ascontiguousarray(np.imag(d_soa), dtype=np.float64)
            )
            pot_r = np.zeros((nd, tree.n_tgt), dtype=np.float64)
            pot_i = np.zeros((nd, tree.n_tgt), dtype=np.float64)
            grad_r = (
                np.zeros((nd, 3, tree.n_tgt), dtype=np.float64) if pg >= 2 else None
            )
            grad_i = (
                np.zeros((nd, 3, tree.n_tgt), dtype=np.float64) if pg >= 2 else None
            )
            hess_r = (
                np.zeros((nd, 6, tree.n_tgt), dtype=np.float64) if pg == 3 else None
            )
            hess_i = (
                np.zeros((nd, 6, tree.n_tgt), dtype=np.float64) if pg == 3 else None
            )

            near_s = 0.0
            l1_plan = _get_list1_tile_plan(tree)
            if l1_plan.is_all_to_all:
                if not skip_list1:
                    tn0 = time.perf_counter()
                    (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tree.tgt_soa, 3)
                    den_r = np.zeros((nd, 4, tree.n_src), dtype=np.float64)
                    den_i = np.zeros((nd, 4, tree.n_src), dtype=np.float64)
                    if qr is not None and qi is not None:
                        den_r[:, 0, :] = qr
                        den_i[:, 0, :] = qi
                    if dr is not None and di is not None:
                        den_r[:, 1:4, :] = dr
                        den_i[:, 1:4, :] = di
                    out_r = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
                    out_i = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
                    aot_lib.classical_direct_3d_helm_all_pg3_f64(
                        tx_t, ty_t, tz_t,
                        np.ascontiguousarray(sx, dtype=np.float64),
                        np.ascontiguousarray(sy, dtype=np.float64),
                        np.ascontiguousarray(sz, dtype=np.float64),
                        den_r, den_i, kr, ki, sc, out_r, out_i,
                    )
                    fr = out_r.reshape(nd, 10, n_tt * _P2P_W)[:, :, : tree.n_tgt]
                    fi = out_i.reshape(nd, 10, n_tt * _P2P_W)[:, :, : tree.n_tgt]
                    pot_r[:] = fr[:, 0, :]
                    pot_i[:] = fi[:, 0, :]
                    if grad_r is not None and grad_i is not None:
                        grad_r[:] = fr[:, 1:4, :]
                        grad_i[:] = fi[:, 1:4, :]
                    if hess_r is not None and hess_i is not None:
                        hess_r[:] = fr[:, 4:10, :]
                        hess_i[:] = fi[:, 4:10, :]
                    near_s = time.perf_counter() - tn0
                pot_out = pot_r + 1j * pot_i
                grad_out = None if pg == 1 else (grad_r + 1j * grad_i)  # type: ignore[operator]
                hess_out = None if pg < 3 else (hess_r + 1j * hess_i)  # type: ignore[operator]
                return (
                    pot_out,
                    grad_out,
                    hess_out,
                    (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, near_s),
                )
            if not skip_list1:
                tn0 = time.perf_counter()
                _run_list1_3d_helm_loopty(
                    tree, qr, qi, dr, di,
                    kr=kr, ki=ki, scale=sc, pg=pg,
                    pot_r=pot_r, pot_i=pot_i,
                    grad_r=grad_r, grad_i=grad_i,
                    hess_r=hess_r, hess_i=hess_i,
                )
                near_s = time.perf_counter() - tn0

            coeff_bytes = 4 * tree.n_boxes * nd * n_sh * 8
            if coeff_bytes > self.config.max_memory_bytes:
                raise MemoryError(
                    f"3D Helmholtz expansion buffers ({coeff_bytes} B) exceed "
                    f"max_memory_bytes={self.config.max_memory_bytes}"
                )
            mp_re = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)
            mp_im = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)
            loc_re = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)
            loc_im = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)

            tp0 = time.perf_counter()
            aot_lib.classical_ext_fmm3d_helm_p2m(
                order, nd, has_chg, has_dip, kr, ki, tree.root_extent,
                tree.n_leaves, tree.n_src,
                _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
                _i32(tree.src_start), _i32(tree.src_end),
                _f64(sx), _f64(sy), _f64(sz),
                _f64(qr), _f64(qi), _f64(dr), _f64(di),
                _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
                _i32(ox), _i32(cx_d), _f64(vx),
                _i32(oy), _i32(cy_d), _f64(vy),
                _i32(oz), _i32(cz_d), _f64(vz),
                mp_re, mp_im,
            )
            p2m_s = time.perf_counter() - tp0

            # 3D Helmholtz M2M via verified Loopty LIR-AOT Walsh-Hadamard kernel
            tm0 = time.perf_counter()
            sgn_tbl, wh_m2m, wh_l2l, par_mask = _helm3d_wh_tables(order)
            for lv in range(tree.max_depth - 1, 1, -1):
                b0, b1 = (
                    int(tree.level_box_starts[lv]),
                    int(tree.level_box_starts[lv + 1]),
                )
                if b1 <= b0:
                    continue
                act_p = [
                    bi
                    for bi in range(b0, b1)
                    if not tree.is_leaf[bi] and tree.src_end[bi] > tree.src_start[bi]
                ]
                if not act_p:
                    continue
                h_c = tree.root_extent / float(1 << (lv + 1))
                kh_c = self.helmholtz_k * h_c
                t_re, t_im = _build_octant_m2m_helm3d_cached(
                    order, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}")
                )
                n_ap = len(act_p)
                ch_r = np.zeros((n_ap, 8, nd, n_sh), dtype=np.float64)
                ch_i = np.zeros((n_ap, 8, nd, n_sh), dtype=np.float64)
                for idx_p, bi in enumerate(act_p):
                    for q_o in range(8):
                        ci = int(tree.children[bi, q_o])
                        if ci >= 0 and tree.src_end[ci] > tree.src_start[ci]:
                            ch_r[idx_p, q_o] = mp_re[ci]
                            ch_i[idx_p, q_o] = mp_im[ci]
                out_pr = np.zeros((n_ap, nd, n_sh), dtype=np.float64)
                out_pi = np.zeros((n_ap, nd, n_sh), dtype=np.float64)
                aot_lib.classical_fmm3d_helm_m2m_f64(
                    ch_r, ch_i, sgn_tbl, wh_m2m, par_mask,
                    _f64(t_re), _f64(t_im), out_pr, out_pi,
                )
                act_p_arr = np.asarray(act_p, dtype=np.intp)
                mp_re[act_p_arr] += out_pr
                mp_im[act_p_arr] += out_pi
            m2m_s = time.perf_counter() - tm0

            tml0 = time.perf_counter()
            for plan in self._cone_plans_3d:
                h_lv = tree.root_extent / float(1 << plan.level)
                inv_h = 1.0 / h_lv
                kh_lv = self.helmholtz_k * h_lv
                ops_h = _build_m2l_3d_helm_ops_cached(
                    order,
                    float(f"{kh_lv.real:.12g}"),
                    float(f"{kh_lv.imag:.12g}"),
                    self.tol,
                )
                for ax in range(3):
                    entry = plan.axes[ax]
                    if entry is None:
                        continue
                    act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
                    w_fwd = (
                        None
                        if ax == 0
                        else (ops_h.w_z2y if ax == 1 else ops_h.w_z2x)
                    )
                    w_bwd = (
                        None
                        if ax == 0
                        else (ops_h.w_y2z if ax == 1 else ops_h.w_x2z)
                    )
                    rc = aot_lib.classical_ext_fmm3d_helm_m2l_axis_pair(
                        ax, order, nd, inv_h,
                        ops_h.n_ch, ops_h.n_ch_even, ops_h.n_ch_odd, ops_h.n_lam,
                        ops_h.k_rad_even, ops_h.k_rad_odd, ops_h.mode_counts[ax],
                        int(act_s.size), int(act_t.size),
                        _i32(act_s), _i32(act_t),
                        _i32(ps), _i32(psi), _i32(pci),
                        _i32(ns_a), _i32(nsi), _i32(nci),
                        _f64(w_fwd), _f64(w_bwd), _i32(ops_h.deg_meta),
                        _f64(ops_h.rad_even_re), _f64(ops_h.rad_even_im), _i32(ops_h.rad_even_col),
                        _f64(ops_h.rad_odd_re), _f64(ops_h.rad_odd_im), _i32(ops_h.rad_odd_col),
                        _f64(ops_h.rad_e2l_re), _f64(ops_h.rad_e2l_im),
                        _i32(ops_h.sh_to_ch), _f64(ops_h.sh_z_par),
                        _i32(ops_h.ring_starts[ax]),
                        _f64(ops_h.az_even[ax]), _f64(ops_h.az_odd[ax]),
                        _f64(ops_h.az_w_re[ax]), _f64(ops_h.az_w_im[ax]),
                        _f64(ops_h.shift_pos_re[2 * ax]), _f64(ops_h.shift_pos_im[2 * ax]),
                        _f64(ops_h.shift_neg_re[2 * ax]), _f64(ops_h.shift_neg_im[2 * ax]),
                        _f64(ops_h.shift_pos_re[2 * ax + 1]), _f64(ops_h.shift_pos_im[2 * ax + 1]),
                        _f64(ops_h.shift_neg_re[2 * ax + 1]), _f64(ops_h.shift_neg_im[2 * ax + 1]),
                        mp_re, mp_im, loc_re, loc_im,
                    )
                    if rc != 0:
                        raise MemoryError(
                            "3D Helmholtz plane-wave M2L allocation failed"
                        )
            m2l_s = time.perf_counter() - tml0

            tl3_0 = time.perf_counter()
            if tree.list3_boxes.size > 0:
                aot_lib.classical_ext_fmm3d_helm_list3_m2p(
                    order, nd, has_chg, has_dip, pg, kr, ki, sc, tree.root_extent,
                    tree.n_leaves, tree.n_src, tree.n_tgt, l3_th,
                    _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
                    _i32(tree.src_start), _i32(tree.src_end),
                    _i32(tree.tgt_start), _i32(tree.tgt_end),
                    _i32(tree.list3_offsets), _i32(tree.list3_boxes),
                    _f64(sx), _f64(sy), _f64(sz), _f64(tx), _f64(ty), _f64(tz),
                    _f64(qr), _f64(qi), _f64(dr), _f64(di), mp_re, mp_im,
                    _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
                    _i32(ox), _i32(cx_d), _f64(vx),
                    _i32(oy), _i32(cy_d), _f64(vy),
                    _i32(oz), _i32(cz_d), _f64(vz),
                    pot_r, pot_i, _f64(grad_r), _f64(grad_i), _f64(hess_r), _f64(hess_i),
                )
            list3_s = time.perf_counter() - tl3_0

            tl4_0 = time.perf_counter()
            if tree.list4_boxes.size > 0:
                aot_lib.classical_ext_fmm3d_helm_list4_p2l(
                    order, nd, has_chg, has_dip, pg, kr, ki, sc, tree.root_extent,
                    tree.n_boxes, tree.n_src, tree.n_tgt, l4_th,
                    _i32(tree.level), _i32(tree.is_leaf), _f64(tree.centers),
                    _i32(tree.src_start), _i32(tree.src_end),
                    _i32(tree.tgt_start), _i32(tree.tgt_end),
                    _i32(tree.list4_offsets), _i32(tree.list4_boxes),
                    _f64(sx), _f64(sy), _f64(sz), _f64(tx), _f64(ty), _f64(tz),
                    _f64(qr), _f64(qi), _f64(dr), _f64(di),
                    _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
                    _i32(ox), _i32(cx_d), _f64(vx),
                    _i32(oy), _i32(cy_d), _f64(vy),
                    _i32(oz), _i32(cz_d), _f64(vz),
                    loc_re, loc_im,
                    pot_r, pot_i, _f64(grad_r), _f64(grad_i), _f64(hess_r), _f64(hess_i),
                )
            list4_s = time.perf_counter() - tl4_0

            # 3D Helmholtz L2L via verified Loopty LIR-AOT Walsh-Hadamard kernel
            tl2l_0 = time.perf_counter()
            for lv in range(2, tree.max_depth):
                b0, b1 = (
                    int(tree.level_box_starts[lv]),
                    int(tree.level_box_starts[lv + 1]),
                )
                if b1 <= b0:
                    continue
                act_p = [
                    bi
                    for bi in range(b0, b1)
                    if not tree.is_leaf[bi] and tree.tgt_end[bi] > tree.tgt_start[bi]
                ]
                if not act_p:
                    continue
                h_c = tree.root_extent / float(1 << (lv + 1))
                kh_c = self.helmholtz_k * h_c
                t_re, t_im = _build_octant_m2m_helm3d_cached(
                    order, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}")
                )
                n_ap = len(act_p)
                act_p_arr = np.asarray(act_p, dtype=np.intp)
                par_r = np.ascontiguousarray(loc_re[act_p_arr])
                par_i = np.ascontiguousarray(loc_im[act_p_arr])
                ch_r = np.zeros((n_ap, 8, nd, n_sh), dtype=np.float64)
                ch_i = np.zeros((n_ap, 8, nd, n_sh), dtype=np.float64)
                aot_lib.classical_fmm3d_helm_l2l_f64(
                    par_r, par_i, sgn_tbl, wh_l2l, par_mask,
                    _f64(t_re), _f64(t_im), ch_r, ch_i,
                )
                for idx_p, bi in enumerate(act_p):
                    for q_o in range(8):
                        ci = int(tree.children[bi, q_o])
                        if ci >= 0 and tree.tgt_end[ci] > tree.tgt_start[ci]:
                            loc_re[ci] += ch_r[idx_p, q_o]
                            loc_im[ci] += ch_i[idx_p, q_o]
            l2l_s = time.perf_counter() - tl2l_0

            tl2p_0 = time.perf_counter()
            aot_lib.classical_ext_fmm3d_helm_l2p(
                order, nd, pg, kr, ki, sc, tree.root_extent,
                tree.n_leaves, tree.n_tgt,
                _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
                _i32(tree.tgt_start), _i32(tree.tgt_end),
                _f64(tx), _f64(ty), _f64(tz),
                loc_re, loc_im,
                _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
                _i32(ox), _i32(cx_d), _f64(vx),
                _i32(oy), _i32(cy_d), _f64(vy),
                _i32(oz), _i32(cz_d), _f64(vz),
                pot_r, pot_i, _f64(grad_r), _f64(grad_i), _f64(hess_r), _f64(hess_i),
            )
            l2p_s = time.perf_counter() - tl2p_0
            pot_out = pot_r + 1j * pot_i
            grad_out = None if pg == 1 else (grad_r + 1j * grad_i)  # type: ignore[operator]
            hess_out = None if pg < 3 else (hess_r + 1j * hess_i)  # type: ignore[operator]
            return (
                pot_out,
                grad_out,
                hess_out,
                (p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s),
            )

        # 3D Laplace & 3D Yukawa (Loopty List-1 P2P + adaptive_native_fmm far-field)
        is_yuk = 1 if self.kappa > 0.0 else 0
        pot = np.zeros((nd, tree.n_tgt), dtype=np.float64)
        grad = np.zeros((nd, 3, tree.n_tgt), dtype=np.float64) if pg >= 2 else None
        hess = np.zeros((nd, 6, tree.n_tgt), dtype=np.float64) if pg == 3 else None

        near_s = 0.0
        if not skip_list1:
            tn0 = time.perf_counter()
            _run_list1_3d_real_loopty(
                tree, q_soa, d_soa,
                is_yukawa=bool(is_yuk), kappa=self.kappa, scale=sc, pg=pg,
                pot=pot, grad=grad, hess=hess,
            )
            near_s = time.perf_counter() - tn0

        coeff_bytes = 2 * tree.n_boxes * nd * n_sh * 8
        if coeff_bytes > self.config.max_memory_bytes:
            raise MemoryError(
                f"3D expansion buffers ({coeff_bytes} B) exceed "
                f"max_memory_bytes={self.config.max_memory_bytes}"
            )
        mp = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)
        loc = np.zeros((tree.n_boxes, nd, n_sh), dtype=np.float64)
        ws = self._get_fmm3d_far_workspace(order, nd)

        tp0 = time.perf_counter()
        aot_lib.classical_ext_fmm3d_p2m_real(
            order, nd, has_chg, has_dip, self.kappa, tree.root_extent,
            tree.n_leaves, tree.n_src,
            _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
            _i32(tree.src_start), _i32(tree.src_end),
            _f64(sx), _f64(sy), _f64(sz),
            _f64(q_soa), _f64(d_soa),
            _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
            _i32(ox), _i32(cx_d), _f64(vx),
            _i32(oy), _i32(cy_d), _f64(vy),
            _i32(oz), _i32(cz_d), _f64(vz),
            mp,
        )
        p2m_s = time.perf_counter() - tp0

        tm0 = time.perf_counter()
        if ws["m2m_levels"]:
            mp_d = ws["mp_d"]
            mp_src = ws["mp_src"]
            for d in range(nd):
                mp_d[:] = mp[:, d, :]
                for b_m2m in ws["m2m_levels"]:
                    mp_src[:] = mp_d
                    b_m2m()
                mp[:, d, :] = mp_d
        m2m_s = time.perf_counter() - tm0

        tml0 = time.perf_counter()
        for step in ws["m2l_steps"]:
            n_bt_s_per_d = step["n_bt_s_per_d"]
            n_bt_s = step["n_bt_s"]
            m_pad = step["m_pad"]
            if m_pad is not None:
                m_pad[: step["n_act_s"]] = mp[step["act_s"]]
                m_src_blk = m_pad
            else:
                m_src_blk = mp[step["act_s"]]
            step["m_sub"][:] = (
                m_src_blk.reshape(n_bt_s_per_d, 4, nd, n_sh)
                .transpose(2, 0, 3, 1)
                .reshape(n_bt_s, n_sh, 4)
            )
            if step["b_wrot_fwd"] is not None:
                step["b_wrot_fwd"]()
            step["b_m2e"]()
            inv_h_f = step["inv_h"]
            for ch_step in step["chunks"]:
                ch_step["b_e2e"]()
                ch_step["b_e2l"]()
                if ch_step["b_wrot_bwd"] is not None:
                    ch_step["b_wrot_bwd"]()
                out_unpacked = (
                    ch_step["out_buf"]
                    .reshape(nd, ch_step["n_bt_t_per_d"], n_sh, 4)
                    .transpose(1, 3, 0, 2)
                    .reshape(ch_step["nt_c_pad"], nd, n_sh)[: ch_step["nt_c"]]
                )
                loc[ch_step["act_t"]] += inv_h_f * out_unpacked
        m2l_s = time.perf_counter() - tml0

        tl3_0 = time.perf_counter()
        if tree.list3_boxes.size > 0:
            aot_lib.classical_ext_fmm3d_list3_m2p_real(
                order, nd, has_chg, has_dip, pg, self.kappa, sc, tree.root_extent,
                tree.n_leaves, tree.n_src, tree.n_tgt, l3_th,
                _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
                _i32(tree.src_start), _i32(tree.src_end),
                _i32(tree.tgt_start), _i32(tree.tgt_end),
                _i32(tree.list3_offsets), _i32(tree.list3_boxes),
                _f64(sx), _f64(sy), _f64(sz), _f64(tx), _f64(ty), _f64(tz),
                _f64(q_soa), _f64(d_soa), mp,
                _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
                _i32(ox), _i32(cx_d), _f64(vx),
                _i32(oy), _i32(cy_d), _f64(vy),
                _i32(oz), _i32(cz_d), _f64(vz),
                pot, _f64(grad), _f64(hess),
            )
        list3_s = time.perf_counter() - tl3_0

        tl4_0 = time.perf_counter()
        if tree.list4_boxes.size > 0:
            aot_lib.classical_ext_fmm3d_list4_p2l_real(
                order, nd, has_chg, has_dip, pg, self.kappa, sc, tree.root_extent,
                tree.n_boxes, tree.n_src, tree.n_tgt, l4_th,
                _i32(tree.level), _i32(tree.is_leaf), _f64(tree.centers),
                _i32(tree.src_start), _i32(tree.src_end),
                _i32(tree.tgt_start), _i32(tree.tgt_end),
                _i32(tree.list4_offsets), _i32(tree.list4_boxes),
                _f64(sx), _f64(sy), _f64(sz), _f64(tx), _f64(ty), _f64(tz),
                _f64(q_soa), _f64(d_soa),
                _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
                _i32(ox), _i32(cx_d), _f64(vx),
                _i32(oy), _i32(cy_d), _f64(vy),
                _i32(oz), _i32(cz_d), _f64(vz),
                loc, pot, _f64(grad), _f64(hess),
            )
        list4_s = time.perf_counter() - tl4_0

        tl2l_0 = time.perf_counter()
        if ws["l2l_levels"]:
            loc_d = ws["loc_d"]
            for d in range(nd):
                loc_d[:] = loc[:, d, :]
                for valid_c, has_tgt, ch_out, b_l2l in ws["l2l_levels"]:
                    b_l2l()
                    loc_d[valid_c] += ch_out[has_tgt]
                loc[:, d, :] = loc_d
        l2l_s = time.perf_counter() - tl2l_0

        tl2p_0 = time.perf_counter()
        aot_lib.classical_ext_fmm3d_l2p_real(
            order, nd, pg, self.kappa, sc, tree.root_extent,
            tree.n_leaves, tree.n_tgt,
            _i32(tree.leaf_boxes), _i32(tree.level), _f64(tree.centers),
            _i32(tree.tgt_start), _i32(tree.tgt_end),
            _f64(tx), _f64(ty), _f64(tz), loc,
            _f64(a_nm), _f64(b_nm), _f64(sec_c), _f64(sub_c),
            _i32(ox), _i32(cx_d), _f64(vx),
            _i32(oy), _i32(cy_d), _f64(vy),
            _i32(oz), _i32(cz_d), _f64(vz),
            pot, _f64(grad), _f64(hess),
        )
        l2p_s = time.perf_counter() - tl2p_0
        return (
            pot,
            grad,
            hess,
            (p2m_s, m2m_s, m2l_s, list3_s, list4_s, l2l_s, l2p_s, near_s),
        )


def classical_fmm_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    charges: Any | None = None,
    dipoles: Any | None = None,
    kernel: AdaptiveKernelKind = "laplace",
    tol: float = 1.0e-6,
    kappa: float = 0.0,
    helmholtz_k: complex = 0.0,
    normalization: KernelNormalization = "green",
    pg: int = 1,
    config: AdaptiveTreeConfig | None = None,
    layout: PointsLayout = "auto",
) -> ClassicalScalarFMMResult:
    """One-shot convenience wrapper around :class:`AdaptiveClassicalFMM`."""
    fmm = AdaptiveClassicalFMM(
        sources,
        targets,
        kernel=kernel,
        tol=tol,
        kappa=kappa,
        helmholtz_k=helmholtz_k,
        normalization=normalization,
        config=config,
        layout=layout,
    )
    return fmm.evaluate(charges=charges, dipoles=dipoles, pg=pg)


def classical_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    charges: Any | None = None,
    dipoles: Any | None = None,
    kernel: AdaptiveKernelKind = "laplace",
    kappa: float = 0.0,
    helmholtz_k: complex = 0.0,
    normalization: KernelNormalization = "green",
    pg: int = 1,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Evaluate exact direct pairwise summation for ``pg in {1, 2, 3}``.

    Supports 2D & 3D Laplace, Yukawa, and Helmholtz (real and complex
    :math:`\\operatorname{Im} k \\ge 0`) via compiled C99+OpenMP or pure
    NumPy/SciPy.
    """
    if pg not in (1, 2, 3):
        raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
    src_arr, dim = _normalize_points(sources, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=dim, layout=layout, name="targets")[0]
    )
    is_cplx = kernel == "helmholtz"
    q_in, d_in, nd, squeezed = _normalize_densities(
        dim, int(src_arr.shape[1]), charges, dipoles, is_complex=is_cplx
    )
    scale = _kernel_scale_classical(dim, kernel, normalization)
    resolved = _resolve_backend(backend)
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])

    if resolved == "numpy":
        pot, grad, hess = _direct_scalar_numpy(
            dim,
            src_arr,
            tgt_arr,
            q_in,
            d_in,
            kernel=kernel,
            kappa=float(kappa),
            helmholtz_k=complex(helmholtz_k),
            scale=scale,
            pg=pg,
        )
    else:
        aot_lib = _get_classical_aot_lib()
        has_chg = 1 if q_in is not None else 0
        has_dip = 1 if d_in is not None else 0
        if dim == 2:
            sx = np.ascontiguousarray(src_arr[0], dtype=np.float64)
            sy = np.ascontiguousarray(src_arr[1], dtype=np.float64)
            tx = np.ascontiguousarray(tgt_arr[0], dtype=np.float64)
            ty = np.ascontiguousarray(tgt_arr[1], dtype=np.float64)
            if is_cplx:
                k_c = complex(helmholtz_k)
                qr = None if q_in is None else np.ascontiguousarray(np.real(q_in), dtype=np.float64)
                qi = None if q_in is None else np.ascontiguousarray(np.imag(q_in), dtype=np.float64)
                dr = None if d_in is None else np.ascontiguousarray(np.real(d_in), dtype=np.float64)
                di = None if d_in is None else np.ascontiguousarray(np.imag(d_in), dtype=np.float64)
                pr = np.zeros((nd, n_tgt), dtype=np.float64)
                pi = np.zeros((nd, n_tgt), dtype=np.float64)
                gr = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
                gi = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
                hr = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
                hi = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
                aot_lib.classical_ext_direct_2d_helm(
                    nd, has_chg, has_dip, pg,
                    float(k_c.real), float(k_c.imag),
                    float(scale.real), float(scale.imag),
                    n_src, n_tgt,
                    sx, sy, tx, ty,
                    _f64(qr), _f64(qi), _f64(dr), _f64(di),
                    pr, pi, _f64(gr), _f64(gi), _f64(hr), _f64(hi),
                )
                pot = pr + 1j * pi
                grad = None if pg == 1 else (gr + 1j * gi)  # type: ignore[operator]
                hess = None if pg < 3 else (hr + 1j * hi)  # type: ignore[operator]
            elif kernel == "laplace":
                pot = np.zeros((nd, n_tgt), dtype=np.float64)
                grad = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
                hess = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
                if n_src > 0 and n_tgt > 0:
                    (tx_t, ty_t), n_tt = _pad_targets_w4(tgt_arr, 2)
                    src_den = np.zeros((nd, 3, n_src), dtype=np.float64)
                    if q_in is not None:
                        src_den[:, 0, :] = q_in
                    if d_in is not None:
                        src_den[:, 1, :] = d_in[:, 0, :]
                        src_den[:, 2, :] = d_in[:, 1, :]
                    out_t = np.zeros((nd, 6, n_tt, _P2P_W), dtype=np.float64)
                    aot_lib.classical_direct_2d_lap_pg3_f64(
                        tx_t, ty_t, sx, sy, src_den, float(scale.real), out_t
                    )
                    flat = out_t.reshape(nd, 6, n_tt * _P2P_W)[:, :, :n_tgt]
                    pot[:] = flat[:, 0, :]
                    if grad is not None:
                        grad[:] = flat[:, 1:3, :]
                    if hess is not None:
                        hess[:] = flat[:, 3:6, :]
            else:
                pot = np.zeros((nd, n_tgt), dtype=np.float64)
                grad = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
                hess = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
                aot_lib.classical_ext_direct_2d_yukawa(
                    1, nd, has_chg, has_dip, pg, float(kappa), float(scale.real),
                    n_src, n_tgt, sx, sy, tx, ty,
                    _f64(q_in), _f64(d_in), pot, _f64(grad), _f64(hess),
                )
        else:
            sx = np.ascontiguousarray(src_arr[0], dtype=np.float64)
            sy = np.ascontiguousarray(src_arr[1], dtype=np.float64)
            sz = np.ascontiguousarray(src_arr[2], dtype=np.float64)
            if is_cplx:
                k_c = complex(helmholtz_k)
                pot = np.zeros((nd, n_tgt), dtype=np.complex128)
                grad = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if pg >= 2 else None
                hess = np.zeros((nd, 6, n_tgt), dtype=np.complex128) if pg == 3 else None
                if n_src > 0 and n_tgt > 0:
                    (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tgt_arr, 3)
                    den_r = np.zeros((nd, 4, n_src), dtype=np.float64)
                    den_i = np.zeros((nd, 4, n_src), dtype=np.float64)
                    if q_in is not None:
                        den_r[:, 0, :] = np.real(q_in)
                        den_i[:, 0, :] = np.imag(q_in)
                    if d_in is not None:
                        den_r[:, 1:4, :] = np.real(d_in)
                        den_i[:, 1:4, :] = np.imag(d_in)
                    out_r = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
                    out_i = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
                    aot_lib.classical_direct_3d_helm_all_pg3_f64(
                        tx_t, ty_t, tz_t, sx, sy, sz, den_r, den_i,
                        float(k_c.real), float(k_c.imag), float(scale.real),
                        out_r, out_i,
                    )
                    fr = out_r.reshape(nd, 10, n_tt * _P2P_W)[:, :, :n_tgt]
                    fi = out_i.reshape(nd, 10, n_tt * _P2P_W)[:, :, :n_tgt]
                    pot[:] = fr[:, 0, :] + 1j * fi[:, 0, :]
                    if grad is not None:
                        grad[:] = fr[:, 1:4, :] + 1j * fi[:, 1:4, :]
                    if hess is not None:
                        hess[:] = fr[:, 4:10, :] + 1j * fi[:, 4:10, :]
            else:
                pot = np.zeros((nd, n_tgt), dtype=np.float64)
                grad = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg >= 2 else None
                hess = np.zeros((nd, 6, n_tgt), dtype=np.float64) if pg == 3 else None
                if n_src > 0 and n_tgt > 0:
                    (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tgt_arr, 3)
                    src_den = np.zeros((nd, 4, n_src), dtype=np.float64)
                    if q_in is not None:
                        src_den[:, 0, :] = q_in
                    if d_in is not None:
                        src_den[:, 1:4, :] = d_in
                    out_t = np.zeros((nd, 10, n_tt, _P2P_W), dtype=np.float64)
                    fn = (
                        aot_lib.classical_direct_3d_yuk_all_pg3_f64
                        if kernel == "yukawa"
                        else aot_lib.classical_direct_3d_lap_all_pg3_f64
                    )
                    fn_kwargs: dict[str, Any] = {
                        "tx": tx_t,
                        "ty": ty_t,
                        "tz": tz_t,
                        "sx": sx,
                        "sy": sy,
                        "sz": sz,
                        "src_den": src_den,
                        "scale": float(scale.real),
                        "out": out_t,
                    }
                    if kernel == "yukawa":
                        fn_kwargs["kappa"] = float(kappa)
                    fn(**fn_kwargs)
                    flat = out_t.reshape(nd, 10, n_tt * _P2P_W)[:, :, :n_tgt]
                    pot[:] = flat[:, 0, :]
                    if grad is not None:
                        grad[:] = flat[:, 1:4, :]
                    if hess is not None:
                        hess[:] = flat[:, 4:10, :]
    if squeezed:
        pot = pot[0]
        if grad is not None:
            grad = grad[0]
        if hess is not None:
            hess = hess[0]
    return pot, grad, hess


# ---------------------------------------------------------------------------
# 7. Helper Normalizers for Composite Vector / Tensor Densities
# ---------------------------------------------------------------------------


def _norm_vec_field(
    arr: Any | None, dim: int, n_src: int, *, is_complex: bool, name: str
) -> tuple[np.ndarray | None, int | None, bool]:
    """Normalize a vector field to shape ``(nd, dim, n_src)``."""
    if arr is None:
        return None, None, True
    dt = np.complex128 if is_complex else np.float64
    a = np.asarray(arr, dtype=dt)
    if a.ndim == 2:
        if a.shape == (dim, n_src):
            return np.ascontiguousarray(a[None, :, :]), 1, True
        if a.shape == (n_src, dim) and n_src != dim:
            return np.ascontiguousarray(a.T[None, :, :]), 1, True
        raise ValueError(f"{name} must have shape ({dim}, {n_src}), got {a.shape}")
    if a.ndim == 3 and a.shape[1] == dim and a.shape[2] == n_src:
        return np.ascontiguousarray(a), int(a.shape[0]), False
    raise ValueError(
        f"{name} must have shape ({dim}, {n_src}) or (nd, {dim}, {n_src}), got {a.shape}"
    )


def _norm_scalar_field(
    arr: Any | None, n_src: int, *, is_complex: bool, name: str
) -> tuple[np.ndarray | None, int | None, bool]:
    """Normalize a scalar field to shape ``(nd, n_src)``."""
    if arr is None:
        return None, None, True
    dt = np.complex128 if is_complex else np.float64
    a = np.asarray(arr, dtype=dt)
    if a.ndim == 1 and a.shape[0] == n_src:
        return np.ascontiguousarray(a[None, :]), 1, True
    if a.ndim == 2 and a.shape[1] == n_src:
        return np.ascontiguousarray(a), int(a.shape[0]), False
    raise ValueError(
        f"{name} must have shape ({n_src},) or (nd, {n_src}), got {a.shape}"
    )


def _check_nd_consistency(
    entries: list[tuple[np.ndarray | None, int | None, bool]],
) -> tuple[int, bool]:
    """Verify all present inputs agree on ``nd`` and return ``(nd, squeezed)``."""
    nd_val: int | None = None
    squeezed = True
    for arr, nd_i, sq_i in entries:
        if arr is None:
            continue
        assert nd_i is not None
        if nd_val is None:
            nd_val = nd_i
            squeezed = sq_i
        else:
            if nd_i != nd_val:
                raise ValueError(
                    f"inconsistent nd across inputs: {nd_val} vs {nd_i}"
                )
            squeezed = squeezed and sq_i
    if nd_val is None:
        raise ValueError("at least one source density array must be provided")
    return nd_val, squeezed


# ---------------------------------------------------------------------------
# 8. Pillar 2: AdaptiveStokes3DFMM (FMM3D stfmm3d Parity)
# ---------------------------------------------------------------------------


def _direct_stokes3d_numpy(
    src: np.ndarray,
    tgt: np.ndarray,
    forces: np.ndarray | None,
    doublets: np.ndarray | None,
    normals: np.ndarray | None,
    *,
    visc: float,
    pg: int,
    want_p: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 3D Stokeslet + Stresslet direct summation."""
    n_tgt = int(tgt.shape[1])
    nd = int(forces.shape[0]) if forces is not None else int(doublets.shape[0])  # type: ignore[union-attr]
    vel = np.zeros((nd, 3, n_tgt), dtype=np.float64)
    pres = np.zeros((nd, n_tgt), dtype=np.float64) if want_p else None
    grad = np.zeros((nd, 3, 3, n_tgt), dtype=np.float64) if pg == 2 else None
    c_f = 1.0 / (8.0 * math.pi * visc)
    c_fp = _INV_4PI
    c_s = 3.0 * _INV_4PI
    c_sp = visc * _INV_2PI

    chunk = 128
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        rx = tgt[0, i0:i1, None] - src[0, None, :]
        ry = tgt[1, i0:i1, None] - src[1, None, :]
        rz = tgt[2, i0:i1, None] - src[2, None, :]
        r2 = rx * rx + ry * ry + rz * rz
        mask = r2 > 0.0
        sr2 = np.where(mask, r2, 1.0)
        ir = np.where(mask, 1.0 / np.sqrt(sr2), 0.0)
        ir2 = ir * ir
        ir3 = ir2 * ir
        ir5 = ir3 * ir2
        ir7 = ir5 * ir2
        rv = (rx, ry, rz)

        if forces is not None:
            for d in range(nd):
                f = forces[d]
                rdots = rx * f[0, None, :] + ry * f[1, None, :] + rz * f[2, None, :]
                rdots_ir3 = rdots * ir3
                for j in range(3):
                    vel[d, j, i0:i1] += c_f * (
                        ir @ f[j] + np.sum(rdots_ir3 * rv[j], axis=1)
                    )
                if pres is not None:
                    pres[d, i0:i1] += c_fp * np.sum(rdots_ir3, axis=1)
                if grad is not None:
                    t5 = -3.0 * rdots * ir5
                    for a in range(3):
                        for b in range(3):
                            mat = (
                                (-f[b, None, :] * rv[a] + f[a, None, :] * rv[b])
                                * ir3
                                + (rdots_ir3 if a == b else 0.0)
                                + t5 * rv[a] * rv[b]
                            )
                            grad[d, a, b, i0:i1] += c_f * np.sum(mat, axis=1)
        if doublets is not None and normals is not None:
            for d in range(nd):
                m = doublets[d]
                n = normals[d]
                a_dot = rx * m[0, None, :] + ry * m[1, None, :] + rz * m[2, None, :]
                b_dot = rx * n[0, None, :] + ry * n[1, None, :] + rz * n[2, None, :]
                ab = a_dot * b_dot
                ab_ir5 = ab * ir5
                for j in range(3):
                    vel[d, j, i0:i1] += c_s * np.sum(ab_ir5 * rv[j], axis=1)
                if pres is not None:
                    mdn = np.sum(m * n, axis=0)
                    pres[d, i0:i1] += c_sp * (
                        -ir3 @ mdn + 3.0 * np.sum(ab_ir5, axis=1)
                    )
                if grad is not None:
                    t7 = -5.0 * ab * ir7
                    for a in range(3):
                        wa = m[a, None, :] * b_dot + n[a, None, :] * a_dot
                        for b in range(3):
                            mat = (
                                wa * rv[b] + (ab if a == b else 0.0)
                            ) * ir5 + t7 * rv[a] * rv[b]
                            grad[d, a, b, i0:i1] += c_s * np.sum(mat, axis=1)
    return vel, pres, grad


class AdaptiveStokes3DFMM:
    """Compiled C99+OpenMP 3D Stokes FMM (FMM3D ``stfmm3d`` parity).

    Evaluates 3D Stokeslet and Type-I Stresslet potentials, pressures, and
    velocity gradients using the exact 4-scalar 3D Laplace harmonic
    decomposition on a single shared adaptive octree plus fused C99+OpenMP
    List-1 near-field P2P.

    Parameters
    ----------
    sources:
        Source coordinates of shape ``(3, N_s)`` or ``(N_s, 3)``.
    targets:
        Optional target coordinates of shape ``(3, N_t)`` or ``(N_t, 3)``.
    tol:
        Target relative tolerance in ``(0, 0.1]``.
    viscosity:
        Positive dynamic viscosity :math:`\\mu` (default ``1.0``, matching
        FMM3D ``stfmm3d``).
    config:
        Optional :class:`~volumential.tree.adaptive.AdaptiveTreeConfig`.
    layout:
        Coordinate layout selector.
    """

    def __init__(
        self,
        sources: Any,
        targets: Any | None = None,
        *,
        tol: float = 1.0e-6,
        viscosity: float = 1.0,
        config: AdaptiveTreeConfig | None = None,
        layout: PointsLayout = "auto",
    ) -> None:
        if not math.isfinite(float(viscosity)) or float(viscosity) <= 0.0:
            raise ValueError(f"viscosity must be positive, got {viscosity!r}")
        self.viscosity: float = float(viscosity)
        self._lap_fmm = AdaptiveClassicalFMM(
            sources,
            targets,
            kernel="laplace",
            tol=tol,
            normalization="green",
            config=config,
            layout=layout,
        )
        if self._lap_fmm.dim != 3:
            raise ValueError(
                f"AdaptiveStokes3DFMM requires 3D points, got dim={self._lap_fmm.dim}"
            )
        self.tree: AdaptiveTree = self._lap_fmm.tree
        self.tol: float = self._lap_fmm.tol
        self.backend: Literal["c", "numpy"] = self._lap_fmm.backend

    def evaluate(
        self,
        forces: Any | None = None,
        doublets: Any | None = None,
        normals: Any | None = None,
        *,
        pg: int = 1,
        include_pressure: bool = True,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> StokesFMMResult:
        """Evaluate velocity, optional pressure, and optional velocity gradient.

        Parameters
        ----------
        forces:
            Optional Stokeslet force vectors of shape ``(3, N_s)`` or
            ``(nd, 3, N_s)``.
        doublets:
            Optional Stresslet strength vectors of shape ``(3, N_s)`` or
            ``(nd, 3, N_s)``. Must be paired with *normals*.
        normals:
            Optional Stresslet orientation/normal vectors of shape ``(3, N_s)``
            or ``(nd, 3, N_s)``.
        pg:
            ``1`` for velocity (+ optional pressure), ``2`` for velocity,
            pressure, and ``(3, 3)`` velocity gradient tensor
            (``grad[..., i, j, :] = du_j / dx_i``).
        include_pressure:
            Whether to return the scalar pressure field when ``pg == 1``
            (always returned when ``pg == 2``).
        list3_p2p_threshold:
            Optional List-3 P2P threshold forwarded to the scalar Laplace engine.
        list4_p2p_threshold:
            Optional List-4 P2P threshold forwarded to the scalar Laplace engine.

        Returns
        -------
        StokesFMMResult
            Velocity, pressure, velocity gradient, and stage timings.
        """
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")
        if (doublets is None) != (normals is None):
            raise ValueError(
                "doublets and normals must both be provided or both be None"
            )

        t0 = time.perf_counter()
        tree = self.tree
        f_in, nd_f, sq_f = _norm_vec_field(
            forces, 3, tree.n_src, is_complex=False, name="forces"
        )
        m_in, nd_m, sq_m = _norm_vec_field(
            doublets, 3, tree.n_src, is_complex=False, name="doublets"
        )
        n_in, nd_n, sq_n = _norm_vec_field(
            normals, 3, tree.n_src, is_complex=False, name="normals"
        )
        nd, squeezed = _check_nd_consistency(
            [(f_in, nd_f, sq_f), (m_in, nd_m, sq_m), (n_in, nd_n, sq_n)]
        )
        want_p = bool(include_pressure or pg == 2)

        f_soa = (
            None if f_in is None else np.ascontiguousarray(f_in[:, :, tree.src_perm])
        )
        m_soa = (
            None if m_in is None else np.ascontiguousarray(m_in[:, :, tree.src_perm])
        )
        n_soa = (
            None if n_in is None else np.ascontiguousarray(n_in[:, :, tree.src_perm])
        )

        # Shifted coordinates relative to root center for roundoff-free far-field
        c0 = tree.root_center
        y0 = tree.src_soa - c0[:, None]
        x0 = tree.tgt_soa - c0[:, None]

        # Pack 4*nd Laplace densities in SoA order
        q_lap = (
            np.zeros((nd, 4, tree.n_src), dtype=np.float64)
            if f_soa is not None
            else None
        )
        d_lap = (
            np.zeros((nd, 4, 3, tree.n_src), dtype=np.float64)
            if m_soa is not None
            else None
        )
        inv_mu = 1.0 / self.viscosity

        if f_soa is not None:
            assert q_lap is not None
            fs = (0.5 * inv_mu) * f_soa
            q_lap[:, 0:3, :] = fs
            q_lap[:, 3, :] = np.sum(fs * y0[None, :, :], axis=1)

        if m_soa is not None and n_soa is not None:
            assert d_lap is not None
            for l_i in range(3):
                for k_i in range(3):
                    d_lap[:, l_i, k_i, :] = 0.5 * (
                        m_soa[:, l_i, :] * n_soa[:, k_i, :]
                        + n_soa[:, l_i, :] * m_soa[:, k_i, :]
                    )
            my = np.sum(m_soa * y0[None, :, :], axis=1)
            ny = np.sum(n_soa * y0[None, :, :], axis=1)
            for k_i in range(3):
                d_lap[:, 3, k_i, :] = 0.5 * (
                    m_soa[:, k_i, :] * ny + n_soa[:, k_i, :] * my
                )

        q_flat = None if q_lap is None else q_lap.reshape(4 * nd, tree.n_src)
        d_flat = None if d_lap is None else d_lap.reshape(4 * nd, 3, tree.n_src)

        # Far-field Lists 2, 3, 4 via single 4*nd batched 3D Laplace call
        extra_ord = (
            (2 if pg == 2 else 1) if m_soa is not None else (1 if pg == 2 else 0)
        )
        lap_res = self._lap_fmm.evaluate(
            charges=q_flat,
            dipoles=d_flat,
            pg=pg + 1,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
            skip_list1=True,
            _pre_permuted=True,
            _extra_order=extra_ord,
        )
        pot_l = lap_res.pot.reshape(nd, 4, tree.n_tgt)
        assert lap_res.grad is not None
        grad_l = lap_res.grad.reshape(nd, 4, 3, tree.n_tgt)

        # Unpack far-field into vel, pressure, grad_u (in SoA target order)
        vel_soa = (
            pot_l[:, 0:3, :]
            - np.einsum("kn,dkin->din", x0, grad_l[:, 0:3, :, :])
            + grad_l[:, 3, :, :]
        )
        vel_soa = np.ascontiguousarray(vel_soa, dtype=np.float64)
        pres_soa = (
            np.ascontiguousarray(
                (-2.0 * self.viscosity)
                * (grad_l[:, 0, 0, :] + grad_l[:, 1, 1, :] + grad_l[:, 2, 2, :]),
                dtype=np.float64,
            )
            if want_p
            else None
        )
        grad_soa: np.ndarray | None = None
        if pg == 2:
            assert lap_res.hess is not None
            hl = lap_res.hess.reshape(nd, 4, 6, tree.n_tgt)
            # Symmetric 3x3 Hessian index map from [xx, xy, xz, yy, yz, zz]
            h_idx = ((0, 1, 2), (1, 3, 4), (2, 4, 5))
            g_arr = np.empty((nd, 3, 3, tree.n_tgt), dtype=np.float64)
            for i in range(3):
                for j in range(3):
                    hi = h_idx[i][j]
                    g_arr[:, i, j, :] = (
                        grad_l[:, j, i, :]
                        - grad_l[:, i, j, :]
                        - (
                            x0[0][None, :] * hl[:, 0, hi, :]
                            + x0[1][None, :] * hl[:, 1, hi, :]
                            + x0[2][None, :] * hl[:, 2, hi, :]
                        )
                        + hl[:, 3, hi, :]
                    )
            grad_soa = g_arr

        # Fused List-1 P2P directly via pre-bound Loopty Native-C (or NumPy fallback)
        tn0 = time.perf_counter()
        if self.backend == "c":
            plan = _get_list1_tile_plan(tree)
            if plan.has_pairs:
                assert plan.tz is not None and plan.sz is not None
                entries: list[tuple[int, np.ndarray]] = []
                if f_soa is not None:
                    for ax in range(3):
                        entries.append((ax, f_soa[:, ax, :]))
                if m_soa is not None and n_soa is not None:
                    for ax in range(3):
                        entries.append((3 + ax, m_soa[:, ax, :]))
                        entries.append((6 + ax, n_soa[:, ax, :]))
                c_f = 1.0 / (8.0 * math.pi * self.viscosity)
                c_fp = _INV_4PI
                c_s = 3.0 * _INV_4PI
                c_sp = self.viscosity * _INV_2PI
                bkey = ("list1_stokes3d", nd, c_f, c_fp, c_s, c_sp)
                cached = plan.bound_cache.get(bkey)
                if cached is None:
                    src_den = np.zeros((nd, 9, plan.n_st, _P2P_W), dtype=np.float64)
                    out_t = np.zeros((nd, 13, plan.n_tt, _P2P_W), dtype=np.float64)
                    kern = _get_classical_native_kernel(
                        "list1_stokes3d",
                        has_f=True,
                        has_s=True,
                        pg=2,
                        want_p=True,
                        parallel=plan.n_tt >= 32,
                    )
                    bound = kern.bind(
                        tx=plan.tx, ty=plan.ty, tz=plan.tz,
                        sx=plan.sx, sy=plan.sy, sz=plan.sz,
                        src_den=src_den, nbr_tile=plan.nbr_tiles_rows,
                        c_f=c_f, c_fp=c_fp, c_s=c_s, c_sp=c_sp, out=out_t,
                    )
                    cached = (src_den, out_t, bound)
                    plan.bound_cache[bkey] = cached
                src_den, out_t, bound = cached
                _pack_src_tiles_into(plan, src_den, entries)
                out_t.fill(0.0)
                bound()
                flat = out_t.reshape(nd, 13, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                vel_soa += flat[:, 0:3, :]
                if pres_soa is not None:
                    pres_soa += flat[:, 3, :]
                if grad_soa is not None:
                    grad_soa += flat[:, 4:13, :].reshape(nd, 3, 3, tree.n_tgt)
        else:
            for b in tree.leaf_boxes:
                bi = int(b)
                t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
                if t1_b <= t0_b:
                    continue
                for ki in range(
                    int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
                ):
                    sb = int(tree.list1_boxes[ki])
                    s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                    if s1 <= s0:
                        continue
                    vb, pb, gb = _direct_stokes3d_numpy(
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if f_soa is None else f_soa[:, :, s0:s1],
                        None if m_soa is None else m_soa[:, :, s0:s1],
                        None if n_soa is None else n_soa[:, :, s0:s1],
                        visc=self.viscosity,
                        pg=pg,
                        want_p=want_p,
                    )
                    vel_soa[:, :, t0_b:t1_b] += vb
                    if pres_soa is not None and pb is not None:
                        pres_soa[:, t0_b:t1_b] += pb
                    if grad_soa is not None and gb is not None:
                        grad_soa[:, :, :, t0_b:t1_b] += gb
        near_s = time.perf_counter() - tn0

        vel_out = np.ascontiguousarray(vel_soa[:, :, tree.tgt_inv_perm])
        pres_out = (
            None
            if pres_soa is None
            else np.ascontiguousarray(pres_soa[:, tree.tgt_inv_perm])
        )
        grad_out = (
            None
            if grad_soa is None
            else np.ascontiguousarray(grad_soa[:, :, :, tree.tgt_inv_perm])
        )
        if squeezed:
            vel_out = vel_out[0]
            if pres_out is not None:
                pres_out = pres_out[0]
            if grad_out is not None:
                grad_out = grad_out[0]

        lt = lap_res.timing
        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=lt.p2m_s,
            m2m_s=lt.m2m_s,
            m2l_s=lt.m2l_s,
            list3_s=lt.list3_s,
            list4_s=lt.list4_s,
            l2l_s=lt.l2l_s,
            l2p_s=lt.l2p_s,
            near_list1_s=near_s,
            far_list234_s=lt.far_list234_s,
            total_s=time.perf_counter() - t0,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=lt.order,
            backend=self.backend,
        )
        return StokesFMMResult(
            vel=vel_out, pressure=pres_out, grad=grad_out, timing=timing
        )


def stokes3d_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    forces: Any | None = None,
    doublets: Any | None = None,
    normals: Any | None = None,
    pg: int = 1,
    include_pressure: bool = True,
    viscosity: float = 1.0,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 3D Stokeslet + Stresslet evaluation."""
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    if (doublets is None) != (normals is None):
        raise ValueError(
            "doublets and normals must both be provided or both be None"
        )
    src_arr, _dim = _normalize_points(sources, dim=3, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=3, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    f_in, nd_f, sq_f = _norm_vec_field(
        forces, 3, n_src, is_complex=False, name="forces"
    )
    m_in, nd_m, sq_m = _norm_vec_field(
        doublets, 3, n_src, is_complex=False, name="doublets"
    )
    n_in, nd_n, sq_n = _norm_vec_field(
        normals, 3, n_src, is_complex=False, name="normals"
    )
    nd, squeezed = _check_nd_consistency(
        [(f_in, nd_f, sq_f), (m_in, nd_m, sq_m), (n_in, nd_n, sq_n)]
    )
    want_p = bool(include_pressure or pg == 2)
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        vel, pres, grad = _direct_stokes3d_numpy(
            src_arr,
            tgt_arr,
            f_in,
            m_in,
            n_in,
            visc=float(viscosity),
            pg=pg,
            want_p=want_p,
        )
    else:
        aot_lib = _get_classical_aot_lib()
        vel = np.zeros((nd, 3, n_tgt), dtype=np.float64)
        pres = np.zeros((nd, n_tgt), dtype=np.float64) if want_p else None
        grad = np.zeros((nd, 3, 3, n_tgt), dtype=np.float64) if pg == 2 else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tgt_arr, 3)
            src_den = np.zeros((nd, 9, n_src), dtype=np.float64)
            if f_in is not None:
                src_den[:, 0:3, :] = f_in
            if m_in is not None and n_in is not None:
                src_den[:, 3:6, :] = m_in
                src_den[:, 6:9, :] = n_in
            out_t = np.zeros((nd, 13, n_tt, _P2P_W), dtype=np.float64)
            visc_f = float(viscosity)
            aot_lib.classical_direct_stokes3d_f64(
                tx_t, ty_t, tz_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                np.ascontiguousarray(src_arr[2], dtype=np.float64),
                src_den,
                1.0 / (8.0 * math.pi * visc_f), _INV_4PI,
                3.0 * _INV_4PI, visc_f * _INV_2PI, out_t,
            )
            flat = out_t.reshape(nd, 13, n_tt * _P2P_W)[:, :, :n_tgt]
            vel[:] = flat[:, 0:3, :]
            if pres is not None:
                pres[:] = flat[:, 3, :]
            if grad is not None:
                grad[:] = flat[:, 4:13, :].reshape(nd, 3, 3, n_tgt)
    if squeezed:
        vel = vel[0]
        if pres is not None:
            pres = pres[0]
        if grad is not None:
            grad = grad[0]
    return vel, pres, grad


# ---------------------------------------------------------------------------
# 9. Pillar 3: AdaptiveMaxwell3DFMM (FMM3D emfmm3d Parity + Physical E, H)
# ---------------------------------------------------------------------------


def _direct_maxwell3d_numpy(
    mode: int,
    src: np.ndarray,
    tgt: np.ndarray,
    j_cur: np.ndarray | None,
    m_cur: np.ndarray | None,
    q_e: np.ndarray | None,
    q_m: np.ndarray | None,
    *,
    helmholtz_k: complex,
    scale: float,
    want_e: bool,
    want_h_or_curl: bool,
    want_div: bool,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 3D Maxwell direct evaluation (physical & em3d)."""
    n_tgt = int(tgt.shape[1])
    nd = next(a.shape[0] for a in (j_cur, m_cur, q_e, q_m) if a is not None)
    e_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if want_e else None
    h_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if want_h_or_curl else None
    div_out = np.zeros((nd, n_tgt), dtype=np.complex128) if want_div else None
    k = complex(helmholtz_k)
    is_static = abs(k) == 0.0

    chunk = 128
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        rx = tgt[0, i0:i1, None] - src[0, None, :]
        ry = tgt[1, i0:i1, None] - src[1, None, :]
        rz = tgt[2, i0:i1, None] - src[2, None, :]
        r2 = rx * rx + ry * ry + rz * rz
        mask = r2 > 0.0
        sr2 = np.where(mask, r2, 1.0)
        r = np.sqrt(sr2)
        ir = np.where(mask, 1.0 / r, 0.0)
        ir2 = ir * ir
        ir3 = ir2 * ir
        ir5 = ir3 * ir2
        if is_static:
            a0 = (scale * ir).astype(np.complex128)
            a1 = (-scale * ir3).astype(np.complex128)
            a2 = (3.0 * scale * ir5).astype(np.complex128)
        else:
            w = -1j * k * r
            em = np.where(mask, scale * np.exp(1j * k * r), 0.0 + 0.0j)
            a0 = em * ir
            a1 = -(1.0 + w) * em * ir3
            a2 = (3.0 + 3.0 * w + w * w) * em * ir5

        def _cross_a1(
            v: np.ndarray,
            a1_m: np.ndarray = a1,
            rx_m: np.ndarray = rx,
            ry_m: np.ndarray = ry,
            rz_m: np.ndarray = rz,
        ) -> np.ndarray:
            # sum_j A1 * (r x v_j), v shape (nd, 3, ns) -> (nd, 3, nt_chunk)
            c0 = (v[:, 2, :] @ (a1_m * ry_m).T) - (v[:, 1, :] @ (a1_m * rz_m).T)
            c1 = (v[:, 0, :] @ (a1_m * rz_m).T) - (v[:, 2, :] @ (a1_m * rx_m).T)
            c2 = (v[:, 1, :] @ (a1_m * rx_m).T) - (v[:, 0, :] @ (a1_m * ry_m).T)
            return np.stack((c0, c1, c2), axis=1)

        if mode == 0:
            if j_cur is not None:
                if e_out is not None and not is_static:
                    e_out[:, :, i0:i1] += (1j * k) * np.einsum(
                        "ts,dks->dkt", a0, j_cur
                    )
                if h_out is not None:
                    h_out[:, :, i0:i1] += _cross_a1(j_cur)
            if m_cur is not None:
                if e_out is not None:
                    e_out[:, :, i0:i1] -= _cross_a1(m_cur)
                if h_out is not None and not is_static:
                    h_out[:, :, i0:i1] += (1j * k) * np.einsum(
                        "ts,dks->dkt", a0, m_cur
                    )
            if q_e is not None and e_out is not None:
                e_out[:, 0, i0:i1] -= q_e @ (a1 * rx).T
                e_out[:, 1, i0:i1] -= q_e @ (a1 * ry).T
                e_out[:, 2, i0:i1] -= q_e @ (a1 * rz).T
            if q_m is not None and h_out is not None:
                h_out[:, 0, i0:i1] -= q_m @ (a1 * rx).T
                h_out[:, 1, i0:i1] -= q_m @ (a1 * ry).T
                h_out[:, 2, i0:i1] -= q_m @ (a1 * rz).T
        else:
            if j_cur is not None:
                if e_out is not None:
                    e_out[:, :, i0:i1] += np.einsum("ts,dks->dkt", a0, j_cur)
                if h_out is not None:
                    h_out[:, :, i0:i1] += _cross_a1(j_cur)
                if div_out is not None:
                    div_out[:, i0:i1] += (
                        j_cur[:, 0, :] @ (a1 * rx).T
                        + j_cur[:, 1, :] @ (a1 * ry).T
                        + j_cur[:, 2, :] @ (a1 * rz).T
                    )
            if m_cur is not None:
                if e_out is not None:
                    e_out[:, :, i0:i1] += _cross_a1(m_cur)
                if h_out is not None:
                    b_mat = a1 + (k * k) * a0
                    h_out[:, :, i0:i1] += np.einsum("ts,dks->dkt", b_mat, m_cur)
                    rv = (rx, ry, rz)
                    for d in range(nd):
                        rm = (
                            rx * m_cur[d, 0, None, :]
                            + ry * m_cur[d, 1, None, :]
                            + rz * m_cur[d, 2, None, :]
                        )
                        a2rm = a2 * rm
                        for a in range(3):
                            h_out[d, a, i0:i1] += np.sum(a2rm * rv[a], axis=1)
            if q_e is not None:
                if e_out is not None:
                    e_out[:, 0, i0:i1] += q_e @ (a1 * rx).T
                    e_out[:, 1, i0:i1] += q_e @ (a1 * ry).T
                    e_out[:, 2, i0:i1] += q_e @ (a1 * rz).T
                if div_out is not None and not is_static:
                    div_out[:, i0:i1] -= (k * k) * (q_e @ a0.T)
    return e_out, h_out, div_out


class AdaptiveMaxwell3DFMM:
    """Compiled C99+OpenMP 3D Maxwell FMM (FMM3D ``emfmm3d`` parity + ``(E, H)``).

    Evaluates 3D time-harmonic Maxwell electromagnetic potentials at real or
    complex wavenumber :math:`k` (:math:`\\operatorname{Im} k \\ge 0`), as well
    as the static limit :math:`k = 0`, using a single shared adaptive octree,
    batched scalar 3D Helmholtz/Laplace far-field evaluations, and a fused
    C99+OpenMP List-1 near-field P2P kernel.

    Parameters
    ----------
    sources:
        Source coordinates of shape ``(3, N_s)`` or ``(N_s, 3)``.
    targets:
        Optional target coordinates of shape ``(3, N_t)`` or ``(N_t, 3)``.
    helmholtz_k:
        Real or complex wavenumber (:math:`\\operatorname{Im} k \\ge 0`).
        Setting ``helmholtz_k=0`` selects the static 3D Laplace engine.
    tol:
        Target relative tolerance in ``(0, 0.1]``.
    normalization:
        ``'green'`` (:math:`e^{ikr}/(4\\pi r)`, matching FMM3D ``emfmm3d``) or
        ``'raw'`` (:math:`e^{ikr}/r`).
    config:
        Optional :class:`~volumential.tree.adaptive.AdaptiveTreeConfig`.
    layout:
        Coordinate layout selector.
    """

    def __init__(
        self,
        sources: Any,
        targets: Any | None = None,
        *,
        helmholtz_k: complex = 1.0,
        tol: float = 1.0e-6,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None,
        layout: PointsLayout = "auto",
    ) -> None:
        k_c = complex(helmholtz_k)
        if k_c.imag < 0.0:
            raise ValueError(
                f"helmholtz_k must satisfy Im(k) >= 0, got {helmholtz_k!r}"
            )
        self.helmholtz_k: complex = k_c
        self.is_static: bool = abs(k_c) == 0.0
        self.normalization: KernelNormalization = normalization
        self.scale: float = _INV_4PI if normalization == "green" else 1.0
        self._scalar_fmm = AdaptiveClassicalFMM(
            sources,
            targets,
            kernel="laplace" if self.is_static else "helmholtz",
            tol=tol,
            helmholtz_k=0.0 if self.is_static else k_c,
            normalization=normalization,
            config=config,
            layout=layout,
        )
        if self._scalar_fmm.dim != 3:
            raise ValueError(
                f"AdaptiveMaxwell3DFMM requires 3D points, got dim={self._scalar_fmm.dim}"
            )
        self.tree: AdaptiveTree = self._scalar_fmm.tree
        self.tol: float = self._scalar_fmm.tol
        self.backend: Literal["c", "numpy"] = self._scalar_fmm.backend

    def _eval_scalar_cplx_far(
        self,
        q_soa: np.ndarray | None,
        d_soa: np.ndarray | None,
        *,
        pg: int,
        list3_p2p_threshold: int | None,
        list4_p2p_threshold: int | None,
    ) -> ClassicalScalarFMMResult:
        """Run complex scalar far-field (real/imag split for static k=0)."""
        if not self.is_static:
            return self._scalar_fmm.evaluate(
                charges=q_soa,
                dipoles=d_soa,
                pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
                skip_list1=True,
                _pre_permuted=True,
            )
        # Static k=0: batch real and imaginary parts into one 2*nd real Laplace call
        nd = int(q_soa.shape[0]) if q_soa is not None else int(d_soa.shape[0])  # type: ignore[union-attr]
        q_ri = (
            None
            if q_soa is None
            else np.ascontiguousarray(
                np.concatenate([np.real(q_soa), np.imag(q_soa)], axis=0)
            )
        )
        d_ri = (
            None
            if d_soa is None
            else np.ascontiguousarray(
                np.concatenate([np.real(d_soa), np.imag(d_soa)], axis=0)
            )
        )
        res_r = self._scalar_fmm.evaluate(
            charges=q_ri,
            dipoles=d_ri,
            pg=pg,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
            skip_list1=True,
            _pre_permuted=True,
        )
        pot = res_r.pot[:nd] + 1j * res_r.pot[nd:]
        grad = (
            None if res_r.grad is None else (res_r.grad[:nd] + 1j * res_r.grad[nd:])
        )
        hess = (
            None if res_r.hess is None else (res_r.hess[:nd] + 1j * res_r.hess[nd:])
        )
        return ClassicalScalarFMMResult(
            pot=pot, grad=grad, hess=hess, timing=res_r.timing
        )

    def evaluate(
        self,
        e_current: Any | None = None,
        h_current: Any | None = None,
        e_charge: Any | None = None,
        h_charge: Any | None = None,
        *,
        compute_e: bool = True,
        compute_h: bool = True,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> MaxwellFMMResult:
        """Evaluate physical electromagnetic fields :math:`(\\mathbf{E}, \\mathbf{H})`.

        Computes:

        .. math::

            \\mathbf{E} = i k S_k[\\mathbf{J}] - \\nabla S_k[\\rho_e]
                          - \\nabla \\times S_k[\\mathbf{M}], \\qquad
            \\mathbf{H} = i k S_k[\\mathbf{M}] - \\nabla S_k[\\rho_m]
                          + \\nabla \\times S_k[\\mathbf{J}].

        Parameters
        ----------
        e_current:
            Electric current :math:`\\mathbf{J}`, shape ``(3, N_s)`` or ``(nd, 3, N_s)``.
        h_current:
            Magnetic current :math:`\\mathbf{M}`, shape ``(3, N_s)`` or ``(nd, 3, N_s)``.
        e_charge:
            Electric charge :math:`\\rho_e`, shape ``(N_s,)`` or ``(nd, N_s)``.
        h_charge:
            Magnetic charge :math:`\\rho_m`, shape ``(N_s,)`` or ``(nd, N_s)``.
        compute_e:
            Whether to return :math:`\\mathbf{E}`.
        compute_h:
            Whether to return :math:`\\mathbf{H}`.
        list3_p2p_threshold:
            Optional List-3 P2P threshold.
        list4_p2p_threshold:
            Optional List-4 P2P threshold.

        Returns
        -------
        MaxwellFMMResult
            Evaluated ``e_field``, ``h_field``, and stage timings.
        """
        if not compute_e and not compute_h:
            raise ValueError("at least one of compute_e or compute_h must be True")
        t0 = time.perf_counter()
        tree = self.tree
        j_in, nd_j, sq_j = _norm_vec_field(
            e_current, 3, tree.n_src, is_complex=True, name="e_current"
        )
        m_in, nd_m, sq_m = _norm_vec_field(
            h_current, 3, tree.n_src, is_complex=True, name="h_current"
        )
        qe_in, nd_qe, sq_qe = _norm_scalar_field(
            e_charge, tree.n_src, is_complex=True, name="e_charge"
        )
        qm_in, nd_qm, sq_qm = _norm_scalar_field(
            h_charge, tree.n_src, is_complex=True, name="h_charge"
        )
        nd, squeezed = _check_nd_consistency(
            [
                (j_in, nd_j, sq_j),
                (m_in, nd_m, sq_m),
                (qe_in, nd_qe, sq_qe),
                (qm_in, nd_qm, sq_qm),
            ]
        )

        j_soa = (
            None if j_in is None else np.ascontiguousarray(j_in[:, :, tree.src_perm])
        )
        m_soa = (
            None if m_in is None else np.ascontiguousarray(m_in[:, :, tree.src_perm])
        )
        qe_soa = (
            None if qe_in is None else np.ascontiguousarray(qe_in[:, tree.src_perm])
        )
        qm_soa = (
            None if qm_in is None else np.ascontiguousarray(qm_in[:, tree.src_perm])
        )

        n_comp = (3 if compute_e else 0) + (3 if compute_h else 0)
        q_pack = np.zeros((nd, n_comp, tree.n_src), dtype=np.complex128)
        d_pack = np.zeros((nd, n_comp, 3, tree.n_src), dtype=np.complex128)
        has_q = False
        has_d = False
        ik = 1j * self.helmholtz_k
        off_h = 3 if compute_e else 0

        if compute_e:
            if j_soa is not None and not self.is_static:
                q_pack[:, 0:3, :] += ik * j_soa
                has_q = True
            if qe_soa is not None:
                # -grad_x S[qe] = +qe * grad_y G
                d_pack[:, 0, 0, :] += qe_soa
                d_pack[:, 1, 1, :] += qe_soa
                d_pack[:, 2, 2, :] += qe_soa
                has_d = True
            if m_soa is not None:
                # -curl_x S[M]: component 0 is -(d_y M_z - d_z M_y) = +M_z d/dy_y - M_y d/dy_z
                d_pack[:, 0, 1, :] += m_soa[:, 2, :]
                d_pack[:, 0, 2, :] -= m_soa[:, 1, :]
                d_pack[:, 1, 0, :] -= m_soa[:, 2, :]
                d_pack[:, 1, 2, :] += m_soa[:, 0, :]
                d_pack[:, 2, 0, :] += m_soa[:, 1, :]
                d_pack[:, 2, 1, :] -= m_soa[:, 0, :]
                has_d = True
        if compute_h:
            if m_soa is not None and not self.is_static:
                q_pack[:, off_h : off_h + 3, :] += ik * m_soa
                has_q = True
            if qm_soa is not None:
                d_pack[:, off_h + 0, 0, :] += qm_soa
                d_pack[:, off_h + 1, 1, :] += qm_soa
                d_pack[:, off_h + 2, 2, :] += qm_soa
                has_d = True
            if j_soa is not None:
                # +curl_x S[J]: component 0 is +(d_y J_z - d_z J_y) = -J_z d/dy_y + J_y d/dy_z
                d_pack[:, off_h + 0, 1, :] -= j_soa[:, 2, :]
                d_pack[:, off_h + 0, 2, :] += j_soa[:, 1, :]
                d_pack[:, off_h + 1, 0, :] += j_soa[:, 2, :]
                d_pack[:, off_h + 1, 2, :] -= j_soa[:, 0, :]
                d_pack[:, off_h + 2, 0, :] -= j_soa[:, 1, :]
                d_pack[:, off_h + 2, 1, :] += j_soa[:, 0, :]
                has_d = True

        l1_plan_mx = _get_list1_tile_plan(tree) if self.backend == "c" else None
        if (
            l1_plan_mx is not None
            and l1_plan_mx.is_all_to_all
            and not self.is_static
        ):
            tn0 = time.perf_counter()
            aot_lib = _get_classical_aot_lib()
            (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tree.tgt_soa, 3)
            den_r = np.zeros((nd, 8, tree.n_src), dtype=np.float64)
            den_i = np.zeros((nd, 8, tree.n_src), dtype=np.float64)
            if j_soa is not None:
                den_r[:, 0:3, :] = np.real(j_soa)
                den_i[:, 0:3, :] = np.imag(j_soa)
            if m_soa is not None:
                den_r[:, 3:6, :] = np.real(m_soa)
                den_i[:, 3:6, :] = np.imag(m_soa)
            if qe_soa is not None:
                den_r[:, 6, :] = np.real(qe_soa)
                den_i[:, 6, :] = np.imag(qe_soa)
            if qm_soa is not None:
                den_r[:, 7, :] = np.real(qm_soa)
                den_i[:, 7, :] = np.imag(qm_soa)
            out_r = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            out_i = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            aot_lib.classical_direct_maxwell3d_m0_f64(
                tx_t, ty_t, tz_t,
                np.ascontiguousarray(tree.src_soa[0], dtype=np.float64),
                np.ascontiguousarray(tree.src_soa[1], dtype=np.float64),
                np.ascontiguousarray(tree.src_soa[2], dtype=np.float64),
                den_r, den_i,
                float(self.helmholtz_k.real), float(self.helmholtz_k.imag),
                self.scale, out_r, out_i,
            )
            fr = out_r.reshape(nd, 7, n_tt * _P2P_W)[:, :, : tree.n_tgt]
            fi = out_i.reshape(nd, 7, n_tt * _P2P_W)[:, :, : tree.n_tgt]
            e_soa = (
                np.ascontiguousarray(fr[:, 0:3, :] + 1j * fi[:, 0:3, :])
                if compute_e
                else None
            )
            h_soa = (
                np.ascontiguousarray(fr[:, 3:6, :] + 1j * fi[:, 3:6, :])
                if compute_h
                else None
            )
            near_s = time.perf_counter() - tn0
            e_out = None if e_soa is None else np.ascontiguousarray(e_soa[:, :, tree.tgt_inv_perm])
            h_out = None if h_soa is None else np.ascontiguousarray(h_soa[:, :, tree.tgt_inv_perm])
            if squeezed:
                if e_out is not None:
                    e_out = e_out[0]
                if h_out is not None:
                    h_out = h_out[0]
            timing = AdaptiveFMMTiming(
                tree.tree_build_s,
                tree.list_build_s,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                near_s,
                time.perf_counter() - t0,
                near_s,
                _peak_rss_mb(),
                tree.n_boxes,
                tree.n_leaves,
                tree.max_depth,
                0,
                self.backend,
            )
            return MaxwellFMMResult(
                e_field=e_out, h_field=h_out, curl_e=None, div_e=None, timing=timing
            )

        if has_q or has_d:
            far_res = self._eval_scalar_cplx_far(
                q_pack.reshape(n_comp * nd, tree.n_src) if has_q else None,
                d_pack.reshape(n_comp * nd, 3, tree.n_src) if has_d else None,
                pg=1,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
            )
            pot_far = far_res.pot.reshape(nd, n_comp, tree.n_tgt)
            lt = far_res.timing
        else:
            pot_far = np.zeros((nd, n_comp, tree.n_tgt), dtype=np.complex128)
            lt = AdaptiveFMMTiming(
                tree.tree_build_s,
                tree.list_build_s,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                _peak_rss_mb(),
                tree.n_boxes,
                tree.n_leaves,
                tree.max_depth,
                0,
                self.backend,
            )

        e_soa = np.ascontiguousarray(pot_far[:, 0:3, :]) if compute_e else None
        h_soa = (
            np.ascontiguousarray(pot_far[:, off_h : off_h + 3, :])
            if compute_h
            else None
        )

        # Fused List-1 P2P
        tn0 = time.perf_counter()
        if self.backend == "c":
            plan = _get_list1_tile_plan(tree)
            if plan.has_pairs:
                assert plan.tz is not None and plan.sz is not None
                er_list: list[tuple[int, np.ndarray]] = []
                ei_list: list[tuple[int, np.ndarray]] = []
                if j_soa is not None:
                    for ax in range(3):
                        er_list.append((ax, np.real(j_soa[:, ax, :])))
                        ei_list.append((ax, np.imag(j_soa[:, ax, :])))
                if m_soa is not None:
                    for ax in range(3):
                        er_list.append((3 + ax, np.real(m_soa[:, ax, :])))
                        ei_list.append((3 + ax, np.imag(m_soa[:, ax, :])))
                if qe_soa is not None:
                    er_list.append((6, np.real(qe_soa)))
                    ei_list.append((6, np.imag(qe_soa)))
                if qm_soa is not None:
                    er_list.append((7, np.real(qm_soa)))
                    ei_list.append((7, np.imag(qm_soa)))
                kr_f = float(self.helmholtz_k.real)
                ki_f = float(self.helmholtz_k.imag)
                bkey = ("list1_maxwell3d", nd, 0, kr_f, ki_f, float(self.scale))
                cached = plan.bound_cache.get(bkey)
                if cached is None:
                    den_r = np.zeros((nd, 8, plan.n_st, _P2P_W), dtype=np.float64)
                    den_i = np.zeros((nd, 8, plan.n_st, _P2P_W), dtype=np.float64)
                    out_r = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                    out_i = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                    kern = _get_classical_native_kernel(
                        "list1_maxwell3d",
                        mode=0,
                        is_static=False,
                        is_real_k=(ki_f == 0.0),
                        parallel=plan.n_tt >= 32,
                    )
                    bound = kern.bind(
                        tx=plan.tx, ty=plan.ty, tz=plan.tz,
                        sx=plan.sx, sy=plan.sy, sz=plan.sz,
                        den_r=den_r, den_i=den_i, nbr_tile=plan.nbr_tiles_rows,
                        kr=kr_f, ki=ki_f,
                        scale=self.scale, out_r=out_r, out_i=out_i,
                    )
                    cached = (den_r, den_i, out_r, out_i, bound)
                    plan.bound_cache[bkey] = cached
                den_r, den_i, out_r, out_i, bound = cached
                _pack_src_tiles_into(plan, den_r, er_list)
                _pack_src_tiles_into(plan, den_i, ei_list)
                out_r.fill(0.0)
                out_i.fill(0.0)
                bound()
                fr = out_r.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                fi = out_i.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                if e_soa is not None:
                    e_soa += fr[:, 0:3, :] + 1j * fi[:, 0:3, :]
                if h_soa is not None:
                    h_soa += fr[:, 3:6, :] + 1j * fi[:, 3:6, :]
        else:
            for b in tree.leaf_boxes:
                bi = int(b)
                t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
                if t1_b <= t0_b:
                    continue
                for ki in range(
                    int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
                ):
                    sb = int(tree.list1_boxes[ki])
                    s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                    if s1 <= s0:
                        continue
                    eb, hb, _ = _direct_maxwell3d_numpy(
                        0,
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if j_soa is None else j_soa[:, :, s0:s1],
                        None if m_soa is None else m_soa[:, :, s0:s1],
                        None if qe_soa is None else qe_soa[:, s0:s1],
                        None if qm_soa is None else qm_soa[:, s0:s1],
                        helmholtz_k=self.helmholtz_k,
                        scale=self.scale,
                        want_e=compute_e,
                        want_h_or_curl=compute_h,
                        want_div=False,
                    )
                    if e_soa is not None and eb is not None:
                        e_soa[:, :, t0_b:t1_b] += eb
                    if h_soa is not None and hb is not None:
                        h_soa[:, :, t0_b:t1_b] += hb
        near_s = time.perf_counter() - tn0

        e_out = (
            None
            if e_soa is None
            else np.ascontiguousarray(e_soa[:, :, tree.tgt_inv_perm])
        )
        h_out = (
            None
            if h_soa is None
            else np.ascontiguousarray(h_soa[:, :, tree.tgt_inv_perm])
        )
        if squeezed:
            if e_out is not None:
                e_out = e_out[0]
            if h_out is not None:
                h_out = h_out[0]

        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=lt.p2m_s,
            m2m_s=lt.m2m_s,
            m2l_s=lt.m2l_s,
            list3_s=lt.list3_s,
            list4_s=lt.list4_s,
            l2l_s=lt.l2l_s,
            l2p_s=lt.l2p_s,
            near_list1_s=near_s,
            far_list234_s=lt.far_list234_s,
            total_s=time.perf_counter() - t0,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=lt.order,
            backend=self.backend,
        )
        return MaxwellFMMResult(
            e_field=e_out, h_field=h_out, curl_e=None, div_e=None, timing=timing
        )

    def evaluate_em3d(
        self,
        h_current: Any | None = None,
        e_current: Any | None = None,
        e_charge: Any | None = None,
        *,
        compute_e: bool = True,
        compute_curl_e: bool = True,
        compute_div_e: bool = True,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> MaxwellFMMResult:
        """Evaluate FMM3D ``emfmm3d`` parity fields ``(E, curl E, div E)``.

        Computes:

        .. math::

            \\mathbf{E} = \\nabla \\times S_k[\\mathbf{M}] + S_k[\\mathbf{J}]
                          + \\nabla S_k[\\rho_e],

        along with :math:`\\nabla \\times \\mathbf{E}` and
        :math:`\\nabla \\cdot \\mathbf{E}`.
        """
        if not (compute_e or compute_curl_e or compute_div_e):
            raise ValueError("at least one output flag must be True")
        t0 = time.perf_counter()
        tree = self.tree
        m_in, nd_m, sq_m = _norm_vec_field(
            h_current, 3, tree.n_src, is_complex=True, name="h_current"
        )
        j_in, nd_j, sq_j = _norm_vec_field(
            e_current, 3, tree.n_src, is_complex=True, name="e_current"
        )
        qe_in, nd_qe, sq_qe = _norm_scalar_field(
            e_charge, tree.n_src, is_complex=True, name="e_charge"
        )
        nd, squeezed = _check_nd_consistency(
            [(m_in, nd_m, sq_m), (j_in, nd_j, sq_j), (qe_in, nd_qe, sq_qe)]
        )

        m_soa = (
            None if m_in is None else np.ascontiguousarray(m_in[:, :, tree.src_perm])
        )
        j_soa = (
            None if j_in is None else np.ascontiguousarray(j_in[:, :, tree.src_perm])
        )
        qe_soa = (
            None if qe_in is None else np.ascontiguousarray(qe_in[:, tree.src_perm])
        )

        n_comp = 4 if compute_div_e else 3
        q_pack = np.zeros((nd, n_comp, tree.n_src), dtype=np.complex128)
        d_pack = np.zeros((nd, n_comp, 3, tree.n_src), dtype=np.complex128)
        has_q = False
        has_d = False
        k2 = self.helmholtz_k * self.helmholtz_k

        if j_soa is not None:
            q_pack[:, 0:3, :] += j_soa
            has_q = True
            if compute_div_e:
                d_pack[:, 3, :, :] -= j_soa
                has_d = True
        if qe_soa is not None:
            d_pack[:, 0, 0, :] -= qe_soa
            d_pack[:, 1, 1, :] -= qe_soa
            d_pack[:, 2, 2, :] -= qe_soa
            has_d = True
            if compute_div_e and not self.is_static:
                q_pack[:, 3, :] -= k2 * qe_soa
                has_q = True
        if m_soa is not None:
            d_pack[:, 0, 1, :] -= m_soa[:, 2, :]
            d_pack[:, 0, 2, :] += m_soa[:, 1, :]
            d_pack[:, 1, 0, :] += m_soa[:, 2, :]
            d_pack[:, 1, 2, :] -= m_soa[:, 0, :]
            d_pack[:, 2, 0, :] -= m_soa[:, 1, :]
            d_pack[:, 2, 1, :] += m_soa[:, 0, :]
            has_d = True

        pg_h = 2 if compute_curl_e else 1
        far_res = self._eval_scalar_cplx_far(
            q_pack.reshape(n_comp * nd, tree.n_src) if has_q else None,
            d_pack.reshape(n_comp * nd, 3, tree.n_src) if has_d else None,
            pg=pg_h,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
        )
        pot_f = far_res.pot.reshape(nd, n_comp, tree.n_tgt)
        e_soa = np.ascontiguousarray(pot_f[:, 0:3, :]) if compute_e else None
        div_soa = np.ascontiguousarray(pot_f[:, 3, :]) if compute_div_e else None
        curl_soa: np.ndarray | None = None
        if compute_curl_e:
            assert far_res.grad is not None
            gf = far_res.grad.reshape(nd, n_comp, 3, tree.n_tgt)
            c_arr = np.empty((nd, 3, tree.n_tgt), dtype=np.complex128)
            c_arr[:, 0, :] = gf[:, 2, 1, :] - gf[:, 1, 2, :]
            c_arr[:, 1, :] = gf[:, 0, 2, :] - gf[:, 2, 0, :]
            c_arr[:, 2, :] = gf[:, 1, 0, :] - gf[:, 0, 1, :]
            curl_soa = c_arr

        tn0 = time.perf_counter()
        if self.backend == "c":
            plan = _get_list1_tile_plan(tree)
            if plan.has_pairs:
                assert plan.tz is not None and plan.sz is not None
                er_list: list[tuple[int, np.ndarray]] = []
                ei_list: list[tuple[int, np.ndarray]] = []
                if j_soa is not None:
                    for ax in range(3):
                        er_list.append((ax, np.real(j_soa[:, ax, :])))
                        ei_list.append((ax, np.imag(j_soa[:, ax, :])))
                if m_soa is not None:
                    for ax in range(3):
                        er_list.append((3 + ax, np.real(m_soa[:, ax, :])))
                        ei_list.append((3 + ax, np.imag(m_soa[:, ax, :])))
                if qe_soa is not None:
                    er_list.append((6, np.real(qe_soa)))
                    ei_list.append((6, np.imag(qe_soa)))
                den_r = _pack_src_tiles(plan, nd, 8, er_list)
                den_i = _pack_src_tiles(plan, nd, 8, ei_list)
                out_r = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                out_i = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                kern = _get_classical_native_kernel(
                    "list1_maxwell3d",
                    mode=1,
                    is_static=False,
                    is_real_k=(float(self.helmholtz_k.imag) == 0.0),
                )
                kern(
                    tx=plan.tx, ty=plan.ty, tz=plan.tz,
                    sx=plan.sx, sy=plan.sy, sz=plan.sz,
                    den_r=den_r, den_i=den_i, nbr_tile=plan.nbr_tiles_rows,
                    kr=float(self.helmholtz_k.real), ki=float(self.helmholtz_k.imag),
                    scale=self.scale, out_r=out_r, out_i=out_i,
                )
                fr = out_r.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                fi = out_i.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                if e_soa is not None:
                    e_soa += fr[:, 0:3, :] + 1j * fi[:, 0:3, :]
                if curl_soa is not None:
                    curl_soa += fr[:, 3:6, :] + 1j * fi[:, 3:6, :]
                if div_soa is not None:
                    div_soa += fr[:, 6, :] + 1j * fi[:, 6, :]
        else:
            for b in tree.leaf_boxes:
                bi = int(b)
                t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
                if t1_b <= t0_b:
                    continue
                for ki in range(
                    int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
                ):
                    sb = int(tree.list1_boxes[ki])
                    s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                    if s1 <= s0:
                        continue
                    eb, cb, db = _direct_maxwell3d_numpy(
                        1,
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if j_soa is None else j_soa[:, :, s0:s1],
                        None if m_soa is None else m_soa[:, :, s0:s1],
                        None if qe_soa is None else qe_soa[:, s0:s1],
                        None,
                        helmholtz_k=self.helmholtz_k,
                        scale=self.scale,
                        want_e=compute_e,
                        want_h_or_curl=compute_curl_e,
                        want_div=compute_div_e,
                    )
                    if e_soa is not None and eb is not None:
                        e_soa[:, :, t0_b:t1_b] += eb
                    if curl_soa is not None and cb is not None:
                        curl_soa[:, :, t0_b:t1_b] += cb
                    if div_soa is not None and db is not None:
                        div_soa[:, t0_b:t1_b] += db
        near_s = time.perf_counter() - tn0

        e_out = (
            None
            if e_soa is None
            else np.ascontiguousarray(e_soa[:, :, tree.tgt_inv_perm])
        )
        curl_out = (
            None
            if curl_soa is None
            else np.ascontiguousarray(curl_soa[:, :, tree.tgt_inv_perm])
        )
        div_out = (
            None
            if div_soa is None
            else np.ascontiguousarray(div_soa[:, tree.tgt_inv_perm])
        )
        if squeezed:
            if e_out is not None:
                e_out = e_out[0]
            if curl_out is not None:
                curl_out = curl_out[0]
            if div_out is not None:
                div_out = div_out[0]

        lt = far_res.timing
        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=lt.p2m_s,
            m2m_s=lt.m2m_s,
            m2l_s=lt.m2l_s,
            list3_s=lt.list3_s,
            list4_s=lt.list4_s,
            l2l_s=lt.l2l_s,
            l2p_s=lt.l2p_s,
            near_list1_s=near_s,
            far_list234_s=lt.far_list234_s,
            total_s=time.perf_counter() - t0,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=lt.order,
            backend=self.backend,
        )
        return MaxwellFMMResult(
            e_field=e_out,
            h_field=None,
            curl_e=curl_out,
            div_e=div_out,
            timing=timing,
        )


def maxwell3d_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    e_current: Any | None = None,
    h_current: Any | None = None,
    e_charge: Any | None = None,
    h_charge: Any | None = None,
    helmholtz_k: complex = 1.0,
    normalization: KernelNormalization = "green",
    compute_e: bool = True,
    compute_h: bool = True,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 3D Maxwell physical ``(E, H)`` evaluation."""
    src_arr, _ = _normalize_points(sources, dim=3, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=3, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    j_in, nd_j, sq_j = _norm_vec_field(
        e_current, 3, n_src, is_complex=True, name="e_current"
    )
    m_in, nd_m, sq_m = _norm_vec_field(
        h_current, 3, n_src, is_complex=True, name="h_current"
    )
    qe_in, nd_qe, sq_qe = _norm_scalar_field(
        e_charge, n_src, is_complex=True, name="e_charge"
    )
    qm_in, nd_qm, sq_qm = _norm_scalar_field(
        h_charge, n_src, is_complex=True, name="h_charge"
    )
    nd, squeezed = _check_nd_consistency(
        [
            (j_in, nd_j, sq_j),
            (m_in, nd_m, sq_m),
            (qe_in, nd_qe, sq_qe),
            (qm_in, nd_qm, sq_qm),
        ]
    )
    sc = _INV_4PI if normalization == "green" else 1.0
    k_c = complex(helmholtz_k)
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        e_out, h_out, _ = _direct_maxwell3d_numpy(
            0,
            src_arr,
            tgt_arr,
            j_in,
            m_in,
            qe_in,
            qm_in,
            helmholtz_k=k_c,
            scale=sc,
            want_e=compute_e,
            want_h_or_curl=compute_h,
            want_div=False,
        )
    else:
        aot_lib = _get_classical_aot_lib()
        e_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if compute_e else None
        h_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if compute_h else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tgt_arr, 3)
            den_r = np.zeros((nd, 8, n_src), dtype=np.float64)
            den_i = np.zeros((nd, 8, n_src), dtype=np.float64)
            if j_in is not None:
                den_r[:, 0:3, :] = np.real(j_in)
                den_i[:, 0:3, :] = np.imag(j_in)
            if m_in is not None:
                den_r[:, 3:6, :] = np.real(m_in)
                den_i[:, 3:6, :] = np.imag(m_in)
            if qe_in is not None:
                den_r[:, 6, :] = np.real(qe_in)
                den_i[:, 6, :] = np.imag(qe_in)
            if qm_in is not None:
                den_r[:, 7, :] = np.real(qm_in)
                den_i[:, 7, :] = np.imag(qm_in)
            out_r = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            out_i = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            aot_lib.classical_direct_maxwell3d_m0_f64(
                tx_t, ty_t, tz_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                np.ascontiguousarray(src_arr[2], dtype=np.float64),
                den_r, den_i, float(k_c.real), float(k_c.imag), sc, out_r, out_i,
            )
            fr = out_r.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            fi = out_i.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            if e_out is not None:
                e_out[:] = fr[:, 0:3, :] + 1j * fi[:, 0:3, :]
            if h_out is not None:
                h_out[:] = fr[:, 3:6, :] + 1j * fi[:, 3:6, :]
    if squeezed:
        if e_out is not None:
            e_out = e_out[0]
        if h_out is not None:
            h_out = h_out[0]
    return e_out, h_out


def em3d_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    h_current: Any | None = None,
    e_current: Any | None = None,
    e_charge: Any | None = None,
    helmholtz_k: complex = 1.0,
    normalization: KernelNormalization = "green",
    compute_e: bool = True,
    compute_curl_e: bool = True,
    compute_div_e: bool = True,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise FMM3D ``emfmm3d`` parity ``(E, curl E, div E)`` evaluation."""
    src_arr, _ = _normalize_points(sources, dim=3, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=3, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    m_in, nd_m, sq_m = _norm_vec_field(
        h_current, 3, n_src, is_complex=True, name="h_current"
    )
    j_in, nd_j, sq_j = _norm_vec_field(
        e_current, 3, n_src, is_complex=True, name="e_current"
    )
    qe_in, nd_qe, sq_qe = _norm_scalar_field(
        e_charge, n_src, is_complex=True, name="e_charge"
    )
    nd, squeezed = _check_nd_consistency(
        [(m_in, nd_m, sq_m), (j_in, nd_j, sq_j), (qe_in, nd_qe, sq_qe)]
    )
    sc = _INV_4PI if normalization == "green" else 1.0
    k_c = complex(helmholtz_k)
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        e_out, curl_out, div_out = _direct_maxwell3d_numpy(
            1,
            src_arr,
            tgt_arr,
            j_in,
            m_in,
            qe_in,
            None,
            helmholtz_k=k_c,
            scale=sc,
            want_e=compute_e,
            want_h_or_curl=compute_curl_e,
            want_div=compute_div_e,
        )
    else:
        aot_lib = _get_classical_aot_lib()
        e_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if compute_e else None
        curl_out = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if compute_curl_e else None
        div_out = np.zeros((nd, n_tgt), dtype=np.complex128) if compute_div_e else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t, tz_t), n_tt = _pad_targets_w4(tgt_arr, 3)
            den_r = np.zeros((nd, 8, n_src), dtype=np.float64)
            den_i = np.zeros((nd, 8, n_src), dtype=np.float64)
            if j_in is not None:
                den_r[:, 0:3, :] = np.real(j_in)
                den_i[:, 0:3, :] = np.imag(j_in)
            if m_in is not None:
                den_r[:, 3:6, :] = np.real(m_in)
                den_i[:, 3:6, :] = np.imag(m_in)
            if qe_in is not None:
                den_r[:, 6, :] = np.real(qe_in)
                den_i[:, 6, :] = np.imag(qe_in)
            out_r = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            out_i = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            aot_lib.classical_direct_maxwell3d_m1_f64(
                tx_t, ty_t, tz_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                np.ascontiguousarray(src_arr[2], dtype=np.float64),
                den_r, den_i, float(k_c.real), float(k_c.imag), sc, out_r, out_i,
            )
            fr = out_r.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            fi = out_i.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            if e_out is not None:
                e_out[:] = fr[:, 0:3, :] + 1j * fi[:, 0:3, :]
            if curl_out is not None:
                curl_out[:] = fr[:, 3:6, :] + 1j * fi[:, 3:6, :]
            if div_out is not None:
                div_out[:] = fr[:, 6, :] + 1j * fi[:, 6, :]
    if squeezed:
        if e_out is not None:
            e_out = e_out[0]
        if curl_out is not None:
            curl_out = curl_out[0]
        if div_out is not None:
            div_out = div_out[0]
    return e_out, curl_out, div_out


# ---------------------------------------------------------------------------
# 10. Pillar 4a: AdaptiveStokes2DFMM (FMM2D stfmm2d Parity)
# ---------------------------------------------------------------------------


def _direct_stokes2d_numpy(
    src: np.ndarray,
    tgt: np.ndarray,
    forces: np.ndarray | None,
    doublets: np.ndarray | None,
    normals: np.ndarray | None,
    *,
    visc: float,
    scale: float,
    pg: int,
    want_p: bool,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 2D Stokeslet + Stresslet direct summation."""
    n_tgt = int(tgt.shape[1])
    nd = int(forces.shape[0]) if forces is not None else int(doublets.shape[0])  # type: ignore[union-attr]
    vel = np.zeros((nd, 2, n_tgt), dtype=np.float64)
    pres = np.zeros((nd, n_tgt), dtype=np.float64) if want_p else None
    grad = np.zeros((nd, 2, 2, n_tgt), dtype=np.float64) if pg == 2 else None
    c_f = 0.5 * scale / visc
    c_fp = scale
    c_s = -2.0 * scale
    c_sp = 2.0 * scale * visc

    chunk = 128
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        rx = tgt[0, i0:i1, None] - src[0, None, :]
        ry = tgt[1, i0:i1, None] - src[1, None, :]
        r2 = rx * rx + ry * ry
        mask = r2 > 0.0
        sr2 = np.where(mask, r2, 1.0)
        logr = np.where(mask, 0.5 * np.log(sr2), 0.0)
        ir2 = np.where(mask, 1.0 / sr2, 0.0)
        ir4 = ir2 * ir2
        ir6 = ir4 * ir2
        rv = (rx, ry)

        if forces is not None:
            for d in range(nd):
                f = forces[d]
                rdots = rx * f[0, None, :] + ry * f[1, None, :]
                rdots_ir2 = rdots * ir2
                for j in range(2):
                    vel[d, j, i0:i1] += c_f * (
                        -logr @ f[j] + np.sum(rdots_ir2 * rv[j], axis=1)
                    )
                if pres is not None:
                    pres[d, i0:i1] += c_fp * np.sum(rdots_ir2, axis=1)
                if grad is not None:
                    t4 = -2.0 * rdots * ir4
                    for a in range(2):
                        for b in range(2):
                            mat = (
                                (-f[b, None, :] * rv[a] + f[a, None, :] * rv[b])
                                * ir2
                                + (rdots_ir2 if a == b else 0.0)
                                + t4 * rv[a] * rv[b]
                            )
                            grad[d, a, b, i0:i1] += c_f * np.sum(mat, axis=1)
        if doublets is not None and normals is not None:
            for d in range(nd):
                m = doublets[d]
                n = normals[d]
                a_dot = rx * m[0, None, :] + ry * m[1, None, :]
                b_dot = rx * n[0, None, :] + ry * n[1, None, :]
                ab = a_dot * b_dot
                ab_ir4 = ab * ir4
                for j in range(2):
                    vel[d, j, i0:i1] += c_s * np.sum(ab_ir4 * rv[j], axis=1)
                if pres is not None:
                    mdn = np.sum(m * n, axis=0)
                    pres[d, i0:i1] += c_sp * (
                        ir2 @ mdn - 2.0 * np.sum(ab_ir4, axis=1)
                    )
                if grad is not None:
                    t6 = -4.0 * ab * ir6
                    for a in range(2):
                        wa = m[a, None, :] * b_dot + n[a, None, :] * a_dot
                        for b in range(2):
                            mat = (
                                wa * rv[b] + (ab if a == b else 0.0)
                            ) * ir4 + t6 * rv[a] * rv[b]
                            grad[d, a, b, i0:i1] += c_s * np.sum(mat, axis=1)
    return vel, pres, grad


class AdaptiveStokes2DFMM:
    """Compiled C99+OpenMP 2D Stokes FMM (FMM2D ``stfmm2d`` parity).

    Evaluates 2D Stokeslet and Type-I Stresslet velocity, pressure, and full
    2x2 velocity gradient via the exact 3-scalar 2D Laplace harmonic
    decomposition on a shared adaptive quadtree plus fused C99+OpenMP List-1 P2P.

    Parameters
    ----------
    sources:
        Source coordinates of shape ``(2, N_s)`` or ``(N_s, 2)``.
    targets:
        Optional target coordinates of shape ``(2, N_t)`` or ``(N_t, 2)``.
    tol:
        Target relative tolerance in ``(0, 0.1]``.
    viscosity:
        Positive dynamic viscosity :math:`\\mu` (default ``1.0``).
    normalization:
        ``'green'`` (includes :math:`1/(2\\pi)` prefactor) or ``'raw'``
        (matches FMM2D ``stfmm2d`` directly without :math:`1/(2\\pi)`).
    config:
        Optional :class:`~volumential.tree.adaptive.AdaptiveTreeConfig`.
    layout:
        Coordinate layout selector.
    """

    def __init__(
        self,
        sources: Any,
        targets: Any | None = None,
        *,
        tol: float = 1.0e-6,
        viscosity: float = 1.0,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None,
        layout: PointsLayout = "auto",
    ) -> None:
        if not math.isfinite(float(viscosity)) or float(viscosity) <= 0.0:
            raise ValueError(f"viscosity must be positive, got {viscosity!r}")
        self.viscosity: float = float(viscosity)
        self.normalization: KernelNormalization = normalization
        self.scale: float = _INV_2PI if normalization == "green" else 1.0
        self._lap_fmm = AdaptiveClassicalFMM(
            sources,
            targets,
            kernel="laplace",
            tol=tol,
            normalization="raw",
            config=config,
            layout=layout,
        )
        if self._lap_fmm.dim != 2:
            raise ValueError(
                f"AdaptiveStokes2DFMM requires 2D points, got dim={self._lap_fmm.dim}"
            )
        self.tree: AdaptiveTree = self._lap_fmm.tree
        self.tol: float = self._lap_fmm.tol
        self.backend: Literal["c", "numpy"] = self._lap_fmm.backend

    def evaluate(
        self,
        forces: Any | None = None,
        doublets: Any | None = None,
        normals: Any | None = None,
        *,
        pg: int = 1,
        include_pressure: bool = True,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> StokesFMMResult:
        """Evaluate 2D velocity, pressure, and velocity gradient."""
        if pg not in (1, 2):
            raise ValueError(f"pg must be 1 or 2, got {pg!r}")
        if (doublets is None) != (normals is None):
            raise ValueError(
                "doublets and normals must both be provided or both be None"
            )
        t0 = time.perf_counter()
        tree = self.tree
        f_in, nd_f, sq_f = _norm_vec_field(
            forces, 2, tree.n_src, is_complex=False, name="forces"
        )
        m_in, nd_m, sq_m = _norm_vec_field(
            doublets, 2, tree.n_src, is_complex=False, name="doublets"
        )
        n_in, nd_n, sq_n = _norm_vec_field(
            normals, 2, tree.n_src, is_complex=False, name="normals"
        )
        nd, squeezed = _check_nd_consistency(
            [(f_in, nd_f, sq_f), (m_in, nd_m, sq_m), (n_in, nd_n, sq_n)]
        )
        want_p = bool(include_pressure or pg == 2)

        f_soa = (
            None if f_in is None else np.ascontiguousarray(f_in[:, :, tree.src_perm])
        )
        m_soa = (
            None if m_in is None else np.ascontiguousarray(m_in[:, :, tree.src_perm])
        )
        n_soa = (
            None if n_in is None else np.ascontiguousarray(n_in[:, :, tree.src_perm])
        )

        c0 = tree.root_center
        y0 = tree.src_soa - c0[:, None]
        x0 = tree.tgt_soa - c0[:, None]

        q_lap = (
            np.zeros((nd, 3, tree.n_src), dtype=np.float64)
            if f_soa is not None
            else None
        )
        d_lap = (
            np.zeros((nd, 3, 2, tree.n_src), dtype=np.float64)
            if m_soa is not None
            else None
        )
        inv_mu = 1.0 / self.viscosity

        if f_soa is not None:
            assert q_lap is not None
            fs = (-0.5 * inv_mu) * f_soa
            q_lap[:, 0:2, :] = fs
            q_lap[:, 2, :] = np.sum(fs * y0[None, :, :], axis=1)
        if m_soa is not None and n_soa is not None:
            assert d_lap is not None
            for l_i in range(2):
                for k_i in range(2):
                    d_lap[:, l_i, k_i, :] = 0.5 * (
                        m_soa[:, l_i, :] * n_soa[:, k_i, :]
                        + n_soa[:, l_i, :] * m_soa[:, k_i, :]
                    )
            my = np.sum(m_soa * y0[None, :, :], axis=1)
            ny = np.sum(n_soa * y0[None, :, :], axis=1)
            for k_i in range(2):
                d_lap[:, 2, k_i, :] = 0.5 * (
                    m_soa[:, k_i, :] * ny + n_soa[:, k_i, :] * my
                )

        lap_res = self._lap_fmm.evaluate(
            charges=None if q_lap is None else q_lap.reshape(3 * nd, tree.n_src),
            dipoles=None if d_lap is None else d_lap.reshape(3 * nd, 2, tree.n_src),
            pg=pg + 1,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
            skip_list1=True,
            _pre_permuted=True,
        )
        pot_l = lap_res.pot.reshape(nd, 3, tree.n_tgt)
        assert lap_res.grad is not None
        grad_l = lap_res.grad.reshape(nd, 3, 2, tree.n_tgt)
        sc = self.scale

        vel_soa = np.ascontiguousarray(
            sc
            * (
                pot_l[:, 0:2, :]
                - np.einsum("kn,dkin->din", x0, grad_l[:, 0:2, :, :])
                + grad_l[:, 2, :, :]
            ),
            dtype=np.float64,
        )
        pres_soa = (
            np.ascontiguousarray(
                (-2.0 * sc * self.viscosity)
                * (grad_l[:, 0, 0, :] + grad_l[:, 1, 1, :]),
                dtype=np.float64,
            )
            if want_p
            else None
        )
        grad_soa: np.ndarray | None = None
        if pg == 2:
            assert lap_res.hess is not None
            hl = lap_res.hess.reshape(nd, 3, 3, tree.n_tgt)
            h_idx = ((0, 1), (1, 2))
            g_arr = np.empty((nd, 2, 2, tree.n_tgt), dtype=np.float64)
            for i in range(2):
                for j in range(2):
                    hi = h_idx[i][j]
                    g_arr[:, i, j, :] = sc * (
                        grad_l[:, j, i, :]
                        - grad_l[:, i, j, :]
                        - (
                            x0[0][None, :] * hl[:, 0, hi, :]
                            + x0[1][None, :] * hl[:, 1, hi, :]
                        )
                        + hl[:, 2, hi, :]
                    )
            grad_soa = g_arr

        tn0 = time.perf_counter()
        if self.backend == "c":
            splan = _get_stream2d_list1_plan(tree)
            if splan.has_pairs:
                from loopty import Rows

                c_f = 0.5 * sc / self.viscosity
                c_fp = sc
                c_s = -2.0 * sc
                c_sp = 2.0 * sc * self.viscosity
                bkey = ("stream_list1_stokes2d", c_f, c_fp, c_s, c_sp)
                cached = splan.bound_cache.get(bkey)
                if cached is None:
                    n_nb = splan.n_nbr_total
                    n_ta = splan.n_tgt_active
                    fx_b = np.zeros(n_nb, dtype=np.float64)
                    fy_b = np.zeros(n_nb, dtype=np.float64)
                    mx_b = np.zeros(n_nb, dtype=np.float64)
                    my_b = np.zeros(n_nb, dtype=np.float64)
                    nx_b = np.zeros(n_nb, dtype=np.float64)
                    ny_b = np.zeros(n_nb, dtype=np.float64)
                    outs = [np.zeros(n_ta, dtype=np.float64) for _ in range(7)]
                    kern = _get_classical_native_kernel(
                        "list1_stokes2d", parallel=splan.n_chunks >= 8
                    )
                    bound = kern.bind(
                        tx=splan.tx_rows,
                        ty=splan.ty_rows,
                        sx_nbr=splan.sx_nbr_rows,
                        sy_nbr=splan.sy_nbr_rows,
                        fx_nbr=Rows(fx_b, offsets=splan.nbr_offs),
                        fy_nbr=Rows(fy_b, offsets=splan.nbr_offs),
                        mx_nbr=Rows(mx_b, offsets=splan.nbr_offs),
                        my_nbr=Rows(my_b, offsets=splan.nbr_offs),
                        nx_nbr=Rows(nx_b, offsets=splan.nbr_offs),
                        ny_nbr=Rows(ny_b, offsets=splan.nbr_offs),
                        c_f=c_f,
                        c_fp=c_fp,
                        c_s=c_s,
                        c_sp=c_sp,
                        out0=Rows(outs[0], offsets=splan.tgt_offs),
                        out1=Rows(outs[1], offsets=splan.tgt_offs),
                        out2=Rows(outs[2], offsets=splan.tgt_offs),
                        out3=Rows(outs[3], offsets=splan.tgt_offs),
                        out4=Rows(outs[4], offsets=splan.tgt_offs),
                        out5=Rows(outs[5], offsets=splan.tgt_offs),
                        out6=Rows(outs[6], offsets=splan.tgt_offs),
                    )
                    cached = (fx_b, fy_b, mx_b, my_b, nx_b, ny_b, outs, bound)
                    splan.bound_cache[bkey] = cached
                fx_b, fy_b, mx_b, my_b, nx_b, ny_b, outs, bound = cached
                n_idx = splan.nbr_src_idx
                t_idx = splan.tgt_idx
                for d in range(nd):
                    if f_soa is not None:
                        fx_b[:] = f_soa[d, 0, n_idx]
                        fy_b[:] = f_soa[d, 1, n_idx]
                    else:
                        fx_b.fill(0.0)
                        fy_b.fill(0.0)
                    if m_soa is not None and n_soa is not None:
                        mx_b[:] = m_soa[d, 0, n_idx]
                        my_b[:] = m_soa[d, 1, n_idx]
                        nx_b[:] = n_soa[d, 0, n_idx]
                        ny_b[:] = n_soa[d, 1, n_idx]
                    else:
                        mx_b.fill(0.0)
                        my_b.fill(0.0)
                        nx_b.fill(0.0)
                        ny_b.fill(0.0)
                    bound()
                    vel_soa[d, 0, t_idx] += outs[0]
                    vel_soa[d, 1, t_idx] += outs[1]
                    if pres_soa is not None:
                        pres_soa[d, t_idx] += outs[2]
                    if grad_soa is not None:
                        grad_soa[d, 0, 0, t_idx] += outs[3]
                        grad_soa[d, 0, 1, t_idx] += outs[4]
                        grad_soa[d, 1, 0, t_idx] += outs[5]
                        grad_soa[d, 1, 1, t_idx] += outs[6]
        else:
            for b in tree.leaf_boxes:
                bi = int(b)
                t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
                if t1_b <= t0_b:
                    continue
                for ki in range(
                    int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
                ):
                    sb = int(tree.list1_boxes[ki])
                    s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                    if s1 <= s0:
                        continue
                    vb, pb, gb = _direct_stokes2d_numpy(
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if f_soa is None else f_soa[:, :, s0:s1],
                        None if m_soa is None else m_soa[:, :, s0:s1],
                        None if n_soa is None else n_soa[:, :, s0:s1],
                        visc=self.viscosity,
                        scale=sc,
                        pg=pg,
                        want_p=want_p,
                    )
                    vel_soa[:, :, t0_b:t1_b] += vb
                    if pres_soa is not None and pb is not None:
                        pres_soa[:, t0_b:t1_b] += pb
                    if grad_soa is not None and gb is not None:
                        grad_soa[:, :, :, t0_b:t1_b] += gb
        near_s = time.perf_counter() - tn0

        vel_out = np.ascontiguousarray(vel_soa[:, :, tree.tgt_inv_perm])
        pres_out = (
            None
            if pres_soa is None
            else np.ascontiguousarray(pres_soa[:, tree.tgt_inv_perm])
        )
        grad_out = (
            None
            if grad_soa is None
            else np.ascontiguousarray(grad_soa[:, :, :, tree.tgt_inv_perm])
        )
        if squeezed:
            vel_out = vel_out[0]
            if pres_out is not None:
                pres_out = pres_out[0]
            if grad_out is not None:
                grad_out = grad_out[0]

        lt = lap_res.timing
        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=lt.p2m_s,
            m2m_s=lt.m2m_s,
            m2l_s=lt.m2l_s,
            list3_s=lt.list3_s,
            list4_s=lt.list4_s,
            l2l_s=lt.l2l_s,
            l2p_s=lt.l2p_s,
            near_list1_s=near_s,
            far_list234_s=lt.far_list234_s,
            total_s=time.perf_counter() - t0,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=lt.order,
            backend=self.backend,
        )
        return StokesFMMResult(
            vel=vel_out, pressure=pres_out, grad=grad_out, timing=timing
        )


def stokes2d_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    forces: Any | None = None,
    doublets: Any | None = None,
    normals: Any | None = None,
    pg: int = 1,
    include_pressure: bool = True,
    viscosity: float = 1.0,
    normalization: KernelNormalization = "green",
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 2D Stokeslet + Stresslet evaluation."""
    if pg not in (1, 2):
        raise ValueError(f"pg must be 1 or 2, got {pg!r}")
    if (doublets is None) != (normals is None):
        raise ValueError(
            "doublets and normals must both be provided or both be None"
        )
    src_arr, _ = _normalize_points(sources, dim=2, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=2, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    f_in, nd_f, sq_f = _norm_vec_field(
        forces, 2, n_src, is_complex=False, name="forces"
    )
    m_in, nd_m, sq_m = _norm_vec_field(
        doublets, 2, n_src, is_complex=False, name="doublets"
    )
    n_in, nd_n, sq_n = _norm_vec_field(
        normals, 2, n_src, is_complex=False, name="normals"
    )
    nd, squeezed = _check_nd_consistency(
        [(f_in, nd_f, sq_f), (m_in, nd_m, sq_m), (n_in, nd_n, sq_n)]
    )
    want_p = bool(include_pressure or pg == 2)
    sc = _INV_2PI if normalization == "green" else 1.0
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        vel, pres, grad = _direct_stokes2d_numpy(
            src_arr,
            tgt_arr,
            f_in,
            m_in,
            n_in,
            visc=float(viscosity),
            scale=sc,
            pg=pg,
            want_p=want_p,
        )
    else:
        aot_lib = _get_classical_aot_lib()
        vel = np.zeros((nd, 2, n_tgt), dtype=np.float64)
        pres = np.zeros((nd, n_tgt), dtype=np.float64) if want_p else None
        grad = np.zeros((nd, 2, 2, n_tgt), dtype=np.float64) if pg == 2 else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t), n_tt = _pad_targets_w4(tgt_arr, 2)
            src_den = np.zeros((nd, 6, n_src), dtype=np.float64)
            if f_in is not None:
                src_den[:, 0:2, :] = f_in
            if m_in is not None and n_in is not None:
                src_den[:, 2:4, :] = m_in
                src_den[:, 4:6, :] = n_in
            out_t = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            visc_f = float(viscosity)
            aot_lib.classical_direct_stokes2d_f64(
                tx_t, ty_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                src_den,
                0.5 * sc / visc_f, sc, -2.0 * sc, 2.0 * sc * visc_f, out_t,
            )
            flat = out_t.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            vel[:] = flat[:, 0:2, :]
            if pres is not None:
                pres[:] = flat[:, 2, :]
            if grad is not None:
                grad[:] = flat[:, 3:7, :].reshape(nd, 2, 2, n_tgt)
    if squeezed:
        vel = vel[0]
        if pres is not None:
            pres = pres[0]
        if grad is not None:
            grad = grad[0]
    return vel, pres, grad


# ---------------------------------------------------------------------------
# 11. Pillar 4b: AdaptiveBiharmonic2DFMM (Scalar r^2 log r + FMM2D bhfmm2d)
# ---------------------------------------------------------------------------


def _direct_bh2d_scalar_numpy(
    src: np.ndarray,
    tgt: np.ndarray,
    q: np.ndarray | None,
    dip: np.ndarray | None,
    *,
    scale: float,
    pg: int,
    include_dip_lin: bool = True,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 2D scalar biharmonic direct summation."""
    n_tgt = int(tgt.shape[1])
    nd = int(q.shape[0]) if q is not None else int(dip.shape[0])  # type: ignore[union-attr]
    pot = np.zeros((nd, n_tgt), dtype=np.float64)
    grad = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
    hess = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
    dip_c = 1.0 if include_dip_lin else 0.0

    chunk = 128
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        dx = tgt[0, i0:i1, None] - src[0, None, :]
        dy = tgt[1, i0:i1, None] - src[1, None, :]
        r2 = dx * dx + dy * dy
        mask = r2 > 0.0
        sr2 = np.where(mask, r2, 1.0)
        lr = np.where(mask, 0.5 * np.log(sr2), 0.0)
        ir2 = np.where(mask, 1.0 / sr2, 0.0)
        a0 = np.where(mask, r2 * lr, 0.0)
        a1 = np.where(mask, 2.0 * lr + 1.0, 0.0)
        a1_d = np.where(mask, 2.0 * lr + dip_c, 0.0)
        a2 = 2.0 * ir2
        a3 = -4.0 * ir2 * ir2
        dl = (dx, dy)
        if q is not None:
            pot[:, i0:i1] += scale * (q @ a0.T)
            if grad is not None:
                grad[:, 0, i0:i1] += scale * (q @ (a1 * dx).T)
                grad[:, 1, i0:i1] += scale * (q @ (a1 * dy).T)
            if hess is not None:
                hess[:, 0, i0:i1] += scale * (q @ (a1 + a2 * dx * dx).T)
                hess[:, 1, i0:i1] += scale * (q @ (a2 * dx * dy).T)
                hess[:, 2, i0:i1] += scale * (q @ (a1 + a2 * dy * dy).T)
        if dip is not None:
            pot[:, i0:i1] -= scale * (
                dip[:, 0, :] @ (a1_d * dx).T + dip[:, 1, :] @ (a1_d * dy).T
            )
            if grad is not None:
                for a in range(2):
                    acc = np.zeros((nd, i1 - i0), dtype=np.float64)
                    for b in range(2):
                        mat = (a1_d if a == b else 0.0) + a2 * dl[a] * dl[b]
                        acc -= dip[:, b, :] @ mat.T
                    grad[:, a, i0:i1] += scale * acc
                if not include_dip_lin:
                    coinc = (~mask).astype(np.float64)
                    grad[:, 0, i0:i1] += scale * (dip[:, 0, :] @ coinc.T)
                    grad[:, 1, i0:i1] += scale * (dip[:, 1, :] @ coinc.T)
            if hess is not None:
                for h_i, (a, b) in enumerate(((0, 0), (0, 1), (1, 1))):
                    acc = np.zeros((nd, i1 - i0), dtype=np.float64)
                    for c in range(2):
                        ta2 = (
                            (dl[c] if a == b else 0.0)
                            + (dl[b] if a == c else 0.0)
                            + (dl[a] if b == c else 0.0)
                        )
                        acc -= (
                            dip[:, c, :] @ (a2 * ta2 + a3 * dl[a] * dl[b] * dl[c]).T
                        )
                    hess[:, h_i, i0:i1] += scale * acc
    return pot, grad, hess


def _direct_bh2d_goursat_numpy(
    src: np.ndarray,
    tgt: np.ndarray,
    c1: np.ndarray | None,
    c2: np.ndarray | None,
    d1: np.ndarray | None,
    d2: np.ndarray | None,
    d3: np.ndarray | None,
    *,
    pg: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy 2D Goursat biharmonic (FMM2D ``bhfmm2d`` + Hessian)."""
    n_tgt = int(tgt.shape[1])
    nd = next(a.shape[0] for a in (c1, c2, d1, d2, d3) if a is not None)
    pot = np.zeros((nd, n_tgt), dtype=np.complex128)
    grad = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if pg >= 2 else None
    hess = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if pg == 3 else None

    chunk = 128
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        dx = tgt[0, i0:i1, None] - src[0, None, :]
        dy = tgt[1, i0:i1, None] - src[1, None, :]
        z = dx + 1j * dy
        r2 = dx * dx + dy * dy
        mask = r2 > 0.0
        sz = np.where(mask, z, 1.0 + 0.0j)
        z1 = np.where(mask, 1.0 / sz, 0.0 + 0.0j)
        zb1 = np.conj(z1)
        z2, zb2 = z1 * z1, zb1 * zb1
        z3, zb3 = z2 * z1, zb2 * zb1
        zb4 = zb2 * zb2
        two_lr = np.where(mask, np.log(np.where(mask, r2, 1.0)), 0.0)

        zz = np.zeros((nd, i1 - i0), dtype=np.complex128) if pg == 3 else None
        zb = np.zeros((nd, i1 - i0), dtype=np.complex128) if pg == 3 else None
        bb = np.zeros((nd, i1 - i0), dtype=np.complex128) if pg == 3 else None

        if c1 is not None:
            pot[:, i0:i1] += c1 @ two_lr.T
            if grad is not None:
                grad[:, 0, i0:i1] += c1 @ z1.T
                grad[:, 2, i0:i1] += c1 @ zb1.T
            if zz is not None and bb is not None:
                zz -= c1 @ z2.T
                bb -= c1 @ zb2.T
        if c2 is not None:
            pot[:, i0:i1] += c2 @ (z * zb1).T
            if grad is not None:
                grad[:, 1, i0:i1] += c2 @ zb1.T
                grad[:, 2, i0:i1] -= c2 @ (z * zb2).T
            if zb is not None and bb is not None:
                zb -= c2 @ zb2.T
                bb += 2.0 * (c2 @ (z * zb3).T)
        if d1 is not None:
            pot[:, i0:i1] += d1 @ z1.T
            if grad is not None:
                grad[:, 0, i0:i1] -= d1 @ z2.T
            if zz is not None:
                zz += 2.0 * (d1 @ z3.T)
        if d2 is not None:
            pot[:, i0:i1] += d2 @ (z * zb2).T
            if grad is not None:
                grad[:, 1, i0:i1] += d2 @ zb2.T
                grad[:, 2, i0:i1] -= 2.0 * (d2 @ (z * zb3).T)
            if zb is not None and bb is not None:
                zb -= 2.0 * (d2 @ zb3.T)
                bb += 6.0 * (d2 @ (z * zb4).T)
        if d3 is not None:
            pot[:, i0:i1] += d3 @ zb1.T
            if grad is not None:
                grad[:, 2, i0:i1] -= d3 @ zb2.T
            if bb is not None:
                bb += 2.0 * (d3 @ zb3.T)
        if hess is not None and zz is not None and zb is not None and bb is not None:
            hess[:, 0, i0:i1] = zz + 2.0 * zb + bb
            hess[:, 1, i0:i1] = 1j * (zz - bb)
            hess[:, 2, i0:i1] = -zz + 2.0 * zb - bb
    return pot, grad, hess


class AdaptiveBiharmonic2DFMM:
    """Compiled C99+OpenMP 2D Biharmonic FMM (scalar :math:`r^2\\log r` & ``bhfmm2d``).

    Provides both:

    - :meth:`evaluate`: scalar 2D biharmonic (:math:`r^2 \\log r` + dipoles) to
      potential, gradient, and full symmetric Hessian (``pg in {1, 2, 3}``) via
      an exact 4-scalar 2D Laplace decomposition + fused C99 List-1 P2P.
    - :meth:`evaluate_goursat`: complex Goursat biharmonic matching FMM2D
      ``bhfmm2d`` (plus full Hessian ``pg = 3``) via batched 2D holomorphic
      Cauchy + 2D Laplace far-field calls + fused C99 List-1 P2P.

    Parameters
    ----------
    sources:
        Source coordinates of shape ``(2, N_s)`` or ``(N_s, 2)``.
    targets:
        Optional target coordinates of shape ``(2, N_t)`` or ``(N_t, 2)``.
    tol:
        Target relative tolerance in ``(0, 0.1]``.
    normalization:
        ``'green'`` (:math:`\\frac{1}{8\\pi} r^2 \\log r`) or ``'raw'``
        (:math:`r^2 \\log r`) for :meth:`evaluate`.
    config:
        Optional :class:`~volumential.tree.adaptive.AdaptiveTreeConfig`.
    layout:
        Coordinate layout selector.
    """

    def __init__(
        self,
        sources: Any,
        targets: Any | None = None,
        *,
        tol: float = 1.0e-6,
        normalization: KernelNormalization = "green",
        config: AdaptiveTreeConfig | None = None,
        layout: PointsLayout = "auto",
    ) -> None:
        self.normalization: KernelNormalization = normalization
        self.scale: float = _INV_8PI if normalization == "green" else 1.0
        self._lap_fmm = AdaptiveClassicalFMM(
            sources,
            targets,
            kernel="laplace",
            tol=tol,
            normalization="raw",
            config=config,
            layout=layout,
        )
        if self._lap_fmm.dim != 2:
            raise ValueError(
                f"AdaptiveBiharmonic2DFMM requires 2D points, got dim={self._lap_fmm.dim}"
            )
        self.tree: AdaptiveTree = self._lap_fmm.tree
        self.tol: float = self._lap_fmm.tol
        self.backend: Literal["c", "numpy"] = self._lap_fmm.backend

    def evaluate(
        self,
        charges: Any | None = None,
        dipoles: Any | None = None,
        *,
        pg: int = 1,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> Biharmonic2DFMMResult:
        """Evaluate scalar 2D biharmonic (:math:`r^2 \\log r` + dipoles, ``pg=1..3``)."""
        if pg not in (1, 2, 3):
            raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
        t0 = time.perf_counter()
        tree = self.tree
        q_in, d_in, nd, squeezed = _normalize_densities(
            2, tree.n_src, charges, dipoles, is_complex=False
        )
        q_soa = (
            None if q_in is None else np.ascontiguousarray(q_in[:, tree.src_perm])
        )
        d_soa = (
            None if d_in is None else np.ascontiguousarray(d_in[:, :, tree.src_perm])
        )

        c0 = tree.root_center
        y0 = tree.src_soa - c0[:, None]
        x0 = tree.tgt_soa - c0[:, None]
        y02 = y0[0] * y0[0] + y0[1] * y0[1]
        x02 = x0[0] * x0[0] + x0[1] * x0[1]

        # Exact 4-charge 2D Laplace decomposition (zero Laplace dipoles needed!)
        q_lap = np.zeros((nd, 4, tree.n_src), dtype=np.float64)
        if q_soa is not None:
            q_lap[:, 0, :] += q_soa
            q_lap[:, 1, :] += q_soa * y0[0][None, :]
            q_lap[:, 2, :] += q_soa * y0[1][None, :]
            q_lap[:, 3, :] += q_soa * y02[None, :]
        if d_soa is not None:
            q_lap[:, 1, :] += d_soa[:, 0, :]
            q_lap[:, 2, :] += d_soa[:, 1, :]
            q_lap[:, 3, :] += 2.0 * (
                d_soa[:, 0, :] * y0[0][None, :] + d_soa[:, 1, :] * y0[1][None, :]
            )

        lap_res = self._lap_fmm.evaluate(
            charges=q_lap.reshape(4 * nd, tree.n_src),
            dipoles=None,
            pg=pg,
            list3_p2p_threshold=list3_p2p_threshold,
            list4_p2p_threshold=list4_p2p_threshold,
            skip_list1=True,
            _pre_permuted=True,
        )
        lp = lap_res.pot.reshape(nd, 4, tree.n_tgt)
        sc = self.scale

        pot_soa = np.ascontiguousarray(
            sc
            * (
                x02[None, :] * lp[:, 0, :]
                - 2.0 * x0[0][None, :] * lp[:, 1, :]
                - 2.0 * x0[1][None, :] * lp[:, 2, :]
                + lp[:, 3, :]
            ),
            dtype=np.float64,
        )
        grad_soa: np.ndarray | None = None
        hess_soa: np.ndarray | None = None
        if pg >= 2:
            assert lap_res.grad is not None
            lg = lap_res.grad.reshape(nd, 4, 2, tree.n_tgt)
            g_arr = np.empty((nd, 2, tree.n_tgt), dtype=np.float64)
            g_arr[:, 0, :] = sc * (
                2.0 * x0[0][None, :] * lp[:, 0, :]
                + x02[None, :] * lg[:, 0, 0, :]
                - 2.0 * lp[:, 1, :]
                - 2.0 * x0[0][None, :] * lg[:, 1, 0, :]
                - 2.0 * x0[1][None, :] * lg[:, 2, 0, :]
                + lg[:, 3, 0, :]
            )
            g_arr[:, 1, :] = sc * (
                2.0 * x0[1][None, :] * lp[:, 0, :]
                + x02[None, :] * lg[:, 0, 1, :]
                - 2.0 * x0[0][None, :] * lg[:, 1, 1, :]
                - 2.0 * lp[:, 2, :]
                - 2.0 * x0[1][None, :] * lg[:, 2, 1, :]
                + lg[:, 3, 1, :]
            )
            grad_soa = g_arr
            if pg == 3:
                assert lap_res.hess is not None
                lh = lap_res.hess.reshape(nd, 4, 3, tree.n_tgt)
                h_arr = np.empty((nd, 3, tree.n_tgt), dtype=np.float64)
                h_arr[:, 0, :] = sc * (
                    2.0 * lp[:, 0, :]
                    + 4.0 * x0[0][None, :] * lg[:, 0, 0, :]
                    + x02[None, :] * lh[:, 0, 0, :]
                    - 4.0 * lg[:, 1, 0, :]
                    - 2.0 * x0[0][None, :] * lh[:, 1, 0, :]
                    - 2.0 * x0[1][None, :] * lh[:, 2, 0, :]
                    + lh[:, 3, 0, :]
                )
                h_arr[:, 1, :] = sc * (
                    2.0 * x0[0][None, :] * lg[:, 0, 1, :]
                    + 2.0 * x0[1][None, :] * lg[:, 0, 0, :]
                    + x02[None, :] * lh[:, 0, 1, :]
                    - 2.0 * lg[:, 1, 1, :]
                    - 2.0 * lg[:, 2, 0, :]
                    - 2.0 * x0[0][None, :] * lh[:, 1, 1, :]
                    - 2.0 * x0[1][None, :] * lh[:, 2, 1, :]
                    + lh[:, 3, 1, :]
                )
                h_arr[:, 2, :] = sc * (
                    2.0 * lp[:, 0, :]
                    + 4.0 * x0[1][None, :] * lg[:, 0, 1, :]
                    + x02[None, :] * lh[:, 0, 2, :]
                    - 2.0 * x0[0][None, :] * lh[:, 1, 2, :]
                    - 4.0 * lg[:, 2, 1, :]
                    - 2.0 * x0[1][None, :] * lh[:, 2, 2, :]
                    + lh[:, 3, 2, :]
                )
                hess_soa = h_arr

        # Global linear polynomial term from dipoles: -d.(x0 - y0) across ALL pairs
        if d_soa is not None:
            d_sum = np.sum(d_soa, axis=2)  # (nd, 2)
            dy_sum = np.sum(
                d_soa[:, 0, :] * y0[0][None, :] + d_soa[:, 1, :] * y0[1][None, :],
                axis=1,
            )
            pot_soa += sc * (
                -(d_sum[:, 0:1] * x0[0][None, :] + d_sum[:, 1:2] * x0[1][None, :])
                + dy_sum[:, None]
            )
            if grad_soa is not None:
                grad_soa[:, 0, :] -= sc * d_sum[:, 0:1]
                grad_soa[:, 1, :] -= sc * d_sum[:, 1:2]

        # Fused List-1 P2P (with include_dip_lin=0 since global polynomial covers all pairs!)
        tn0 = time.perf_counter()
        if self.backend == "c":
            splan = _get_stream2d_list1_plan(tree)
            if splan.has_pairs:
                from loopty import Rows

                bkey = ("stream_list1_bh2d_scalar", float(sc))
                cached = splan.bound_cache.get(bkey)
                if cached is None:
                    n_nb = splan.n_nbr_total
                    n_ta = splan.n_tgt_active
                    q_b = np.zeros(n_nb, dtype=np.float64)
                    px_b = np.zeros(n_nb, dtype=np.float64)
                    py_b = np.zeros(n_nb, dtype=np.float64)
                    outs = [np.zeros(n_ta, dtype=np.float64) for _ in range(6)]
                    kern = _get_classical_native_kernel(
                        "list1_bh2d_scalar", parallel=splan.n_chunks >= 8
                    )
                    bound = kern.bind(
                        tx=splan.tx_rows,
                        ty=splan.ty_rows,
                        sx_nbr=splan.sx_nbr_rows,
                        sy_nbr=splan.sy_nbr_rows,
                        q_nbr=Rows(q_b, offsets=splan.nbr_offs),
                        px_nbr=Rows(px_b, offsets=splan.nbr_offs),
                        py_nbr=Rows(py_b, offsets=splan.nbr_offs),
                        scale=sc,
                        out0=Rows(outs[0], offsets=splan.tgt_offs),
                        out1=Rows(outs[1], offsets=splan.tgt_offs),
                        out2=Rows(outs[2], offsets=splan.tgt_offs),
                        out3=Rows(outs[3], offsets=splan.tgt_offs),
                        out4=Rows(outs[4], offsets=splan.tgt_offs),
                        out5=Rows(outs[5], offsets=splan.tgt_offs),
                    )
                    cached = (q_b, px_b, py_b, outs, bound)
                    splan.bound_cache[bkey] = cached
                q_b, px_b, py_b, outs, bound = cached
                n_idx = splan.nbr_src_idx
                t_idx = splan.tgt_idx
                for d in range(nd):
                    if q_soa is not None:
                        q_b[:] = q_soa[d, n_idx]
                    else:
                        q_b.fill(0.0)
                    if d_soa is not None:
                        px_b[:] = d_soa[d, 0, n_idx]
                        py_b[:] = d_soa[d, 1, n_idx]
                    else:
                        px_b.fill(0.0)
                        py_b.fill(0.0)
                    bound()
                    pot_soa[d, t_idx] += outs[0]
                    if grad_soa is not None:
                        grad_soa[d, 0, t_idx] += outs[1]
                        grad_soa[d, 1, t_idx] += outs[2]
                    if hess_soa is not None:
                        hess_soa[d, 0, t_idx] += outs[3]
                        hess_soa[d, 1, t_idx] += outs[4]
                        hess_soa[d, 2, t_idx] += outs[5]
        else:
            for b in tree.leaf_boxes:
                bi = int(b)
                t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
                if t1_b <= t0_b:
                    continue
                for ki in range(
                    int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
                ):
                    sb = int(tree.list1_boxes[ki])
                    s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                    if s1 <= s0:
                        continue
                    pb, gb, hb = _direct_bh2d_scalar_numpy(
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if q_soa is None else q_soa[:, s0:s1],
                        None if d_soa is None else d_soa[:, :, s0:s1],
                        scale=sc,
                        pg=pg,
                        include_dip_lin=False,
                    )
                    pot_soa[:, t0_b:t1_b] += pb
                    if grad_soa is not None and gb is not None:
                        grad_soa[:, :, t0_b:t1_b] += gb
                    if hess_soa is not None and hb is not None:
                        hess_soa[:, :, t0_b:t1_b] += hb
        near_s = time.perf_counter() - tn0

        pot_out = np.ascontiguousarray(pot_soa[:, tree.tgt_inv_perm])
        grad_out = (
            None
            if grad_soa is None
            else np.ascontiguousarray(grad_soa[:, :, tree.tgt_inv_perm])
        )
        hess_out = (
            None
            if hess_soa is None
            else np.ascontiguousarray(hess_soa[:, :, tree.tgt_inv_perm])
        )
        if squeezed:
            pot_out = pot_out[0]
            if grad_out is not None:
                grad_out = grad_out[0]
            if hess_out is not None:
                hess_out = hess_out[0]

        lt = lap_res.timing
        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=lt.p2m_s,
            m2m_s=lt.m2m_s,
            m2l_s=lt.m2l_s,
            list3_s=lt.list3_s,
            list4_s=lt.list4_s,
            l2l_s=lt.l2l_s,
            l2p_s=lt.l2p_s,
            near_list1_s=near_s,
            far_list234_s=lt.far_list234_s,
            total_s=time.perf_counter() - t0,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=lt.order,
            backend=self.backend,
        )
        return Biharmonic2DFMMResult(
            pot=pot_out, grad=grad_out, hess=hess_out, timing=timing
        )

    def evaluate_goursat(
        self,
        charge1: Any | None = None,
        charge2: Any | None = None,
        dip1: Any | None = None,
        dip2: Any | None = None,
        dip3: Any | None = None,
        *,
        pg: int = 1,
        list3_p2p_threshold: int | None = None,
        list4_p2p_threshold: int | None = None,
    ) -> Biharmonic2DFMMResult:
        """Evaluate FMM2D ``bhfmm2d`` Goursat biharmonic potential, gradient, & Hessian."""
        if pg not in (1, 2, 3):
            raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
        t0 = time.perf_counter()
        tree = self.tree
        c1_in, n1, sq1 = _norm_scalar_field(
            charge1, tree.n_src, is_complex=True, name="charge1"
        )
        c2_in, n2, sq2 = _norm_scalar_field(
            charge2, tree.n_src, is_complex=True, name="charge2"
        )
        d1_in, n3, sq3 = _norm_scalar_field(
            dip1, tree.n_src, is_complex=True, name="dip1"
        )
        d2_in, n4, sq4 = _norm_scalar_field(
            dip2, tree.n_src, is_complex=True, name="dip2"
        )
        d3_in, n5, sq5 = _norm_scalar_field(
            dip3, tree.n_src, is_complex=True, name="dip3"
        )
        nd, squeezed = _check_nd_consistency(
            [
                (c1_in, n1, sq1),
                (c2_in, n2, sq2),
                (d1_in, n3, sq3),
                (d2_in, n4, sq4),
                (d3_in, n5, sq5),
            ]
        )

        c1_s = (
            None if c1_in is None else np.ascontiguousarray(c1_in[:, tree.src_perm])
        )
        c2_s = (
            None if c2_in is None else np.ascontiguousarray(c2_in[:, tree.src_perm])
        )
        d1_s = (
            None if d1_in is None else np.ascontiguousarray(d1_in[:, tree.src_perm])
        )
        d2_s = (
            None if d2_in is None else np.ascontiguousarray(d2_in[:, tree.src_perm])
        )
        d3_s = (
            None if d3_in is None else np.ascontiguousarray(d3_in[:, tree.src_perm])
        )

        c0 = tree.root_center
        zs0 = (tree.src_soa[0] - c0[0]) + 1j * (tree.src_soa[1] - c0[1])
        zt0 = (tree.tgt_soa[0] - c0[0]) + 1j * (tree.tgt_soa[1] - c0[1])

        pot_soa = np.zeros((nd, tree.n_tgt), dtype=np.complex128)
        grad_soa = (
            np.zeros((nd, 3, tree.n_tgt), dtype=np.complex128) if pg >= 2 else None
        )
        zz_soa = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg == 3 else None
        zb_soa = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg == 3 else None
        bb_soa = np.zeros((nd, tree.n_tgt), dtype=np.complex128) if pg == 3 else None

        order = _select_order_classical(
            2, "laplace", self.tol, has_dipoles=True, pg=pg
        )
        p2m_s = m2m_s = m2l_s = list3_s = list4_s = l2l_s = l2p_s = 0.0

        # Part A: 2*c1 * log|z - z_j| via 2*nd real 2D Laplace far-field
        if c1_s is not None:
            q_c1 = np.ascontiguousarray(
                np.concatenate([2.0 * np.real(c1_s), 2.0 * np.imag(c1_s)], axis=0)
            )
            lres = self._lap_fmm.evaluate(
                charges=q_c1,
                dipoles=None,
                pg=pg,
                list3_p2p_threshold=list3_p2p_threshold,
                list4_p2p_threshold=list4_p2p_threshold,
                skip_list1=True,
                _pre_permuted=True,
            )
            lt = lres.timing
            p2m_s += lt.p2m_s
            m2m_s += lt.m2m_s
            m2l_s += lt.m2l_s
            list3_s += lt.list3_s
            list4_s += lt.list4_s
            l2l_s += lt.l2l_s
            l2p_s += lt.l2p_s
            pot_soa += lres.pot[:nd] + 1j * lres.pot[nd:]
            if grad_soa is not None:
                assert lres.grad is not None
                gx = lres.grad[:nd, 0, :] + 1j * lres.grad[nd:, 0, :]
                gy = lres.grad[:nd, 1, :] + 1j * lres.grad[nd:, 1, :]
                grad_soa[:, 0, :] += 0.5 * (gx - 1j * gy)
                grad_soa[:, 2, :] += 0.5 * (gx + 1j * gy)
            if pg == 3:
                assert (
                    lres.hess is not None
                    and zz_soa is not None
                    and bb_soa is not None
                )
                hxx = lres.hess[:nd, 0, :] + 1j * lres.hess[nd:, 0, :]
                hxy = lres.hess[:nd, 1, :] + 1j * lres.hess[nd:, 1, :]
                # Harmonic: hyy = -hxx => d_z^2 = (hxx - i*hxy)/2, d_zb^2 = (hxx + i*hxy)/2
                zz_soa += 0.5 * (hxx - 1j * hxy)
                bb_soa += 0.5 * (hxx + 1j * hxy)

        # Part B: Holomorphic Cauchy batch for [H1, conj(A1), conj(A2)]
        has_cauchy = any(x is not None for x in (c2_s, d1_s, d2_s, d3_s))
        if has_cauchy:
            a_c = np.zeros((nd, 3, tree.n_src), dtype=np.complex128)
            b_c = np.zeros((nd, 3, tree.n_src), dtype=np.complex128)
            if d1_s is not None:
                a_c[:, 0, :] += d1_s
            if c2_s is not None:
                a_c[:, 1, :] += np.conj(c2_s)
                a_c[:, 2, :] -= np.conj(zs0[None, :] * c2_s)
            if d2_s is not None:
                b_c[:, 1, :] += np.conj(d2_s)
                b_c[:, 2, :] -= np.conj(zs0[None, :] * d2_s)
            if d3_s is not None:
                a_c[:, 2, :] += np.conj(d3_s)

            a_flat = a_c.reshape(3 * nd, tree.n_src)
            b_flat = b_c.reshape(3 * nd, tree.n_src)
            has_a = 1 if np.any(a_flat != 0.0) else 0
            has_b = 1 if np.any(b_flat != 0.0) else 0
            if self.backend == "c":
                f0_f, f1_f, f2_f, t_c = _eval_cauchy2d_far_loopty(
                    tree, a_flat, b_flat, order=order, pg=pg
                )
                f0 = f0_f.reshape(nd, 3, tree.n_tgt)
                f1 = None if f1_f is None else f1_f.reshape(nd, 3, tree.n_tgt)
                f2 = None if f2_f is None else f2_f.reshape(nd, 3, tree.n_tgt)
                p2m_s += t_c[0]
                m2m_s += t_c[1]
                m2l_s += t_c[2]
                list3_s += t_c[3]
                list4_s += t_c[4]
                l2l_s += t_c[5]
                l2p_s += t_c[6]
            else:
                f0_f, f1_f, f2_f, tm = _eval_cauchy2d_far_np(
                    tree,
                    a_flat if has_a else None,
                    b_flat if has_b else None,
                    order=order,
                    pg=pg,
                )
                f0 = f0_f.reshape(nd, 3, tree.n_tgt)
                f1 = None if f1_f is None else f1_f.reshape(nd, 3, tree.n_tgt)
                f2 = None if f2_f is None else f2_f.reshape(nd, 3, tree.n_tgt)
                p2m_s += tm["p2m_s"]
                m2m_s += tm["m2m_s"]
                m2l_s += tm["m2l_s"]
                list3_s += tm["list3_s"]
                list4_s += tm["list4_s"]
                l2l_s += tm["l2l_s"]
                l2p_s += tm["l2p_s"]

            h1 = f0[:, 0, :]
            a1 = np.conj(f0[:, 1, :])
            a2 = np.conj(f0[:, 2, :])
            pot_soa += h1 + zt0[None, :] * a1 + a2
            if grad_soa is not None:
                assert f1 is not None
                grad_soa[:, 0, :] += f1[:, 0, :]
                grad_soa[:, 1, :] += a1
                grad_soa[:, 2, :] += zt0[None, :] * np.conj(f1[:, 1, :]) + np.conj(
                    f1[:, 2, :]
                )
            if pg == 3:
                assert f1 is not None and f2 is not None
                assert (
                    zz_soa is not None and zb_soa is not None and bb_soa is not None
                )
                zz_soa += f2[:, 0, :]
                zb_soa += np.conj(f1[:, 1, :])
                bb_soa += zt0[None, :] * np.conj(f2[:, 1, :]) + np.conj(f2[:, 2, :])

        hess_soa: np.ndarray | None = None
        if pg == 3:
            assert zz_soa is not None and zb_soa is not None and bb_soa is not None
            h_arr = np.empty((nd, 3, tree.n_tgt), dtype=np.complex128)
            h_arr[:, 0, :] = zz_soa + 2.0 * zb_soa + bb_soa
            h_arr[:, 1, :] = 1j * (zz_soa - bb_soa)
            h_arr[:, 2, :] = -zz_soa + 2.0 * zb_soa - bb_soa
            hess_soa = h_arr

        # Fused List-1 Goursat P2P
        tn0 = time.perf_counter()
        if self.backend == "c":
            plan = _get_list1_tile_plan(tree)
            if plan.has_pairs:
                er_list = []
                ei_list = []
                for slot, arr in enumerate((c1_s, c2_s, d1_s, d2_s, d3_s)):
                    if arr is not None:
                        er_list.append((slot, np.real(arr)))
                        ei_list.append((slot, np.imag(arr)))
                den_r = _pack_src_tiles(plan, nd, 5, er_list)
                den_i = _pack_src_tiles(plan, nd, 5, ei_list)
                out_r = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                out_i = np.zeros((nd, 7, plan.n_tt, _P2P_W), dtype=np.float64)
                kern = _get_classical_native_kernel("list1_bh2d_goursat", pg=3)
                kern(
                    tx=plan.tx, ty=plan.ty, sx=plan.sx, sy=plan.sy,
                    den_r=den_r, den_i=den_i, nbr_tile=plan.nbr_tiles_rows,
                    out_r=out_r, out_i=out_i,
                )
                fr = out_r.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                fi = out_i.reshape(nd, 7, plan.n_tt * _P2P_W)[:, :, plan.tgt_lane_of_pt]
                pot_soa += fr[:, 0, :] + 1j * fi[:, 0, :]
                if grad_soa is not None:
                    grad_soa += fr[:, 1:4, :] + 1j * fi[:, 1:4, :]
                if hess_soa is not None:
                    hess_soa += fr[:, 4:7, :] + 1j * fi[:, 4:7, :]
        else:
            for b in tree.leaf_boxes:
                bi = int(b)
                t0_b, t1_b = int(tree.tgt_start[bi]), int(tree.tgt_end[bi])
                if t1_b <= t0_b:
                    continue
                for ki in range(
                    int(tree.list1_offsets[bi]), int(tree.list1_offsets[bi + 1])
                ):
                    sb = int(tree.list1_boxes[ki])
                    s0, s1 = int(tree.src_start[sb]), int(tree.src_end[sb])
                    if s1 <= s0:
                        continue
                    pb, gb, hb = _direct_bh2d_goursat_numpy(
                        tree.src_soa[:, s0:s1],
                        tree.tgt_soa[:, t0_b:t1_b],
                        None if c1_s is None else c1_s[:, s0:s1],
                        None if c2_s is None else c2_s[:, s0:s1],
                        None if d1_s is None else d1_s[:, s0:s1],
                        None if d2_s is None else d2_s[:, s0:s1],
                        None if d3_s is None else d3_s[:, s0:s1],
                        pg=pg,
                    )
                    pot_soa[:, t0_b:t1_b] += pb
                    if grad_soa is not None and gb is not None:
                        grad_soa[:, :, t0_b:t1_b] += gb
                    if hess_soa is not None and hb is not None:
                        hess_soa[:, :, t0_b:t1_b] += hb
        near_s = time.perf_counter() - tn0

        pot_out = np.ascontiguousarray(pot_soa[:, tree.tgt_inv_perm])
        grad_out = (
            None
            if grad_soa is None
            else np.ascontiguousarray(grad_soa[:, :, tree.tgt_inv_perm])
        )
        hess_out = (
            None
            if hess_soa is None
            else np.ascontiguousarray(hess_soa[:, :, tree.tgt_inv_perm])
        )
        if squeezed:
            pot_out = pot_out[0]
            if grad_out is not None:
                grad_out = grad_out[0]
            if hess_out is not None:
                hess_out = hess_out[0]

        far_s = p2m_s + m2m_s + m2l_s + list3_s + list4_s + l2l_s + l2p_s
        timing = AdaptiveFMMTiming(
            tree_build_s=tree.tree_build_s,
            list_build_s=tree.list_build_s,
            p2m_s=p2m_s,
            m2m_s=m2m_s,
            m2l_s=m2l_s,
            list3_s=list3_s,
            list4_s=list4_s,
            l2l_s=l2l_s,
            l2p_s=l2p_s,
            near_list1_s=near_s,
            far_list234_s=far_s,
            total_s=time.perf_counter() - t0,
            peak_rss_mb=_peak_rss_mb(),
            n_boxes=tree.n_boxes,
            n_leaves=tree.n_leaves,
            max_depth=tree.max_depth,
            order=order,
            backend=self.backend,
        )
        return Biharmonic2DFMMResult(
            pot=pot_out, grad=grad_out, hess=hess_out, timing=timing
        )


def biharmonic2d_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    charges: Any | None = None,
    dipoles: Any | None = None,
    pg: int = 1,
    normalization: KernelNormalization = "green",
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise scalar 2D biharmonic (:math:`r^2 \\log r` + dipoles) evaluation."""
    if pg not in (1, 2, 3):
        raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
    src_arr, _ = _normalize_points(sources, dim=2, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=2, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    q_in, d_in, nd, squeezed = _normalize_densities(
        2, n_src, charges, dipoles, is_complex=False
    )
    sc = _INV_8PI if normalization == "green" else 1.0
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        pot, grad, hess = _direct_bh2d_scalar_numpy(
            src_arr, tgt_arr, q_in, d_in, scale=sc, pg=pg
        )
    else:
        aot_lib = _get_classical_aot_lib()
        pot = np.zeros((nd, n_tgt), dtype=np.float64)
        grad = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
        hess = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t), n_tt = _pad_targets_w4(tgt_arr, 2)
            src_den = np.zeros((nd, 3, n_src), dtype=np.float64)
            if q_in is not None:
                src_den[:, 0, :] = q_in
            if d_in is not None:
                src_den[:, 1, :] = d_in[:, 0, :]
                src_den[:, 2, :] = d_in[:, 1, :]
            out_t = np.zeros((nd, 6, n_tt, _P2P_W), dtype=np.float64)
            aot_lib.classical_direct_bh2d_scalar_f64(
                tx_t, ty_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                src_den, sc, out_t,
            )
            flat = out_t.reshape(nd, 6, n_tt * _P2P_W)[:, :, :n_tgt]
            pot[:] = flat[:, 0, :]
            if grad is not None:
                grad[:] = flat[:, 1:3, :]
            if hess is not None:
                hess[:] = flat[:, 3:6, :]
    if squeezed:
        pot = pot[0]
        if grad is not None:
            grad = grad[0]
        if hess is not None:
            hess = hess[0]
    return pot, grad, hess


def biharmonic2d_goursat_direct_eval(
    sources: Any,
    *,
    targets: Any | None = None,
    charge1: Any | None = None,
    charge2: Any | None = None,
    dip1: Any | None = None,
    dip2: Any | None = None,
    dip3: Any | None = None,
    pg: int = 1,
    backend: AdaptiveBackendMode = "auto",
    layout: PointsLayout = "auto",
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Direct pairwise 2D Goursat biharmonic (FMM2D ``bhfmm2d`` + Hessian) evaluation."""
    if pg not in (1, 2, 3):
        raise ValueError(f"pg must be 1, 2, or 3, got {pg!r}")
    src_arr, _ = _normalize_points(sources, dim=2, layout=layout, name="sources")
    tgt_arr = (
        src_arr
        if targets is None
        else _normalize_points(targets, dim=2, layout=layout, name="targets")[0]
    )
    n_src, n_tgt = int(src_arr.shape[1]), int(tgt_arr.shape[1])
    c1_in, n1, sq1 = _norm_scalar_field(
        charge1, n_src, is_complex=True, name="charge1"
    )
    c2_in, n2, sq2 = _norm_scalar_field(
        charge2, n_src, is_complex=True, name="charge2"
    )
    d1_in, n3, sq3 = _norm_scalar_field(dip1, n_src, is_complex=True, name="dip1")
    d2_in, n4, sq4 = _norm_scalar_field(dip2, n_src, is_complex=True, name="dip2")
    d3_in, n5, sq5 = _norm_scalar_field(dip3, n_src, is_complex=True, name="dip3")
    nd, squeezed = _check_nd_consistency(
        [
            (c1_in, n1, sq1),
            (c2_in, n2, sq2),
            (d1_in, n3, sq3),
            (d2_in, n4, sq4),
            (d3_in, n5, sq5),
        ]
    )
    resolved = _resolve_backend(backend)
    if resolved == "numpy":
        pot, grad, hess = _direct_bh2d_goursat_numpy(
            src_arr, tgt_arr, c1_in, c2_in, d1_in, d2_in, d3_in, pg=pg
        )
    else:
        aot_lib = _get_classical_aot_lib()
        pot = np.zeros((nd, n_tgt), dtype=np.complex128)
        grad = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if pg >= 2 else None
        hess = np.zeros((nd, 3, n_tgt), dtype=np.complex128) if pg == 3 else None
        if n_src > 0 and n_tgt > 0:
            (tx_t, ty_t), n_tt = _pad_targets_w4(tgt_arr, 2)
            den_r = np.zeros((nd, 5, n_src), dtype=np.float64)
            den_i = np.zeros((nd, 5, n_src), dtype=np.float64)
            for slot, arr in enumerate((c1_in, c2_in, d1_in, d2_in, d3_in)):
                if arr is not None:
                    den_r[:, slot, :] = np.real(arr)
                    den_i[:, slot, :] = np.imag(arr)
            out_r = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            out_i = np.zeros((nd, 7, n_tt, _P2P_W), dtype=np.float64)
            aot_lib.classical_direct_bh2d_goursat_f64(
                tx_t, ty_t,
                np.ascontiguousarray(src_arr[0], dtype=np.float64),
                np.ascontiguousarray(src_arr[1], dtype=np.float64),
                den_r, den_i, out_r, out_i,
            )
            fr = out_r.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            fi = out_i.reshape(nd, 7, n_tt * _P2P_W)[:, :, :n_tgt]
            pot[:] = fr[:, 0, :] + 1j * fi[:, 0, :]
            if grad is not None:
                grad[:] = fr[:, 1:4, :] + 1j * fi[:, 1:4, :]
            if hess is not None:
                hess[:] = fr[:, 4:7, :] + 1j * fi[:, 4:7, :]
    if squeezed:
        pot = pot[0]
        if grad is not None:
            grad = grad[0]
        if hess is not None:
            hess = hess[0]
    return pot, grad, hess


__all__ = [
    "AdaptiveBiharmonic2DFMM",
    "AdaptiveClassicalFMM",
    "AdaptiveMaxwell3DFMM",
    "AdaptiveStokes2DFMM",
    "AdaptiveStokes3DFMM",
    "Biharmonic2DFMMResult",
    "ClassicalScalarFMMResult",
    "MaxwellFMMResult",
    "StokesFMMResult",
    "biharmonic2d_direct_eval",
    "biharmonic2d_goursat_direct_eval",
    "classical_direct_eval",
    "classical_fmm_eval",
    "classical_kernels_c_available",
    "em3d_direct_eval",
    "maxwell3d_direct_eval",
    "stokes2d_direct_eval",
    "stokes3d_direct_eval",
]
