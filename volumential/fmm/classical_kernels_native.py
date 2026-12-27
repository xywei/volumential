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
import ctypes
import hashlib
import itertools
import math
import os
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import numpy as np
from scipy.special import hankel1, iv, jv, kv, roots_legendre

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
    _cpu_isa_tag,
    _default_max_leaf_size,
    _dp,
    _eval_reduced_bessel_i_np,
    _eval_reduced_bessel_k_np,
    _eval_schmidt_solid_harmonics_np,
    _get_adaptive_clib,
    _i32p,
    _kernel_scale,
    _Level3DConePlan,
    _normalize_densities,
    _normalize_points,
    _peak_rss_mb,
    _probe_compiler,
    _resolve_backend,
    _schmidt_diff_csr,
    _schmidt_mode_parities,
    _schmidt_recurrence_tables,
    _u8p,
    adaptive_native_c_available,
    build_adaptive_tree,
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


def _eval_reduced_bessel_j_3d_np(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate reduced 3D spherical Bessel ``f_n(z) = (2n+1)!! j_n(z) / z^n``."""
    p = int(order)
    z_arr = np.asarray(z, dtype=np.complex128)
    n_pts = int(z_arr.shape[0])
    out = np.empty((n_pts, p + 1), dtype=np.complex128)
    if n_pts == 0:
        return out
    z2 = z_arr * z_arr
    for i in range(n_pts):
        zi = z_arr[i]
        az = abs(zi)
        if az < 1.0e-14:
            out[i, :] = 1.0
            continue
        z2i = z2[i]
        n_start = p + 36 + math.ceil(2.0 * az)
        q_next = 0.0 + 0.0j
        q_curr = 1.0 + 0.0j
        buf = np.empty(p + 1, dtype=np.complex128)
        for n in range(n_start, 0, -1):
            if n <= p:
                buf[n] = q_curr
            coef = 1.0 / float((2 * n + 1) * (2 * n + 3))
            q_prev = q_curr - (coef * z2i) * q_next
            q_next = q_curr
            q_curr = q_prev
            if (n & 15) == 0 and abs(q_curr) > 1.0e100:
                sc = 1.0 / abs(q_curr)
                q_curr *= sc
                q_next *= sc
                if n <= p:
                    buf[n:] *= sc
        buf[0] = q_curr
        if az < 0.05:
            f0 = 1.0 - z2i / 6.0 + (z2i * z2i) / 120.0 - (z2i * z2i * z2i) / 5040.0
            f1 = 1.0 - z2i / 10.0 + (z2i * z2i) / 280.0 - (z2i * z2i * z2i) / 15120.0
        else:
            sz = np.sin(zi)
            cz = np.cos(zi)
            f0 = sz / zi
            f1 = 3.0 * (sz - zi * cz) / (zi * z2i)
        norm_fac = (f0 / buf[0]) if abs(f0) >= abs(f1) else (f1 / buf[1])
        out[i, :] = buf * norm_fac
    return out


def _eval_reduced_bessel_h_3d_np(order: int, z: np.ndarray) -> np.ndarray:
    """Evaluate reduced 3D Hankel ``g_n(z)`` with ``g_0=e^{iz}, g_1=e^{iz}(1-iz)``."""
    p = int(order)
    z_arr = np.asarray(z, dtype=np.complex128)
    n_pts = int(z_arr.shape[0])
    out = np.empty((n_pts, p + 1), dtype=np.complex128)
    if n_pts == 0:
        return out
    ez = np.exp(1j * z_arr)
    out[:, 0] = ez
    if p >= 1:
        out[:, 1] = ez * (1.0 - 1j * z_arr)
    z2 = z_arr * z_arr
    for n in range(1, p):
        coef = 1.0 / float((2 * n + 1) * (2 * n - 1))
        out[:, n + 1] = out[:, n] - (coef * z2) * out[:, n - 1]
    return out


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
# 3. Compiled C99 + OpenMP Classical Kernels, Hessian & Composite P2P Library
# ---------------------------------------------------------------------------

_CLASSICAL_C_SOURCE: str = r"""
#define _POSIX_C_SOURCE 200809L
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static inline double now_sec(void) {
#ifdef _OPENMP
    return omp_get_wtime();
#else
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + 1.0e-9 * (double)ts.tv_nsec;
#endif
}

static inline double pow_int_pos(double base, int32_t e) {
    double r = 1.0;
    double b = base;
    int32_t k = e;
    while (k > 0) {
        if (k & 1) r *= b;
        b *= b;
        k >>= 1;
    }
    return r;
}

/* -------------------------------------------------------------------------
 * Special Functions (2D K0/K1, 2D H0/H1, 2D Scaled I/K/J/H,
 *                    3D Reduced i/k/j/h, 3D Schmidt Solid Harmonics + Diff)
 * ------------------------------------------------------------------------- */

static const double K0_LO[17] = {
    1.21178026048336029e+00, -2.23565260569979912e-02, 7.73418115469336242e-04,
    -4.28100668886981648e-05, 3.08170017373879882e-06, -2.63936721942189618e-07,
    2.56371303010345912e-08, -2.74270584021962804e-09, 3.16942811864732073e-10,
    -3.90233727684704599e-11, 5.06727992899413948e-12, -6.88299090925551497e-13,
    9.75690116935284556e-14, -1.41520782021336129e-14, 2.50126716724373482e-15,
    5.32253979452648559e-16, 6.77562581205058730e-16
};
static const double K0_HI[17] = {
    1.24399065086846194e+00, -9.17485269102552917e-03, 1.44455093177430681e-04,
    -4.01361417520947914e-06, 1.56783181104458436e-07, -7.77011033292751563e-09,
    4.61118176322289044e-10, -3.15861585253220664e-11, 2.43492807616054460e-12,
    -2.07232923631796858e-13, 1.85995010243085051e-14, -1.22777605076193780e-15,
    3.52659078410343822e-16, 2.28575328599296912e-16, 4.04904867804468847e-16,
    9.11035952560054845e-16, 5.11029127511285249e-16
};
static const double K1_LO[17] = {
    1.38721567034869420e+00, 7.57198995319939422e-02, -1.44105155647541506e-03,
    6.65011695515099364e-05, -4.36998470975571178e-06, 3.54027750226748594e-07,
    -3.31116378498814586e-08, 3.44597715068777467e-09, -3.89893450858380675e-10,
    4.72083287494275691e-11, -6.04875626710482322e-12, 8.13571432445314713e-13,
    -1.13791329300404286e-13, 1.66402839220288161e-14, -2.04411651004514100e-15,
    1.25063358362186741e-15, 3.86945377700238388e-16
};
static const double K1_HI[17] = {
    1.28189654171869516e+00, 2.83288781304973890e-02, -2.47537067390524840e-04,
    5.77197245189107451e-06, -2.06893922125192033e-07, 9.73998353865781897e-09,
    -5.58533689886577544e-10, 3.73296687678917160e-11, -2.82520412293465853e-12,
    2.37326498322812860e-13, -2.24134436500796301e-14, 2.86045696932834459e-15,
    -9.14301314397187696e-17, 1.24083749811046910e-16, 3.72251249433140731e-16,
    8.78382334188726827e-16, 4.55517976280027422e-16
};

static inline double eval_cheb16(const double *c, double u) {
    double b1 = 0.0, b2 = 0.0;
    for (int k = 16; k >= 1; --k) {
        double b0 = 2.0 * u * b1 - b2 + c[k];
        b2 = b1;
        b1 = b0;
    }
    return u * b1 - b2 + c[0];
}

static inline void bessel_k01_scalar(double x, double *k0_out, double *k1_out) {
    if (x <= 2.0) {
        const double euler = 0.57721566490153286061;
        double lx = log(0.5 * x) + euler;
        double y = 0.25 * x * x;
        double term = 1.0;
        double i0 = 1.0, k0_s = 0.0;
        double i1 = 1.0, k1_s = 1.0;
        double hk = 0.0;
        for (int k = 1; k <= 14; ++k) {
            double inv_k = 1.0 / (double)k;
            hk += inv_k;
            double term_i0 = term * y * inv_k * inv_k;
            i0 += term_i0;
            k0_s += term_i0 * hk;
            double term_i1 = term_i0 / (double)(k + 1);
            i1 += term_i1;
            k1_s += term_i1 * (2.0 * hk + 1.0 / (double)(k + 1));
            term = term_i0;
            if (term_i0 < 1.0e-18) break;
        }
        *k0_out = -lx * i0 + k0_s;
        *k1_out = 1.0 / x + (0.5 * x) * (lx * i1 - 0.5 * k1_s);
        return;
    }
    if (x > 700.0) {
        *k0_out = 0.0;
        *k1_out = 0.0;
        return;
    }
    double sc = exp(-x) / sqrt(x);
    double inv_x2 = 2.0 / x;
    if (x <= 8.0) {
        double u = (inv_x2 - 0.625) * (1.0 / 0.375);
        *k0_out = sc * eval_cheb16(K0_LO, u);
        *k1_out = sc * eval_cheb16(K1_LO, u);
    } else {
        double u = (inv_x2 - 0.125) * 8.0;
        *k0_out = sc * eval_cheb16(K0_HI, u);
        *k1_out = sc * eval_cheb16(K1_HI, u);
    }
}

static const double H_S2[28] = {
    1.55033838013672105e-04, 4.28225240807438880e-03, 2.56296142551324553e-02,
    8.71928813879458836e-02, 2.20313989892874373e-01, 4.62747139562180332e-01,
    8.56294695852853116e-01, 1.44413377250267660e+00, 2.26797078663298368e+00,
    3.36517089381337575e+00, 4.76601159696936794e+00, 6.49120485602404163e+00,
    8.54981993335039903e+00, 1.09377205679742477e+01, 1.36366057722919241e+01,
    1.66137147578860578e+01, 1.98222246101477602e+01, 2.32023358853342216e+01,
    2.66830079166141658e+01, 3.01842739053916738e+01, 3.36200373804070551e+01,
    3.69012277185208220e+01, 3.99391743145039655e+01, 4.26490475960382298e+01,
    4.49532111746024228e+01, 4.67843343650731001e+01, 4.80881373555808409e+01,
    4.88258374149617822e+01
};
static const double H_WS[28] = {
    3.19300384556674352e-02, 7.36463456171695396e-02, 1.12241119365467240e-01,
    1.42016553383304045e-01, 1.54737789106630108e-01, 1.43824403969025849e-01,
    1.10966469800132861e-01, 6.86372467999949165e-02, 3.28165996488834974e-02,
    1.17234127442774529e-02, 3.04296112993053623e-03, 5.62999331549861792e-04,
    7.36550764793106490e-05, 6.84627935632562241e-06, 4.60620926605125766e-07,
    2.31791582137979610e-08, 9.13943949046350366e-10, 2.99572883581621846e-11,
    8.75479752500078356e-13, 2.46715922743036143e-14, 7.29025077047311710e-16,
    2.46079965727367346e-17, 1.03142604929997742e-18, 5.79470735517306692e-20,
    4.64809289147657931e-21, 5.53483316995751383e-22, 9.65157659911883849e-23,
    1.99285182322151276e-23
};

static inline void csqrt_principal(double ar, double ai, double *rr, double *ri) {
    double mag = hypot(ar, ai);
    if (ar >= 0.0) {
        double u = sqrt(0.5 * (mag + ar));
        *rr = u;
        *ri = (u > 0.0) ? (0.5 * ai / u) : 0.0;
    } else {
        double v = sqrt(0.5 * (mag - ar));
        if (ai < 0.0) v = -v;
        *rr = (v != 0.0) ? (0.5 * ai / v) : 0.0;
        *ri = v;
    }
}

static inline void hankel1_01_complex(
    double zr, double zi,
    double *h0r, double *h0i,
    double *h1r, double *h1i
) {
    double zmag = hypot(zr, zi);
    if (zmag <= 6.0) {
        const double euler = 0.57721566490153286061;
        const double two_over_pi = 2.0 / M_PI;
        double yr = -0.25 * (zr * zr - zi * zi);
        double yi = -0.5 * zr * zi;
        double tr = 1.0, ti = 0.0;
        double j0r = 1.0, j0i = 0.0;
        double s0r = 0.0, s0i = 0.0;
        double j1r = 1.0, j1i = 0.0;
        double s1r = 1.0, s1i = 0.0;
        double hk = 0.0;
        for (int k = 1; k <= 26; ++k) {
            double inv_k = 1.0 / (double)k;
            hk += inv_k;
            double nr = (tr * yr - ti * yi) * (inv_k * inv_k);
            double ni = (tr * yi + ti * yr) * (inv_k * inv_k);
            j0r += nr; j0i += ni;
            s0r += nr * hk; s0i += ni * hk;
            double inv_kp1 = 1.0 / (double)(k + 1);
            double n1r = nr * inv_kp1, n1i = ni * inv_kp1;
            j1r += n1r; j1i += n1i;
            double h_sum = 2.0 * hk + inv_kp1;
            s1r += n1r * h_sum; s1i += n1i * h_sum;
            tr = nr; ti = ni;
            if (fabs(tr) + fabs(ti) < 1.0e-18) break;
        }
        double half_zr = 0.5 * zr, half_zi = 0.5 * zi;
        double J1r = half_zr * j1r - half_zi * j1i;
        double J1i = half_zr * j1i + half_zi * j1r;
        double lr = log(0.5 * zmag) + euler;
        double li = atan2(zi, zr);
        double y0r = two_over_pi * (lr * j0r - li * j0i - s0r);
        double y0i = two_over_pi * (lr * j0i + li * j0r - s0i);
        double inv_z2 = 1.0 / (zr * zr + zi * zi);
        double izr = zr * inv_z2, izi = -zi * inv_z2;
        double q1r = 0.25 * (zr * s1r - zi * s1i);
        double q1i = 0.25 * (zr * s1i + zi * s1r);
        double y1r = two_over_pi * (-izr + lr * J1r - li * J1i - q1r);
        double y1i = two_over_pi * (-izi + lr * J1i + li * J1r - q1i);
        *h0r = j0r - y0i;
        *h0i = j0i + y0r;
        *h1r = J1r - y1i;
        *h1i = J1i + y1r;
        return;
    }
    if (zi > 700.0) {
        *h0r = 0.0; *h0i = 0.0; *h1r = 0.0; *h1i = 0.0;
        return;
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double iz2r = 0.5 * zi * inv_z2;
    double iz2i = 0.5 * zr * inv_z2;
    double sum0r = 0.0, sum0i = 0.0;
    double sum1r = 0.0, sum1i = 0.0;
    for (int q = 0; q < 28; ++q) {
        double s2 = H_S2[q];
        double ws = H_WS[q];
        double ar = 1.0 + s2 * iz2r;
        double ai = s2 * iz2i;
        double sr, si;
        csqrt_principal(ar, ai, &sr, &si);
        double inv_sm2 = 1.0 / (sr * sr + si * si);
        sum0r += ws * (sr * inv_sm2);
        sum0i += ws * (-si * inv_sm2);
        double ws2 = ws * s2;
        sum1r += ws2 * sr;
        sum1i += ws2 * si;
    }
    double fac_z_r = (2.0 / M_PI) * zr * inv_z2;
    double fac_z_i = -(2.0 / M_PI) * zi * inv_z2;
    double sqr, sqi;
    csqrt_principal(fac_z_r, fac_z_i, &sqr, &sqi);
    double em = exp(-zi);
    double ph0 = zr - 0.25 * M_PI;
    double e0r = em * cos(ph0), e0i = em * sin(ph0);
    double p0r = sqr * e0r - sqi * e0i;
    double p0i = sqr * e0i + sqi * e0r;
    double c0 = 2.0 / sqrt(M_PI);
    *h0r = c0 * (p0r * sum0r - p0i * sum0i);
    *h0i = c0 * (p0r * sum0i + p0i * sum0r);
    double p1r = p0i, p1i = -p0r;
    double c1 = 4.0 / sqrt(M_PI);
    *h1r = c1 * (p1r * sum1r - p1i * sum1i);
    *h1i = c1 * (p1r * sum1i + p1i * sum1r);
}

static inline void eval_scaled_bessel_i_2d(
    int32_t p, double x, double s, double *rn_out
) {
    if (x == 0.0) {
        rn_out[0] = 1.0;
        for (int32_t n = 1; n <= p; ++n) rn_out[n] = 0.0;
        return;
    }
    double x_over_s = x / s;
    double s2 = s * s;
    int32_t n_start = p + 32;
    int32_t nx = (int32_t)ceil(x + 5.0 * sqrt(x > 1.0 ? x : 1.0) + 32.0);
    if (nx > n_start) n_start = nx;
    double q_next = 0.0, q_curr = 1.0;
    double stack_buf[160];
    double *tmp = (p + 1 <= 160) ? stack_buf : (double *)malloc((size_t)(p + 1) * sizeof(double));
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) tmp[n] = q_curr;
        double q_prev = (2.0 * (double)n / x_over_s) * q_curr + s2 * q_next;
        q_next = q_curr;
        q_curr = q_prev;
        if ((n & 15) == 0 && q_curr > 1.0e100) {
            double sc = 1.0 / q_curr;
            q_curr *= sc; q_next *= sc;
            for (int32_t k = n; k <= p; ++k) tmp[k] *= sc;
        }
    }
    tmp[0] = q_curr;
    double sum_e = tmp[0];
    double sp = s;
    for (int32_t k = 1; k <= p; ++k) {
        sum_e += 2.0 * sp * tmp[k];
        sp *= s;
    }
    double sc = exp(x) / sum_e;
    for (int32_t n = 0; n <= p; ++n) rn_out[n] = tmp[n] * sc;
    if (tmp != stack_buf) free(tmp);
}

static inline void eval_scaled_bessel_k_2d(
    int32_t p, double x, double s, double *un_out
) {
    double k0, k1;
    bessel_k01_scalar(x, &k0, &k1);
    un_out[0] = k0;
    if (p >= 1) un_out[1] = s * k1;
    double inv_xs = s / x;
    double s2 = s * s;
    for (int32_t n = 1; n < p; ++n) {
        un_out[n + 1] = s2 * un_out[n - 1] + (2.0 * (double)n * inv_xs) * un_out[n];
    }
}

static inline void eval_scaled_bessel_j_2d_cplx(
    int32_t p, double zr, double zi, double s, double *rr_out, double *ri_out
) {
    double zmag = hypot(zr, zi);
    if (zmag == 0.0) {
        rr_out[0] = 1.0; ri_out[0] = 0.0;
        for (int32_t n = 1; n <= p; ++n) { rr_out[n] = 0.0; ri_out[n] = 0.0; }
        return;
    }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double szr = s * zr * inv_z2;
    double szi = -s * zi * inv_z2;
    double s2 = s * s;
    int32_t n_start = p + 36;
    int32_t nz = (int32_t)ceil(zmag + 5.0 * sqrt(zmag > 1.0 ? zmag : 1.0) + 36.0);
    if (nz > n_start) n_start = nz;
    double qnr = 0.0, qni = 0.0;
    double qcr = 1.0, qci = 0.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) { rr_out[n] = qcr; ri_out[n] = qci; }
        double fac = 2.0 * (double)n;
        double pr = fac * (szr * qcr - szi * qci) - s2 * qnr;
        double pi = fac * (szr * qci + szi * qcr) - s2 * qni;
        qnr = qcr; qni = qci;
        qcr = pr;  qci = pi;
        if ((n & 15) == 0 && (fabs(qcr) + fabs(qci)) > 1.0e100) {
            double sc = 1.0 / (fabs(qcr) + fabs(qci));
            qcr *= sc; qci *= sc; qnr *= sc; qni *= sc;
            for (int32_t k = n; k <= p; ++k) { rr_out[k] *= sc; ri_out[k] *= sc; }
        }
    }
    rr_out[0] = qcr; ri_out[0] = qci;
    double norm_r = rr_out[0], norm_i = ri_out[0];
    double s2m = s2;
    for (int32_t m = 2; m <= p; m += 2) {
        norm_r += 2.0 * s2m * rr_out[m];
        norm_i += 2.0 * s2m * ri_out[m];
        s2m *= s2;
    }
    double inv_n2 = 1.0 / (norm_r * norm_r + norm_i * norm_i);
    double scr = norm_r * inv_n2, sci = -norm_i * inv_n2;
    for (int32_t n = 0; n <= p; ++n) {
        double tr = rr_out[n], ti = ri_out[n];
        rr_out[n] = tr * scr - ti * sci;
        ri_out[n] = tr * sci + ti * scr;
    }
}

static inline void eval_scaled_hankel1_2d_cplx(
    int32_t p, double zr, double zi, double s, double *ur_out, double *ui_out
) {
    double h0r, h0i, h1r, h1i;
    hankel1_01_complex(zr, zi, &h0r, &h0i, &h1r, &h1i);
    ur_out[0] = h0r; ui_out[0] = h0i;
    if (p >= 1) { ur_out[1] = s * h1r; ui_out[1] = s * h1i; }
    double inv_z2 = 1.0 / (zr * zr + zi * zi);
    double szr = s * zr * inv_z2, szi = -s * zi * inv_z2;
    double s2 = s * s;
    for (int32_t n = 1; n < p; ++n) {
        double fac = 2.0 * (double)n;
        double ur = ur_out[n], ui = ui_out[n];
        ur_out[n + 1] = fac * (szr * ur - szi * ui) - s2 * ur_out[n - 1];
        ui_out[n + 1] = fac * (szr * ui + szi * ur) - s2 * ui_out[n - 1];
    }
}

static inline void eval_reduced_bessel_i_3d(int32_t p, double z, double *fn_out) {
    const double z2 = z * z;
    int32_t n_start = p + 28;
    if (z > 0.0) {
        int32_t nz = (int32_t)ceil(z + 4.5 * sqrt(z > 1.0 ? z : 1.0) + 28.0);
        if (nz > n_start) n_start = nz;
    }
    double q_next = 0.0, q_curr = 1.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) fn_out[n] = q_curr;
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n + 3));
        double q_prev = q_curr + (coef * z2) * q_next;
        q_next = q_curr; q_curr = q_prev;
        if ((n & 31) == 0 && q_curr > 1.0e100) {
            double sc = 1.0 / q_curr;
            q_curr *= sc; q_next *= sc;
            for (int32_t k = n; k <= p; ++k) fn_out[k] *= sc;
        }
    }
    fn_out[0] = q_curr;
    double f0 = (z < 1.0e-3)
        ? (1.0 + z2 * (1.0 / 6.0 + z2 * (1.0 / 120.0 + z2 / 5040.0)))
        : (sinh(z) / z);
    double sc = f0 / fn_out[0];
    for (int32_t n = 0; n <= p; ++n) fn_out[n] *= sc;
}

static inline void eval_reduced_bessel_k_3d(int32_t p, double z, double *gn_out) {
    double ez = exp(-z);
    gn_out[0] = ez;
    if (p >= 1) gn_out[1] = ez * (1.0 + z);
    double z2 = z * z;
    for (int32_t n = 1; n < p; ++n) {
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n - 1));
        gn_out[n + 1] = gn_out[n] + (coef * z2) * gn_out[n - 1];
    }
}

static inline void eval_reduced_bessel_j_3d_cplx(
    int32_t p, double zr, double zi, double *fr_out, double *fi_out
) {
    double az = hypot(zr, zi);
    if (az < 1.0e-14) {
        for (int32_t n = 0; n <= p; ++n) { fr_out[n] = 1.0; fi_out[n] = 0.0; }
        return;
    }
    double z2r = zr * zr - zi * zi;
    double z2i = 2.0 * zr * zi;
    int32_t n_start = p + 36 + (int32_t)ceil(2.0 * az);
    double qnr = 0.0, qni = 0.0;
    double qcr = 1.0, qci = 0.0;
    for (int32_t n = n_start; n >= 1; --n) {
        if (n <= p) { fr_out[n] = qcr; fi_out[n] = qci; }
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n + 3));
        double czr = coef * z2r, czi = coef * z2i;
        double pr = qcr - (czr * qnr - czi * qni);
        double pi = qci - (czr * qni + czi * qnr);
        qnr = qcr; qni = qci;
        qcr = pr;  qci = pi;
        if ((n & 15) == 0 && (fabs(qcr) + fabs(qci)) > 1.0e100) {
            double sc = 1.0 / (fabs(qcr) + fabs(qci));
            qcr *= sc; qci *= sc; qnr *= sc; qni *= sc;
            for (int32_t k = n; k <= p; ++k) { fr_out[k] *= sc; fi_out[k] *= sc; }
        }
    }
    fr_out[0] = qcr; fi_out[0] = qci;

    double f0r, f0i, f1r, f1i;
    if (az < 0.05) {
        double z4r = z2r * z2r - z2i * z2i, z4i = 2.0 * z2r * z2i;
        double z6r = z4r * z2r - z4i * z2i, z6i = z4r * z2i + z4i * z2r;
        f0r = 1.0 - z2r / 6.0 + z4r / 120.0 - z6r / 5040.0;
        f0i =     - z2i / 6.0 + z4i / 120.0 - z6i / 5040.0;
        f1r = 1.0 - z2r / 10.0 + z4r / 280.0 - z6r / 15120.0;
        f1i =     - z2i / 10.0 + z4i / 280.0 - z6i / 15120.0;
    } else {
        /* sin(zr + i*zi) = sin(zr)*cosh(zi) + i*cos(zr)*sinh(zi) */
        double s_r = sin(zr), c_r = cos(zr);
        double sh_i = sinh(zi), ch_i = cosh(zi);
        double szr = s_r * ch_i, szi = c_r * sh_i;
        double czr = c_r * ch_i, czi = -s_r * sh_i;
        double inv_z2 = 1.0 / (zr * zr + zi * zi);
        double izr = zr * inv_z2, izi = -zi * inv_z2;
        f0r = szr * izr - szi * izi;
        f0i = szr * izi + szi * izr;
        /* f1 = 3*(sin(z)/z - cos(z)) / z^2 */
        double dr = f0r - czr, di = f0i - czi;
        double inv_z2_m2 = 1.0 / (z2r * z2r + z2i * z2i);
        double iz2r = z2r * inv_z2_m2, iz2i = -z2i * inv_z2_m2;
        f1r = 3.0 * (dr * iz2r - di * iz2i);
        f1i = 3.0 * (dr * iz2i + di * iz2r);
    }
    double n0 = f0r * f0r + f0i * f0i;
    double n1 = f1r * f1r + f1i * f1i;
    double scr, sci;
    if (n0 >= n1 || p < 1) {
        double d2 = fr_out[0] * fr_out[0] + fi_out[0] * fi_out[0];
        scr = (f0r * fr_out[0] + f0i * fi_out[0]) / d2;
        sci = (f0i * fr_out[0] - f0r * fi_out[0]) / d2;
    } else {
        double d2 = fr_out[1] * fr_out[1] + fi_out[1] * fi_out[1];
        scr = (f1r * fr_out[1] + f1i * fi_out[1]) / d2;
        sci = (f1i * fr_out[1] - f1r * fi_out[1]) / d2;
    }
    for (int32_t n = 0; n <= p; ++n) {
        double tr = fr_out[n], ti = fi_out[n];
        fr_out[n] = tr * scr - ti * sci;
        fi_out[n] = tr * sci + ti * scr;
    }
}

static inline void eval_reduced_bessel_h_3d_cplx(
    int32_t p, double zr, double zi, double *gr_out, double *gi_out
) {
    double em = exp(-zi);
    double ezr = em * cos(zr), ezi = em * sin(zr);
    gr_out[0] = ezr; gi_out[0] = ezi;
    if (p >= 1) {
        /* 1 - i*(zr + i*zi) = (1 + zi) - i*zr */
        double a = 1.0 + zi, b = -zr;
        gr_out[1] = ezr * a - ezi * b;
        gi_out[1] = ezr * b + ezi * a;
    }
    double z2r = zr * zr - zi * zi;
    double z2i = 2.0 * zr * zi;
    for (int32_t n = 1; n < p; ++n) {
        double coef = 1.0 / (double)((2 * n + 1) * (2 * n - 1));
        double czr = coef * z2r, czi = coef * z2i;
        double pr = gr_out[n - 1], pi = gi_out[n - 1];
        gr_out[n + 1] = gr_out[n] - (czr * pr - czi * pi);
        gi_out[n + 1] = gi_out[n] - (czr * pi + czi * pr);
    }
}

static inline void eval_laplace_sh_3d(
    int32_t p, double x, double y, double z,
    const double *a_nm, const double *b_nm,
    const double *sec_c, const double *sub_c,
    double *out
) {
    const double sqrt2 = 1.41421356237309504880;
    const double r2 = x * x + y * y + z * z;
    double cm = 1.0, sm = 0.0;
    for (int32_t m = 0; m <= p; ++m) {
        if (m > 0) {
            double sc = sec_c[m];
            double nc = sc * (x * cm - y * sm);
            double ns = sc * (y * cm + x * sm);
            cm = nc; sm = ns;
        }
        double c2 = cm, s2 = sm;
        if (m == 0) {
            out[0] = c2;
        } else {
            int32_t base = m * m + 2 * m - 1;
            out[base] = sqrt2 * c2;
            out[base + 1] = sqrt2 * s2;
        }
        if (m + 1 <= p) {
            double sb = sub_c[m] * z;
            double c1 = sb * c2, s1 = sb * s2;
            int32_t n1 = m + 1;
            if (m == 0) {
                out[n1 * n1] = c1;
            } else {
                int32_t base = n1 * n1 + 2 * m - 1;
                out[base] = sqrt2 * c1;
                out[base + 1] = sqrt2 * s1;
            }
            for (int32_t n = m + 2; n <= p; ++n) {
                int32_t idx_p = n * (n + 1) + m;
                double an_z = a_nm[idx_p] * z;
                double bn_r2 = b_nm[idx_p] * r2;
                double c0 = an_z * c1 - bn_r2 * c2;
                if (m == 0) {
                    out[n * n] = c0;
                } else {
                    double s0 = an_z * s1 - bn_r2 * s2;
                    int32_t base = n * n + 2 * m - 1;
                    out[base] = sqrt2 * c0;
                    out[base + 1] = sqrt2 * s0;
                    s2 = s1; s1 = s0;
                }
                c2 = c1; c1 = c0;
            }
        }
    }
}

static inline void apply_diff_csr(
    int32_t n_sh, const int32_t *offs, const int32_t *cols, const double *vals,
    const double *in, double *out
) {
    for (int32_t r = 0; r < n_sh; ++r) {
        double acc = 0.0;
        for (int32_t k = offs[r]; k < offs[r + 1]; ++k) {
            acc += vals[k] * in[cols[k]];
        }
        out[r] = acc;
    }
}

static inline void apply_diff_csr_t(
    int32_t n_sh, const int32_t *offs, const int32_t *cols, const double *vals,
    const double *in, double *out
) {
    memset(out, 0, (size_t)n_sh * sizeof(double));
    for (int32_t r = 0; r < n_sh; ++r) {
        double v = in[r];
        if (v == 0.0) continue;
        for (int32_t k = offs[r]; k < offs[r + 1]; ++k) {
            out[cols[k]] += vals[k] * v;
        }
    }
}

/* -------------------------------------------------------------------------
 * 2D Scalar P2P & Direct Kernels (Laplace, Yukawa, Helmholtz; pg = 1, 2, 3)
 * ------------------------------------------------------------------------- */

static inline void p2p_2d_real_range_pg3(
    int32_t kernel_id, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty,
    const double *sx, const double *sy,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double k2 = kappa * kappa;
    const double k3 = k2 * kappa;

    for (int32_t d = 0; d < nd; ++d) {
        const double *qd = has_chg ? (q + (int64_t)d * ns_l) : NULL;
        const double *dpx = has_dip ? (dip + (int64_t)d * 2 * ns_l) : NULL;
        const double *dpy = has_dip ? (dpx + ns_l) : NULL;
        double *pd = pot + (int64_t)d * nt_l;
        double *gxd = (pg >= 2) ? (grad + (int64_t)d * 2 * nt_l) : NULL;
        double *gyd = (pg >= 2) ? (gxd + nt_l) : NULL;
        double *hxxd = (pg == 3) ? (hess + (int64_t)d * 3 * nt_l) : NULL;
        double *hxyd = (pg == 3) ? (hxxd + nt_l) : NULL;
        double *hyyd = (pg == 3) ? (hxxd + 2 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i];
            double up = 0.0, gx = 0.0, gy = 0.0;
            double hxx = 0.0, hxy = 0.0, hyy = 0.0;

            if (kernel_id == 0) {
                for (int32_t j = s0; j < s1; ++j) {
                    double dx = txi - sx[j], dy = tyi - sy[j];
                    double r2 = dx * dx + dy * dy;
                    if (r2 == 0.0) continue;
                    double inv_r2 = 1.0 / r2;
                    double a0 = 0.5 * log(r2);
                    double a1 = inv_r2;
                    double a2 = -2.0 * inv_r2 * inv_r2;
                    double a3 = 8.0 * inv_r2 * inv_r2 * inv_r2;
                    if (has_chg) {
                        double qj = qd[j];
                        up += qj * a0;
                        if (pg >= 2) {
                            gx += qj * a1 * dx;
                            gy += qj * a1 * dy;
                        }
                        if (pg == 3) {
                            hxx += qj * (a1 + a2 * dx * dx);
                            hxy += qj * (a2 * dx * dy);
                            hyy += qj * (a1 + a2 * dy * dy);
                        }
                    }
                    if (has_dip) {
                        double px = dpx[j], py = dpy[j];
                        double alpha = px * dx + py * dy;
                        up -= a1 * alpha;
                        if (pg >= 2) {
                            gx -= a1 * px + a2 * alpha * dx;
                            gy -= a1 * py + a2 * alpha * dy;
                        }
                        if (pg == 3) {
                            hxx -= a2 * (alpha + 2.0 * px * dx) + a3 * alpha * dx * dx;
                            hxy -= a2 * (px * dy + py * dx) + a3 * alpha * dx * dy;
                            hyy -= a2 * (alpha + 2.0 * py * dy) + a3 * alpha * dy * dy;
                        }
                    }
                }
            } else {
                for (int32_t j = s0; j < s1; ++j) {
                    double dx = txi - sx[j], dy = tyi - sy[j];
                    double r2 = dx * dx + dy * dy;
                    if (r2 == 0.0) continue;
                    double r = sqrt(r2);
                    double inv_r = 1.0 / r;
                    double inv_r2 = inv_r * inv_r;
                    double kr = kappa * r;
                    double k0, k1;
                    bessel_k01_scalar(kr, &k0, &k1);
                    double a0 = k0;
                    double a1 = -kappa * k1 * inv_r;
                    double a2 = 0.0, a3 = 0.0;
                    if (pg >= 2 || has_dip) {
                        double kv2 = k0 + (2.0 / kr) * k1;
                        a2 = k2 * kv2 * inv_r2;
                        if (pg == 3 && has_dip) {
                            double kv3 = k1 + (4.0 / kr) * kv2;
                            a3 = -k3 * kv3 * inv_r2 * inv_r;
                        }
                    }
                    if (has_chg) {
                        double qj = qd[j];
                        up += qj * a0;
                        if (pg >= 2) {
                            gx += qj * a1 * dx;
                            gy += qj * a1 * dy;
                        }
                        if (pg == 3) {
                            hxx += qj * (a1 + a2 * dx * dx);
                            hxy += qj * (a2 * dx * dy);
                            hyy += qj * (a1 + a2 * dy * dy);
                        }
                    }
                    if (has_dip) {
                        double px = dpx[j], py = dpy[j];
                        double alpha = px * dx + py * dy;
                        up -= a1 * alpha;
                        if (pg >= 2) {
                            gx -= a1 * px + a2 * alpha * dx;
                            gy -= a1 * py + a2 * alpha * dy;
                        }
                        if (pg == 3) {
                            hxx -= a2 * (alpha + 2.0 * px * dx) + a3 * alpha * dx * dx;
                            hxy -= a2 * (px * dy + py * dx) + a3 * alpha * dx * dy;
                            hyy -= a2 * (alpha + 2.0 * py * dy) + a3 * alpha * dy * dy;
                        }
                    }
                }
            }
            pd[i] += scale * up;
            if (pg >= 2) {
                gxd[i] += scale * gx;
                gyd[i] += scale * gy;
            }
            if (pg == 3) {
                hxxd[i] += scale * hxx;
                hxyd[i] += scale * hxy;
                hyyd[i] += scale * hyy;
            }
        }
    }
}

void classical_list1_p2p_2d_real(
    int32_t kernel_id, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki = l1_offs[b]; ki < l1_offs[b + 1]; ++ki) {
            int32_t sb = l1_boxes[ki];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_2d_real_range_pg3(
                kernel_id, nd, has_chg, has_dip, pg, kappa, scale,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, sx, sy, q, dip,
                pot, grad, hess
            );
        }
    }
}

void classical_direct_2d_real(
    int32_t kernel_id, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale, int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block;
        int32_t t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_2d_real_range_pg3(
            kernel_id, nd, has_chg, has_dip, pg, kappa, scale,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, sx, sy, q, dip,
            pot, grad, hess
        );
    }
}

static inline void p2p_2d_helm_range_pg3(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc_r, double sc_i,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty,
    const double *sx, const double *sy,
    const double *qr, const double *qi,
    const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double k2r = kr * kr - ki * ki, k2i = 2.0 * kr * ki;
    const double k3r = k2r * kr - k2i * ki, k3i = k2r * ki + k2i * kr;

    for (int32_t d = 0; d < nd; ++d) {
        const double *qrd = has_chg ? (qr + (int64_t)d * ns_l) : NULL;
        const double *qid = has_chg ? (qi + (int64_t)d * ns_l) : NULL;
        const double *dxrd = has_dip ? (dr + (int64_t)d * 2 * ns_l) : NULL;
        const double *dyrd = has_dip ? (dxrd + ns_l) : NULL;
        const double *dxid = has_dip ? (di + (int64_t)d * 2 * ns_l) : NULL;
        const double *dyid = has_dip ? (dxid + ns_l) : NULL;
        double *prd = pr + (int64_t)d * nt_l;
        double *pid = pi + (int64_t)d * nt_l;
        double *gxrd = (pg >= 2) ? (gr + (int64_t)d * 2 * nt_l) : NULL;
        double *gyrd = (pg >= 2) ? (gxrd + nt_l) : NULL;
        double *gxid = (pg >= 2) ? (gi + (int64_t)d * 2 * nt_l) : NULL;
        double *gyid = (pg >= 2) ? (gxid + nt_l) : NULL;
        double *hxxr = (pg == 3) ? (hr + (int64_t)d * 3 * nt_l) : NULL;
        double *hxyr = (pg == 3) ? (hxxr + nt_l) : NULL;
        double *hyyr = (pg == 3) ? (hxxr + 2 * nt_l) : NULL;
        double *hxxi = (pg == 3) ? (hi + (int64_t)d * 3 * nt_l) : NULL;
        double *hxyi = (pg == 3) ? (hxxi + nt_l) : NULL;
        double *hyyi = (pg == 3) ? (hxxi + 2 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i];
            double upr = 0.0, upi = 0.0;
            double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
            double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, yyr = 0.0, yyi = 0.0;

            for (int32_t j = s0; j < s1; ++j) {
                double dx = txi - sx[j], dy = tyi - sy[j];
                double r2 = dx * dx + dy * dy;
                if (r2 == 0.0) continue;
                double r = sqrt(r2);
                double inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
                double zr = kr * r, zi = ki * r;
                double h0r, h0i, h1r, h1i;
                hankel1_01_complex(zr, zi, &h0r, &h0i, &h1r, &h1i);
                /* A0 = H0, A1 = -(k/r)*H1 */
                double a0r = h0r, a0i = h0i;
                double a1r = -(kr * h1r - ki * h1i) * inv_r;
                double a1i = -(kr * h1i + ki * h1r) * inv_r;
                double a2r = 0.0, a2i = 0.0, a3r = 0.0, a3i = 0.0;
                if (pg >= 2 || has_dip) {
                    double inv_z2 = 1.0 / (zr * zr + zi * zi);
                    double izr = zr * inv_z2, izi = -zi * inv_z2;
                    /* H2 = (2/z)*H1 - H0 */
                    double h2r = 2.0 * (izr * h1r - izi * h1i) - h0r;
                    double h2i = 2.0 * (izr * h1i + izi * h1r) - h0i;
                    a2r = (k2r * h2r - k2i * h2i) * inv_r2;
                    a2i = (k2r * h2i + k2i * h2r) * inv_r2;
                    if (pg == 3 && has_dip) {
                        /* H3 = (4/z)*H2 - H1 */
                        double h3r = 4.0 * (izr * h2r - izi * h2i) - h1r;
                        double h3i = 4.0 * (izr * h2i + izi * h2r) - h1i;
                        double ir3 = inv_r2 * inv_r;
                        a3r = -(k3r * h3r - k3i * h3i) * ir3;
                        a3i = -(k3r * h3i + k3i * h3r) * ir3;
                    }
                }
                if (has_chg) {
                    double qjr = qrd[j], qji = qid[j];
                    upr += qjr * a0r - qji * a0i;
                    upi += qjr * a0i + qji * a0r;
                    if (pg >= 2) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        gxr += qa1r * dx; gxi += qa1i * dx;
                        gyr += qa1r * dy; gyi += qa1i * dy;
                    }
                    if (pg == 3) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        double qa2r = qjr * a2r - qji * a2i;
                        double qa2i = qjr * a2i + qji * a2r;
                        xxr += qa1r + qa2r * dx * dx;
                        xxi += qa1i + qa2i * dx * dx;
                        xyr += qa2r * dx * dy;
                        xyi += qa2i * dx * dy;
                        yyr += qa1r + qa2r * dy * dy;
                        yyi += qa1i + qa2i * dy * dy;
                    }
                }
                if (has_dip) {
                    double pxr = dxrd[j], pxi = dxid[j];
                    double pyr = dyrd[j], pyi = dyid[j];
                    double alr = pxr * dx + pyr * dy;
                    double ali = pxi * dx + pyi * dy;
                    upr -= a1r * alr - a1i * ali;
                    upi -= a1r * ali + a1i * alr;
                    if (pg >= 2) {
                        double a2alr = a2r * alr - a2i * ali;
                        double a2ali = a2r * ali + a2i * alr;
                        gxr -= (a1r * pxr - a1i * pxi) + a2alr * dx;
                        gxi -= (a1r * pxi + a1i * pxr) + a2ali * dx;
                        gyr -= (a1r * pyr - a1i * pyi) + a2alr * dy;
                        gyi -= (a1r * pyi + a1i * pyr) + a2ali * dy;
                    }
                    if (pg == 3) {
                        double a3alr = a3r * alr - a3i * ali;
                        double a3ali = a3r * ali + a3i * alr;
                        double txxr = alr + 2.0 * pxr * dx, txxi = ali + 2.0 * pxi * dx;
                        double txyr = pxr * dy + pyr * dx, txyi = pxi * dy + pyi * dx;
                        double tyyr = alr + 2.0 * pyr * dy, tyyi = ali + 2.0 * pyi * dy;
                        xxr -= (a2r * txxr - a2i * txxi) + a3alr * dx * dx;
                        xxi -= (a2r * txxi + a2i * txxr) + a3ali * dx * dx;
                        xyr -= (a2r * txyr - a2i * txyi) + a3alr * dx * dy;
                        xyi -= (a2r * txyi + a2i * txyr) + a3ali * dx * dy;
                        yyr -= (a2r * tyyr - a2i * tyyi) + a3alr * dy * dy;
                        yyi -= (a2r * tyyi + a2i * tyyr) + a3ali * dy * dy;
                    }
                }
            }
            prd[i] += sc_r * upr - sc_i * upi;
            pid[i] += sc_r * upi + sc_i * upr;
            if (pg >= 2) {
                gxrd[i] += sc_r * gxr - sc_i * gxi;
                gxid[i] += sc_r * gxi + sc_i * gxr;
                gyrd[i] += sc_r * gyr - sc_i * gyi;
                gyid[i] += sc_r * gyi + sc_i * gyr;
            }
            if (pg == 3) {
                hxxr[i] += sc_r * xxr - sc_i * xxi;
                hxxi[i] += sc_r * xxi + sc_i * xxr;
                hxyr[i] += sc_r * xyr - sc_i * xyi;
                hxyi[i] += sc_r * xyi + sc_i * xyr;
                hyyr[i] += sc_r * yyr - sc_i * yyi;
                hyyi[i] += sc_r * yyi + sc_i * yyr;
            }
        }
    }
}

void classical_list1_p2p_2d_helm(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc_r, double sc_i,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi, const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki_i = l1_offs[b]; ki_i < l1_offs[b + 1]; ++ki_i) {
            int32_t sb = l1_boxes[ki_i];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_2d_helm_range_pg3(
                nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, sx, sy,
                qr, qi, dr, di, pr, pi, gr, gi, hr, hi
            );
        }
    }
}

void classical_direct_2d_helm(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc_r, double sc_i, int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi, const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block;
        int32_t t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_2d_helm_range_pg3(
            nd, has_chg, has_dip, pg, kr, ki, sc_r, sc_i,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, sx, sy,
            qr, qi, dr, di, pr, pi, gr, gi, hr, hi
        );
    }
}

/* -------------------------------------------------------------------------
 * 2D Laplace Far-Field Engine (pg = 1, 2, 3)
 * ------------------------------------------------------------------------- */

int32_t classical_lap2d_far_eval(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double scale, double root_extent,
    int32_t n_boxes, int32_t n_leaves, int32_t max_depth,
    int32_t n_src, int32_t n_tgt,
    int32_t list3_p2p_thresh, int32_t list4_p2p_thresh,
    const int32_t *level, const int32_t *children, const uint8_t *is_leaf,
    const double *centers, const int32_t *level_box_starts,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l2_offs, const int32_t *l2_boxes,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess, double *timings_out
) {
    const int32_t stride = p + 1;
    const int64_t box_stride = (int64_t)nd * (int64_t)stride;
    const int64_t total_coeffs = (int64_t)n_boxes * box_stride;
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;

    double *mp_re = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *mp_im = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *lc_re = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *lc_im = (double *)calloc((size_t)total_coeffs, sizeof(double));
    const int32_t bn_dim = 2 * p + 2;
    double *binom = (double *)calloc((size_t)bn_dim * (size_t)bn_dim, sizeof(double));
    if (!mp_re || !mp_im || !lc_re || !lc_im || !binom) {
        free(mp_re); free(mp_im); free(lc_re); free(lc_im); free(binom);
        return -1;
    }
    for (int32_t n = 0; n < bn_dim; ++n) {
        binom[n * bn_dim + 0] = 1.0;
        for (int32_t k = 1; k <= n; ++k) {
            binom[n * bn_dim + k] = binom[(n - 1) * bn_dim + (k - 1)]
                                  + binom[(n - 1) * bn_dim + k];
        }
    }
    double r_lvl[32];
    for (int32_t lv = 0; lv <= max_depth + 1; ++lv) {
        r_lvl[lv] = 0.5 * root_extent / (double)(1LL << lv);
    }

    /* 1. P2M */
    double t0 = now_sec();
    #pragma omp parallel for schedule(dynamic, 8)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t s0 = src_start[b], s1 = src_end[b];
        if (s1 <= s0) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double inv_r = 1.0 / r_lvl[level[b]];
        for (int32_t i = s0; i < s1; ++i) {
            double wr = (sx[i] - cx) * inv_r, wi = (sy[i] - cy) * inv_r;
            for (int32_t d = 0; d < nd; ++d) {
                double *mr = mp_re + (int64_t)b * box_stride + (int64_t)d * stride;
                double *mi = mp_im + (int64_t)b * box_stride + (int64_t)d * stride;
                double qj = has_chg ? q[(int64_t)d * ns_l + i] : 0.0;
                double dpx = 0.0, dpy = 0.0;
                if (has_dip) {
                    const double *dp = dip + (int64_t)d * 2 * ns_l;
                    dpx = dp[i] * inv_r; dpy = dp[ns_l + i] * inv_r;
                }
                mr[0] += qj;
                double pr = 1.0, pi = 0.0;
                for (int32_t k = 1; k <= p; ++k) {
                    double npr = pr * wr - pi * wi;
                    double npi = pr * wi + pi * wr;
                    if (has_chg) {
                        double fac = -qj / (double)k;
                        mr[k] += fac * npr;
                        mi[k] += fac * npi;
                    }
                    if (has_dip) {
                        mr[k] -= dpx * pr - dpy * pi;
                        mi[k] -= dpx * pi + dpy * pr;
                    }
                    pr = npr; pi = npi;
                }
            }
        }
    }
    double t1 = now_sec(); timings_out[0] = t1 - t0;

    /* 2. M2M */
    for (int32_t lv = max_depth - 1; lv >= 2; --lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        double inv_rb = 1.0 / r_lvl[lv];
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            if (is_leaf[b] || src_end[b] <= src_start[b]) continue;
            double cx = centers[2 * b], cy = centers[2 * b + 1];
            for (int32_t ch = 0; ch < 4; ++ch) {
                int32_t c = children[4 * b + ch];
                if (c < 0 || src_end[c] <= src_start[c]) continue;
                double zr = (centers[2 * c] - cx) * inv_rb;
                double zi = (centers[2 * c + 1] - cy) * inv_rb;
                double zpow_r[76], zpow_i[76], rpow[76];
                zpow_r[0] = 1.0; zpow_i[0] = 0.0; rpow[0] = 1.0;
                for (int32_t k = 1; k <= p; ++k) {
                    zpow_r[k] = zpow_r[k - 1] * zr - zpow_i[k - 1] * zi;
                    zpow_i[k] = zpow_r[k - 1] * zi + zpow_i[k - 1] * zr;
                    rpow[k] = rpow[k - 1] * 0.5;
                }
                for (int32_t d = 0; d < nd; ++d) {
                    const double *cmr = mp_re + (int64_t)c * box_stride + (int64_t)d * stride;
                    const double *cmi = mp_im + (int64_t)c * box_stride + (int64_t)d * stride;
                    double *pmr = mp_re + (int64_t)b * box_stride + (int64_t)d * stride;
                    double *pmi = mp_im + (int64_t)b * box_stride + (int64_t)d * stride;
                    double a0 = cmr[0];
                    pmr[0] += a0;
                    for (int32_t k = 1; k <= p; ++k) {
                        double acc_r = -(a0 / (double)k) * zpow_r[k];
                        double acc_i = -(a0 / (double)k) * zpow_i[k];
                        for (int32_t m = 1; m <= k; ++m) {
                            double cf = binom[(k - 1) * bn_dim + (m - 1)] * rpow[m];
                            double sr = cmr[m] * cf, si = cmi[m] * cf;
                            double tr = zpow_r[k - m], ti = zpow_i[k - m];
                            acc_r += sr * tr - si * ti;
                            acc_i += sr * ti + si * tr;
                        }
                        pmr[k] += acc_r;
                        pmi[k] += acc_i;
                    }
                }
            }
        }
    }
    double t2 = now_sec(); timings_out[1] = t2 - t1;

    /* 3. List-2 M2L */
    #pragma omp parallel for schedule(dynamic, 8)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l2_offs[b], le = l2_offs[b + 1];
        if (le <= ls) continue;
        double bx = centers[2 * b], by = centers[2 * b + 1];
        double rb = r_lvl[level[b]];
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l2_boxes[ki];
            double z0r = bx - centers[2 * s], z0i = by - centers[2 * s + 1];
            double r02 = z0r * z0r + z0i * z0i;
            double log_r0 = 0.5 * log(r02);
            double ur = rb * z0r / r02, ui = -rb * z0i / r02;
            double up_r[76], up_i[76];
            up_r[0] = 1.0; up_i[0] = 0.0;
            for (int32_t k = 1; k <= p; ++k) {
                up_r[k] = up_r[k - 1] * ur - up_i[k - 1] * ui;
                up_i[k] = up_r[k - 1] * ui + up_i[k - 1] * ur;
            }
            for (int32_t d = 0; d < nd; ++d) {
                const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * stride;
                const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * stride;
                double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * stride;
                double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * stride;
                double amu_r[76], amu_i[76];
                for (int32_t m = 1; m <= p; ++m) {
                    amu_r[m] = smr[m] * up_r[m] - smi[m] * up_i[m];
                    amu_i[m] = smr[m] * up_i[m] + smi[m] * up_r[m];
                }
                double a0 = smr[0];
                double b0r = a0 * log_r0, b0i = 0.0;
                for (int32_t m = 1; m <= p; ++m) { b0r += amu_r[m]; b0i += amu_i[m]; }
                tlr[0] += b0r; tli[0] += b0i;
                double neg = -1.0;
                for (int32_t l = 1; l <= p; ++l) {
                    double sr = 0.0, si = 0.0;
                    for (int32_t m = 1; m <= p; ++m) {
                        double c = binom[(m + l - 1) * bn_dim + l];
                        sr += c * amu_r[m]; si += c * amu_i[m];
                    }
                    double f0 = -neg / (double)l;
                    sr = a0 * f0 + neg * sr;
                    si = neg * si;
                    tlr[l] += sr * up_r[l] - si * up_i[l];
                    tli[l] += sr * up_i[l] + si * up_r[l];
                    neg = -neg;
                }
            }
        }
    }
    double t3 = now_sec(); timings_out[2] = t3 - t2;

    /* 4. List-3 M2P (pg = 1, 2, 3) */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l3_boxes[ki];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= list3_p2p_thresh) {
                p2p_2d_real_range_pg3(
                    0, nd, has_chg, has_dip, pg, 0.0, scale,
                    t0_b, t1_b, s0, s1, n_src, n_tgt, tx, ty, sx, sy, q, dip,
                    pot, grad, hess
                );
                continue;
            }
            double scx = centers[2 * s], scy = centers[2 * s + 1];
            double rs = r_lvl[level[s]];
            double inv_rs = 1.0 / rs, inv_rs2 = inv_rs * inv_rs;
            for (int32_t i = t0_b; i < t1_b; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy;
                double r2 = dx * dx + dy * dy;
                double log_r = 0.5 * log(r2);
                double izr = dx / r2, izi = -dy / r2;
                double iz2r = izr * izr - izi * izi, iz2i = 2.0 * izr * izi;
                double wr = rs * izr, wi = rs * izi;
                double w2r = wr * wr - wi * wi, w2i = 2.0 * wr * wi;
                double w3r = w2r * wr - w2i * wi, w3i = w2r * wi + w2i * wr;
                for (int32_t d = 0; d < nd; ++d) {
                    const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * stride;
                    const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * stride;
                    double pr = smr[p], pi = smi[p];
                    double dr = (double)p * smr[p], di = (double)p * smi[p];
                    double hr = (double)(p * (p + 1)) * smr[p];
                    double hi = (double)(p * (p + 1)) * smi[p];
                    for (int32_t k = p - 1; k >= 1; --k) {
                        double npr = pr * wr - pi * wi + smr[k];
                        double npi = pr * wi + pi * wr + smi[k];
                        pr = npr; pi = npi;
                        if (pg >= 2) {
                            double ndr = dr * wr - di * wi + (double)k * smr[k];
                            double ndi = dr * wi + di * wr + (double)k * smi[k];
                            dr = ndr; di = ndi;
                        }
                        if (pg == 3) {
                            double kk1 = (double)(k * (k + 1));
                            double nhr = hr * wr - hi * wi + kk1 * smr[k];
                            double nhi = hr * wi + hi * wr + kk1 * smi[k];
                            hr = nhr; hi = nhi;
                        }
                    }
                    double val_r = pr * wr - pi * wi;
                    pot[(int64_t)d * nt_l + i] += scale * (smr[0] * log_r + val_r);
                    if (pg >= 2) {
                        double fpr = smr[0] * izr - inv_rs * (dr * w2r - di * w2i);
                        double fpi = smr[0] * izi - inv_rs * (dr * w2i + di * w2r);
                        double *gp = grad + (int64_t)d * 2 * nt_l;
                        gp[i] += scale * fpr;
                        gp[nt_l + i] += scale * (-fpi);
                    }
                    if (pg == 3) {
                        double fppr = -smr[0] * iz2r + inv_rs2 * (hr * w3r - hi * w3i);
                        double fppi = -smr[0] * iz2i + inv_rs2 * (hr * w3i + hi * w3r);
                        double *hp = hess + (int64_t)d * 3 * nt_l;
                        hp[i] += scale * fppr;
                        hp[nt_l + i] += scale * (-fppi);
                        hp[2 * nt_l + i] += scale * (-fppr);
                    }
                }
            }
        }
    }
    double t4 = now_sec(); timings_out[3] = t4 - t3;

    /* 5. List-4 P2L */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (is_leaf[b] && (t1_b - t0_b) <= list4_p2p_thresh) {
            for (int32_t ki = ls; ki < le; ++ki) {
                int32_t s = l4_boxes[ki];
                p2p_2d_real_range_pg3(
                    0, nd, has_chg, has_dip, pg, 0.0, scale,
                    t0_b, t1_b, src_start[s], src_end[s],
                    n_src, n_tgt, tx, ty, sx, sy, q, dip, pot, grad, hess
                );
            }
            continue;
        }
        double bx = centers[2 * b], by = centers[2 * b + 1];
        double rb = r_lvl[level[b]], inv_rb = 1.0 / rb;
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l4_boxes[ki];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double z0r = bx - sx[j], z0i = by - sy[j];
                double r2 = z0r * z0r + z0i * z0i;
                double log_r = 0.5 * log(r2);
                double ur = rb * z0r / r2, ui = -rb * z0i / r2;
                for (int32_t d = 0; d < nd; ++d) {
                    double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * stride;
                    double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * stride;
                    double qj = has_chg ? q[(int64_t)d * ns_l + j] : 0.0;
                    double dpx = 0.0, dpy = 0.0;
                    if (has_dip) {
                        const double *dp = dip + (int64_t)d * 2 * ns_l;
                        dpx = dp[j] * inv_rb; dpy = dp[ns_l + j] * inv_rb;
                    }
                    if (has_chg) tlr[0] += qj * log_r;
                    if (has_dip) {
                        tlr[0] -= dpx * ur - dpy * ui;
                        tli[0] -= dpx * ui + dpy * ur;
                    }
                    double pr = ur, pi = ui, neg = 1.0;
                    for (int32_t l = 1; l <= p; ++l) {
                        if (has_chg) {
                            double fc = qj * neg / (double)l;
                            tlr[l] += fc * pr; tli[l] += fc * pi;
                        }
                        double npr = pr * ur - pi * ui;
                        double npi = pr * ui + pi * ur;
                        if (has_dip) {
                            tlr[l] += neg * (dpx * npr - dpy * npi);
                            tli[l] += neg * (dpx * npi + dpy * npr);
                        }
                        pr = npr; pi = npi; neg = -neg;
                    }
                }
            }
        }
    }
    double t5 = now_sec(); timings_out[4] = t5 - t4;

    /* 6. L2L */
    for (int32_t lv = 2; lv < max_depth; ++lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        double inv_rb = 1.0 / r_lvl[lv];
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            if (is_leaf[b] || tgt_end[b] <= tgt_start[b]) continue;
            double cx = centers[2 * b], cy = centers[2 * b + 1];
            for (int32_t ch = 0; ch < 4; ++ch) {
                int32_t c = children[4 * b + ch];
                if (c < 0 || tgt_end[c] <= tgt_start[c]) continue;
                double er = (centers[2 * c] - cx) * inv_rb;
                double ei = (centers[2 * c + 1] - cy) * inv_rb;
                double ep_r[76], ep_i[76], rpow[76];
                ep_r[0] = 1.0; ep_i[0] = 0.0; rpow[0] = 1.0;
                for (int32_t k = 1; k <= p; ++k) {
                    ep_r[k] = ep_r[k - 1] * er - ep_i[k - 1] * ei;
                    ep_i[k] = ep_r[k - 1] * ei + ep_i[k - 1] * er;
                    rpow[k] = rpow[k - 1] * 0.5;
                }
                for (int32_t d = 0; d < nd; ++d) {
                    const double *plr = lc_re + (int64_t)b * box_stride + (int64_t)d * stride;
                    const double *pli = lc_im + (int64_t)b * box_stride + (int64_t)d * stride;
                    double *clr = lc_re + (int64_t)c * box_stride + (int64_t)d * stride;
                    double *cli = lc_im + (int64_t)c * box_stride + (int64_t)d * stride;
                    for (int32_t l = 0; l <= p; ++l) {
                        double acc_r = 0.0, acc_i = 0.0;
                        for (int32_t k = l; k <= p; ++k) {
                            double cf = binom[k * bn_dim + l];
                            double tr = ep_r[k - l], ti = ep_i[k - l];
                            acc_r += cf * (plr[k] * tr - pli[k] * ti);
                            acc_i += cf * (plr[k] * ti + pli[k] * tr);
                        }
                        clr[l] += rpow[l] * acc_r;
                        cli[l] += rpow[l] * acc_i;
                    }
                }
            }
        }
    }
    double t6 = now_sec(); timings_out[5] = t6 - t5;

    /* 7. L2P (pg = 1, 2, 3) */
    #pragma omp parallel for schedule(dynamic, 8)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double inv_rb = 1.0 / r_lvl[level[b]], inv_rb2 = inv_rb * inv_rb;
        for (int32_t i = t0_b; i < t1_b; ++i) {
            double wr = (tx[i] - cx) * inv_rb, wi = (ty[i] - cy) * inv_rb;
            for (int32_t d = 0; d < nd; ++d) {
                const double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * stride;
                const double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * stride;
                double pr = tlr[p], pi = tli[p];
                double dr = (double)p * tlr[p], di = (double)p * tli[p];
                double hr = (double)(p * (p - 1)) * tlr[p];
                double hi = (double)(p * (p - 1)) * tli[p];
                for (int32_t l = p - 1; l >= 0; --l) {
                    double npr = pr * wr - pi * wi + tlr[l];
                    double npi = pr * wi + pi * wr + tli[l];
                    pr = npr; pi = npi;
                    if (pg >= 2 && l >= 1) {
                        double ndr = dr * wr - di * wi + (double)l * tlr[l];
                        double ndi = dr * wi + di * wr + (double)l * tli[l];
                        dr = ndr; di = ndi;
                    }
                    if (pg == 3 && l >= 2) {
                        double ll1 = (double)(l * (l - 1));
                        double nhr = hr * wr - hi * wi + ll1 * tlr[l];
                        double nhi = hr * wi + hi * wr + ll1 * tli[l];
                        hr = nhr; hi = nhi;
                    }
                }
                pot[(int64_t)d * nt_l + i] += scale * pr;
                if (pg >= 2) {
                    double *gp = grad + (int64_t)d * 2 * nt_l;
                    gp[i] += scale * inv_rb * dr;
                    gp[nt_l + i] += scale * inv_rb * (-di);
                }
                if (pg == 3) {
                    double *hp = hess + (int64_t)d * 3 * nt_l;
                    double fxx = scale * inv_rb2 * hr;
                    double fxy = scale * inv_rb2 * (-hi);
                    hp[i] += fxx;
                    hp[nt_l + i] += fxy;
                    hp[2 * nt_l + i] += -fxx;
                }
            }
        }
    }
    double t7 = now_sec(); timings_out[6] = t7 - t6;

    free(binom); free(mp_re); free(mp_im); free(lc_re); free(lc_im);
    return 0;
}

/* -------------------------------------------------------------------------
 * 2D Holomorphic Cauchy Far-Field Engine:
 * F(z) = sum_j [ a_j / (z - z_j) + b_j / (z - z_j)^2 ], returns (F, F', F'')
 * Used by AdaptiveBiharmonic2DFMM.evaluate_goursat (zero branch cuts!).
 * ------------------------------------------------------------------------- */

int32_t classical_cauchy2d_far_eval(
    int32_t p, int32_t nd, int32_t has_a, int32_t has_b, int32_t pg,
    double root_extent,
    int32_t n_boxes, int32_t n_leaves, int32_t max_depth,
    int32_t n_src, int32_t n_tgt,
    int32_t list3_p2p_thresh, int32_t list4_p2p_thresh,
    const int32_t *level, const int32_t *children, const uint8_t *is_leaf,
    const double *centers, const int32_t *level_box_starts,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l2_offs, const int32_t *l2_boxes,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *ar, const double *ai, const double *br, const double *bi,
    double *f0r, double *f0i,
    double *f1r, double *f1i,
    double *f2r, double *f2i,
    double *timings_out
) {
    /* Multipole: F(z) = sum_{k=1..p} M_k * (r_b / (z - c))^k
     *   a_j / (z - z_j) = (a_j / r_b) * sum_{k>=1} w_j^{k-1} * (r_b/(z-c))^k
     *   b_j / (z - z_j)^2 = (b_j / r_b^2) * sum_{k>=2} (k-1) w_j^{k-2} * (r_b/(z-c))^k
     * Local: F(z) = sum_{l=0..p} L_l * ((z - c) / r_b)^l
     */
    const int32_t stride = p + 1;
    const int64_t box_stride = (int64_t)nd * (int64_t)stride;
    const int64_t total_coeffs = (int64_t)n_boxes * box_stride;
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;

    double *mp_re = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *mp_im = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *lc_re = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *lc_im = (double *)calloc((size_t)total_coeffs, sizeof(double));
    const int32_t bn_dim = 2 * p + 2;
    double *binom = (double *)calloc((size_t)bn_dim * (size_t)bn_dim, sizeof(double));
    if (!mp_re || !mp_im || !lc_re || !lc_im || !binom) {
        free(mp_re); free(mp_im); free(lc_re); free(lc_im); free(binom);
        return -1;
    }
    for (int32_t n = 0; n < bn_dim; ++n) {
        binom[n * bn_dim + 0] = 1.0;
        for (int32_t k = 1; k <= n; ++k) {
            binom[n * bn_dim + k] = binom[(n - 1) * bn_dim + (k - 1)]
                                  + binom[(n - 1) * bn_dim + k];
        }
    }
    double r_lvl[32];
    for (int32_t lv = 0; lv <= max_depth + 1; ++lv) {
        r_lvl[lv] = 0.5 * root_extent / (double)(1LL << lv);
    }

    /* 1. P2M */
    double t0 = now_sec();
    #pragma omp parallel for schedule(dynamic, 8)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t s0 = src_start[b], s1 = src_end[b];
        if (s1 <= s0) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double inv_r = 1.0 / r_lvl[level[b]], inv_r2 = inv_r * inv_r;
        for (int32_t i = s0; i < s1; ++i) {
            double wr = (sx[i] - cx) * inv_r, wi = (sy[i] - cy) * inv_r;
            double wp_r[76], wp_i[76];
            wp_r[0] = 1.0; wp_i[0] = 0.0;
            for (int32_t k = 1; k <= p; ++k) {
                wp_r[k] = wp_r[k - 1] * wr - wp_i[k - 1] * wi;
                wp_i[k] = wp_r[k - 1] * wi + wp_i[k - 1] * wr;
            }
            for (int32_t d = 0; d < nd; ++d) {
                double *mr = mp_re + (int64_t)b * box_stride + (int64_t)d * stride;
                double *mi = mp_im + (int64_t)b * box_stride + (int64_t)d * stride;
                double ajr = has_a ? (ar[(int64_t)d * ns_l + i] * inv_r) : 0.0;
                double aji = has_a ? (ai[(int64_t)d * ns_l + i] * inv_r) : 0.0;
                double bjr = has_b ? (br[(int64_t)d * ns_l + i] * inv_r2) : 0.0;
                double bji = has_b ? (bi[(int64_t)d * ns_l + i] * inv_r2) : 0.0;
                for (int32_t k = 1; k <= p; ++k) {
                    if (has_a) {
                        mr[k] += ajr * wp_r[k - 1] - aji * wp_i[k - 1];
                        mi[k] += ajr * wp_i[k - 1] + aji * wp_r[k - 1];
                    }
                    if (has_b && k >= 2) {
                        double km1 = (double)(k - 1);
                        mr[k] += km1 * (bjr * wp_r[k - 2] - bji * wp_i[k - 2]);
                        mi[k] += km1 * (bjr * wp_i[k - 2] + bji * wp_r[k - 2]);
                    }
                }
            }
        }
    }
    double t1 = now_sec(); timings_out[0] = t1 - t0;

    /* 2. M2M (identical to Laplace with a0 = 0!) */
    for (int32_t lv = max_depth - 1; lv >= 2; --lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        double inv_rb = 1.0 / r_lvl[lv];
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            if (is_leaf[b] || src_end[b] <= src_start[b]) continue;
            double cx = centers[2 * b], cy = centers[2 * b + 1];
            for (int32_t ch = 0; ch < 4; ++ch) {
                int32_t c = children[4 * b + ch];
                if (c < 0 || src_end[c] <= src_start[c]) continue;
                double zr = (centers[2 * c] - cx) * inv_rb;
                double zi = (centers[2 * c + 1] - cy) * inv_rb;
                double zpow_r[76], zpow_i[76], rpow[76];
                zpow_r[0] = 1.0; zpow_i[0] = 0.0; rpow[0] = 1.0;
                for (int32_t k = 1; k <= p; ++k) {
                    zpow_r[k] = zpow_r[k - 1] * zr - zpow_i[k - 1] * zi;
                    zpow_i[k] = zpow_r[k - 1] * zi + zpow_i[k - 1] * zr;
                    rpow[k] = rpow[k - 1] * 0.5;
                }
                for (int32_t d = 0; d < nd; ++d) {
                    const double *cmr = mp_re + (int64_t)c * box_stride + (int64_t)d * stride;
                    const double *cmi = mp_im + (int64_t)c * box_stride + (int64_t)d * stride;
                    double *pmr = mp_re + (int64_t)b * box_stride + (int64_t)d * stride;
                    double *pmi = mp_im + (int64_t)b * box_stride + (int64_t)d * stride;
                    for (int32_t k = 1; k <= p; ++k) {
                        double acc_r = 0.0, acc_i = 0.0;
                        for (int32_t m = 1; m <= k; ++m) {
                            double cf = binom[(k - 1) * bn_dim + (m - 1)] * rpow[m];
                            double sr = cmr[m] * cf, si = cmi[m] * cf;
                            double tr = zpow_r[k - m], ti = zpow_i[k - m];
                            acc_r += sr * tr - si * ti;
                            acc_i += sr * ti + si * tr;
                        }
                        pmr[k] += acc_r; pmi[k] += acc_i;
                    }
                }
            }
        }
    }
    double t2 = now_sec(); timings_out[1] = t2 - t1;

    /* 3. List-2 M2L (identical to Laplace with a0 = 0!) */
    #pragma omp parallel for schedule(dynamic, 8)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l2_offs[b], le = l2_offs[b + 1];
        if (le <= ls) continue;
        double bx = centers[2 * b], by = centers[2 * b + 1];
        double rb = r_lvl[level[b]];
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l2_boxes[ki];
            double z0r = bx - centers[2 * s], z0i = by - centers[2 * s + 1];
            double r02 = z0r * z0r + z0i * z0i;
            double ur = rb * z0r / r02, ui = -rb * z0i / r02;
            double up_r[76], up_i[76];
            up_r[0] = 1.0; up_i[0] = 0.0;
            for (int32_t k = 1; k <= p; ++k) {
                up_r[k] = up_r[k - 1] * ur - up_i[k - 1] * ui;
                up_i[k] = up_r[k - 1] * ui + up_i[k - 1] * ur;
            }
            for (int32_t d = 0; d < nd; ++d) {
                const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * stride;
                const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * stride;
                double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * stride;
                double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * stride;
                double amu_r[76], amu_i[76];
                for (int32_t m = 1; m <= p; ++m) {
                    amu_r[m] = smr[m] * up_r[m] - smi[m] * up_i[m];
                    amu_i[m] = smr[m] * up_i[m] + smi[m] * up_r[m];
                }
                double b0r = 0.0, b0i = 0.0;
                for (int32_t m = 1; m <= p; ++m) { b0r += amu_r[m]; b0i += amu_i[m]; }
                tlr[0] += b0r; tli[0] += b0i;
                double neg = -1.0;
                for (int32_t l = 1; l <= p; ++l) {
                    double sr = 0.0, si = 0.0;
                    for (int32_t m = 1; m <= p; ++m) {
                        double c = binom[(m + l - 1) * bn_dim + l];
                        sr += c * amu_r[m]; si += c * amu_i[m];
                    }
                    sr *= neg; si *= neg;
                    tlr[l] += sr * up_r[l] - si * up_i[l];
                    tli[l] += sr * up_i[l] + si * up_r[l];
                    neg = -neg;
                }
            }
        }
    }
    double t3 = now_sec(); timings_out[2] = t3 - t2;

    /* 4. List-3 M2P */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l3_boxes[ki];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= list3_p2p_thresh) {
                for (int32_t d = 0; d < nd; ++d) {
                    for (int32_t i = t0_b; i < t1_b; ++i) {
                        double u0r = 0.0, u0i = 0.0, u1r = 0.0, u1i = 0.0, u2r = 0.0, u2i = 0.0;
                        for (int32_t j = s0; j < s1; ++j) {
                            double dx = tx[i] - sx[j], dy = ty[i] - sy[j];
                            double r2 = dx * dx + dy * dy;
                            if (r2 == 0.0) continue;
                            double z1r = dx / r2, z1i = -dy / r2;
                            double z2r = z1r * z1r - z1i * z1i, z2i = 2.0 * z1r * z1i;
                            double z3r = z2r * z1r - z2i * z1i, z3i = z2r * z1i + z2i * z1r;
                            double z4r = z2r * z2r - z2i * z2i, z4i = 2.0 * z2r * z2i;
                            if (has_a) {
                                double ajr = ar[(int64_t)d * ns_l + j], aji = ai[(int64_t)d * ns_l + j];
                                u0r += ajr * z1r - aji * z1i; u0i += ajr * z1i + aji * z1r;
                                if (pg >= 2) { u1r -= ajr * z2r - aji * z2i; u1i -= ajr * z2i + aji * z2r; }
                                if (pg == 3) { u2r += 2.0 * (ajr * z3r - aji * z3i); u2i += 2.0 * (ajr * z3i + aji * z3r); }
                            }
                            if (has_b) {
                                double bjr = br[(int64_t)d * ns_l + j], bji = bi[(int64_t)d * ns_l + j];
                                u0r += bjr * z2r - bji * z2i; u0i += bjr * z2i + bji * z2r;
                                if (pg >= 2) { u1r -= 2.0 * (bjr * z3r - bji * z3i); u1i -= 2.0 * (bjr * z3i + bji * z3r); }
                                if (pg == 3) { u2r += 6.0 * (bjr * z4r - bji * z4i); u2i += 6.0 * (bjr * z4i + bji * z4r); }
                            }
                        }
                        int64_t oid = (int64_t)d * nt_l + i;
                        f0r[oid] += u0r; f0i[oid] += u0i;
                        if (pg >= 2) { f1r[oid] += u1r; f1i[oid] += u1i; }
                        if (pg == 3) { f2r[oid] += u2r; f2i[oid] += u2i; }
                    }
                }
                continue;
            }
            double scx = centers[2 * s], scy = centers[2 * s + 1];
            double rs = r_lvl[level[s]], inv_rs = 1.0 / rs, inv_rs2 = inv_rs * inv_rs;
            for (int32_t i = t0_b; i < t1_b; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy;
                double r2 = dx * dx + dy * dy;
                double wr = rs * dx / r2, wi = -rs * dy / r2;
                double w2r = wr * wr - wi * wi, w2i = 2.0 * wr * wi;
                double w3r = w2r * wr - w2i * wi, w3i = w2r * wi + w2i * wr;
                for (int32_t d = 0; d < nd; ++d) {
                    const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * stride;
                    const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * stride;
                    double pr = smr[p], pi = smi[p];
                    double dr = (double)p * smr[p], di = (double)p * smi[p];
                    double hr = (double)(p * (p + 1)) * smr[p], hi = (double)(p * (p + 1)) * smi[p];
                    for (int32_t k = p - 1; k >= 1; --k) {
                        double npr = pr * wr - pi * wi + smr[k];
                        double npi = pr * wi + pi * wr + smi[k];
                        pr = npr; pi = npi;
                        if (pg >= 2) {
                            double ndr = dr * wr - di * wi + (double)k * smr[k];
                            double ndi = dr * wi + di * wr + (double)k * smi[k];
                            dr = ndr; di = ndi;
                        }
                        if (pg == 3) {
                            double kk1 = (double)(k * (k + 1));
                            double nhr = hr * wr - hi * wi + kk1 * smr[k];
                            double nhi = hr * wi + hi * wr + kk1 * smi[k];
                            hr = nhr; hi = nhi;
                        }
                    }
                    int64_t oid = (int64_t)d * nt_l + i;
                    f0r[oid] += pr * wr - pi * wi;
                    f0i[oid] += pr * wi + pi * wr;
                    if (pg >= 2) {
                        f1r[oid] -= inv_rs * (dr * w2r - di * w2i);
                        f1i[oid] -= inv_rs * (dr * w2i + di * w2r);
                    }
                    if (pg == 3) {
                        f2r[oid] += inv_rs2 * (hr * w3r - hi * w3i);
                        f2i[oid] += inv_rs2 * (hr * w3i + hi * w3r);
                    }
                }
            }
        }
    }
    double t4 = now_sec(); timings_out[3] = t4 - t3;

    /* 5. List-4 P2L */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (is_leaf[b] && (t1_b - t0_b) <= list4_p2p_thresh) {
            for (int32_t ki = ls; ki < le; ++ki) {
                int32_t s = l4_boxes[ki];
                int32_t s0 = src_start[s], s1 = src_end[s];
                for (int32_t d = 0; d < nd; ++d) {
                    for (int32_t i = t0_b; i < t1_b; ++i) {
                        double u0r = 0.0, u0i = 0.0, u1r = 0.0, u1i = 0.0, u2r = 0.0, u2i = 0.0;
                        for (int32_t j = s0; j < s1; ++j) {
                            double dx = tx[i] - sx[j], dy = ty[i] - sy[j];
                            double r2 = dx * dx + dy * dy;
                            if (r2 == 0.0) continue;
                            double z1r = dx / r2, z1i = -dy / r2;
                            double z2r = z1r * z1r - z1i * z1i, z2i = 2.0 * z1r * z1i;
                            double z3r = z2r * z1r - z2i * z1i, z3i = z2r * z1i + z2i * z1r;
                            double z4r = z2r * z2r - z2i * z2i, z4i = 2.0 * z2r * z2i;
                            if (has_a) {
                                double ajr = ar[(int64_t)d * ns_l + j], aji = ai[(int64_t)d * ns_l + j];
                                u0r += ajr * z1r - aji * z1i; u0i += ajr * z1i + aji * z1r;
                                if (pg >= 2) { u1r -= ajr * z2r - aji * z2i; u1i -= ajr * z2i + aji * z2r; }
                                if (pg == 3) { u2r += 2.0 * (ajr * z3r - aji * z3i); u2i += 2.0 * (ajr * z3i + aji * z3r); }
                            }
                            if (has_b) {
                                double bjr = br[(int64_t)d * ns_l + j], bji = bi[(int64_t)d * ns_l + j];
                                u0r += bjr * z2r - bji * z2i; u0i += bjr * z2i + bji * z2r;
                                if (pg >= 2) { u1r -= 2.0 * (bjr * z3r - bji * z3i); u1i -= 2.0 * (bjr * z3i + bji * z3r); }
                                if (pg == 3) { u2r += 6.0 * (bjr * z4r - bji * z4i); u2i += 6.0 * (bjr * z4i + bji * z4r); }
                            }
                        }
                        int64_t oid = (int64_t)d * nt_l + i;
                        f0r[oid] += u0r; f0i[oid] += u0i;
                        if (pg >= 2) { f1r[oid] += u1r; f1i[oid] += u1i; }
                        if (pg == 3) { f2r[oid] += u2r; f2i[oid] += u2i; }
                    }
                }
            }
            continue;
        }
        double bx = centers[2 * b], by = centers[2 * b + 1];
        double rb = r_lvl[level[b]], inv_rb = 1.0 / rb, inv_rb2 = inv_rb * inv_rb;
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l4_boxes[ki];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double z0r = bx - sx[j], z0i = by - sy[j];
                double r2 = z0r * z0r + z0i * z0i;
                double ur = rb * z0r / r2, ui = -rb * z0i / r2;
                double up_r[78], up_i[78];
                up_r[0] = 1.0; up_i[0] = 0.0;
                for (int32_t k = 1; k <= p + 2; ++k) {
                    up_r[k] = up_r[k - 1] * ur - up_i[k - 1] * ui;
                    up_i[k] = up_r[k - 1] * ui + up_i[k - 1] * ur;
                }
                /* a / (z0 + w*rb) = (a/rb) * sum_{l>=0} (-1)^l u^{l+1} w^l
                 * b / (z0 + w*rb)^2 = (b/rb^2) * sum_{l>=0} (-1)^l (l+1) u^{l+2} w^l */
                for (int32_t d = 0; d < nd; ++d) {
                    double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * stride;
                    double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * stride;
                    double ajr = has_a ? (ar[(int64_t)d * ns_l + j] * inv_rb) : 0.0;
                    double aji = has_a ? (ai[(int64_t)d * ns_l + j] * inv_rb) : 0.0;
                    double bjr = has_b ? (br[(int64_t)d * ns_l + j] * inv_rb2) : 0.0;
                    double bji = has_b ? (bi[(int64_t)d * ns_l + j] * inv_rb2) : 0.0;
                    double neg = 1.0;
                    for (int32_t l = 0; l <= p; ++l) {
                        if (has_a) {
                            tlr[l] += neg * (ajr * up_r[l + 1] - aji * up_i[l + 1]);
                            tli[l] += neg * (ajr * up_i[l + 1] + aji * up_r[l + 1]);
                        }
                        if (has_b) {
                            double f = neg * (double)(l + 1);
                            tlr[l] += f * (bjr * up_r[l + 2] - bji * up_i[l + 2]);
                            tli[l] += f * (bjr * up_i[l + 2] + bji * up_r[l + 2]);
                        }
                        neg = -neg;
                    }
                }
            }
        }
    }
    double t5 = now_sec(); timings_out[4] = t5 - t4;

    /* 6. L2L */
    for (int32_t lv = 2; lv < max_depth; ++lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        double inv_rb = 1.0 / r_lvl[lv];
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            if (is_leaf[b] || tgt_end[b] <= tgt_start[b]) continue;
            double cx = centers[2 * b], cy = centers[2 * b + 1];
            for (int32_t ch = 0; ch < 4; ++ch) {
                int32_t c = children[4 * b + ch];
                if (c < 0 || tgt_end[c] <= tgt_start[c]) continue;
                double er = (centers[2 * c] - cx) * inv_rb;
                double ei = (centers[2 * c + 1] - cy) * inv_rb;
                double ep_r[76], ep_i[76], rpow[76];
                ep_r[0] = 1.0; ep_i[0] = 0.0; rpow[0] = 1.0;
                for (int32_t k = 1; k <= p; ++k) {
                    ep_r[k] = ep_r[k - 1] * er - ep_i[k - 1] * ei;
                    ep_i[k] = ep_r[k - 1] * ei + ep_i[k - 1] * er;
                    rpow[k] = rpow[k - 1] * 0.5;
                }
                for (int32_t d = 0; d < nd; ++d) {
                    const double *plr = lc_re + (int64_t)b * box_stride + (int64_t)d * stride;
                    const double *pli = lc_im + (int64_t)b * box_stride + (int64_t)d * stride;
                    double *clr = lc_re + (int64_t)c * box_stride + (int64_t)d * stride;
                    double *cli = lc_im + (int64_t)c * box_stride + (int64_t)d * stride;
                    for (int32_t l = 0; l <= p; ++l) {
                        double acc_r = 0.0, acc_i = 0.0;
                        for (int32_t k = l; k <= p; ++k) {
                            double cf = binom[k * bn_dim + l];
                            double tr = ep_r[k - l], ti = ep_i[k - l];
                            acc_r += cf * (plr[k] * tr - pli[k] * ti);
                            acc_i += cf * (plr[k] * ti + pli[k] * tr);
                        }
                        clr[l] += rpow[l] * acc_r;
                        cli[l] += rpow[l] * acc_i;
                    }
                }
            }
        }
    }
    double t6 = now_sec(); timings_out[5] = t6 - t5;

    /* 7. L2P */
    #pragma omp parallel for schedule(dynamic, 8)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double inv_rb = 1.0 / r_lvl[level[b]], inv_rb2 = inv_rb * inv_rb;
        for (int32_t i = t0_b; i < t1_b; ++i) {
            double wr = (tx[i] - cx) * inv_rb, wi = (ty[i] - cy) * inv_rb;
            for (int32_t d = 0; d < nd; ++d) {
                const double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * stride;
                const double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * stride;
                double pr = tlr[p], pi = tli[p];
                double dr = (double)p * tlr[p], di = (double)p * tli[p];
                double hr = (double)(p * (p - 1)) * tlr[p];
                double hi = (double)(p * (p - 1)) * tli[p];
                for (int32_t l = p - 1; l >= 0; --l) {
                    double npr = pr * wr - pi * wi + tlr[l];
                    double npi = pr * wi + pi * wr + tli[l];
                    pr = npr; pi = npi;
                    if (pg >= 2 && l >= 1) {
                        double ndr = dr * wr - di * wi + (double)l * tlr[l];
                        double ndi = dr * wi + di * wr + (double)l * tli[l];
                        dr = ndr; di = ndi;
                    }
                    if (pg == 3 && l >= 2) {
                        double ll1 = (double)(l * (l - 1));
                        double nhr = hr * wr - hi * wi + ll1 * tlr[l];
                        double nhi = hr * wi + hi * wr + ll1 * tli[l];
                        hr = nhr; hi = nhi;
                    }
                }
                int64_t oid = (int64_t)d * nt_l + i;
                f0r[oid] += pr; f0i[oid] += pi;
                if (pg >= 2) { f1r[oid] += inv_rb * dr; f1i[oid] += inv_rb * di; }
                if (pg == 3) { f2r[oid] += inv_rb2 * hr; f2i[oid] += inv_rb2 * hi; }
            }
        }
    }
    double t7 = now_sec(); timings_out[6] = t7 - t6;

    free(binom); free(mp_re); free(mp_im); free(lc_re); free(lc_im);
    return 0;
}

/* -------------------------------------------------------------------------
 * 2D Yukawa & Helmholtz Far-Field Engine (pg = 1, 2, 3; Wirtinger Hessian!)
 * ------------------------------------------------------------------------- */

int32_t classical_bessel2d_far_eval(
    int32_t is_helm, int32_t p, int32_t nd,
    int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr_val, double ki_val, double scale_re, double scale_im,
    double root_extent,
    int32_t n_boxes, int32_t n_leaves, int32_t max_depth,
    int32_t n_src, int32_t n_tgt,
    int32_t list3_p2p_thresh, int32_t list4_p2p_thresh,
    const int32_t *level, const int32_t *children, const uint8_t *is_leaf,
    const int32_t *coords_int, const double *centers,
    const int32_t *level_box_starts, const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l2_offs, const int32_t *l2_boxes,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *qr, const double *qi, const double *dip_r, const double *dip_i,
    double *pot_r, double *pot_i, double *grad_r, double *grad_i,
    double *hess_r, double *hess_i, double *timings_out
) {
    const int32_t n_m = 2 * p + 1;
    const int64_t box_stride = (int64_t)nd * (int64_t)n_m;
    const int64_t total_coeffs = (int64_t)n_boxes * box_stride;
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double kmag = hypot(kr_val, ki_val);
    /* k^2 / 4 and laplacian/2 = (-k^2/2 for helm, +kappa^2/2 for yukawa) */
    const double k2r = kr_val * kr_val - ki_val * ki_val;
    const double k2i = 2.0 * kr_val * ki_val;
    const double lap2_r = is_helm ? (-0.5 * k2r) : (0.5 * k2r);
    const double lap2_i = is_helm ? (-0.5 * k2i) : 0.0;

    double *mp_re = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *mp_im = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *lc_re = (double *)calloc((size_t)total_coeffs, sizeof(double));
    double *lc_im = (double *)calloc((size_t)total_coeffs, sizeof(double));
    if (!mp_re || !mp_im || !lc_re || !lc_im) {
        free(mp_re); free(mp_im); free(lc_re); free(lc_im);
        return -1;
    }

    double r_lvl[32], s_lvl[32];
    for (int32_t lv = 0; lv <= max_depth + 1; ++lv) {
        r_lvl[lv] = 0.5 * root_extent / (double)(1LL << lv);
        double ks = kmag * r_lvl[lv];
        if (ks < 1.0e-12) ks = 1.0e-12;
        s_lvl[lv] = (ks < 1.0) ? ks : 1.0;
    }

    /* 1. P2M */
    double t0 = now_sec();
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t s0 = src_start[b], s1 = src_end[b];
        if (s1 <= s0) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = kr_val * inv_sb, kds_i = ki_val * inv_sb;
        double kms_r = kr_val * sb, kms_i = ki_val * sb;
        double rr_buf[76], ri_buf[76], cr_buf[76], sr_buf[76];
        double fr[160], fi[160];
        int32_t off = p + 1;
        for (int32_t i = s0; i < s1; ++i) {
            double dx = sx[i] - cx, dy = sy[i] - cy;
            double rho = hypot(dx, dy);
            double c1 = (rho > 0.0) ? (dx / rho) : 1.0;
            double s1_a = (rho > 0.0) ? (dy / rho) : 0.0;
            cr_buf[0] = 1.0; sr_buf[0] = 0.0;
            for (int32_t n = 1; n <= p + 1; ++n) {
                cr_buf[n] = cr_buf[n - 1] * c1 - sr_buf[n - 1] * s1_a;
                sr_buf[n] = sr_buf[n - 1] * c1 + cr_buf[n - 1] * s1_a;
            }
            if (!is_helm) {
                eval_scaled_bessel_i_2d(p + 1, kr_val * rho, sb, rr_buf);
                for (int32_t n = 0; n <= p + 1; ++n) ri_buf[n] = 0.0;
            } else {
                eval_scaled_bessel_j_2d_cplx(p + 1, kr_val * rho, ki_val * rho, sb, rr_buf, ri_buf);
            }
            for (int32_t n = -(p + 1); n <= p + 1; ++n) {
                int32_t an = n < 0 ? -n : n;
                double sg = (is_helm && n < 0 && (an & 1)) ? -1.0 : 1.0;
                double er = cr_buf[an], ei = (n >= 0) ? (-sr_buf[an]) : sr_buf[an];
                double br = sg * rr_buf[an], bi = sg * ri_buf[an];
                fr[n + off] = br * er - bi * ei;
                fi[n + off] = br * ei + bi * er;
            }
            for (int32_t d = 0; d < nd; ++d) {
                double *mr = mp_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                double *mi = mp_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                if (has_chg) {
                    double qjr = qr[(int64_t)d * ns_l + i];
                    double qji = (is_helm && qi) ? qi[(int64_t)d * ns_l + i] : 0.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        double vr = fr[n + off], vi = fi[n + off];
                        mr[n + p] += qjr * vr - qji * vi;
                        mi[n + p] += qjr * vi + qji * vr;
                    }
                }
                if (has_dip) {
                    const double *dpr = dip_r + (int64_t)d * 2 * ns_l;
                    const double *dpi = (is_helm && dip_i) ? (dip_i + (int64_t)d * 2 * ns_l) : NULL;
                    double dxr = dpr[i], dyr = dpr[ns_l + i];
                    double dxi = dpi ? dpi[i] : 0.0, dyi = dpi ? dpi[ns_l + i] : 0.0;
                    double dpr_p = 0.5 * (dxr - dyi), dpi_p = 0.5 * (dxi + dyr);
                    double dpr_m = 0.5 * (dxr + dyi), dpi_m = 0.5 * (dxi - dyr);
                    double sign_p = is_helm ? -1.0 : 1.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        int32_t an = n < 0 ? -n : n;
                        int32_t am1 = (n - 1) < 0 ? -(n - 1) : (n - 1);
                        int32_t ap1 = (n + 1) < 0 ? -(n + 1) : (n + 1);
                        double km_r = (am1 < an) ? kds_r : kms_r;
                        double km_i = (am1 < an) ? kds_i : kms_i;
                        double kp_r = (ap1 < an) ? kds_r : kms_r;
                        double kp_i = (ap1 < an) ? kds_i : kms_i;
                        double vm_r = dpr_m * fr[n - 1 + off] - dpi_m * fi[n - 1 + off];
                        double vm_i = dpr_m * fi[n - 1 + off] + dpi_m * fr[n - 1 + off];
                        double vp_r = sign_p * (dpr_p * fr[n + 1 + off] - dpi_p * fi[n + 1 + off]);
                        double vp_i = sign_p * (dpr_p * fi[n + 1 + off] + dpi_p * fr[n + 1 + off]);
                        mr[n + p] += (km_r * vm_r - km_i * vm_i) + (kp_r * vp_r - kp_i * vp_i);
                        mi[n + p] += (km_r * vm_i + km_i * vm_r) + (kp_r * vp_i + kp_i * vp_r);
                    }
                }
            }
        }
    }
    double t1 = now_sec(); timings_out[0] = t1 - t0;

    /* 2. M2M */
    for (int32_t lv = max_depth - 1; lv >= 2; --lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        double rp = r_lvl[lv], sp = s_lvl[lv], sc = s_lvl[lv + 1];
        double rho = 0.5 * sqrt(2.0) * rp;
        double rr_m[152], ri_m[152];
        if (!is_helm) {
            eval_scaled_bessel_i_2d(2 * p, kr_val * rho, sp, rr_m);
            for (int32_t k = 0; k <= 2 * p; ++k) ri_m[k] = 0.0;
        } else {
            eval_scaled_bessel_j_2d_cplx(2 * p, kr_val * rho, ki_val * rho, sp, rr_m, ri_m);
        }
        double *tr_m2m = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        double *ti_m2m = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        if (!tr_m2m || !ti_m2m) {
            free(tr_m2m); free(ti_m2m); free(mp_re); free(mp_im); free(lc_re); free(lc_im);
            return -1;
        }
        double ratio = sc / sp;
        for (int32_t ch = 0; ch < 4; ++ch) {
            double dx = (ch & 1) ? 0.5 * rp : -0.5 * rp;
            double dy = (ch & 2) ? 0.5 * rp : -0.5 * rp;
            double phi = atan2(dy, dx);
            for (int32_t n = -p; n <= p; ++n) {
                int32_t an = n < 0 ? -n : n;
                for (int32_t m = -p; m <= p; ++m) {
                    int32_t am = m < 0 ? -m : m;
                    int32_t dnm = n - m;
                    int32_t ad = dnm < 0 ? -dnm : dnm;
                    double sg = (is_helm && dnm < 0 && (ad & 1)) ? -1.0 : 1.0;
                    double sc_f = pow_int_pos(ratio, am) * pow_int_pos(sp, am + ad - an) * sg;
                    double ang = -(double)dnm * phi;
                    double ca = cos(ang), sa = sin(ang);
                    double br = sc_f * rr_m[ad], bi = sc_f * ri_m[ad];
                    int32_t idx = (ch * n_m + (n + p)) * n_m + (m + p);
                    tr_m2m[idx] = br * ca - bi * sa;
                    ti_m2m[idx] = br * sa + bi * ca;
                }
            }
        }
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            if (is_leaf[b] || src_end[b] <= src_start[b]) continue;
            for (int32_t ch = 0; ch < 4; ++ch) {
                int32_t c = children[4 * b + ch];
                if (c < 0 || src_end[c] <= src_start[c]) continue;
                const double *tr = tr_m2m + ch * n_m * n_m;
                const double *ti = ti_m2m + ch * n_m * n_m;
                for (int32_t d = 0; d < nd; ++d) {
                    const double *cmr = mp_re + (int64_t)c * box_stride + (int64_t)d * n_m;
                    const double *cmi = mp_im + (int64_t)c * box_stride + (int64_t)d * n_m;
                    double *pmr = mp_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *pmi = mp_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    for (int32_t n = 0; n < n_m; ++n) {
                        const double *tr_r = tr + n * n_m, *ti_r = ti + n * n_m;
                        double ar = 0.0, ai = 0.0;
                        for (int32_t m = 0; m < n_m; ++m) {
                            ar += tr_r[m] * cmr[m] - ti_r[m] * cmi[m];
                            ai += tr_r[m] * cmi[m] + ti_r[m] * cmr[m];
                        }
                        pmr[n] += ar; pmi[n] += ai;
                    }
                }
            }
        }
        free(tr_m2m); free(ti_m2m);
    }
    double t2 = now_sec(); timings_out[1] = t2 - t1;

    /* 3. List-2 M2L */
    for (int32_t lv = 2; lv <= max_depth; ++lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        if (b1 <= b0) continue;
        double h_lv = 2.0 * r_lvl[lv], sl = s_lvl[lv];
        double *m2l_r = (double *)calloc((size_t)(49 * n_m * n_m), sizeof(double));
        double *m2l_i = (double *)calloc((size_t)(49 * n_m * n_m), sizeof(double));
        if (!m2l_r || !m2l_i) {
            free(m2l_r); free(m2l_i); free(mp_re); free(mp_im); free(lc_re); free(lc_im);
            return -1;
        }
        double ur[152], ui[152];
        for (int32_t dx_i = -3; dx_i <= 3; ++dx_i) {
            for (int32_t dy_i = -3; dy_i <= 3; ++dy_i) {
                if (dx_i >= -1 && dx_i <= 1 && dy_i >= -1 && dy_i <= 1) continue;
                int32_t slot = (dx_i + 3) * 7 + (dy_i + 3);
                double rx = (double)dx_i * h_lv, ry = (double)dy_i * h_lv;
                double R = hypot(rx, ry), alpha = atan2(ry, rx);
                if (!is_helm) {
                    eval_scaled_bessel_k_2d(2 * p, kr_val * R, sl, ur);
                    for (int32_t k = 0; k <= 2 * p; ++k) ui[k] = 0.0;
                } else {
                    eval_scaled_hankel1_2d_cplx(2 * p, kr_val * R, ki_val * R, sl, ur, ui);
                }
                double *tr = m2l_r + slot * n_m * n_m, *ti = m2l_i + slot * n_m * n_m;
                for (int32_t l = -p; l <= p; ++l) {
                    int32_t al = l < 0 ? -l : l;
                    double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        int32_t an = n < 0 ? -n : n;
                        int32_t dnl = n - l, ad = dnl < 0 ? -dnl : dnl;
                        double sg = (is_helm && dnl < 0 && (ad & 1)) ? -1.0 : 1.0;
                        double cf = lsgn * sg * pow_int_pos(sl, al + an - ad);
                        double ang = (double)dnl * alpha;
                        double ca = cos(ang), sa = sin(ang);
                        double br = cf * ur[ad], bi = cf * ui[ad];
                        tr[(l + p) * n_m + (n + p)] = br * ca - bi * sa;
                        ti[(l + p) * n_m + (n + p)] = br * sa + bi * ca;
                    }
                }
            }
        }
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            int32_t ls = l2_offs[b], le = l2_offs[b + 1];
            if (le <= ls) continue;
            int32_t bix = coords_int[2 * b], biy = coords_int[2 * b + 1];
            for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
                int32_t s = l2_boxes[ki_i];
                int32_t dx_i = bix - coords_int[2 * s], dy_i = biy - coords_int[2 * s + 1];
                int32_t slot = (dx_i + 3) * 7 + (dy_i + 3);
                const double *tr = m2l_r + slot * n_m * n_m, *ti = m2l_i + slot * n_m * n_m;
                for (int32_t d = 0; d < nd; ++d) {
                    const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * n_m;
                    const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * n_m;
                    double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    for (int32_t l = 0; l < n_m; ++l) {
                        const double *tr_r = tr + l * n_m, *ti_r = ti + l * n_m;
                        double ar = 0.0, ai = 0.0;
                        for (int32_t n = 0; n < n_m; ++n) {
                            ar += tr_r[n] * smr[n] - ti_r[n] * smi[n];
                            ai += tr_r[n] * smi[n] + ti_r[n] * smr[n];
                        }
                        tlr[l] += ar; tli[l] += ai;
                    }
                }
            }
        }
        free(m2l_r); free(m2l_i);
    }
    double t3 = now_sec(); timings_out[2] = t3 - t2;

    /* 4. List-3 M2P (pg = 1, 2, 3) */
    const int32_t pad = (pg == 3) ? 2 : 1;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l3_boxes[ki_i];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= list3_p2p_thresh) {
                if (!is_helm) {
                    p2p_2d_real_range_pg3(
                        1, nd, has_chg, has_dip, pg, kr_val, scale_re,
                        t0_b, t1_b, s0, s1, n_src, n_tgt, tx, ty, sx, sy,
                        qr, dip_r, pot_r, grad_r, hess_r
                    );
                } else {
                    p2p_2d_helm_range_pg3(
                        nd, has_chg, has_dip, pg, kr_val, ki_val, scale_re, scale_im,
                        t0_b, t1_b, s0, s1, n_src, n_tgt, tx, ty, sx, sy,
                        qr, qi, dip_r, dip_i, pot_r, pot_i, grad_r, grad_i, hess_r, hess_i
                    );
                }
                continue;
            }
            double scx = centers[2 * s], scy = centers[2 * s + 1];
            double ss = s_lvl[level[s]], inv_ss = 1.0 / ss;
            double ss2 = ss * ss, inv_ss2 = inv_ss * inv_ss;
            double kds_r = 0.5 * kr_val * inv_ss, kds_i = 0.5 * ki_val * inv_ss;
            double kms_r = 0.5 * kr_val * ss, kms_i = 0.5 * ki_val * ss;
            double qk2_r = 0.25 * k2r, qk2_i = 0.25 * k2i;
            double ur[78], ui[78], cr_b[78], sr_b[78];
            double fr[164], fi[164];
            int32_t off = p + pad;
            for (int32_t i = t0_b; i < t1_b; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy;
                double r = hypot(dx, dy);
                double c1 = dx / r, s1_a = dy / r;
                cr_b[0] = 1.0; sr_b[0] = 0.0;
                for (int32_t n = 1; n <= p + pad; ++n) {
                    cr_b[n] = cr_b[n - 1] * c1 - sr_b[n - 1] * s1_a;
                    sr_b[n] = sr_b[n - 1] * c1 + cr_b[n - 1] * s1_a;
                }
                if (!is_helm) {
                    eval_scaled_bessel_k_2d(p + pad, kr_val * r, ss, ur);
                    for (int32_t n = 0; n <= p + pad; ++n) ui[n] = 0.0;
                } else {
                    eval_scaled_hankel1_2d_cplx(p + pad, kr_val * r, ki_val * r, ss, ur, ui);
                }
                for (int32_t n = -(p + pad); n <= p + pad; ++n) {
                    int32_t an = n < 0 ? -n : n;
                    double sg = (is_helm && n < 0 && (an & 1)) ? -1.0 : 1.0;
                    double er = cr_b[an], ei = (n >= 0) ? sr_b[an] : -sr_b[an];
                    double br = sg * ur[an], bi = sg * ui[an];
                    fr[n + off] = br * er - bi * ei;
                    fi[n + off] = br * ei + bi * er;
                }
                for (int32_t d = 0; d < nd; ++d) {
                    const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * n_m;
                    const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * n_m;
                    double upr = 0.0, upi = 0.0;
                    double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                    double dz2r = 0.0, dz2i = 0.0, dzb2r = 0.0, dzb2i = 0.0;
                    for (int32_t n = -p; n <= p; ++n) {
                        double mr = smr[n + p], mi = smi[n + p];
                        double vr = fr[n + off], vi = fi[n + off];
                        upr += mr * vr - mi * vi;
                        upi += mr * vi + mi * vr;
                        if (pg >= 2) {
                            int32_t an = n < 0 ? -n : n;
                            int32_t am1 = (n - 1) < 0 ? -(n - 1) : (n - 1);
                            int32_t ap1 = (n + 1) < 0 ? -(n + 1) : (n + 1);
                            double fm_r = (am1 > an) ? kds_r : kms_r;
                            double fm_i = (am1 > an) ? kds_i : kms_i;
                            double fp_r = (ap1 > an) ? kds_r : kms_r;
                            double fp_i = (ap1 > an) ? kds_i : kms_i;
                            double tm_r = fm_r * fr[n - 1 + off] - fm_i * fi[n - 1 + off];
                            double tm_i = fm_r * fi[n - 1 + off] + fm_i * fr[n - 1 + off];
                            double tp_r = fp_r * fr[n + 1 + off] - fp_i * fi[n + 1 + off];
                            double tp_i = fp_r * fi[n + 1 + off] + fp_i * fr[n + 1 + off];
                            double dx_fr, dx_fi, dy_fr, dy_fi;
                            if (is_helm) {
                                dx_fr = tm_r - tp_r; dx_fi = tm_i - tp_i;
                                dy_fr = -(tm_i + tp_i); dy_fi = tm_r + tp_r;
                            } else {
                                dx_fr = -(tm_r + tp_r); dx_fi = -(tm_i + tp_i);
                                dy_fr = -(tp_i - tm_i); dy_fi = tp_r - tm_r;
                            }
                            gxr += mr * dx_fr - mi * dx_fi;
                            gxi += mr * dx_fi + mi * dx_fr;
                            gyr += mr * dy_fr - mi * dy_fi;
                            gyi += mr * dy_fi + mi * dy_fr;
                        }
                        if (pg == 3) {
                            int32_t an = n < 0 ? -n : n;
                            int32_t am2 = (n - 2) < 0 ? -(n - 2) : (n - 2);
                            int32_t ap2 = (n + 2) < 0 ? -(n + 2) : (n + 2);
                            double sm2 = (am2 == an) ? 1.0 : ((am2 > an) ? inv_ss2 : ss2);
                            double sp2 = (ap2 == an) ? 1.0 : ((ap2 > an) ? inv_ss2 : ss2);
                            double wm_r = sm2 * (qk2_r * fr[n - 2 + off] - qk2_i * fi[n - 2 + off]);
                            double wm_i = sm2 * (qk2_r * fi[n - 2 + off] + qk2_i * fr[n - 2 + off]);
                            double wp_r = sp2 * (qk2_r * fr[n + 2 + off] - qk2_i * fi[n + 2 + off]);
                            double wp_i = sp2 * (qk2_r * fi[n + 2 + off] + qk2_i * fr[n + 2 + off]);
                            dz2r += mr * wm_r - mi * wm_i;
                            dz2i += mr * wm_i + mi * wm_r;
                            dzb2r += mr * wp_r - mi * wp_i;
                            dzb2i += mr * wp_i + mi * wp_r;
                        }
                    }
                    pot_r[(int64_t)d * nt_l + i] += scale_re * upr - scale_im * upi;
                    if (is_helm && pot_i) pot_i[(int64_t)d * nt_l + i] += scale_re * upi + scale_im * upr;
                    if (pg >= 2) {
                        double *gpr = grad_r + (int64_t)d * 2 * nt_l;
                        gpr[i] += scale_re * gxr - scale_im * gxi;
                        gpr[nt_l + i] += scale_re * gyr - scale_im * gyi;
                        if (is_helm && grad_i) {
                            double *gpi = grad_i + (int64_t)d * 2 * nt_l;
                            gpi[i] += scale_re * gxi + scale_im * gxr;
                            gpi[nt_l + i] += scale_re * gyi + scale_im * gyr;
                        }
                    }
                    if (pg == 3) {
                        double l2u_r = lap2_r * upr - lap2_i * upi;
                        double l2u_i = lap2_r * upi + lap2_i * upr;
                        double s_r = dz2r + dzb2r, s_i = dz2i + dzb2i;
                        double d_r = dz2r - dzb2r, d_i = dz2i - dzb2i;
                        double hxx_r = s_r + l2u_r, hxx_i = s_i + l2u_i;
                        double hyy_r = -s_r + l2u_r, hyy_i = -s_i + l2u_i;
                        double hxy_r = -d_i, hxy_i = d_r;
                        double *hpr = hess_r + (int64_t)d * 3 * nt_l;
                        hpr[i] += scale_re * hxx_r - scale_im * hxx_i;
                        hpr[nt_l + i] += scale_re * hxy_r - scale_im * hxy_i;
                        hpr[2 * nt_l + i] += scale_re * hyy_r - scale_im * hyy_i;
                        if (is_helm && hess_i) {
                            double *hpi = hess_i + (int64_t)d * 3 * nt_l;
                            hpi[i] += scale_re * hxx_i + scale_im * hxx_r;
                            hpi[nt_l + i] += scale_re * hxy_i + scale_im * hxy_r;
                            hpi[2 * nt_l + i] += scale_re * hyy_i + scale_im * hyy_r;
                        }
                    }
                }
            }
        }
    }
    double t4 = now_sec(); timings_out[3] = t4 - t3;

    /* 5. List-4 P2L */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (is_leaf[b] && (t1_b - t0_b) <= list4_p2p_thresh) {
            for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
                int32_t s = l4_boxes[ki_i];
                if (!is_helm) {
                    p2p_2d_real_range_pg3(
                        1, nd, has_chg, has_dip, pg, kr_val, scale_re,
                        t0_b, t1_b, src_start[s], src_end[s],
                        n_src, n_tgt, tx, ty, sx, sy, qr, dip_r, pot_r, grad_r, hess_r
                    );
                } else {
                    p2p_2d_helm_range_pg3(
                        nd, has_chg, has_dip, pg, kr_val, ki_val, scale_re, scale_im,
                        t0_b, t1_b, src_start[s], src_end[s],
                        n_src, n_tgt, tx, ty, sx, sy,
                        qr, qi, dip_r, dip_i, pot_r, pot_i, grad_r, grad_i, hess_r, hess_i
                    );
                }
            }
            continue;
        }
        double bx = centers[2 * b], by = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double kds_r = kr_val * inv_sb, kds_i = ki_val * inv_sb;
        double kms_r = kr_val * sb, kms_i = ki_val * sb;
        double ur[76], ui[76], cr_b[76], sr_b[76];
        double hr[160], hi[160];
        int32_t off = p + 1;
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l4_boxes[ki_i];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double dx = bx - sx[j], dy = by - sy[j];
                double R = hypot(dx, dy);
                double c1 = dx / R, s1_a = dy / R;
                cr_b[0] = 1.0; sr_b[0] = 0.0;
                for (int32_t n = 1; n <= p + 1; ++n) {
                    cr_b[n] = cr_b[n - 1] * c1 - sr_b[n - 1] * s1_a;
                    sr_b[n] = sr_b[n - 1] * c1 + cr_b[n - 1] * s1_a;
                }
                if (!is_helm) {
                    eval_scaled_bessel_k_2d(p + 1, kr_val * R, sb, ur);
                    for (int32_t n = 0; n <= p + 1; ++n) ui[n] = 0.0;
                } else {
                    eval_scaled_hankel1_2d_cplx(p + 1, kr_val * R, ki_val * R, sb, ur, ui);
                }
                for (int32_t m = -(p + 1); m <= p + 1; ++m) {
                    int32_t am = m < 0 ? -m : m;
                    double sg = (is_helm && m < 0 && (am & 1)) ? -1.0 : 1.0;
                    double er = cr_b[am], ei = (m >= 0) ? sr_b[am] : -sr_b[am];
                    double br = sg * ur[am], bi = sg * ui[am];
                    hr[m + off] = br * er - bi * ei;
                    hi[m + off] = br * ei + bi * er;
                }
                for (int32_t d = 0; d < nd; ++d) {
                    double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    if (has_chg) {
                        double qjr = qr[(int64_t)d * ns_l + j];
                        double qji = (is_helm && qi) ? qi[(int64_t)d * ns_l + j] : 0.0;
                        for (int32_t l = -p; l <= p; ++l) {
                            int32_t al = l < 0 ? -l : l;
                            double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                            double vr = lsgn * hr[-l + off], vi = lsgn * hi[-l + off];
                            tlr[l + p] += qjr * vr - qji * vi;
                            tli[l + p] += qjr * vi + qji * vr;
                        }
                    }
                    if (has_dip) {
                        const double *dpr = dip_r + (int64_t)d * 2 * ns_l;
                        const double *dpi = (is_helm && dip_i) ? (dip_i + (int64_t)d * 2 * ns_l) : NULL;
                        double dxr = dpr[j], dyr = dpr[ns_l + j];
                        double dxi = dpi ? dpi[j] : 0.0, dyi = dpi ? dpi[ns_l + j] : 0.0;
                        double dpr_p = 0.5 * (dxr - dyi), dpi_p = 0.5 * (dxi + dyr);
                        double dpr_m = 0.5 * (dxr + dyi), dpi_m = 0.5 * (dxi - dyr);
                        double sign_p = is_helm ? -1.0 : 1.0;
                        for (int32_t l = -p; l <= p; ++l) {
                            int32_t al = l < 0 ? -l : l;
                            double lsgn = (!is_helm && (al & 1)) ? -1.0 : 1.0;
                            int32_t m1 = 1 - l, m2 = -1 - l;
                            int32_t a1 = m1 < 0 ? -m1 : m1, a2 = m2 < 0 ? -m2 : m2;
                            double f1r = (a1 > al) ? kds_r : kms_r;
                            double f1i = (a1 > al) ? kds_i : kms_i;
                            double f2r = (a2 > al) ? kds_r : kms_r;
                            double f2i = (a2 > al) ? kds_i : kms_i;
                            double t1r = dpr_m * hr[m1 + off] - dpi_m * hi[m1 + off];
                            double t1i = dpr_m * hi[m1 + off] + dpi_m * hr[m1 + off];
                            double t2r = sign_p * (dpr_p * hr[m2 + off] - dpi_p * hi[m2 + off]);
                            double t2i = sign_p * (dpr_p * hi[m2 + off] + dpi_p * hr[m2 + off]);
                            tlr[l + p] += lsgn * ((f1r * t1r - f1i * t1i) + (f2r * t2r - f2i * t2i));
                            tli[l + p] += lsgn * ((f1r * t1i + f1i * t1r) + (f2r * t2i + f2i * t2r));
                        }
                    }
                }
            }
        }
    }
    double t5 = now_sec(); timings_out[4] = t5 - t4;

    /* 6. L2L */
    for (int32_t lv = 2; lv < max_depth; ++lv) {
        int32_t b0 = level_box_starts[lv], b1 = level_box_starts[lv + 1];
        double rp = r_lvl[lv], sp = s_lvl[lv], sc = s_lvl[lv + 1];
        double rho = 0.5 * sqrt(2.0) * rp;
        double rr_l[152], ri_l[152];
        if (!is_helm) {
            eval_scaled_bessel_i_2d(2 * p, kr_val * rho, sp, rr_l);
            for (int32_t k = 0; k <= 2 * p; ++k) ri_l[k] = 0.0;
        } else {
            eval_scaled_bessel_j_2d_cplx(2 * p, kr_val * rho, ki_val * rho, sp, rr_l, ri_l);
        }
        double *tr_l2l = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        double *ti_l2l = (double *)malloc((size_t)(4 * n_m * n_m) * sizeof(double));
        if (!tr_l2l || !ti_l2l) {
            free(tr_l2l); free(ti_l2l); free(mp_re); free(mp_im); free(lc_re); free(lc_im);
            return -1;
        }
        double ratio = sc / sp;
        for (int32_t ch = 0; ch < 4; ++ch) {
            double dx = (ch & 1) ? 0.5 * rp : -0.5 * rp;
            double dy = (ch & 2) ? 0.5 * rp : -0.5 * rp;
            double phi = atan2(dy, dx);
            for (int32_t l = -p; l <= p; ++l) {
                int32_t al = l < 0 ? -l : l;
                for (int32_t m = -p; m <= p; ++m) {
                    int32_t am = m < 0 ? -m : m;
                    int32_t dml = m - l, ad = dml < 0 ? -dml : dml;
                    double sg = (is_helm && dml < 0 && (ad & 1)) ? -1.0 : 1.0;
                    double sc_f = pow_int_pos(ratio, al) * pow_int_pos(sp, al + ad - am) * sg;
                    double ang = (double)dml * phi;
                    double ca = cos(ang), sa = sin(ang);
                    double br = sc_f * rr_l[ad], bi = sc_f * ri_l[ad];
                    int32_t idx = (ch * n_m + (l + p)) * n_m + (m + p);
                    tr_l2l[idx] = br * ca - bi * sa;
                    ti_l2l[idx] = br * sa + bi * ca;
                }
            }
        }
        #pragma omp parallel for schedule(dynamic, 8)
        for (int32_t b = b0; b < b1; ++b) {
            if (is_leaf[b] || tgt_end[b] <= tgt_start[b]) continue;
            for (int32_t ch = 0; ch < 4; ++ch) {
                int32_t c = children[4 * b + ch];
                if (c < 0 || tgt_end[c] <= tgt_start[c]) continue;
                const double *tr = tr_l2l + ch * n_m * n_m, *ti = ti_l2l + ch * n_m * n_m;
                for (int32_t d = 0; d < nd; ++d) {
                    const double *plr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                    const double *pli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                    double *clr = lc_re + (int64_t)c * box_stride + (int64_t)d * n_m;
                    double *cli = lc_im + (int64_t)c * box_stride + (int64_t)d * n_m;
                    for (int32_t l = 0; l < n_m; ++l) {
                        const double *tr_r = tr + l * n_m, *ti_r = ti + l * n_m;
                        double ar = 0.0, ai = 0.0;
                        for (int32_t m = 0; m < n_m; ++m) {
                            ar += tr_r[m] * plr[m] - ti_r[m] * pli[m];
                            ai += tr_r[m] * pli[m] + ti_r[m] * plr[m];
                        }
                        clr[l] += ar; cli[l] += ai;
                    }
                }
            }
        }
        free(tr_l2l); free(ti_l2l);
    }
    double t6 = now_sec(); timings_out[5] = t6 - t5;

    /* 7. L2P (pg = 1, 2, 3) */
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        double cx = centers[2 * b], cy = centers[2 * b + 1];
        double sb = s_lvl[level[b]], inv_sb = 1.0 / sb;
        double sb2 = sb * sb, inv_sb2 = inv_sb * inv_sb;
        double kds_r = 0.5 * kr_val * inv_sb, kds_i = 0.5 * ki_val * inv_sb;
        double kms_r = 0.5 * kr_val * sb, kms_i = 0.5 * ki_val * sb;
        double qk2_r = 0.25 * k2r, qk2_i = 0.25 * k2i;
        double rr_b[78], ri_b[78], cr_b[78], sr_b[78];
        double fr[164], fi[164];
        int32_t off = p + pad;
        for (int32_t i = t0_b; i < t1_b; ++i) {
            double dx = tx[i] - cx, dy = ty[i] - cy;
            double r = hypot(dx, dy);
            double c1 = (r > 0.0) ? (dx / r) : 1.0;
            double s1_a = (r > 0.0) ? (dy / r) : 0.0;
            cr_b[0] = 1.0; sr_b[0] = 0.0;
            for (int32_t n = 1; n <= p + pad; ++n) {
                cr_b[n] = cr_b[n - 1] * c1 - sr_b[n - 1] * s1_a;
                sr_b[n] = sr_b[n - 1] * c1 + cr_b[n - 1] * s1_a;
            }
            if (!is_helm) {
                eval_scaled_bessel_i_2d(p + pad, kr_val * r, sb, rr_b);
                for (int32_t n = 0; n <= p + pad; ++n) ri_b[n] = 0.0;
            } else {
                eval_scaled_bessel_j_2d_cplx(p + pad, kr_val * r, ki_val * r, sb, rr_b, ri_b);
            }
            for (int32_t l = -(p + pad); l <= p + pad; ++l) {
                int32_t al = l < 0 ? -l : l;
                double sg = (is_helm && l < 0 && (al & 1)) ? -1.0 : 1.0;
                double er = cr_b[al], ei = (l >= 0) ? sr_b[al] : -sr_b[al];
                double br = sg * rr_b[al], bi = sg * ri_b[al];
                fr[l + off] = br * er - bi * ei;
                fi[l + off] = br * ei + bi * er;
            }
            for (int32_t d = 0; d < nd; ++d) {
                const double *tlr = lc_re + (int64_t)b * box_stride + (int64_t)d * n_m;
                const double *tli = lc_im + (int64_t)b * box_stride + (int64_t)d * n_m;
                double upr = 0.0, upi = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0;
                double dz2r = 0.0, dz2i = 0.0, dzb2r = 0.0, dzb2i = 0.0;
                for (int32_t l = -p; l <= p; ++l) {
                    double lr = tlr[l + p], li_v = tli[l + p];
                    double vr = fr[l + off], vi = fi[l + off];
                    upr += lr * vr - li_v * vi;
                    upi += lr * vi + li_v * vr;
                    if (pg >= 2) {
                        int32_t al = l < 0 ? -l : l;
                        int32_t am1 = (l - 1) < 0 ? -(l - 1) : (l - 1);
                        int32_t ap1 = (l + 1) < 0 ? -(l + 1) : (l + 1);
                        double fm_r = (am1 < al) ? kds_r : kms_r;
                        double fm_i = (am1 < al) ? kds_i : kms_i;
                        double fp_r = (ap1 < al) ? kds_r : kms_r;
                        double fp_i = (ap1 < al) ? kds_i : kms_i;
                        double tm_r = fm_r * fr[l - 1 + off] - fm_i * fi[l - 1 + off];
                        double tm_i = fm_r * fi[l - 1 + off] + fm_i * fr[l - 1 + off];
                        double tp_r = fp_r * fr[l + 1 + off] - fp_i * fi[l + 1 + off];
                        double tp_i = fp_r * fi[l + 1 + off] + fp_i * fr[l + 1 + off];
                        double dx_fr, dx_fi, dy_fr, dy_fi;
                        if (is_helm) {
                            dx_fr = tm_r - tp_r; dx_fi = tm_i - tp_i;
                            dy_fr = -(tm_i + tp_i); dy_fi = tm_r + tp_r;
                        } else {
                            dx_fr = tm_r + tp_r; dx_fi = tm_i + tp_i;
                            dy_fr = -(tm_i - tp_i); dy_fi = tm_r - tp_r;
                        }
                        gxr += lr * dx_fr - li_v * dx_fi;
                        gxi += lr * dx_fi + li_v * dx_fr;
                        gyr += lr * dy_fr - li_v * dy_fi;
                        gyi += lr * dy_fi + li_v * dy_fr;
                    }
                    if (pg == 3) {
                        int32_t al = l < 0 ? -l : l;
                        int32_t am2 = (l - 2) < 0 ? -(l - 2) : (l - 2);
                        int32_t ap2 = (l + 2) < 0 ? -(l + 2) : (l + 2);
                        /* r_{|l|} = J/I / s^{|l|}; need s^{|m|-|l|} * r_{|m|} */
                        double sm2 = (am2 == al) ? 1.0 : ((am2 < al) ? inv_sb2 : sb2);
                        double sp2 = (ap2 == al) ? 1.0 : ((ap2 < al) ? inv_sb2 : sb2);
                        double wm_r = sm2 * (qk2_r * fr[l - 2 + off] - qk2_i * fi[l - 2 + off]);
                        double wm_i = sm2 * (qk2_r * fi[l - 2 + off] + qk2_i * fr[l - 2 + off]);
                        double wp_r = sp2 * (qk2_r * fr[l + 2 + off] - qk2_i * fi[l + 2 + off]);
                        double wp_i = sp2 * (qk2_r * fi[l + 2 + off] + qk2_i * fr[l + 2 + off]);
                        dz2r += lr * wm_r - li_v * wm_i;
                        dz2i += lr * wm_i + li_v * wm_r;
                        dzb2r += lr * wp_r - li_v * wp_i;
                        dzb2i += lr * wp_i + li_v * wp_r;
                    }
                }
                pot_r[(int64_t)d * nt_l + i] += scale_re * upr - scale_im * upi;
                if (is_helm && pot_i) pot_i[(int64_t)d * nt_l + i] += scale_re * upi + scale_im * upr;
                if (pg >= 2) {
                    double *gpr = grad_r + (int64_t)d * 2 * nt_l;
                    gpr[i] += scale_re * gxr - scale_im * gxi;
                    gpr[nt_l + i] += scale_re * gyr - scale_im * gyi;
                    if (is_helm && grad_i) {
                        double *gpi = grad_i + (int64_t)d * 2 * nt_l;
                        gpi[i] += scale_re * gxi + scale_im * gxr;
                        gpi[nt_l + i] += scale_re * gyi + scale_im * gyr;
                    }
                }
                if (pg == 3) {
                    double l2u_r = lap2_r * upr - lap2_i * upi;
                    double l2u_i = lap2_r * upi + lap2_i * upr;
                    double s_r = dz2r + dzb2r, s_i = dz2i + dzb2i;
                    double d_r = dz2r - dzb2r, d_i = dz2i - dzb2i;
                    double hxx_r = s_r + l2u_r, hxx_i = s_i + l2u_i;
                    double hyy_r = -s_r + l2u_r, hyy_i = -s_i + l2u_i;
                    double hxy_r = -d_i, hxy_i = d_r;
                    double *hpr = hess_r + (int64_t)d * 3 * nt_l;
                    hpr[i] += scale_re * hxx_r - scale_im * hxx_i;
                    hpr[nt_l + i] += scale_re * hxy_r - scale_im * hxy_i;
                    hpr[2 * nt_l + i] += scale_re * hyy_r - scale_im * hyy_i;
                    if (is_helm && hess_i) {
                        double *hpi = hess_i + (int64_t)d * 3 * nt_l;
                        hpi[i] += scale_re * hxx_i + scale_im * hxx_r;
                        hpi[nt_l + i] += scale_re * hxy_i + scale_im * hxy_r;
                        hpi[2 * nt_l + i] += scale_re * hyy_i + scale_im * hyy_r;
                    }
                }
            }
        }
    }
    double t7 = now_sec(); timings_out[6] = t7 - t6;

    free(mp_re); free(mp_im); free(lc_re); free(lc_im);
    return 0;
}

/* -------------------------------------------------------------------------
 * 3D Scalar P2P & Direct Kernels (Laplace, Yukawa, Helmholtz; pg = 1, 2, 3)
 * ------------------------------------------------------------------------- */

static inline void fast_sincos_vec(double x, double *s_out, double *c_out) {
    /* Cody-Waite range reduction to [-pi/4, pi/4] + degree-13/14 minimax
     * polynomials (accurate to < 3e-16 for |x| < 1e5, fully SIMD-vectorizable). */
    const double inv_pio2 = 0.636619772367581343075535053490057448;
    const double pio2_hi  = 1.57079632673412561417e+00;
    const double pio2_mid = 6.07710050650619224932e-11;
    const double pio2_lo  = 2.02226624879595063154e-21;
    double fn = rint(x * inv_pio2);
    int64_t q = (int64_t)fn;
    double r = ((x - fn * pio2_hi) - fn * pio2_mid) - fn * pio2_lo;
    double r2 = r * r;
    double sp = r * (1.0 + r2 * (-1.66666666666666324348e-01
                    + r2 * ( 8.33333333332248946124e-03
                    + r2 * (-1.98412698298579493134e-04
                    + r2 * ( 2.75573137070700676789e-06
                    + r2 * (-2.50507602534068634195e-08
                    + r2 *   1.58969099521155010221e-10))))));
    double cp = 1.0 + r2 * (-5.00000000000000000000e-01
                    + r2 * ( 4.16666666666666019037e-02
                    + r2 * (-1.38888888888741095749e-03
                    + r2 * ( 2.48015872894767294178e-05
                    + r2 * (-2.75573143513906633035e-07
                    + r2 * ( 2.08757232129817482790e-09
                    + r2 * (-1.13596475577881948265e-11)))))));
    int64_t q0 = q & 1;
    int64_t q1 = q & 2;
    double sv = q0 ? cp : sp;
    double cv = q0 ? -sp : cp;
    double sgn = q1 ? -1.0 : 1.0;
    *s_out = sgn * sv;
    *c_out = sgn * cv;
}

static inline void p2p_3d_real_range_pg3(
    int32_t is_yukawa, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty, const double *tz,
    const double *sx, const double *sy, const double *sz,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;

    if (!is_yukawa && has_chg && !has_dip && pg == 3) {
        for (int32_t d = 0; d < nd; ++d) {
            const double *qd = q + (int64_t)d * ns_l;
            double *pd = pot + (int64_t)d * nt_l;
            double *gxd = grad + (int64_t)d * 3 * nt_l;
            double *gyd = gxd + nt_l;
            double *gzd = gxd + 2 * nt_l;
            double *hxxd = hess + (int64_t)d * 6 * nt_l;
            double *hxyd = hxxd + nt_l;
            double *hxzd = hxxd + 2 * nt_l;
            double *hyyd = hxxd + 3 * nt_l;
            double *hyzd = hxxd + 4 * nt_l;
            double *hzzd = hxxd + 5 * nt_l;
            for (int32_t i = t0; i < t1; ++i) {
                double txi = tx[i], tyi = ty[i], tzi = tz[i];
                double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                #pragma omp simd reduction(+:up,gx,gy,gz,hxx,hxy,hxz,hyy,hyz,hzz)
                for (int32_t j = s0; j < s1; ++j) {
                    double dx = txi - sx[j], dy = tyi - sy[j], dz = tzi - sz[j];
                    double r2 = dx * dx + dy * dy + dz * dz;
                    double mask = (r2 > 0.0) ? 1.0 : 0.0;
                    double safe_r2 = (r2 > 0.0) ? r2 : 1.0;
                    double inv_r = mask / sqrt(safe_r2);
                    double inv_r2 = inv_r * inv_r;
                    double qj = qd[j];
                    double qa0 = qj * inv_r;
                    double qa1 = -qa0 * inv_r2;
                    double qa2 = -3.0 * qa1 * inv_r2;
                    up += qa0;
                    gx += qa1 * dx;
                    gy += qa1 * dy;
                    gz += qa1 * dz;
                    hxx += qa1 + qa2 * dx * dx;
                    hxy += qa2 * dx * dy;
                    hxz += qa2 * dx * dz;
                    hyy += qa1 + qa2 * dy * dy;
                    hyz += qa2 * dy * dz;
                    hzz += qa1 + qa2 * dz * dz;
                }
                pd[i] += scale * up;
                gxd[i] += scale * gx;
                gyd[i] += scale * gy;
                gzd[i] += scale * gz;
                hxxd[i] += scale * hxx;
                hxyd[i] += scale * hxy;
                hxzd[i] += scale * hxz;
                hyyd[i] += scale * hyy;
                hyzd[i] += scale * hyz;
                hzzd[i] += scale * hzz;
            }
        }
        return;
    }

    for (int32_t d = 0; d < nd; ++d) {
        const double *qd = has_chg ? (q + (int64_t)d * ns_l) : NULL;
        const double *dpx = has_dip ? (dip + (int64_t)d * 3 * ns_l) : NULL;
        const double *dpy = has_dip ? (dpx + ns_l) : NULL;
        const double *dpz = has_dip ? (dpx + 2 * ns_l) : NULL;
        double *pd = pot + (int64_t)d * nt_l;
        double *gxd = (pg >= 2) ? (grad + (int64_t)d * 3 * nt_l) : NULL;
        double *gyd = (pg >= 2) ? (gxd + nt_l) : NULL;
        double *gzd = (pg >= 2) ? (gxd + 2 * nt_l) : NULL;
        double *hxxd = (pg == 3) ? (hess + (int64_t)d * 6 * nt_l) : NULL;
        double *hxyd = (pg == 3) ? (hxxd + nt_l) : NULL;
        double *hxzd = (pg == 3) ? (hxxd + 2 * nt_l) : NULL;
        double *hyyd = (pg == 3) ? (hxxd + 3 * nt_l) : NULL;
        double *hyzd = (pg == 3) ? (hxxd + 4 * nt_l) : NULL;
        double *hzzd = (pg == 3) ? (hxxd + 5 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i], tzi = tz[i];
            double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
            double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;

            #pragma omp simd reduction(+:up,gx,gy,gz,hxx,hxy,hxz,hyy,hyz,hzz)
            for (int32_t j = s0; j < s1; ++j) {
                double dx = txi - sx[j], dy = tyi - sy[j], dz = tzi - sz[j];
                double r2 = dx * dx + dy * dy + dz * dz;
                double mask = (r2 > 0.0) ? 1.0 : 0.0;
                double safe_r2 = (r2 > 0.0) ? r2 : 1.0;
                double r = sqrt(safe_r2);
                double inv_r = mask / r;
                double inv_r2 = inv_r * inv_r;
                double inv_r3 = inv_r2 * inv_r;
                double inv_r5 = inv_r3 * inv_r2;
                double inv_r7 = inv_r5 * inv_r2;
                double a0, a1, a2, a3;
                if (!is_yukawa) {
                    a0 = inv_r;
                    a1 = -inv_r3;
                    a2 = 3.0 * inv_r5;
                    a3 = -15.0 * inv_r7;
                } else {
                    double kr = kappa * r;
                    double em = exp(-kr);
                    double kr2 = kr * kr;
                    a0 = em * inv_r;
                    a1 = -(1.0 + kr) * em * inv_r3;
                    a2 = (3.0 + 3.0 * kr + kr2) * em * inv_r5;
                    a3 = -(15.0 + 15.0 * kr + 6.0 * kr2 + kr2 * kr) * em * inv_r7;
                }
                if (has_chg) {
                    double qj = qd[j];
                    up += qj * a0;
                    if (pg >= 2) {
                        gx += qj * a1 * dx;
                        gy += qj * a1 * dy;
                        gz += qj * a1 * dz;
                    }
                    if (pg == 3) {
                        double qa2 = qj * a2;
                        hxx += qj * a1 + qa2 * dx * dx;
                        hxy += qa2 * dx * dy;
                        hxz += qa2 * dx * dz;
                        hyy += qj * a1 + qa2 * dy * dy;
                        hyz += qa2 * dy * dz;
                        hzz += qj * a1 + qa2 * dz * dz;
                    }
                }
                if (has_dip) {
                    double px = dpx[j], py = dpy[j], pz = dpz[j];
                    double al = px * dx + py * dy + pz * dz;
                    up -= a1 * al;
                    if (pg >= 2) {
                        double a2al = a2 * al;
                        gx -= a1 * px + a2al * dx;
                        gy -= a1 * py + a2al * dy;
                        gz -= a1 * pz + a2al * dz;
                    }
                    if (pg == 3) {
                        double a3al = a3 * al;
                        hxx -= a2 * (al + 2.0 * px * dx) + a3al * dx * dx;
                        hxy -= a2 * (px * dy + py * dx) + a3al * dx * dy;
                        hxz -= a2 * (px * dz + pz * dx) + a3al * dx * dz;
                        hyy -= a2 * (al + 2.0 * py * dy) + a3al * dy * dy;
                        hyz -= a2 * (py * dz + pz * dy) + a3al * dy * dz;
                        hzz -= a2 * (al + 2.0 * pz * dz) + a3al * dz * dz;
                    }
                }
            }
            pd[i] += scale * up;
            if (pg >= 2) {
                gxd[i] += scale * gx;
                gyd[i] += scale * gy;
                gzd[i] += scale * gz;
            }
            if (pg == 3) {
                hxxd[i] += scale * hxx;
                hxyd[i] += scale * hxy;
                hxzd[i] += scale * hxz;
                hyyd[i] += scale * hyy;
                hyzd[i] += scale * hyz;
                hzzd[i] += scale * hzz;
            }
        }
    }
}

void classical_list1_p2p_3d_real(
    int32_t is_yukawa, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki = l1_offs[b]; ki < l1_offs[b + 1]; ++ki) {
            int32_t sb = l1_boxes[ki];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_3d_real_range_pg3(
                is_yukawa, nd, has_chg, has_dip, pg, kappa, scale,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, tz, sx, sy, sz,
                q, dip, pot, grad, hess
            );
        }
    }
}

void classical_direct_3d_real(
    int32_t is_yukawa, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale, int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block;
        int32_t t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_3d_real_range_pg3(
            is_yukawa, nd, has_chg, has_dip, pg, kappa, scale,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, tz, sx, sy, sz,
            q, dip, pot, grad, hess
        );
    }
}

static inline void p2p_3d_helm_range_pg3(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty, const double *tz,
    const double *sx, const double *sy, const double *sz,
    const double *qr, const double *qi,
    const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;

    for (int32_t d = 0; d < nd; ++d) {
        const double *qrd = has_chg ? (qr + (int64_t)d * ns_l) : NULL;
        const double *qid = has_chg ? (qi + (int64_t)d * ns_l) : NULL;
        const double *dxrd = has_dip ? (dr + (int64_t)d * 3 * ns_l) : NULL;
        const double *dyrd = has_dip ? (dxrd + ns_l) : NULL;
        const double *dzrd = has_dip ? (dxrd + 2 * ns_l) : NULL;
        const double *dxid = has_dip ? (di + (int64_t)d * 3 * ns_l) : NULL;
        const double *dyid = has_dip ? (dxid + ns_l) : NULL;
        const double *dzid = has_dip ? (dxid + 2 * ns_l) : NULL;
        double *prd = pr + (int64_t)d * nt_l;
        double *pid = pi + (int64_t)d * nt_l;
        double *gxrd = (pg >= 2) ? (gr + (int64_t)d * 3 * nt_l) : NULL;
        double *gyrd = (pg >= 2) ? (gxrd + nt_l) : NULL;
        double *gzrd = (pg >= 2) ? (gxrd + 2 * nt_l) : NULL;
        double *gxid = (pg >= 2) ? (gi + (int64_t)d * 3 * nt_l) : NULL;
        double *gyid = (pg >= 2) ? (gxid + nt_l) : NULL;
        double *gzid = (pg >= 2) ? (gxid + 2 * nt_l) : NULL;
        double *hxxr = (pg == 3) ? (hr + (int64_t)d * 6 * nt_l) : NULL;
        double *hxyr = (pg == 3) ? (hxxr + nt_l) : NULL;
        double *hxzr = (pg == 3) ? (hxxr + 2 * nt_l) : NULL;
        double *hyyr = (pg == 3) ? (hxxr + 3 * nt_l) : NULL;
        double *hyzr = (pg == 3) ? (hxxr + 4 * nt_l) : NULL;
        double *hzzr = (pg == 3) ? (hxxr + 5 * nt_l) : NULL;
        double *hxxi = (pg == 3) ? (hi + (int64_t)d * 6 * nt_l) : NULL;
        double *hxyi = (pg == 3) ? (hxxi + nt_l) : NULL;
        double *hxzi = (pg == 3) ? (hxxi + 2 * nt_l) : NULL;
        double *hyyi = (pg == 3) ? (hxxi + 3 * nt_l) : NULL;
        double *hyzi = (pg == 3) ? (hxxi + 4 * nt_l) : NULL;
        double *hzzi = (pg == 3) ? (hxxi + 5 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i], tzi = tz[i];
            double upr = 0.0, upi = 0.0;
            double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
            double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, xzr = 0.0, xzi = 0.0;
            double yyr = 0.0, yyi = 0.0, yzr = 0.0, yzi = 0.0, zzr = 0.0, zzi = 0.0;

            for (int32_t j = s0; j < s1; ++j) {
                double dx = txi - sx[j], dy = tyi - sy[j], dz = tzi - sz[j];
                double r2 = dx * dx + dy * dy + dz * dz;
                if (r2 == 0.0) continue;
                double r = sqrt(r2);
                double inv_r = 1.0 / r, inv_r2 = inv_r * inv_r;
                double inv_r3 = inv_r2 * inv_r;
                double inv_r5 = inv_r3 * inv_r2;
                double inv_r7 = inv_r5 * inv_r2;
                /* w = -i*k*r = ki*r - i*(kr*r) */
                double wr = ki * r, wi = -kr * r;
                double em = exp(-wr);
                double ezr = em * cos(kr * r), ezi = em * sin(kr * r);
                double a0r = ezr * inv_r, a0i = ezi * inv_r;
                /* 1 + w */
                double p1r = 1.0 + wr, p1i = wi;
                double a1r = -(p1r * ezr - p1i * ezi) * inv_r3;
                double a1i = -(p1r * ezi + p1i * ezr) * inv_r3;
                double w2r = wr * wr - wi * wi, w2i = 2.0 * wr * wi;
                double p2r = 3.0 + 3.0 * wr + w2r, p2i = 3.0 * wi + w2i;
                double a2r = (p2r * ezr - p2i * ezi) * inv_r5;
                double a2i = (p2r * ezi + p2i * ezr) * inv_r5;
                double w3r = w2r * wr - w2i * wi, w3i = w2r * wi + w2i * wr;
                double p3r = 15.0 + 15.0 * wr + 6.0 * w2r + w3r;
                double p3i = 15.0 * wi + 6.0 * w2i + w3i;
                double a3r = -(p3r * ezr - p3i * ezi) * inv_r7;
                double a3i = -(p3r * ezi + p3i * ezr) * inv_r7;

                if (has_chg) {
                    double qjr = qrd[j], qji = qid[j];
                    upr += qjr * a0r - qji * a0i;
                    upi += qjr * a0i + qji * a0r;
                    if (pg >= 2) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        gxr += qa1r * dx; gxi += qa1i * dx;
                        gyr += qa1r * dy; gyi += qa1i * dy;
                        gzr += qa1r * dz; gzi += qa1i * dz;
                    }
                    if (pg == 3) {
                        double qa1r = qjr * a1r - qji * a1i;
                        double qa1i = qjr * a1i + qji * a1r;
                        double qa2r = qjr * a2r - qji * a2i;
                        double qa2i = qjr * a2i + qji * a2r;
                        xxr += qa1r + qa2r * dx * dx; xxi += qa1i + qa2i * dx * dx;
                        xyr += qa2r * dx * dy;        xyi += qa2i * dx * dy;
                        xzr += qa2r * dx * dz;        xzi += qa2i * dx * dz;
                        yyr += qa1r + qa2r * dy * dy; yyi += qa1i + qa2i * dy * dy;
                        yzr += qa2r * dy * dz;        yzi += qa2i * dy * dz;
                        zzr += qa1r + qa2r * dz * dz; zzi += qa1i + qa2i * dz * dz;
                    }
                }
                if (has_dip) {
                    double pxr = dxrd[j], pxi = dxid[j];
                    double pyr = dyrd[j], pyi = dyid[j];
                    double pzr = dzrd[j], pzi = dzid[j];
                    double alr = pxr * dx + pyr * dy + pzr * dz;
                    double ali = pxi * dx + pyi * dy + pzi * dz;
                    upr -= a1r * alr - a1i * ali;
                    upi -= a1r * ali + a1i * alr;
                    if (pg >= 2) {
                        double a2alr = a2r * alr - a2i * ali;
                        double a2ali = a2r * ali + a2i * alr;
                        gxr -= (a1r * pxr - a1i * pxi) + a2alr * dx;
                        gxi -= (a1r * pxi + a1i * pxr) + a2ali * dx;
                        gyr -= (a1r * pyr - a1i * pyi) + a2alr * dy;
                        gyi -= (a1r * pyi + a1i * pyr) + a2ali * dy;
                        gzr -= (a1r * pzr - a1i * pzi) + a2alr * dz;
                        gzi -= (a1r * pzi + a1i * pzr) + a2ali * dz;
                    }
                    if (pg == 3) {
                        double a3alr = a3r * alr - a3i * ali;
                        double a3ali = a3r * ali + a3i * alr;
                        double txxr = alr + 2.0 * pxr * dx, txxi = ali + 2.0 * pxi * dx;
                        double txyr = pxr * dy + pyr * dx,  txyi = pxi * dy + pyi * dx;
                        double txzr = pxr * dz + pzr * dx,  txzi = pxi * dz + pzi * dx;
                        double tyyr = alr + 2.0 * pyr * dy, tyyi = ali + 2.0 * pyi * dy;
                        double tyzr = pyr * dz + pzr * dy,  tyzi = pyi * dz + pzi * dy;
                        double tzzr = alr + 2.0 * pzr * dz, tzzi = ali + 2.0 * pzi * dz;
                        xxr -= (a2r * txxr - a2i * txxi) + a3alr * dx * dx;
                        xxi -= (a2r * txxi + a2i * txxr) + a3ali * dx * dx;
                        xyr -= (a2r * txyr - a2i * txyi) + a3alr * dx * dy;
                        xyi -= (a2r * txyi + a2i * txyr) + a3ali * dx * dy;
                        xzr -= (a2r * txzr - a2i * txzi) + a3alr * dx * dz;
                        xzi -= (a2r * txzi + a2i * txzr) + a3ali * dx * dz;
                        yyr -= (a2r * tyyr - a2i * tyyi) + a3alr * dy * dy;
                        yyi -= (a2r * tyyi + a2i * tyyr) + a3ali * dy * dy;
                        yzr -= (a2r * tyzr - a2i * tyzi) + a3alr * dy * dz;
                        yzi -= (a2r * tyzi + a2i * tyzr) + a3ali * dy * dz;
                        zzr -= (a2r * tzzr - a2i * tzzi) + a3alr * dz * dz;
                        zzi -= (a2r * tzzi + a2i * tzzr) + a3ali * dz * dz;
                    }
                }
            }
            prd[i] += sc * upr; pid[i] += sc * upi;
            if (pg >= 2) {
                gxrd[i] += sc * gxr; gxid[i] += sc * gxi;
                gyrd[i] += sc * gyr; gyid[i] += sc * gyi;
                gzrd[i] += sc * gzr; gzid[i] += sc * gzi;
            }
            if (pg == 3) {
                hxxr[i] += sc * xxr; hxxi[i] += sc * xxi;
                hxyr[i] += sc * xyr; hxyi[i] += sc * xyi;
                hxzr[i] += sc * xzr; hxzi[i] += sc * xzi;
                hyyr[i] += sc * yyr; hyyi[i] += sc * yyi;
                hyzr[i] += sc * yzr; hyzi[i] += sc * yzi;
                hzzr[i] += sc * zzr; hzzi[i] += sc * zzi;
            }
        }
    }
}

void classical_list1_p2p_3d_helm(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *qr, const double *qi, const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki_i = l1_offs[b]; ki_i < l1_offs[b + 1]; ++ki_i) {
            int32_t sb = l1_boxes[ki_i];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_3d_helm_range_pg3(
                nd, has_chg, has_dip, pg, kr, ki, sc,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, tz, sx, sy, sz,
                qr, qi, dr, di, pr, pi, gr, gi, hr, hi
            );
        }
    }
}

void classical_direct_3d_helm(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double sc, int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *qr, const double *qi, const double *dr, const double *di,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block;
        int32_t t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_3d_helm_range_pg3(
            nd, has_chg, has_dip, pg, kr, ki, sc,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, tz, sx, sy, sz,
            qr, qi, dr, di, pr, pi, gr, gi, hr, hi
        );
    }
}

/* -------------------------------------------------------------------------
 * 3D Real (Laplace & Yukawa) pg = 1, 2, 3 List-3 M2P, List-4 P2L, L2P
 * (P2M, M2M, M2L, L2L are shared directly with adaptive_native_fmm!)
 * ------------------------------------------------------------------------- */

void classical_fmm3d_list3_m2p_real(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale, double root_extent,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt, int32_t list3_p2p_thresh,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *q, const double *dip, const double *mp,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pot, double *grad, double *hess
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;
    const int32_t is_yukawa = (kappa > 0.0) ? 1 : 0;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;

        double H[1600], dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double gn[48];
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l3_boxes[ki];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= list3_p2p_thresh) {
                p2p_3d_real_range_pg3(
                    is_yukawa, nd, has_chg, has_dip, pg, kappa, scale,
                    t0_b, t1_b, s0, s1, n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, q, dip, pot, grad, hess
                );
                continue;
            }
            double hs = root_extent / (double)(1LL << level[s]);
            double inv_hs = 1.0 / hs;
            double scx = centers[3 * s], scy = centers[3 * s + 1], scz = centers[3 * s + 2];
            double fac_pot = scale * inv_hs;
            double fac_grad = fac_pot * inv_hs;
            double fac_hess = fac_grad * inv_hs;

            for (int32_t i = t0_b; i < t1_b; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy, dz = tz[i] - scz;
                double xh = dx * inv_hs, yh = dy * inv_hs, zh = dz * inv_hs;
                double r = sqrt(xh * xh + yh * yh + zh * zh);
                double inv_r = 1.0 / r;
                double ux = xh * inv_r, uy = yh * inv_r, uz = zh * inv_r;
                eval_laplace_sh_3d(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, H);
                if (pg >= 2) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                if (pg == 3) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, dHx, dHxx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHx, dHxy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHx, dHxz);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHy, dHyy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHy, dHyz);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHz, dHzz);
                }
                if (is_yukawa) {
                    eval_reduced_bessel_k_3d(p + (pg - 1), kappa * sqrt(dx * dx + dy * dy + dz * dz), gn);
                }
                for (int32_t d = 0; d < nd; ++d) {
                    const double *sm = mp + (int64_t)s * box_stride + (int64_t)d * n_sh;
                    double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                    double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double g_n = is_yukawa ? gn[n] : 1.0;
                        double g_np1 = (pg >= 2) ? (is_yukawa ? gn[n + 1] : 1.0) : 0.0;
                        double g_np2 = (pg == 3) ? (is_yukawa ? gn[n + 2] : 1.0) : 0.0;
                        double rp_g = rp * inv_r;
                        double rp_h = rp_g * inv_r;
                        double c1 = -(double)(2 * n + 1) * g_np1;
                        double c2 = (double)((2 * n + 1) * (2 * n + 3)) * g_np2;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        double sh = 0.0, sdx = 0.0, sdy = 0.0, sdz = 0.0;
                        double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double mv = sm[mu];
                            sh += mv * H[mu];
                            if (pg >= 2) {
                                sdx += mv * dHx[mu]; sdy += mv * dHy[mu]; sdz += mv * dHz[mu];
                            }
                            if (pg == 3) {
                                sxx += mv * dHxx[mu]; sxy += mv * dHxy[mu]; sxz += mv * dHxz[mu];
                                syy += mv * dHyy[mu]; syz += mv * dHyz[mu]; szz += mv * dHzz[mu];
                            }
                        }
                        up += (g_n * rp) * sh;
                        if (pg >= 2) {
                            gx += rp_g * (g_n * sdx + c1 * sh * ux);
                            gy += rp_g * (g_n * sdy + c1 * sh * uy);
                            gz += rp_g * (g_n * sdz + c1 * sh * uz);
                        }
                        if (pg == 3) {
                            hxx += rp_h * (g_n * sxx + c1 * (2.0 * ux * sdx + sh) + c2 * ux * ux * sh);
                            hxy += rp_h * (g_n * sxy + c1 * (ux * sdy + uy * sdx) + c2 * ux * uy * sh);
                            hxz += rp_h * (g_n * sxz + c1 * (ux * sdz + uz * sdx) + c2 * ux * uz * sh);
                            hyy += rp_h * (g_n * syy + c1 * (2.0 * uy * sdy + sh) + c2 * uy * uy * sh);
                            hyz += rp_h * (g_n * syz + c1 * (uy * sdz + uz * sdy) + c2 * uy * uz * sh);
                            hzz += rp_h * (g_n * szz + c1 * (2.0 * uz * sdz + sh) + c2 * uz * uz * sh);
                        }
                        rp = rp_g;
                    }
                    pot[(int64_t)d * nt_l + i] += fac_pot * up;
                    if (pg >= 2) {
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += fac_grad * gx;
                        gp[nt_l + i] += fac_grad * gy;
                        gp[2 * nt_l + i] += fac_grad * gz;
                    }
                    if (pg == 3) {
                        double *hp = hess + (int64_t)d * 6 * nt_l;
                        hp[i] += fac_hess * hxx;
                        hp[nt_l + i] += fac_hess * hxy;
                        hp[2 * nt_l + i] += fac_hess * hxz;
                        hp[3 * nt_l + i] += fac_hess * hyy;
                        hp[4 * nt_l + i] += fac_hess * hyz;
                        hp[5 * nt_l + i] += fac_hess * hzz;
                    }
                }
            }
        }
    }
}

void classical_fmm3d_list4_p2l_real(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kappa, double scale, double root_extent,
    int32_t n_boxes, int32_t n_src, int32_t n_tgt, int32_t list4_p2p_thresh,
    const int32_t *level, const uint8_t *is_leaf, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *q, const double *dip,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *loc, double *pot, double *grad, double *hess
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t ns_l = (int64_t)n_src;
    const int32_t is_yukawa = (kappa > 0.0) ? 1 : 0;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (is_leaf[b] && (t1_b - t0_b) <= list4_p2p_thresh) {
            for (int32_t ki = ls; ki < le; ++ki) {
                int32_t s = l4_boxes[ki];
                p2p_3d_real_range_pg3(
                    is_yukawa, nd, has_chg, has_dip, pg, kappa, scale,
                    t0_b, t1_b, src_start[s], src_end[s], n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, q, dip, pot, grad, hess
                );
            }
            continue;
        }
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_hb = 1.0 / hb;
        double bx = centers[3 * b], by = centers[3 * b + 1], bz = centers[3 * b + 2];

        double H[1600], dHx[1600], dHy[1600], dHz[1600], gn[48];
        for (int32_t ki = ls; ki < le; ++ki) {
            int32_t s = l4_boxes[ki];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double dx = sx[j] - bx, dy = sy[j] - by, dz = sz[j] - bz;
                double xh = dx * inv_hb, yh = dy * inv_hb, zh = dz * inv_hb;
                double r = sqrt(xh * xh + yh * yh + zh * zh);
                double inv_r = 1.0 / r;
                double ux = xh * inv_r, uy = yh * inv_r, uz = zh * inv_r;
                eval_laplace_sh_3d(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, H);
                if (has_dip) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                if (is_yukawa) {
                    eval_reduced_bessel_k_3d(p + (has_dip ? 1 : 0), kappa * sqrt(dx * dx + dy * dy + dz * dz), gn);
                }
                for (int32_t d = 0; d < nd; ++d) {
                    double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    double qj = has_chg ? (q[(int64_t)d * ns_l + j] * inv_hb) : 0.0;
                    double dpx = 0.0, dpy = 0.0, dpz = 0.0;
                    if (has_dip) {
                        const double *dp = dip + (int64_t)d * 3 * ns_l;
                        double ih2 = inv_hb * inv_hb;
                        dpx = dp[j] * ih2; dpy = dp[ns_l + j] * ih2; dpz = dp[2 * ns_l + j] * ih2;
                    }
                    double ddotu = dpx * ux + dpy * uy + dpz * uz;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double g_n = is_yukawa ? gn[n] : 1.0;
                        double w_q = qj * g_n * rp;
                        double rp_g = rp * inv_r;
                        double g_np1 = has_dip ? (is_yukawa ? gn[n + 1] : 1.0) : 0.0;
                        double w_dh = g_n * rp_g;
                        double w_dr = -(double)(2 * n + 1) * g_np1 * rp_g * ddotu;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double acc = 0.0;
                            if (has_chg) acc += w_q * H[mu];
                            if (has_dip) {
                                acc += w_dh * (dpx * dHx[mu] + dpy * dHy[mu] + dpz * dHz[mu])
                                     + w_dr * H[mu];
                            }
                            tl[mu] += acc;
                        }
                        rp = rp_g;
                    }
                }
            }
        }
    }
}

void classical_fmm3d_l2p_real(
    int32_t p, int32_t nd, int32_t pg,
    double kappa, double scale, double root_extent,
    int32_t n_leaves, int32_t n_tgt,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *tx, const double *ty, const double *tz,
    const double *loc,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pot, double *grad, double *hess
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;
    const int32_t is_yukawa = (kappa > 0.0) ? 1 : 0;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_h = 1.0 / hb;
        double gamma = kappa * hb, gamma2 = gamma * gamma, gamma4 = gamma2 * gamma2;
        double cx = centers[3 * b], cy = centers[3 * b + 1], cz = centers[3 * b + 2];
        double sc_g = scale * inv_h;
        double sc_h = sc_g * inv_h;

        double H[1600];
        if (!is_yukawa && pg >= 2) {
            /* Pre-differentiate loc ONCE per box -> O(n_sh) dot products per target! */
            int32_t n_deriv = (pg == 3) ? 9 : 3;
            double *ld = (double *)malloc((size_t)(n_deriv * nd * n_sh) * sizeof(double));
            for (int32_t d = 0; d < nd; ++d) {
                const double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double *base = ld + (int64_t)(n_deriv * d) * n_sh;
                double *lx = base;
                double *ly = base + n_sh;
                double *lz = base + 2 * n_sh;
                apply_diff_csr_t(n_sh, dx_o, dx_c, dx_v, tl, lx);
                apply_diff_csr_t(n_sh, dy_o, dy_c, dy_v, tl, ly);
                apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, tl, lz);
                if (pg == 3) {
                    apply_diff_csr_t(n_sh, dx_o, dx_c, dx_v, lx, base + 3 * n_sh);
                    apply_diff_csr_t(n_sh, dy_o, dy_c, dy_v, lx, base + 4 * n_sh);
                    apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, lx, base + 5 * n_sh);
                    apply_diff_csr_t(n_sh, dy_o, dy_c, dy_v, ly, base + 6 * n_sh);
                    apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, ly, base + 7 * n_sh);
                    apply_diff_csr_t(n_sh, dz_o, dz_c, dz_v, lz, base + 8 * n_sh);
                }
            }
            for (int32_t i = t0_b; i < t1_b; ++i) {
                double xh = (tx[i] - cx) * inv_h;
                double yh = (ty[i] - cy) * inv_h;
                double zh = (tz[i] - cz) * inv_h;
                eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
                for (int32_t d = 0; d < nd; ++d) {
                    const double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    const double *base = ld + (int64_t)(n_deriv * d) * n_sh;
                    const double *lx = base, *ly = base + n_sh, *lz = base + 2 * n_sh;
                    if (pg == 2) {
                        double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                        #pragma omp simd reduction(+:up,gx,gy,gz)
                        for (int32_t mu = 0; mu < n_sh; ++mu) {
                            double hv = H[mu];
                            up += tl[mu] * hv; gx += lx[mu] * hv;
                            gy += ly[mu] * hv; gz += lz[mu] * hv;
                        }
                        pot[(int64_t)d * nt_l + i] += scale * up;
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += sc_g * gx; gp[nt_l + i] += sc_g * gy; gp[2 * nt_l + i] += sc_g * gz;
                    } else {
                        const double *lxx = base + 3 * n_sh, *lxy = base + 4 * n_sh;
                        const double *lxz = base + 5 * n_sh, *lyy = base + 6 * n_sh;
                        const double *lyz = base + 7 * n_sh, *lzz = base + 8 * n_sh;
                        double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                        double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                        #pragma omp simd reduction(+:up,gx,gy,gz,hxx,hxy,hxz,hyy,hyz,hzz)
                        for (int32_t mu = 0; mu < n_sh; ++mu) {
                            double hv = H[mu];
                            up += tl[mu] * hv;
                            gx += lx[mu] * hv; gy += ly[mu] * hv; gz += lz[mu] * hv;
                            hxx += lxx[mu] * hv; hxy += lxy[mu] * hv; hxz += lxz[mu] * hv;
                            hyy += lyy[mu] * hv; hyz += lyz[mu] * hv; hzz += lzz[mu] * hv;
                        }
                        pot[(int64_t)d * nt_l + i] += scale * up;
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += sc_g * gx; gp[nt_l + i] += sc_g * gy; gp[2 * nt_l + i] += sc_g * gz;
                        double *hp = hess + (int64_t)d * 6 * nt_l;
                        hp[i] += sc_h * hxx; hp[nt_l + i] += sc_h * hxy;
                        hp[2 * nt_l + i] += sc_h * hxz; hp[3 * nt_l + i] += sc_h * hyy;
                        hp[4 * nt_l + i] += sc_h * hyz; hp[5 * nt_l + i] += sc_h * hzz;
                    }
                }
            }
            free(ld);
            continue;
        }

        double dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double fn[48];
        for (int32_t i = t0_b; i < t1_b; ++i) {
            double dx = tx[i] - cx, dy = ty[i] - cy, dz = tz[i] - cz;
            double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
            eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
            if (is_yukawa) {
                eval_reduced_bessel_i_3d(p + (pg - 1), kappa * sqrt(dx * dx + dy * dy + dz * dz), fn);
                if (pg >= 2) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                if (pg == 3) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, dHx, dHxx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHx, dHxy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHx, dHxz);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHy, dHyy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHy, dHyz);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHz, dHzz);
                }
            }
            for (int32_t d = 0; d < nd; ++d) {
                const double *tl = loc + (int64_t)b * box_stride + (int64_t)d * n_sh;
                if (!is_yukawa) {
                    double up = 0.0;
                    #pragma omp simd reduction(+:up)
                    for (int32_t mu = 0; mu < n_sh; ++mu) up += tl[mu] * H[mu];
                    pot[(int64_t)d * nt_l + i] += scale * up;
                } else {
                    double up = 0.0, gx = 0.0, gy = 0.0, gz = 0.0;
                    double hxx = 0.0, hxy = 0.0, hxz = 0.0, hyy = 0.0, hyz = 0.0, hzz = 0.0;
                    for (int32_t n = 0; n <= p; ++n) {
                        double fn_n = fn[n];
                        double c1 = (pg >= 2) ? (gamma2 / (double)(2 * n + 3)) * fn[n + 1] : 0.0;
                        double c2 = (pg == 3) ? (gamma4 / (double)((2 * n + 3) * (2 * n + 5))) * fn[n + 2] : 0.0;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        double sh = 0.0, sdx = 0.0, sdy = 0.0, sdz = 0.0;
                        double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double lv = tl[mu];
                            sh += lv * H[mu];
                            if (pg >= 2) {
                                sdx += lv * dHx[mu]; sdy += lv * dHy[mu]; sdz += lv * dHz[mu];
                            }
                            if (pg == 3) {
                                sxx += lv * dHxx[mu]; sxy += lv * dHxy[mu]; sxz += lv * dHxz[mu];
                                syy += lv * dHyy[mu]; syz += lv * dHyz[mu]; szz += lv * dHzz[mu];
                            }
                        }
                        up += fn_n * sh;
                        if (pg >= 2) {
                            gx += fn_n * sdx + c1 * sh * xh;
                            gy += fn_n * sdy + c1 * sh * yh;
                            gz += fn_n * sdz + c1 * sh * zh;
                        }
                        if (pg == 3) {
                            hxx += fn_n * sxx + c1 * (2.0 * xh * sdx + sh) + c2 * xh * xh * sh;
                            hxy += fn_n * sxy + c1 * (xh * sdy + yh * sdx) + c2 * xh * yh * sh;
                            hxz += fn_n * sxz + c1 * (xh * sdz + zh * sdx) + c2 * xh * zh * sh;
                            hyy += fn_n * syy + c1 * (2.0 * yh * sdy + sh) + c2 * yh * yh * sh;
                            hyz += fn_n * syz + c1 * (yh * sdz + zh * sdy) + c2 * yh * zh * sh;
                            hzz += fn_n * szz + c1 * (2.0 * zh * sdz + sh) + c2 * zh * zh * sh;
                        }
                    }
                    pot[(int64_t)d * nt_l + i] += scale * up;
                    if (pg >= 2) {
                        double *gp = grad + (int64_t)d * 3 * nt_l;
                        gp[i] += sc_g * gx; gp[nt_l + i] += sc_g * gy; gp[2 * nt_l + i] += sc_g * gz;
                    }
                    if (pg == 3) {
                        double *hp = hess + (int64_t)d * 6 * nt_l;
                        hp[i] += sc_h * hxx; hp[nt_l + i] += sc_h * hxy;
                        hp[2 * nt_l + i] += sc_h * hxz; hp[3 * nt_l + i] += sc_h * hyy;
                        hp[4 * nt_l + i] += sc_h * hyz; hp[5 * nt_l + i] += sc_h * hzz;
                    }
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * 3D Complex Helmholtz Far-Field Engine (P2M, M2M, 6-Cone M2L, L3, L4, L2L, L2P)
 * Real & complex k (Im k >= 0), pg = 1, 2, 3, ZERO z-axis singularity!
 * ------------------------------------------------------------------------- */

void classical_fmm3d_helm_p2m(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip,
    double kr, double ki, double root_extent,
    int32_t n_leaves, int32_t n_src,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const double *sx, const double *sy, const double *sz,
    const double *qr, const double *qi, const double *dr, const double *di,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *mp_re, double *mp_im
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t ns_l = (int64_t)n_src;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t s0 = src_start[b], s1 = src_end[b];
        if (s1 <= s0) continue;
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_h = 1.0 / hb;
        double kh_r = kr * hb, kh_i = ki * hb;
        double neg_kh2_r = -(kh_r * kh_r - kh_i * kh_i);
        double neg_kh2_i = -(2.0 * kh_r * kh_i);
        double cx = centers[3 * b], cy = centers[3 * b + 1], cz = centers[3 * b + 2];

        double H[1600], dHx[1600], dHy[1600], dHz[1600], fnr[48], fni[48];
        for (int32_t i = s0; i < s1; ++i) {
            double dx = sx[i] - cx, dy = sy[i] - cy, dz = sz[i] - cz;
            double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
            double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
            eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
            eval_reduced_bessel_j_3d_cplx(p + (has_dip ? 1 : 0), kr * r_phys, ki * r_phys, fnr, fni);
            if (has_dip) {
                apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
            }
            for (int32_t d = 0; d < nd; ++d) {
                double *mr = mp_re + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double *mi = mp_im + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double qjr = has_chg ? qr[(int64_t)d * ns_l + i] : 0.0;
                double qji = has_chg ? qi[(int64_t)d * ns_l + i] : 0.0;
                double dpxr = 0.0, dpxi = 0.0, dpyr = 0.0, dpyi = 0.0, dpzr = 0.0, dpzi = 0.0;
                if (has_dip) {
                    const double *dpr = dr + (int64_t)d * 3 * ns_l;
                    const double *dpi = di + (int64_t)d * 3 * ns_l;
                    dpxr = dpr[i] * inv_h; dpyr = dpr[ns_l + i] * inv_h; dpzr = dpr[2 * ns_l + i] * inv_h;
                    dpxi = dpi[i] * inv_h; dpyi = dpi[ns_l + i] * inv_h; dpzi = dpi[2 * ns_l + i] * inv_h;
                }
                double ddotr = dpxr * xh + dpyr * yh + dpzr * zh;
                double ddoti = dpxi * xh + dpyi * yh + dpzi * zh;
                for (int32_t n = 0; n <= p; ++n) {
                    double fr_n = fnr[n], fi_n = fni[n];
                    double rfr = 0.0, rfi = 0.0;
                    if (has_dip) {
                        double c = 1.0 / (double)(2 * n + 3);
                        double kfnr = c * (neg_kh2_r * fnr[n + 1] - neg_kh2_i * fni[n + 1]);
                        double kfni = c * (neg_kh2_r * fni[n + 1] + neg_kh2_i * fnr[n + 1]);
                        rfr = kfnr * ddotr - kfni * ddoti;
                        rfi = kfnr * ddoti + kfni * ddotr;
                    }
                    double qfr = qjr * fr_n - qji * fi_n + rfr;
                    double qfi = qjr * fi_n + qji * fr_n + rfi;
                    int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                    for (int32_t mu = s_i; mu < e_i; ++mu) {
                        double hv = H[mu];
                        double ar = qfr * hv, ai = qfi * hv;
                        if (has_dip) {
                            double gdr = dpxr * dHx[mu] + dpyr * dHy[mu] + dpzr * dHz[mu];
                            double gdi = dpxi * dHx[mu] + dpyi * dHy[mu] + dpzi * dHz[mu];
                            ar += fr_n * gdr - fi_n * gdi;
                            ai += fr_n * gdi + fi_n * gdr;
                        }
                        mr[mu] += ar;
                        mi[mu] += ai;
                    }
                }
            }
        }
    }
}

void classical_fmm3d_helm_m2m_level(
    int32_t p, int32_t nd, int32_t b0, int32_t b1,
    const int32_t *children, const uint8_t *is_leaf,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *pars, const double *t_re, const double *t_im,
    double *mp_re, double *mp_im
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = b0; b < b1; ++b) {
        if (is_leaf[b] || src_end[b] <= src_start[b]) continue;
        double fr[8 * 1600], fi[8 * 1600];
        for (int32_t d = 0; d < nd; ++d) {
            memset(fr, 0, (size_t)(8 * n_sh) * sizeof(double));
            memset(fi, 0, (size_t)(8 * n_sh) * sizeof(double));
            for (int32_t q = 0; q < 8; ++q) {
                int32_t c = children[8 * b + q];
                if (c < 0 || src_end[c] <= src_start[c]) continue;
                const double *cr = mp_re + (int64_t)c * box_stride + (int64_t)d * n_sh;
                const double *ci = mp_im + (int64_t)c * box_stride + (int64_t)d * n_sh;
                int32_t neg_mask = q ^ 7;
                double *or_q = fr + neg_mask * n_sh, *oi_q = fi + neg_mask * n_sh;
                for (int32_t mu = 0; mu < n_sh; ++mu) {
                    int32_t bits = pars[mu] & neg_mask;
                    int32_t par = (bits & 1) ^ ((bits >> 1) & 1) ^ ((bits >> 2) & 1);
                    double sgn = par ? -1.0 : 1.0;
                    or_q[mu] = sgn * cr[mu];
                    oi_q[mu] = sgn * ci[mu];
                }
            }
            /* Walsh-Hadamard 3-axis butterfly */
            for (int32_t step = 0; step < 3; ++step) {
                int32_t bit = 1 << step;
                for (int32_t q = 0; q < 8; ++q) {
                    if (q & bit) continue;
                    double *ar = fr + q * n_sh, *br = fr + (q | bit) * n_sh;
                    double *ai = fi + q * n_sh, *bi = fi + (q | bit) * n_sh;
                    for (int32_t mu = 0; mu < n_sh; ++mu) {
                        double u = ar[mu], v = br[mu]; ar[mu] = u + v; br[mu] = u - v;
                        u = ai[mu]; v = bi[mu]; ai[mu] = u + v; bi[mu] = u - v;
                    }
                }
            }
            double *pmr = mp_re + (int64_t)b * box_stride + (int64_t)d * n_sh;
            double *pmi = mp_im + (int64_t)b * box_stride + (int64_t)d * n_sh;
            for (int32_t r = 0; r < n_sh; ++r) {
                int32_t r_par = pars[r];
                const double *sr = fr + r_par * n_sh, *si = fi + r_par * n_sh;
                const double *tr = t_re + (int64_t)r * n_sh;
                const double *ti = t_im + (int64_t)r * n_sh;
                double acc_r = 0.0, acc_i = 0.0;
                #pragma omp simd reduction(+:acc_r,acc_i)
                for (int32_t c = 0; c < n_sh; ++c) {
                    acc_r += tr[c] * sr[c] - ti[c] * si[c];
                    acc_i += tr[c] * si[c] + ti[c] * sr[c];
                }
                pmr[r] += acc_r; pmi[r] += acc_i;
            }
        }
    }
}

void classical_fmm3d_helm_l2l_level(
    int32_t p, int32_t nd, int32_t b0, int32_t b1,
    const int32_t *children, const uint8_t *is_leaf,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *pars, const double *t_re, const double *t_im,
    double *loc_re, double *loc_im
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = b0; b < b1; ++b) {
        if (is_leaf[b] || tgt_end[b] <= tgt_start[b]) continue;
        double fr[8 * 1600], fi[8 * 1600];
        for (int32_t d = 0; d < nd; ++d) {
            const double *plr = loc_re + (int64_t)b * box_stride + (int64_t)d * n_sh;
            const double *pli = loc_im + (int64_t)b * box_stride + (int64_t)d * n_sh;
            memset(fr, 0, (size_t)(8 * n_sh) * sizeof(double));
            memset(fi, 0, (size_t)(8 * n_sh) * sizeof(double));
            for (int32_t r = 0; r < n_sh; ++r) {
                double vr = plr[r], vi = pli[r];
                if (vr == 0.0 && vi == 0.0) continue;
                int32_t r_par = pars[r];
                double *dr = fr + r_par * n_sh, *di = fi + r_par * n_sh;
                const double *tr = t_re + (int64_t)r * n_sh;
                const double *ti = t_im + (int64_t)r * n_sh;
                #pragma omp simd
                for (int32_t c = 0; c < n_sh; ++c) {
                    dr[c] += tr[c] * vr - ti[c] * vi;
                    di[c] += tr[c] * vi + ti[c] * vr;
                }
            }
            for (int32_t step = 0; step < 3; ++step) {
                int32_t bit = 1 << step;
                for (int32_t q = 0; q < 8; ++q) {
                    if (q & bit) continue;
                    double *ar = fr + q * n_sh, *br = fr + (q | bit) * n_sh;
                    double *ai = fi + q * n_sh, *bi = fi + (q | bit) * n_sh;
                    for (int32_t mu = 0; mu < n_sh; ++mu) {
                        double u = ar[mu], v = br[mu]; ar[mu] = u + v; br[mu] = u - v;
                        u = ai[mu]; v = bi[mu]; ai[mu] = u + v; bi[mu] = u - v;
                    }
                }
            }
            for (int32_t q = 0; q < 8; ++q) {
                int32_t c = children[8 * b + q];
                if (c < 0 || tgt_end[c] <= tgt_start[c]) continue;
                double *clr = loc_re + (int64_t)c * box_stride + (int64_t)d * n_sh;
                double *cli = loc_im + (int64_t)c * box_stride + (int64_t)d * n_sh;
                int32_t neg_mask = q ^ 7;
                const double *sr = fr + neg_mask * n_sh, *si = fi + neg_mask * n_sh;
                for (int32_t mu = 0; mu < n_sh; ++mu) {
                    int32_t bits = pars[mu] & neg_mask;
                    int32_t par = (bits & 1) ^ ((bits >> 1) & 1) ^ ((bits >> 2) & 1);
                    double sgn = par ? -1.0 : 1.0;
                    clr[mu] += sgn * sr[mu];
                    cli[mu] += sgn * si[mu];
                }
            }
        }
    }
}

static inline void wigner_rotate_sh_cplx(
    int32_t n_sh, int32_t n_bw, const double *w_mat, const int32_t *deg_meta,
    const double *in_r, const double *in_i, double *out_r, double *out_i
) {
    for (int32_t r = 0; r < n_sh; ++r) {
        int32_t s0 = deg_meta[2 * r], w = deg_meta[2 * r + 1];
        const double *wr = w_mat + (int64_t)r * n_bw;
        const double *ir = in_r + s0, *ii = in_i + s0;
        double ar = 0.0, ai = 0.0;
        for (int32_t k = 0; k < w; ++k) {
            double wv = wr[k];
            ar += wv * ir[k];
            ai += wv * ii[k];
        }
        out_r[r] = ar;
        out_i[r] = ai;
    }
}

int32_t classical_fmm3d_helm_m2l_axis_pair(
    int32_t ax, int32_t p, int32_t nd, double inv_h,
    int32_t n_ch, int32_t n_ch_even, int32_t n_ch_odd,
    int32_t n_lam, int32_t k_rad_even, int32_t k_rad_odd, int32_t n_exp,
    int32_t n_act_s, int32_t n_act_t,
    const int32_t *act_s, const int32_t *act_t,
    const int32_t *pos_starts, const int32_t *pos_src_idx, const int32_t *pos_cid,
    const int32_t *neg_starts, const int32_t *neg_src_idx, const int32_t *neg_cid,
    const double *w_fwd, const double *w_bwd, const int32_t *deg_meta,
    const double *rad_even_re, const double *rad_even_im, const int32_t *rad_even_col,
    const double *rad_odd_re, const double *rad_odd_im, const int32_t *rad_odd_col,
    const double *rad_e2l_re, const double *rad_e2l_im,
    const int32_t *sh_to_ch, const double *sh_z_par,
    const int32_t *ring_starts,
    const double *az_even, const double *az_odd,
    const double *az_w_re, const double *az_w_im,
    const double *sp_pos_re, const double *sp_pos_im,
    const double *sp_neg_re, const double *sp_neg_im,
    const double *sn_pos_re, const double *sn_pos_im,
    const double *sn_neg_re, const double *sn_neg_im,
    const double *mp_re, const double *mp_im,
    double *loc_re, double *loc_im
) {
    /* Each active source box has 2 cones (+z, -z), each with 2 half-circle
     * arrays (alpha and alpha+pi) of length n_exp -> stride = 2*n_exp per cone. */
    const int32_t n_sh = (p + 1) * (p + 1);
    const int32_t n_bw = 2 * p + 1;
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t exp_stride = (int64_t)(2 * n_exp);

    /* Stream one density at a time to keep working set 7x smaller and L3-hot! */
    double *ep_re = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    double *ep_im = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    double *en_re = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    double *en_im = (double *)malloc((size_t)n_act_s * (size_t)exp_stride * sizeof(double));
    if (!ep_re || !ep_im || !en_re || !en_im) {
        free(ep_re); free(ep_im); free(en_re); free(en_im);
        return -1;
    }

    for (int32_t d = 0; d < nd; ++d) {
        /* Phase 1: M2E on active source boxes (per-thread scratch!) */
        #pragma omp parallel
        {
            double rot_r[1600], rot_i[1600];
            double *up_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *up_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *dn_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *dn_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            #pragma omp for schedule(dynamic, 4)
            for (int32_t si = 0; si < n_act_s; ++si) {
                int32_t sb = act_s[si];
                const double *src_r = mp_re + (int64_t)sb * box_stride + (int64_t)d * n_sh;
                const double *src_i = mp_im + (int64_t)sb * box_stride + (int64_t)d * n_sh;
                if (ax != 0) {
                    wigner_rotate_sh_cplx(n_sh, n_bw, w_fwd, deg_meta, src_r, src_i, rot_r, rot_i);
                    src_r = rot_r; src_i = rot_i;
                }
                for (int32_t ch = 0; ch < n_ch; ++ch) {
                    const int32_t *ce = rad_even_col + (int64_t)ch * k_rad_even;
                    const int32_t *co = rad_odd_col + (int64_t)ch * k_rad_odd;
                    for (int32_t j = 0; j < n_lam; ++j) {
                        const double *rer = rad_even_re + ((int64_t)ch * n_lam + j) * k_rad_even;
                        const double *rei = rad_even_im + ((int64_t)ch * n_lam + j) * k_rad_even;
                        const double *ror = rad_odd_re + ((int64_t)ch * n_lam + j) * k_rad_odd;
                        const double *roi = rad_odd_im + ((int64_t)ch * n_lam + j) * k_rad_odd;
                        double ev_r = 0.0, ev_i = 0.0, od_r = 0.0, od_i = 0.0;
                        for (int32_t k = 0; k < k_rad_even; ++k) {
                            int32_t col = ce[k];
                            ev_r += rer[k] * src_r[col] - rei[k] * src_i[col];
                            ev_i += rer[k] * src_i[col] + rei[k] * src_r[col];
                        }
                        for (int32_t k = 0; k < k_rad_odd; ++k) {
                            int32_t col = co[k];
                            od_r += ror[k] * src_r[col] - roi[k] * src_i[col];
                            od_i += ror[k] * src_i[col] + roi[k] * src_r[col];
                        }
                        int32_t idx = ch * n_lam + j;
                        up_r[idx] = ev_r + od_r; up_i[idx] = ev_i + od_i;
                        dn_r[idx] = ev_r - od_r; dn_i[idx] = ev_i - od_i;
                    }
                }
                double *opr = ep_re + (int64_t)si * exp_stride;
                double *opi = ep_im + (int64_t)si * exp_stride;
                double *onr = en_re + (int64_t)si * exp_stride;
                double *oni = en_im + (int64_t)si * exp_stride;
                for (int32_t j = 0; j < n_lam; ++j) {
                    int32_t p0 = ring_starts[j], p1 = ring_starts[j + 1];
                    for (int32_t m = p0; m < p1; ++m) {
                        const double *aev = az_even + (int64_t)m * n_ch_even;
                        const double *aod = az_odd + (int64_t)m * n_ch_odd;
                        double peu_r = 0.0, peu_i = 0.0, pou_r = 0.0, pou_i = 0.0;
                        double ped_r = 0.0, ped_i = 0.0, pod_r = 0.0, pod_i = 0.0;
                        for (int32_t c = 0; c < n_ch_even; ++c) {
                            double a = aev[c]; int32_t idx = c * n_lam + j;
                            peu_r += a * up_r[idx]; peu_i += a * up_i[idx];
                            ped_r += a * dn_r[idx]; ped_i += a * dn_i[idx];
                        }
                        for (int32_t c = 0; c < n_ch_odd; ++c) {
                            double a = aod[c]; int32_t idx = (n_ch_even + c) * n_lam + j;
                            pou_r += a * up_r[idx]; pou_i += a * up_i[idx];
                            pod_r += a * dn_r[idx]; pod_i += a * dn_i[idx];
                        }
                        opr[m] = peu_r + pou_r; opi[m] = peu_i + pou_i;
                        opr[n_exp + m] = peu_r - pou_r; opi[n_exp + m] = peu_i - pou_i;
                        onr[m] = ped_r + pod_r; oni[m] = ped_i + pod_i;
                        onr[n_exp + m] = ped_r - pod_r; oni[n_exp + m] = ped_i - pod_i;
                    }
                }
            }
            free(up_r); free(up_i); free(dn_r); free(dn_i);
        }

        /* Phase 2: E2E + E2L on active target boxes (per-thread scratch!) */
        #pragma omp parallel
        {
            double *ap_r = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *ap_i = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *an_r = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *an_i = (double *)malloc((size_t)(2 * n_exp) * sizeof(double));
            double *cp_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *cp_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *cn_r = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double *cn_i = (double *)malloc((size_t)(n_ch * n_lam) * sizeof(double));
            double l_r[1600], l_i[1600], r_r[1600], r_i[1600];

            #pragma omp for schedule(dynamic, 4)
            for (int32_t ti = 0; ti < n_act_t; ++ti) {
                int32_t tb = act_t[ti];
                int32_t ps0 = pos_starts[ti], ps1 = pos_starts[ti + 1];
                int32_t ns0 = neg_starts[ti], ns1 = neg_starts[ti + 1];
                if (ps1 <= ps0 && ns1 <= ns0) continue;

                memset(ap_r, 0, (size_t)(2 * n_exp) * sizeof(double));
                memset(ap_i, 0, (size_t)(2 * n_exp) * sizeof(double));
                memset(an_r, 0, (size_t)(2 * n_exp) * sizeof(double));
                memset(an_i, 0, (size_t)(2 * n_exp) * sizeof(double));

                for (int32_t k = ps0; k < ps1; ++k) {
                    int32_t si = pos_src_idx[k], cid = pos_cid[k];
                    const double *sr = ep_re + (int64_t)si * exp_stride;
                    const double *si_p = ep_im + (int64_t)si * exp_stride;
                    const double *trp = sp_pos_re + (int64_t)cid * n_exp;
                    const double *tip = sp_pos_im + (int64_t)cid * n_exp;
                    const double *trn = sp_neg_re + (int64_t)cid * n_exp;
                    const double *tin = sp_neg_im + (int64_t)cid * n_exp;
                    #pragma omp simd
                    for (int32_t m = 0; m < n_exp; ++m) {
                        ap_r[m] += trp[m] * sr[m] - tip[m] * si_p[m];
                        ap_i[m] += trp[m] * si_p[m] + tip[m] * sr[m];
                        ap_r[n_exp + m] += trn[m] * sr[n_exp + m] - tin[m] * si_p[n_exp + m];
                        ap_i[n_exp + m] += trn[m] * si_p[n_exp + m] + tin[m] * sr[n_exp + m];
                    }
                }
                for (int32_t k = ns0; k < ns1; ++k) {
                    int32_t si = neg_src_idx[k], cid = neg_cid[k];
                    const double *sr = en_re + (int64_t)si * exp_stride;
                    const double *si_p = en_im + (int64_t)si * exp_stride;
                    const double *trp = sn_pos_re + (int64_t)cid * n_exp;
                    const double *tip = sn_pos_im + (int64_t)cid * n_exp;
                    const double *trn = sn_neg_re + (int64_t)cid * n_exp;
                    const double *tin = sn_neg_im + (int64_t)cid * n_exp;
                    #pragma omp simd
                    for (int32_t m = 0; m < n_exp; ++m) {
                        an_r[m] += trp[m] * sr[m] - tip[m] * si_p[m];
                        an_i[m] += trp[m] * si_p[m] + tip[m] * sr[m];
                        an_r[n_exp + m] += trn[m] * sr[n_exp + m] - tin[m] * si_p[n_exp + m];
                        an_i[n_exp + m] += trn[m] * si_p[n_exp + m] + tin[m] * sr[n_exp + m];
                    }
                }

                memset(cp_r, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                memset(cp_i, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                memset(cn_r, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                memset(cn_i, 0, (size_t)(n_ch * n_lam) * sizeof(double));
                for (int32_t j = 0; j < n_lam; ++j) {
                    int32_t p0 = ring_starts[j], p1 = ring_starts[j + 1];
                    for (int32_t m = p0; m < p1; ++m) {
                        double wr = az_w_re[m], wi = az_w_im[m];
                        double pev_r = ap_r[m] + ap_r[n_exp + m], pev_i = ap_i[m] + ap_i[n_exp + m];
                        double pod_r = ap_r[m] - ap_r[n_exp + m], pod_i = ap_i[m] - ap_i[n_exp + m];
                        double nev_r = an_r[m] + an_r[n_exp + m], nev_i = an_i[m] + an_i[n_exp + m];
                        double nod_r = an_r[m] - an_r[n_exp + m], nod_i = an_i[m] - an_i[n_exp + m];
                        double wpev_r = wr * pev_r - wi * pev_i, wpev_i = wr * pev_i + wi * pev_r;
                        double wpod_r = wr * pod_r - wi * pod_i, wpod_i = wr * pod_i + wi * pod_r;
                        double wnev_r = wr * nev_r - wi * nev_i, wnev_i = wr * nev_i + wi * nev_r;
                        double wnod_r = wr * nod_r - wi * nod_i, wnod_i = wr * nod_i + wi * nod_r;
                        const double *aev = az_even + (int64_t)m * n_ch_even;
                        const double *aod = az_odd + (int64_t)m * n_ch_odd;
                        for (int32_t c = 0; c < n_ch_even; ++c) {
                            double a = aev[c]; int32_t idx = c * n_lam + j;
                            cp_r[idx] += a * wpev_r; cp_i[idx] += a * wpev_i;
                            cn_r[idx] += a * wnev_r; cn_i[idx] += a * wnev_i;
                        }
                        for (int32_t c = 0; c < n_ch_odd; ++c) {
                            double a = aod[c]; int32_t idx = (n_ch_even + c) * n_lam + j;
                            cp_r[idx] += a * wpod_r; cp_i[idx] += a * wpod_i;
                            cn_r[idx] += a * wnod_r; cn_i[idx] += a * wnod_i;
                        }
                    }
                }

                for (int32_t mu = 0; mu < n_sh; ++mu) {
                    int32_t ch = sh_to_ch[mu];
                    double zp = sh_z_par[mu];
                    const double *rr = rad_e2l_re + (int64_t)mu * n_lam;
                    const double *ri = rad_e2l_im + (int64_t)mu * n_lam;
                    const double *pr_c = cp_r + (int64_t)ch * n_lam;
                    const double *pi_c = cp_i + (int64_t)ch * n_lam;
                    const double *nr_c = cn_r + (int64_t)ch * n_lam;
                    const double *ni_c = cn_i + (int64_t)ch * n_lam;
                    double acc_r = 0.0, acc_i = 0.0;
                    for (int32_t j = 0; j < n_lam; ++j) {
                        double sr = pr_c[j] + zp * nr_c[j];
                        double si = pi_c[j] + zp * ni_c[j];
                        acc_r += rr[j] * sr - ri[j] * si;
                        acc_i += rr[j] * si + ri[j] * sr;
                    }
                    l_r[mu] = inv_h * acc_r;
                    l_i[mu] = inv_h * acc_i;
                }

                double *dst_r = loc_re + (int64_t)tb * box_stride + (int64_t)d * n_sh;
                double *dst_i = loc_im + (int64_t)tb * box_stride + (int64_t)d * n_sh;
                if (ax != 0) {
                    wigner_rotate_sh_cplx(n_sh, n_bw, w_bwd, deg_meta, l_r, l_i, r_r, r_i);
                    for (int32_t mu = 0; mu < n_sh; ++mu) { dst_r[mu] += r_r[mu]; dst_i[mu] += r_i[mu]; }
                } else {
                    for (int32_t mu = 0; mu < n_sh; ++mu) { dst_r[mu] += l_r[mu]; dst_i[mu] += l_i[mu]; }
                }
            }
            free(ap_r); free(ap_i); free(an_r); free(an_i);
            free(cp_r); free(cp_i); free(cn_r); free(cn_i);
        }
    }

    free(ep_re); free(ep_im); free(en_re); free(en_im);
    return 0;
}

void classical_fmm3d_helm_list3_m2p(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double scale, double root_extent,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt, int32_t list3_p2p_thresh,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l3_offs, const int32_t *l3_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *qr, const double *qi, const double *dr, const double *di,
    const double *mp_re, const double *mp_im,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t ls = l3_offs[b], le = l3_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;

        double H[1600], dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double gnr[48], gni[48];
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l3_boxes[ki_i];
            int32_t s0 = src_start[s], s1 = src_end[s];
            if (s1 - s0 <= list3_p2p_thresh) {
                p2p_3d_helm_range_pg3(
                    nd, has_chg, has_dip, pg, kr, ki, scale,
                    t0_b, t1_b, s0, s1, n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, qr, qi, dr, di, pr, pi, gr, gi, hr, hi
                );
                continue;
            }
            double hs = root_extent / (double)(1LL << level[s]);
            double inv_hs = 1.0 / hs;
            double scx = centers[3 * s], scy = centers[3 * s + 1], scz = centers[3 * s + 2];
            double fac_pot = scale * inv_hs;
            double fac_grad = fac_pot * inv_hs;
            double fac_hess = fac_grad * inv_hs;

            for (int32_t i = t0_b; i < t1_b; ++i) {
                double dx = tx[i] - scx, dy = ty[i] - scy, dz = tz[i] - scz;
                double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
                double xh = dx * inv_hs, yh = dy * inv_hs, zh = dz * inv_hs;
                double r = r_phys * inv_hs, inv_r = 1.0 / r;
                double ux = xh * inv_r, uy = yh * inv_r, uz = zh * inv_r;
                eval_laplace_sh_3d(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, H);
                if (pg >= 2) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                if (pg == 3) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, dHx, dHxx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHx, dHxy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHx, dHxz);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHy, dHyy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHy, dHyz);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHz, dHzz);
                }
                eval_reduced_bessel_h_3d_cplx(p + (pg - 1), kr * r_phys, ki * r_phys, gnr, gni);
                for (int32_t d = 0; d < nd; ++d) {
                    const double *smr = mp_re + (int64_t)s * box_stride + (int64_t)d * n_sh;
                    const double *smi = mp_im + (int64_t)s * box_stride + (int64_t)d * n_sh;
                    double upr = 0.0, upi = 0.0;
                    double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
                    double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, xzr = 0.0, xzi = 0.0;
                    double yyr = 0.0, yyi = 0.0, yzr = 0.0, yzi = 0.0, zzr = 0.0, zzi = 0.0;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double gnr_n = gnr[n], gni_n = gni[n];
                        double c1r = (pg >= 2) ? (-(double)(2 * n + 1) * gnr[n + 1]) : 0.0;
                        double c1i = (pg >= 2) ? (-(double)(2 * n + 1) * gni[n + 1]) : 0.0;
                        double c2r = (pg == 3) ? ((double)((2 * n + 1) * (2 * n + 3)) * gnr[n + 2]) : 0.0;
                        double c2i = (pg == 3) ? ((double)((2 * n + 1) * (2 * n + 3)) * gni[n + 2]) : 0.0;
                        double rp_g = rp * inv_r, rp_h = rp_g * inv_r;
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        double shr = 0.0, shi = 0.0;
                        double sdxr = 0.0, sdxi = 0.0, sdyr = 0.0, sdyi = 0.0, sdzr = 0.0, sdzi = 0.0;
                        double sxxr = 0.0, sxxi = 0.0, sxyr = 0.0, sxyi = 0.0, sxzr = 0.0, sxzi = 0.0;
                        double syyr = 0.0, syyi = 0.0, syzr = 0.0, syzi = 0.0, szzr = 0.0, szzi = 0.0;
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double mr = smr[mu], mi = smi[mu], hv = H[mu];
                            shr += mr * hv; shi += mi * hv;
                            if (pg >= 2) {
                                sdxr += mr * dHx[mu]; sdxi += mi * dHx[mu];
                                sdyr += mr * dHy[mu]; sdyi += mi * dHy[mu];
                                sdzr += mr * dHz[mu]; sdzi += mi * dHz[mu];
                            }
                            if (pg == 3) {
                                sxxr += mr * dHxx[mu]; sxxi += mi * dHxx[mu];
                                sxyr += mr * dHxy[mu]; sxyi += mi * dHxy[mu];
                                sxzr += mr * dHxz[mu]; sxzi += mi * dHxz[mu];
                                syyr += mr * dHyy[mu]; syyi += mi * dHyy[mu];
                                syzr += mr * dHyz[mu]; syzi += mi * dHyz[mu];
                                szzr += mr * dHzz[mu]; szzi += mi * dHzz[mu];
                            }
                        }
                        upr += rp * (gnr_n * shr - gni_n * shi);
                        upi += rp * (gnr_n * shi + gni_n * shr);
                        if (pg >= 2) {
                            double c1shr = c1r * shr - c1i * shi, c1shi = c1r * shi + c1i * shr;
                            gxr += rp_g * (gnr_n * sdxr - gni_n * sdxi + c1shr * ux);
                            gxi += rp_g * (gnr_n * sdxi + gni_n * sdxr + c1shi * ux);
                            gyr += rp_g * (gnr_n * sdyr - gni_n * sdyi + c1shr * uy);
                            gyi += rp_g * (gnr_n * sdyi + gni_n * sdyr + c1shi * uy);
                            gzr += rp_g * (gnr_n * sdzr - gni_n * sdzi + c1shr * uz);
                            gzi += rp_g * (gnr_n * sdzi + gni_n * sdzr + c1shi * uz);
                        }
                        if (pg == 3) {
                            double c2shr = c2r * shr - c2i * shi, c2shi = c2r * shi + c2i * shr;
                            double axxr = 2.0 * ux * sdxr + shr, axxi = 2.0 * ux * sdxi + shi;
                            double axyr = ux * sdyr + uy * sdxr, axyi = ux * sdyi + uy * sdxi;
                            double axzr = ux * sdzr + uz * sdxr, axzi = ux * sdzi + uz * sdxi;
                            double ayyr = 2.0 * uy * sdyr + shr, ayyi = 2.0 * uy * sdyi + shi;
                            double ayzr = uy * sdzr + uz * sdyr, ayzi = uy * sdzi + uz * sdyi;
                            double azzr = 2.0 * uz * sdzr + shr, azzi = 2.0 * uz * sdzi + shi;
                            xxr += rp_h * ((gnr_n * sxxr - gni_n * sxxi) + (c1r * axxr - c1i * axxi) + c2shr * ux * ux);
                            xxi += rp_h * ((gnr_n * sxxi + gni_n * sxxr) + (c1r * axxi + c1i * axxr) + c2shi * ux * ux);
                            xyr += rp_h * ((gnr_n * sxyr - gni_n * sxyi) + (c1r * axyr - c1i * axyi) + c2shr * ux * uy);
                            xyi += rp_h * ((gnr_n * sxyi + gni_n * sxyr) + (c1r * axyi + c1i * axyr) + c2shi * ux * uy);
                            xzr += rp_h * ((gnr_n * sxzr - gni_n * sxzi) + (c1r * axzr - c1i * axzi) + c2shr * ux * uz);
                            xzi += rp_h * ((gnr_n * sxzi + gni_n * sxzr) + (c1r * axzi + c1i * axzr) + c2shi * ux * uz);
                            yyr += rp_h * ((gnr_n * syyr - gni_n * syyi) + (c1r * ayyr - c1i * ayyi) + c2shr * uy * uy);
                            yyi += rp_h * ((gnr_n * syyi + gni_n * syyr) + (c1r * ayyi + c1i * ayyr) + c2shi * uy * uy);
                            yzr += rp_h * ((gnr_n * syzr - gni_n * syzi) + (c1r * ayzr - c1i * ayzi) + c2shr * uy * uz);
                            yzi += rp_h * ((gnr_n * syzi + gni_n * syzr) + (c1r * ayzi + c1i * ayzr) + c2shi * uy * uz);
                            zzr += rp_h * ((gnr_n * szzr - gni_n * szzi) + (c1r * azzr - c1i * azzi) + c2shr * uz * uz);
                            zzi += rp_h * ((gnr_n * szzi + gni_n * szzr) + (c1r * azzi + c1i * azzr) + c2shi * uz * uz);
                        }
                        rp = rp_g;
                    }
                    pr[(int64_t)d * nt_l + i] += fac_pot * upr;
                    pi[(int64_t)d * nt_l + i] += fac_pot * upi;
                    if (pg >= 2) {
                        double *gpr = gr + (int64_t)d * 3 * nt_l, *gpi = gi + (int64_t)d * 3 * nt_l;
                        gpr[i] += fac_grad * gxr; gpr[nt_l + i] += fac_grad * gyr; gpr[2 * nt_l + i] += fac_grad * gzr;
                        gpi[i] += fac_grad * gxi; gpi[nt_l + i] += fac_grad * gyi; gpi[2 * nt_l + i] += fac_grad * gzi;
                    }
                    if (pg == 3) {
                        double *hpr = hr + (int64_t)d * 6 * nt_l, *hpi = hi + (int64_t)d * 6 * nt_l;
                        hpr[i] += fac_hess * xxr; hpr[nt_l + i] += fac_hess * xyr; hpr[2 * nt_l + i] += fac_hess * xzr;
                        hpr[3 * nt_l + i] += fac_hess * yyr; hpr[4 * nt_l + i] += fac_hess * yzr; hpr[5 * nt_l + i] += fac_hess * zzr;
                        hpi[i] += fac_hess * xxi; hpi[nt_l + i] += fac_hess * xyi; hpi[2 * nt_l + i] += fac_hess * xzi;
                        hpi[3 * nt_l + i] += fac_hess * yyi; hpi[4 * nt_l + i] += fac_hess * yzi; hpi[5 * nt_l + i] += fac_hess * zzi;
                    }
                }
            }
        }
    }
}

void classical_fmm3d_helm_list4_p2l(
    int32_t p, int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    double kr, double ki, double scale, double root_extent,
    int32_t n_boxes, int32_t n_src, int32_t n_tgt, int32_t list4_p2p_thresh,
    const int32_t *level, const uint8_t *is_leaf, const double *centers,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l4_offs, const int32_t *l4_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *qr, const double *qi, const double *dr, const double *di,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *loc_re, double *loc_im,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t ns_l = (int64_t)n_src;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t b = 0; b < n_boxes; ++b) {
        int32_t ls = l4_offs[b], le = l4_offs[b + 1];
        if (le <= ls) continue;
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (is_leaf[b] && (t1_b - t0_b) <= list4_p2p_thresh) {
            for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
                int32_t s = l4_boxes[ki_i];
                p2p_3d_helm_range_pg3(
                    nd, has_chg, has_dip, pg, kr, ki, scale,
                    t0_b, t1_b, src_start[s], src_end[s], n_src, n_tgt,
                    tx, ty, tz, sx, sy, sz, qr, qi, dr, di, pr, pi, gr, gi, hr, hi
                );
            }
            continue;
        }
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_hb = 1.0 / hb;
        double bx = centers[3 * b], by = centers[3 * b + 1], bz = centers[3 * b + 2];

        double H[1600], dHx[1600], dHy[1600], dHz[1600], gnr[48], gni[48];
        for (int32_t ki_i = ls; ki_i < le; ++ki_i) {
            int32_t s = l4_boxes[ki_i];
            for (int32_t j = src_start[s]; j < src_end[s]; ++j) {
                double dx = sx[j] - bx, dy = sy[j] - by, dz = sz[j] - bz;
                double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
                double xh = dx * inv_hb, yh = dy * inv_hb, zh = dz * inv_hb;
                double r = r_phys * inv_hb, inv_r = 1.0 / r;
                double ux = xh * inv_r, uy = yh * inv_r, uz = zh * inv_r;
                eval_laplace_sh_3d(p, ux, uy, uz, a_nm, b_nm, sec_c, sub_c, H);
                if (has_dip) {
                    apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                    apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                    apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
                }
                eval_reduced_bessel_h_3d_cplx(p + (has_dip ? 1 : 0), kr * r_phys, ki * r_phys, gnr, gni);
                for (int32_t d = 0; d < nd; ++d) {
                    double *tlr = loc_re + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    double *tli = loc_im + (int64_t)b * box_stride + (int64_t)d * n_sh;
                    double qjr = has_chg ? (qr[(int64_t)d * ns_l + j] * inv_hb) : 0.0;
                    double qji = has_chg ? (qi[(int64_t)d * ns_l + j] * inv_hb) : 0.0;
                    double dpxr = 0.0, dpxi = 0.0, dpyr = 0.0, dpyi = 0.0, dpzr = 0.0, dpzi = 0.0;
                    if (has_dip) {
                        const double *dpr = dr + (int64_t)d * 3 * ns_l;
                        const double *dpi = di + (int64_t)d * 3 * ns_l;
                        double ih2 = inv_hb * inv_hb;
                        dpxr = dpr[j] * ih2; dpyr = dpr[ns_l + j] * ih2; dpzr = dpr[2 * ns_l + j] * ih2;
                        dpxi = dpi[j] * ih2; dpyi = dpi[ns_l + j] * ih2; dpzi = dpi[2 * ns_l + j] * ih2;
                    }
                    double ddotr = dpxr * ux + dpyr * uy + dpzr * uz;
                    double ddoti = dpxi * ux + dpyi * uy + dpzi * uz;
                    double rp = inv_r;
                    for (int32_t n = 0; n <= p; ++n) {
                        double gnr_n = gnr[n], gni_n = gni[n];
                        double rp_g = rp * inv_r;
                        double wqr = rp * (qjr * gnr_n - qji * gni_n);
                        double wqi = rp * (qjr * gni_n + qji * gnr_n);
                        double wdhr = gnr_n * rp_g, wdhi = gni_n * rp_g;
                        double wdrr = 0.0, wdri = 0.0;
                        if (has_dip) {
                            double c = -(double)(2 * n + 1) * rp_g;
                            double cr = c * gnr[n + 1], ci = c * gni[n + 1];
                            wdrr = cr * ddotr - ci * ddoti;
                            wdri = cr * ddoti + ci * ddotr;
                        }
                        int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                        for (int32_t mu = s_i; mu < e_i; ++mu) {
                            double hv = H[mu];
                            double ar = (wqr + wdrr) * hv, ai = (wqi + wdri) * hv;
                            if (has_dip) {
                                double gdr = dpxr * dHx[mu] + dpyr * dHy[mu] + dpzr * dHz[mu];
                                double gdi = dpxi * dHx[mu] + dpyi * dHy[mu] + dpzi * dHz[mu];
                                ar += wdhr * gdr - wdhi * gdi;
                                ai += wdhr * gdi + wdhi * gdr;
                            }
                            tlr[mu] += ar; tli[mu] += ai;
                        }
                        rp = rp_g;
                    }
                }
            }
        }
    }
}

void classical_fmm3d_helm_l2p(
    int32_t p, int32_t nd, int32_t pg,
    double kr, double ki, double scale, double root_extent,
    int32_t n_leaves, int32_t n_tgt,
    const int32_t *leaf_boxes, const int32_t *level, const double *centers,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const double *tx, const double *ty, const double *tz,
    const double *loc_re, const double *loc_im,
    const double *a_nm, const double *b_nm, const double *sec_c, const double *sub_c,
    const int32_t *dx_o, const int32_t *dx_c, const double *dx_v,
    const int32_t *dy_o, const int32_t *dy_c, const double *dy_v,
    const int32_t *dz_o, const int32_t *dz_c, const double *dz_v,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t n_sh = (p + 1) * (p + 1);
    const int64_t box_stride = (int64_t)nd * (int64_t)n_sh;
    const int64_t nt_l = (int64_t)n_tgt;

    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0_b = tgt_start[b], t1_b = tgt_end[b];
        if (t1_b <= t0_b) continue;
        double hb = root_extent / (double)(1LL << level[b]);
        double inv_h = 1.0 / hb;
        double kh_r = kr * hb, kh_i = ki * hb;
        double g2r = -(kh_r * kh_r - kh_i * kh_i), g2i = -(2.0 * kh_r * kh_i);
        double g4r = g2r * g2r - g2i * g2i, g4i = 2.0 * g2r * g2i;
        double cx = centers[3 * b], cy = centers[3 * b + 1], cz = centers[3 * b + 2];
        double sc_g = scale * inv_h, sc_h = sc_g * inv_h;

        double H[1600], dHx[1600], dHy[1600], dHz[1600];
        double dHxx[1600], dHxy[1600], dHxz[1600], dHyy[1600], dHyz[1600], dHzz[1600];
        double fnr[48], fni[48];
        for (int32_t i = t0_b; i < t1_b; ++i) {
            double dx = tx[i] - cx, dy = ty[i] - cy, dz = tz[i] - cz;
            double xh = dx * inv_h, yh = dy * inv_h, zh = dz * inv_h;
            double r_phys = sqrt(dx * dx + dy * dy + dz * dz);
            eval_laplace_sh_3d(p, xh, yh, zh, a_nm, b_nm, sec_c, sub_c, H);
            eval_reduced_bessel_j_3d_cplx(p + (pg - 1), kr * r_phys, ki * r_phys, fnr, fni);
            if (pg >= 2) {
                apply_diff_csr(n_sh, dx_o, dx_c, dx_v, H, dHx);
                apply_diff_csr(n_sh, dy_o, dy_c, dy_v, H, dHy);
                apply_diff_csr(n_sh, dz_o, dz_c, dz_v, H, dHz);
            }
            if (pg == 3) {
                apply_diff_csr(n_sh, dx_o, dx_c, dx_v, dHx, dHxx);
                apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHx, dHxy);
                apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHx, dHxz);
                apply_diff_csr(n_sh, dy_o, dy_c, dy_v, dHy, dHyy);
                apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHy, dHyz);
                apply_diff_csr(n_sh, dz_o, dz_c, dz_v, dHz, dHzz);
            }
            for (int32_t d = 0; d < nd; ++d) {
                const double *tlr = loc_re + (int64_t)b * box_stride + (int64_t)d * n_sh;
                const double *tli = loc_im + (int64_t)b * box_stride + (int64_t)d * n_sh;
                double upr = 0.0, upi = 0.0;
                double gxr = 0.0, gxi = 0.0, gyr = 0.0, gyi = 0.0, gzr = 0.0, gzi = 0.0;
                double xxr = 0.0, xxi = 0.0, xyr = 0.0, xyi = 0.0, xzr = 0.0, xzi = 0.0;
                double yyr = 0.0, yyi = 0.0, yzr = 0.0, yzi = 0.0, zzr = 0.0, zzi = 0.0;
                for (int32_t n = 0; n <= p; ++n) {
                    double fr_n = fnr[n], fi_n = fni[n];
                    double c1r = 0.0, c1i = 0.0, c2r = 0.0, c2i = 0.0;
                    if (pg >= 2) {
                        double c = 1.0 / (double)(2 * n + 3);
                        c1r = c * (g2r * fnr[n + 1] - g2i * fni[n + 1]);
                        c1i = c * (g2r * fni[n + 1] + g2i * fnr[n + 1]);
                    }
                    if (pg == 3) {
                        double c = 1.0 / (double)((2 * n + 3) * (2 * n + 5));
                        c2r = c * (g4r * fnr[n + 2] - g4i * fni[n + 2]);
                        c2i = c * (g4r * fni[n + 2] + g4i * fnr[n + 2]);
                    }
                    int32_t s_i = n * n, e_i = (n + 1) * (n + 1);
                    double shr = 0.0, shi = 0.0;
                    double sdxr = 0.0, sdxi = 0.0, sdyr = 0.0, sdyi = 0.0, sdzr = 0.0, sdzi = 0.0;
                    double sxxr = 0.0, sxxi = 0.0, sxyr = 0.0, sxyi = 0.0, sxzr = 0.0, sxzi = 0.0;
                    double syyr = 0.0, syyi = 0.0, syzr = 0.0, syzi = 0.0, szzr = 0.0, szzi = 0.0;
                    for (int32_t mu = s_i; mu < e_i; ++mu) {
                        double lr = tlr[mu], li_v = tli[mu], hv = H[mu];
                        shr += lr * hv; shi += li_v * hv;
                        if (pg >= 2) {
                            sdxr += lr * dHx[mu]; sdxi += li_v * dHx[mu];
                            sdyr += lr * dHy[mu]; sdyi += li_v * dHy[mu];
                            sdzr += lr * dHz[mu]; sdzi += li_v * dHz[mu];
                        }
                        if (pg == 3) {
                            sxxr += lr * dHxx[mu]; sxxi += li_v * dHxx[mu];
                            sxyr += lr * dHxy[mu]; sxyi += li_v * dHxy[mu];
                            sxzr += lr * dHxz[mu]; sxzi += li_v * dHxz[mu];
                            syyr += lr * dHyy[mu]; syyi += li_v * dHyy[mu];
                            syzr += lr * dHyz[mu]; syzi += li_v * dHyz[mu];
                            szzr += lr * dHzz[mu]; szzi += li_v * dHzz[mu];
                        }
                    }
                    upr += fr_n * shr - fi_n * shi;
                    upi += fr_n * shi + fi_n * shr;
                    if (pg >= 2) {
                        double c1shr = c1r * shr - c1i * shi, c1shi = c1r * shi + c1i * shr;
                        gxr += (fr_n * sdxr - fi_n * sdxi) + c1shr * xh;
                        gxi += (fr_n * sdxi + fi_n * sdxr) + c1shi * xh;
                        gyr += (fr_n * sdyr - fi_n * sdyi) + c1shr * yh;
                        gyi += (fr_n * sdyi + fi_n * sdyr) + c1shi * yh;
                        gzr += (fr_n * sdzr - fi_n * sdzi) + c1shr * zh;
                        gzi += (fr_n * sdzi + fi_n * sdzr) + c1shi * zh;
                    }
                    if (pg == 3) {
                        double c2shr = c2r * shr - c2i * shi, c2shi = c2r * shi + c2i * shr;
                        double axxr = 2.0 * xh * sdxr + shr, axxi = 2.0 * xh * sdxi + shi;
                        double axyr = xh * sdyr + yh * sdxr, axyi = xh * sdyi + yh * sdxi;
                        double axzr = xh * sdzr + zh * sdxr, axzi = xh * sdzi + zh * sdxi;
                        double ayyr = 2.0 * yh * sdyr + shr, ayyi = 2.0 * yh * sdyi + shi;
                        double ayzr = yh * sdzr + zh * sdyr, ayzi = yh * sdzi + zh * sdyi;
                        double azzr = 2.0 * zh * sdzr + shr, azzi = 2.0 * zh * sdzi + shi;
                        xxr += (fr_n * sxxr - fi_n * sxxi) + (c1r * axxr - c1i * axxi) + c2shr * xh * xh;
                        xxi += (fr_n * sxxi + fi_n * sxxr) + (c1r * axxi + c1i * axxr) + c2shi * xh * xh;
                        xyr += (fr_n * sxyr - fi_n * sxyi) + (c1r * axyr - c1i * axyi) + c2shr * xh * yh;
                        xyi += (fr_n * sxyi + fi_n * sxyr) + (c1r * axyi + c1i * axyr) + c2shi * xh * yh;
                        xzr += (fr_n * sxzr - fi_n * sxzi) + (c1r * axzr - c1i * axzi) + c2shr * xh * zh;
                        xzi += (fr_n * sxzi + fi_n * sxzr) + (c1r * axzi + c1i * axzr) + c2shi * xh * zh;
                        yyr += (fr_n * syyr - fi_n * syyi) + (c1r * ayyr - c1i * ayyi) + c2shr * yh * yh;
                        yyi += (fr_n * syyi + fi_n * syyr) + (c1r * ayyi + c1i * ayyr) + c2shi * yh * yh;
                        yzr += (fr_n * syzr - fi_n * syzi) + (c1r * ayzr - c1i * ayzi) + c2shr * yh * zh;
                        yzi += (fr_n * syzi + fi_n * syzr) + (c1r * ayzi + c1i * ayzr) + c2shi * yh * zh;
                        zzr += (fr_n * szzr - fi_n * szzi) + (c1r * azzr - c1i * azzi) + c2shr * zh * zh;
                        zzi += (fr_n * szzi + fi_n * szzr) + (c1r * azzi + c1i * azzr) + c2shi * zh * zh;
                    }
                }
                pr[(int64_t)d * nt_l + i] += scale * upr;
                pi[(int64_t)d * nt_l + i] += scale * upi;
                if (pg >= 2) {
                    double *gpr = gr + (int64_t)d * 3 * nt_l, *gpi = gi + (int64_t)d * 3 * nt_l;
                    gpr[i] += sc_g * gxr; gpr[nt_l + i] += sc_g * gyr; gpr[2 * nt_l + i] += sc_g * gzr;
                    gpi[i] += sc_g * gxi; gpi[nt_l + i] += sc_g * gyi; gpi[2 * nt_l + i] += sc_g * gzi;
                }
                if (pg == 3) {
                    double *hpr = hr + (int64_t)d * 6 * nt_l, *hpi = hi + (int64_t)d * 6 * nt_l;
                    hpr[i] += sc_h * xxr; hpr[nt_l + i] += sc_h * xyr; hpr[2 * nt_l + i] += sc_h * xzr;
                    hpr[3 * nt_l + i] += sc_h * yyr; hpr[4 * nt_l + i] += sc_h * yzr; hpr[5 * nt_l + i] += sc_h * zzr;
                    hpi[i] += sc_h * xxi; hpi[nt_l + i] += sc_h * xyi; hpi[2 * nt_l + i] += sc_h * xzi;
                    hpi[3 * nt_l + i] += sc_h * yyi; hpi[4 * nt_l + i] += sc_h * yzi; hpi[5 * nt_l + i] += sc_h * zzi;
                }
            }
        }
    }
}

/* -------------------------------------------------------------------------
 * Fused Composite List-1 P2P & Direct Kernels (3D Stokes, 3D Maxwell,
 * 2D Stokes, 2D Scalar Biharmonic, 2D Goursat Biharmonic)
 * ------------------------------------------------------------------------- */

static inline void p2p_stokes3d_range(
    int32_t nd, int32_t has_f, int32_t has_s, int32_t pg, int32_t want_p,
    double visc,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty, const double *tz,
    const double *sx, const double *sy, const double *sz,
    const double *forces, const double *doublets, const double *normals,
    double *vel, double *pres, double *grad
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double c_f = 1.0 / (8.0 * M_PI * visc);
    const double c_fp = 1.0 / (4.0 * M_PI);
    const double c_s = 3.0 / (4.0 * M_PI);
    const double c_sp = visc / (2.0 * M_PI);

    for (int32_t d = 0; d < nd; ++d) {
        const double *fx = has_f ? (forces + (int64_t)d * 3 * ns_l) : NULL;
        const double *fy = has_f ? (fx + ns_l) : NULL;
        const double *fz = has_f ? (fx + 2 * ns_l) : NULL;
        const double *mx = has_s ? (doublets + (int64_t)d * 3 * ns_l) : NULL;
        const double *my = has_s ? (mx + ns_l) : NULL;
        const double *mz = has_s ? (mx + 2 * ns_l) : NULL;
        const double *nx = has_s ? (normals + (int64_t)d * 3 * ns_l) : NULL;
        const double *ny = has_s ? (nx + ns_l) : NULL;
        const double *nz = has_s ? (nx + 2 * ns_l) : NULL;

        double *ux = vel + (int64_t)d * 3 * nt_l;
        double *uy = ux + nt_l;
        double *uz = ux + 2 * nt_l;
        double *pd = want_p ? (pres + (int64_t)d * nt_l) : NULL;
        double *gd = (pg == 2) ? (grad + (int64_t)d * 9 * nt_l) : NULL;

        if (has_f && has_s && want_p && pg == 2) {
            for (int32_t i = t0; i < t1; ++i) {
                double txi = tx[i], tyi = ty[i], tzi = tz[i];
                double vx = 0.0, vy = 0.0, vz = 0.0, pv = 0.0;
                double g00 = 0.0, g01 = 0.0, g02 = 0.0;
                double g10 = 0.0, g11 = 0.0, g12 = 0.0;
                double g20 = 0.0, g21 = 0.0, g22 = 0.0;

                #pragma omp simd reduction(+:vx,vy,vz,pv,g00,g01,g02,g10,g11,g12,g20,g21,g22)
                for (int32_t j = s0; j < s1; ++j) {
                    double rx = txi - sx[j], ry = tyi - sy[j], rz = tzi - sz[j];
                    double r2 = rx * rx + ry * ry + rz * rz;
                    double mask = (r2 > 0.0) ? 1.0 : 0.0;
                    double sr2 = (r2 > 0.0) ? r2 : 1.0;
                    double ir = mask / sqrt(sr2);
                    double ir2 = ir * ir;
                    double ir3 = ir2 * ir;
                    double ir5 = ir3 * ir2;
                    double ir7 = ir5 * ir2;

                    double s0v = fx[j], s1v = fy[j], s2v = fz[j];
                    double rdots = rx * s0v + ry * s1v + rz * s2v;
                    double rdots_ir3 = rdots * ir3;
                    vx += c_f * (s0v * ir + rdots_ir3 * rx);
                    vy += c_f * (s1v * ir + rdots_ir3 * ry);
                    vz += c_f * (s2v * ir + rdots_ir3 * rz);
                    pv += c_fp * rdots_ir3;
                    double t5 = -3.0 * rdots * ir5;
                    g00 += c_f * (rdots_ir3 + t5 * rx * rx);
                    g01 += c_f * ((-s1v * rx + s0v * ry) * ir3 + t5 * rx * ry);
                    g02 += c_f * ((-s2v * rx + s0v * rz) * ir3 + t5 * rx * rz);
                    g10 += c_f * ((-s0v * ry + s1v * rx) * ir3 + t5 * ry * rx);
                    g11 += c_f * (rdots_ir3 + t5 * ry * ry);
                    g12 += c_f * ((-s2v * ry + s1v * rz) * ir3 + t5 * ry * rz);
                    g20 += c_f * ((-s0v * rz + s2v * rx) * ir3 + t5 * rz * rx);
                    g21 += c_f * ((-s1v * rz + s2v * ry) * ir3 + t5 * rz * ry);
                    g22 += c_f * (rdots_ir3 + t5 * rz * rz);

                    double m0 = mx[j], m1 = my[j], m2 = mz[j];
                    double n0 = nx[j], n1 = ny[j], n2 = nz[j];
                    double a = rx * m0 + ry * m1 + rz * m2;
                    double b = rx * n0 + ry * n1 + rz * n2;
                    double ab = a * b;
                    double ab_ir5 = ab * ir5;
                    vx += c_s * ab_ir5 * rx;
                    vy += c_s * ab_ir5 * ry;
                    vz += c_s * ab_ir5 * rz;
                    double mdn = m0 * n0 + m1 * n1 + m2 * n2;
                    pv += c_sp * (-mdn * ir3 + 3.0 * ab_ir5);
                    double w0 = m0 * b + n0 * a;
                    double w1 = m1 * b + n1 * a;
                    double w2 = m2 * b + n2 * a;
                    double t7 = -5.0 * ab * ir7;
                    g00 += c_s * ((w0 * rx + ab) * ir5 + t7 * rx * rx);
                    g01 += c_s * ((w0 * ry) * ir5 + t7 * rx * ry);
                    g02 += c_s * ((w0 * rz) * ir5 + t7 * rx * rz);
                    g10 += c_s * ((w1 * rx) * ir5 + t7 * ry * rx);
                    g11 += c_s * ((w1 * ry + ab) * ir5 + t7 * ry * ry);
                    g12 += c_s * ((w1 * rz) * ir5 + t7 * ry * rz);
                    g20 += c_s * ((w2 * rx) * ir5 + t7 * rz * rx);
                    g21 += c_s * ((w2 * ry) * ir5 + t7 * rz * ry);
                    g22 += c_s * ((w2 * rz + ab) * ir5 + t7 * rz * rz);
                }
                ux[i] += vx; uy[i] += vy; uz[i] += vz;
                pd[i] += pv;
                gd[0 * nt_l + i] += g00; gd[1 * nt_l + i] += g01; gd[2 * nt_l + i] += g02;
                gd[3 * nt_l + i] += g10; gd[4 * nt_l + i] += g11; gd[5 * nt_l + i] += g12;
                gd[6 * nt_l + i] += g20; gd[7 * nt_l + i] += g21; gd[8 * nt_l + i] += g22;
            }
            continue;
        }

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i], tzi = tz[i];
            double vx = 0.0, vy = 0.0, vz = 0.0, pv = 0.0;
            double g00 = 0.0, g01 = 0.0, g02 = 0.0;
            double g10 = 0.0, g11 = 0.0, g12 = 0.0;
            double g20 = 0.0, g21 = 0.0, g22 = 0.0;

            #pragma omp simd reduction(+:vx,vy,vz,pv,g00,g01,g02,g10,g11,g12,g20,g21,g22)
            for (int32_t j = s0; j < s1; ++j) {
                double rx = txi - sx[j], ry = tyi - sy[j], rz = tzi - sz[j];
                double r2 = rx * rx + ry * ry + rz * rz;
                double mask = (r2 > 0.0) ? 1.0 : 0.0;
                double sr2 = (r2 > 0.0) ? r2 : 1.0;
                double ir = mask / sqrt(sr2);
                double ir2 = ir * ir;
                double ir3 = ir2 * ir;
                double ir5 = ir3 * ir2;
                double ir7 = ir5 * ir2;

                if (has_f) {
                    double s0v = fx[j], s1v = fy[j], s2v = fz[j];
                    double rdots = rx * s0v + ry * s1v + rz * s2v;
                    double rdots_ir3 = rdots * ir3;
                    vx += c_f * (s0v * ir + rdots_ir3 * rx);
                    vy += c_f * (s1v * ir + rdots_ir3 * ry);
                    vz += c_f * (s2v * ir + rdots_ir3 * rz);
                    if (want_p) pv += c_fp * rdots_ir3;
                    if (pg == 2) {
                        double t5 = -3.0 * rdots * ir5;
                        g00 += c_f * ((rdots) * ir3 + t5 * rx * rx);
                        g01 += c_f * ((-s1v * rx + s0v * ry) * ir3 + t5 * rx * ry);
                        g02 += c_f * ((-s2v * rx + s0v * rz) * ir3 + t5 * rx * rz);
                        g10 += c_f * ((-s0v * ry + s1v * rx) * ir3 + t5 * ry * rx);
                        g11 += c_f * ((rdots) * ir3 + t5 * ry * ry);
                        g12 += c_f * ((-s2v * ry + s1v * rz) * ir3 + t5 * ry * rz);
                        g20 += c_f * ((-s0v * rz + s2v * rx) * ir3 + t5 * rz * rx);
                        g21 += c_f * ((-s1v * rz + s2v * ry) * ir3 + t5 * rz * ry);
                        g22 += c_f * ((rdots) * ir3 + t5 * rz * rz);
                    }
                }
                if (has_s) {
                    double m0 = mx[j], m1 = my[j], m2 = mz[j];
                    double n0 = nx[j], n1 = ny[j], n2 = nz[j];
                    double a = rx * m0 + ry * m1 + rz * m2;
                    double b = rx * n0 + ry * n1 + rz * n2;
                    double ab = a * b;
                    double ab_ir5 = ab * ir5;
                    vx += c_s * ab_ir5 * rx;
                    vy += c_s * ab_ir5 * ry;
                    vz += c_s * ab_ir5 * rz;
                    if (want_p) {
                        double mdn = m0 * n0 + m1 * n1 + m2 * n2;
                        pv += c_sp * (-mdn * ir3 + 3.0 * ab_ir5);
                    }
                    if (pg == 2) {
                        double w0 = m0 * b + n0 * a;
                        double w1 = m1 * b + n1 * a;
                        double w2 = m2 * b + n2 * a;
                        double t7 = -5.0 * ab * ir7;
                        g00 += c_s * ((w0 * rx + ab) * ir5 + t7 * rx * rx);
                        g01 += c_s * ((w0 * ry) * ir5 + t7 * rx * ry);
                        g02 += c_s * ((w0 * rz) * ir5 + t7 * rx * rz);
                        g10 += c_s * ((w1 * rx) * ir5 + t7 * ry * rx);
                        g11 += c_s * ((w1 * ry + ab) * ir5 + t7 * ry * ry);
                        g12 += c_s * ((w1 * rz) * ir5 + t7 * ry * rz);
                        g20 += c_s * ((w2 * rx) * ir5 + t7 * rz * rx);
                        g21 += c_s * ((w2 * ry) * ir5 + t7 * rz * ry);
                        g22 += c_s * ((w2 * rz + ab) * ir5 + t7 * rz * rz);
                    }
                }
            }
            ux[i] += vx; uy[i] += vy; uz[i] += vz;
            if (want_p) pd[i] += pv;
            if (pg == 2) {
                gd[0 * nt_l + i] += g00; gd[1 * nt_l + i] += g01; gd[2 * nt_l + i] += g02;
                gd[3 * nt_l + i] += g10; gd[4 * nt_l + i] += g11; gd[5 * nt_l + i] += g12;
                gd[6 * nt_l + i] += g20; gd[7 * nt_l + i] += g21; gd[8 * nt_l + i] += g22;
            }
        }
    }
}

void classical_stokes3d_list1_p2p(
    int32_t nd, int32_t has_f, int32_t has_s, int32_t pg, int32_t want_p,
    double visc, int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *forces, const double *doublets, const double *normals,
    double *vel, double *pres, double *grad
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki = l1_offs[b]; ki < l1_offs[b + 1]; ++ki) {
            int32_t sb = l1_boxes[ki];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_stokes3d_range(
                nd, has_f, has_s, pg, want_p, visc,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, tz, sx, sy, sz,
                forces, doublets, normals, vel, pres, grad
            );
        }
    }
}

void classical_stokes3d_direct(
    int32_t nd, int32_t has_f, int32_t has_s, int32_t pg, int32_t want_p,
    double visc, int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *forces, const double *doublets, const double *normals,
    double *vel, double *pres, double *grad
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block, t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_stokes3d_range(
            nd, has_f, has_s, pg, want_p, visc,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, tz, sx, sy, sz,
            forces, doublets, normals, vel, pres, grad
        );
    }
}

/* Fused 3D Maxwell P2P:
 * mode == 0 (physical E, H):
 *   E = i*k*S[J] - grad S[rho_e] - curl S[M]
 *   H = i*k*S[M] - grad S[rho_m] + curl S[J]
 * mode == 1 (emfmm3d parity):
 *   E = curl S[M] + S[J] + grad S[rho_e]
 *   curlE = curl(E), divE = div(E) */
static inline void p2p_maxwell3d_range(
    int32_t mode, int32_t nd,
    int32_t has_j, int32_t has_m, int32_t has_qe, int32_t has_qm,
    int32_t want_e, int32_t want_h_or_curl, int32_t want_div,
    double kr, double ki, double sc,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty, const double *tz,
    const double *sx, const double *sy, const double *sz,
    const double *jr, const double *ji,
    const double *mr, const double *mi,
    const double *qer, const double *qei,
    const double *qmr, const double *qmi,
    double *er, double *ei,
    double *hr, double *hi,
    double *divr, double *divi
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const int32_t is_static = (kr == 0.0 && ki == 0.0) ? 1 : 0;
    const double k2r = kr * kr - ki * ki, k2i = 2.0 * kr * ki;
    /* i*k = -ki + i*kr */
    const double ikr = -ki, iki = kr;

    for (int32_t d = 0; d < nd; ++d) {
        const double *jxr = has_j ? (jr + (int64_t)d * 3 * ns_l) : NULL;
        const double *jyr = has_j ? (jxr + ns_l) : NULL;
        const double *jzr = has_j ? (jxr + 2 * ns_l) : NULL;
        const double *jxi = has_j ? (ji + (int64_t)d * 3 * ns_l) : NULL;
        const double *jyi = has_j ? (jxi + ns_l) : NULL;
        const double *jzi = has_j ? (jxi + 2 * ns_l) : NULL;

        const double *mxr = has_m ? (mr + (int64_t)d * 3 * ns_l) : NULL;
        const double *myr = has_m ? (mxr + ns_l) : NULL;
        const double *mzr = has_m ? (mxr + 2 * ns_l) : NULL;
        const double *mxi = has_m ? (mi + (int64_t)d * 3 * ns_l) : NULL;
        const double *myi = has_m ? (mxi + ns_l) : NULL;
        const double *mzi = has_m ? (mxi + 2 * ns_l) : NULL;

        const double *qerd = has_qe ? (qer + (int64_t)d * ns_l) : NULL;
        const double *qeid = has_qe ? (qei + (int64_t)d * ns_l) : NULL;
        const double *qmrd = has_qm ? (qmr + (int64_t)d * ns_l) : NULL;
        const double *qmid = has_qm ? (qmi + (int64_t)d * ns_l) : NULL;

        double *exr = want_e ? (er + (int64_t)d * 3 * nt_l) : NULL;
        double *eyr = want_e ? (exr + nt_l) : NULL;
        double *ezr = want_e ? (exr + 2 * nt_l) : NULL;
        double *exi = want_e ? (ei + (int64_t)d * 3 * nt_l) : NULL;
        double *eyi = want_e ? (exi + nt_l) : NULL;
        double *ezi = want_e ? (exi + 2 * nt_l) : NULL;

        double *hxr = want_h_or_curl ? (hr + (int64_t)d * 3 * nt_l) : NULL;
        double *hyr = want_h_or_curl ? (hxr + nt_l) : NULL;
        double *hzr = want_h_or_curl ? (hxr + 2 * nt_l) : NULL;
        double *hxi = want_h_or_curl ? (hi + (int64_t)d * 3 * nt_l) : NULL;
        double *hyi = want_h_or_curl ? (hxi + nt_l) : NULL;
        double *hzi = want_h_or_curl ? (hxi + 2 * nt_l) : NULL;

        double *dvr = want_div ? (divr + (int64_t)d * nt_l) : NULL;
        double *dvi = want_div ? (divi + (int64_t)d * nt_l) : NULL;

        if (mode == 1 && !is_static && ki == 0.0 && has_j && has_m && has_qe && want_e && want_h_or_curl && want_div) {
            for (int32_t i = t0; i < t1; ++i) {
                double txi = tx[i], tyi = ty[i], tzi = tz[i];
                double e0r = 0.0, e0i = 0.0, e1r = 0.0, e1i = 0.0, e2r = 0.0, e2i = 0.0;
                double h0r = 0.0, h0i = 0.0, h1r = 0.0, h1i = 0.0, h2r = 0.0, h2i = 0.0;
                double dv_r = 0.0, dv_i = 0.0;
                #pragma omp simd reduction(+:e0r,e0i,e1r,e1i,e2r,e2i,h0r,h0i,h1r,h1i,h2r,h2i,dv_r,dv_i)
                for (int32_t j = s0; j < s1; ++j) {
                    double rx = txi - sx[j], ry = tyi - sy[j], rz = tzi - sz[j];
                    double r2 = rx * rx + ry * ry + rz * rz;
                    double mask = (r2 > 0.0) ? 1.0 : 0.0;
                    double sr2 = (r2 > 0.0) ? r2 : 1.0;
                    double r = sqrt(sr2);
                    double ir = mask / r, ir2 = ir * ir, ir3 = ir2 * ir, ir5 = ir3 * ir2;
                    double krr = kr * r;
                    double sn, cs;
                    fast_sincos_vec(krr, &sn, &cs);
                    double ezr_v = sc * cs, ezi_v = sc * sn;
                    double a0r = ezr_v * ir, a0i = ezi_v * ir;
                    double wi = -krr;
                    double a1r = -(ezr_v - wi * ezi_v) * ir3;
                    double a1i = -(ezi_v + wi * ezr_v) * ir3;
                    double p2r = 3.0 - krr * krr, p2i = 3.0 * wi;
                    double a2r = (p2r * ezr_v - p2i * ezi_v) * ir5;
                    double a2i = (p2r * ezi_v + p2i * ezr_v) * ir5;

                    double j0r = jxr[j], j0i = jxi[j];
                    double j1r = jyr[j], j1i = jyi[j];
                    double j2r = jzr[j], j2i = jzi[j];
                    e0r += a0r * j0r - a0i * j0i; e0i += a0r * j0i + a0i * j0r;
                    e1r += a0r * j1r - a0i * j1i; e1i += a0r * j1i + a0i * j1r;
                    e2r += a0r * j2r - a0i * j2i; e2i += a0r * j2i + a0i * j2r;
                    double jcxr = ry * j2r - rz * j1r, jcxi = ry * j2i - rz * j1i;
                    double jcyr = rz * j0r - rx * j2r, jcyi = rz * j0i - rx * j2i;
                    double jczr = rx * j1r - ry * j0r, jczi = rx * j1i - ry * j0i;
                    h0r += a1r * jcxr - a1i * jcxi; h0i += a1r * jcxi + a1i * jcxr;
                    h1r += a1r * jcyr - a1i * jcyi; h1i += a1r * jcyi + a1i * jcyr;
                    h2r += a1r * jczr - a1i * jczi; h2i += a1r * jczi + a1i * jczr;
                    double rjr = rx * j0r + ry * j1r + rz * j2r;
                    double rji = rx * j0i + ry * j1i + rz * j2i;
                    dv_r += a1r * rjr - a1i * rji;
                    dv_i += a1r * rji + a1i * rjr;

                    double m0r = mxr[j], m0i = mxi[j];
                    double m1r = myr[j], m1i = myi[j];
                    double m2r = mzr[j], m2i = mzi[j];
                    double mcxr = ry * m2r - rz * m1r, mcxi = ry * m2i - rz * m1i;
                    double mcyr = rz * m0r - rx * m2r, mcyi = rz * m0i - rx * m2i;
                    double mczr = rx * m1r - ry * m0r, mczi = rx * m1i - ry * m0i;
                    e0r += a1r * mcxr - a1i * mcxi; e0i += a1r * mcxi + a1i * mcxr;
                    e1r += a1r * mcyr - a1i * mcyi; e1i += a1r * mcyi + a1i * mcyr;
                    e2r += a1r * mczr - a1i * mczi; e2i += a1r * mczi + a1i * mczr;
                    double br = a1r + k2r * a0r, bi = a1i + k2r * a0i;
                    double rmr = rx * m0r + ry * m1r + rz * m2r;
                    double rmi = rx * m0i + ry * m1i + rz * m2i;
                    double a2rmr = a2r * rmr - a2i * rmi;
                    double a2rmi = a2r * rmi + a2i * rmr;
                    h0r += (br * m0r - bi * m0i) + a2rmr * rx;
                    h0i += (br * m0i + bi * m0r) + a2rmi * rx;
                    h1r += (br * m1r - bi * m1i) + a2rmr * ry;
                    h1i += (br * m1i + bi * m1r) + a2rmi * ry;
                    h2r += (br * m2r - bi * m2i) + a2rmr * rz;
                    h2i += (br * m2i + bi * m2r) + a2rmi * rz;

                    double qr_v = qerd[j], qi_v = qeid[j];
                    double f_r = a1r * qr_v - a1i * qi_v;
                    double f_i = a1r * qi_v + a1i * qr_v;
                    e0r += f_r * rx; e0i += f_i * rx;
                    e1r += f_r * ry; e1i += f_i * ry;
                    e2r += f_r * rz; e2i += f_i * rz;
                    double qa0r = a0r * qr_v - a0i * qi_v;
                    double qa0i = a0r * qi_v + a0i * qr_v;
                    dv_r -= k2r * qa0r;
                    dv_i -= k2r * qa0i;
                }
                exr[i] += e0r; exi[i] += e0i;
                eyr[i] += e1r; eyi[i] += e1i;
                ezr[i] += e2r; ezi[i] += e2i;
                hxr[i] += h0r; hxi[i] += h0i;
                hyr[i] += h1r; hyi[i] += h1i;
                hzr[i] += h2r; hzi[i] += h2i;
                dvr[i] += dv_r; dvi[i] += dv_i;
            }
            continue;
        }

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i], tzi = tz[i];
            double e0r = 0.0, e0i = 0.0, e1r = 0.0, e1i = 0.0, e2r = 0.0, e2i = 0.0;
            double h0r = 0.0, h0i = 0.0, h1r = 0.0, h1i = 0.0, h2r = 0.0, h2i = 0.0;
            double dv_r = 0.0, dv_i = 0.0;

            for (int32_t j = s0; j < s1; ++j) {
                double rx = txi - sx[j], ry = tyi - sy[j], rz = tzi - sz[j];
                double r2 = rx * rx + ry * ry + rz * rz;
                if (r2 == 0.0) continue;
                double r = sqrt(r2);
                double ir = 1.0 / r, ir2 = ir * ir, ir3 = ir2 * ir, ir5 = ir3 * ir2;
                double a0r, a0i, a1r, a1i, a2r, a2i;
                if (is_static) {
                    a0r = sc * ir; a0i = 0.0;
                    a1r = -sc * ir3; a1i = 0.0;
                    a2r = 3.0 * sc * ir5; a2i = 0.0;
                } else {
                    double wr = ki * r, wi = -kr * r;
                    double em = (ki == 0.0) ? sc : (sc * exp(-wr));
                    double sn, cs;
                    fast_sincos_vec(kr * r, &sn, &cs);
                    double ezr_v = em * cs, ezi_v = em * sn;
                    a0r = ezr_v * ir; a0i = ezi_v * ir;
                    double p1r = 1.0 + wr, p1i = wi;
                    a1r = -(p1r * ezr_v - p1i * ezi_v) * ir3;
                    a1i = -(p1r * ezi_v + p1i * ezr_v) * ir3;
                    double w2r = wr * wr - wi * wi, w2i = 2.0 * wr * wi;
                    double p2r = 3.0 + 3.0 * wr + w2r, p2i = 3.0 * wi + w2i;
                    a2r = (p2r * ezr_v - p2i * ezi_v) * ir5;
                    a2i = (p2r * ezi_v + p2i * ezr_v) * ir5;
                }

                if (mode == 0) {
                    /* Physical (E, H) */
                    double ika0r = ikr * a0r - iki * a0i;
                    double ika0i = ikr * a0i + iki * a0r;
                    if (has_j) {
                        double j0r = jxr[j], j0i = jxi[j];
                        double j1r = jyr[j], j1i = jyi[j];
                        double j2r = jzr[j], j2i = jzi[j];
                        if (want_e && !is_static) {
                            e0r += ika0r * j0r - ika0i * j0i; e0i += ika0r * j0i + ika0i * j0r;
                            e1r += ika0r * j1r - ika0i * j1i; e1i += ika0r * j1i + ika0i * j1r;
                            e2r += ika0r * j2r - ika0i * j2i; e2i += ika0r * j2i + ika0i * j2r;
                        }
                        if (want_h_or_curl) {
                            /* + A1 * (r x J) */
                            double cxr = ry * j2r - rz * j1r, cxi = ry * j2i - rz * j1i;
                            double cyr = rz * j0r - rx * j2r, cyi = rz * j0i - rx * j2i;
                            double czr = rx * j1r - ry * j0r, czi = rx * j1i - ry * j0i;
                            h0r += a1r * cxr - a1i * cxi; h0i += a1r * cxi + a1i * cxr;
                            h1r += a1r * cyr - a1i * cyi; h1i += a1r * cyi + a1i * cyr;
                            h2r += a1r * czr - a1i * czi; h2i += a1r * czi + a1i * czr;
                        }
                    }
                    if (has_m) {
                        double m0r = mxr[j], m0i = mxi[j];
                        double m1r = myr[j], m1i = myi[j];
                        double m2r = mzr[j], m2i = mzi[j];
                        if (want_e) {
                            /* - A1 * (r x M) */
                            double cxr = ry * m2r - rz * m1r, cxi = ry * m2i - rz * m1i;
                            double cyr = rz * m0r - rx * m2r, cyi = rz * m0i - rx * m2i;
                            double czr = rx * m1r - ry * m0r, czi = rx * m1i - ry * m0i;
                            e0r -= a1r * cxr - a1i * cxi; e0i -= a1r * cxi + a1i * cxr;
                            e1r -= a1r * cyr - a1i * cyi; e1i -= a1r * cyi + a1i * cyr;
                            e2r -= a1r * czr - a1i * czi; e2i -= a1r * czi + a1i * czr;
                        }
                        if (want_h_or_curl && !is_static) {
                            h0r += ika0r * m0r - ika0i * m0i; h0i += ika0r * m0i + ika0i * m0r;
                            h1r += ika0r * m1r - ika0i * m1i; h1i += ika0r * m1i + ika0i * m1r;
                            h2r += ika0r * m2r - ika0i * m2i; h2i += ika0r * m2i + ika0i * m2r;
                        }
                    }
                    if (has_qe && want_e) {
                        double qr_v = qerd[j], qi_v = qeid[j];
                        double f_r = a1r * qr_v - a1i * qi_v;
                        double f_i = a1r * qi_v + a1i * qr_v;
                        e0r -= f_r * rx; e0i -= f_i * rx;
                        e1r -= f_r * ry; e1i -= f_i * ry;
                        e2r -= f_r * rz; e2i -= f_i * rz;
                    }
                    if (has_qm && want_h_or_curl) {
                        double qr_v = qmrd[j], qi_v = qmid[j];
                        double f_r = a1r * qr_v - a1i * qi_v;
                        double f_i = a1r * qi_v + a1i * qr_v;
                        h0r -= f_r * rx; h0i -= f_i * rx;
                        h1r -= f_r * ry; h1i -= f_i * ry;
                        h2r -= f_r * rz; h2i -= f_i * rz;
                    }
                } else {
                    /* FMM3D emfmm3d mode: E = curl S[M] + S[J] + grad S[qe] */
                    if (has_j) {
                        double j0r = jxr[j], j0i = jxi[j];
                        double j1r = jyr[j], j1i = jyi[j];
                        double j2r = jzr[j], j2i = jzi[j];
                        if (want_e) {
                            e0r += a0r * j0r - a0i * j0i; e0i += a0r * j0i + a0i * j0r;
                            e1r += a0r * j1r - a0i * j1i; e1i += a0r * j1i + a0i * j1r;
                            e2r += a0r * j2r - a0i * j2i; e2i += a0r * j2i + a0i * j2r;
                        }
                        if (want_h_or_curl) {
                            double cxr = ry * j2r - rz * j1r, cxi = ry * j2i - rz * j1i;
                            double cyr = rz * j0r - rx * j2r, cyi = rz * j0i - rx * j2i;
                            double czr = rx * j1r - ry * j0r, czi = rx * j1i - ry * j0i;
                            h0r += a1r * cxr - a1i * cxi; h0i += a1r * cxi + a1i * cxr;
                            h1r += a1r * cyr - a1i * cyi; h1i += a1r * cyi + a1i * cyr;
                            h2r += a1r * czr - a1i * czi; h2i += a1r * czi + a1i * czr;
                        }
                        if (want_div) {
                            double rjr = rx * j0r + ry * j1r + rz * j2r;
                            double rji = rx * j0i + ry * j1i + rz * j2i;
                            dv_r += a1r * rjr - a1i * rji;
                            dv_i += a1r * rji + a1i * rjr;
                        }
                    }
                    if (has_m) {
                        double m0r = mxr[j], m0i = mxi[j];
                        double m1r = myr[j], m1i = myi[j];
                        double m2r = mzr[j], m2i = mzi[j];
                        if (want_e) {
                            double cxr = ry * m2r - rz * m1r, cxi = ry * m2i - rz * m1i;
                            double cyr = rz * m0r - rx * m2r, cyi = rz * m0i - rx * m2i;
                            double czr = rx * m1r - ry * m0r, czi = rx * m1i - ry * m0i;
                            e0r += a1r * cxr - a1i * cxi; e0i += a1r * cxi + a1i * cxr;
                            e1r += a1r * cyr - a1i * cyi; e1i += a1r * cyi + a1i * cyr;
                            e2r += a1r * czr - a1i * czi; e2i += a1r * czi + a1i * czr;
                        }
                        if (want_h_or_curl) {
                            /* (A1 + k^2 A0) M + A2 (r.M) r */
                            double br = a1r + (k2r * a0r - k2i * a0i);
                            double bi = a1i + (k2r * a0i + k2i * a0r);
                            double rmr = rx * m0r + ry * m1r + rz * m2r;
                            double rmi = rx * m0i + ry * m1i + rz * m2i;
                            double a2rmr = a2r * rmr - a2i * rmi;
                            double a2rmi = a2r * rmi + a2i * rmr;
                            h0r += (br * m0r - bi * m0i) + a2rmr * rx;
                            h0i += (br * m0i + bi * m0r) + a2rmi * rx;
                            h1r += (br * m1r - bi * m1i) + a2rmr * ry;
                            h1i += (br * m1i + bi * m1r) + a2rmi * ry;
                            h2r += (br * m2r - bi * m2i) + a2rmr * rz;
                            h2i += (br * m2i + bi * m2r) + a2rmi * rz;
                        }
                    }
                    if (has_qe) {
                        double qr_v = qerd[j], qi_v = qeid[j];
                        if (want_e) {
                            double f_r = a1r * qr_v - a1i * qi_v;
                            double f_i = a1r * qi_v + a1i * qr_v;
                            e0r += f_r * rx; e0i += f_i * rx;
                            e1r += f_r * ry; e1i += f_i * ry;
                            e2r += f_r * rz; e2i += f_i * rz;
                        }
                        if (want_div && !is_static) {
                            double k2a0r = k2r * a0r - k2i * a0i;
                            double k2a0i = k2r * a0i + k2i * a0r;
                            dv_r -= k2a0r * qr_v - k2a0i * qi_v;
                            dv_i -= k2a0r * qi_v + k2a0i * qr_v;
                        }
                    }
                }
            }
            if (want_e) {
                exr[i] += e0r; exi[i] += e0i;
                eyr[i] += e1r; eyi[i] += e1i;
                ezr[i] += e2r; ezi[i] += e2i;
            }
            if (want_h_or_curl) {
                hxr[i] += h0r; hxi[i] += h0i;
                hyr[i] += h1r; hyi[i] += h1i;
                hzr[i] += h2r; hzi[i] += h2i;
            }
            if (want_div) {
                dvr[i] += dv_r; dvi[i] += dv_i;
            }
        }
    }
}

void classical_maxwell3d_list1_p2p(
    int32_t mode, int32_t nd,
    int32_t has_j, int32_t has_m, int32_t has_qe, int32_t has_qm,
    int32_t want_e, int32_t want_h_or_curl, int32_t want_div,
    double kr, double ki, double sc,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *jr, const double *ji, const double *mr, const double *mi,
    const double *qer, const double *qei, const double *qmr, const double *qmi,
    double *er, double *ei, double *hr, double *hi, double *divr, double *divi
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki_i = l1_offs[b]; ki_i < l1_offs[b + 1]; ++ki_i) {
            int32_t sb = l1_boxes[ki_i];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_maxwell3d_range(
                mode, nd, has_j, has_m, has_qe, has_qm,
                want_e, want_h_or_curl, want_div, kr, ki, sc,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, tz, sx, sy, sz,
                jr, ji, mr, mi, qer, qei, qmr, qmi, er, ei, hr, hi, divr, divi
            );
        }
    }
}

void classical_maxwell3d_direct(
    int32_t mode, int32_t nd,
    int32_t has_j, int32_t has_m, int32_t has_qe, int32_t has_qm,
    int32_t want_e, int32_t want_h_or_curl, int32_t want_div,
    double kr, double ki, double sc, int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *sz,
    const double *tx, const double *ty, const double *tz,
    const double *jr, const double *ji, const double *mr, const double *mi,
    const double *qer, const double *qei, const double *qmr, const double *qmi,
    double *er, double *ei, double *hr, double *hi, double *divr, double *divi
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block, t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_maxwell3d_range(
            mode, nd, has_j, has_m, has_qe, has_qm,
            want_e, want_h_or_curl, want_div, kr, ki, sc,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, tz, sx, sy, sz,
            jr, ji, mr, mi, qer, qei, qmr, qmi, er, ei, hr, hi, divr, divi
        );
    }
}

/* Fused 2D Stokes P2P (Stokeslet + Stresslet -> vel, pressure, grad_u) */
static inline void p2p_stokes2d_range(
    int32_t nd, int32_t has_f, int32_t has_s, int32_t pg, int32_t want_p,
    double visc, double scale,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty, const double *sx, const double *sy,
    const double *forces, const double *doublets, const double *normals,
    double *vel, double *pres, double *grad
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double c_f = 0.5 * scale / visc;
    const double c_fp = scale;
    const double c_s = -2.0 * scale;
    const double c_sp = 2.0 * scale * visc;

    for (int32_t d = 0; d < nd; ++d) {
        const double *fx = has_f ? (forces + (int64_t)d * 2 * ns_l) : NULL;
        const double *fy = has_f ? (fx + ns_l) : NULL;
        const double *mx = has_s ? (doublets + (int64_t)d * 2 * ns_l) : NULL;
        const double *my = has_s ? (mx + ns_l) : NULL;
        const double *nx = has_s ? (normals + (int64_t)d * 2 * ns_l) : NULL;
        const double *ny = has_s ? (nx + ns_l) : NULL;

        double *ux = vel + (int64_t)d * 2 * nt_l;
        double *uy = ux + nt_l;
        double *pd = want_p ? (pres + (int64_t)d * nt_l) : NULL;
        double *gd = (pg == 2) ? (grad + (int64_t)d * 4 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i];
            double vx = 0.0, vy = 0.0, pv = 0.0;
            double g00 = 0.0, g01 = 0.0, g10 = 0.0, g11 = 0.0;

            for (int32_t j = s0; j < s1; ++j) {
                double rx = txi - sx[j], ry = tyi - sy[j];
                double r2 = rx * rx + ry * ry;
                if (r2 == 0.0) continue;
                double ir2 = 1.0 / r2, ir4 = ir2 * ir2, ir6 = ir4 * ir2;
                if (has_f) {
                    double s0v = fx[j], s1v = fy[j];
                    double rdots = rx * s0v + ry * s1v;
                    double logr = 0.5 * log(r2);
                    vx += c_f * (-s0v * logr + rdots * rx * ir2);
                    vy += c_f * (-s1v * logr + rdots * ry * ir2);
                    if (want_p) pv += c_fp * rdots * ir2;
                    if (pg == 2) {
                        double t4 = -2.0 * rdots * ir4;
                        g00 += c_f * (rdots * ir2 + t4 * rx * rx);
                        g01 += c_f * ((-s1v * rx + s0v * ry) * ir2 + t4 * rx * ry);
                        g10 += c_f * ((-s0v * ry + s1v * rx) * ir2 + t4 * ry * rx);
                        g11 += c_f * (rdots * ir2 + t4 * ry * ry);
                    }
                }
                if (has_s) {
                    double m0 = mx[j], m1 = my[j], n0 = nx[j], n1 = ny[j];
                    double a = rx * m0 + ry * m1;
                    double b = rx * n0 + ry * n1;
                    double ab = a * b;
                    double ab_ir4 = ab * ir4;
                    vx += c_s * ab_ir4 * rx;
                    vy += c_s * ab_ir4 * ry;
                    if (want_p) {
                        double mdn = m0 * n0 + m1 * n1;
                        pv += c_sp * (mdn * ir2 - 2.0 * ab_ir4);
                    }
                    if (pg == 2) {
                        double w0 = m0 * b + n0 * a;
                        double w1 = m1 * b + n1 * a;
                        double t6 = -4.0 * ab * ir6;
                        g00 += c_s * ((w0 * rx + ab) * ir4 + t6 * rx * rx);
                        g01 += c_s * ((w0 * ry) * ir4 + t6 * rx * ry);
                        g10 += c_s * ((w1 * rx) * ir4 + t6 * ry * rx);
                        g11 += c_s * ((w1 * ry + ab) * ir4 + t6 * ry * ry);
                    }
                }
            }
            ux[i] += vx; uy[i] += vy;
            if (want_p) pd[i] += pv;
            if (pg == 2) {
                gd[0 * nt_l + i] += g00; gd[1 * nt_l + i] += g01;
                gd[2 * nt_l + i] += g10; gd[3 * nt_l + i] += g11;
            }
        }
    }
}

void classical_stokes2d_list1_p2p(
    int32_t nd, int32_t has_f, int32_t has_s, int32_t pg, int32_t want_p,
    double visc, double scale, int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *forces, const double *doublets, const double *normals,
    double *vel, double *pres, double *grad
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki = l1_offs[b]; ki < l1_offs[b + 1]; ++ki) {
            int32_t sb = l1_boxes[ki];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_stokes2d_range(
                nd, has_f, has_s, pg, want_p, visc, scale,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, sx, sy,
                forces, doublets, normals, vel, pres, grad
            );
        }
    }
}

void classical_stokes2d_direct(
    int32_t nd, int32_t has_f, int32_t has_s, int32_t pg, int32_t want_p,
    double visc, double scale, int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *forces, const double *doublets, const double *normals,
    double *vel, double *pres, double *grad
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block, t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_stokes2d_range(
            nd, has_f, has_s, pg, want_p, visc, scale,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, sx, sy,
            forces, doublets, normals, vel, pres, grad
        );
    }
}

/* Fused 2D Scalar Biharmonic P2P: B(r) = scale * r^2 log r + dipoles */
static inline void p2p_bh2d_scalar_range(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg,
    int32_t include_dip_lin, double scale,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty, const double *sx, const double *sy,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    const double dip_c = include_dip_lin ? 1.0 : 0.0;
    for (int32_t d = 0; d < nd; ++d) {
        const double *qd = has_chg ? (q + (int64_t)d * ns_l) : NULL;
        const double *dpx = has_dip ? (dip + (int64_t)d * 2 * ns_l) : NULL;
        const double *dpy = has_dip ? (dpx + ns_l) : NULL;
        double *pd = pot + (int64_t)d * nt_l;
        double *gxd = (pg >= 2) ? (grad + (int64_t)d * 2 * nt_l) : NULL;
        double *gyd = (pg >= 2) ? (gxd + nt_l) : NULL;
        double *hxxd = (pg == 3) ? (hess + (int64_t)d * 3 * nt_l) : NULL;
        double *hxyd = (pg == 3) ? (hxxd + nt_l) : NULL;
        double *hyyd = (pg == 3) ? (hxxd + 2 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i];
            double up = 0.0, gx = 0.0, gy = 0.0, hxx = 0.0, hxy = 0.0, hyy = 0.0;
            for (int32_t j = s0; j < s1; ++j) {
                double dx = txi - sx[j], dy = tyi - sy[j];
                double r2 = dx * dx + dy * dy;
                if (r2 == 0.0) {
                    if (!include_dip_lin && has_dip && pg >= 2) {
                        gx += dpx[j];
                        gy += dpy[j];
                    }
                    continue;
                }
                double lr = 0.5 * log(r2);
                double ir2 = 1.0 / r2;
                double a0 = r2 * lr;
                double a1 = 2.0 * lr + 1.0;
                double a1_d = 2.0 * lr + dip_c;
                double a2 = 2.0 * ir2;
                double a3 = -4.0 * ir2 * ir2;
                if (has_chg) {
                    double qj = qd[j];
                    up += qj * a0;
                    if (pg >= 2) { gx += qj * a1 * dx; gy += qj * a1 * dy; }
                    if (pg == 3) {
                        hxx += qj * (a1 + a2 * dx * dx);
                        hxy += qj * (a2 * dx * dy);
                        hyy += qj * (a1 + a2 * dy * dy);
                    }
                }
                if (has_dip) {
                    double px = dpx[j], py = dpy[j];
                    double al = px * dx + py * dy;
                    up -= a1_d * al;
                    if (pg >= 2) {
                        gx -= a1_d * px + a2 * al * dx;
                        gy -= a1_d * py + a2 * al * dy;
                    }
                    if (pg == 3) {
                        hxx -= a2 * (al + 2.0 * px * dx) + a3 * al * dx * dx;
                        hxy -= a2 * (px * dy + py * dx) + a3 * al * dx * dy;
                        hyy -= a2 * (al + 2.0 * py * dy) + a3 * al * dy * dy;
                    }
                }
            }
            pd[i] += scale * up;
            if (pg >= 2) { gxd[i] += scale * gx; gyd[i] += scale * gy; }
            if (pg == 3) {
                hxxd[i] += scale * hxx; hxyd[i] += scale * hxy; hyyd[i] += scale * hyy;
            }
        }
    }
}

void classical_biharmonic2d_list1_p2p(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg, double scale,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki = l1_offs[b]; ki < l1_offs[b + 1]; ++ki) {
            int32_t sb = l1_boxes[ki];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_bh2d_scalar_range(
                nd, has_chg, has_dip, pg, 0, scale,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, sx, sy, q, dip, pot, grad, hess
            );
        }
    }
}

void classical_biharmonic2d_direct(
    int32_t nd, int32_t has_chg, int32_t has_dip, int32_t pg, double scale,
    int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *q, const double *dip,
    double *pot, double *grad, double *hess
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block, t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_bh2d_scalar_range(
            nd, has_chg, has_dip, pg, 1, scale,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, sx, sy, q, dip, pot, grad, hess
        );
    }
}

/* Fused 2D Goursat Biharmonic P2P (FMM2D bhfmm2d parity + Hessian!) */
static inline void p2p_bh2d_goursat_range(
    int32_t nd, int32_t has_c1, int32_t has_c2,
    int32_t has_d1, int32_t has_d2, int32_t has_d3, int32_t pg,
    int32_t t0, int32_t t1, int32_t s0, int32_t s1,
    int32_t n_src, int32_t n_tgt,
    const double *tx, const double *ty, const double *sx, const double *sy,
    const double *c1r, const double *c1i, const double *c2r, const double *c2i,
    const double *d1r, const double *d1i, const double *d2r, const double *d2i,
    const double *d3r, const double *d3i,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int64_t ns_l = (int64_t)n_src;
    const int64_t nt_l = (int64_t)n_tgt;
    for (int32_t d = 0; d < nd; ++d) {
        int64_t s_off = (int64_t)d * ns_l;
        double *prd = pr + (int64_t)d * nt_l, *pid = pi + (int64_t)d * nt_l;
        double *grd = (pg >= 2) ? (gr + (int64_t)d * 3 * nt_l) : NULL;
        double *gid = (pg >= 2) ? (gi + (int64_t)d * 3 * nt_l) : NULL;
        double *hrd = (pg == 3) ? (hr + (int64_t)d * 3 * nt_l) : NULL;
        double *hid = (pg == 3) ? (hi + (int64_t)d * 3 * nt_l) : NULL;

        for (int32_t i = t0; i < t1; ++i) {
            double txi = tx[i], tyi = ty[i];
            double vr = 0.0, vi = 0.0;
            double g0r = 0.0, g0i = 0.0, g1r = 0.0, g1i = 0.0, g2r = 0.0, g2i = 0.0;
            double zzr = 0.0, zzi = 0.0, zbr = 0.0, zbi = 0.0, bbr = 0.0, bbi = 0.0;

            for (int32_t j = s0; j < s1; ++j) {
                double dx = txi - sx[j], dy = tyi - sy[j];
                double r2 = dx * dx + dy * dy;
                if (r2 == 0.0) continue;
                /* z = dx + i*dy, z1 = 1/z = (dx - i*dy)/r2, zb1 = 1/zbar = (dx + i*dy)/r2 */
                double z1r = dx / r2, z1i = -dy / r2;
                double zb1r = z1r, zb1i = -z1i;
                double z2r = z1r * z1r - z1i * z1i, z2i = 2.0 * z1r * z1i;
                double zb2r = z2r, zb2i = -z2i;
                double z3r = z2r * z1r - z2i * z1i, z3i = z2r * z1i + z2i * z1r;
                double zb3r = z3r, zb3i = -z3i;
                double zb4r = zb2r * zb2r - zb2i * zb2i, zb4i = 2.0 * zb2r * zb2i;
                /* z / zbar = z * zb1 */
                double z_zb1r = dx * zb1r - dy * zb1i, z_zb1i = dx * zb1i + dy * zb1r;
                double z_zb2r = dx * zb2r - dy * zb2i, z_zb2i = dx * zb2i + dy * zb2r;
                double z_zb3r = dx * zb3r - dy * zb3i, z_zb3i = dx * zb3i + dy * zb3r;
                double z_zb4r = dx * zb4r - dy * zb4i, z_zb4i = dx * zb4i + dy * zb4r;

                if (has_c1) {
                    double a = c1r[s_off + j], b = c1i[s_off + j];
                    double two_lr = log(r2);
                    vr += a * two_lr; vi += b * two_lr;
                    if (pg >= 2) {
                        g0r += a * z1r - b * z1i; g0i += a * z1i + b * z1r;
                        g2r += a * zb1r - b * zb1i; g2i += a * zb1i + b * zb1r;
                    }
                    if (pg == 3) {
                        zzr -= a * z2r - b * z2i; zzi -= a * z2i + b * z2r;
                        bbr -= a * zb2r - b * zb2i; bbi -= a * zb2i + b * zb2r;
                    }
                }
                if (has_c2) {
                    double a = c2r[s_off + j], b = c2i[s_off + j];
                    vr += a * z_zb1r - b * z_zb1i; vi += a * z_zb1i + b * z_zb1r;
                    if (pg >= 2) {
                        g1r += a * zb1r - b * zb1i; g1i += a * zb1i + b * zb1r;
                        g2r -= a * z_zb2r - b * z_zb2i; g2i -= a * z_zb2i + b * z_zb2r;
                    }
                    if (pg == 3) {
                        zbr -= a * zb2r - b * zb2i; zbi -= a * zb2i + b * zb2r;
                        bbr += 2.0 * (a * z_zb3r - b * z_zb3i);
                        bbi += 2.0 * (a * z_zb3i + b * z_zb3r);
                    }
                }
                if (has_d1) {
                    double a = d1r[s_off + j], b = d1i[s_off + j];
                    vr += a * z1r - b * z1i; vi += a * z1i + b * z1r;
                    if (pg >= 2) {
                        g0r -= a * z2r - b * z2i; g0i -= a * z2i + b * z2r;
                    }
                    if (pg == 3) {
                        zzr += 2.0 * (a * z3r - b * z3i); zzi += 2.0 * (a * z3i + b * z3r);
                    }
                }
                if (has_d2) {
                    double a = d2r[s_off + j], b = d2i[s_off + j];
                    vr += a * z_zb2r - b * z_zb2i; vi += a * z_zb2i + b * z_zb2r;
                    if (pg >= 2) {
                        g1r += a * zb2r - b * zb2i; g1i += a * zb2i + b * zb2r;
                        g2r -= 2.0 * (a * z_zb3r - b * z_zb3i);
                        g2i -= 2.0 * (a * z_zb3i + b * z_zb3r);
                    }
                    if (pg == 3) {
                        zbr -= 2.0 * (a * zb3r - b * zb3i);
                        zbi -= 2.0 * (a * zb3i + b * zb3r);
                        bbr += 6.0 * (a * z_zb4r - b * z_zb4i);
                        bbi += 6.0 * (a * z_zb4i + b * z_zb4r);
                    }
                }
                if (has_d3) {
                    double a = d3r[s_off + j], b = d3i[s_off + j];
                    vr += a * zb1r - b * zb1i; vi += a * zb1i + b * zb1r;
                    if (pg >= 2) {
                        g2r -= a * zb2r - b * zb2i; g2i -= a * zb2i + b * zb2r;
                    }
                    if (pg == 3) {
                        bbr += 2.0 * (a * zb3r - b * zb3i);
                        bbi += 2.0 * (a * zb3i + b * zb3r);
                    }
                }
            }
            prd[i] += vr; pid[i] += vi;
            if (pg >= 2) {
                grd[0 * nt_l + i] += g0r; gid[0 * nt_l + i] += g0i;
                grd[1 * nt_l + i] += g1r; gid[1 * nt_l + i] += g1i;
                grd[2 * nt_l + i] += g2r; gid[2 * nt_l + i] += g2i;
            }
            if (pg == 3) {
                /* v_xx = zz + 2*zb + bb, v_yy = -zz + 2*zb - bb, v_xy = i*(zz - bb) */
                hrd[0 * nt_l + i] += zzr + 2.0 * zbr + bbr;
                hid[0 * nt_l + i] += zzi + 2.0 * zbi + bbi;
                hrd[1 * nt_l + i] += -(zzi - bbi);
                hid[1 * nt_l + i] += (zzr - bbr);
                hrd[2 * nt_l + i] += -zzr + 2.0 * zbr - bbr;
                hid[2 * nt_l + i] += -zzi + 2.0 * zbi - bbi;
            }
        }
    }
}

void classical_bh2d_goursat_list1_p2p(
    int32_t nd, int32_t has_c1, int32_t has_c2,
    int32_t has_d1, int32_t has_d2, int32_t has_d3, int32_t pg,
    int32_t n_leaves, int32_t n_src, int32_t n_tgt,
    const int32_t *leaf_boxes,
    const int32_t *src_start, const int32_t *src_end,
    const int32_t *tgt_start, const int32_t *tgt_end,
    const int32_t *l1_offs, const int32_t *l1_boxes,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *c1r, const double *c1i, const double *c2r, const double *c2i,
    const double *d1r, const double *d1i, const double *d2r, const double *d2i,
    const double *d3r, const double *d3i,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    #pragma omp parallel for schedule(dynamic, 4)
    for (int32_t li = 0; li < n_leaves; ++li) {
        int32_t b = leaf_boxes[li];
        int32_t t0 = tgt_start[b], t1 = tgt_end[b];
        if (t1 <= t0) continue;
        for (int32_t ki = l1_offs[b]; ki < l1_offs[b + 1]; ++ki) {
            int32_t sb = l1_boxes[ki];
            int32_t s0 = src_start[sb], s1 = src_end[sb];
            if (s1 <= s0) continue;
            p2p_bh2d_goursat_range(
                nd, has_c1, has_c2, has_d1, has_d2, has_d3, pg,
                t0, t1, s0, s1, n_src, n_tgt, tx, ty, sx, sy,
                c1r, c1i, c2r, c2i, d1r, d1i, d2r, d2i, d3r, d3i,
                pr, pi, gr, gi, hr, hi
            );
        }
    }
}

void classical_bh2d_goursat_direct(
    int32_t nd, int32_t has_c1, int32_t has_c2,
    int32_t has_d1, int32_t has_d2, int32_t has_d3, int32_t pg,
    int32_t n_src, int32_t n_tgt,
    const double *sx, const double *sy, const double *tx, const double *ty,
    const double *c1r, const double *c1i, const double *c2r, const double *c2i,
    const double *d1r, const double *d1i, const double *d2r, const double *d2i,
    const double *d3r, const double *d3i,
    double *pr, double *pi, double *gr, double *gi, double *hr, double *hi
) {
    const int32_t block = 64;
    const int32_t n_blk = (n_tgt + block - 1) / block;
    #pragma omp parallel for schedule(dynamic, 1)
    for (int32_t bi = 0; bi < n_blk; ++bi) {
        int32_t t0 = bi * block, t1 = t0 + block;
        if (t1 > n_tgt) t1 = n_tgt;
        p2p_bh2d_goursat_range(
            nd, has_c1, has_c2, has_d1, has_d2, has_d3, pg,
            t0, t1, 0, n_src, n_src, n_tgt, tx, ty, sx, sy,
            c1r, c1i, c2r, c2i, d1r, d1i, d2r, d2i, d3r, d3i,
            pr, pi, gr, gi, hr, hi
        );
    }
}
"""


# ---------------------------------------------------------------------------
# 4. Private 0o700 Compiler Cache & C Library Loader
# ---------------------------------------------------------------------------

_C_LIB_LOCK = threading.Lock()
_C_LIB_CACHE: list[ctypes.CDLL | None] = [None]


def _classical_cache_dir() -> Path:
    """Return private ``0o700`` disk cache dir for classical kernels C library."""
    override = os.environ.get("VOLUMENTIAL_NATIVE_C_CACHE_DIR")
    if override:
        target = Path(override) / "classical_kernels_native"
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        return target
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else (Path.home() / ".cache")
    try:
        target = base / "volumential" / "classical_kernels_native"
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        return target
    except OSError:
        uid = os.getuid() if hasattr(os, "getuid") else 0
        target = (
            Path(tempfile.gettempdir())
            / f"volumential_classical_kernels_native_{uid}"
        )
        target.mkdir(parents=True, exist_ok=True, mode=0o700)
        return target


def classical_kernels_c_available() -> bool:
    """Return ``True`` when a working C99 compiler is available."""
    return adaptive_native_c_available()


def _get_classical_clib() -> ctypes.CDLL:
    """Compile (or load cached) C99+OpenMP classical kernels shared library."""
    cached = _C_LIB_CACHE[0]
    if cached is not None:
        return cached
    with _C_LIB_LOCK:
        cached = _C_LIB_CACHE[0]
        if cached is not None:
            return cached
        ok, cc_path, has_omp, has_native = _probe_compiler()
        if not ok or cc_path is None:
            raise RuntimeError("No working C99 compiler found for classical kernels")

        c_flags = [
            "-O3",
            "-std=c99",
            "-fPIC",
            "-shared",
            "-ffp-contract=fast",
            "-fno-math-errno",
            "-fno-trapping-math",
        ]
        if has_native:
            c_flags.append("-march=native")
        if has_omp:
            c_flags.append("-fopenmp")

        key_src = (
            _CLASSICAL_C_SOURCE
            + f"\n// cc={cc_path} flags={' '.join(c_flags)} isa={_cpu_isa_tag()}\n"
        )
        digest = hashlib.sha256(key_src.encode("utf-8")).hexdigest()[:24]
        cdir = _classical_cache_dir()
        so_path = cdir / f"libclassical_kernels_{digest}.so"

        if not so_path.exists():
            fd_c, tmp_c = tempfile.mkstemp(prefix="ck_", suffix=".c", dir=str(cdir))
            fd_so, tmp_so = tempfile.mkstemp(
                prefix="ck_", suffix=".so", dir=str(cdir)
            )
            os.close(fd_so)
            try:
                with os.fdopen(fd_c, "w", encoding="utf-8") as fh:
                    fh.write(_CLASSICAL_C_SOURCE)
                cmd = [cc_path, *c_flags, tmp_c, "-lm", "-o", tmp_so]
                proc = subprocess.run(
                    cmd, check=False, capture_output=True, text=True
                )
                if proc.returncode != 0:
                    raise RuntimeError(
                        f"Failed to compile classical kernels C library:\n{proc.stderr}"
                    )
                os.chmod(tmp_so, 0o700)
                os.replace(tmp_so, so_path)
            finally:
                for p_rem in (tmp_c, tmp_so):
                    if os.path.exists(p_rem):
                        with contextlib.suppress(OSError):
                            os.unlink(p_rem)

        lib = ctypes.CDLL(str(so_path))
        _bind_classical_clib_signatures(lib)
        _C_LIB_CACHE[0] = lib
        return lib


def _bind_classical_clib_signatures(lib: ctypes.CDLL) -> None:
    """Attach exact ``argtypes`` and ``restype`` to every C symbol."""
    c_i32 = ctypes.c_int32
    c_d = ctypes.c_double
    p_d = ctypes.POINTER(ctypes.c_double)
    p_i32 = ctypes.POINTER(ctypes.c_int32)
    p_u8 = ctypes.POINTER(ctypes.c_uint8)

    lib.classical_list1_p2p_2d_real.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_list1_p2p_2d_real.restype = None

    lib.classical_direct_2d_real.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_i32,
        c_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_direct_2d_real.restype = None

    lib.classical_list1_p2p_2d_helm.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_list1_p2p_2d_helm.restype = None

    lib.classical_direct_2d_helm.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_direct_2d_helm.restype = None

    lib.classical_lap2d_far_eval.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_u8,
        p_d,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_lap2d_far_eval.restype = c_i32

    lib.classical_cauchy2d_far_eval.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_u8,
        p_d,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_cauchy2d_far_eval.restype = c_i32

    lib.classical_bessel2d_far_eval.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_u8,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_bessel2d_far_eval.restype = c_i32

    lib.classical_list1_p2p_3d_real.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_list1_p2p_3d_real.restype = None

    lib.classical_direct_3d_real.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_i32,
        c_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_direct_3d_real.restype = None

    lib.classical_list1_p2p_3d_helm.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_list1_p2p_3d_helm.restype = None

    lib.classical_direct_3d_helm.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_direct_3d_helm.restype = None

    lib.classical_fmm3d_list3_m2p_real.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_fmm3d_list3_m2p_real.restype = None

    lib.classical_fmm3d_list4_p2l_real.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_u8,
        p_d,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_fmm3d_list4_p2l_real.restype = None

    lib.classical_fmm3d_l2p_real.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_fmm3d_l2p_real.restype = None

    lib.classical_fmm3d_helm_p2m.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_fmm3d_helm_p2m.restype = None

    lib.classical_fmm3d_helm_m2m_level.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_u8,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_fmm3d_helm_m2m_level.restype = None

    lib.classical_fmm3d_helm_l2l_level.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_u8,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_fmm3d_helm_l2l_level.restype = None

    lib.classical_fmm3d_helm_m2l_axis_pair.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_i32,
        p_d,
        p_d,
        p_i32,
        p_d,
        p_d,
        p_i32,
        p_d,
        p_d,
        p_i32,
        p_d,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_fmm3d_helm_m2l_axis_pair.restype = c_i32

    lib.classical_fmm3d_helm_list3_m2p.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_fmm3d_helm_list3_m2p.restype = None

    lib.classical_fmm3d_helm_list4_p2l.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_u8,
        p_d,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_fmm3d_helm_list4_p2l.restype = None

    lib.classical_fmm3d_helm_l2p.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_fmm3d_helm_l2p.restype = None

    lib.classical_stokes3d_list1_p2p.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_stokes3d_list1_p2p.restype = None

    lib.classical_stokes3d_direct.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_i32,
        c_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_stokes3d_direct.restype = None

    lib.classical_maxwell3d_list1_p2p.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_maxwell3d_list1_p2p.restype = None

    lib.classical_maxwell3d_direct.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_d,
        c_i32,
        c_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_maxwell3d_direct.restype = None

    lib.classical_stokes2d_list1_p2p.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_stokes2d_list1_p2p.restype = None

    lib.classical_stokes2d_direct.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_d,
        c_i32,
        c_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_stokes2d_direct.restype = None

    lib.classical_biharmonic2d_list1_p2p.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_biharmonic2d_list1_p2p.restype = None

    lib.classical_biharmonic2d_direct.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_d,
        c_i32,
        c_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_biharmonic2d_direct.restype = None

    lib.classical_bh2d_goursat_list1_p2p.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_bh2d_goursat_list1_p2p.restype = None

    lib.classical_bh2d_goursat_direct.argtypes = [
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        c_i32,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
        p_d,
    ]
    lib.classical_bh2d_goursat_direct.restype = None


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


def _direct_scalar_numpy(
    dim: int,
    src: np.ndarray,
    tgt: np.ndarray,
    q: np.ndarray | None,
    dip: np.ndarray | None,
    *,
    kernel: AdaptiveKernelKind,
    kappa: float,
    helmholtz_k: complex,
    scale: complex,
    pg: int,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized pure-NumPy/SciPy direct summation for ``pg in {1, 2, 3}``."""
    is_cplx = kernel == "helmholtz"
    dt = np.complex128 if is_cplx else np.float64
    n_tgt = int(tgt.shape[1])
    if q is not None:
        nd = int(q.shape[0])
    else:
        assert dip is not None
        nd = int(dip.shape[0])
    n_hess = 3 if dim == 2 else 6
    pot = np.zeros((nd, n_tgt), dtype=dt)
    grad = np.zeros((nd, dim, n_tgt), dtype=dt) if pg >= 2 else None
    hess = np.zeros((nd, n_hess, n_tgt), dtype=dt) if pg == 3 else None
    sc = scale if is_cplx else float(scale.real)

    chunk = 128
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        dx = tgt[0, i0:i1, None] - src[0, None, :]
        dy = tgt[1, i0:i1, None] - src[1, None, :]
        if dim == 2:
            r2 = dx * dx + dy * dy
            mask = r2 > 0.0
            safe_r2 = np.where(mask, r2, 1.0)
            r = np.sqrt(safe_r2)
            inv_r = np.where(mask, 1.0 / r, 0.0)
            inv_r2 = inv_r * inv_r
            if kernel == "laplace":
                a0 = np.where(mask, 0.5 * np.log(safe_r2), 0.0)
                a1 = inv_r2
                a2 = -2.0 * inv_r2 * inv_r2
                a3 = 8.0 * inv_r2 * inv_r2 * inv_r2
            elif kernel == "yukawa":
                kr = kappa * r
                safe_kr = np.where(mask, kr, 1.0)
                k0 = np.where(mask, kv(0, safe_kr), 0.0)
                k1 = np.where(mask, kv(1, safe_kr), 0.0)
                k2 = k0 + np.where(mask, 2.0 / safe_kr * k1, 0.0)
                k3 = k1 + np.where(mask, 4.0 / safe_kr * k2, 0.0)
                a0 = k0
                a1 = -kappa * k1 * inv_r
                a2 = (kappa * kappa) * k2 * inv_r2
                a3 = -(kappa**3) * k3 * inv_r2 * inv_r
            else:
                z = helmholtz_k * r
                safe_z = np.where(mask, z, 1.0 + 0.0j)
                h0 = np.where(mask, hankel1(0, safe_z), 0.0 + 0.0j)
                h1 = np.where(mask, hankel1(1, safe_z), 0.0 + 0.0j)
                h2 = np.where(mask, 2.0 / safe_z * h1 - h0, 0.0 + 0.0j)
                h3 = np.where(mask, 4.0 / safe_z * h2 - h1, 0.0 + 0.0j)
                a0 = h0
                a1 = -helmholtz_k * h1 * inv_r
                a2 = (helmholtz_k**2) * h2 * inv_r2
                a3 = -(helmholtz_k**3) * h3 * inv_r2 * inv_r
            d_list = (dx, dy)
            pairs = ((0, 0), (0, 1), (1, 1))
        else:
            dz = tgt[2, i0:i1, None] - src[2, None, :]
            r2 = dx * dx + dy * dy + dz * dz
            mask = r2 > 0.0
            safe_r2 = np.where(mask, r2, 1.0)
            r = np.sqrt(safe_r2)
            inv_r = np.where(mask, 1.0 / r, 0.0)
            inv_r2 = inv_r * inv_r
            inv_r3 = inv_r2 * inv_r
            inv_r5 = inv_r3 * inv_r2
            inv_r7 = inv_r5 * inv_r2
            if kernel == "laplace":
                a0 = inv_r
                a1 = -inv_r3
                a2 = 3.0 * inv_r5
                a3 = -15.0 * inv_r7
            elif kernel == "yukawa":
                w = kappa * r
                em = np.where(mask, np.exp(-w), 0.0)
                a0 = em * inv_r
                a1 = -(1.0 + w) * em * inv_r3
                a2 = (3.0 + 3.0 * w + w * w) * em * inv_r5
                a3 = -(15.0 + 15.0 * w + 6.0 * w * w + w**3) * em * inv_r7
            else:
                w = -1j * helmholtz_k * r
                em = np.where(mask, np.exp(1j * helmholtz_k * r), 0.0 + 0.0j)
                a0 = em * inv_r
                a1 = -(1.0 + w) * em * inv_r3
                a2 = (3.0 + 3.0 * w + w * w) * em * inv_r5
                a3 = -(15.0 + 15.0 * w + 6.0 * w * w + w**3) * em * inv_r7
            d_list = (dx, dy, dz)
            pairs = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))

        if q is not None:
            pot[:, i0:i1] += sc * (q @ a0.T)
            if grad is not None:
                for a in range(dim):
                    grad[:, a, i0:i1] += sc * (q @ (a1 * d_list[a]).T)
            if hess is not None:
                for h_i, (a, b) in enumerate(pairs):
                    mat = (a1 if a == b else 0.0) + a2 * d_list[a] * d_list[b]
                    hess[:, h_i, i0:i1] += sc * (q @ mat.T)
        if dip is not None:
            for b in range(dim):
                pot[:, i0:i1] -= sc * (dip[:, b, :] @ (a1 * d_list[b]).T)
            if grad is not None:
                for a in range(dim):
                    acc = np.zeros((nd, i1 - i0), dtype=dt)
                    for b in range(dim):
                        mat = (a1 if a == b else 0.0) + a2 * d_list[a] * d_list[b]
                        acc -= dip[:, b, :] @ mat.T
                    grad[:, a, i0:i1] += sc * acc
            if hess is not None:
                for h_i, (a, b) in enumerate(pairs):
                    acc = np.zeros((nd, i1 - i0), dtype=dt)
                    for c in range(dim):
                        t_a2 = (
                            (d_list[c] if a == b else 0.0)
                            + (d_list[b] if a == c else 0.0)
                            + (d_list[a] if b == c else 0.0)
                        )
                        mat = a2 * t_a2 + a3 * d_list[a] * d_list[b] * d_list[c]
                        acc -= dip[:, c, :] @ mat.T
                    hess[:, h_i, i0:i1] += sc * acc
    return pot, grad, hess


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
        Optional :class:`~volumential.fmm.adaptive_native_fmm.AdaptiveTreeConfig`.
    layout:
        Coordinate layout selector (``'auto'``, ``'dxN'``, or ``'Nxd'``).
    tree:
        Optional prebuilt :class:`~volumential.fmm.adaptive_native_fmm.AdaptiveTree` to share across composite FMMs.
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
        """Execute all stages in compiled C99+OpenMP."""
        clib = _get_classical_clib()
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
                    clib.classical_list1_p2p_2d_helm(
                        nd,
                        has_chg,
                        has_dip,
                        pg,
                        float(self.helmholtz_k.real),
                        float(self.helmholtz_k.imag),
                        float(self.scale.real),
                        float(self.scale.imag),
                        tree.n_leaves,
                        tree.n_src,
                        tree.n_tgt,
                        _i32p(tree.leaf_boxes),
                        _i32p(tree.src_start),
                        _i32p(tree.src_end),
                        _i32p(tree.tgt_start),
                        _i32p(tree.tgt_end),
                        _i32p(tree.list1_offsets),
                        _i32p(tree.list1_boxes) if tree.list1_boxes.size else None,
                        _dp(sx),
                        _dp(sy),
                        _dp(tx),
                        _dp(ty),
                        _dp(qr),
                        _dp(qi),
                        _dp(dr),
                        _dp(di),
                        _dp(pot_r),
                        _dp(pot_i),
                        _dp(grad_r),
                        _dp(grad_i),
                        _dp(hess_r),
                        _dp(hess_i),
                    )
                    near_s = time.perf_counter() - tn0

                rc = clib.classical_bessel2d_far_eval(
                    1,
                    order,
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    float(self.helmholtz_k.real),
                    float(self.helmholtz_k.imag),
                    float(self.scale.real),
                    float(self.scale.imag),
                    tree.root_extent,
                    tree.n_boxes,
                    tree.n_leaves,
                    tree.max_depth,
                    tree.n_src,
                    tree.n_tgt,
                    l3_th,
                    l4_th,
                    _i32p(tree.level),
                    _i32p(tree.children),
                    _u8p(tree.is_leaf),
                    _i32p(tree.coords_int),
                    _dp(tree.centers),
                    _i32p(tree.level_box_starts),
                    _i32p(tree.leaf_boxes),
                    _i32p(tree.src_start),
                    _i32p(tree.src_end),
                    _i32p(tree.tgt_start),
                    _i32p(tree.tgt_end),
                    _i32p(tree.list2_offsets),
                    _i32p(tree.list2_boxes) if tree.list2_boxes.size else None,
                    _i32p(tree.list3_offsets),
                    _i32p(tree.list3_boxes) if tree.list3_boxes.size else None,
                    _i32p(tree.list4_offsets),
                    _i32p(tree.list4_boxes) if tree.list4_boxes.size else None,
                    _dp(sx),
                    _dp(sy),
                    _dp(tx),
                    _dp(ty),
                    _dp(qr),
                    _dp(qi),
                    _dp(dr),
                    _dp(di),
                    _dp(pot_r),
                    _dp(pot_i),
                    _dp(grad_r),
                    _dp(grad_i),
                    _dp(hess_r),
                    _dp(hess_i),
                    _dp(t_arr),
                )
                if rc != 0:
                    raise MemoryError("2D Helmholtz C far-field allocation failed")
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
            kid = 0 if self.kernel == "laplace" else 1
            sc = float(self.scale.real)
            near_s = 0.0
            if not skip_list1:
                tn0 = time.perf_counter()
                clib.classical_list1_p2p_2d_real(
                    kid,
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    self.kappa,
                    sc,
                    tree.n_leaves,
                    tree.n_src,
                    tree.n_tgt,
                    _i32p(tree.leaf_boxes),
                    _i32p(tree.src_start),
                    _i32p(tree.src_end),
                    _i32p(tree.tgt_start),
                    _i32p(tree.tgt_end),
                    _i32p(tree.list1_offsets),
                    _i32p(tree.list1_boxes) if tree.list1_boxes.size else None,
                    _dp(sx),
                    _dp(sy),
                    _dp(tx),
                    _dp(ty),
                    _dp(q_soa),
                    _dp(d_soa),
                    _dp(pot),
                    _dp(grad),
                    _dp(hess),
                )
                near_s = time.perf_counter() - tn0

            if kid == 0:
                rc = clib.classical_lap2d_far_eval(
                    order,
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    sc,
                    tree.root_extent,
                    tree.n_boxes,
                    tree.n_leaves,
                    tree.max_depth,
                    tree.n_src,
                    tree.n_tgt,
                    l3_th,
                    l4_th,
                    _i32p(tree.level),
                    _i32p(tree.children),
                    _u8p(tree.is_leaf),
                    _dp(tree.centers),
                    _i32p(tree.level_box_starts),
                    _i32p(tree.leaf_boxes),
                    _i32p(tree.src_start),
                    _i32p(tree.src_end),
                    _i32p(tree.tgt_start),
                    _i32p(tree.tgt_end),
                    _i32p(tree.list2_offsets),
                    _i32p(tree.list2_boxes) if tree.list2_boxes.size else None,
                    _i32p(tree.list3_offsets),
                    _i32p(tree.list3_boxes) if tree.list3_boxes.size else None,
                    _i32p(tree.list4_offsets),
                    _i32p(tree.list4_boxes) if tree.list4_boxes.size else None,
                    _dp(sx),
                    _dp(sy),
                    _dp(tx),
                    _dp(ty),
                    _dp(q_soa),
                    _dp(d_soa),
                    _dp(pot),
                    _dp(grad),
                    _dp(hess),
                    _dp(t_arr),
                )
            else:
                rc = clib.classical_bessel2d_far_eval(
                    0,
                    order,
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    self.kappa,
                    0.0,
                    sc,
                    0.0,
                    tree.root_extent,
                    tree.n_boxes,
                    tree.n_leaves,
                    tree.max_depth,
                    tree.n_src,
                    tree.n_tgt,
                    l3_th,
                    l4_th,
                    _i32p(tree.level),
                    _i32p(tree.children),
                    _u8p(tree.is_leaf),
                    _i32p(tree.coords_int),
                    _dp(tree.centers),
                    _i32p(tree.level_box_starts),
                    _i32p(tree.leaf_boxes),
                    _i32p(tree.src_start),
                    _i32p(tree.src_end),
                    _i32p(tree.tgt_start),
                    _i32p(tree.tgt_end),
                    _i32p(tree.list2_offsets),
                    _i32p(tree.list2_boxes) if tree.list2_boxes.size else None,
                    _i32p(tree.list3_offsets),
                    _i32p(tree.list3_boxes) if tree.list3_boxes.size else None,
                    _i32p(tree.list4_offsets),
                    _i32p(tree.list4_boxes) if tree.list4_boxes.size else None,
                    _dp(sx),
                    _dp(sy),
                    _dp(tx),
                    _dp(ty),
                    _dp(q_soa),
                    None,
                    _dp(d_soa),
                    None,
                    _dp(pot),
                    None,
                    _dp(grad),
                    None,
                    _dp(hess),
                    None,
                    _dp(t_arr),
                )
            if rc != 0:
                raise MemoryError("2D C far-field allocation failed")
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
        pars = _schmidt_mode_parities(order)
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
            if not skip_list1:
                tn0 = time.perf_counter()
                clib.classical_list1_p2p_3d_helm(
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    kr,
                    ki,
                    sc,
                    tree.n_leaves,
                    tree.n_src,
                    tree.n_tgt,
                    _i32p(tree.leaf_boxes),
                    _i32p(tree.src_start),
                    _i32p(tree.src_end),
                    _i32p(tree.tgt_start),
                    _i32p(tree.tgt_end),
                    _i32p(tree.list1_offsets),
                    _i32p(tree.list1_boxes) if tree.list1_boxes.size else None,
                    _dp(sx),
                    _dp(sy),
                    _dp(sz),
                    _dp(tx),
                    _dp(ty),
                    _dp(tz),
                    _dp(qr),
                    _dp(qi),
                    _dp(dr),
                    _dp(di),
                    _dp(pot_r),
                    _dp(pot_i),
                    _dp(grad_r),
                    _dp(grad_i),
                    _dp(hess_r),
                    _dp(hess_i),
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
            clib.classical_fmm3d_helm_p2m(
                order,
                nd,
                has_chg,
                has_dip,
                kr,
                ki,
                tree.root_extent,
                tree.n_leaves,
                tree.n_src,
                _i32p(tree.leaf_boxes),
                _i32p(tree.level),
                _dp(tree.centers),
                _i32p(tree.src_start),
                _i32p(tree.src_end),
                _dp(sx),
                _dp(sy),
                _dp(sz),
                _dp(qr),
                _dp(qi),
                _dp(dr),
                _dp(di),
                _dp(a_nm),
                _dp(b_nm),
                _dp(sec_c),
                _dp(sub_c),
                _i32p(ox),
                _i32p(cx_d),
                _dp(vx),
                _i32p(oy),
                _i32p(cy_d),
                _dp(vy),
                _i32p(oz),
                _i32p(cz_d),
                _dp(vz),
                _dp(mp_re),
                _dp(mp_im),
            )
            p2m_s = time.perf_counter() - tp0

            tm0 = time.perf_counter()
            for lv in range(tree.max_depth - 1, 1, -1):
                b0, b1 = (
                    int(tree.level_box_starts[lv]),
                    int(tree.level_box_starts[lv + 1]),
                )
                if b1 <= b0:
                    continue
                h_c = tree.root_extent / float(1 << (lv + 1))
                kh_c = self.helmholtz_k * h_c
                t_re, t_im = _build_octant_m2m_helm3d_cached(
                    order, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}")
                )
                clib.classical_fmm3d_helm_m2m_level(
                    order,
                    nd,
                    b0,
                    b1,
                    _i32p(tree.children),
                    _u8p(tree.is_leaf),
                    _i32p(tree.src_start),
                    _i32p(tree.src_end),
                    _i32p(pars),
                    _dp(t_re),
                    _dp(t_im),
                    _dp(mp_re),
                    _dp(mp_im),
                )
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
                    rc = clib.classical_fmm3d_helm_m2l_axis_pair(
                        ax,
                        order,
                        nd,
                        inv_h,
                        ops_h.n_ch,
                        ops_h.n_ch_even,
                        ops_h.n_ch_odd,
                        ops_h.n_lam,
                        ops_h.k_rad_even,
                        ops_h.k_rad_odd,
                        ops_h.mode_counts[ax],
                        int(act_s.size),
                        int(act_t.size),
                        _i32p(act_s),
                        _i32p(act_t),
                        _i32p(ps),
                        _i32p(psi) if psi.size else None,
                        _i32p(pci) if pci.size else None,
                        _i32p(ns_a),
                        _i32p(nsi) if nsi.size else None,
                        _i32p(nci) if nci.size else None,
                        _dp(w_fwd),
                        _dp(w_bwd),
                        _i32p(ops_h.deg_meta),
                        _dp(ops_h.rad_even_re),
                        _dp(ops_h.rad_even_im),
                        _i32p(ops_h.rad_even_col),
                        _dp(ops_h.rad_odd_re),
                        _dp(ops_h.rad_odd_im),
                        _i32p(ops_h.rad_odd_col),
                        _dp(ops_h.rad_e2l_re),
                        _dp(ops_h.rad_e2l_im),
                        _i32p(ops_h.sh_to_ch),
                        _dp(ops_h.sh_z_par),
                        _i32p(ops_h.ring_starts[ax]),
                        _dp(ops_h.az_even[ax]),
                        _dp(ops_h.az_odd[ax]),
                        _dp(ops_h.az_w_re[ax]),
                        _dp(ops_h.az_w_im[ax]),
                        _dp(ops_h.shift_pos_re[2 * ax]),
                        _dp(ops_h.shift_pos_im[2 * ax]),
                        _dp(ops_h.shift_neg_re[2 * ax]),
                        _dp(ops_h.shift_neg_im[2 * ax]),
                        _dp(ops_h.shift_pos_re[2 * ax + 1]),
                        _dp(ops_h.shift_pos_im[2 * ax + 1]),
                        _dp(ops_h.shift_neg_re[2 * ax + 1]),
                        _dp(ops_h.shift_neg_im[2 * ax + 1]),
                        _dp(mp_re),
                        _dp(mp_im),
                        _dp(loc_re),
                        _dp(loc_im),
                    )
                    if rc != 0:
                        raise MemoryError(
                            "3D Helmholtz plane-wave M2L allocation failed"
                        )
            m2l_s = time.perf_counter() - tml0

            tl3_0 = time.perf_counter()
            if tree.list3_boxes.size > 0:
                clib.classical_fmm3d_helm_list3_m2p(
                    order,
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    kr,
                    ki,
                    sc,
                    tree.root_extent,
                    tree.n_leaves,
                    tree.n_src,
                    tree.n_tgt,
                    l3_th,
                    _i32p(tree.leaf_boxes),
                    _i32p(tree.level),
                    _dp(tree.centers),
                    _i32p(tree.src_start),
                    _i32p(tree.src_end),
                    _i32p(tree.tgt_start),
                    _i32p(tree.tgt_end),
                    _i32p(tree.list3_offsets),
                    _i32p(tree.list3_boxes),
                    _dp(sx),
                    _dp(sy),
                    _dp(sz),
                    _dp(tx),
                    _dp(ty),
                    _dp(tz),
                    _dp(qr),
                    _dp(qi),
                    _dp(dr),
                    _dp(di),
                    _dp(mp_re),
                    _dp(mp_im),
                    _dp(a_nm),
                    _dp(b_nm),
                    _dp(sec_c),
                    _dp(sub_c),
                    _i32p(ox),
                    _i32p(cx_d),
                    _dp(vx),
                    _i32p(oy),
                    _i32p(cy_d),
                    _dp(vy),
                    _i32p(oz),
                    _i32p(cz_d),
                    _dp(vz),
                    _dp(pot_r),
                    _dp(pot_i),
                    _dp(grad_r),
                    _dp(grad_i),
                    _dp(hess_r),
                    _dp(hess_i),
                )
            list3_s = time.perf_counter() - tl3_0

            tl4_0 = time.perf_counter()
            if tree.list4_boxes.size > 0:
                clib.classical_fmm3d_helm_list4_p2l(
                    order,
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    kr,
                    ki,
                    sc,
                    tree.root_extent,
                    tree.n_boxes,
                    tree.n_src,
                    tree.n_tgt,
                    l4_th,
                    _i32p(tree.level),
                    _u8p(tree.is_leaf),
                    _dp(tree.centers),
                    _i32p(tree.src_start),
                    _i32p(tree.src_end),
                    _i32p(tree.tgt_start),
                    _i32p(tree.tgt_end),
                    _i32p(tree.list4_offsets),
                    _i32p(tree.list4_boxes),
                    _dp(sx),
                    _dp(sy),
                    _dp(sz),
                    _dp(tx),
                    _dp(ty),
                    _dp(tz),
                    _dp(qr),
                    _dp(qi),
                    _dp(dr),
                    _dp(di),
                    _dp(a_nm),
                    _dp(b_nm),
                    _dp(sec_c),
                    _dp(sub_c),
                    _i32p(ox),
                    _i32p(cx_d),
                    _dp(vx),
                    _i32p(oy),
                    _i32p(cy_d),
                    _dp(vy),
                    _i32p(oz),
                    _i32p(cz_d),
                    _dp(vz),
                    _dp(loc_re),
                    _dp(loc_im),
                    _dp(pot_r),
                    _dp(pot_i),
                    _dp(grad_r),
                    _dp(grad_i),
                    _dp(hess_r),
                    _dp(hess_i),
                )
            list4_s = time.perf_counter() - tl4_0

            tl2l_0 = time.perf_counter()
            for lv in range(2, tree.max_depth):
                b0, b1 = (
                    int(tree.level_box_starts[lv]),
                    int(tree.level_box_starts[lv + 1]),
                )
                if b1 <= b0:
                    continue
                h_c = tree.root_extent / float(1 << (lv + 1))
                kh_c = self.helmholtz_k * h_c
                t_re, t_im = _build_octant_m2m_helm3d_cached(
                    order, float(f"{kh_c.real:.12g}"), float(f"{kh_c.imag:.12g}")
                )
                clib.classical_fmm3d_helm_l2l_level(
                    order,
                    nd,
                    b0,
                    b1,
                    _i32p(tree.children),
                    _u8p(tree.is_leaf),
                    _i32p(tree.tgt_start),
                    _i32p(tree.tgt_end),
                    _i32p(pars),
                    _dp(t_re),
                    _dp(t_im),
                    _dp(loc_re),
                    _dp(loc_im),
                )
            l2l_s = time.perf_counter() - tl2l_0

            tl2p_0 = time.perf_counter()
            clib.classical_fmm3d_helm_l2p(
                order,
                nd,
                pg,
                kr,
                ki,
                sc,
                tree.root_extent,
                tree.n_leaves,
                tree.n_tgt,
                _i32p(tree.leaf_boxes),
                _i32p(tree.level),
                _dp(tree.centers),
                _i32p(tree.tgt_start),
                _i32p(tree.tgt_end),
                _dp(tx),
                _dp(ty),
                _dp(tz),
                _dp(loc_re),
                _dp(loc_im),
                _dp(a_nm),
                _dp(b_nm),
                _dp(sec_c),
                _dp(sub_c),
                _i32p(ox),
                _i32p(cx_d),
                _dp(vx),
                _i32p(oy),
                _i32p(cy_d),
                _dp(vy),
                _i32p(oz),
                _i32p(cz_d),
                _dp(vz),
                _dp(pot_r),
                _dp(pot_i),
                _dp(grad_r),
                _dp(grad_i),
                _dp(hess_r),
                _dp(hess_i),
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

        # 3D Laplace & 3D Yukawa (reusing adaptive_native_fmm's compiled P2M/M2M/M2L/L2L!)
        alib = _get_adaptive_clib()
        is_yuk = 1 if self.kappa > 0.0 else 0
        pot = np.zeros((nd, tree.n_tgt), dtype=np.float64)
        grad = np.zeros((nd, 3, tree.n_tgt), dtype=np.float64) if pg >= 2 else None
        hess = np.zeros((nd, 6, tree.n_tgt), dtype=np.float64) if pg == 3 else None

        near_s = 0.0
        if not skip_list1:
            tn0 = time.perf_counter()
            if pg < 3:
                alib.adaptive_list1_p2p_3d(
                    is_yuk,
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    self.kappa,
                    sc,
                    tree.n_leaves,
                    tree.n_src,
                    tree.n_tgt,
                    _i32p(tree.leaf_boxes),
                    _i32p(tree.src_start),
                    _i32p(tree.src_end),
                    _i32p(tree.tgt_start),
                    _i32p(tree.tgt_end),
                    _i32p(tree.list1_offsets),
                    _i32p(tree.list1_boxes) if tree.list1_boxes.size else None,
                    _dp(sx),
                    _dp(sy),
                    _dp(sz),
                    _dp(tx),
                    _dp(ty),
                    _dp(tz),
                    _dp(q_soa),
                    _dp(d_soa),
                    _dp(pot),
                    _dp(grad),
                )
            else:
                clib.classical_list1_p2p_3d_real(
                    is_yuk,
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    self.kappa,
                    sc,
                    tree.n_leaves,
                    tree.n_src,
                    tree.n_tgt,
                    _i32p(tree.leaf_boxes),
                    _i32p(tree.src_start),
                    _i32p(tree.src_end),
                    _i32p(tree.tgt_start),
                    _i32p(tree.tgt_end),
                    _i32p(tree.list1_offsets),
                    _i32p(tree.list1_boxes) if tree.list1_boxes.size else None,
                    _dp(sx),
                    _dp(sy),
                    _dp(sz),
                    _dp(tx),
                    _dp(ty),
                    _dp(tz),
                    _dp(q_soa),
                    _dp(d_soa),
                    _dp(pot),
                    _dp(grad),
                    _dp(hess),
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

        tp0 = time.perf_counter()
        alib.adaptive_fmm3d_p2m(
            order,
            nd,
            has_chg,
            has_dip,
            self.kappa,
            tree.root_extent,
            tree.n_leaves,
            tree.n_src,
            _i32p(tree.leaf_boxes),
            _i32p(tree.level),
            _dp(tree.centers),
            _i32p(tree.src_start),
            _i32p(tree.src_end),
            _dp(sx),
            _dp(sy),
            _dp(sz),
            _dp(q_soa),
            _dp(d_soa),
            _dp(a_nm),
            _dp(b_nm),
            _dp(sec_c),
            _dp(sub_c),
            _i32p(ox),
            _i32p(cx_d),
            _dp(vx),
            _i32p(oy),
            _i32p(cy_d),
            _dp(vy),
            _i32p(oz),
            _i32p(cz_d),
            _dp(vz),
            _dp(mp),
        )
        p2m_s = time.perf_counter() - tp0

        tm0 = time.perf_counter()
        is_lap_i = 1 if is_yuk == 0 else 0
        for lv in range(tree.max_depth - 1, 1, -1):
            b0, b1 = (
                int(tree.level_box_starts[lv]),
                int(tree.level_box_starts[lv + 1]),
            )
            if b1 <= b0:
                continue
            h_c = tree.root_extent / float(1 << (lv + 1))
            g_c = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_c:.12g}")
            t_m2m = _build_octant_m2m_matrix_cached(order, g_c)
            alib.adaptive_fmm3d_m2m_level(
                order,
                nd,
                is_lap_i,
                b0,
                b1,
                _i32p(tree.children),
                _u8p(tree.is_leaf),
                _i32p(tree.src_start),
                _i32p(tree.src_end),
                _i32p(pars),
                _dp(t_m2m),
                _dp(mp),
            )
        m2m_s = time.perf_counter() - tm0

        tml0 = time.perf_counter()
        for plan in self._cone_plans_3d:
            h_lv = tree.root_extent / float(1 << plan.level)
            inv_h = 1.0 / h_lv
            g_k = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_lv:.12g}")
            ops = _build_m2l_3d_ops_cached(order, g_k, self.tol)
            for ax in range(3):
                entry = plan.axes[ax]
                if entry is None:
                    continue
                act_s, act_t, ps, psi, pci, ns_a, nsi, nci = entry
                w_fwd = None if ax == 0 else (ops.w_z2y if ax == 1 else ops.w_z2x)
                w_bwd = None if ax == 0 else (ops.w_y2z if ax == 1 else ops.w_x2z)
                rc = alib.adaptive_fmm3d_m2l_axis_pair(
                    ax,
                    order,
                    nd,
                    inv_h,
                    ops.n_ch,
                    ops.n_ch_re,
                    ops.n_ch_im,
                    ops.n_lam,
                    ops.k_rad_even,
                    ops.k_rad_odd,
                    ops.mode_counts[ax],
                    int(act_s.size),
                    int(act_t.size),
                    _i32p(act_s),
                    _i32p(act_t),
                    _i32p(ps),
                    _i32p(psi) if psi.size else None,
                    _i32p(pci) if pci.size else None,
                    _i32p(ns_a),
                    _i32p(nsi) if nsi.size else None,
                    _i32p(nci) if nci.size else None,
                    _dp(w_fwd),
                    _dp(w_bwd),
                    _i32p(ops.deg_meta),
                    _dp(ops.rad_even_val),
                    _i32p(ops.rad_even_col),
                    _dp(ops.rad_odd_val),
                    _i32p(ops.rad_odd_col),
                    _dp(ops.rad_e2l_val),
                    _i32p(ops.sh_to_ch),
                    _dp(ops.sh_z_par),
                    _i32p(ops.ch_is_imag),
                    _i32p(ops.ring_of_mode[ax]),
                    _i32p(ops.ring_starts[ax]),
                    _dp(ops.az_m2e_re[ax]),
                    _dp(ops.az_m2e_im[ax]),
                    _dp(ops.az_e2l[ax]),
                    _dp(ops.shift_re[2 * ax]),
                    _dp(ops.shift_im[2 * ax]),
                    _dp(ops.shift_re[2 * ax + 1]),
                    _dp(ops.shift_im[2 * ax + 1]),
                    _dp(mp),
                    _dp(loc),
                )
                if rc != 0:
                    raise MemoryError("3D plane-wave M2L host allocation failed")
        m2l_s = time.perf_counter() - tml0

        tl3_0 = time.perf_counter()
        if tree.list3_boxes.size > 0:
            clib.classical_fmm3d_list3_m2p_real(
                order,
                nd,
                has_chg,
                has_dip,
                pg,
                self.kappa,
                sc,
                tree.root_extent,
                tree.n_leaves,
                tree.n_src,
                tree.n_tgt,
                l3_th,
                _i32p(tree.leaf_boxes),
                _i32p(tree.level),
                _dp(tree.centers),
                _i32p(tree.src_start),
                _i32p(tree.src_end),
                _i32p(tree.tgt_start),
                _i32p(tree.tgt_end),
                _i32p(tree.list3_offsets),
                _i32p(tree.list3_boxes),
                _dp(sx),
                _dp(sy),
                _dp(sz),
                _dp(tx),
                _dp(ty),
                _dp(tz),
                _dp(q_soa),
                _dp(d_soa),
                _dp(mp),
                _dp(a_nm),
                _dp(b_nm),
                _dp(sec_c),
                _dp(sub_c),
                _i32p(ox),
                _i32p(cx_d),
                _dp(vx),
                _i32p(oy),
                _i32p(cy_d),
                _dp(vy),
                _i32p(oz),
                _i32p(cz_d),
                _dp(vz),
                _dp(pot),
                _dp(grad),
                _dp(hess),
            )
        list3_s = time.perf_counter() - tl3_0

        tl4_0 = time.perf_counter()
        if tree.list4_boxes.size > 0:
            clib.classical_fmm3d_list4_p2l_real(
                order,
                nd,
                has_chg,
                has_dip,
                pg,
                self.kappa,
                sc,
                tree.root_extent,
                tree.n_boxes,
                tree.n_src,
                tree.n_tgt,
                l4_th,
                _i32p(tree.level),
                _u8p(tree.is_leaf),
                _dp(tree.centers),
                _i32p(tree.src_start),
                _i32p(tree.src_end),
                _i32p(tree.tgt_start),
                _i32p(tree.tgt_end),
                _i32p(tree.list4_offsets),
                _i32p(tree.list4_boxes),
                _dp(sx),
                _dp(sy),
                _dp(sz),
                _dp(tx),
                _dp(ty),
                _dp(tz),
                _dp(q_soa),
                _dp(d_soa),
                _dp(a_nm),
                _dp(b_nm),
                _dp(sec_c),
                _dp(sub_c),
                _i32p(ox),
                _i32p(cx_d),
                _dp(vx),
                _i32p(oy),
                _i32p(cy_d),
                _dp(vy),
                _i32p(oz),
                _i32p(cz_d),
                _dp(vz),
                _dp(loc),
                _dp(pot),
                _dp(grad),
                _dp(hess),
            )
        list4_s = time.perf_counter() - tl4_0

        tl2l_0 = time.perf_counter()
        for lv in range(2, tree.max_depth):
            b0, b1 = (
                int(tree.level_box_starts[lv]),
                int(tree.level_box_starts[lv + 1]),
            )
            if b1 <= b0:
                continue
            h_c = tree.root_extent / float(1 << (lv + 1))
            g_c = 0.0 if is_yuk == 0 else float(f"{self.kappa * h_c:.12g}")
            t_m2m = _build_octant_m2m_matrix_cached(order, g_c)
            alib.adaptive_fmm3d_l2l_level(
                order,
                nd,
                is_lap_i,
                b0,
                b1,
                _i32p(tree.children),
                _u8p(tree.is_leaf),
                _i32p(tree.tgt_start),
                _i32p(tree.tgt_end),
                _i32p(pars),
                _dp(t_m2m),
                _dp(loc),
            )
        l2l_s = time.perf_counter() - tl2l_0

        tl2p_0 = time.perf_counter()
        clib.classical_fmm3d_l2p_real(
            order,
            nd,
            pg,
            self.kappa,
            sc,
            tree.root_extent,
            tree.n_leaves,
            tree.n_tgt,
            _i32p(tree.leaf_boxes),
            _i32p(tree.level),
            _dp(tree.centers),
            _i32p(tree.tgt_start),
            _i32p(tree.tgt_end),
            _dp(tx),
            _dp(ty),
            _dp(tz),
            _dp(loc),
            _dp(a_nm),
            _dp(b_nm),
            _dp(sec_c),
            _dp(sub_c),
            _i32p(ox),
            _i32p(cx_d),
            _dp(vx),
            _i32p(oy),
            _i32p(cy_d),
            _dp(vy),
            _i32p(oz),
            _i32p(cz_d),
            _dp(vz),
            _dp(pot),
            _dp(grad),
            _dp(hess),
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
        clib = _get_classical_clib()
        has_chg = 1 if q_in is not None else 0
        has_dip = 1 if d_in is not None else 0
        if dim == 2:
            sx, sy = (
                np.ascontiguousarray(src_arr[0]),
                np.ascontiguousarray(src_arr[1]),
            )
            tx, ty = (
                np.ascontiguousarray(tgt_arr[0]),
                np.ascontiguousarray(tgt_arr[1]),
            )
            if is_cplx:
                k_c = complex(helmholtz_k)
                qr = (
                    None
                    if q_in is None
                    else np.ascontiguousarray(np.real(q_in), dtype=np.float64)
                )
                qi = (
                    None
                    if q_in is None
                    else np.ascontiguousarray(np.imag(q_in), dtype=np.float64)
                )
                dr = (
                    None
                    if d_in is None
                    else np.ascontiguousarray(np.real(d_in), dtype=np.float64)
                )
                di = (
                    None
                    if d_in is None
                    else np.ascontiguousarray(np.imag(d_in), dtype=np.float64)
                )
                pr = np.zeros((nd, n_tgt), dtype=np.float64)
                pi = np.zeros((nd, n_tgt), dtype=np.float64)
                gr = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
                gi = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
                hr = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
                hi = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
                clib.classical_direct_2d_helm(
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    float(k_c.real),
                    float(k_c.imag),
                    float(scale.real),
                    float(scale.imag),
                    n_src,
                    n_tgt,
                    _dp(sx),
                    _dp(sy),
                    _dp(tx),
                    _dp(ty),
                    _dp(qr),
                    _dp(qi),
                    _dp(dr),
                    _dp(di),
                    _dp(pr),
                    _dp(pi),
                    _dp(gr),
                    _dp(gi),
                    _dp(hr),
                    _dp(hi),
                )
                pot = pr + 1j * pi
                grad = None if pg == 1 else (gr + 1j * gi)  # type: ignore[operator]
                hess = None if pg < 3 else (hr + 1j * hi)  # type: ignore[operator]
            else:
                pot = np.zeros((nd, n_tgt), dtype=np.float64)
                grad = (
                    np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
                )
                hess = (
                    np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
                )
                kid = 0 if kernel == "laplace" else 1
                clib.classical_direct_2d_real(
                    kid,
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    float(kappa),
                    float(scale.real),
                    n_src,
                    n_tgt,
                    _dp(sx),
                    _dp(sy),
                    _dp(tx),
                    _dp(ty),
                    _dp(q_in),
                    _dp(d_in),
                    _dp(pot),
                    _dp(grad),
                    _dp(hess),
                )
        else:
            sx = np.ascontiguousarray(src_arr[0])
            sy = np.ascontiguousarray(src_arr[1])
            sz = np.ascontiguousarray(src_arr[2])
            tx = np.ascontiguousarray(tgt_arr[0])
            ty = np.ascontiguousarray(tgt_arr[1])
            tz = np.ascontiguousarray(tgt_arr[2])
            if is_cplx:
                k_c = complex(helmholtz_k)
                qr = (
                    None
                    if q_in is None
                    else np.ascontiguousarray(np.real(q_in), dtype=np.float64)
                )
                qi = (
                    None
                    if q_in is None
                    else np.ascontiguousarray(np.imag(q_in), dtype=np.float64)
                )
                dr = (
                    None
                    if d_in is None
                    else np.ascontiguousarray(np.real(d_in), dtype=np.float64)
                )
                di = (
                    None
                    if d_in is None
                    else np.ascontiguousarray(np.imag(d_in), dtype=np.float64)
                )
                pr = np.zeros((nd, n_tgt), dtype=np.float64)
                pi = np.zeros((nd, n_tgt), dtype=np.float64)
                gr = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg >= 2 else None
                gi = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg >= 2 else None
                hr = np.zeros((nd, 6, n_tgt), dtype=np.float64) if pg == 3 else None
                hi = np.zeros((nd, 6, n_tgt), dtype=np.float64) if pg == 3 else None
                clib.classical_direct_3d_helm(
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    float(k_c.real),
                    float(k_c.imag),
                    float(scale.real),
                    n_src,
                    n_tgt,
                    _dp(sx),
                    _dp(sy),
                    _dp(sz),
                    _dp(tx),
                    _dp(ty),
                    _dp(tz),
                    _dp(qr),
                    _dp(qi),
                    _dp(dr),
                    _dp(di),
                    _dp(pr),
                    _dp(pi),
                    _dp(gr),
                    _dp(gi),
                    _dp(hr),
                    _dp(hi),
                )
                pot = pr + 1j * pi
                grad = None if pg == 1 else (gr + 1j * gi)  # type: ignore[operator]
                hess = None if pg < 3 else (hr + 1j * hi)  # type: ignore[operator]
            else:
                pot = np.zeros((nd, n_tgt), dtype=np.float64)
                grad = (
                    np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg >= 2 else None
                )
                hess = (
                    np.zeros((nd, 6, n_tgt), dtype=np.float64) if pg == 3 else None
                )
                is_yuk = 1 if kernel == "yukawa" else 0
                clib.classical_direct_3d_real(
                    is_yuk,
                    nd,
                    has_chg,
                    has_dip,
                    pg,
                    float(kappa),
                    float(scale.real),
                    n_src,
                    n_tgt,
                    _dp(sx),
                    _dp(sy),
                    _dp(sz),
                    _dp(tx),
                    _dp(ty),
                    _dp(tz),
                    _dp(q_in),
                    _dp(d_in),
                    _dp(pot),
                    _dp(grad),
                    _dp(hess),
                )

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
        Optional :class:`~volumential.fmm.adaptive_native_fmm.AdaptiveTreeConfig`.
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

        # Fused List-1 P2P directly in C99+OpenMP (or NumPy fallback)
        tn0 = time.perf_counter()
        if self.backend == "c":
            clib = _get_classical_clib()
            clib.classical_stokes3d_list1_p2p(
                nd,
                1 if f_soa is not None else 0,
                1 if m_soa is not None else 0,
                pg,
                1 if want_p else 0,
                self.viscosity,
                tree.n_leaves,
                tree.n_src,
                tree.n_tgt,
                _i32p(tree.leaf_boxes),
                _i32p(tree.src_start),
                _i32p(tree.src_end),
                _i32p(tree.tgt_start),
                _i32p(tree.tgt_end),
                _i32p(tree.list1_offsets),
                _i32p(tree.list1_boxes) if tree.list1_boxes.size else None,
                _dp(tree.src_soa[0]),
                _dp(tree.src_soa[1]),
                _dp(tree.src_soa[2]),
                _dp(tree.tgt_soa[0]),
                _dp(tree.tgt_soa[1]),
                _dp(tree.tgt_soa[2]),
                _dp(f_soa),
                _dp(m_soa),
                _dp(n_soa),
                _dp(vel_soa),
                _dp(pres_soa),
                _dp(grad_soa),
            )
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
        clib = _get_classical_clib()
        vel = np.zeros((nd, 3, n_tgt), dtype=np.float64)
        pres = np.zeros((nd, n_tgt), dtype=np.float64) if want_p else None
        grad = np.zeros((nd, 3, 3, n_tgt), dtype=np.float64) if pg == 2 else None
        clib.classical_stokes3d_direct(
            nd,
            1 if f_in is not None else 0,
            1 if m_in is not None else 0,
            pg,
            1 if want_p else 0,
            float(viscosity),
            n_src,
            n_tgt,
            _dp(np.ascontiguousarray(src_arr[0])),
            _dp(np.ascontiguousarray(src_arr[1])),
            _dp(np.ascontiguousarray(src_arr[2])),
            _dp(np.ascontiguousarray(tgt_arr[0])),
            _dp(np.ascontiguousarray(tgt_arr[1])),
            _dp(np.ascontiguousarray(tgt_arr[2])),
            _dp(f_in),
            _dp(m_in),
            _dp(n_in),
            _dp(vel),
            _dp(pres),
            _dp(grad),
        )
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
        Optional :class:`~volumential.fmm.adaptive_native_fmm.AdaptiveTreeConfig`.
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
            clib = _get_classical_clib()
            er = (
                np.ascontiguousarray(np.real(e_soa), dtype=np.float64)
                if e_soa is not None
                else None
            )
            ei = (
                np.ascontiguousarray(np.imag(e_soa), dtype=np.float64)
                if e_soa is not None
                else None
            )
            hr = (
                np.ascontiguousarray(np.real(h_soa), dtype=np.float64)
                if h_soa is not None
                else None
            )
            hi = (
                np.ascontiguousarray(np.imag(h_soa), dtype=np.float64)
                if h_soa is not None
                else None
            )
            jr = (
                np.ascontiguousarray(np.real(j_soa), dtype=np.float64)
                if j_soa is not None
                else None
            )
            ji = (
                np.ascontiguousarray(np.imag(j_soa), dtype=np.float64)
                if j_soa is not None
                else None
            )
            mr = (
                np.ascontiguousarray(np.real(m_soa), dtype=np.float64)
                if m_soa is not None
                else None
            )
            mi = (
                np.ascontiguousarray(np.imag(m_soa), dtype=np.float64)
                if m_soa is not None
                else None
            )
            qer = (
                np.ascontiguousarray(np.real(qe_soa), dtype=np.float64)
                if qe_soa is not None
                else None
            )
            qei = (
                np.ascontiguousarray(np.imag(qe_soa), dtype=np.float64)
                if qe_soa is not None
                else None
            )
            qmr = (
                np.ascontiguousarray(np.real(qm_soa), dtype=np.float64)
                if qm_soa is not None
                else None
            )
            qmi = (
                np.ascontiguousarray(np.imag(qm_soa), dtype=np.float64)
                if qm_soa is not None
                else None
            )
            clib.classical_maxwell3d_list1_p2p(
                0,
                nd,
                1 if j_soa is not None else 0,
                1 if m_soa is not None else 0,
                1 if qe_soa is not None else 0,
                1 if qm_soa is not None else 0,
                1 if compute_e else 0,
                1 if compute_h else 0,
                0,
                float(self.helmholtz_k.real),
                float(self.helmholtz_k.imag),
                self.scale,
                tree.n_leaves,
                tree.n_src,
                tree.n_tgt,
                _i32p(tree.leaf_boxes),
                _i32p(tree.src_start),
                _i32p(tree.src_end),
                _i32p(tree.tgt_start),
                _i32p(tree.tgt_end),
                _i32p(tree.list1_offsets),
                _i32p(tree.list1_boxes) if tree.list1_boxes.size else None,
                _dp(tree.src_soa[0]),
                _dp(tree.src_soa[1]),
                _dp(tree.src_soa[2]),
                _dp(tree.tgt_soa[0]),
                _dp(tree.tgt_soa[1]),
                _dp(tree.tgt_soa[2]),
                _dp(jr),
                _dp(ji),
                _dp(mr),
                _dp(mi),
                _dp(qer),
                _dp(qei),
                _dp(qmr),
                _dp(qmi),
                _dp(er),
                _dp(ei),
                _dp(hr),
                _dp(hi),
                None,
                None,
            )
            if e_soa is not None:
                e_soa = er + 1j * ei  # type: ignore[operator]
            if h_soa is not None:
                h_soa = hr + 1j * hi  # type: ignore[operator]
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
            clib = _get_classical_clib()
            er = (
                np.ascontiguousarray(np.real(e_soa), dtype=np.float64)
                if e_soa is not None
                else None
            )
            ei = (
                np.ascontiguousarray(np.imag(e_soa), dtype=np.float64)
                if e_soa is not None
                else None
            )
            cr = (
                np.ascontiguousarray(np.real(curl_soa), dtype=np.float64)
                if curl_soa is not None
                else None
            )
            ci = (
                np.ascontiguousarray(np.imag(curl_soa), dtype=np.float64)
                if curl_soa is not None
                else None
            )
            dr = (
                np.ascontiguousarray(np.real(div_soa), dtype=np.float64)
                if div_soa is not None
                else None
            )
            di = (
                np.ascontiguousarray(np.imag(div_soa), dtype=np.float64)
                if div_soa is not None
                else None
            )
            jr = (
                np.ascontiguousarray(np.real(j_soa), dtype=np.float64)
                if j_soa is not None
                else None
            )
            ji = (
                np.ascontiguousarray(np.imag(j_soa), dtype=np.float64)
                if j_soa is not None
                else None
            )
            mr = (
                np.ascontiguousarray(np.real(m_soa), dtype=np.float64)
                if m_soa is not None
                else None
            )
            mi = (
                np.ascontiguousarray(np.imag(m_soa), dtype=np.float64)
                if m_soa is not None
                else None
            )
            qer = (
                np.ascontiguousarray(np.real(qe_soa), dtype=np.float64)
                if qe_soa is not None
                else None
            )
            qei = (
                np.ascontiguousarray(np.imag(qe_soa), dtype=np.float64)
                if qe_soa is not None
                else None
            )
            clib.classical_maxwell3d_list1_p2p(
                1,
                nd,
                1 if j_soa is not None else 0,
                1 if m_soa is not None else 0,
                1 if qe_soa is not None else 0,
                0,
                1 if compute_e else 0,
                1 if compute_curl_e else 0,
                1 if compute_div_e else 0,
                float(self.helmholtz_k.real),
                float(self.helmholtz_k.imag),
                self.scale,
                tree.n_leaves,
                tree.n_src,
                tree.n_tgt,
                _i32p(tree.leaf_boxes),
                _i32p(tree.src_start),
                _i32p(tree.src_end),
                _i32p(tree.tgt_start),
                _i32p(tree.tgt_end),
                _i32p(tree.list1_offsets),
                _i32p(tree.list1_boxes) if tree.list1_boxes.size else None,
                _dp(tree.src_soa[0]),
                _dp(tree.src_soa[1]),
                _dp(tree.src_soa[2]),
                _dp(tree.tgt_soa[0]),
                _dp(tree.tgt_soa[1]),
                _dp(tree.tgt_soa[2]),
                _dp(jr),
                _dp(ji),
                _dp(mr),
                _dp(mi),
                _dp(qer),
                _dp(qei),
                None,
                None,
                _dp(er),
                _dp(ei),
                _dp(cr),
                _dp(ci),
                _dp(dr),
                _dp(di),
            )
            if e_soa is not None:
                e_soa = er + 1j * ei  # type: ignore[operator]
            if curl_soa is not None:
                curl_soa = cr + 1j * ci  # type: ignore[operator]
            if div_soa is not None:
                div_soa = dr + 1j * di  # type: ignore[operator]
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
        clib = _get_classical_clib()
        er = np.zeros((nd, 3, n_tgt), dtype=np.float64) if compute_e else None
        ei = np.zeros((nd, 3, n_tgt), dtype=np.float64) if compute_e else None
        hr = np.zeros((nd, 3, n_tgt), dtype=np.float64) if compute_h else None
        hi = np.zeros((nd, 3, n_tgt), dtype=np.float64) if compute_h else None
        jr = (
            None
            if j_in is None
            else np.ascontiguousarray(np.real(j_in), dtype=np.float64)
        )
        ji = (
            None
            if j_in is None
            else np.ascontiguousarray(np.imag(j_in), dtype=np.float64)
        )
        mr = (
            None
            if m_in is None
            else np.ascontiguousarray(np.real(m_in), dtype=np.float64)
        )
        mi = (
            None
            if m_in is None
            else np.ascontiguousarray(np.imag(m_in), dtype=np.float64)
        )
        qer = (
            None
            if qe_in is None
            else np.ascontiguousarray(np.real(qe_in), dtype=np.float64)
        )
        qei = (
            None
            if qe_in is None
            else np.ascontiguousarray(np.imag(qe_in), dtype=np.float64)
        )
        qmr = (
            None
            if qm_in is None
            else np.ascontiguousarray(np.real(qm_in), dtype=np.float64)
        )
        qmi = (
            None
            if qm_in is None
            else np.ascontiguousarray(np.imag(qm_in), dtype=np.float64)
        )
        clib.classical_maxwell3d_direct(
            0,
            nd,
            1 if j_in is not None else 0,
            1 if m_in is not None else 0,
            1 if qe_in is not None else 0,
            1 if qm_in is not None else 0,
            1 if compute_e else 0,
            1 if compute_h else 0,
            0,
            float(k_c.real),
            float(k_c.imag),
            sc,
            n_src,
            n_tgt,
            _dp(np.ascontiguousarray(src_arr[0])),
            _dp(np.ascontiguousarray(src_arr[1])),
            _dp(np.ascontiguousarray(src_arr[2])),
            _dp(np.ascontiguousarray(tgt_arr[0])),
            _dp(np.ascontiguousarray(tgt_arr[1])),
            _dp(np.ascontiguousarray(tgt_arr[2])),
            _dp(jr),
            _dp(ji),
            _dp(mr),
            _dp(mi),
            _dp(qer),
            _dp(qei),
            _dp(qmr),
            _dp(qmi),
            _dp(er),
            _dp(ei),
            _dp(hr),
            _dp(hi),
            None,
            None,
        )
        e_out = None if not compute_e else (er + 1j * ei)  # type: ignore[operator]
        h_out = None if not compute_h else (hr + 1j * hi)  # type: ignore[operator]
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
        clib = _get_classical_clib()
        er = np.zeros((nd, 3, n_tgt), dtype=np.float64) if compute_e else None
        ei = np.zeros((nd, 3, n_tgt), dtype=np.float64) if compute_e else None
        cr = np.zeros((nd, 3, n_tgt), dtype=np.float64) if compute_curl_e else None
        ci = np.zeros((nd, 3, n_tgt), dtype=np.float64) if compute_curl_e else None
        dr = np.zeros((nd, n_tgt), dtype=np.float64) if compute_div_e else None
        di = np.zeros((nd, n_tgt), dtype=np.float64) if compute_div_e else None
        jr = (
            None
            if j_in is None
            else np.ascontiguousarray(np.real(j_in), dtype=np.float64)
        )
        ji = (
            None
            if j_in is None
            else np.ascontiguousarray(np.imag(j_in), dtype=np.float64)
        )
        mr = (
            None
            if m_in is None
            else np.ascontiguousarray(np.real(m_in), dtype=np.float64)
        )
        mi = (
            None
            if m_in is None
            else np.ascontiguousarray(np.imag(m_in), dtype=np.float64)
        )
        qer = (
            None
            if qe_in is None
            else np.ascontiguousarray(np.real(qe_in), dtype=np.float64)
        )
        qei = (
            None
            if qe_in is None
            else np.ascontiguousarray(np.imag(qe_in), dtype=np.float64)
        )
        clib.classical_maxwell3d_direct(
            1,
            nd,
            1 if j_in is not None else 0,
            1 if m_in is not None else 0,
            1 if qe_in is not None else 0,
            0,
            1 if compute_e else 0,
            1 if compute_curl_e else 0,
            1 if compute_div_e else 0,
            float(k_c.real),
            float(k_c.imag),
            sc,
            n_src,
            n_tgt,
            _dp(np.ascontiguousarray(src_arr[0])),
            _dp(np.ascontiguousarray(src_arr[1])),
            _dp(np.ascontiguousarray(src_arr[2])),
            _dp(np.ascontiguousarray(tgt_arr[0])),
            _dp(np.ascontiguousarray(tgt_arr[1])),
            _dp(np.ascontiguousarray(tgt_arr[2])),
            _dp(jr),
            _dp(ji),
            _dp(mr),
            _dp(mi),
            _dp(qer),
            _dp(qei),
            None,
            None,
            _dp(er),
            _dp(ei),
            _dp(cr),
            _dp(ci),
            _dp(dr),
            _dp(di),
        )
        e_out = None if not compute_e else (er + 1j * ei)  # type: ignore[operator]
        curl_out = None if not compute_curl_e else (cr + 1j * ci)  # type: ignore[operator]
        div_out = None if not compute_div_e else (dr + 1j * di)  # type: ignore[operator]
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
        Optional :class:`~volumential.fmm.adaptive_native_fmm.AdaptiveTreeConfig`.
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
            clib = _get_classical_clib()
            clib.classical_stokes2d_list1_p2p(
                nd,
                1 if f_soa is not None else 0,
                1 if m_soa is not None else 0,
                pg,
                1 if want_p else 0,
                self.viscosity,
                sc,
                tree.n_leaves,
                tree.n_src,
                tree.n_tgt,
                _i32p(tree.leaf_boxes),
                _i32p(tree.src_start),
                _i32p(tree.src_end),
                _i32p(tree.tgt_start),
                _i32p(tree.tgt_end),
                _i32p(tree.list1_offsets),
                _i32p(tree.list1_boxes) if tree.list1_boxes.size else None,
                _dp(tree.src_soa[0]),
                _dp(tree.src_soa[1]),
                _dp(tree.tgt_soa[0]),
                _dp(tree.tgt_soa[1]),
                _dp(f_soa),
                _dp(m_soa),
                _dp(n_soa),
                _dp(vel_soa),
                _dp(pres_soa),
                _dp(grad_soa),
            )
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
        clib = _get_classical_clib()
        vel = np.zeros((nd, 2, n_tgt), dtype=np.float64)
        pres = np.zeros((nd, n_tgt), dtype=np.float64) if want_p else None
        grad = np.zeros((nd, 2, 2, n_tgt), dtype=np.float64) if pg == 2 else None
        clib.classical_stokes2d_direct(
            nd,
            1 if f_in is not None else 0,
            1 if m_in is not None else 0,
            pg,
            1 if want_p else 0,
            float(viscosity),
            sc,
            n_src,
            n_tgt,
            _dp(np.ascontiguousarray(src_arr[0])),
            _dp(np.ascontiguousarray(src_arr[1])),
            _dp(np.ascontiguousarray(tgt_arr[0])),
            _dp(np.ascontiguousarray(tgt_arr[1])),
            _dp(f_in),
            _dp(m_in),
            _dp(n_in),
            _dp(vel),
            _dp(pres),
            _dp(grad),
        )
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
        Optional :class:`~volumential.fmm.adaptive_native_fmm.AdaptiveTreeConfig`.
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
            clib = _get_classical_clib()
            clib.classical_biharmonic2d_list1_p2p(
                nd,
                1 if q_soa is not None else 0,
                1 if d_soa is not None else 0,
                pg,
                sc,
                tree.n_leaves,
                tree.n_src,
                tree.n_tgt,
                _i32p(tree.leaf_boxes),
                _i32p(tree.src_start),
                _i32p(tree.src_end),
                _i32p(tree.tgt_start),
                _i32p(tree.tgt_end),
                _i32p(tree.list1_offsets),
                _i32p(tree.list1_boxes) if tree.list1_boxes.size else None,
                _dp(tree.src_soa[0]),
                _dp(tree.src_soa[1]),
                _dp(tree.tgt_soa[0]),
                _dp(tree.tgt_soa[1]),
                _dp(q_soa),
                _dp(d_soa),
                _dp(pot_soa),
                _dp(grad_soa),
                _dp(hess_soa),
            )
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
                clib = _get_classical_clib()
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
                f0r = np.zeros((3 * nd, tree.n_tgt), dtype=np.float64)
                f0i = np.zeros((3 * nd, tree.n_tgt), dtype=np.float64)
                f1r = (
                    np.zeros((3 * nd, tree.n_tgt), dtype=np.float64)
                    if pg >= 2
                    else None
                )
                f1i = (
                    np.zeros((3 * nd, tree.n_tgt), dtype=np.float64)
                    if pg >= 2
                    else None
                )
                f2r = (
                    np.zeros((3 * nd, tree.n_tgt), dtype=np.float64)
                    if pg == 3
                    else None
                )
                f2i = (
                    np.zeros((3 * nd, tree.n_tgt), dtype=np.float64)
                    if pg == 3
                    else None
                )
                t_arr = np.zeros(7, dtype=np.float64)
                ar = np.ascontiguousarray(np.real(a_flat), dtype=np.float64)
                ai = np.ascontiguousarray(np.imag(a_flat), dtype=np.float64)
                br = np.ascontiguousarray(np.real(b_flat), dtype=np.float64)
                bi = np.ascontiguousarray(np.imag(b_flat), dtype=np.float64)
                rc = clib.classical_cauchy2d_far_eval(
                    order,
                    3 * nd,
                    has_a,
                    has_b,
                    pg,
                    tree.root_extent,
                    tree.n_boxes,
                    tree.n_leaves,
                    tree.max_depth,
                    tree.n_src,
                    tree.n_tgt,
                    l3_th,
                    l4_th,
                    _i32p(tree.level),
                    _i32p(tree.children),
                    _u8p(tree.is_leaf),
                    _dp(tree.centers),
                    _i32p(tree.level_box_starts),
                    _i32p(tree.leaf_boxes),
                    _i32p(tree.src_start),
                    _i32p(tree.src_end),
                    _i32p(tree.tgt_start),
                    _i32p(tree.tgt_end),
                    _i32p(tree.list2_offsets),
                    _i32p(tree.list2_boxes) if tree.list2_boxes.size else None,
                    _i32p(tree.list3_offsets),
                    _i32p(tree.list3_boxes) if tree.list3_boxes.size else None,
                    _i32p(tree.list4_offsets),
                    _i32p(tree.list4_boxes) if tree.list4_boxes.size else None,
                    _dp(tree.src_soa[0]),
                    _dp(tree.src_soa[1]),
                    _dp(tree.tgt_soa[0]),
                    _dp(tree.tgt_soa[1]),
                    _dp(ar),
                    _dp(ai),
                    _dp(br),
                    _dp(bi),
                    _dp(f0r),
                    _dp(f0i),
                    _dp(f1r),
                    _dp(f1i),
                    _dp(f2r),
                    _dp(f2i),
                    _dp(t_arr),
                )
                if rc != 0:
                    raise MemoryError("2D Cauchy far-field C allocation failed")
                f0 = (f0r + 1j * f0i).reshape(nd, 3, tree.n_tgt)
                f1 = None if pg < 2 else (f1r + 1j * f1i).reshape(nd, 3, tree.n_tgt)  # type: ignore[operator]
                f2 = None if pg < 3 else (f2r + 1j * f2i).reshape(nd, 3, tree.n_tgt)  # type: ignore[operator]
                p2m_s += float(t_arr[0])
                m2m_s += float(t_arr[1])
                m2l_s += float(t_arr[2])
                list3_s += float(t_arr[3])
                list4_s += float(t_arr[4])
                l2l_s += float(t_arr[5])
                l2p_s += float(t_arr[6])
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
            clib = _get_classical_clib()
            pr = np.ascontiguousarray(np.real(pot_soa), dtype=np.float64)
            pi = np.ascontiguousarray(np.imag(pot_soa), dtype=np.float64)
            gr = (
                np.ascontiguousarray(np.real(grad_soa), dtype=np.float64)
                if grad_soa is not None
                else None
            )
            gi = (
                np.ascontiguousarray(np.imag(grad_soa), dtype=np.float64)
                if grad_soa is not None
                else None
            )
            hr = (
                np.ascontiguousarray(np.real(hess_soa), dtype=np.float64)
                if hess_soa is not None
                else None
            )
            hi = (
                np.ascontiguousarray(np.imag(hess_soa), dtype=np.float64)
                if hess_soa is not None
                else None
            )
            c1r = (
                None
                if c1_s is None
                else np.ascontiguousarray(np.real(c1_s), dtype=np.float64)
            )
            c1i = (
                None
                if c1_s is None
                else np.ascontiguousarray(np.imag(c1_s), dtype=np.float64)
            )
            c2r = (
                None
                if c2_s is None
                else np.ascontiguousarray(np.real(c2_s), dtype=np.float64)
            )
            c2i = (
                None
                if c2_s is None
                else np.ascontiguousarray(np.imag(c2_s), dtype=np.float64)
            )
            d1r = (
                None
                if d1_s is None
                else np.ascontiguousarray(np.real(d1_s), dtype=np.float64)
            )
            d1i = (
                None
                if d1_s is None
                else np.ascontiguousarray(np.imag(d1_s), dtype=np.float64)
            )
            d2r = (
                None
                if d2_s is None
                else np.ascontiguousarray(np.real(d2_s), dtype=np.float64)
            )
            d2i = (
                None
                if d2_s is None
                else np.ascontiguousarray(np.imag(d2_s), dtype=np.float64)
            )
            d3r = (
                None
                if d3_s is None
                else np.ascontiguousarray(np.real(d3_s), dtype=np.float64)
            )
            d3i = (
                None
                if d3_s is None
                else np.ascontiguousarray(np.imag(d3_s), dtype=np.float64)
            )
            clib.classical_bh2d_goursat_list1_p2p(
                nd,
                1 if c1_s is not None else 0,
                1 if c2_s is not None else 0,
                1 if d1_s is not None else 0,
                1 if d2_s is not None else 0,
                1 if d3_s is not None else 0,
                pg,
                tree.n_leaves,
                tree.n_src,
                tree.n_tgt,
                _i32p(tree.leaf_boxes),
                _i32p(tree.src_start),
                _i32p(tree.src_end),
                _i32p(tree.tgt_start),
                _i32p(tree.tgt_end),
                _i32p(tree.list1_offsets),
                _i32p(tree.list1_boxes) if tree.list1_boxes.size else None,
                _dp(tree.src_soa[0]),
                _dp(tree.src_soa[1]),
                _dp(tree.tgt_soa[0]),
                _dp(tree.tgt_soa[1]),
                _dp(c1r),
                _dp(c1i),
                _dp(c2r),
                _dp(c2i),
                _dp(d1r),
                _dp(d1i),
                _dp(d2r),
                _dp(d2i),
                _dp(d3r),
                _dp(d3i),
                _dp(pr),
                _dp(pi),
                _dp(gr),
                _dp(gi),
                _dp(hr),
                _dp(hi),
            )
            pot_soa = pr + 1j * pi
            if grad_soa is not None:
                grad_soa = gr + 1j * gi  # type: ignore[operator]
            if hess_soa is not None:
                hess_soa = hr + 1j * hi  # type: ignore[operator]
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
        clib = _get_classical_clib()
        pot = np.zeros((nd, n_tgt), dtype=np.float64)
        grad = np.zeros((nd, 2, n_tgt), dtype=np.float64) if pg >= 2 else None
        hess = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
        clib.classical_biharmonic2d_direct(
            nd,
            1 if q_in is not None else 0,
            1 if d_in is not None else 0,
            pg,
            sc,
            n_src,
            n_tgt,
            _dp(np.ascontiguousarray(src_arr[0])),
            _dp(np.ascontiguousarray(src_arr[1])),
            _dp(np.ascontiguousarray(tgt_arr[0])),
            _dp(np.ascontiguousarray(tgt_arr[1])),
            _dp(q_in),
            _dp(d_in),
            _dp(pot),
            _dp(grad),
            _dp(hess),
        )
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
        clib = _get_classical_clib()
        pr = np.zeros((nd, n_tgt), dtype=np.float64)
        pi = np.zeros((nd, n_tgt), dtype=np.float64)
        gr = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg >= 2 else None
        gi = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg >= 2 else None
        hr = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
        hi = np.zeros((nd, 3, n_tgt), dtype=np.float64) if pg == 3 else None
        c1r = (
            None
            if c1_in is None
            else np.ascontiguousarray(np.real(c1_in), dtype=np.float64)
        )
        c1i = (
            None
            if c1_in is None
            else np.ascontiguousarray(np.imag(c1_in), dtype=np.float64)
        )
        c2r = (
            None
            if c2_in is None
            else np.ascontiguousarray(np.real(c2_in), dtype=np.float64)
        )
        c2i = (
            None
            if c2_in is None
            else np.ascontiguousarray(np.imag(c2_in), dtype=np.float64)
        )
        d1r = (
            None
            if d1_in is None
            else np.ascontiguousarray(np.real(d1_in), dtype=np.float64)
        )
        d1i = (
            None
            if d1_in is None
            else np.ascontiguousarray(np.imag(d1_in), dtype=np.float64)
        )
        d2r = (
            None
            if d2_in is None
            else np.ascontiguousarray(np.real(d2_in), dtype=np.float64)
        )
        d2i = (
            None
            if d2_in is None
            else np.ascontiguousarray(np.imag(d2_in), dtype=np.float64)
        )
        d3r = (
            None
            if d3_in is None
            else np.ascontiguousarray(np.real(d3_in), dtype=np.float64)
        )
        d3i = (
            None
            if d3_in is None
            else np.ascontiguousarray(np.imag(d3_in), dtype=np.float64)
        )
        clib.classical_bh2d_goursat_direct(
            nd,
            1 if c1_in is not None else 0,
            1 if c2_in is not None else 0,
            1 if d1_in is not None else 0,
            1 if d2_in is not None else 0,
            1 if d3_in is not None else 0,
            pg,
            n_src,
            n_tgt,
            _dp(np.ascontiguousarray(src_arr[0])),
            _dp(np.ascontiguousarray(src_arr[1])),
            _dp(np.ascontiguousarray(tgt_arr[0])),
            _dp(np.ascontiguousarray(tgt_arr[1])),
            _dp(c1r),
            _dp(c1i),
            _dp(c2r),
            _dp(c2i),
            _dp(d1r),
            _dp(d1i),
            _dp(d2r),
            _dp(d2i),
            _dp(d3r),
            _dp(d3i),
            _dp(pr),
            _dp(pi),
            _dp(gr),
            _dp(gi),
            _dp(hr),
            _dp(hi),
        )
        pot = pr + 1j * pi
        grad = None if pg < 2 else (gr + 1j * gi)  # type: ignore[operator]
        hess = None if pg < 3 else (hr + 1j * hi)  # type: ignore[operator]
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
