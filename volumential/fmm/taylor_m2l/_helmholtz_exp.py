# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeForm=false, reportGeneralTypeIssues=false
"""Propagating + evanescent Weyl ``monomial_exp`` M2L for 2D & 3D Helmholtz.

Implements the exact Weyl plane-wave decomposition for low-to-moderate-frequency
Helmholtz kernels (:math:`k > 0`, :math:`k b \\in (0, 6]`):

- **3D Helmholtz** (:math:`G(\\mathbf{r}) = e^{i k r} / (4\\pi r)`, :math:`z > 0`):

  .. math::

      \\frac{e^{i\\kappa_b r}}{r}
      = \\frac{i\\kappa_b}{2\\pi}\\int_0^1\\!\\!\\int_0^{2\\pi}
        e^{i\\kappa_b \\mu z + i\\kappa_b\\sqrt{1-\\mu^2}(x\\cos\\phi+y\\sin\\phi)}
        \\,d\\phi\\,d\\mu
      + \\frac{1}{\\pi}\\operatorname{Re}\\int_0^\\infty\\!\\!\\int_0^\\pi
        e^{-\\lambda z + i\\sqrt{\\lambda^2+\\kappa_b^2}(x\\cos\\phi+y\\sin\\phi)}
        \\,d\\phi\\,d\\lambda.

  Neither integral has a branch-point singularity: the propagating integral in
  :math:`\\mu = \\cos\\theta \\in [0, 1]` is entire and integrated via smooth
  Gauss--Legendre quadrature, while the purely real evanescent integral reuses
  precomputed generalized Gaussian radial nodes :math:`(\\lambda_j, w_j)` with
  transverse wavenumber :math:`\\xi_j = \\sqrt{\\lambda_j^2 + \\kappa_b^2}`.

- **2D Helmholtz** (:math:`G(\\mathbf{r}) = \\tfrac{i}{4} H_0^{(1)}(k r)`,
  :math:`y > 0`):

  .. math::

      \\frac{i}{4} H_0^{(1)}(\\kappa_b r)
      = \\frac{i}{4\\pi}\\int_{-\\pi/2}^{\\pi/2}
        e^{i\\kappa_b (x\\sin\\theta + y\\cos\\theta)}\\,d\\theta
      + \\frac{1}{2\\pi}\\int_0^\\infty
        e^{-(\\kappa_b\\sinh u) y}\\cos\\big((\\kappa_b\\cosh u) x\\big)\\,du.

  The hyperbolic-sine substitution :math:`\\lambda = \\kappa_b\\sinh u` removes
  the :math:`\\lambda = 0` square-root singularity uniformly for arbitrarily
  small :math:`\\kappa_b \\to 0^+`.

Both the OpenCL (register-resident Reinsch Goertzel--Clenshaw) and Native-C
AVX-512 (unit-stride SIMD) backends are supported with zero dense azimuthal or
98-offset shift tables.
"""

from __future__ import annotations

import contextlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise
from typing import Any

import numpy as np
from loopty import (
    Arr,
    DType,
    Fin,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)
from loopty.math import where
from numpy.polynomial.legendre import leggauss

import pyopencl as cl
import pyopencl.array as cla

from volumential._runtime.device import collect_events, to_host
from volumential._runtime.native_c_backend import (
    HostScratchPool,
    NativeCKernel,
    compile_native_c_schedule,
    zero_array_native_c,
)
from volumential._runtime.schedule import parallel_2d
from volumential.fmm.taylor_m2l.kernels import (
    _parallel_2d_from_base,
    launch_2d,
    taylor_sparse_apply_schedule,
)


#: Maximum dimensionless box wavenumber :math:`k b` handled by symbolic
#: propagating + evanescent ``monomial_exp`` M2L before falling back to ``svd``.
HELMHOLTZ_MONOMIAL_EXP_MAX_KB: float = 6.0


def helmholtz_supports_monomial_exp(dim: int, max_kb: float) -> bool:
    """Return ``True`` when 2D/3D Helmholtz is within the ``monomial_exp`` band."""
    return (
        int(dim) in (2, 3)
        and 0.0 < float(max_kb) <= HELMHOLTZ_MONOMIAL_EXP_MAX_KB + 1e-12
    )


# ---------------------------------------------------------------------------
# 1. Exact Weyl Quadrature Builders (Evanescent & Propagating)
# ---------------------------------------------------------------------------


def build_helmholtz_evanescent_radial_nodes(
    tol: float, kb: float, dim: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build evanescent radial nodes ``(xi, s_decay, rad_weights)`` for 2D or 3D
    Helmholtz.

    - ``dim == 2``: :math:`s = \\kappa_b\\sinh u`, :math:`\\xi = \\kappa_b\\cosh u`,
      composite Gauss--Legendre in :math:`u \\in [0, u_{\\max}]` with
      :math:`d\\lambda / \\sqrt{\\lambda^2 + \\kappa_b^2} = du` (uniformly smooth
      as :math:`\\kappa_b \\to 0^+`).
    - ``dim == 3``: precomputed generalized Gaussian radial nodes
      :math:`(s_j, w_j)` with transverse wavenumber
      :math:`\\xi_j = \\sqrt{s_j^2 + \\kappa_b^2}` (zero singularity at
      :math:`s = 0`).
    """
    kb_f = float(kb)
    if kb_f <= 0.0:
        raise ValueError(f"Helmholtz wavenumber kb must be positive, got {kb!r}")
    n_digits = max(2, math.ceil(-math.log10(max(float(tol), 1e-13))))

    if int(dim) == 2:
        s_max = max(4.0, -math.log(max(float(tol), 1e-13)) + 4.0)
        u_max = math.asinh(s_max / kb_f)
        edges = [0.0]
        u = 0.0
        while u < u_max - 1e-12:
            u_step_u = u + 2.0
            u_step_s = math.asinh(math.sinh(u) + 3.2 / kb_f)
            nxt = min(u_max, u_step_u, u_step_s)
            edges.append(nxt)
            u = nxt
        n_per = max(5, min(15, n_digits + 3))
        t_gl, w_gl = leggauss(n_per)
        us: list[np.ndarray] = []
        ws: list[np.ndarray] = []
        for a, b in pairwise(edges):
            us.append(0.5 * (b - a) * t_gl + 0.5 * (a + b))
            ws.append(0.5 * (b - a) * w_gl)
        u_arr = np.concatenate(us)
        w_eff = np.concatenate(ws)
        s_dec = kb_f * np.sinh(u_arr)
        xi_arr = kb_f * np.cosh(u_arr)
        return xi_arr, s_dec, w_eff

    if int(dim) == 3:
        from volumential.fmm.taylor_m2l.operators import _PRECOMPUTED_LAPLACE_GGQ

        k_ggq = min(10, max(2, n_digits + (1 if n_digits >= 8 else 0)))
        lam_t, w_t, _, _, _ = _PRECOMPUTED_LAPLACE_GGQ[k_ggq]
        s_dec = np.asarray(lam_t, dtype=np.float64)
        w_eff = np.asarray(w_t, dtype=np.float64)
        xi_arr = np.sqrt(s_dec * s_dec + kb_f * kb_f)
        return xi_arr, s_dec, w_eff

    raise ValueError(f"Helmholtz evanescent quadrature supports dim 2/3, got {dim}")


@dataclass(frozen=True)
class HelmholtzPropQuadratureRule:
    """Propagating-band Weyl quadrature rule for 2D or 3D Helmholtz."""

    tol: float
    kb: float
    dim: int
    xi: np.ndarray
    kz: np.ndarray
    rad_weights: np.ndarray
    ring_counts_by_axis: tuple[np.ndarray, ...]
    ring_of_mode_by_axis: tuple[np.ndarray, ...]
    ring_starts_by_axis: tuple[np.ndarray, ...]
    phi_mode_by_axis: tuple[np.ndarray, ...]
    cos_phi_by_axis: tuple[np.ndarray, ...]
    sin_phi_by_axis: tuple[np.ndarray, ...]
    kz_mode_by_axis: tuple[np.ndarray, ...]
    k_u_by_axis: tuple[np.ndarray, ...]
    k_v_by_axis: tuple[np.ndarray, ...]
    mode_counts_by_axis: tuple[int, ...]

    @property
    def n_lam(self) -> int:
        """Number of propagating radial rings."""
        return int(self.xi.size)

    @property
    def table_bytes_f64(self) -> int:
        """Exact FP64 byte size of all stored 1D propagating quadrature tables."""
        total = self.xi.nbytes + self.kz.nbytes + self.rad_weights.nbytes
        for ax in range(self.dim):
            total += (
                self.phi_mode_by_axis[ax].nbytes
                + self.cos_phi_by_axis[ax].nbytes
                + self.sin_phi_by_axis[ax].nbytes
                + self.kz_mode_by_axis[ax].nbytes
                + self.k_u_by_axis[ax].nbytes
                + self.k_v_by_axis[ax].nbytes
            )
        return int(total)


@lru_cache(maxsize=64)
def _build_helmholtz_prop_quadrature_cached(
    tol_key: float, kb_key: float, dim: int
) -> HelmholtzPropQuadratureRule:
    """Build and cache :class:`HelmholtzPropQuadratureRule`."""
    d = int(dim)
    tol = float(tol_key)
    kb = float(kb_key)
    if d not in (2, 3):
        raise ValueError(
            f"Helmholtz propagating quadrature supports dim 2/3, got {dim}"
        )
    if kb <= 0.0:
        raise ValueError(f"Helmholtz wavenumber kb must be positive, got {kb!r}")

    n_digits = max(2, math.ceil(-math.log10(max(tol, 1e-13))))
    if d == 2:
        n_p = max(6, math.ceil(2.5 * kb + 1.5 * n_digits + 2))
        t_gl, w_gl = leggauss(n_p)
        th = 0.25 * math.pi * (t_gl + 1.0)
        w_rad = 0.25 * math.pi * w_gl
        kz = kb * np.cos(th)
        xi = kb * np.sin(th)
        twos = np.full(n_p, 2, dtype=np.int32)
        m_axes: tuple[np.ndarray, ...] = (twos, twos.copy())
    else:
        n_p = max(
            6,
            math.ceil(2.8 * kb + 1.3 * n_digits + 3)
            if n_digits >= 8
            else math.ceil(2.6 * kb + 1.2 * n_digits + 2),
        )
        t_gl, w_gl = leggauss(n_p)
        mu = 0.5 * (t_gl + 1.0)
        w_rad = 0.5 * w_gl * kb
        kz = kb * mu
        xi = kb * np.sqrt(np.maximum(1.0 - mu * mu, 0.0))
        margin = 1.6 + 0.45 * n_digits
        m_list: list[np.ndarray] = []
        for rho_max in (math.sqrt(32.0), math.sqrt(20.0), math.sqrt(8.0)):
            h = np.maximum(2, np.ceil(0.69 * xi * rho_max + margin).astype(np.int32))
            m_list.append(2 * h)
        m_axes = tuple(m_list)

    n_lam = int(xi.size)
    ring_of_list: list[np.ndarray] = []
    ring_starts_list: list[np.ndarray] = []
    phi_list: list[np.ndarray] = []
    cos_phi_list: list[np.ndarray] = []
    sin_phi_list: list[np.ndarray] = []
    kz_mode_list: list[np.ndarray] = []
    ku_list: list[np.ndarray] = []
    kv_list: list[np.ndarray] = []
    mode_counts: list[int] = []

    for m_arr in m_axes:
        starts = np.zeros(n_lam + 1, dtype=np.int32)
        np.cumsum(m_arr, out=starts[1:])
        n_exp = int(starts[-1])
        mode_counts.append(n_exp)

        ring_of = np.empty(n_exp, dtype=np.int32)
        phi_m = np.empty(n_exp, dtype=np.float64)
        cos_p = np.empty(n_exp, dtype=np.float64)
        sin_p = np.empty(n_exp, dtype=np.float64)
        kz_m = np.empty(n_exp, dtype=np.float64)
        ku_m = np.empty(n_exp, dtype=np.float64)
        kv_m = np.empty(n_exp, dtype=np.float64)

        for k in range(n_lam):
            mk = int(m_arr[k])
            i0, i1 = int(starts[k]), int(starts[k + 1])
            # Full-circle uniform grid phi_ell = ell * (2*pi / M_k); for 2D
            # (M_k = 2) this gives phi = {0, pi} -> cos(phi) = {+1, -1}, sin = 0!
            phis = np.arange(mk, dtype=np.float64) * (2.0 * math.pi / float(mk))
            c_a = np.cos(phis)
            s_a = np.zeros(mk, dtype=np.float64) if d == 2 else np.sin(phis)
            ring_of[i0:i1] = k
            phi_m[i0:i1] = phis
            cos_p[i0:i1] = c_a
            sin_p[i0:i1] = s_a
            kz_m[i0:i1] = kz[k]
            ku_m[i0:i1] = xi[k] * c_a
            kv_m[i0:i1] = xi[k] * s_a

        ring_of_list.append(ring_of)
        ring_starts_list.append(starts)
        phi_list.append(phi_m)
        cos_phi_list.append(cos_p)
        sin_phi_list.append(sin_p)
        kz_mode_list.append(kz_m)
        ku_list.append(ku_m)
        kv_list.append(kv_m)

    for grp in (
        m_axes,
        ring_of_list,
        ring_starts_list,
        phi_list,
        cos_phi_list,
        sin_phi_list,
        kz_mode_list,
        ku_list,
        kv_list,
    ):
        for arr in grp:
            arr.setflags(write=False)
    for arr in (xi, kz, w_rad):
        arr.setflags(write=False)

    return HelmholtzPropQuadratureRule(
        tol=tol,
        kb=kb,
        dim=d,
        xi=xi,
        kz=kz,
        rad_weights=w_rad,
        ring_counts_by_axis=m_axes,
        ring_of_mode_by_axis=tuple(ring_of_list),
        ring_starts_by_axis=tuple(ring_starts_list),
        phi_mode_by_axis=tuple(phi_list),
        cos_phi_by_axis=tuple(cos_phi_list),
        sin_phi_by_axis=tuple(sin_phi_list),
        kz_mode_by_axis=tuple(kz_mode_list),
        k_u_by_axis=tuple(ku_list),
        k_v_by_axis=tuple(kv_list),
        mode_counts_by_axis=tuple(mode_counts),
    )


def build_helmholtz_prop_quadrature(
    tol: float, kb: float, dim: int = 3
) -> HelmholtzPropQuadratureRule:
    """Return cached :class:`HelmholtzPropQuadratureRule` for ``(tol, kb, dim)``."""
    tol_key = float(f"{float(tol):.6g}")
    kb_key = float(kb)
    return _build_helmholtz_prop_quadrature_cached(tol_key, kb_key, int(dim))


# ---------------------------------------------------------------------------
# 2. Device & Host Mirror Tables for Propagating Band
# ---------------------------------------------------------------------------


@dataclass
class HelmholtzPropDeviceOps:
    """Device-resident compact 1D propagating-band tables for one tree level."""

    rule: HelmholtzPropQuadratureRule
    work_dtype: np.dtype[Any]
    xi_pows_dev: cla.Array
    kz_rho_dev: cla.Array
    jm_ring_dev: cla.Array
    jm_is_odd_dev: cla.Array
    ring_of_mode_dev: tuple[cla.Array, ...]
    ring_mode_rev_idx_dev: tuple[cla.Array, ...]
    ring_valid_dev: tuple[cla.Array, ...]
    e2t_reinsch_coeff_dev: tuple[cla.Array, ...]
    e2t_reinsch_sgn_dev: tuple[cla.Array, ...]
    e2t_half_c_dev: tuple[cla.Array, ...]
    e2t_sin_c_dev: tuple[cla.Array, ...]
    e2t_w_scale_dev: tuple[cla.Array, ...]
    cos_phi_dev: tuple[cla.Array, ...]
    sin_phi_dev: tuple[cla.Array, ...]
    c2_mode_dev: tuple[cla.Array, ...]
    s2_mode_dev: tuple[cla.Array, ...]
    sgn2_mode_dev: tuple[cla.Array, ...]
    coef2_mode_dev: tuple[cla.Array, ...]
    dec_re_pow_dev: tuple[cla.Array, ...]
    dec_im_pow_dev: tuple[cla.Array, ...]
    u_re_pow_dev: tuple[cla.Array, ...]
    u_im_pow_dev: tuple[cla.Array, ...]
    v_re_pow_dev: tuple[cla.Array, ...]
    v_im_pow_dev: tuple[cla.Array, ...]


def upload_helmholtz_prop_ops(
    queue: cl.CommandQueue,
    rule: HelmholtzPropQuadratureRule,
    order: int,
    n_m: int,
    rho: float,
    work_dtype: np.dtype[Any],
) -> HelmholtzPropDeviceOps:
    """Upload compact 1D propagating-band tables to *queue*."""
    dt = np.dtype(work_dtype)
    d = rule.dim
    p = int(order)
    n_lam = rule.n_lam

    xi_rho = np.asarray(rho * rule.xi, dtype=np.float64)
    kz_rho = np.asarray(rho * rule.kz, dtype=np.float64)
    xi_pows = np.ones((5, n_lam), dtype=np.float64)
    for kb_idx in range(5):
        pwr = 1 << kb_idx
        if (d == 3 and (pwr <= p or kb_idx <= 1)) or (d == 2 and kb_idx <= 1):
            xi_pows[kb_idx, :] = xi_rho**pwr

    m_arr = np.arange(n_m, dtype=np.int32)
    m_f = m_arr.astype(np.float64)
    jm_ring_np = np.repeat(np.arange(n_lam, dtype=np.int32), n_m)
    jm_is_odd_np = np.tile((m_arr & 1).astype(np.int32), n_lam)

    ring_of_devs: list[cla.Array] = []
    ring_rev_devs: list[cla.Array] = []
    ring_val_devs: list[cla.Array] = []
    rc_devs: list[cla.Array] = []
    rs_devs: list[cla.Array] = []
    hc_devs: list[cla.Array] = []
    sc_devs: list[cla.Array] = []
    ws_devs: list[cla.Array] = []
    c1_devs: list[cla.Array] = []
    s1_devs: list[cla.Array] = []
    c2_devs: list[cla.Array] = []
    s2_devs: list[cla.Array] = []
    sgn2_devs: list[cla.Array] = []
    coef2_devs: list[cla.Array] = []
    dec_re_devs: list[cla.Array] = []
    dec_im_devs: list[cla.Array] = []
    u_re_devs: list[cla.Array] = []
    u_im_devs: list[cla.Array] = []
    v_re_devs: list[cla.Array] = []
    v_im_devs: list[cla.Array] = []

    p_idx = np.arange(4, dtype=np.float64)[:, None]
    dd_vals = np.array([[2.0], [3.0]], dtype=np.float64)

    for ax in range(d):
        ring_of_devs.append(
            cla.to_device(queue, np.ascontiguousarray(rule.ring_of_mode_by_axis[ax]))
        )
        starts = rule.ring_starts_by_axis[ax]
        m_cnts = rule.ring_counts_by_axis[ax]
        c1_ax = np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64)
        s1_ax = np.asarray(rule.sin_phi_by_axis[ax], dtype=np.float64)
        c2_ax = c1_ax * c1_ax - s1_ax * s1_ax
        s2_ax = 2.0 * s1_ax * c1_ax
        pos2_ax = c2_ax >= 0.0
        sgn2_ax = np.where(pos2_ax, 1.0, -1.0)
        coef2_ax = np.where(pos2_ax, -4.0 * s1_ax * s1_ax, 4.0 * c1_ax * c1_ax)
        c1_devs.append(cla.to_device(queue, np.ascontiguousarray(c1_ax, dtype=dt)))
        s1_devs.append(cla.to_device(queue, np.ascontiguousarray(s1_ax, dtype=dt)))
        c2_devs.append(cla.to_device(queue, np.ascontiguousarray(c2_ax, dtype=dt)))
        s2_devs.append(cla.to_device(queue, np.ascontiguousarray(s2_ax, dtype=dt)))
        sgn2_devs.append(
            cla.to_device(queue, np.ascontiguousarray(sgn2_ax, dtype=dt))
        )
        coef2_devs.append(
            cla.to_device(queue, np.ascontiguousarray(coef2_ax, dtype=dt))
        )

        n_rmax = int(np.max(m_cnts))
        rev_dense = np.zeros((n_lam, n_rmax), dtype=np.int32)
        val_dense = np.zeros((n_lam, n_rmax), dtype=dt)
        r_coeff = np.empty((n_lam, n_m), dtype=np.float64)
        r_sgn = np.empty((n_lam, n_m), dtype=np.float64)
        half_c = np.empty((n_lam, n_m), dtype=np.float64)
        sin_c = np.empty((n_lam, n_m), dtype=np.float64)
        w_sc_arr = np.empty((n_lam, n_m), dtype=np.float64)

        for k_ring in range(n_lam):
            s0 = int(starts[k_ring])
            s1 = int(starts[k_ring + 1])
            mk = s1 - s0
            pad = n_rmax - mk
            rev_dense[k_ring, :pad] = s0
            rev_dense[k_ring, pad:] = np.arange(s1 - 1, s0 - 1, -1, dtype=np.int32)
            val_dense[k_ring, pad:] = dt.type(1.0)

            dphi = 2.0 * math.pi / float(mk)
            beta = m_f * dphi
            cb = np.cos(beta)
            sb = np.sin(beta)
            hb = 0.5 * beta
            sh = np.sin(hb)
            ch = np.cos(hb)
            pos = cb >= 0.0
            sgn_v = np.where(pos, 1.0, -1.0)
            coeff_v = np.where(pos, -4.0 * sh * sh, 4.0 * ch * ch)
            r_sgn[k_ring] = sgn_v
            r_coeff[k_ring] = coeff_v
            # Unified zero-cancellation Reinsch endpoint coeffs for phi_l = l*dphi
            half_c[k_ring] = -0.5 * sgn_v * coeff_v
            sin_c[k_ring] = (
                np.zeros(n_m, dtype=np.float64) if d == 2 else (sgn_v * sb)
            )
            w_base = float(rule.rad_weights[k_ring]) / float(mk)
            if d == 2:
                w_sc_arr[k_ring, 0] = w_base
                w_sc_arr[k_ring, 1] = w_base
                if n_m > 2:
                    w_sc_arr[k_ring, 2:] = 0.0
            else:
                w_sc_arr[k_ring] = w_base

        ring_rev_devs.append(cla.to_device(queue, np.ascontiguousarray(rev_dense)))
        ring_val_devs.append(cla.to_device(queue, np.ascontiguousarray(val_dense)))
        rc_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_coeff.ravel(), dtype=dt))
        )
        rs_devs.append(
            cla.to_device(queue, np.ascontiguousarray(r_sgn.ravel(), dtype=dt))
        )
        hc_devs.append(
            cla.to_device(queue, np.ascontiguousarray(half_c.ravel(), dtype=dt))
        )
        sc_devs.append(
            cla.to_device(queue, np.ascontiguousarray(sin_c.ravel(), dtype=dt))
        )
        ws_devs.append(
            cla.to_device(queue, np.ascontiguousarray(w_sc_arr.ravel(), dtype=dt))
        )

        # Absorb global propagating factor i into axial shift:
        # i * exp(i * kz * dd) = -sin(kz * dd) + i * cos(kz * dd).
        kz_m = rule.kz_mode_by_axis[ax]
        ang_d = dd_vals * kz_m[None, :]
        dec_re_devs.append(
            cla.to_device(queue, np.ascontiguousarray(-np.sin(ang_d), dtype=dt))
        )
        dec_im_devs.append(
            cla.to_device(queue, np.ascontiguousarray(np.cos(ang_d), dtype=dt))
        )

        ku = rule.k_u_by_axis[ax]
        kv = rule.k_v_by_axis[ax]
        u_re_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.cos(p_idx * ku[None, :]), dtype=dt)
            )
        )
        u_im_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.sin(p_idx * ku[None, :]), dtype=dt)
            )
        )
        v_re_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.cos(p_idx * kv[None, :]), dtype=dt)
            )
        )
        v_im_devs.append(
            cla.to_device(
                queue, np.ascontiguousarray(np.sin(p_idx * kv[None, :]), dtype=dt)
            )
        )

    return HelmholtzPropDeviceOps(
        rule=rule,
        work_dtype=dt,
        xi_pows_dev=cla.to_device(queue, np.ascontiguousarray(xi_pows, dtype=dt)),
        kz_rho_dev=cla.to_device(queue, np.ascontiguousarray(kz_rho, dtype=dt)),
        jm_ring_dev=cla.to_device(queue, np.ascontiguousarray(jm_ring_np)),
        jm_is_odd_dev=cla.to_device(queue, np.ascontiguousarray(jm_is_odd_np)),
        ring_of_mode_dev=tuple(ring_of_devs),
        ring_mode_rev_idx_dev=tuple(ring_rev_devs),
        ring_valid_dev=tuple(ring_val_devs),
        e2t_reinsch_coeff_dev=tuple(rc_devs),
        e2t_reinsch_sgn_dev=tuple(rs_devs),
        e2t_half_c_dev=tuple(hc_devs),
        e2t_sin_c_dev=tuple(sc_devs),
        e2t_w_scale_dev=tuple(ws_devs),
        cos_phi_dev=tuple(c1_devs),
        sin_phi_dev=tuple(s1_devs),
        c2_mode_dev=tuple(c2_devs),
        s2_mode_dev=tuple(s2_devs),
        sgn2_mode_dev=tuple(sgn2_devs),
        coef2_mode_dev=tuple(coef2_devs),
        dec_re_pow_dev=tuple(dec_re_devs),
        dec_im_pow_dev=tuple(dec_im_devs),
        u_re_pow_dev=tuple(u_re_devs),
        u_im_pow_dev=tuple(u_im_devs),
        v_re_pow_dev=tuple(v_re_devs),
        v_im_pow_dev=tuple(v_im_devs),
    )


# ---------------------------------------------------------------------------
# 3. Declarative Loopty Kernels for Propagating Band (OpenCL & Native-C)
# ---------------------------------------------------------------------------

(
    _n_boxes,
    _n_src_boxes,
    _n_tgt_boxes,
    _n_rad,
    _n_lam,
    _n_m,
    _n_ch_p,
    _n_exp,
    _n_cids,
    _n_rmax,
    _n_jm,
    _n_p_even,
    _n_p_odd,
) = dims(
    "n_boxes n_src_boxes n_tgt_boxes n_rad n_lam n_m n_ch_p "
    "n_exp n_cids n_rmax n_jm n_p_even n_p_odd"
)

_pairs = Ragged("pairs")
_ring_modes = Ragged("ring_modes")

T_val = DType("T_val", default=Real, kind="floating")
T_mat = DType("T_mat", default=Real, kind="floating")
T_out = DType("T_out", default=Real, kind="floating")


@kernel
def helmholtz_prop_t2e_radial_kernel(
    f_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_rad], Fin[_n_ch_p], T_val],
    f_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_rad], Fin[_n_ch_p], T_val],
    xi_pows: Arr[Fin[5], Fin[_n_lam], T_mat],
    kz_rho: Arr[Fin[_n_lam], T_mat],
    ch_bits_lsb: Arr[Fin[5], Fin[_n_ch_p], np.int32],
    c_pos_re: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_out],
    c_pos_im: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_out],
    c_neg_re: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_out],
    c_neg_im: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_out],
):
    """Evaluate propagating Helmholtz T2E radial polynomials via register Horner.

    Combines ``g=0`` and ``g=1`` slots with ``(-i * rho * k_z)^g`` for ``+d``
    and ``(+i * rho * k_z)^g`` for ``-d`` in one pass.
    """
    nr = f_re.dom[0, 0].size
    acc = Arr.zeros(
        (c_pos_re.dom.size, c_pos_re.dom[0].size, nr, c_pos_re.dom[0, 0].size, 4),
        dtype=T_out,
    )
    for b in c_pos_re.dom:
        for j in c_pos_re.dom[b]:
            for r in f_re.dom[b, 0]:
                for c in c_pos_re.dom[b, j]:
                    if r == 0:
                        acc[b, j, r, c, 0] = f_re[b, 0, r, c]
                        acc[b, j, r, c, 1] = f_re[b, 1, r, c]
                        acc[b, j, r, c, 2] = f_im[b, 0, r, c]
                        acc[b, j, r, c, 3] = f_im[b, 1, r, c]
                    else:
                        x2 = xi_pows[1, j]
                        acc[b, j, r, c, 0] = (
                            acc[b, j, r - 1, c, 0] * x2 + f_re[b, 0, r, c]
                        )
                        acc[b, j, r, c, 1] = (
                            acc[b, j, r - 1, c, 1] * x2 + f_re[b, 1, r, c]
                        )
                        acc[b, j, r, c, 2] = (
                            acc[b, j, r - 1, c, 2] * x2 + f_im[b, 0, r, c]
                        )
                        acc[b, j, r, c, 3] = (
                            acc[b, j, r - 1, c, 3] * x2 + f_im[b, 1, r, c]
                        )
                    if r == nr - 1:
                        lm = (
                            where(ch_bits_lsb[0, c] != 0, xi_pows[0, j], 1.0)
                            * where(ch_bits_lsb[1, c] != 0, xi_pows[1, j], 1.0)
                            * where(ch_bits_lsb[2, c] != 0, xi_pows[2, j], 1.0)
                            * where(ch_bits_lsb[3, c] != 0, xi_pows[3, j], 1.0)
                            * where(ch_bits_lsb[4, c] != 0, xi_pows[4, j], 1.0)
                        )
                        kr = lm * kz_rho[j]
                        er = lm * acc[b, j, r, c, 0]
                        or_ = kr * acc[b, j, r, c, 1]
                        ei = lm * acc[b, j, r, c, 2]
                        oi = kr * acc[b, j, r, c, 3]
                        c_pos_re[b, j, c] = er + oi
                        c_pos_im[b, j, c] = ei - or_
                        c_neg_re[b, j, c] = er - oi
                        c_neg_im[b, j, c] = ei + or_


@kernel
def helmholtz_prop_t2e_azimuthal_rec_kernel(
    c_re: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[2], Fin[_n_m], T_val],
    c_im: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[2], Fin[_n_m], T_val],
    ring_of_mode: Arr[Fin[_n_exp], Fin[_n_lam]],
    cos_phi: Arr[Fin[_n_exp], T_mat],
    sin_phi: Arr[Fin[_n_exp], T_mat],
    c2_mode: Arr[Fin[_n_exp], T_mat],
    s2_mode: Arr[Fin[_n_exp], T_mat],
    sgn2_mode: Arr[Fin[_n_exp], T_mat],
    coef2_mode: Arr[Fin[_n_exp], T_mat],
    even_m_rev: Arr[Fin[_n_p_even], Fin[_n_m]],
    odd_m_rev: Arr[Fin[_n_p_odd], Fin[_n_m]],
    zero_m: Arr[Fin[1], Fin[_n_m]],
    w_re: Arr[Fin[_n_boxes], Fin[_n_exp], T_out],
    w_im: Arr[Fin[_n_boxes], Fin[_n_exp], T_out],
):
    """Synthesize full-circle propagating plane waves via Reinsch recurrence."""
    n_pe = even_m_rev.dom.size
    n_po = odd_m_rev.dom.size
    se = Arr.zeros((w_re.dom.size, w_re.dom[0].size, n_pe, 8), dtype=T_out)
    so = Arr.zeros((w_re.dom.size, w_re.dom[0].size, n_po, 8), dtype=T_out)
    for b in w_re.dom:
        for mu in w_re.dom[b]:
            j = ring_of_mode[mu]
            m0 = zero_m[0]
            c1 = let(cos_phi[mu])
            s1 = let(sin_phi[mu])
            c2 = let(c2_mode[mu])
            s2 = let(s2_mode[mu])
            sgn2 = let(sgn2_mode[mu])
            coef2 = let(coef2_mode[mu])
            ev_out = scratch(Fin[2], dtype=T_out)
            ev_out[0] = 0.0
            ev_out[1] = 0.0
            for e in even_m_rev.dom:
                me = even_m_rev[e]
                if e == 0:
                    se[b, mu, e, 0] = c_re[b, j, 0, me]
                    se[b, mu, e, 1] = c_re[b, j, 0, me]
                    se[b, mu, e, 2] = c_re[b, j, 1, me]
                    se[b, mu, e, 3] = c_re[b, j, 1, me]
                    se[b, mu, e, 4] = c_im[b, j, 0, me]
                    se[b, mu, e, 5] = c_im[b, j, 0, me]
                    se[b, mu, e, 6] = c_im[b, j, 1, me]
                    se[b, mu, e, 7] = c_im[b, j, 1, me]
                else:
                    se[b, mu, e, 0] = (
                        c_re[b, j, 0, me]
                        + coef2 * se[b, mu, e - 1, 1]
                        + sgn2 * se[b, mu, e - 1, 0]
                    )
                    se[b, mu, e, 1] = se[b, mu, e, 0] + sgn2 * se[b, mu, e - 1, 1]
                    se[b, mu, e, 2] = (
                        c_re[b, j, 1, me]
                        + coef2 * se[b, mu, e - 1, 3]
                        + sgn2 * se[b, mu, e - 1, 2]
                    )
                    se[b, mu, e, 3] = se[b, mu, e, 2] + sgn2 * se[b, mu, e - 1, 3]
                    se[b, mu, e, 4] = (
                        c_im[b, j, 0, me]
                        + coef2 * se[b, mu, e - 1, 5]
                        + sgn2 * se[b, mu, e - 1, 4]
                    )
                    se[b, mu, e, 5] = se[b, mu, e, 4] + sgn2 * se[b, mu, e - 1, 5]
                    se[b, mu, e, 6] = (
                        c_im[b, j, 1, me]
                        + coef2 * se[b, mu, e - 1, 7]
                        + sgn2 * se[b, mu, e - 1, 6]
                    )
                    se[b, mu, e, 7] = se[b, mu, e, 6] + sgn2 * se[b, mu, e - 1, 7]
                if e == n_pe - 1:
                    ev_out[0] = (
                        c_re[b, j, 0, m0]
                        + sgn2 * se[b, mu, e, 0]
                        + (c2 - sgn2) * se[b, mu, e, 1]
                        + s2 * se[b, mu, e, 3]
                    )
                    ev_out[1] = (
                        c_im[b, j, 0, m0]
                        + sgn2 * se[b, mu, e, 4]
                        + (c2 - sgn2) * se[b, mu, e, 5]
                        + s2 * se[b, mu, e, 7]
                    )
            for o in odd_m_rev.dom:
                mo = odd_m_rev[o]
                if o == 0:
                    so[b, mu, o, 0] = c_re[b, j, 0, mo]
                    so[b, mu, o, 1] = c_re[b, j, 0, mo]
                    so[b, mu, o, 2] = c_re[b, j, 1, mo]
                    so[b, mu, o, 3] = c_re[b, j, 1, mo]
                    so[b, mu, o, 4] = c_im[b, j, 0, mo]
                    so[b, mu, o, 5] = c_im[b, j, 0, mo]
                    so[b, mu, o, 6] = c_im[b, j, 1, mo]
                    so[b, mu, o, 7] = c_im[b, j, 1, mo]
                else:
                    so[b, mu, o, 0] = (
                        c_re[b, j, 0, mo]
                        + coef2 * so[b, mu, o - 1, 1]
                        + sgn2 * so[b, mu, o - 1, 0]
                    )
                    so[b, mu, o, 1] = so[b, mu, o, 0] + sgn2 * so[b, mu, o - 1, 1]
                    so[b, mu, o, 2] = (
                        c_re[b, j, 1, mo]
                        + coef2 * so[b, mu, o - 1, 3]
                        + sgn2 * so[b, mu, o - 1, 2]
                    )
                    so[b, mu, o, 3] = so[b, mu, o, 2] + sgn2 * so[b, mu, o - 1, 3]
                    so[b, mu, o, 4] = (
                        c_im[b, j, 0, mo]
                        + coef2 * so[b, mu, o - 1, 5]
                        + sgn2 * so[b, mu, o - 1, 4]
                    )
                    so[b, mu, o, 5] = so[b, mu, o, 4] + sgn2 * so[b, mu, o - 1, 5]
                    so[b, mu, o, 6] = (
                        c_im[b, j, 1, mo]
                        + coef2 * so[b, mu, o - 1, 7]
                        + sgn2 * so[b, mu, o - 1, 6]
                    )
                    so[b, mu, o, 7] = so[b, mu, o, 6] + sgn2 * so[b, mu, o - 1, 7]
                if o == n_po - 1:
                    oc_r = where(
                        sgn2 > 0.0,
                        so[b, mu, o, 0],
                        2.0 * so[b, mu, o, 1] - so[b, mu, o, 0],
                    )
                    os_r = where(
                        sgn2 > 0.0,
                        2.0 * so[b, mu, o, 3] - so[b, mu, o, 2],
                        so[b, mu, o, 2],
                    )
                    oc_i = where(
                        sgn2 > 0.0,
                        so[b, mu, o, 4],
                        2.0 * so[b, mu, o, 5] - so[b, mu, o, 4],
                    )
                    os_i = where(
                        sgn2 > 0.0,
                        2.0 * so[b, mu, o, 7] - so[b, mu, o, 6],
                        so[b, mu, o, 6],
                    )
                    od_r = oc_r * c1 + os_r * s1
                    od_i = oc_i * c1 + os_i * s1
                    w_re[b, mu] = ev_out[0] - od_i
                    w_im[b, mu] = ev_out[1] + od_r


@kernel
def helmholtz_prop_e2e_sep_csr_kernel(
    w_re: Arr[Fin[_n_src_boxes], Fin[_n_exp], T_val],
    w_im: Arr[Fin[_n_src_boxes], Fin[_n_exp], T_val],
    dec_re_pow: Arr[Fin[2], Fin[_n_exp], T_mat],
    dec_im_pow: Arr[Fin[2], Fin[_n_exp], T_mat],
    u_re_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    u_im_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    v_re_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    v_im_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    cid_du_abs: Arr[Fin[_n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[_n_cids], T_mat],
    cid_dv_abs: Arr[Fin[_n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[_n_cids], T_mat],
    cid_dd_idx: Arr[Fin[_n_cids], Fin[2]],
    pair_sbox: Arr[Fin[_n_tgt_boxes], _pairs, Fin[_n_src_boxes]],
    pair_cid: Arr[Fin[_n_tgt_boxes], _pairs, Fin[_n_cids]],
    v_re: Arr[Fin[_n_tgt_boxes], Fin[_n_exp], T_out],
    v_im: Arr[Fin[_n_tgt_boxes], Fin[_n_exp], T_out],
):
    """Separable 1D-factored complex-shift propagating E2E across CSR cousins."""
    for t in v_re.dom:
        for mu in v_re.dom[t]:
            acc = scratch(Fin[2], dtype=T_out)
            acc[0] = 0.0
            acc[1] = 0.0
            for j in pair_sbox.dom[t]:
                s = pair_sbox[t, j]
                c = pair_cid[t, j]
                ua = cid_du_abs[c]
                va = cid_dv_abs[c]
                di = cid_dd_idx[c]
                dr = dec_re_pow[di, mu]
                dm = dec_im_pow[di, mu]
                ur = u_re_pow[ua, mu]
                ui = cid_du_sgn[c] * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = cid_dv_sgn[c] * v_im_pow[va, mu]
                uvr = ur * vr - ui * vi
                uvi = ur * vi + ui * vr
                pr = dr * uvr - dm * uvi
                pi = dr * uvi + dm * uvr
                wr = w_re[s, mu]
                wi = w_im[s, mu]
                acc[0] += pr * wr - pi * wi
                acc[1] += pr * wi + pi * wr
            v_re[t, mu] = acc[0]
            v_im[t, mu] = acc[1]


@kernel
def helmholtz_prop_e2t_azimuthal_rec_kernel(
    v_re: Arr[Fin[_n_boxes], Fin[_n_exp], T_val],
    v_im: Arr[Fin[_n_boxes], Fin[_n_exp], T_val],
    ring_mode_rev_idx: Arr[Fin[_n_lam], Fin[_n_rmax], Fin[_n_exp]],
    ring_valid: Arr[Fin[_n_lam], Fin[_n_rmax], T_mat],
    jm_ring: Arr[Fin[_n_jm], Fin[_n_lam]],
    jm_is_odd: Arr[Fin[_n_jm], np.int32],
    reinsch_coeff: Arr[Fin[_n_jm], T_mat],
    reinsch_sgn: Arr[Fin[_n_jm], T_mat],
    half_c: Arr[Fin[_n_jm], T_mat],
    sin_c: Arr[Fin[_n_jm], T_mat],
    w_scale: Arr[Fin[_n_jm], T_mat],
    d_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_jm], T_out],
    d_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_jm], T_out],
):
    """Unified zero-cancellation Reinsch adjoint azimuthal E2T for propagating
    modes (supports both 2D ``M=2`` and 3D full-circle rings).
    """
    n_rm = ring_mode_rev_idx.dom[0].size
    st = Arr.zeros((d_re.dom.size, n_rm, jm_ring.dom.size, 4), dtype=T_out)
    for b in d_re.dom:
        for r in ring_mode_rev_idx.dom[0]:
            for k in jm_ring.dom:
                jl = jm_ring[k]
                mu = ring_mode_rev_idx[jl, r]
                rv = ring_valid[jl, r]
                vr = v_re[b, mu]
                vi = v_im[b, mu]
                x_r = rv * where(jm_is_odd[k] != 0, vi, vr)
                x_i = rv * where(jm_is_odd[k] != 0, -vr, vi)
                coeff = reinsch_coeff[k]
                sgn = reinsch_sgn[k]
                if r == 0:
                    st[b, r, k, 0] = x_r
                    st[b, r, k, 1] = x_r
                    st[b, r, k, 2] = x_i
                    st[b, r, k, 3] = x_i
                else:
                    st[b, r, k, 0] = (
                        x_r
                        + coeff * st[b, r - 1, k, 1]
                        + sgn * st[b, r - 1, k, 0]
                    )
                    st[b, r, k, 1] = st[b, r, k, 0] + sgn * st[b, r - 1, k, 1]
                    st[b, r, k, 2] = (
                        x_i
                        + coeff * st[b, r - 1, k, 3]
                        + sgn * st[b, r - 1, k, 2]
                    )
                    st[b, r, k, 3] = st[b, r, k, 2] + sgn * st[b, r - 1, k, 3]
                if r == n_rm - 1:
                    dr = st[b, r, k, 0]
                    ur = st[b, r, k, 1]
                    di = st[b, r, k, 2]
                    ui = st[b, r, k, 3]
                    hc = half_c[k]
                    sc = sin_c[k]
                    ws = w_scale[k]
                    d_re[b, 0, k] = ws * (dr + hc * (ur - dr))
                    d_re[b, 1, k] = ws * sc * (ur - dr)
                    d_im[b, 0, k] = ws * (di + hc * (ui - di))
                    d_im[b, 1, k] = ws * sc * (ui - di)


@kernel
def helmholtz_prop_e2t_radial_kernel(
    d_pos_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_val],
    d_pos_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_val],
    d_neg_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_val],
    d_neg_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_val],
    xi_pows: Arr[Fin[5], Fin[_n_lam], T_mat],
    kz_rho: Arr[Fin[_n_lam], T_mat],
    m_bits_lsb: Arr[Fin[5], Fin[_n_m], np.int32],
    r_valid_m: Arr[Fin[_n_rad], Fin[_n_m], T_mat],
    f_loc_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_rad], Fin[2], Fin[_n_m], T_out],
    f_loc_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_rad], Fin[2], Fin[_n_m], T_out],
):
    """Contract paired ``+d`` and ``-d`` propagating rings into complex Fourier
    slots directly from 1D ``xi_pows`` and ``kz_rho``.
    """
    nr = f_loc_re.dom[0, 0].size
    lp = Arr.zeros(
        (
            d_pos_re.dom.size,
            d_pos_re.dom[0, 0].size,
            nr,
            d_pos_re.dom[0, 0, 0].size,
        ),
        dtype=T_out,
    )
    for b in d_pos_re.dom:
        for j in d_pos_re.dom[b, 0]:
            for r in f_loc_re.dom[b, 0]:
                for mi in d_pos_re.dom[b, 0, j]:
                    if r == 0:
                        lp[b, j, r, mi] = (
                            where(m_bits_lsb[0, mi] != 0, xi_pows[0, j], 1.0)
                            * where(m_bits_lsb[1, mi] != 0, xi_pows[1, j], 1.0)
                            * where(m_bits_lsb[2, mi] != 0, xi_pows[2, j], 1.0)
                            * where(m_bits_lsb[3, mi] != 0, xi_pows[3, j], 1.0)
                            * where(m_bits_lsb[4, mi] != 0, xi_pows[4, j], 1.0)
                        )
                    else:
                        lp[b, j, r, mi] = (
                            lp[b, j, r - 1, mi] * xi_pows[1, j] * r_valid_m[r, mi]
                        )
                    lpv = lp[b, j, r, mi]
                    lpk = lpv * kz_rho[j]
                    r_rev = nr - 1 - r
                    t0cr = lpv * (d_pos_re[b, 0, j, mi] + d_neg_re[b, 0, j, mi])
                    t0ci = lpv * (d_pos_im[b, 0, j, mi] + d_neg_im[b, 0, j, mi])
                    t1cr = lpk * (d_neg_im[b, 0, j, mi] - d_pos_im[b, 0, j, mi])
                    t1ci = lpk * (d_pos_re[b, 0, j, mi] - d_neg_re[b, 0, j, mi])
                    t0sr = lpv * (d_pos_re[b, 1, j, mi] + d_neg_re[b, 1, j, mi])
                    t0si = lpv * (d_pos_im[b, 1, j, mi] + d_neg_im[b, 1, j, mi])
                    t1sr = lpk * (d_neg_im[b, 1, j, mi] - d_pos_im[b, 1, j, mi])
                    t1si = lpk * (d_pos_re[b, 1, j, mi] - d_neg_re[b, 1, j, mi])
                    if j == 0:
                        f_loc_re[b, 0, r_rev, 0, mi] = t0cr
                        f_loc_im[b, 0, r_rev, 0, mi] = t0ci
                        f_loc_re[b, 1, r_rev, 0, mi] = t1cr
                        f_loc_im[b, 1, r_rev, 0, mi] = t1ci
                        f_loc_re[b, 0, r_rev, 1, mi] = t0sr
                        f_loc_im[b, 0, r_rev, 1, mi] = t0si
                        f_loc_re[b, 1, r_rev, 1, mi] = t1sr
                        f_loc_im[b, 1, r_rev, 1, mi] = t1si
                    else:
                        f_loc_re[b, 0, r_rev, 0, mi] += t0cr
                        f_loc_im[b, 0, r_rev, 0, mi] += t0ci
                        f_loc_re[b, 1, r_rev, 0, mi] += t1cr
                        f_loc_im[b, 1, r_rev, 0, mi] += t1ci
                        f_loc_re[b, 0, r_rev, 1, mi] += t0sr
                        f_loc_im[b, 0, r_rev, 1, mi] += t0si
                        f_loc_re[b, 1, r_rev, 1, mi] += t1sr
                        f_loc_im[b, 1, r_rev, 1, mi] += t1si


# --- Unit-Stride AVX-512 Native-C CPU Kernels ---


@kernel
def helmholtz_prop_t2e_azimuthal_cpu_kernel(
    c_re: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_val],
    c_im: Arr[Fin[_n_boxes], Fin[_n_lam], Fin[_n_ch_p], T_val],
    ring_of_mode: Arr[Fin[_n_exp], Fin[_n_lam]],
    az_re_t: Arr[Fin[_n_exp], Fin[_n_ch_p], T_mat],
    az_im_t: Arr[Fin[_n_exp], Fin[_n_ch_p], T_mat],
    w_re: Arr[Fin[_n_boxes], Fin[_n_exp], T_out],
    w_im: Arr[Fin[_n_boxes], Fin[_n_exp], T_out],
):
    """Unit-stride AVX-512 propagating T2E azimuthal dot-product kernel."""
    for b in w_re.dom:
        for mu in w_re.dom[b]:
            j = ring_of_mode[mu]
            w_re[b, mu] = reduce_sum(
                az_re_t[mu, c] * c_re[b, j, c] - az_im_t[mu, c] * c_im[b, j, c]
                for c in c_re.dom[b, j]
            )
            w_im[b, mu] = reduce_sum(
                az_re_t[mu, c] * c_im[b, j, c] + az_im_t[mu, c] * c_re[b, j, c]
                for c in c_re.dom[b, j]
            )


@kernel
def helmholtz_prop_e2e_sep_csr_cpu_kernel(
    w_re: Arr[Fin[_n_src_boxes], Fin[_n_exp], T_val],
    w_im: Arr[Fin[_n_src_boxes], Fin[_n_exp], T_val],
    dec_re_pow: Arr[Fin[2], Fin[_n_exp], T_mat],
    dec_im_pow: Arr[Fin[2], Fin[_n_exp], T_mat],
    u_re_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    u_im_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    v_re_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    v_im_pow: Arr[Fin[4], Fin[_n_exp], T_mat],
    cid_du_abs: Arr[Fin[_n_cids], Fin[4]],
    cid_du_sgn: Arr[Fin[_n_cids], T_mat],
    cid_dv_abs: Arr[Fin[_n_cids], Fin[4]],
    cid_dv_sgn: Arr[Fin[_n_cids], T_mat],
    cid_dd_idx: Arr[Fin[_n_cids], Fin[2]],
    pair_sbox: Arr[Fin[_n_tgt_boxes], _pairs, Fin[_n_src_boxes]],
    pair_cid: Arr[Fin[_n_tgt_boxes], _pairs, Fin[_n_cids]],
    v_re: Arr[Fin[_n_tgt_boxes], Fin[_n_exp], T_out],
    v_im: Arr[Fin[_n_tgt_boxes], Fin[_n_exp], T_out],
):
    """Unit-stride AVX-512 separable 1D-factored complex-shift propagating E2E."""
    for t in v_re.dom:
        for mu0 in v_re.dom[t]:
            v_re[t, mu0] = 0.0
            v_im[t, mu0] = 0.0
        for j in pair_sbox.dom[t]:
            s = pair_sbox[t, j]
            c = pair_cid[t, j]
            ua = cid_du_abs[c]
            va = cid_dv_abs[c]
            di = cid_dd_idx[c]
            us = let(cid_du_sgn[c])
            vs = let(cid_dv_sgn[c])
            for mu in v_re.dom[t]:
                dr = dec_re_pow[di, mu]
                dm = dec_im_pow[di, mu]
                ur = u_re_pow[ua, mu]
                ui = us * u_im_pow[ua, mu]
                vr = v_re_pow[va, mu]
                vi = vs * v_im_pow[va, mu]
                uvr = ur * vr - ui * vi
                uvi = ur * vi + ui * vr
                pr = dr * uvr - dm * uvi
                pi = dr * uvi + dm * uvr
                wr = w_re[s, mu]
                wi = w_im[s, mu]
                v_re[t, mu] += pr * wr - pi * wi
                v_im[t, mu] += pr * wi + pi * wr


@kernel
def helmholtz_prop_e2t_azimuthal_cpu_kernel(
    v_re: Arr[Fin[_n_boxes], Fin[_n_exp], T_val],
    v_im: Arr[Fin[_n_boxes], Fin[_n_exp], T_val],
    ring_mode_idx: Arr[Fin[_n_lam], _ring_modes, Fin[_n_exp]],
    az_cos_re: Arr[Fin[_n_exp], Fin[_n_m], T_mat],
    az_cos_im: Arr[Fin[_n_exp], Fin[_n_m], T_mat],
    az_sin_re: Arr[Fin[_n_exp], Fin[_n_m], T_mat],
    az_sin_im: Arr[Fin[_n_exp], Fin[_n_m], T_mat],
    d_re: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_out],
    d_im: Arr[Fin[_n_boxes], Fin[2], Fin[_n_lam], Fin[_n_m], T_out],
):
    """Unit-stride AVX-512 branch-free complex propagating E2T projection."""
    for b in d_re.dom:
        for j in ring_mode_idx.dom:
            for m0 in d_re.dom[b, 0, j]:
                d_re[b, 0, j, m0] = 0.0
                d_re[b, 1, j, m0] = 0.0
                d_im[b, 0, j, m0] = 0.0
                d_im[b, 1, j, m0] = 0.0
            for r in ring_mode_idx.dom[j]:
                mu = ring_mode_idx[j, r]
                vr = let(v_re[b, mu])
                vi = let(v_im[b, mu])
                for m in d_re.dom[b, 0, j]:
                    cr = az_cos_re[mu, m]
                    ci = az_cos_im[mu, m]
                    sr = az_sin_re[mu, m]
                    si = az_sin_im[mu, m]
                    d_re[b, 0, j, m] += cr * vr + ci * vi
                    d_im[b, 0, j, m] += cr * vi - ci * vr
                    d_re[b, 1, j, m] += sr * vr + si * vi
                    d_im[b, 1, j, m] += sr * vi - si * vr


# ---------------------------------------------------------------------------
# 4. Checked OpenCL & Native-C Schedules
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def helmholtz_prop_t2e_radial_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``helmholtz_prop_t2e_radial_kernel``."""
    k = helmholtz_prop_t2e_radial_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_ch_p <= 64)
            .contract(
                k.acc,
                lambda b, j, r, c, g: (g, c),
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.c, k.loops.j, k.loops.r)
        .contract(k.acc, lambda b, j, r, c, g: g, registers=False)
    )
    return _parallel_2d_from_base(
        base, k.loops.b, k.loops.c, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def helmholtz_prop_t2e_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for
    ``helmholtz_prop_t2e_azimuthal_rec_kernel``."""
    k = helmholtz_prop_t2e_azimuthal_rec_kernel
    base = (
        Schedule(k, target="opencl")
        .contract(k.se, lambda b, mu, e, q: q, registers=False)
        .contract(k.so, lambda b, mu, o, q: q, registers=False)
    )
    return _parallel_2d_from_base(
        base, k.loops.b, k.loops.mu, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def helmholtz_prop_e2e_sep_csr_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``helmholtz_prop_e2e_sep_csr_kernel``."""
    return parallel_2d(
        helmholtz_prop_e2e_sep_csr_kernel,
        helmholtz_prop_e2e_sep_csr_kernel.loops.t,
        helmholtz_prop_e2e_sep_csr_kernel.loops.mu,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def helmholtz_prop_e2t_azimuthal_rec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for
    ``helmholtz_prop_e2t_azimuthal_rec_kernel``."""
    k = helmholtz_prop_e2t_azimuthal_rec_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_jm <= 1536)
            .contract(
                k.st,
                lambda b, r, k_idx, q: (q, k_idx),
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.k, k.loops.r)
        .contract(k.st, lambda b, r, k_idx, q: q, registers=False)
    )
    return _parallel_2d_from_base(
        base, k.loops.b, k.loops.k, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def helmholtz_prop_e2t_radial_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Return checked OpenCL schedule for ``helmholtz_prop_e2t_radial_kernel``."""
    k = helmholtz_prop_e2t_radial_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .assume(k.n_m <= 32)
            .contract(
                k.lp,
                lambda b, j, r, mi: mi,
                registers=False,
                memory="private",
            )
            .parallel_for((k.loops.b,), device="cpu")
        )
    base = (
        Schedule(k, target="opencl")
        .interchange(k.loops.mi, k.loops.j, k.loops.r)
        .contract(k.lp, lambda b, j, r, mi: 0, registers=False)
    )
    return _parallel_2d_from_base(
        base, k.loops.b, k.loops.mi, transform_kind, wg_size, outer_wg_size
    )


def _build_prop_t2e_radial_c_sched(dt: np.dtype[Any]) -> Schedule:
    k = helmholtz_prop_t2e_radial_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .assume(k.n_ch_p <= 64)
        .contract(
            k.acc,
            lambda b, j, r, c, g: (g, c),
            registers=False,
            memory="private",
        )
        .parallel(k.b)
        .with_host_isa()
    )


def _build_prop_t2e_azimuthal_c_sched(dt: np.dtype[Any]) -> Schedule:
    k = helmholtz_prop_t2e_azimuthal_cpu_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt
    )
    return Schedule(k, target="c").parallel(k.b).with_host_isa()


def _build_prop_e2e_sep_c_sched(dt: np.dtype[Any]) -> Schedule:
    k = helmholtz_prop_e2e_sep_csr_cpu_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt
    )
    return Schedule(k, target="c").parallel(k.t).simd(k.mu).with_host_isa()


def _build_prop_e2t_azimuthal_c_sched(dt: np.dtype[Any]) -> Schedule:
    k = helmholtz_prop_e2t_azimuthal_cpu_kernel.specialize(
        T_val=dt, T_mat=dt, T_out=dt
    )
    return Schedule(k, target="c").parallel(k.b).simd(k.m).with_host_isa()


def _build_prop_e2t_radial_c_sched(dt: np.dtype[Any]) -> Schedule:
    k = helmholtz_prop_e2t_radial_kernel.specialize(T_val=dt, T_mat=dt, T_out=dt)
    return (
        Schedule(k, target="c")
        .assume(k.n_m <= 32)
        .contract(
            k.lp,
            lambda b, j, r, mi: mi,
            registers=False,
            memory="private",
        )
        .parallel(k.b)
        .with_host_isa()
    )


@lru_cache(maxsize=8)
def _prop_t2e_radial_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_prop_t2e_radial_c_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _prop_t2e_azimuthal_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_prop_t2e_azimuthal_c_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _prop_e2e_sep_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(_build_prop_e2e_sep_c_sched(np.dtype(dt_str)))


@lru_cache(maxsize=8)
def _prop_e2t_azimuthal_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_prop_e2t_azimuthal_c_sched(np.dtype(dt_str))
    )


@lru_cache(maxsize=8)
def _prop_e2t_radial_knl(dt_str: str) -> NativeCKernel:
    return compile_native_c_schedule(
        _build_prop_e2t_radial_c_sched(np.dtype(dt_str))
    )


def all_helmholtz_prop_native_c_schedules(
    dtype: Any = np.float64,
) -> list[tuple[str, Schedule]]:
    """Return all Native-C propagating Helmholtz schedules for ISL verification."""
    dt = np.dtype(dtype)
    return [
        ("helmholtz_prop_t2e_radial", _build_prop_t2e_radial_c_sched(dt)),
        ("helmholtz_prop_t2e_azimuthal", _build_prop_t2e_azimuthal_c_sched(dt)),
        ("helmholtz_prop_e2e_sep_csr", _build_prop_e2e_sep_c_sched(dt)),
        ("helmholtz_prop_e2t_azimuthal", _build_prop_e2t_azimuthal_c_sched(dt)),
        ("helmholtz_prop_e2t_radial", _build_prop_e2t_radial_c_sched(dt)),
    ]


def clear_helmholtz_prop_caches() -> None:
    """Release cached propagating Helmholtz quadrature rules and C kernels."""
    for fn in (
        _build_helmholtz_prop_quadrature_cached,
        helmholtz_prop_t2e_radial_schedule,
        helmholtz_prop_t2e_azimuthal_rec_schedule,
        helmholtz_prop_e2e_sep_csr_schedule,
        helmholtz_prop_e2t_azimuthal_rec_schedule,
        helmholtz_prop_e2t_radial_schedule,
        _prop_t2e_radial_knl,
        _prop_t2e_azimuthal_knl,
        _prop_e2e_sep_knl,
        _prop_e2t_azimuthal_knl,
        _prop_e2t_radial_knl,
    ):
        fn.cache_clear()


# ---------------------------------------------------------------------------
# 5. OpenCL & Native-C Level Executors for Propagating Band
# ---------------------------------------------------------------------------


def _sparse_ow_sched(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    return taylor_sparse_apply_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=False
    )


def _sparse_acc_sched(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    return taylor_sparse_apply_schedule(
        transform_kind, wg_size, outer_wg_size, accumulate=True
    )


def run_helmholtz_prop_m2l_opencl(
    queue: cl.CommandQueue,
    plan_lv: Any,
    mp_re: cla.Array,
    mp_im: cla.Array,
    loc_re: cla.Array,
    loc_im: cla.Array,
    *,
    dim: int,
    n_modes: int,
    work_dtype: np.dtype[Any],
    transform: str,
    allocator: Any,
    wait_for: Sequence[cl.Event],
) -> cl.Event:
    """Accumulate propagating-band Helmholtz ``monomial_exp`` M2L on OpenCL."""
    mdev = plan_lv.monomial_ops
    assert mdev is not None and mdev.helmholtz_prop is not None
    pdev: HelmholtzPropDeviceOps = mdev.helmholtz_prop
    ops = mdev.ops
    prule = pdev.rule
    dt = np.dtype(work_dtype)
    n_b = int(plan_lv.n_src_lev)
    n_m = int(ops.n_m)
    n_ch_p = 2 * n_m
    n_rad = int(ops.n_rad_slots)
    n_lam_p = prule.n_lam
    n_f = 2 * n_rad * n_ch_p
    n_jm_p = n_lam_p * n_m
    spec_3 = (("T_val", dt), ("T_mat", dt), ("T_out", dt))
    one = dt.type(1.0)
    g_scale = dt.type(ops.global_scale)

    evt = cl.enqueue_marker(queue, wait_for=list(wait_for) or None)

    rot_re = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=allocator)
    rot_im = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=allocator)
    loc_rot_re = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=allocator)
    loc_rot_im = cla.empty(queue, (n_b, n_modes), dtype=dt, allocator=allocator)
    f_re = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=allocator)
    f_im = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=allocator)
    f_loc_re = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=allocator)
    f_loc_im = cla.empty(queue, (n_b, n_f), dtype=dt, allocator=allocator)
    f_re_4d = f_re.reshape((n_b, 2, n_rad, n_ch_p))
    f_im_4d = f_im.reshape((n_b, 2, n_rad, n_ch_p))
    f_loc_re_5d = f_loc_re.reshape((n_b, 2, n_rad, 2, n_m))
    f_loc_im_5d = f_loc_im.reshape((n_b, 2, n_rad, 2, n_m))

    c_pos_re = cla.empty(
        queue, (n_b, n_lam_p, n_ch_p), dtype=dt, allocator=allocator
    )
    c_pos_im = cla.empty(
        queue, (n_b, n_lam_p, n_ch_p), dtype=dt, allocator=allocator
    )
    c_neg_re = cla.empty(
        queue, (n_b, n_lam_p, n_ch_p), dtype=dt, allocator=allocator
    )
    c_neg_im = cla.empty(
        queue, (n_b, n_lam_p, n_ch_p), dtype=dt, allocator=allocator
    )
    c_pos_re_4d = c_pos_re.reshape((n_b, n_lam_p, 2, n_m))
    c_pos_im_4d = c_pos_im.reshape((n_b, n_lam_p, 2, n_m))
    c_neg_re_4d = c_neg_re.reshape((n_b, n_lam_p, 2, n_m))
    c_neg_im_4d = c_neg_im.reshape((n_b, n_lam_p, 2, n_m))

    for ax in range(dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mf_re, mf_im = mp_re, mp_im
        else:
            sw_v = mdev.swap_z2y_val_dev if ax == 1 else mdev.swap_z2x_val_dev
            sw_c = mdev.swap_z2y_col_dev if ax == 1 else mdev.swap_z2x_col_dev
            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": mp_re,
                    "w_val": sw_v,
                    "w_col": sw_c,
                    "scale": one,
                    "out": rot_re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": mp_im,
                    "w_val": sw_v,
                    "w_col": sw_c,
                    "scale": one,
                    "out": rot_im,
                },
                wait_for=[evt],
            )
            mf_re, mf_im = rot_re, rot_im

        evt = launch_2d(
            _sparse_ow_sched,
            queue,
            transform,
            n_f,
            n_b,
            spec_3,
            {
                "inp": mf_re,
                "w_val": mdev.c2f_val_dev,
                "w_col": mdev.c2f_col_dev,
                "scale": one,
                "out": f_re,
            },
            wait_for=[evt],
        )
        evt = launch_2d(
            _sparse_ow_sched,
            queue,
            transform,
            n_f,
            n_b,
            spec_3,
            {
                "inp": mf_im,
                "w_val": mdev.c2f_val_dev,
                "w_col": mdev.c2f_col_dev,
                "scale": one,
                "out": f_im,
            },
            wait_for=[evt],
        )

        evt = launch_2d(
            helmholtz_prop_t2e_radial_schedule,
            queue,
            transform,
            n_ch_p,
            n_b,
            spec_3,
            {
                "f_re": f_re_4d,
                "f_im": f_im_4d,
                "xi_pows": pdev.xi_pows_dev,
                "kz_rho": pdev.kz_rho_dev,
                "ch_bits_lsb": mdev.ch_bits_lsb_dev,
                "c_pos_re": c_pos_re,
                "c_pos_im": c_pos_im,
                "c_neg_re": c_neg_re,
                "c_neg_im": c_neg_im,
            },
            wait_for=[evt],
        )

        n_exp_ax = prule.mode_counts_by_axis[ax]
        w_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=allocator)
        w_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=allocator)
        v_re = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=allocator)
        v_im = cla.empty(queue, (n_b, n_exp_ax), dtype=dt, allocator=allocator)
        d_pos_re = cla.empty(
            queue, (n_b, 2, n_lam_p, n_m), dtype=dt, allocator=allocator
        )
        d_pos_im = cla.empty(
            queue, (n_b, 2, n_lam_p, n_m), dtype=dt, allocator=allocator
        )
        d_neg_re = cla.empty(
            queue, (n_b, 2, n_lam_p, n_m), dtype=dt, allocator=allocator
        )
        d_neg_im = cla.empty(
            queue, (n_b, 2, n_lam_p, n_m), dtype=dt, allocator=allocator
        )

        for cone_id, cr_re, cr_im, dr_re, dr_im, is_active in (
            (cone_pos, c_pos_re_4d, c_pos_im_4d, d_pos_re, d_pos_im, has_pos),
            (cone_neg, c_neg_re_4d, c_neg_im_4d, d_neg_re, d_neg_im, has_neg),
        ):
            if not is_active:
                dr_re.fill(0, queue=queue)
                dr_im.fill(0, queue=queue)
                evt = cl.enqueue_marker(
                    queue, wait_for=collect_events([evt], dr_re, dr_im)
                )
                continue

            evt = launch_2d(
                helmholtz_prop_t2e_azimuthal_rec_schedule,
                queue,
                transform,
                n_exp_ax,
                n_b,
                spec_3,
                {
                    "c_re": cr_re,
                    "c_im": cr_im,
                    "ring_of_mode": pdev.ring_of_mode_dev[ax],
                    "cos_phi": pdev.cos_phi_dev[ax],
                    "sin_phi": pdev.sin_phi_dev[ax],
                    "c2_mode": pdev.c2_mode_dev[ax],
                    "s2_mode": pdev.s2_mode_dev[ax],
                    "sgn2_mode": pdev.sgn2_mode_dev[ax],
                    "coef2_mode": pdev.coef2_mode_dev[ax],
                    "even_m_rev": mdev.even_m_rev_dev,
                    "odd_m_rev": mdev.odd_m_rev_dev,
                    "zero_m": mdev.zero_m_dev,
                    "w_re": w_re,
                    "w_im": w_im,
                },
                wait_for=[evt],
            )

            csr_c = plan_lv.direct_cones[cone_id]
            assert (
                csr_c.pair_sbox_rows is not None and csr_c.pair_cid_rows is not None
            )
            evt = launch_2d(
                helmholtz_prop_e2e_sep_csr_schedule,
                queue,
                transform,
                n_exp_ax,
                n_b,
                spec_3,
                {
                    "w_re": w_re,
                    "w_im": w_im,
                    "dec_re_pow": pdev.dec_re_pow_dev[ax],
                    "dec_im_pow": pdev.dec_im_pow_dev[ax],
                    "u_re_pow": pdev.u_re_pow_dev[ax],
                    "u_im_pow": pdev.u_im_pow_dev[ax],
                    "v_re_pow": pdev.v_re_pow_dev[ax],
                    "v_im_pow": pdev.v_im_pow_dev[ax],
                    "cid_du_abs": mdev.cid_du_abs_dev[cone_id],
                    "cid_du_sgn": mdev.cid_du_sgn_dev[cone_id],
                    "cid_dv_abs": mdev.cid_dv_abs_dev[cone_id],
                    "cid_dv_sgn": mdev.cid_dv_sgn_dev[cone_id],
                    "cid_dd_idx": mdev.cid_dd3_dev[cone_id],
                    "pair_sbox": csr_c.pair_sbox_rows,
                    "pair_cid": csr_c.pair_cid_rows,
                    "v_re": v_re,
                    "v_im": v_im,
                },
                wait_for=[evt],
            )

            evt = launch_2d(
                helmholtz_prop_e2t_azimuthal_rec_schedule,
                queue,
                transform,
                n_jm_p,
                n_b,
                spec_3,
                {
                    "v_re": v_re,
                    "v_im": v_im,
                    "ring_mode_rev_idx": pdev.ring_mode_rev_idx_dev[ax],
                    "ring_valid": pdev.ring_valid_dev[ax],
                    "jm_ring": pdev.jm_ring_dev,
                    "jm_is_odd": pdev.jm_is_odd_dev,
                    "reinsch_coeff": pdev.e2t_reinsch_coeff_dev[ax],
                    "reinsch_sgn": pdev.e2t_reinsch_sgn_dev[ax],
                    "half_c": pdev.e2t_half_c_dev[ax],
                    "sin_c": pdev.e2t_sin_c_dev[ax],
                    "w_scale": pdev.e2t_w_scale_dev[ax],
                    "d_re": dr_re.reshape((n_b, 2, n_jm_p)),
                    "d_im": dr_im.reshape((n_b, 2, n_jm_p)),
                },
                wait_for=[evt],
            )

        del w_re, w_im, v_re, v_im

        evt = launch_2d(
            helmholtz_prop_e2t_radial_schedule,
            queue,
            transform,
            n_m,
            n_b,
            spec_3,
            {
                "d_pos_re": d_pos_re,
                "d_pos_im": d_pos_im,
                "d_neg_re": d_neg_re,
                "d_neg_im": d_neg_im,
                "xi_pows": pdev.xi_pows_dev,
                "kz_rho": pdev.kz_rho_dev,
                "m_bits_lsb": mdev.m_bits_lsb_dev,
                "r_valid_m": mdev.r_valid_m_dev,
                "f_loc_re": f_loc_re_5d,
                "f_loc_im": f_loc_im_5d,
            },
            wait_for=[evt],
        )
        del d_pos_re, d_pos_im, d_neg_re, d_neg_im

        if ax == 0:
            evt = launch_2d(
                _sparse_acc_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": f_loc_re,
                    "w_val": mdev.f2c_val_dev,
                    "w_col": mdev.f2c_col_dev,
                    "scale": g_scale,
                    "out": loc_re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _sparse_acc_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": f_loc_im,
                    "w_val": mdev.f2c_val_dev,
                    "w_col": mdev.f2c_col_dev,
                    "scale": g_scale,
                    "out": loc_im,
                },
                wait_for=[evt],
            )
        else:
            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": f_loc_re,
                    "w_val": mdev.f2c_val_dev,
                    "w_col": mdev.f2c_col_dev,
                    "scale": g_scale,
                    "out": loc_rot_re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _sparse_ow_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": f_loc_im,
                    "w_val": mdev.f2c_val_dev,
                    "w_col": mdev.f2c_col_dev,
                    "scale": g_scale,
                    "out": loc_rot_im,
                },
                wait_for=[evt],
            )
            sw_tv = mdev.swap_y2z_t_val_dev if ax == 1 else mdev.swap_x2z_t_val_dev
            sw_tc = mdev.swap_y2z_t_col_dev if ax == 1 else mdev.swap_x2z_t_col_dev
            evt = launch_2d(
                _sparse_acc_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": loc_rot_re,
                    "w_val": sw_tv,
                    "w_col": sw_tc,
                    "scale": one,
                    "out": loc_re,
                },
                wait_for=[evt],
            )
            evt = launch_2d(
                _sparse_acc_sched,
                queue,
                transform,
                n_modes,
                n_b,
                spec_3,
                {
                    "inp": loc_rot_im,
                    "w_val": sw_tv,
                    "w_col": sw_tc,
                    "scale": one,
                    "out": loc_im,
                },
                wait_for=[evt],
            )

    del rot_re, rot_im, loc_rot_re, loc_rot_im, f_re, f_im, f_loc_re, f_loc_im
    del c_pos_re, c_pos_im, c_neg_re, c_neg_im
    loc_re.add_event(evt)
    loc_im.add_event(evt)
    return evt


# --- Native-C AVX-512 Host Mirror & Executor ---


@dataclass(frozen=True)
class _HelmholtzPropHost:
    """Host mirror of :class:`HelmholtzPropDeviceOps` for Native-C execution."""

    rule: HelmholtzPropQuadratureRule
    work_dtype: np.dtype[Any]
    xi_pows: np.ndarray
    kz_rho: np.ndarray
    ring_of_mode: tuple[np.ndarray, ...]
    ring_mode_rows: tuple[Rows, ...]
    az_t2e_re_t: tuple[np.ndarray, ...]
    az_t2e_im_t: tuple[np.ndarray, ...]
    az_e2t_cos_re: tuple[np.ndarray, ...]
    az_e2t_cos_im: tuple[np.ndarray, ...]
    az_e2t_sin_re: tuple[np.ndarray, ...]
    az_e2t_sin_im: tuple[np.ndarray, ...]
    dec_re_pow: tuple[np.ndarray, ...]
    dec_im_pow: tuple[np.ndarray, ...]
    u_re_pow: tuple[np.ndarray, ...]
    u_im_pow: tuple[np.ndarray, ...]
    v_re_pow: tuple[np.ndarray, ...]
    v_im_pow: tuple[np.ndarray, ...]


def _h_arr(queue: Any, dev: Any) -> np.ndarray:
    return np.ascontiguousarray(to_host(queue, dev))


def _mirror_helmholtz_prop_ops(
    queue: Any, pdev: HelmholtzPropDeviceOps, n_m: int
) -> _HelmholtzPropHost:
    cached = getattr(pdev, "_native_c_host", None)
    if cached is not None:
        return cached
    rule = pdev.rule
    dt = np.dtype(pdev.work_dtype)
    d = rule.dim
    m_arr = np.arange(n_m, dtype=np.int64)
    even_mask = (m_arr & 1) == 0
    odd_mask = ~even_mask

    rm_rows_list: list[Rows] = []
    t2e_re_list: list[np.ndarray] = []
    t2e_im_list: list[np.ndarray] = []
    e2t_cre_list: list[np.ndarray] = []
    e2t_cim_list: list[np.ndarray] = []
    e2t_sre_list: list[np.ndarray] = []
    e2t_sim_list: list[np.ndarray] = []

    for ax in range(d):
        n_exp_ax = int(rule.mode_counts_by_axis[ax])
        starts_ax = np.ascontiguousarray(
            rule.ring_starts_by_axis[ax], dtype=np.int32
        )
        rm_rows_list.append(
            Rows(np.arange(n_exp_ax, dtype=np.int32), offsets=starts_ax)
        )
        az_re = np.zeros((n_exp_ax, 2 * n_m), dtype=np.float64)
        az_im = np.zeros((n_exp_ax, 2 * n_m), dtype=np.float64)
        c_re = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        c_im = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        s_re = np.zeros((n_exp_ax, n_m), dtype=np.float64)
        s_im = np.zeros((n_exp_ax, n_m), dtype=np.float64)

        rom_ax = np.asarray(rule.ring_of_mode_by_axis[ax], dtype=np.int64)
        m_cnts = np.asarray(rule.ring_counts_by_axis[ax], dtype=np.float64)
        rw = np.asarray(rule.rad_weights, dtype=np.float64)
        w_sc = (rw[rom_ax] / m_cnts[rom_ax])[:, None]

        if d == 2:
            c1 = np.asarray(rule.cos_phi_by_axis[ax], dtype=np.float64)
            az_re[:, 0] = 1.0
            az_im[:, 1] = c1
            c_re[:, 0] = w_sc[:, 0]
            c_im[:, 1] = w_sc[:, 0] * c1
        else:
            phi = np.asarray(rule.phi_mode_by_axis[ax], dtype=np.float64)
            ang = phi[:, None] * m_arr[None, :].astype(np.float64)
            cm = np.cos(ang)
            sm = np.sin(ang)
            az_re[:, :n_m] = np.where(even_mask[None, :], cm, 0.0)
            az_re[:, n_m:] = np.where(even_mask[None, :], sm, 0.0)
            az_im[:, :n_m] = np.where(odd_mask[None, :], cm, 0.0)
            az_im[:, n_m:] = np.where(odd_mask[None, :], sm, 0.0)
            c_re = np.where(even_mask[None, :], w_sc * cm, 0.0)
            c_im = np.where(odd_mask[None, :], w_sc * cm, 0.0)
            s_re = np.where(even_mask[None, :], w_sc * sm, 0.0)
            s_im = np.where(odd_mask[None, :], w_sc * sm, 0.0)

        t2e_re_list.append(np.ascontiguousarray(az_re, dtype=dt))
        t2e_im_list.append(np.ascontiguousarray(az_im, dtype=dt))
        e2t_cre_list.append(np.ascontiguousarray(c_re, dtype=dt))
        e2t_cim_list.append(np.ascontiguousarray(c_im, dtype=dt))
        e2t_sre_list.append(np.ascontiguousarray(s_re, dtype=dt))
        e2t_sim_list.append(np.ascontiguousarray(s_im, dtype=dt))

    host = _HelmholtzPropHost(
        rule=rule,
        work_dtype=dt,
        xi_pows=_h_arr(queue, pdev.xi_pows_dev),
        kz_rho=_h_arr(queue, pdev.kz_rho_dev),
        ring_of_mode=tuple(_h_arr(queue, a) for a in pdev.ring_of_mode_dev),
        ring_mode_rows=tuple(rm_rows_list),
        az_t2e_re_t=tuple(t2e_re_list),
        az_t2e_im_t=tuple(t2e_im_list),
        az_e2t_cos_re=tuple(e2t_cre_list),
        az_e2t_cos_im=tuple(e2t_cim_list),
        az_e2t_sin_re=tuple(e2t_sre_list),
        az_e2t_sin_im=tuple(e2t_sim_list),
        dec_re_pow=tuple(_h_arr(queue, a) for a in pdev.dec_re_pow_dev),
        dec_im_pow=tuple(_h_arr(queue, a) for a in pdev.dec_im_pow_dev),
        u_re_pow=tuple(_h_arr(queue, a) for a in pdev.u_re_pow_dev),
        u_im_pow=tuple(_h_arr(queue, a) for a in pdev.u_im_pow_dev),
        v_re_pow=tuple(_h_arr(queue, a) for a in pdev.v_re_pow_dev),
        v_im_pow=tuple(_h_arr(queue, a) for a in pdev.v_im_pow_dev),
    )
    with contextlib.suppress(Exception):
        object.__setattr__(pdev, "_native_c_host", host)
    return host


def run_helmholtz_prop_m2l_native_c(
    queue: Any,
    plan_lv_dev: Any,
    mp_re: np.ndarray,
    mp_im: np.ndarray,
    loc_re: np.ndarray,
    loc_im: np.ndarray,
    *,
    dim: int,
    n_modes: int,
    scratch_pool: HostScratchPool,
) -> None:
    """Accumulate propagating-band Helmholtz ``monomial_exp`` M2L in Native-C."""
    from volumential.fmm.taylor_m2l._native_c import (
        _mirror_level_m2l_plan,
        _sparse_apply_knl,
    )

    plan_lv = _mirror_level_m2l_plan(queue, plan_lv_dev)
    if not plan_lv.has_work or plan_lv.n_src_lev == 0:
        return
    assert plan_lv.monomial_ops is not None
    assert plan_lv_dev.monomial_ops.helmholtz_prop is not None
    mh = plan_lv.monomial_ops
    ops = mh.ops
    ph = _mirror_helmholtz_prop_ops(
        queue, plan_lv_dev.monomial_ops.helmholtz_prop, int(ops.n_m)
    )
    prule = ph.rule
    dt = np.dtype(mh.work_dtype)
    dt_str = dt.str
    n_b = plan_lv.n_src_lev
    n_m = int(ops.n_m)
    n_ch_p = 2 * n_m
    n_rad = int(ops.n_rad_slots)
    n_lam_p = prule.n_lam
    n_f = 2 * n_rad * n_ch_p
    one = 1.0
    g_scale = float(ops.global_scale)

    sparse_ow = _sparse_apply_knl(dt_str, False)
    sparse_acc = _sparse_apply_knl(dt_str, True)
    t2e_rad = _prop_t2e_radial_knl(dt_str)
    t2e_az = _prop_t2e_azimuthal_knl(dt_str)
    e2e_sep = _prop_e2e_sep_knl(dt_str)
    e2t_az = _prop_e2t_azimuthal_knl(dt_str)
    e2t_rad = _prop_e2t_radial_knl(dt_str)

    rot_re = scratch_pool.get("hp_rot_re", (n_b, n_modes), dt)
    rot_im = scratch_pool.get("hp_rot_im", (n_b, n_modes), dt)
    loc_rot_re = scratch_pool.get("hp_lrot_re", (n_b, n_modes), dt)
    loc_rot_im = scratch_pool.get("hp_lrot_im", (n_b, n_modes), dt)
    f_re = scratch_pool.get("hp_f_re", (n_b, n_f), dt)
    f_im = scratch_pool.get("hp_f_im", (n_b, n_f), dt)
    f_loc_re = scratch_pool.get("hp_floc_re", (n_b, n_f), dt)
    f_loc_im = scratch_pool.get("hp_floc_im", (n_b, n_f), dt)
    f_re_4d = f_re.reshape((n_b, 2, n_rad, n_ch_p))
    f_im_4d = f_im.reshape((n_b, 2, n_rad, n_ch_p))
    f_loc_re_5d = f_loc_re.reshape((n_b, 2, n_rad, 2, n_m))
    f_loc_im_5d = f_loc_im.reshape((n_b, 2, n_rad, 2, n_m))

    c_pos_re = scratch_pool.get("hp_cpr", (n_b, n_lam_p, n_ch_p), dt)
    c_pos_im = scratch_pool.get("hp_cpi", (n_b, n_lam_p, n_ch_p), dt)
    c_neg_re = scratch_pool.get("hp_cnr", (n_b, n_lam_p, n_ch_p), dt)
    c_neg_im = scratch_pool.get("hp_cni", (n_b, n_lam_p, n_ch_p), dt)

    for ax in range(dim):
        cone_pos = 2 * ax
        cone_neg = 2 * ax + 1
        has_pos = plan_lv.direct_cones[cone_pos].n_pairs > 0
        has_neg = plan_lv.direct_cones[cone_neg].n_pairs > 0
        if not has_pos and not has_neg:
            continue

        if ax == 0:
            mf_re, mf_im = mp_re, mp_im
        else:
            sw_v = mh.swap_z2y_val if ax == 1 else mh.swap_z2x_val
            sw_c = mh.swap_z2y_col if ax == 1 else mh.swap_z2x_col
            sparse_ow(inp=mp_re, w_val=sw_v, w_col=sw_c, scale=one, out=rot_re)
            sparse_ow(inp=mp_im, w_val=sw_v, w_col=sw_c, scale=one, out=rot_im)
            mf_re, mf_im = rot_re, rot_im

        sparse_ow(
            inp=mf_re, w_val=mh.c2f_val, w_col=mh.c2f_col, scale=one, out=f_re
        )
        sparse_ow(
            inp=mf_im, w_val=mh.c2f_val, w_col=mh.c2f_col, scale=one, out=f_im
        )

        t2e_rad(
            f_re=f_re_4d,
            f_im=f_im_4d,
            xi_pows=ph.xi_pows,
            kz_rho=ph.kz_rho,
            ch_bits_lsb=mh.ch_bits_lsb,
            c_pos_re=c_pos_re,
            c_pos_im=c_pos_im,
            c_neg_re=c_neg_re,
            c_neg_im=c_neg_im,
        )

        n_exp_ax = prule.mode_counts_by_axis[ax]
        w_re = scratch_pool.get("hp_w_re", (n_b, n_exp_ax), dt)
        w_im = scratch_pool.get("hp_w_im", (n_b, n_exp_ax), dt)
        v_re = scratch_pool.get("hp_v_re", (n_b, n_exp_ax), dt)
        v_im = scratch_pool.get("hp_v_im", (n_b, n_exp_ax), dt)
        d_pos_re = scratch_pool.get("hp_dpr", (n_b, 2, n_lam_p, n_m), dt)
        d_pos_im = scratch_pool.get("hp_dpi", (n_b, 2, n_lam_p, n_m), dt)
        d_neg_re = scratch_pool.get("hp_dnr", (n_b, 2, n_lam_p, n_m), dt)
        d_neg_im = scratch_pool.get("hp_dni", (n_b, 2, n_lam_p, n_m), dt)

        for cone_id, cr_re, cr_im, dr_re, dr_im, is_active in (
            (cone_pos, c_pos_re, c_pos_im, d_pos_re, d_pos_im, has_pos),
            (cone_neg, c_neg_re, c_neg_im, d_neg_re, d_neg_im, has_neg),
        ):
            if not is_active:
                zero_array_native_c(dr_re)
                zero_array_native_c(dr_im)
                continue

            t2e_az(
                c_re=cr_re,
                c_im=cr_im,
                ring_of_mode=ph.ring_of_mode[ax],
                az_re_t=ph.az_t2e_re_t[ax],
                az_im_t=ph.az_t2e_im_t[ax],
                w_re=w_re,
                w_im=w_im,
            )

            csr_c = plan_lv.direct_cones[cone_id]
            assert (
                csr_c.pair_sbox_rows is not None and csr_c.pair_cid_rows is not None
            )
            e2e_sep(
                w_re=w_re,
                w_im=w_im,
                dec_re_pow=ph.dec_re_pow[ax],
                dec_im_pow=ph.dec_im_pow[ax],
                u_re_pow=ph.u_re_pow[ax],
                u_im_pow=ph.u_im_pow[ax],
                v_re_pow=ph.v_re_pow[ax],
                v_im_pow=ph.v_im_pow[ax],
                cid_du_abs=mh.cid_du_abs[cone_id],
                cid_du_sgn=mh.cid_du_sgn[cone_id],
                cid_dv_abs=mh.cid_dv_abs[cone_id],
                cid_dv_sgn=mh.cid_dv_sgn[cone_id],
                cid_dd_idx=mh.cid_dd3[cone_id],
                pair_sbox=csr_c.pair_sbox_rows,
                pair_cid=csr_c.pair_cid_rows,
                v_re=v_re,
                v_im=v_im,
            )

            e2t_az(
                v_re=v_re,
                v_im=v_im,
                ring_mode_idx=ph.ring_mode_rows[ax],
                az_cos_re=ph.az_e2t_cos_re[ax],
                az_cos_im=ph.az_e2t_cos_im[ax],
                az_sin_re=ph.az_e2t_sin_re[ax],
                az_sin_im=ph.az_e2t_sin_im[ax],
                d_re=dr_re,
                d_im=dr_im,
            )

        e2t_rad(
            d_pos_re=d_pos_re,
            d_pos_im=d_pos_im,
            d_neg_re=d_neg_re,
            d_neg_im=d_neg_im,
            xi_pows=ph.xi_pows,
            kz_rho=ph.kz_rho,
            m_bits_lsb=mh.m_bits_lsb,
            r_valid_m=mh.r_valid_m,
            f_loc_re=f_loc_re_5d,
            f_loc_im=f_loc_im_5d,
        )

        if ax == 0:
            sparse_acc(
                inp=f_loc_re,
                w_val=mh.f2c_val,
                w_col=mh.f2c_col,
                scale=g_scale,
                out=loc_re,
            )
            sparse_acc(
                inp=f_loc_im,
                w_val=mh.f2c_val,
                w_col=mh.f2c_col,
                scale=g_scale,
                out=loc_im,
            )
        else:
            sparse_ow(
                inp=f_loc_re,
                w_val=mh.f2c_val,
                w_col=mh.f2c_col,
                scale=g_scale,
                out=loc_rot_re,
            )
            sparse_ow(
                inp=f_loc_im,
                w_val=mh.f2c_val,
                w_col=mh.f2c_col,
                scale=g_scale,
                out=loc_rot_im,
            )
            sw_tv = mh.swap_y2z_t_val if ax == 1 else mh.swap_x2z_t_val
            sw_tc = mh.swap_y2z_t_col if ax == 1 else mh.swap_x2z_t_col
            sparse_acc(
                inp=loc_rot_re, w_val=sw_tv, w_col=sw_tc, scale=one, out=loc_re
            )
            sparse_acc(
                inp=loc_rot_im, w_val=sw_tv, w_col=sw_tc, scale=one, out=loc_im
            )


__all__ = [
    "HELMHOLTZ_MONOMIAL_EXP_MAX_KB",
    "HelmholtzPropDeviceOps",
    "HelmholtzPropQuadratureRule",
    "all_helmholtz_prop_native_c_schedules",
    "build_helmholtz_evanescent_radial_nodes",
    "build_helmholtz_prop_quadrature",
    "clear_helmholtz_prop_caches",
    "helmholtz_prop_e2e_sep_csr_cpu_kernel",
    "helmholtz_prop_e2e_sep_csr_kernel",
    "helmholtz_prop_e2e_sep_csr_schedule",
    "helmholtz_prop_e2t_azimuthal_cpu_kernel",
    "helmholtz_prop_e2t_azimuthal_rec_kernel",
    "helmholtz_prop_e2t_azimuthal_rec_schedule",
    "helmholtz_prop_e2t_radial_kernel",
    "helmholtz_prop_e2t_radial_schedule",
    "helmholtz_prop_t2e_azimuthal_cpu_kernel",
    "helmholtz_prop_t2e_azimuthal_rec_kernel",
    "helmholtz_prop_t2e_azimuthal_rec_schedule",
    "helmholtz_prop_t2e_radial_kernel",
    "helmholtz_prop_t2e_radial_schedule",
    "helmholtz_supports_monomial_exp",
    "run_helmholtz_prop_m2l_native_c",
    "run_helmholtz_prop_m2l_opencl",
    "upload_helmholtz_prop_ops",
]
