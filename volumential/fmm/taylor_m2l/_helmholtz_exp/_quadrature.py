# SPDX-License-Identifier: MIT
"""Exact Weyl quadrature builders for evanescent and propagating Helmholtz M2L."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from itertools import pairwise

import numpy as np
from numpy.polynomial.legendre import leggauss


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
