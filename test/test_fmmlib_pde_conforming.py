# SPDX-License-Identifier: MIT
"""Tests for PDE-conforming leaf acceleration on FMMLib wranglers.

Uses an exact analytical cylindrical/spherical expansion mock of
:class:`~volumential.fmm.fmmlib.FPNDFMMLibTreeIndependentDataForWrangler`
so every test runs reliably in CI even without compiled ``pyfmmlib`` wheels,
plus optional live ``pyfmmlib`` integration tests when ``pyfmmlib`` is installed.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from scipy.special import comb, hankel1, jv, spherical_jn, spherical_yn

try:
    from scipy.special import sph_harm_y as _sph_harm_y
except ImportError:
    from scipy.special import sph_harm as _scipy_sph_harm

    def _sph_harm_y(
        n: int, m: int, theta: np.ndarray, phi: np.ndarray
    ) -> np.ndarray:
        """SciPy < 1.15 fallback matching ``sph_harm_y(n, m, theta, phi)``."""
        return _scipy_sph_harm(m, n, phi, theta)
import sumpy.kernel as sk

from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.table import DuffyBuildConfig
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm import (
    FMMLibPDEConformingEngine,
    FPNDFMMLibExpansionWrangler,
    FPNDFMMLibTreeIndependentDataForWrangler,
    PDEConformingConfig,
)
from volumential.fmm.pde_conforming.basis import (
    _build_octant_butterfly_meta,
    _fold_general_to_octant_matrix,
)


try:
    import pyfmmlib as _pyfmmlib  # noqa: F401
    _HAS_PYFMMLIB = True
except ImportError:
    _HAS_PYFMMLIB = False


# ---------------------------------------------------------------------------
# Exact analytical spherical/cylindrical mock of pyfmmlib routines
# ---------------------------------------------------------------------------


def _cart_to_sph(dx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z = dx[0], dx[1], dx[2]
    r = np.sqrt(x * x + y * y + z * z)
    theta = np.arccos(np.clip(np.where(r > 0, z / np.where(r > 0, r, 1.0), 1.0), -1.0, 1.0))
    phi = np.arctan2(y, x)
    return r, theta, phi


def _solid_harm_3d(n: int, m: int, dx: np.ndarray, scale: float) -> np.ndarray:
    """Schmidt semi-normalized regular solid harmonic ``sqrt(4pi/(2n+1)) (scale*r)^n Y_n^m``."""
    if n < 0 or abs(m) > n:
        return np.zeros(dx.shape[1], dtype=np.complex128)
    r, theta, phi = _cart_to_sph(dx)
    y_nm = _sph_harm_y(n, m, theta, phi)
    return np.sqrt(4.0 * np.pi / (2 * n + 1)) * ((scale * r) ** n) * y_nm


def _solid_harm_3d_grad(
    n: int, m: int, dx: np.ndarray, scale: float
) -> np.ndarray:
    """Exact analytical Cartesian gradient of ``_solid_harm_3d``."""
    if n <= 0 or abs(m) > n:
        return np.zeros((3, dx.shape[1]), dtype=np.complex128)
    gz = scale * np.sqrt(max(n * n - m * m, 0)) * _solid_harm_3d(n - 1, m, dx, scale)
    gp = scale * np.sqrt(max((n - m) * (n - m - 1), 0)) * _solid_harm_3d(
        n - 1, m + 1, dx, scale
    )
    gm = -scale * np.sqrt(max((n + m) * (n + m - 1), 0)) * _solid_harm_3d(
        n - 1, m - 1, dx, scale
    )
    gx = 0.5 * (gp + gm)
    gy = -0.5j * (gp - gm)
    return np.vstack([gx, gy, gz])


def _sphere_quad_nodes(order: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Legendre in cos(theta) x trapezoidal in phi on the unit sphere."""
    n_th = order + 2
    n_ph = 2 * order + 3
    mu, w_mu = np.polynomial.legendre.leggauss(n_th)
    th = np.arccos(mu)
    ph = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
    w_ph = 2.0 * np.pi / n_ph
    th_g, ph_g = np.meshgrid(th, ph, indexing="ij")
    w_g = (w_mu[:, None] * np.full((1, n_ph), w_ph)).ravel()
    th_f, ph_f = th_g.ravel(), ph_g.ravel()
    pts = np.vstack([
        np.sin(th_f) * np.cos(ph_f),
        np.sin(th_f) * np.sin(ph_f),
        np.cos(th_f),
    ])
    return pts, w_g


class _AnalyticFMMLibTreeIndep(FPNDFMMLibTreeIndependentDataForWrangler):
    """Exact analytical mock of FMMLib routines for 2D/3D Laplace and Helmholtz."""

    def get_routine(self, name: str, suffix: str = ""):
        eqn = self.eqn_letter
        dim = self.dim
        full = f"{eqn}{name % dim}{suffix}"

        if full == "l2dformmp":
            def _l2dformmp(*, rscale, source, center, charge, nterms, **_kw):
                z = (source[0] - center[0]) + 1j * (source[1] - center[1])
                mp = np.zeros(nterms + 1, dtype=np.complex128)
                mp[0] = np.sum(charge)
                z_sc = z / rscale
                zp = z_sc.copy()
                for k in range(1, nterms + 1):
                    mp[k] = -(1.0 / k) * np.sum(charge * zp)
                    zp = zp * z_sc
                return 0, mp
            return _l2dformmp

        if full == "l2dformta_imany":
            def _l2dformta_imany(
                *, rscale, sources, sources_offsets, sources_starts,
                nsources, nsources_offsets, nsources_starts,
                centers, centers_offsets, nterms, charge,
                charge_offsets, charge_starts, **_kw,
            ):
                nboxes = len(centers_offsets)
                expn = np.zeros((nterms + 1, nboxes), dtype=np.complex128)
                for b in range(nboxes):
                    c = centers[:, centers_offsets[b]]
                    s0, s1 = int(sources_starts[b]), int(sources_starts[b + 1])
                    for idx in range(s0, s1):
                        off = int(sources_offsets[idx])
                        cnt = int(nsources[nsources_offsets[idx]])
                        if cnt == 0:
                            continue
                        pts = sources[:, off : off + cnt]
                        q = charge[int(charge_offsets[idx]) : int(charge_offsets[idx]) + cnt]
                        z = (pts[0] - c[0]) + 1j * (pts[1] - c[1])
                        expn[0, b] += np.sum(q * np.log(-z))
                        inv_z = rscale / z
                        pow_z = inv_z.copy()
                        for k in range(1, nterms + 1):
                            expn[k, b] -= (1.0 / k) * np.sum(q * pow_z)
                            pow_z = pow_z * inv_z
                return np.zeros(nboxes, dtype=np.int32), expn
            return _l2dformta_imany

        if full == "h2dformmp":
            def _h2dformmp(*, zk, rscale, source, center, charge, nterms, **_kw):
                dx = source[0] - center[0]
                dy = source[1] - center[1]
                r = np.hypot(dx, dy)
                th = np.arctan2(dy, dx)
                mp = np.zeros(2 * nterms + 1, dtype=np.complex128)
                for m in range(-nterms, nterms + 1):
                    mp[m + nterms] = 0.25j * np.sum(
                        charge * jv(m, zk * r) * np.exp(-1j * m * th)
                    )
                return 0, mp
            return _h2dformmp

        if full == "h2dformta_imany":
            def _h2dformta_imany(
                *, zk, rscale, sources, sources_offsets, sources_starts,
                nsources, nsources_offsets, nsources_starts,
                centers, centers_offsets, nterms, charge,
                charge_offsets, charge_starts, **_kw,
            ):
                nboxes = len(centers_offsets)
                expn = np.zeros((2 * nterms + 1, nboxes), dtype=np.complex128)
                for b in range(nboxes):
                    c = centers[:, centers_offsets[b]]
                    s0, s1 = int(sources_starts[b]), int(sources_starts[b + 1])
                    for idx in range(s0, s1):
                        off = int(sources_offsets[idx])
                        cnt = int(nsources[nsources_offsets[idx]])
                        if cnt == 0:
                            continue
                        pts = sources[:, off : off + cnt]
                        q = charge[int(charge_offsets[idx]) : int(charge_offsets[idx]) + cnt]
                        dx = pts[0] - c[0]
                        dy = pts[1] - c[1]
                        r = np.hypot(dx, dy)
                        th = np.arctan2(dy, dx)
                        for m in range(-nterms, nterms + 1):
                            expn[m + nterms, b] += 0.25j * np.sum(
                                q * hankel1(m, zk * r) * np.exp(-1j * m * th)
                            )
                return np.zeros(nboxes, dtype=np.int32), expn
            return _h2dformta_imany

        if full == "l3dformmp":
            def _l3dformmp(*, rscale, source, center, charge, nterms, **_kw):
                dx = source - center[:, None]
                mp = np.zeros((nterms + 1, 2 * nterms + 1), dtype=np.complex128)
                for n in range(nterms + 1):
                    for m in range(-n, n + 1):
                        sh = np.conj(_solid_harm_3d(n, m, dx, rscale))
                        mp[n, m + nterms] = np.sum(charge * sh)
                return 0, mp
            return _l3dformmp

        if full == "l3dformta_imany":
            def _l3dformta_imany(
                *, rscale, sources, sources_offsets, sources_starts,
                nsources, nsources_offsets, nsources_starts,
                centers, centers_offsets, nterms, charge,
                charge_offsets, charge_starts, **_kw,
            ):
                nboxes = len(centers_offsets)
                expn = np.zeros((nterms + 1, 2 * nterms + 1, nboxes), dtype=np.complex128)
                for b in range(nboxes):
                    c = centers[:, centers_offsets[b]]
                    s0, s1 = int(sources_starts[b]), int(sources_starts[b + 1])
                    for idx in range(s0, s1):
                        off = int(sources_offsets[idx])
                        cnt = int(nsources[nsources_offsets[idx]])
                        if cnt == 0:
                            continue
                        pts = sources[:, off : off + cnt]
                        q = charge[int(charge_offsets[idx]) : int(charge_offsets[idx]) + cnt]
                        dx = pts - c[:, None]
                        r, th, ph = _cart_to_sph(dx)
                        for n in range(nterms + 1):
                            for m in range(-n, n + 1):
                                y_nm = np.conj(_sph_harm_y(n, m, th, ph))
                                val = np.sqrt(4.0 * np.pi / (2 * n + 1)) * (
                                    1.0 / ((rscale * r) ** n * r)
                                ) * y_nm
                                expn[n, m + nterms, b] += np.sum(q * val)
                return np.zeros(nboxes, dtype=np.int32), expn
            return _l3dformta_imany

        if full == "h3dformmp":
            def _h3dformmp(*, zk, rscale, source, center, charge, nterms, **_kw):
                dx = source - center[:, None]
                r, th, ph = _cart_to_sph(dx)
                mp = np.zeros((nterms + 1, 2 * nterms + 1), dtype=np.complex128)
                for n in range(nterms + 1):
                    jn = spherical_jn(n, zk * r)
                    fac = 4.0 * np.pi * 1j * zk / (rscale**n)
                    for m in range(-n, n + 1):
                        mp[n, m + nterms] = fac * np.sum(
                            charge * jn * np.conj(_sph_harm_y(n, m, th, ph))
                        )
                return 0, mp
            return _h3dformmp

        if full == "h3dformta_imany":
            def _h3dformta_imany(
                *, zk, rscale, sources, sources_offsets, sources_starts,
                nsources, nsources_offsets, nsources_starts,
                centers, centers_offsets, nterms, charge,
                charge_offsets, charge_starts, **_kw,
            ):
                nboxes = len(centers_offsets)
                expn = np.zeros((nterms + 1, 2 * nterms + 1, nboxes), dtype=np.complex128)
                for b in range(nboxes):
                    c = centers[:, centers_offsets[b]]
                    s0, s1 = int(sources_starts[b]), int(sources_starts[b + 1])
                    for idx in range(s0, s1):
                        off = int(sources_offsets[idx])
                        cnt = int(nsources[nsources_offsets[idx]])
                        if cnt == 0:
                            continue
                        pts = sources[:, off : off + cnt]
                        q = charge[int(charge_offsets[idx]) : int(charge_offsets[idx]) + cnt]
                        dx = pts - c[:, None]
                        r, th, ph = _cart_to_sph(dx)
                        for n in range(nterms + 1):
                            hn = spherical_jn(n, zk * r) + 1j * spherical_yn(n, zk * r)
                            fac = 4.0 * np.pi * 1j * zk / (rscale**n)
                            for m in range(-n, n + 1):
                                expn[n, m + nterms, b] += fac * np.sum(
                                    q * hn * np.conj(_sph_harm_y(n, m, th, ph))
                                )
                return np.zeros(nboxes, dtype=np.int32), expn
            return _h3dformta_imany

        if full in ("l2dformmp_imany", "h2dformmp_imany", "l3dformmp_imany", "h3dformmp_imany"):
            single_formmp = self.get_routine("%ddformmp")

            def _formmp_imany(
                *,
                rscale,
                sources,
                sources_offsets,
                sources_starts,
                nsources,
                nsources_offsets,
                nsources_starts,
                centers,
                centers_offsets,
                nterms,
                charge,
                charge_offsets,
                charge_starts,
                **kw,
            ):
                _ = nsources_starts, charge_starts
                nboxes = len(centers_offsets)
                if dim == 2:
                    expn_shape = (nterms + 1,) if eqn == "l" else (2 * nterms + 1,)
                else:
                    expn_shape = (nterms + 1, 2 * nterms + 1)
                expn = np.zeros((*expn_shape, nboxes), dtype=np.complex128)
                for b in range(nboxes):
                    c = centers[:, int(centers_offsets[b])]
                    s0, s1 = int(sources_starts[b]), int(sources_starts[b + 1])
                    for idx in range(s0, s1):
                        off = int(sources_offsets[idx])
                        cnt = int(nsources[int(nsources_offsets[idx])])
                        if cnt == 0:
                            continue
                        pts = sources[:, off : off + cnt]
                        c_off = int(charge_offsets[idx])
                        q_seg = charge[c_off : c_off + cnt]
                        ier_b, mp_b = single_formmp(
                            rscale=rscale,
                            source=pts,
                            center=c,
                            charge=q_seg,
                            nterms=nterms,
                            **kw,
                        )
                        if ier_b:
                            return np.full(nboxes, ier_b, dtype=np.int32), expn
                        expn[..., b] += mp_b
                return np.zeros(nboxes, dtype=np.int32), expn

            return _formmp_imany

        raise NotImplementedError(f"Mock routine {full!r} not implemented")

    def get_expn_eval_routine(self, expn_kind: str):
        eqn = self.eqn_letter
        dim = self.dim
        ifgrad = self.ifgrad

        if (eqn, dim, expn_kind) == ("l", 2, "ta"):
            def _l2dtaeval(*, rscale, center, expn, ztarg, **_kw):
                z = (ztarg[0] - center[0]) + 1j * (ztarg[1] - center[1])
                z_sc = z / rscale
                p = len(expn) - 1
                pot = np.zeros(ztarg.shape[1], dtype=np.complex128)
                dp = np.zeros(ztarg.shape[1], dtype=np.complex128)
                zp = np.ones_like(z_sc)
                zp_prev = np.zeros_like(z_sc)
                for k in range(p + 1):
                    pot += expn[k] * zp
                    if k >= 1:
                        dp += expn[k] * (k / rscale) * zp_prev
                    zp_prev = zp
                    zp = zp * z_sc
                grad = np.vstack([dp, 1j * dp]) if ifgrad else 0
                return pot, grad
            return _l2dtaeval

        if (eqn, dim, expn_kind) == ("l", 2, "mp"):
            def _l2dmpeval(*, rscale, center, expn, ztarg, **_kw):
                z = (ztarg[0] - center[0]) + 1j * (ztarg[1] - center[1])
                inv_z = rscale / z
                p = len(expn) - 1
                pot = expn[0] * np.log(z)
                dp = expn[0] / z
                pow_z = inv_z.copy()
                for k in range(1, p + 1):
                    pot += expn[k] * pow_z
                    dp -= expn[k] * (k / rscale) * pow_z * inv_z
                    pow_z = pow_z * inv_z
                grad = np.vstack([dp, 1j * dp]) if ifgrad else 0
                return pot, grad
            return _l2dmpeval

        if (eqn, dim, expn_kind) == ("h", 2, "ta"):
            def _h2dtaeval(*, zk, rscale, center, expn, ztarg, **_kw):
                dx = ztarg[0] - center[0]
                dy = ztarg[1] - center[1]
                r = np.hypot(dx, dy)
                th = np.arctan2(dy, dx)
                p = (len(expn) - 1) // 2
                pot = np.zeros(ztarg.shape[1], dtype=np.complex128)
                gx = np.zeros(ztarg.shape[1], dtype=np.complex128)
                gy = np.zeros(ztarg.shape[1], dtype=np.complex128)
                for m in range(-p, p + 1):
                    c = expn[m + p]
                    if c == 0:
                        continue
                    pot += c * jv(m, zk * r) * np.exp(1j * m * th)
                    if ifgrad:
                        # d/dx (J_m e^{im th}) = (k/2)(J_{m-1} e^{i(m-1)th} - J_{m+1} e^{i(m+1)th})
                        # d/dy (J_m e^{im th}) = (ik/2)(J_{m-1} e^{i(m-1)th} + J_{m+1} e^{i(m+1)th})
                        jm1 = jv(m - 1, zk * r) * np.exp(1j * (m - 1) * th)
                        jp1 = jv(m + 1, zk * r) * np.exp(1j * (m + 1) * th)
                        gx += c * (0.5 * zk) * (jm1 - jp1)
                        gy += c * (0.5j * zk) * (jm1 + jp1)
                grad = np.vstack([gx, gy]) if ifgrad else 0
                return pot, grad
            return _h2dtaeval

        if (eqn, dim, expn_kind) == ("h", 2, "mp"):
            def _h2dmpeval(*, zk, rscale, center, expn, ztarg, **_kw):
                dx = ztarg[0] - center[0]
                dy = ztarg[1] - center[1]
                r = np.hypot(dx, dy)
                th = np.arctan2(dy, dx)
                p = (len(expn) - 1) // 2
                pot = np.zeros(ztarg.shape[1], dtype=np.complex128)
                gx = np.zeros(ztarg.shape[1], dtype=np.complex128)
                gy = np.zeros(ztarg.shape[1], dtype=np.complex128)
                for m in range(-p, p + 1):
                    c = expn[m + p]
                    if c == 0:
                        continue
                    pot += c * hankel1(m, zk * r) * np.exp(1j * m * th)
                    if ifgrad:
                        hm1 = hankel1(m - 1, zk * r) * np.exp(1j * (m - 1) * th)
                        hp1 = hankel1(m + 1, zk * r) * np.exp(1j * (m + 1) * th)
                        gx += c * (0.5 * zk) * (hm1 - hp1)
                        gy += c * (0.5j * zk) * (hm1 + hp1)
                grad = np.vstack([gx, gy]) if ifgrad else 0
                return pot, grad
            return _h2dmpeval

        if (eqn, dim, expn_kind) == ("l", 3, "ta"):
            def _l3dtaeval(*, rscale, center, expn, ztarg, **_kw):
                dx = ztarg - center[:, None]
                p = expn.shape[0] - 1
                pot = np.zeros(ztarg.shape[1], dtype=np.complex128)
                grad = np.zeros((3, ztarg.shape[1]), dtype=np.complex128)
                for n in range(p + 1):
                    for m in range(-n, n + 1):
                        c = expn[n, m + p]
                        if c == 0:
                            continue
                        pot += c * _solid_harm_3d(n, m, dx, rscale)
                        if ifgrad:
                            grad += c * _solid_harm_3d_grad(n, m, dx, rscale)
                return pot, (grad if ifgrad else 0)
            return _l3dtaeval

        if (eqn, dim, expn_kind) == ("l", 3, "mp"):
            def _l3dmpeval(*, rscale, center, expn, ztarg, **_kw):
                dx = ztarg - center[:, None]
                r, th, ph = _cart_to_sph(dx)
                p = expn.shape[0] - 1
                pot = np.zeros(ztarg.shape[1], dtype=np.complex128)
                for n in range(p + 1):
                    for m in range(-n, n + 1):
                        c = expn[n, m + p]
                        if c == 0:
                            continue
                        pot += c * np.sqrt(4.0 * np.pi / (2 * n + 1)) * (
                            1.0 / ((rscale * r) ** n * r)
                        ) * _sph_harm_y(n, m, th, ph)
                return pot, 0
            return _l3dmpeval

        if (eqn, dim, expn_kind) == ("h", 3, "ta"):
            def _h3dtaeval(*, zk, rscale, center, expn, ztarg, **_kw):
                dx = ztarg - center[:, None]
                r, th, ph = _cart_to_sph(dx)
                p = expn.shape[0] - 1
                pot = np.zeros(ztarg.shape[1], dtype=np.complex128)
                grad = np.zeros((3, ztarg.shape[1]), dtype=np.complex128)
                for n in range(p + 1):
                    jn = spherical_jn(n, zk * r)
                    fac = rscale**n
                    for m in range(-n, n + 1):
                        c = expn[n, m + p]
                        if c == 0:
                            continue
                        pot += c * fac * jn * _sph_harm_y(n, m, th, ph)
                        if ifgrad:
                            h = 1e-6
                            for ax in range(3):
                                sh = np.zeros((3, 1))
                                sh[ax, 0] = h
                                def _ev(d):
                                    rr, tt, pp = _cart_to_sph(d)
                                    return spherical_jn(n, zk * rr) * _sph_harm_y(n, m, tt, pp)
                                grad[ax] += c * fac * (
                                    -_ev(dx + 2 * sh) + 8 * _ev(dx + sh)
                                    - 8 * _ev(dx - sh) + _ev(dx - 2 * sh)
                                ) / (12.0 * h)
                return pot, (grad if ifgrad else 0)
            return _h3dtaeval

        if (eqn, dim, expn_kind) == ("h", 3, "mp"):
            def _h3dmpeval(*, zk, rscale, center, expn, ztarg, **_kw):
                dx = ztarg - center[:, None]
                r, th, ph = _cart_to_sph(dx)
                p = expn.shape[0] - 1
                pot = np.zeros(ztarg.shape[1], dtype=np.complex128)
                for n in range(p + 1):
                    hn = spherical_jn(n, zk * r) + 1j * spherical_yn(n, zk * r)
                    fac = rscale**n
                    for m in range(-n, n + 1):
                        c = expn[n, m + p]
                        if c == 0:
                            continue
                        pot += c * fac * hn * _sph_harm_y(n, m, th, ph)
                return pot, 0
            return _h3dmpeval

        raise NotImplementedError(f"Mock eval ({eqn}, {dim}, {expn_kind}) not implemented")

    def get_translation_routine(self, wrangler, name: str, vec_suffix: str = "_vec"):
        eqn = self.eqn_letter
        dim = self.dim
        full = f"{eqn}{name % dim}"

        if full == "l2dmpmp":
            def _l2dmpmp(*, rscale1, center1, expn1, rscale2, center2, nterms2, **_kw):
                z0 = (center1[0] - center2[0]) + 1j * (center1[1] - center2[1])
                p1 = len(expn1) - 1
                out = np.zeros((nterms2 + 1, 1), dtype=np.complex128)
                out[0, 0] = expn1[0]
                for l in range(1, nterms2 + 1):
                    acc = -expn1[0] * ((z0 / rscale2) ** l) / l
                    for k in range(1, min(l, p1) + 1):
                        acc += (
                            expn1[k]
                            * comb(l - 1, k - 1)
                            * ((rscale1 / rscale2) ** k)
                            * ((z0 / rscale2) ** (l - k))
                        )
                    out[l, 0] = acc
                return out
            return _l2dmpmp

        if full == "l2dmploc":
            def _l2dmploc(
                *, rscale1, rscale1_offsets, rscale1_starts,
                center1, center1_offsets, center1_starts,
                expn1, expn1_offsets, expn1_starts,
                rscale2, center2, expn2, nterms2, **_kw,
            ):
                out = expn2.copy()
                p1 = expn1.shape[0] - 1
                ntgt = center2.shape[1]
                for b in range(ntgt):
                    c2 = center2[:, b]
                    rs2 = rscale2[b]
                    s0, s1 = int(expn1_starts[b]), int(expn1_starts[b + 1])
                    rs0 = int(rscale1_starts[b])
                    for idx_local, idx in enumerate(range(s0, s1)):
                        c1 = center1[:, int(center1_offsets[idx])]
                        rs1 = rscale1[int(rscale1_offsets[rs0 + idx_local])]
                        e1 = expn1[:, int(expn1_offsets[idx])]
                        z0 = (c1[0] - c2[0]) + 1j * (c1[1] - c2[1])
                        # log(z - z0) = log(-z0) - sum_{l>=1} (z/z0)^l / l
                        out[0, b] += e1[0] * np.log(-z0)
                        for k in range(1, p1 + 1):
                            out[0, b] += e1[k] * ((-rs1 / z0) ** k)
                        for l in range(1, nterms2 + 1):
                            acc = -e1[0] * ((rs2 / z0) ** l) / l
                            for k in range(1, p1 + 1):
                                acc += (
                                    e1[k]
                                    * comb(l + k - 1, k - 1)
                                    * ((-1) ** k)
                                    * ((rs1 / z0) ** k)
                                    * ((rs2 / z0) ** l)
                                )
                            out[l, b] += acc
                return out
            return _l2dmploc

        if full == "l2dlocloc":
            def _l2dlocloc(*, rscale1, center1, expn1, rscale2, center2, nterms2, **_kw):
                z0 = (center2[0] - center1[0]) + 1j * (center2[1] - center1[1])
                p1 = len(expn1) - 1
                out = np.zeros((nterms2 + 1, 1), dtype=np.complex128)
                for l in range(nterms2 + 1):
                    acc = 0.0j
                    for k in range(l, p1 + 1):
                        acc += (
                            expn1[k]
                            * comb(k, l)
                            * ((z0 / rscale1) ** (k - l))
                            * ((rscale2 / rscale1) ** l)
                        )
                    out[l, 0] = acc
                return out
            return _l2dlocloc

        if full == "h2dmpmp":
            def _h2dmpmp(*, zk, rscale1, center1, expn1, rscale2, center2, nterms2, **_kw):
                dx = center1[0] - center2[0]
                dy = center1[1] - center2[1]
                r = np.hypot(dx, dy)
                th = np.arctan2(dy, dx)
                p1 = (len(expn1) - 1) // 2
                out = np.zeros((2 * nterms2 + 1, 1), dtype=np.complex128)
                for m in range(-nterms2, nterms2 + 1):
                    acc = 0.0j
                    for l in range(-p1, p1 + 1):
                        acc += expn1[l + p1] * jv(m - l, zk * r) * np.exp(-1j * (m - l) * th)
                    out[m + nterms2, 0] = acc
                return out
            return _h2dmpmp

        if full == "h2dmploc":
            def _h2dmploc(
                *, zk, rscale1, rscale1_offsets, rscale1_starts,
                center1, center1_offsets, center1_starts,
                expn1, expn1_offsets, expn1_starts,
                rscale2, center2, expn2, nterms2, **_kw,
            ):
                out = expn2.copy()
                p1 = (expn1.shape[0] - 1) // 2
                ntgt = center2.shape[1]
                for b in range(ntgt):
                    c2 = center2[:, b]
                    s0, s1 = int(expn1_starts[b]), int(expn1_starts[b + 1])
                    for idx in range(s0, s1):
                        c1 = center1[:, int(center1_offsets[idx])]
                        e1 = expn1[:, int(expn1_offsets[idx])]
                        dx = c1[0] - c2[0]
                        dy = c1[1] - c2[1]
                        r = np.hypot(dx, dy)
                        th = np.arctan2(dy, dx)
                        for m in range(-nterms2, nterms2 + 1):
                            acc = 0.0j
                            for l in range(-p1, p1 + 1):
                                # H_l(k|x - c1|) e^{il phi_{x-c1}} = sum_m J_m(k|x-c2|) e^{im phi_{x-c2}} H_{l-m}(k|c2-c1|) e^{i(l-m) phi_{c2-c1}}
                                acc += e1[l + p1] * hankel1(l - m, zk * r) * np.exp(
                                    1j * (l - m) * (th + np.pi)
                                )
                            out[m + nterms2, b] += acc
                return out
            return _h2dmploc

        if full == "h2dlocloc":
            def _h2dlocloc(*, zk, rscale1, center1, expn1, rscale2, center2, nterms2, **_kw):
                dx = center2[0] - center1[0]
                dy = center2[1] - center1[1]
                r = np.hypot(dx, dy)
                th = np.arctan2(dy, dx)
                p1 = (len(expn1) - 1) // 2
                out = np.zeros((2 * nterms2 + 1, 1), dtype=np.complex128)
                for m in range(-nterms2, nterms2 + 1):
                    acc = 0.0j
                    for l in range(-p1, p1 + 1):
                        acc += expn1[l + p1] * jv(l - m, zk * r) * np.exp(1j * (l - m) * th)
                    out[m + nterms2, 0] = acc
                return out
            return _h2dlocloc

        if full in ("l3dmpmp", "l3dmploc", "l3dlocloc", "h3dmpmp", "h3dmploc", "h3dlocloc"):
            # Spherical-quadrature projection translators for exact 3D Laplace/Helmholtz mock
            mpeval = self.get_expn_eval_routine("mp")
            taeval = self.get_expn_eval_routine("ta")

            def _project_to_local(vals, r_s, rscale2, nterms2, zk=None):
                pts, w_s = _sphere_quad_nodes(nterms2)
                _, th, ph = _cart_to_sph(pts)
                out = np.zeros((nterms2 + 1, 2 * nterms2 + 1), dtype=np.complex128)
                for n in range(nterms2 + 1):
                    if eqn == "l":
                        denom = np.sqrt(4.0 * np.pi / (2 * n + 1)) * ((rscale2 * r_s) ** n)
                    else:
                        denom = (rscale2**n) * spherical_jn(n, zk * r_s)
                    for m in range(-n, n + 1):
                        out[n, m + nterms2] = (
                            np.sum(w_s * vals * np.conj(_sph_harm_y(n, m, th, ph))) / denom
                        )
                return out

            def _project_to_mpole(vals, r_s, rscale2, nterms2, zk=None):
                pts, w_s = _sphere_quad_nodes(nterms2)
                _, th, ph = _cart_to_sph(pts)
                out = np.zeros((nterms2 + 1, 2 * nterms2 + 1), dtype=np.complex128)
                for n in range(nterms2 + 1):
                    if eqn == "l":
                        denom = np.sqrt(4.0 * np.pi / (2 * n + 1)) / (
                            ((rscale2 * r_s) ** n) * r_s
                        )
                    else:
                        hn = spherical_jn(n, zk * r_s) + 1j * spherical_yn(n, zk * r_s)
                        denom = (rscale2**n) * hn
                    for m in range(-n, n + 1):
                        out[n, m + nterms2] = (
                            np.sum(w_s * vals * np.conj(_sph_harm_y(n, m, th, ph))) / denom
                        )
                return out

            if full.endswith("mpmp"):
                def _mpmp3d(*, rscale1, center1, expn1, rscale2, center2, nterms2, zk=None, **_kw):
                    pts, _ = _sphere_quad_nodes(nterms2)
                    r_s = 3.0 * max(float(np.linalg.norm(center1 - center2)), 0.25)
                    kw = {"zk": zk} if zk is not None else {}
                    vals, _ = mpeval(rscale=rscale1, center=center1, expn=expn1, ztarg=center2[:, None] + r_s * pts, **kw)
                    return _project_to_mpole(vals, r_s, rscale2, nterms2, zk=zk)[..., None]
                return _mpmp3d

            if full.endswith("locloc"):
                def _locloc3d(*, rscale1, center1, expn1, rscale2, center2, nterms2, zk=None, **_kw):
                    pts, _ = _sphere_quad_nodes(nterms2)
                    r_s = 0.5 * max(float(np.linalg.norm(center2 - center1)), 0.125)
                    kw = {"zk": zk} if zk is not None else {}
                    vals, _ = taeval(rscale=rscale1, center=center1, expn=expn1, ztarg=center2[:, None] + r_s * pts, **kw)
                    return _project_to_local(vals, r_s, rscale2, nterms2, zk=zk)[..., None]
                return _locloc3d

            def _mploc3d(
                *, rscale1, rscale1_offsets, rscale1_starts,
                center1, center1_offsets, center1_starts,
                expn1, expn1_offsets, expn1_starts,
                rscale2, center2, expn2, nterms2, zk=None, **_kw,
            ):
                out = expn2.copy()
                pts, _ = _sphere_quad_nodes(nterms2)
                kw = {"zk": zk} if zk is not None else {}
                ntgt = center2.shape[1]
                for b in range(ntgt):
                    c2 = center2[:, b]
                    rs2 = rscale2[b]
                    s0, s1 = int(expn1_starts[b]), int(expn1_starts[b + 1])
                    if s0 == s1:
                        continue
                    rs0 = int(rscale1_starts[b])
                    dists = [
                        float(np.linalg.norm(center1[:, int(center1_offsets[idx])] - c2))
                        for idx in range(s0, s1)
                    ]
                    r_s = 0.25 * min(dists)
                    ztarg = c2[:, None] + r_s * pts
                    vals = np.zeros(ztarg.shape[1], dtype=np.complex128)
                    for idx_local, idx in enumerate(range(s0, s1)):
                        c1 = center1[:, int(center1_offsets[idx])]
                        rs1 = rscale1[int(rscale1_offsets[rs0 + idx_local])]
                        e1 = expn1[:, :, int(expn1_offsets[idx])]
                        v, _ = mpeval(rscale=rs1, center=c1, expn=e1, ztarg=ztarg, **kw)
                        vals += v
                    out[:, :, b] += _project_to_local(vals, r_s, rs2, nterms2, zk=zk)
                return out
            return _mploc3d

        raise NotImplementedError(f"Mock translation {full!r} not implemented")


class _MockFMMLibWrangler(FPNDFMMLibExpansionWrangler):
    """Subclass disabling direct pyfmmlib imports so analytical mock routines are used."""

    def _get_batched_formmp_routine(self):
        return None

    def projection_quad_extra_kwargs(self, level=None, order=None):
        return {}

    def m2l_rotation_matrices(self):
        return (None, None, -1)


# ---------------------------------------------------------------------------
# Helpers for building meshes, tables, and manufactured Gaussian solutions
# ---------------------------------------------------------------------------


def _exact_gaussian(dim: int, pts: np.ndarray, alpha: float = 20.0, k: float = 0.0):
    r2 = np.sum(pts * pts, axis=0)
    u = np.exp(-alpha * r2)
    f_lap = (2.0 * dim * alpha - 4.0 * (alpha**2) * r2) * u
    f = f_lap - (k * k) * u
    grad_u = -2.0 * alpha * pts * u[None, :]
    return f, u, grad_u


def _build_problem(
    queue,
    tmp_path,
    *,
    dim: int,
    q: int,
    level: int,
    kernel_kind: str = "laplace",
    helmholtz_k: float = 1.5,
    adaptive: bool = False,
    with_grad: bool = False,
):
    ctx = queue.context
    a, b = -1.0, 1.0
    mesh_cls = MeshGen2D if dim == 2 else MeshGen3D
    mesh = mesh_cls(q, level, a=a, b=b, queue=queue)
    if adaptive:
        ctrs = mesh.get_cell_centers()
        r = np.linalg.norm(ctrs, axis=1)
        mesh.update_mesh(-r, top_fraction_of_cells=0.25, bottom_fraction_of_cells=0.0)
    q_pts, q_w, tree, trav = build_geometry_info(ctx, queue, dim, q, mesh, a=a, b=b)
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
    w_np = q_w.get(queue)

    base_knl = (
        sk.LaplaceKernel(dim) if kernel_kind == "laplace" else sk.HelmholtzKernel(dim)
    )
    target_kernels = (
        [base_knl, sk.AxisTargetDerivative(0, base_knl)] if with_grad else [base_knl]
    )

    tm = NearFieldInteractionTableManager(
        str(tmp_path / f"nft_fmmlib_pde_{kernel_kind}_{dim}d_q{q}_{int(with_grad)}.sqlite"),
        root_extent=2.0,
        dtype=(np.complex128 if kernel_kind == "helmholtz" else np.float64),
        queue=queue,
    )
    cfg = DuffyBuildConfig(
        radial_rule="tanh-sinh-fast",
        regular_quad_order=12 if dim == 2 else 6,
        radial_quad_order=25 if dim == 2 else 15,
    )

    leaf_levs = sorted({
        int(lv)
        for lv, cnt in zip(
            tree.box_levels.get(queue),
            tree.box_target_counts_nonchild.get(queue),
            strict=False,
        )
        if int(cnt) > 0
    })

    tables_by_knl = {}
    for knl in target_kernels:
        if kernel_kind == "laplace":
            if isinstance(knl, sk.AxisTargetDerivative):
                tbl, _ = tm.get_table(
                    dim, repr(knl), q, sumpy_knl=knl, queue=queue, build_config=cfg
                )
            else:
                tbl, _ = tm.get_table(
                    dim, "Laplace", q, queue=queue, build_config=cfg
                )
            tables_by_knl[repr(knl)] = [tbl]
        else:
            k_label = "Helmholtz-Dx" if isinstance(knl, sk.AxisTargetDerivative) else "Helmholtz"
            lev_tables = []
            for lv in range(leaf_levs[0], leaf_levs[-1] + 1):
                tbl, _ = tm.get_table(
                    dim,
                    k_label,
                    q,
                    sumpy_knl=knl,
                    source_box_level=lv,
                    k=helmholtz_k,
                    queue=queue,
                    build_config=cfg,
                )
                lev_tables.append(tbl)
            tables_by_knl[repr(knl)] = lev_tables

    nft = (
        tables_by_knl[repr(target_kernels[0])]
        if len(target_kernels) == 1
        else tables_by_knl
    )
    return pts_np, w_np, tree, trav, target_kernels, nft


# ---------------------------------------------------------------------------
# Unit tests: Walsh-Hadamard octant folding & compatibility / fallback checks
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("dim", "q"), [(2, 3), (2, 4), (2, 6), (3, 3), (3, 4)])
def test_general_octant_folding_exact_complex(fp64_queue, dim: int, q: int):
    rng = np.random.default_rng(100 + dim * 10 + q)
    n_q = q**dim
    mat = rng.standard_normal((n_q, 9)) + 1j * rng.standard_normal((n_q, 9))
    oct_meta = _build_octant_butterfly_meta(fp64_queue, dim, q, np.dtype(np.complex128))
    m_oct = _fold_general_to_octant_matrix(mat, oct_meta, verify_tol=1e-13)
    assert m_oct.shape == (oct_meta.n_par * oct_meta.n_oct, 9)


def test_fmmlib_pde_conforming_activation_and_fallbacks(fp64_queue, tmp_path):
    pts_np, w_np, tree, trav, target_kernels, nft = _build_problem(
        fp64_queue, tmp_path, dim=2, q=4, level=3, kernel_kind="laplace"
    )
    ti = _AnalyticFMMLibTreeIndep(fp64_queue.context, None, None, target_kernels)
    l2o = lambda *args: 8

    # Default "auto" activates for q >= 3 and list1_backend == "auto"
    w_auto = _MockFMMLibWrangler(
        ti, fp64_queue, tree, nft, np.complex128, l2o, 4,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        traversal=trav,
    )
    assert isinstance(w_auto._pde_conforming_engine, FMMLibPDEConformingEngine)
    assert w_auto._pde_conforming_active()

    # pde_conforming=False disables cleanly
    w_off = _MockFMMLibWrangler(
        ti, fp64_queue, tree, nft, np.complex128, l2o, 4,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        traversal=trav,
        pde_conforming=False,
    )
    assert w_off._pde_conforming_engine is None
    assert not w_off._pde_conforming_active()

    # list1_backend="loopy" disables auto activation
    w_loopy = _MockFMMLibWrangler(
        ti, fp64_queue, tree, nft, np.complex128, l2o, 4,
        list1_extra_kwargs={"infer_kernel_scaling": True, "list1_backend": "loopy"},
        traversal=trav,
    )
    assert w_loopy._pde_conforming_engine is None

    # Fake table without .data falls back cleanly (e.g., batched-stage unit tests)
    fake_tbl = SimpleNamespace(source_box_extent=2.0, quad_order=4, is_built=True)
    w_fake = _MockFMMLibWrangler(
        ti, fp64_queue, tree, [fake_tbl], np.complex128, l2o, 4,
        traversal=trav,
    )
    assert w_fake._pde_conforming_engine is None

    # Verify _AnalyticFMMLibTreeIndep supports *formmp_imany vs explicitly serial single-box P2M
    formmp_imany = ti.get_routine("%ddformmp", suffix="_imany")
    formmp_serial = ti.get_routine("%ddformmp")
    htrav = w_off.traversal
    sw_tree = w_off.reorder_sources(np.ones(pts_np.shape[1], dtype=np.complex128))
    mp_single = w_off.multipole_expansion_zeros()
    all_src = w_off._get_single_sources_array()
    all_ctr = w_off._get_single_box_centers_array()
    for lev in range(w_off.tree.nlevels):
        s0, s1 = int(htrav.level_start_source_box_nrs[lev]), int(htrav.level_start_source_box_nrs[lev + 1])
        if s0 == s1:
            continue
        lev_start, mp_view = w_off.multipole_expansions_view(mp_single, lev)
        for bid in np.asarray(htrav.source_boxes[s0:s1]):
            cnt = int(w_off.tree.box_source_counts_nonchild[bid])
            if cnt == 0:
                continue
            b0 = int(w_off.tree.box_source_starts[bid])
            ier, mp_box = formmp_serial(
                rscale=w_off.level_to_rscale(lev),
                source=np.asfortranarray(all_src[:, b0 : b0 + cnt]),
                center=all_ctr[:, bid],
                charge=np.ascontiguousarray(sw_tree[b0 : b0 + cnt], dtype=np.complex128),
                nterms=w_off.level_orders[lev],
                **w_off.kernel_kwargs,
            )
            assert int(ier) == 0
            mp_view[int(bid) - int(lev_start)] = np.asarray(mp_box).T
    mp_batched = w_off._form_multipoles_batched(
        formmp_imany, htrav.level_start_source_box_nrs, htrav.source_boxes, [sw_tree]
    )
    np.testing.assert_allclose(mp_batched, mp_single, rtol=1e-13, atol=1e-14)


def test_fmmlib_pde_conforming_rejects_mismatched_custom_table_extent(
    fp64_queue, tmp_path
):
    """Custom single-table policy with mismatched extent falls back cleanly (#18)."""
    _, _, tree, trav, target_kernels, nft = _build_problem(
        fp64_queue, tmp_path, dim=2, q=4, level=3, kernel_kind="laplace"
    )
    ti = _AnalyticFMMLibTreeIndep(fp64_queue.context, None, None, target_kernels)
    l2o = lambda *args: 8

    # Table is built at root_extent=2.0 while leaf boxes at level 3 have extent 0.25.
    w_custom = _MockFMMLibWrangler(
        ti,
        fp64_queue,
        tree,
        nft,
        np.complex128,
        l2o,
        4,
        list1_extra_kwargs={
            "infer_kernel_scaling": False,
            "kernel_scaling_code": "1.0",
            "kernel_displacement_code": "0.0",
        },
        traversal=trav,
        pde_conforming=True,
    )
    ok, reason = FMMLibPDEConformingEngine.check_compatibility(w_custom)
    assert not ok
    assert "extent" in reason.lower()
    assert w_custom._pde_conforming_engine is None


def test_fmmlib_pde_conforming_eval_direct_is_lazy_without_pyfmmlib(
    fp64_queue, tmp_path
):
    """eval_direct / list1_only must not probe FMMLib P2M/L2P routines (#19)."""
    pts_np, w_np, tree, trav, target_kernels, nft = _build_problem(
        fp64_queue, tmp_path, dim=2, q=4, level=3, kernel_kind="laplace"
    )
    f_np, _, _ = _exact_gaussian(2, pts_np, alpha=5.0)

    probe_calls: list[str] = []

    class _NoProbeTreeIndep(_AnalyticFMMLibTreeIndep):
        def get_routine(self, name: str, suffix: str = ""):
            probe_calls.append(f"get_routine:{name}{suffix}")
            raise AssertionError("eval_direct must not call get_routine")

        def get_expn_eval_routine(self, expn_kind: str):
            probe_calls.append(f"get_expn_eval_routine:{expn_kind}")
            raise AssertionError("eval_direct must not call get_expn_eval_routine")

    ti_ref = _AnalyticFMMLibTreeIndep(fp64_queue.context, None, None, target_kernels)
    ti_lazy = _NoProbeTreeIndep(fp64_queue.context, None, None, target_kernels)
    l2o = lambda *args: 8

    w_ref = _MockFMMLibWrangler(
        ti_ref,
        fp64_queue,
        tree,
        nft,
        np.complex128,
        l2o,
        4,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        traversal=trav,
        pde_conforming=False,
    )
    w_lazy = _MockFMMLibWrangler(
        ti_lazy,
        fp64_queue,
        tree,
        nft,
        np.complex128,
        l2o,
        4,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        traversal=trav,
        pde_conforming=True,
    )
    assert w_lazy._pde_conforming_engine is not None
    assert probe_calls == []

    # Spy on modal eval_direct to prove both standalone and list1_only calls reach it
    modal_direct_calls = 0
    orig_eval_direct = w_lazy._pde_conforming_engine.eval_direct

    def _spy_eval_direct(*args, **kwargs):
        nonlocal modal_direct_calls
        modal_direct_calls += 1
        return orig_eval_direct(*args, **kwargs)

    w_lazy._pde_conforming_engine.eval_direct = _spy_eval_direct

    htrav = w_lazy.traversal
    f_tree = w_lazy.reorder_sources(f_np.astype(np.complex128))
    l1_lazy, _ = w_lazy.eval_direct(
        htrav.target_boxes,
        htrav.neighbor_source_boxes_starts,
        htrav.neighbor_source_boxes_lists,
        f_tree,
    )
    l1_ref, _ = w_ref.eval_direct(
        htrav.target_boxes,
        htrav.neighbor_source_boxes_starts,
        htrav.neighbor_source_boxes_lists,
        f_tree,
    )
    assert modal_direct_calls == 1
    assert probe_calls == []
    assert np.linalg.norm(l1_lazy - l1_ref) / np.linalg.norm(l1_ref) < 5e-3

    # Full driver list1_only=True must also reach modal List 1 without P2M/L2P probes
    res_l1 = drive_volume_fmm(trav, w_lazy, f_np * w_np, f_np, list1_only=True)
    assert modal_direct_calls == 2
    assert probe_calls == []
    assert res_l1.shape == f_np.shape

    # Non-canonical far-field weights during a full solve must NOT corrupt List 1's bare density
    w_nc_ref = _MockFMMLibWrangler(
        ti_ref, fp64_queue, tree, nft, np.complex128, l2o, 4,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        traversal=trav, pde_conforming=False,
    )
    w_nc_pde = _MockFMMLibWrangler(
        ti_ref, fp64_queue, tree, nft, np.complex128, l2o, 4,
        list1_extra_kwargs={"infer_kernel_scaling": True},
        traversal=trav, pde_conforming=True,
    )
    noncanon_sw = 2.0 * f_np * w_np
    u_nc_ref = drive_volume_fmm(trav, w_nc_ref, noncanon_sw, f_np)
    u_nc_pde = drive_volume_fmm(trav, w_nc_pde, noncanon_sw, f_np)
    assert np.linalg.norm(u_nc_pde - u_nc_ref) / np.linalg.norm(u_nc_ref) < 5e-3


# ---------------------------------------------------------------------------
# Stage parity (< 1e-13) & full FMM accuracy for 2D/3D Laplace and Helmholtz
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("dim", "kernel_kind", "q", "level", "p_fmm", "adaptive", "with_grad"),
    [
        (2, "laplace", 5, 4, 10, False, False),
        (2, "laplace", 5, 3, 10, True, False),
        (2, "laplace", 5, 4, 10, False, True),
        (2, "helmholtz", 5, 4, 10, False, False),
        (2, "helmholtz", 5, 4, 10, False, True),
        (3, "laplace", 4, 3, 6, False, False),
        (3, "laplace", 4, 3, 6, False, True),
        (3, "helmholtz", 4, 3, 6, False, False),
    ],
)
def test_fmmlib_pde_conforming_stage_parity_and_full_fmm(
    fp64_queue,
    tmp_path,
    dim: int,
    kernel_kind: str,
    q: int,
    level: int,
    p_fmm: int,
    adaptive: bool,
    with_grad: bool,
):
    """Verify P2M, List 1, L2P stage parity (<1e-13) and full FMM vs exact Gaussian."""
    hk = 1.5 if kernel_kind == "helmholtz" else 0.0
    pts_np, w_np, tree, trav, target_kernels, nft = _build_problem(
        fp64_queue,
        tmp_path,
        dim=dim,
        q=q,
        level=level,
        kernel_kind=kernel_kind,
        helmholtz_k=hk,
        adaptive=adaptive,
        with_grad=with_grad,
    )
    f_np, u_ex, grad_ex = _exact_gaussian(
        dim, pts_np, alpha=(12.0 if dim == 2 else 8.0), k=hk
    )

    ti = _AnalyticFMMLibTreeIndep(fp64_queue.context, None, None, target_kernels)
    l2o = lambda *args: p_fmm
    kkw = {"k": hk} if kernel_kind == "helmholtz" else {}
    l1_kw = {"infer_kernel_scaling": True} if kernel_kind == "laplace" else {}

    w_ref = _MockFMMLibWrangler(
        ti, fp64_queue, tree, nft, np.complex128, l2o, q,
        kernel_extra_kwargs=kkw,
        list1_extra_kwargs=l1_kw,
        traversal=trav,
        pde_conforming=False,
    )
    # strip_muted=False gives exact discrete P2M & L2P parity (< 1e-13)
    w_exact = _MockFMMLibWrangler(
        ti, fp64_queue, tree, nft, np.complex128, l2o, q,
        kernel_extra_kwargs=kkw,
        list1_extra_kwargs=l1_kw,
        traversal=trav,
        pde_conforming=PDEConformingConfig(strip_muted=False, truncate_l2p=False),
    )
    # Default config (strip_muted=True) for full end-to-end FMM accuracy
    w_pde = _MockFMMLibWrangler(
        ti, fp64_queue, tree, nft, np.complex128, l2o, q,
        kernel_extra_kwargs=kkw,
        list1_extra_kwargs=l1_kw,
        traversal=trav,
        pde_conforming=PDEConformingConfig(),
    )
    assert w_exact._pde_conforming_engine is not None
    assert w_pde._pde_conforming_engine is not None

    htrav = w_ref.traversal
    sw_tree = w_ref.reorder_sources((f_np * w_np).astype(np.complex128))
    f_tree = w_ref.reorder_sources(f_np.astype(np.complex128))

    # 1. P2M exact parity (< 1e-13)
    mp_ref, _ = w_ref.form_multipoles(
        htrav.level_start_source_box_nrs, htrav.source_boxes, [sw_tree]
    )
    mp_exact, _ = w_exact.form_multipoles(
        htrav.level_start_source_box_nrs, htrav.source_boxes, [sw_tree]
    )
    rel_p2m = np.linalg.norm(mp_exact - mp_ref) / max(np.linalg.norm(mp_ref), 1e-30)
    assert rel_p2m < 1e-13, f"P2M rel err={rel_p2m:.3e}"

    # 2. L2P exact parity (< 1e-13, random local expansions with high-degree tail)
    rng = np.random.default_rng(77)
    loc_exps = w_ref.local_expansion_zeros()
    loc_exps[:] = rng.standard_normal(loc_exps.shape) + 1j * rng.standard_normal(
        loc_exps.shape
    )
    l2p_ref, _ = w_ref.eval_locals(
        htrav.level_start_target_box_nrs, htrav.target_boxes, loc_exps
    )
    l2p_exact, _ = w_exact.eval_locals(
        htrav.level_start_target_box_nrs, htrav.target_boxes, loc_exps
    )
    l2p_ref_list = [l2p_ref] if len(target_kernels) == 1 else list(l2p_ref)
    l2p_exact_list = [l2p_exact] if len(target_kernels) == 1 else list(l2p_exact)
    for k_i, (r_arr, p_arr) in enumerate(zip(l2p_ref_list, l2p_exact_list, strict=True)):
        rel_l2p = np.linalg.norm(p_arr - r_arr) / max(np.linalg.norm(r_arr), 1e-30)
        assert rel_l2p < 1e-13, f"L2P[{k_i}] rel err={rel_l2p:.3e}"

    # 3. Standalone List 1 (eval_direct) accuracy vs reference table List 1
    l1_ref, _ = w_ref.eval_direct(
        htrav.target_boxes,
        htrav.neighbor_source_boxes_starts,
        htrav.neighbor_source_boxes_lists,
        f_tree,
    )
    l1_pde, _ = w_pde.eval_direct(
        htrav.target_boxes,
        htrav.neighbor_source_boxes_starts,
        htrav.neighbor_source_boxes_lists,
        f_tree,
    )
    l1_ref_list = [l1_ref] if len(target_kernels) == 1 else list(l1_ref)
    l1_pde_list = [l1_pde] if len(target_kernels) == 1 else list(l1_pde)
    # List 1 projects smooth harmonic/Helmholtz fields onto H_{deg_H}
    l1_tol = 1e-2 if dim == 3 else 1e-3
    for k_i, (r_arr, p_arr) in enumerate(zip(l1_ref_list, l1_pde_list, strict=True)):
        rel_l1 = np.linalg.norm(p_arr - r_arr) / max(np.linalg.norm(r_arr), 1e-30)
        tol_k = (3e-2 if k_i > 0 else l1_tol) if dim == 3 else l1_tol
        assert rel_l1 < tol_k, f"List1[{k_i}] rel err={rel_l1:.3e}"

    # 4. Full end-to-end drive_volume_fmm (with deferred List 1 + L2P fusion!)
    # Spy on engine stage methods to verify all three accelerated stages execute (#2)
    eng = w_pde._pde_conforming_engine
    call_counts = {"form_multipoles": 0, "eval_direct": 0, "eval_locals": 0}
    orig_p2m = eng.form_multipoles
    orig_l1 = eng.eval_direct
    orig_l2p = eng.eval_locals

    def _spy_p2m(*args, **kwargs):
        call_counts["form_multipoles"] += 1
        return orig_p2m(*args, **kwargs)

    def _spy_l1(*args, **kwargs):
        call_counts["eval_direct"] += 1
        return orig_l1(*args, **kwargs)

    def _spy_l2p(*args, **kwargs):
        call_counts["eval_locals"] += 1
        return orig_l2p(*args, **kwargs)

    eng.form_multipoles = _spy_p2m
    eng.eval_direct = _spy_l1
    eng.eval_locals = _spy_l2p

    res_ref = drive_volume_fmm(trav, w_ref, f_np * w_np, f_np)
    res_pde = drive_volume_fmm(trav, w_pde, f_np * w_np, f_np)
    assert call_counts["form_multipoles"] >= 1
    assert call_counts["eval_direct"] >= 1
    assert call_counts["eval_locals"] >= 1
    res_ref_list = [res_ref] if len(target_kernels) == 1 else list(res_ref)
    res_pde_list = [res_pde] if len(target_kernels) == 1 else list(res_pde)

    # Compare PDE-conforming FMM against standard FMMLib FMM and exact Gaussian!
    u_pde_0 = res_pde_list[0].real if kernel_kind == "helmholtz" else res_pde_list[0]
    err_vs_ref = np.linalg.norm(res_pde_list[0] - res_ref_list[0]) / np.linalg.norm(
        res_ref_list[0]
    )
    assert err_vs_ref < l1_tol, f"Full FMM vs ref err={err_vs_ref:.3e}"

    err_vs_exact = np.linalg.norm(u_pde_0 - u_ex) / np.linalg.norm(u_ex)
    exact_tol = 2e-2 if dim == 3 else 5e-4
    assert err_vs_exact < exact_tol, f"Full FMM vs exact Gaussian err={err_vs_exact:.3e}"

    if with_grad:
        g_pde = res_pde_list[1].real
        g_ref = res_ref_list[1].real
        err_g_ref = np.linalg.norm(g_pde - g_ref) / np.linalg.norm(g_ref)
        assert err_g_ref < (3e-2 if dim == 3 else 2e-3), f"Grad FMM vs ref err={err_g_ref:.3e}"
        err_g_ex = np.linalg.norm(g_pde - grad_ex[0]) / np.linalg.norm(grad_ex[0])
        assert err_g_ex < (4e-2 if dim == 3 else 5e-3), f"Grad FMM vs exact err={err_g_ex:.3e}"


@pytest.mark.skipif(not _HAS_PYFMMLIB, reason="pyfmmlib not installed")
@pytest.mark.parametrize(("dim", "kernel_kind"), [(2, "laplace"), (2, "helmholtz"), (3, "laplace")])
def test_live_pyfmmlib_pde_conforming_integration(fp64_queue, tmp_path, dim, kernel_kind):
    """Live integration test against real pyfmmlib when installed."""
    hk = 1.5 if kernel_kind == "helmholtz" else 0.0
    q = 5 if dim == 2 else 4
    level = 4 if dim == 2 else 3
    p_fmm = 10 if dim == 2 else 8
    pts_np, w_np, tree, trav, target_kernels, nft = _build_problem(
        fp64_queue, tmp_path, dim=dim, q=q, level=level, kernel_kind=kernel_kind, helmholtz_k=hk
    )
    f_np, u_ex, _ = _exact_gaussian(dim, pts_np, alpha=10.0, k=hk)

    ti = FPNDFMMLibTreeIndependentDataForWrangler(
        fp64_queue.context, None, None, target_kernels
    )
    kkw = {"k": hk} if kernel_kind == "helmholtz" else {}
    l1_kw = {"infer_kernel_scaling": True} if kernel_kind == "laplace" else {}

    w_ref = FPNDFMMLibExpansionWrangler(
        ti, fp64_queue, tree, nft, np.complex128, lambda *a: p_fmm, q,
        kernel_extra_kwargs=kkw, list1_extra_kwargs=l1_kw,
        traversal=trav, pde_conforming=False,
    )
    w_exact = FPNDFMMLibExpansionWrangler(
        ti, fp64_queue, tree, nft, np.complex128, lambda *a: p_fmm, q,
        kernel_extra_kwargs=kkw, list1_extra_kwargs=l1_kw,
        traversal=trav,
        pde_conforming=PDEConformingConfig(strip_muted=False, truncate_l2p=False),
    )
    w_pde = FPNDFMMLibExpansionWrangler(
        ti, fp64_queue, tree, nft, np.complex128, lambda *a: p_fmm, q,
        kernel_extra_kwargs=kkw, list1_extra_kwargs=l1_kw,
        traversal=trav, pde_conforming="auto",
    )
    assert w_exact._pde_conforming_engine is not None
    assert w_pde._pde_conforming_engine is not None

    # 1. Exact stage parity (< 1e-12) against live pyfmmlib
    htrav = w_ref.traversal
    sw_tree = w_ref.reorder_sources((f_np * w_np).astype(np.complex128))
    mp_ref, _ = w_ref.form_multipoles(
        htrav.level_start_source_box_nrs, htrav.source_boxes, [sw_tree]
    )
    mp_exact, _ = w_exact.form_multipoles(
        htrav.level_start_source_box_nrs, htrav.source_boxes, [sw_tree]
    )
    rel_p2m = np.linalg.norm(mp_exact - mp_ref) / max(np.linalg.norm(mp_ref), 1e-30)
    assert rel_p2m < 1e-12, f"Live pyfmmlib P2M rel err={rel_p2m:.3e}"

    rng = np.random.default_rng(123)
    loc_exps = w_ref.local_expansion_zeros()
    loc_exps[:] = rng.standard_normal(loc_exps.shape) + 1j * rng.standard_normal(
        loc_exps.shape
    )
    l2p_ref, _ = w_ref.eval_locals(
        htrav.level_start_target_box_nrs, htrav.target_boxes, loc_exps
    )
    l2p_exact, _ = w_exact.eval_locals(
        htrav.level_start_target_box_nrs, htrav.target_boxes, loc_exps
    )
    rel_l2p = np.linalg.norm(l2p_exact - l2p_ref) / max(np.linalg.norm(l2p_ref), 1e-30)
    assert rel_l2p < 1e-12, f"Live pyfmmlib L2P rel err={rel_l2p:.3e}"

    # 2. Full FMM accuracy on a resolved mesh
    u_ref = drive_volume_fmm(trav, w_ref, f_np * w_np, f_np)
    u_pde = drive_volume_fmm(trav, w_pde, f_np * w_np, f_np)
    rel_diff = np.linalg.norm(u_pde - u_ref) / np.linalg.norm(u_ref)
    assert rel_diff < (5e-3 if dim == 2 else 3e-2), (
        f"Live pyfmmlib {dim}D {kernel_kind} rel_diff={rel_diff:.3e}"
    )
    err_ref = np.linalg.norm(u_ref.real - u_ex) / np.linalg.norm(u_ex)
    rel_ex = np.linalg.norm(u_pde.real - u_ex) / np.linalg.norm(u_ex)
    assert rel_ex < (5e-3 if dim == 2 else 5e-2), (
        f"Live pyfmmlib {dim}D {kernel_kind} rel_ex={rel_ex:.3e} (err_ref={err_ref:.3e})"
    )
    assert rel_ex <= max(5.0 * err_ref, 5e-3 if dim == 2 else 3e-2)


def test_fmmlib_pde_conforming_2d_high_order_q12_l2p_exact(fp64_queue, tmp_path):
    """Regression test: equilibrated D_k sparsification preserves machine-precision L2P at 2D q=12.

    At high quadrature order (2D q=12, deg_H=23), Sumpy's VolumeTaylor basis
    columns scale down to ~1e-29 (1/23! * 2^-23), so raw column-max thresholding
    of D_k = P_H @ V_loc can drop genuine O(1) low-degree entries whenever
    amplified roundoff noise in high-degree rows exceeds 1e13 * |D_k[0, 0]|.
    """
    from volumential.fmm.pde_conforming.basis import _sparsify_projected_matrix

    pts_np, _w_np, tree, trav, target_kernels, nft = _build_problem(
        fp64_queue, tmp_path, dim=2, q=12, level=3, kernel_kind="laplace"
    )
    _ = pts_np
    ti = _AnalyticFMMLibTreeIndep(fp64_queue.context, None, None, target_kernels)

    for p_fmm in (12, 18):
        w_ref = _MockFMMLibWrangler(
            ti,
            fp64_queue,
            tree,
            nft,
            np.complex128,
            lambda *_a, p=p_fmm: p,
            12,
            traversal=trav,
            list1_extra_kwargs={"infer_kernel_scaling": True},
            pde_conforming=False,
        )
        w_pde = _MockFMMLibWrangler(
            ti,
            fp64_queue,
            tree,
            nft,
            np.complex128,
            lambda *_a, p=p_fmm: p,
            12,
            traversal=trav,
            list1_extra_kwargs={"infer_kernel_scaling": True},
            pde_conforming=True,
        )
        eng = w_pde._pde_conforming_engine
        assert eng is not None
        eng._ensure_l2p_setup()

        # Verify exact L2P parity on both random and realistic decaying expansions
        rng = np.random.default_rng(1200 + p_fmm)
        loc = w_ref.local_expansion_zeros()
        loc[:] = rng.standard_normal(loc.shape) + 1j * rng.standard_normal(loc.shape)
        pot_ref, _ = w_ref.eval_locals(
            w_ref.traversal.level_start_target_box_nrs,
            w_ref.traversal.target_boxes,
            loc,
        )
        pot_pde, _ = w_pde.eval_locals(
            w_pde.traversal.level_start_target_box_nrs,
            w_pde.traversal.target_boxes,
            loc,
        )
        rel_diff = float(np.linalg.norm(pot_pde - pot_ref) / np.linalg.norm(pot_ref))
        assert rel_diff < 1e-13, f"2D q=12 p={p_fmm} L2P rel_diff={rel_diff:.3e}"

        # No spurious roundoff tail matrix when p_fmm <= deg_H (= 23)
        st = eng._target_states[0]
        for info in st.l2p_by_lev.values():
            assert info["tail_oct_pmat"] is None

        # Simulate Fortran pyfmmlib ULP perturbation (1e-15) in V_loc and verify
        # equilibrated sparsification never drops low-degree modes.
        v_loc = eng._probe_fmmlib_taeval(eng._pts_c_unit, 1.0, 1.0, p_fmm)[0]
        v_loc_noisy = v_loc + 1e-15 * (
            rng.standard_normal(v_loc.shape) + 1j * rng.standard_normal(v_loc.shape)
        )
        d_clean = _sparsify_projected_matrix(
            eng._P_H_base_unit @ v_loc_noisy,
            eng._V_H_base_unit,
            eng._w_c_unit,
        )
        recon_err = float(
            np.max(np.abs(eng._V_H_base_unit @ d_clean - v_loc_noisy))
            / np.max(np.abs(v_loc_noisy))
        )
        assert recon_err < 1e-11, (
            f"2D q=12 p={p_fmm} perturbed D_clean recon_err={recon_err:.3e}"
        )
