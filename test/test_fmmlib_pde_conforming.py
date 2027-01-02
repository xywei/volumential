# SPDX-License-Identifier: MIT
"""Tests for PDE-conforming leaf acceleration on FMMLib wranglers.

Uses an exact analytical cylindrical/spherical expansion mock of
:class:`~volumential.fmm.fmmlib.FPNDFMMLibTreeIndependentDataForWrangler`
plus optional live ``pyfmmlib`` integration tests.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import sumpy.kernel as sk
from scipy.special import comb, hankel1, jv, spherical_jn, spherical_yn

from volumential.fmm import (
    FMMLibPDEConformingEngine,
    FPNDFMMLibExpansionWrangler,
    FPNDFMMLibTreeIndependentDataForWrangler,
    PDEConformingConfig,
)
from volumential.fmm.driver import drive_volume_fmm
from volumential.fmm.pde_conforming.basis import (
    _build_octant_butterfly_meta,
    _fold_general_to_octant_matrix,
)
from volumential.mesh.meshgen import MeshGen2D, MeshGen3D, build_geometry_info
from volumential.tables.cache import NearFieldInteractionTableManager
from volumential.tables.table import DuffyBuildConfig


try:
    from scipy.special import sph_harm_y as _sph_harm_y
except ImportError:
    from scipy.special import sph_harm as _scipy_sph_harm

    def _sph_harm_y(n: int, m: int, theta: np.ndarray, phi: np.ndarray) -> np.ndarray:
        return _scipy_sph_harm(m, n, phi, theta)

try:
    import pyfmmlib as _pyfmmlib  # noqa: F401
    _HAS_PYFMMLIB = True
except ImportError:
    _HAS_PYFMMLIB = False


def _cart_to_sph(dx: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x, y, z = dx
    r = np.sqrt(x * x + y * y + z * z)
    cos_t = np.where(r > 0, z / np.where(r > 0, r, 1.0), 1.0)
    return r, np.arccos(np.clip(cos_t, -1.0, 1.0)), np.arctan2(y, x)


def _solid_harm_3d(n: int, m: int, dx: np.ndarray, scale: float) -> np.ndarray:
    if n < 0 or abs(m) > n:
        return np.zeros(dx.shape[1], dtype=np.complex128)
    r, th, ph = _cart_to_sph(dx)
    return np.sqrt(4.0 * np.pi / (2 * n + 1)) * ((scale * r) ** n) * _sph_harm_y(
        n, m, th, ph
    )


def _solid_harm_3d_grad(n: int, m: int, dx: np.ndarray, scale: float) -> np.ndarray:
    if n <= 0 or abs(m) > n:
        return np.zeros((3, dx.shape[1]), dtype=np.complex128)
    gz = scale * np.sqrt(max(n * n - m * m, 0)) * _solid_harm_3d(n - 1, m, dx, scale)
    gp = scale * np.sqrt(max((n - m) * (n - m - 1), 0)) * _solid_harm_3d(
        n - 1, m + 1, dx, scale
    )
    gm = -scale * np.sqrt(max((n + m) * (n + m - 1), 0)) * _solid_harm_3d(
        n - 1, m - 1, dx, scale
    )
    return np.vstack([0.5 * (gp + gm), -0.5j * (gp - gm), gz])


def _sphere_quad_nodes(order: int) -> tuple[np.ndarray, np.ndarray]:
    n_th, n_ph = order + 2, 2 * order + 3
    mu, w_mu = np.polynomial.legendre.leggauss(n_th)
    ph = np.linspace(0.0, 2.0 * np.pi, n_ph, endpoint=False)
    th_g, ph_g = np.meshgrid(np.arccos(mu), ph, indexing="ij")
    th_f, ph_f = th_g.ravel(), ph_g.ravel()
    pts = np.vstack([
        np.sin(th_f) * np.cos(ph_f), np.sin(th_f) * np.sin(ph_f), np.cos(th_f),
    ])
    return pts, (w_mu[:, None] * np.full((1, n_ph), 2.0 * np.pi / n_ph)).ravel()


def _imany_wrapper(shape_fn, box_fn):
    """Wrap a single-box expansion builder into pyfmmlib's ``*_imany`` interface."""
    def _imany(
        *, rscale, sources, sources_offsets, sources_starts, nsources,
        nsources_offsets, nsources_starts, centers, centers_offsets, nterms,
        charge, charge_offsets, charge_starts, **kw,
    ):
        _ = nsources_starts, charge_starts
        nboxes = len(centers_offsets)
        expn = np.zeros((*shape_fn(nterms), nboxes), dtype=np.complex128)
        for b in range(nboxes):
            c = centers[:, int(centers_offsets[b])]
            for idx in range(int(sources_starts[b]), int(sources_starts[b + 1])):
                cnt = int(nsources[int(nsources_offsets[idx])])
                if cnt == 0:
                    continue
                off, coff = int(sources_offsets[idx]), int(charge_offsets[idx])
                ier_b, contrib = box_fn(
                    rscale=rscale, source=sources[:, off : off + cnt], center=c,
                    charge=charge[coff : coff + cnt], nterms=nterms, **kw,
                )
                if ier_b:
                    return np.full(nboxes, ier_b, dtype=np.int32), expn
                expn[..., b] += contrib
        return np.zeros(nboxes, dtype=np.int32), expn

    return _imany


def _h3d_hankel(n: int, kr: np.ndarray) -> np.ndarray:
    return spherical_jn(n, kr) + 1j * spherical_yn(n, kr)


class _AnalyticFMMLibTreeIndep(FPNDFMMLibTreeIndependentDataForWrangler):
    """Exact analytical mock of FMMLib routines for 2D/3D Laplace and Helmholtz."""

    def _expn_shape(self, nterms: int) -> tuple[int, ...]:
        if self.dim == 2:
            return (nterms + 1,) if self.eqn_letter == "l" else (2 * nterms + 1,)
        return (nterms + 1, 2 * nterms + 1)

    def _single_form(self, kind: str):
        eqn, dim = self.eqn_letter, self.dim

        if (eqn, dim, kind) == ("l", 2, "mp"):
            def _f(*, rscale, source, center, charge, nterms, **_kw):
                z = (source[0] - center[0]) + 1j * (source[1] - center[1])
                mp = np.zeros(nterms + 1, dtype=np.complex128)
                mp[0], z_sc = np.sum(charge), z / rscale
                zp = z_sc.copy()
                for k in range(1, nterms + 1):
                    mp[k], zp = -(1.0 / k) * np.sum(charge * zp), zp * z_sc
                return 0, mp
            return _f

        if (eqn, dim, kind) == ("l", 2, "ta"):
            def _f(*, rscale, source, center, charge, nterms, **_kw):
                z = (source[0] - center[0]) + 1j * (source[1] - center[1])
                ta = np.zeros(nterms + 1, dtype=np.complex128)
                ta[0], inv_z = np.sum(charge * np.log(-z)), rscale / z
                pz = inv_z.copy()
                for k in range(1, nterms + 1):
                    ta[k], pz = -(1.0 / k) * np.sum(charge * pz), pz * inv_z
                return 0, ta
            return _f

        if (eqn, dim) == ("h", 2):
            bfn = jv if kind == "mp" else hankel1

            def _f(*, zk, rscale, source, center, charge, nterms, **_kw):
                _ = rscale
                dx, dy = source[0] - center[0], source[1] - center[1]
                r, th = np.hypot(dx, dy), np.arctan2(dy, dx)
                out = np.zeros(2 * nterms + 1, dtype=np.complex128)
                for m in range(-nterms, nterms + 1):
                    out[m + nterms] = 0.25j * np.sum(
                        charge * bfn(m, zk * r) * np.exp(-1j * m * th)
                    )
                return 0, out
            return _f

        if (eqn, dim) == ("l", 3):
            def _f(*, rscale, source, center, charge, nterms, **_kw):
                dx = source - center[:, None]
                r, th, ph = _cart_to_sph(dx)
                out = np.zeros((nterms + 1, 2 * nterms + 1), dtype=np.complex128)
                for n in range(nterms + 1):
                    rad = (
                        (rscale * r) ** n if kind == "mp"
                        else 1.0 / ((rscale * r) ** n * r)
                    )
                    fac = np.sqrt(4.0 * np.pi / (2 * n + 1)) * rad
                    for m in range(-n, n + 1):
                        out[n, m + nterms] = np.sum(
                            charge * fac * np.conj(_sph_harm_y(n, m, th, ph))
                        )
                return 0, out
            return _f

        if (eqn, dim) == ("h", 3):
            rfn = spherical_jn if kind == "mp" else _h3d_hankel

            def _f(*, zk, rscale, source, center, charge, nterms, **_kw):
                r, th, ph = _cart_to_sph(source - center[:, None])
                out = np.zeros((nterms + 1, 2 * nterms + 1), dtype=np.complex128)
                for n in range(nterms + 1):
                    rad, fac = rfn(n, zk * r), 4.0 * np.pi * 1j * zk / (rscale**n)
                    for m in range(-n, n + 1):
                        out[n, m + nterms] = fac * np.sum(
                            charge * rad * np.conj(_sph_harm_y(n, m, th, ph))
                        )
                return 0, out
            return _f

        raise NotImplementedError(f"Mock single form ({eqn}, {dim}, {kind})")

    def get_routine(self, name: str, suffix: str = ""):
        full = f"{self.eqn_letter}{name % self.dim}{suffix}"
        if full.endswith(("formmp", "formta")):
            return self._single_form(full[-2:])
        if full.endswith(("formmp_imany", "formta_imany")):
            return _imany_wrapper(self._expn_shape, self._single_form(full[-8:-6]))
        raise NotImplementedError(f"Mock routine {full!r} not implemented")

    def get_expn_eval_routine(self, expn_kind: str):
        eqn, dim, ifgrad = self.eqn_letter, self.dim, self.ifgrad

        if (eqn, dim, expn_kind) == ("l", 2, "ta"):
            def _ev(*, rscale, center, expn, ztarg, **_kw):
                z_sc = ((ztarg[0] - center[0]) + 1j * (ztarg[1] - center[1])) / rscale
                pot = np.zeros(ztarg.shape[1], dtype=np.complex128)
                dp = np.zeros_like(pot)
                zp, zp_prev = np.ones_like(z_sc), np.zeros_like(z_sc)
                for k, c in enumerate(expn):
                    pot += c * zp
                    if k >= 1:
                        dp += c * (k / rscale) * zp_prev
                    zp_prev, zp = zp, zp * z_sc
                return pot, (np.vstack([dp, 1j * dp]) if ifgrad else 0)
            return _ev

        if (eqn, dim, expn_kind) == ("l", 2, "mp"):
            def _ev(*, rscale, center, expn, ztarg, **_kw):
                z = (ztarg[0] - center[0]) + 1j * (ztarg[1] - center[1])
                inv_z = rscale / z
                pot, dp, pz = expn[0] * np.log(z), expn[0] / z, inv_z.copy()
                for k in range(1, len(expn)):
                    pot += expn[k] * pz
                    dp -= expn[k] * (k / rscale) * pz * inv_z
                    pz = pz * inv_z
                return pot, (np.vstack([dp, 1j * dp]) if ifgrad else 0)
            return _ev

        if (eqn, dim) == ("h", 2):
            bfn = jv if expn_kind == "ta" else hankel1

            def _ev(*, zk, rscale, center, expn, ztarg, **_kw):
                _ = rscale
                dx, dy = ztarg[0] - center[0], ztarg[1] - center[1]
                r, th, p = np.hypot(dx, dy), np.arctan2(dy, dx), (len(expn) - 1) // 2
                pot = np.zeros(ztarg.shape[1], dtype=np.complex128)
                gx, gy = np.zeros_like(pot), np.zeros_like(pot)
                for m in range(-p, p + 1):
                    c = expn[m + p]
                    if c == 0:
                        continue
                    pot += c * bfn(m, zk * r) * np.exp(1j * m * th)
                    if ifgrad:
                        bm = bfn(m - 1, zk * r) * np.exp(1j * (m - 1) * th)
                        bp = bfn(m + 1, zk * r) * np.exp(1j * (m + 1) * th)
                        gx += c * (0.5 * zk) * (bm - bp)
                        gy += c * (0.5j * zk) * (bm + bp)
                return pot, (np.vstack([gx, gy]) if ifgrad else 0)
            return _ev

        if (eqn, dim) == ("l", 3):
            def _ev(*, rscale, center, expn, ztarg, **_kw):
                dx, p = ztarg - center[:, None], expn.shape[0] - 1
                r, th, ph = _cart_to_sph(dx)
                pot = np.zeros(ztarg.shape[1], dtype=np.complex128)
                grad = np.zeros((3, ztarg.shape[1]), dtype=np.complex128)
                for n in range(p + 1):
                    for m in range(-n, n + 1):
                        c = expn[n, m + p]
                        if c == 0:
                            continue
                        if expn_kind == "ta":
                            pot += c * _solid_harm_3d(n, m, dx, rscale)
                            if ifgrad:
                                grad += c * _solid_harm_3d_grad(n, m, dx, rscale)
                        else:
                            pot += c * np.sqrt(4.0 * np.pi / (2 * n + 1)) / (
                                (rscale * r) ** n * r
                            ) * _sph_harm_y(n, m, th, ph)
                return pot, (grad if ifgrad and expn_kind == "ta" else 0)
            return _ev

        if (eqn, dim) == ("h", 3):
            rfn = spherical_jn if expn_kind == "ta" else _h3d_hankel

            def _ev(*, zk, rscale, center, expn, ztarg, **_kw):
                dx, p = ztarg - center[:, None], expn.shape[0] - 1
                r, th, ph = _cart_to_sph(dx)
                pot = np.zeros(ztarg.shape[1], dtype=np.complex128)
                grad = np.zeros((3, ztarg.shape[1]), dtype=np.complex128)
                for n in range(p + 1):
                    rad, fac = rfn(n, zk * r), rscale**n
                    for m in range(-n, n + 1):
                        c = expn[n, m + p]
                        if c == 0:
                            continue
                        pot += c * fac * rad * _sph_harm_y(n, m, th, ph)
                        if ifgrad and expn_kind == "ta":
                            h = 1e-6
                            for ax in range(3):
                                sh = np.zeros((3, 1))
                                sh[ax, 0] = h
                                def _v(d, _n=n, _m=m):
                                    rr, tt, pp = _cart_to_sph(d)
                                    return spherical_jn(_n, zk * rr) * _sph_harm_y(
                                        _n, _m, tt, pp
                                    )
                                grad[ax] += c * fac * (
                                    -_v(dx + 2 * sh) + 8 * _v(dx + sh)
                                    - 8 * _v(dx - sh) + _v(dx - 2 * sh)
                                ) / (12.0 * h)
                return pot, (grad if ifgrad and expn_kind == "ta" else 0)
            return _ev

        raise NotImplementedError(f"Mock eval ({eqn}, {dim}, {expn_kind})")

    def get_translation_routine(self, wrangler, name: str, vec_suffix: str = "_vec"):
        _ = wrangler, vec_suffix
        eqn, dim = self.eqn_letter, self.dim
        full = f"{eqn}{name % dim}"

        if full == "l2dmpmp":
            def _t(*, rscale1, center1, expn1, rscale2, center2, nterms2, **_kw):
                z0 = (center1[0] - center2[0]) + 1j * (center1[1] - center2[1])
                p1, out = len(expn1) - 1, np.zeros((nterms2 + 1, 1), np.complex128)
                out[0, 0] = expn1[0]
                for ell in range(1, nterms2 + 1):
                    acc = -expn1[0] * ((z0 / rscale2) ** ell) / ell
                    for k in range(1, min(ell, p1) + 1):
                        acc += (
                            expn1[k] * comb(ell - 1, k - 1)
                            * ((rscale1 / rscale2) ** k)
                            * ((z0 / rscale2) ** (ell - k))
                        )
                    out[ell, 0] = acc
                return out
            return _t

        if full == "l2dmploc":
            def _t(
                *, rscale1, rscale1_offsets, rscale1_starts, center1,
                center1_offsets, center1_starts, expn1, expn1_offsets,
                expn1_starts, rscale2, center2, expn2, nterms2, **_kw,
            ):
                _ = center1_starts
                out, p1 = expn2.copy(), expn1.shape[0] - 1
                for b in range(center2.shape[1]):
                    c2, rs2, rs0 = center2[:, b], rscale2[b], int(rscale1_starts[b])
                    for il, idx in enumerate(
                        range(int(expn1_starts[b]), int(expn1_starts[b + 1]))
                    ):
                        c1 = center1[:, int(center1_offsets[idx])]
                        rs1 = rscale1[int(rscale1_offsets[rs0 + il])]
                        e1 = expn1[:, int(expn1_offsets[idx])]
                        z0 = (c1[0] - c2[0]) + 1j * (c1[1] - c2[1])
                        out[0, b] += e1[0] * np.log(-z0) + sum(
                            e1[k] * ((-rs1 / z0) ** k) for k in range(1, p1 + 1)
                        )
                        for ell in range(1, nterms2 + 1):
                            out[ell, b] += -e1[0] * ((rs2 / z0) ** ell) / ell + sum(
                                e1[k] * comb(ell + k - 1, k - 1) * ((-1) ** k)
                                * ((rs1 / z0) ** k) * ((rs2 / z0) ** ell)
                                for k in range(1, p1 + 1)
                            )
                return out
            return _t

        if full == "l2dlocloc":
            def _t(*, rscale1, center1, expn1, rscale2, center2, nterms2, **_kw):
                z0 = (center2[0] - center1[0]) + 1j * (center2[1] - center1[1])
                p1, out = len(expn1) - 1, np.zeros((nterms2 + 1, 1), np.complex128)
                for ell in range(nterms2 + 1):
                    out[ell, 0] = sum(
                        expn1[k] * comb(k, ell) * ((z0 / rscale1) ** (k - ell))
                        * ((rscale2 / rscale1) ** ell)
                        for k in range(ell, p1 + 1)
                    )
                return out
            return _t

        if full in ("h2dmpmp", "h2dlocloc"):
            is_mp = full == "h2dmpmp"

            def _t(*, zk, rscale1, center1, expn1, rscale2, center2, nterms2, **_kw):
                _ = rscale1, rscale2
                d = (center1 - center2) if is_mp else (center2 - center1)
                r, th, p1 = np.hypot(d[0], d[1]), np.arctan2(d[1], d[0]), (len(expn1) - 1) // 2
                out = np.zeros((2 * nterms2 + 1, 1), np.complex128)
                for m in range(-nterms2, nterms2 + 1):
                    out[m + nterms2, 0] = sum(
                        expn1[ell + p1]
                        * jv((m - ell) if is_mp else (ell - m), zk * r)
                        * np.exp((-1j * (m - ell) if is_mp else 1j * (ell - m)) * th)
                        for ell in range(-p1, p1 + 1)
                    )
                return out
            return _t

        if full == "h2dmploc":
            def _t(
                *, zk, rscale1, rscale1_offsets, rscale1_starts, center1,
                center1_offsets, center1_starts, expn1, expn1_offsets,
                expn1_starts, rscale2, center2, expn2, nterms2, **_kw,
            ):
                _ = rscale1, rscale1_offsets, rscale1_starts, center1_starts, rscale2
                out, p1 = expn2.copy(), (expn1.shape[0] - 1) // 2
                for b in range(center2.shape[1]):
                    c2 = center2[:, b]
                    for idx in range(int(expn1_starts[b]), int(expn1_starts[b + 1])):
                        c1 = center1[:, int(center1_offsets[idx])]
                        e1 = expn1[:, int(expn1_offsets[idx])]
                        r, th = np.hypot(c1[0] - c2[0], c1[1] - c2[1]), np.arctan2(
                            c1[1] - c2[1], c1[0] - c2[0]
                        )
                        for m in range(-nterms2, nterms2 + 1):
                            out[m + nterms2, b] += sum(
                                e1[ell + p1] * hankel1(ell - m, zk * r)
                                * np.exp(1j * (ell - m) * (th + np.pi))
                                for ell in range(-p1, p1 + 1)
                            )
                return out
            return _t

        if dim == 3 and full.endswith(("mpmp", "mploc", "locloc")):
            mpeval, taeval = (
                self.get_expn_eval_routine("mp"), self.get_expn_eval_routine("ta")
            )

            def _project_3d(vals, r_s, rscale2, nterms2, target_kind, zk=None):
                pts, w_s = _sphere_quad_nodes(nterms2)
                _, th, ph = _cart_to_sph(pts)
                out = np.zeros((nterms2 + 1, 2 * nterms2 + 1), np.complex128)
                for n in range(nterms2 + 1):
                    if eqn == "l":
                        rad = (
                            (rscale2 * r_s) ** n if target_kind == "ta"
                            else 1.0 / (((rscale2 * r_s) ** n) * r_s)
                        )
                        denom = np.sqrt(4.0 * np.pi / (2 * n + 1)) * rad
                    else:
                        rfn = spherical_jn if target_kind == "ta" else _h3d_hankel
                        denom = (rscale2**n) * rfn(n, zk * r_s)
                    for m in range(-n, n + 1):
                        out[n, m + nterms2] = (
                            np.sum(w_s * vals * np.conj(_sph_harm_y(n, m, th, ph))) / denom
                        )
                return out

            if full.endswith(("mpmp", "locloc")):
                is_mp = full.endswith("mpmp")
                ev, tk = (mpeval, "mp") if is_mp else (taeval, "ta")
                rfac, rmin = (3.0, 0.25) if is_mp else (0.5, 0.125)

                def _t(*, rscale1, center1, expn1, rscale2, center2, nterms2, zk=None, **_kw):
                    pts, _ = _sphere_quad_nodes(nterms2)
                    r_s = rfac * max(float(np.linalg.norm(center1 - center2)), rmin)
                    kw = {"zk": zk} if zk is not None else {}
                    vals, _ = ev(
                        rscale=rscale1, center=center1, expn=expn1,
                        ztarg=center2[:, None] + r_s * pts, **kw,
                    )
                    return _project_3d(vals, r_s, rscale2, nterms2, tk, zk)[..., None]
                return _t

            def _mploc3d(
                *, rscale1, rscale1_offsets, rscale1_starts, center1,
                center1_offsets, center1_starts, expn1, expn1_offsets,
                expn1_starts, rscale2, center2, expn2, nterms2, zk=None, **_kw,
            ):
                _ = center1_starts
                out, (pts, _) = expn2.copy(), _sphere_quad_nodes(nterms2)
                kw = {"zk": zk} if zk is not None else {}
                for b in range(center2.shape[1]):
                    s0, s1 = int(expn1_starts[b]), int(expn1_starts[b + 1])
                    if s0 == s1:
                        continue
                    c2, rs2, rs0 = center2[:, b], rscale2[b], int(rscale1_starts[b])
                    r_s = 0.25 * min(
                        float(np.linalg.norm(center1[:, int(center1_offsets[i])] - c2))
                        for i in range(s0, s1)
                    )
                    ztarg = c2[:, None] + r_s * pts
                    vals = np.zeros(ztarg.shape[1], dtype=np.complex128)
                    for il, idx in enumerate(range(s0, s1)):
                        vals += mpeval(
                            rscale=rscale1[int(rscale1_offsets[rs0 + il])],
                            center=center1[:, int(center1_offsets[idx])],
                            expn=expn1[:, :, int(expn1_offsets[idx])],
                            ztarg=ztarg, **kw,
                        )[0]
                    out[:, :, b] += _project_3d(vals, r_s, rs2, nterms2, "ta", zk)
                return out
            return _mploc3d

        raise NotImplementedError(f"Mock translation {full!r} not implemented")


class _MockFMMLibWrangler(FPNDFMMLibExpansionWrangler):
    """Subclass disabling direct pyfmmlib imports so analytical mock routines run."""

    def _get_batched_formmp_routine(self):
        return None

    def projection_quad_extra_kwargs(self, level=None, order=None):
        return {}

    def m2l_rotation_matrices(self):
        return (None, None, -1)


def _exact_gaussian(dim: int, pts: np.ndarray, alpha: float = 20.0, k: float = 0.0):
    r2 = np.sum(pts * pts, axis=0)
    u = np.exp(-alpha * r2)
    f = (2.0 * dim * alpha - 4.0 * (alpha**2) * r2 - k * k) * u
    return f, u, -2.0 * alpha * pts * u[None, :]


def _build_problem(
    queue, tmp_path, *, dim: int, q: int, level: int,
    kernel_kind: str = "laplace", helmholtz_k: float = 1.5,
    adaptive: bool = False, with_grad: bool = False,
):
    mesh = (MeshGen2D if dim == 2 else MeshGen3D)(q, level, a=-1.0, b=1.0, queue=queue)
    if adaptive:
        mesh.update_mesh(-np.linalg.norm(mesh.get_cell_centers(), axis=1), 0.25, 0.0)
    q_pts, q_w, tree, trav = build_geometry_info(
        queue.context, queue, dim, q, mesh, a=-1.0, b=1.0
    )
    pts_np = np.stack([q_pts[d].get(queue) for d in range(dim)], axis=0)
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
        int(lv) for lv, cnt in zip(
            tree.box_levels.get(queue), tree.box_target_counts_nonchild.get(queue),
            strict=False,
        ) if int(cnt) > 0
    })
    tables_by_knl = {}
    for knl in target_kernels:
        if kernel_kind == "laplace":
            kw = {"sumpy_knl": knl} if isinstance(knl, sk.AxisTargetDerivative) else {}
            lbl = repr(knl) if kw else "Laplace"
            tbl, _ = tm.get_table(dim, lbl, q, queue=queue, build_config=cfg, **kw)
            tables_by_knl[repr(knl)] = [tbl]
        else:
            lbl = "Helmholtz-Dx" if isinstance(knl, sk.AxisTargetDerivative) else "Helmholtz"
            tables_by_knl[repr(knl)] = [
                tm.get_table(
                    dim, lbl, q, sumpy_knl=knl, source_box_level=lv, k=helmholtz_k,
                    queue=queue, build_config=cfg,
                )[0]
                for lv in range(leaf_levs[0], leaf_levs[-1] + 1)
            ]
    nft = (
        tables_by_knl[repr(target_kernels[0])] if len(target_kernels) == 1
        else tables_by_knl
    )
    return pts_np, q_w.get(queue), tree, trav, target_kernels, nft


def _mk_wrangler(
    cls, ti, queue, tree, trav, nft, q, p_fmm, *, kernel_kind="laplace",
    hk=0.0, list1_extra_kwargs=None, pde_conforming="auto",
):
    kkw = {"k": hk} if kernel_kind == "helmholtz" else {}
    l1 = (
        list1_extra_kwargs if list1_extra_kwargs is not None
        else ({"infer_kernel_scaling": True} if kernel_kind == "laplace" else {})
    )
    return cls(
        ti, queue, tree, nft, np.complex128, lambda *_a, _p=p_fmm: _p, q,
        kernel_extra_kwargs=kkw, list1_extra_kwargs=l1,
        traversal=trav, pde_conforming=pde_conforming,
    )


def _as_list(arr, n_knls: int) -> list[np.ndarray]:
    return [arr] if n_knls == 1 else list(arr)


def _check_p2m_l2p_parity(w_ref, w_exact, f_np, w_np, n_knls, tol, seed):
    htrav = w_ref.traversal
    sw_tree = w_ref.reorder_sources((f_np * w_np).astype(np.complex128))
    mp_ref, _ = w_ref.form_multipoles(
        htrav.level_start_source_box_nrs, htrav.source_boxes, [sw_tree]
    )
    mp_ex, _ = w_exact.form_multipoles(
        htrav.level_start_source_box_nrs, htrav.source_boxes, [sw_tree]
    )
    assert np.linalg.norm(mp_ex - mp_ref) / max(np.linalg.norm(mp_ref), 1e-30) < tol

    rng = np.random.default_rng(seed)
    loc = w_ref.local_expansion_zeros()
    loc[:] = rng.standard_normal(loc.shape) + 1j * rng.standard_normal(loc.shape)
    l2p_ref, _ = w_ref.eval_locals(
        htrav.level_start_target_box_nrs, htrav.target_boxes, loc
    )
    l2p_ex, _ = w_exact.eval_locals(
        htrav.level_start_target_box_nrs, htrav.target_boxes, loc
    )
    for r_arr, p_arr in zip(_as_list(l2p_ref, n_knls), _as_list(l2p_ex, n_knls), strict=True):
        assert np.linalg.norm(p_arr - r_arr) / max(np.linalg.norm(r_arr), 1e-30) < tol


@pytest.mark.parametrize(("dim", "q"), [(2, 3), (2, 4), (2, 6), (3, 3), (3, 4)])
def test_general_octant_folding_exact_complex(fp64_queue, dim: int, q: int):
    rng = np.random.default_rng(100 + dim * 10 + q)
    mat = rng.standard_normal((q**dim, 9)) + 1j * rng.standard_normal((q**dim, 9))
    oct_meta = _build_octant_butterfly_meta(fp64_queue, dim, q, np.dtype(np.complex128))
    m_oct = _fold_general_to_octant_matrix(mat, oct_meta, verify_tol=1e-13)
    assert m_oct.shape == (oct_meta.n_par * oct_meta.n_oct, 9)


def test_fmmlib_pde_conforming_activation_and_fallbacks(fp64_queue, tmp_path):
    pts_np, _, tree, trav, target_kernels, nft = _build_problem(
        fp64_queue, tmp_path, dim=2, q=4, level=3, kernel_kind="laplace"
    )
    ti = _AnalyticFMMLibTreeIndep(fp64_queue.context, None, None, target_kernels)
    w_auto = _mk_wrangler(_MockFMMLibWrangler, ti, fp64_queue, tree, trav, nft, 4, 8)
    assert isinstance(w_auto._pde_conforming_engine, FMMLibPDEConformingEngine)
    assert w_auto._pde_conforming_active()

    w_off = _mk_wrangler(
        _MockFMMLibWrangler, ti, fp64_queue, tree, trav, nft, 4, 8, pde_conforming=False
    )
    assert w_off._pde_conforming_engine is None and not w_off._pde_conforming_active()

    w_loopy = _mk_wrangler(
        _MockFMMLibWrangler, ti, fp64_queue, tree, trav, nft, 4, 8,
        list1_extra_kwargs={"infer_kernel_scaling": True, "list1_backend": "loopy"},
    )
    assert w_loopy._pde_conforming_engine is None

    fake_tbl = SimpleNamespace(source_box_extent=2.0, quad_order=4, is_built=True)
    w_fake = _mk_wrangler(
        _MockFMMLibWrangler, ti, fp64_queue, tree, trav, [fake_tbl], 4, 8,
        list1_extra_kwargs={},
    )
    assert w_fake._pde_conforming_engine is None

    # Verify _AnalyticFMMLibTreeIndep *formmp_imany vs serial single-box P2M
    formmp_imany, formmp_serial = (
        ti.get_routine("%ddformmp", suffix="_imany"), ti.get_routine("%ddformmp")
    )
    htrav = w_off.traversal
    sw_tree = w_off.reorder_sources(np.ones(pts_np.shape[1], dtype=np.complex128))
    mp_single = w_off.multipole_expansion_zeros()
    all_src, all_ctr = (
        w_off._get_single_sources_array(), w_off._get_single_box_centers_array()
    )
    for lev in range(w_off.tree.nlevels):
        s0, s1 = map(int, htrav.level_start_source_box_nrs[lev : lev + 2])
        if s0 == s1:
            continue
        lev_st, mp_v = w_off.multipole_expansions_view(mp_single, lev)
        for bid in np.asarray(htrav.source_boxes[s0:s1]):
            cnt = int(w_off.tree.box_source_counts_nonchild[bid])
            if cnt == 0:
                continue
            b0 = int(w_off.tree.box_source_starts[bid])
            ier, mp_box = formmp_serial(
                rscale=w_off.level_to_rscale(lev),
                source=np.asfortranarray(all_src[:, b0 : b0 + cnt]),
                center=all_ctr[:, bid],
                charge=np.ascontiguousarray(sw_tree[b0 : b0 + cnt], np.complex128),
                nterms=w_off.level_orders[lev], **w_off.kernel_kwargs,
            )
            assert int(ier) == 0
            mp_v[int(bid) - int(lev_st)] = np.asarray(mp_box).T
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
    w_custom = _mk_wrangler(
        _MockFMMLibWrangler, ti, fp64_queue, tree, trav, nft, 4, 8,
        list1_extra_kwargs={
            "infer_kernel_scaling": False,
            "kernel_scaling_code": "1.0", "kernel_displacement_code": "0.0",
        },
        pde_conforming=True,
    )
    ok, reason = FMMLibPDEConformingEngine.check_compatibility(w_custom)
    assert not ok and "extent" in reason.lower()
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
    w_ref = _mk_wrangler(
        _MockFMMLibWrangler, ti_ref, fp64_queue, tree, trav, nft, 4, 8,
        pde_conforming=False,
    )
    w_lazy = _mk_wrangler(
        _MockFMMLibWrangler, ti_lazy, fp64_queue, tree, trav, nft, 4, 8,
        pde_conforming=True,
    )
    assert w_lazy._pde_conforming_engine is not None and probe_calls == []

    modal_direct_calls = 0
    orig_eval_direct = w_lazy._pde_conforming_engine.eval_direct

    def _spy(*args, **kwargs):
        nonlocal modal_direct_calls
        modal_direct_calls += 1
        return orig_eval_direct(*args, **kwargs)

    w_lazy._pde_conforming_engine.eval_direct = _spy
    htrav = w_lazy.traversal
    f_tree = w_lazy.reorder_sources(f_np.astype(np.complex128))
    l1_args = (
        htrav.target_boxes, htrav.neighbor_source_boxes_starts,
        htrav.neighbor_source_boxes_lists, f_tree,
    )
    l1_lazy, _ = w_lazy.eval_direct(*l1_args)
    l1_ref, _ = w_ref.eval_direct(*l1_args)
    assert modal_direct_calls == 1 and probe_calls == []
    assert np.linalg.norm(l1_lazy - l1_ref) / np.linalg.norm(l1_ref) < 5e-3

    res_l1 = drive_volume_fmm(trav, w_lazy, f_np * w_np, f_np, list1_only=True)
    assert modal_direct_calls == 2 and probe_calls == [] and res_l1.shape == f_np.shape

    w_nc_ref = _mk_wrangler(
        _MockFMMLibWrangler, ti_ref, fp64_queue, tree, trav, nft, 4, 8,
        pde_conforming=False,
    )
    w_nc_pde = _mk_wrangler(
        _MockFMMLibWrangler, ti_ref, fp64_queue, tree, trav, nft, 4, 8,
        pde_conforming=True,
    )
    u_nc_ref = drive_volume_fmm(trav, w_nc_ref, 2.0 * f_np * w_np, f_np)
    u_nc_pde = drive_volume_fmm(trav, w_nc_pde, 2.0 * f_np * w_np, f_np)
    assert np.linalg.norm(u_nc_pde - u_nc_ref) / np.linalg.norm(u_nc_ref) < 5e-3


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
    fp64_queue, tmp_path, dim: int, kernel_kind: str, q: int, level: int,
    p_fmm: int, adaptive: bool, with_grad: bool,
):
    """Verify P2M, List 1, L2P stage parity (<1e-13) and full FMM vs exact Gaussian."""
    hk = 1.5 if kernel_kind == "helmholtz" else 0.0
    pts_np, w_np, tree, trav, target_kernels, nft = _build_problem(
        fp64_queue, tmp_path, dim=dim, q=q, level=level,
        kernel_kind=kernel_kind, helmholtz_k=hk, adaptive=adaptive, with_grad=with_grad,
    )
    f_np, u_ex, grad_ex = _exact_gaussian(
        dim, pts_np, alpha=(12.0 if dim == 2 else 8.0), k=hk
    )
    ti = _AnalyticFMMLibTreeIndep(fp64_queue.context, None, None, target_kernels)
    kw = {"kernel_kind": kernel_kind, "hk": hk}
    w_ref = _mk_wrangler(
        _MockFMMLibWrangler, ti, fp64_queue, tree, trav, nft, q, p_fmm,
        pde_conforming=False, **kw,
    )
    w_exact = _mk_wrangler(
        _MockFMMLibWrangler, ti, fp64_queue, tree, trav, nft, q, p_fmm,
        pde_conforming=PDEConformingConfig(strip_muted=False, truncate_l2p=False), **kw,
    )
    w_pde = _mk_wrangler(
        _MockFMMLibWrangler, ti, fp64_queue, tree, trav, nft, q, p_fmm,
        pde_conforming=PDEConformingConfig(), **kw,
    )
    assert w_exact._pde_conforming_engine is not None
    assert w_pde._pde_conforming_engine is not None

    n_knls = len(target_kernels)
    _check_p2m_l2p_parity(w_ref, w_exact, f_np, w_np, n_knls, 1e-13, seed=77)

    htrav = w_ref.traversal
    f_tree = w_ref.reorder_sources(f_np.astype(np.complex128))
    l1_args = (
        htrav.target_boxes, htrav.neighbor_source_boxes_starts,
        htrav.neighbor_source_boxes_lists, f_tree,
    )
    l1_ref, _ = w_ref.eval_direct(*l1_args)
    l1_pde, _ = w_pde.eval_direct(*l1_args)
    l1_tol = 1e-2 if dim == 3 else 1e-3
    for k_i, (r_arr, p_arr) in enumerate(
        zip(_as_list(l1_ref, n_knls), _as_list(l1_pde, n_knls), strict=True)
    ):
        tol_k = (3e-2 if k_i > 0 else l1_tol) if dim == 3 else l1_tol
        assert np.linalg.norm(p_arr - r_arr) / max(np.linalg.norm(r_arr), 1e-30) < tol_k

    eng = w_pde._pde_conforming_engine
    counts = {"form_multipoles": 0, "eval_direct": 0, "eval_locals": 0}
    for meth in list(counts):
        orig = getattr(eng, meth)
        def _wrap(*a, _m=meth, _o=orig, **k):
            counts[_m] += 1
            return _o(*a, **k)
        setattr(eng, meth, _wrap)

    res_ref = _as_list(drive_volume_fmm(trav, w_ref, f_np * w_np, f_np), n_knls)
    res_pde = _as_list(drive_volume_fmm(trav, w_pde, f_np * w_np, f_np), n_knls)
    assert all(c >= 1 for c in counts.values())

    u_pde_0 = res_pde[0].real if kernel_kind == "helmholtz" else res_pde[0]
    assert np.linalg.norm(res_pde[0] - res_ref[0]) / np.linalg.norm(res_ref[0]) < l1_tol
    assert np.linalg.norm(u_pde_0 - u_ex) / np.linalg.norm(u_ex) < (
        2e-2 if dim == 3 else 5e-4
    )
    if with_grad:
        g_pde, g_ref = res_pde[1].real, res_ref[1].real
        assert np.linalg.norm(g_pde - g_ref) / np.linalg.norm(g_ref) < (
            3e-2 if dim == 3 else 2e-3
        )
        assert np.linalg.norm(g_pde - grad_ex[0]) / np.linalg.norm(grad_ex[0]) < (
            4e-2 if dim == 3 else 5e-3
        )


@pytest.mark.skipif(not _HAS_PYFMMLIB, reason="pyfmmlib not installed")
@pytest.mark.parametrize(
    ("dim", "kernel_kind"), [(2, "laplace"), (2, "helmholtz"), (3, "laplace")]
)
def test_live_pyfmmlib_pde_conforming_integration(
    fp64_queue, tmp_path, dim, kernel_kind
):
    """Live integration test against real pyfmmlib when installed."""
    hk = 1.5 if kernel_kind == "helmholtz" else 0.0
    q, level, p_fmm = (5, 4, 10) if dim == 2 else (4, 3, 8)
    pts_np, w_np, tree, trav, target_kernels, nft = _build_problem(
        fp64_queue, tmp_path, dim=dim, q=q, level=level,
        kernel_kind=kernel_kind, helmholtz_k=hk,
    )
    f_np, u_ex, _ = _exact_gaussian(dim, pts_np, alpha=10.0, k=hk)
    ti = FPNDFMMLibTreeIndependentDataForWrangler(
        fp64_queue.context, None, None, target_kernels
    )
    kw = {"kernel_kind": kernel_kind, "hk": hk}
    w_ref = _mk_wrangler(
        FPNDFMMLibExpansionWrangler, ti, fp64_queue, tree, trav, nft, q, p_fmm,
        pde_conforming=False, **kw,
    )
    w_exact = _mk_wrangler(
        FPNDFMMLibExpansionWrangler, ti, fp64_queue, tree, trav, nft, q, p_fmm,
        pde_conforming=PDEConformingConfig(strip_muted=False, truncate_l2p=False), **kw,
    )
    w_pde = _mk_wrangler(
        FPNDFMMLibExpansionWrangler, ti, fp64_queue, tree, trav, nft, q, p_fmm,
        pde_conforming="auto", **kw,
    )
    assert w_exact._pde_conforming_engine is not None
    assert w_pde._pde_conforming_engine is not None

    _check_p2m_l2p_parity(w_ref, w_exact, f_np, w_np, 1, 1e-12, seed=123)

    u_ref = drive_volume_fmm(trav, w_ref, f_np * w_np, f_np)
    u_pde = drive_volume_fmm(trav, w_pde, f_np * w_np, f_np)
    tol = 5e-3 if dim == 2 else 3e-2
    assert np.linalg.norm(u_pde - u_ref) / np.linalg.norm(u_ref) < tol
    err_ref = np.linalg.norm(u_ref.real - u_ex) / np.linalg.norm(u_ex)
    rel_ex = np.linalg.norm(u_pde.real - u_ex) / np.linalg.norm(u_ex)
    assert rel_ex < (5e-3 if dim == 2 else 5e-2)
    assert rel_ex <= max(5.0 * err_ref, tol)


def test_fmmlib_pde_conforming_2d_high_order_q12_l2p_exact(fp64_queue, tmp_path):
    """Equilibrated D_k sparsification preserves machine-precision L2P at 2D q=12."""
    from volumential.fmm.pde_conforming.basis import _sparsify_projected_matrix

    _, _, tree, trav, target_kernels, nft = _build_problem(
        fp64_queue, tmp_path, dim=2, q=12, level=3, kernel_kind="laplace"
    )
    ti = _AnalyticFMMLibTreeIndep(fp64_queue.context, None, None, target_kernels)
    for p_fmm in (12, 18):
        w_ref = _mk_wrangler(
            _MockFMMLibWrangler, ti, fp64_queue, tree, trav, nft, 12, p_fmm,
            pde_conforming=False,
        )
        w_pde = _mk_wrangler(
            _MockFMMLibWrangler, ti, fp64_queue, tree, trav, nft, 12, p_fmm,
            pde_conforming=True,
        )
        eng = w_pde._pde_conforming_engine
        assert eng is not None
        eng._ensure_l2p_setup()

        rng = np.random.default_rng(1200 + p_fmm)
        loc = w_ref.local_expansion_zeros()
        loc[:] = rng.standard_normal(loc.shape) + 1j * rng.standard_normal(loc.shape)
        pot_ref, _ = w_ref.eval_locals(
            w_ref.traversal.level_start_target_box_nrs, w_ref.traversal.target_boxes, loc
        )
        pot_pde, _ = w_pde.eval_locals(
            w_pde.traversal.level_start_target_box_nrs, w_pde.traversal.target_boxes, loc
        )
        assert float(np.linalg.norm(pot_pde - pot_ref) / np.linalg.norm(pot_ref)) < 1e-13
        for info in eng._target_states[0].l2p_by_lev.values():
            assert info["tail_oct_pmat"] is None

        v_loc = eng._probe_fmmlib_taeval(eng._pts_c_unit, 1.0, 1.0, p_fmm)[0]
        v_noisy = v_loc + 1e-15 * (
            rng.standard_normal(v_loc.shape) + 1j * rng.standard_normal(v_loc.shape)
        )
        d_clean = _sparsify_projected_matrix(
            eng._P_H_base_unit @ v_noisy, eng._V_H_base_unit, eng._w_c_unit
        )
        recon_err = float(
            np.max(np.abs(eng._V_H_base_unit @ d_clean - v_noisy))
            / np.max(np.abs(v_noisy))
        )
        assert recon_err < 1e-11
