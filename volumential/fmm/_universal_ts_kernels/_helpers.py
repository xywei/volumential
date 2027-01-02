# SPDX-License-Identifier: MIT
"""Checked non-polyhedral Loopty math helpers for universal O(p) local layers."""

from __future__ import annotations

from loopty import Arr, Fin, Int, Real, dims, kernel
from loopty.math import exp, sqrt


(_h_p, _h_s2, _h_m, _h_g) = dims("h_p h_s2 h_m h_g")
_SQRT2: float = 1.4142135623730950488


@kernel(non_polyhedral=True)
def sh_ring_accum_knl(
    i0: Int, i1: Int, off: Int, has_dip: Int, cp: Real, cg: Real,
    nx: Real, ny: Real, nz: Real,
    phi: Arr[Fin[_h_m], Real],  # pyright: ignore
    gx: Arr[Fin[_h_g], Real],  # pyright: ignore
    gy: Arr[Fin[_h_g], Real],  # pyright: ignore
    gz: Arr[Fin[_h_g], Real],  # pyright: ignore
    loc: Arr[Fin[_h_s2], Real],  # pyright: ignore
) -> None:
    """Accumulate one spherical-harmonic ring into local coefficients."""
    for idx in range(i0, i1):
        c = cp * phi[idx]
        if has_dip != 0:
            c = c + cg * (nx * gx[idx] + ny * gy[idx] + nz * gz[idx])
        loc[off + idx] = loc[off + idx] + c


@kernel(non_polyhedral=True)
def cheb_panel_basis_knl(
    r_val: Real, n_panels: Int, n_cheb: Int, r_max: Real,
    panel_edges: Arr[Fin[_h_m], Real],  # pyright: ignore
    out: Arr[Fin[_h_p], Real],  # pyright: ignore
    panel_out: Arr[Fin[1], Int],  # pyright: ignore
) -> None:
    """Evaluate Chebyshev ``T_0..T_{n_cheb-1}`` on ``[0, r_max]`` or panel."""
    if n_panels <= 0:
        panel_out[0] = 0
        x = (2.0 * r_val / r_max) - 1.0
    else:
        lo, hi = 0, n_panels - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if r_val > panel_edges[2 * mid + 1]:
                lo = mid + 1
            else:
                hi = mid
        panel_out[0] = lo
        ra, rb = panel_edges[2 * lo], panel_edges[2 * lo + 1]
        x = (2.0 * r_val - (ra + rb)) / (rb - ra)
    out[0] = 1.0
    if n_cheb > 1:
        out[1] = x
    for k in range(2, n_cheb):
        out[k] = 2.0 * x * out[k - 1] - out[k - 2]


@kernel(non_polyhedral=True)
def yukawa_target_ratios_knl(
    z: Real, order: Int,
    r_rat: Arr[Fin[_h_p], Real],  # pyright: ignore
    i0_bar_out: Arr[Fin[1], Real],  # pyright: ignore
) -> None:
    """Compute Yukawa ratios ``r_l = i_l/i_{l-1}`` and ``exp(-z)*i_0(z)``."""
    if z <= 1e-14:
        i0_bar_out[0] = 1.0
        for ell in range(order + 1):
            r_rat[ell] = 0.0
    else:
        if z < 1e-2:
            z2 = z * z
            i0_bar_out[0] = exp(-z) * (
                1.0 + z2 * ((1.0 / 6.0) + z2 * (
                    (1.0 / 120.0) + z2 * ((1.0 / 5040.0) + z2 / 362880.0)
                ))
            )
        else:
            i0_bar_out[0] = (1.0 - exp(-2.0 * z)) / (2.0 * z)
        ell, r_next = max(order + 36, int(1.5 * z) + 36), 0.0
        r_rat[0] = 0.0
        while ell >= 1:
            rl = z / (float(2 * ell + 1) + z * r_next)
            if ell <= order:
                r_rat[ell] = rl
            r_next, ell = rl, ell - 1


@kernel(non_polyhedral=True)
def eval_solid_harmonics_knl(
    x: Real, y: Real, z: Real, order: Int, compute_grad: Int, unit_mode: Int,
    ar_buf: Arr[Fin[_h_s2], Real],  # pyright: ignore
    ai_buf: Arr[Fin[_h_s2], Real],  # pyright: ignore
    phi: Arr[Fin[_h_m], Real],  # pyright: ignore
    gx: Arr[Fin[_h_g], Real],  # pyright: ignore
    gy: Arr[Fin[_h_g], Real],  # pyright: ignore
    gz: Arr[Fin[_h_g], Real],  # pyright: ignore
) -> None:
    """Evaluate real Schmidt solid harmonics (optionally unit-normalized/grad)."""
    r2_in = x * x + y * y + z * z
    if unit_mode != 0 and r2_in <= 1e-30:
        phi[0] = 1.0
        for idx in range(1, (order + 1) * (order + 1)):
            phi[idx] = 0.0
    else:
        inv_r = (1.0 / sqrt(r2_in)) if unit_mode != 0 else 1.0
        ux, uy, uz = x * inv_r, y * inv_r, z * inv_r
        r2, stride = (1.0 if unit_mode != 0 else r2_in), order + 1
        ar_buf[0] = 1.0
        ai_buf[0] = 0.0
        for m in range(1, order + 1):
            c = sqrt(float(2 * m - 1) / float(2 * m))
            pr = ar_buf[(m - 1) * stride + m - 1]
            pi = ai_buf[(m - 1) * stride + m - 1]
            ar_buf[m * stride + m] = c * (ux * pr - uy * pi)
            ai_buf[m * stride + m] = c * (ux * pi + uy * pr)
        for m in range(order):
            c = sqrt(float(2 * m + 1)) * uz
            ar_buf[(m + 1) * stride + m] = c * ar_buf[m * stride + m]
            ai_buf[(m + 1) * stride + m] = c * ai_buf[m * stride + m]
        for m in range(order - 1):
            for ell in range(m + 2, order + 1):
                c1 = float(2 * ell - 1) * uz
                c2 = sqrt(float((ell - 1) * (ell - 1) - m * m)) * r2
                inv_d = 1.0 / sqrt(float(ell * ell - m * m))
                i0, i1, i2 = (
                    ell * stride + m, (ell - 1) * stride + m,
                    (ell - 2) * stride + m,
                )
                ar_buf[i0] = (c1 * ar_buf[i1] - c2 * ar_buf[i2]) * inv_d
                ai_buf[i0] = (c1 * ai_buf[i1] - c2 * ai_buf[i2]) * inv_d
        for ell in range(order + 1):
            base = ell * ell + ell
            phi[base] = ar_buf[ell * stride]
            for m in range(1, ell + 1):
                phi[base + m] = _SQRT2 * ar_buf[ell * stride + m]
                phi[base - m] = _SQRT2 * ai_buf[ell * stride + m]
        if compute_grad != 0:
            for ell in range(order + 1):
                base, row = ell * ell + ell, (ell - 1) * stride
                for m in range(ell + 1):
                    azr, azi, apr, api, amr, ami = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                    if ell - 1 >= m:
                        cz = sqrt(float(ell * ell - m * m))
                        azr, azi = cz * ar_buf[row + m], cz * ai_buf[row + m]
                    if ell - m >= 2:
                        cp = -sqrt(float((ell - m) * (ell - m - 1)))
                        apr, api = cp * ar_buf[row + m + 1], cp * ai_buf[row + m + 1]
                    if m == 0:
                        if ell >= 2:
                            cm = -sqrt(float(ell * (ell - 1)))
                            amr, ami = cm * ar_buf[row + 1], -cm * ai_buf[row + 1]
                    else:
                        cm = sqrt(float((ell + m) * (ell + m - 1)))
                        amr, ami = cm * ar_buf[row + m - 1], cm * ai_buf[row + m - 1]
                    axr, axi = 0.5 * (apr + amr), 0.5 * (api + ami)
                    ayr, ayi = 0.5 * (api - ami), -0.5 * (apr - amr)
                    sc, bp = (1.0 if m == 0 else _SQRT2), base + m
                    gx[bp] = sc * axr
                    gy[bp] = sc * ayr
                    gz[bp] = sc * azr
                    if m > 0:
                        gx[base - m] = sc * axi
                        gy[base - m] = sc * ayi
                        gz[base - m] = sc * azi


@kernel(non_polyhedral=True)
def eval_solid_harmonics_hess_knl(
    x: Real, y: Real, z: Real, order: Int,
    ar_buf: Arr[Fin[_h_s2], Real],  # pyright: ignore
    ai_buf: Arr[Fin[_h_s2], Real],  # pyright: ignore
    phi: Arr[Fin[_h_m], Real],  # pyright: ignore
    gx: Arr[Fin[_h_g], Real],  # pyright: ignore
    gy: Arr[Fin[_h_g], Real],  # pyright: ignore
    gz: Arr[Fin[_h_g], Real],  # pyright: ignore
    hxx: Arr[Fin[_h_m], Real],  # pyright: ignore
    hxy: Arr[Fin[_h_m], Real],  # pyright: ignore
    hxz: Arr[Fin[_h_m], Real],  # pyright: ignore
    hyy: Arr[Fin[_h_m], Real],  # pyright: ignore
    hyz: Arr[Fin[_h_m], Real],  # pyright: ignore
    hzz: Arr[Fin[_h_m], Real],  # pyright: ignore
) -> None:
    """Evaluate solid harmonics, gradient, and 6-component Cartesian Hessian."""
    eval_solid_harmonics_knl(x, y, z, order, 1, 0, ar_buf, ai_buf, phi, gx, gy, gz)
    stride = order + 1
    for ell in range(order + 1):
        base, l1, row = ell * ell + ell, ell - 1, (ell - 2) * stride
        for m in range(ell + 1):
            azzr, azzi, apzr, apzi, amzr, amzi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            if l1 >= m:
                cz = sqrt(float(ell * ell - m * m))
                if l1 - 1 >= m:
                    c0 = cz * sqrt(float(l1 * l1 - m * m))
                    azzr, azzi = c0 * ar_buf[row + m], c0 * ai_buf[row + m]
                if l1 - 1 >= m + 1:
                    c0 = -cz * sqrt(float((l1 - m) * (l1 - m - 1)))
                    apzr, apzi = c0 * ar_buf[row + m + 1], c0 * ai_buf[row + m + 1]
                amm1 = 1 if m == 0 else m - 1
                if l1 - 1 >= amm1:
                    c0 = cz * sqrt(float((l1 + m) * (l1 + m - 1)))
                    sg = -1.0 if m == 0 else 1.0
                    amzr = c0 * sg * ar_buf[row + amm1]
                    amzi = c0 * ai_buf[row + amm1]
            axzr, axzi = 0.5 * (apzr + amzr), 0.5 * (apzi + amzi)
            ayzr, ayzi = 0.5 * (apzi - amzi), -0.5 * (apzr - amzr)
            appr, appi, ammr, ammi, apmr, apmi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            if ell - m >= 2 and l1 - 1 >= m + 2:
                c0 = sqrt(float(
                    (ell - m) * (ell - m - 1) * (l1 - m - 1) * (l1 - m - 2)
                ))
                appr, appi = c0 * ar_buf[row + m + 2], c0 * ai_buf[row + m + 2]
            if ell + m >= 2:
                m1, cm = m - 1, sqrt(float((ell + m) * (ell + m - 1)))
                m_lo = m1 - 1
                am_lo = -m_lo if m_lo < 0 else m_lo
                if l1 - 1 >= am_lo:
                    c0 = cm * sqrt(float((l1 + m1) * (l1 + m1 - 1)))
                    sg = 1.0 if m_lo >= 0 else (-1.0 if (am_lo % 2 == 1) else 1.0)
                    si = 1.0 if m_lo >= 0 else -sg
                    ammr = c0 * sg * ar_buf[row + am_lo]
                    ammi = c0 * si * ai_buf[row + am_lo]
                if l1 - 1 >= m:
                    c0 = -cm * sqrt(float((l1 - m1) * (l1 - m1 - 1)))
                    apmr, apmi = c0 * ar_buf[row + m], c0 * ai_buf[row + m]
            axxr = 0.25 * (appr + 2.0 * apmr + ammr)
            axxi = 0.25 * (appi + 2.0 * apmi + ammi)
            ayyr = -0.25 * (appr - 2.0 * apmr + ammr)
            ayyi = -0.25 * (appi - 2.0 * apmi + ammi)
            axyr, axyi = 0.25 * (appi - ammi), -0.25 * (appr - ammr)
            sc, bp = (1.0 if m == 0 else _SQRT2), base + m
            hxx[bp] = sc * axxr
            hxy[bp] = sc * axyr
            hxz[bp] = sc * axzr
            hyy[bp] = sc * ayyr
            hyz[bp] = sc * ayzr
            hzz[bp] = sc * azzr
            if m > 0:
                bm = base - m
                hxx[bm] = sc * axxi
                hxy[bm] = sc * axyi
                hxz[bm] = sc * axzi
                hyy[bm] = sc * ayyi
                hyz[bm] = sc * ayzi
                hzz[bm] = sc * azzi
