# SPDX-License-Identifier: MIT
"""Checked non-polyhedral Loopty math helpers for universal O(p) local layers."""

from __future__ import annotations

from loopty import Arr, Fin, Int, Real, dims, kernel
from loopty.math import exp, sqrt


(_h_p, _h_s2, _h_m, _h_g) = dims("h_p h_s2 h_m h_g")
_SQRT2: float = 1.4142135623730950488


@kernel(non_polyhedral=True)
def cheb_basis_knl(
    x: Real,
    n: Int,
    out: Arr[Fin[_h_p], Real],  # pyright: ignore
) -> None:
    """Evaluate Chebyshev polynomials ``T_0(x) .. T_{n-1}(x)`` into ``out``."""
    out[0] = 1.0
    if n > 1:
        out[1] = x
    for k in range(2, n):
        out[k] = 2.0 * x * out[k - 1] - out[k - 2]


@kernel(non_polyhedral=True)
def cheb_panel_basis_knl(
    rr: Real,
    n_panels: Int,
    n_rr: Int,
    panel_edges: Arr[Fin[_h_m], Real],  # pyright: ignore
    t_rr: Arr[Fin[_h_p], Real],  # pyright: ignore
    panel_out: Arr[Fin[1], Int],  # pyright: ignore
) -> None:
    """Locate radial Chebyshev panel for ``rr`` and fill ``t_rr[0..n_rr-1]``."""
    lo, hi = 0, n_panels - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if rr > panel_edges[2 * mid + 1]:
            lo = mid + 1
        else:
            hi = mid
    panel_out[0] = lo
    ra, rb = panel_edges[2 * lo], panel_edges[2 * lo + 1]
    cheb_basis_knl((2.0 * rr - (ra + rb)) / (rb - ra), n_rr, t_rr)


@kernel(non_polyhedral=True)
def yukawa_target_ratios_knl(
    z: Real,
    order: Int,
    r_rat: Arr[Fin[_h_p], Real],  # pyright: ignore
    i0_bar_out: Arr[Fin[1], Real],  # pyright: ignore
) -> None:
    """Compute Yukawa target ratios ``r_l = i_l/i_{l-1}`` and ``exp(-z)*i_0(z)``."""
    if z <= 1e-14:
        i0_bar_out[0] = 1.0
        for ell in range(order + 1):
            r_rat[ell] = 0.0
    else:
        if z < 1e-2:
            z2 = z * z
            i0_bar_out[0] = exp(-z) * (
                1.0
                + z2
                * (
                    (1.0 / 6.0)
                    + z2
                    * ((1.0 / 120.0) + z2 * ((1.0 / 5040.0) + z2 * (1.0 / 362880.0)))
                )
            )
        else:
            i0_bar_out[0] = (1.0 - exp(-2.0 * z)) / (2.0 * z)
        ell = max(order + 36, int(1.5 * z) + 36)
        r_next = 0.0
        r_rat[0] = 0.0
        while ell >= 1:
            rl = z / (float(2 * ell + 1) + z * r_next)
            if ell <= order:
                r_rat[ell] = rl
            r_next = rl
            ell = ell - 1


@kernel(non_polyhedral=True)
def eval_solid_harmonics_knl(
    x: Real,
    y: Real,
    z: Real,
    order: Int,
    compute_grad: Int,
    ar_buf: Arr[Fin[_h_s2], Real],  # pyright: ignore
    ai_buf: Arr[Fin[_h_s2], Real],  # pyright: ignore
    phi: Arr[Fin[_h_m], Real],  # pyright: ignore
    gx: Arr[Fin[_h_g], Real],  # pyright: ignore
    gy: Arr[Fin[_h_g], Real],  # pyright: ignore
    gz: Arr[Fin[_h_g], Real],  # pyright: ignore
) -> None:
    """Evaluate real Schmidt solid harmonics ``Phi_{l,m}`` and optional gradient."""
    stride, r2 = order + 1, x * x + y * y + z * z
    ar_buf[0] = 1.0
    ai_buf[0] = 0.0
    for m in range(1, order + 1):
        c = sqrt(float(2 * m - 1) / float(2 * m))
        prev = (m - 1) * stride + (m - 1)
        pr, pi = ar_buf[prev], ai_buf[prev]
        ar_buf[m * stride + m] = c * (x * pr - y * pi)
        ai_buf[m * stride + m] = c * (x * pi + y * pr)
    for m in range(order):
        c = sqrt(float(2 * m + 1))
        ar_buf[(m + 1) * stride + m] = c * z * ar_buf[m * stride + m]
        ai_buf[(m + 1) * stride + m] = c * z * ai_buf[m * stride + m]
    for m in range(order - 1):
        for ell in range(m + 2, order + 1):
            c1 = float(2 * ell - 1)
            c2 = sqrt(float((ell - 1) * (ell - 1) - m * m))
            inv_d = 1.0 / sqrt(float(ell * ell - m * m))
            i0 = ell * stride + m
            i1, i2 = (ell - 1) * stride + m, (ell - 2) * stride + m
            ar_buf[i0] = (c1 * z * ar_buf[i1] - c2 * r2 * ar_buf[i2]) * inv_d
            ai_buf[i0] = (c1 * z * ai_buf[i1] - c2 * r2 * ai_buf[i2]) * inv_d

    sq2 = _SQRT2
    for ell in range(order + 1):
        base = ell * ell + ell
        phi[base] = ar_buf[ell * stride]
        for m in range(1, ell + 1):
            phi[base + m] = sq2 * ar_buf[ell * stride + m]
            phi[base - m] = sq2 * ai_buf[ell * stride + m]

    if compute_grad != 0:
        for ell in range(order + 1):
            base = ell * ell + ell
            for m in range(ell + 1):
                azr, azi, apr, api, amr, ami = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
                if ell - 1 >= m:
                    cz, idx = sqrt(float(ell * ell - m * m)), (ell - 1) * stride + m
                    azr, azi = cz * ar_buf[idx], cz * ai_buf[idx]
                if ell - m >= 2:
                    cp = -sqrt(float((ell - m) * (ell - m - 1)))
                    idx = (ell - 1) * stride + (m + 1)
                    apr, api = cp * ar_buf[idx], cp * ai_buf[idx]
                if m == 0:
                    if ell >= 2:
                        cm = -sqrt(float(ell * (ell - 1)))
                        idx = (ell - 1) * stride + 1
                        amr, ami = cm * ar_buf[idx], -cm * ai_buf[idx]
                else:
                    cm = sqrt(float((ell + m) * (ell + m - 1)))
                    idx = (ell - 1) * stride + (m - 1)
                    amr, ami = cm * ar_buf[idx], cm * ai_buf[idx]
                axr, axi = 0.5 * (apr + amr), 0.5 * (api + ami)
                ayr, ayi = 0.5 * (api - ami), -0.5 * (apr - amr)
                if m == 0:
                    gx[base] = axr
                    gy[base] = ayr
                    gz[base] = azr
                else:
                    bp, bm = base + m, base - m
                    gx[bp] = sq2 * axr
                    gy[bp] = sq2 * ayr
                    gz[bp] = sq2 * azr
                    gx[bm] = sq2 * axi
                    gy[bm] = sq2 * ayi
                    gz[bm] = sq2 * azi


@kernel(non_polyhedral=True)
def eval_unit_solid_harmonics_knl(
    ux: Real, uy: Real, uz: Real, r: Real, order: Int,
    ar_buf: Arr[Fin[_h_s2], Real],  # pyright: ignore
    ai_buf: Arr[Fin[_h_s2], Real],  # pyright: ignore
    phi: Arr[Fin[_h_m], Real],  # pyright: ignore
    gx: Arr[Fin[_h_g], Real],  # pyright: ignore
    gy: Arr[Fin[_h_g], Real],  # pyright: ignore
    gz: Arr[Fin[_h_g], Real],  # pyright: ignore
) -> None:
    """Evaluate solid harmonics at unit direction ``u / r`` (``Phi_00=1`` at 0)."""
    if r > 1e-15:
        inv_r = 1.0 / r
        eval_solid_harmonics_knl(
            ux * inv_r, uy * inv_r, uz * inv_r, order, 0,
            ar_buf, ai_buf, phi, gx, gy, gz,
        )
    else:
        phi[0] = 1.0
        for idx in range(1, (order + 1) * (order + 1)):
            phi[idx] = 0.0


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
    eval_solid_harmonics_knl(x, y, z, order, 1, ar_buf, ai_buf, phi, gx, gy, gz)
    stride, sq2 = order + 1, _SQRT2
    for ell in range(order + 1):
        base = ell * ell + ell
        for m in range(ell + 1):
            azzr, azzi, apzr, apzi, amzr, amzi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            if ell - 1 >= m:
                cz, l1 = sqrt(float(ell * ell - m * m)), ell - 1
                row = (l1 - 1) * stride
                if l1 - 1 >= m:
                    c0 = cz * sqrt(float(l1 * l1 - m * m))
                    azzr, azzi = c0 * ar_buf[row + m], c0 * ai_buf[row + m]
                if l1 - 1 >= m + 1:
                    c0 = -cz * sqrt(float((l1 - m) * (l1 - m - 1)))
                    apzr, apzi = c0 * ar_buf[row + m + 1], c0 * ai_buf[row + m + 1]
                mm1 = m - 1
                amm1 = -mm1 if mm1 < 0 else mm1
                if l1 - 1 >= amm1:
                    c0 = cz * sqrt(float((l1 + m) * (l1 + m - 1)))
                    if mm1 >= 0:
                        rr, ii = ar_buf[row + mm1], ai_buf[row + mm1]
                    else:
                        sgn = -1.0 if (amm1 % 2 == 1) else 1.0
                        rr = sgn * ar_buf[row + amm1]
                        ii = -sgn * ai_buf[row + amm1]
                    amzr, amzi = c0 * rr, c0 * ii
            axzr, axzi = 0.5 * (apzr + amzr), 0.5 * (apzi + amzi)
            ayzr, ayzi = 0.5 * (apzi - amzi), -0.5 * (apzr - amzr)
            appr, appi, ammr, ammi, apmr, apmi = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            if ell - m >= 2:
                cp, l1, m1 = -sqrt(float((ell - m) * (ell - m - 1))), ell - 1, m + 1
                if l1 - 1 >= m1 + 1:
                    c0 = -cp * sqrt(float((l1 - m1) * (l1 - m1 - 1)))
                    idx = (l1 - 1) * stride + m1 + 1
                    appr, appi = c0 * ar_buf[idx], c0 * ai_buf[idx]
            if ell + m >= 2:
                cm, l1, m1 = sqrt(float((ell + m) * (ell + m - 1))), ell - 1, m - 1
                row = (l1 - 1) * stride
                m_lo = m1 - 1
                am_lo = -m_lo if m_lo < 0 else m_lo
                if l1 - 1 >= am_lo:
                    c0 = cm * sqrt(float((l1 + m1) * (l1 + m1 - 1)))
                    if m_lo >= 0:
                        rr, ii = ar_buf[row + m_lo], ai_buf[row + m_lo]
                    else:
                        sgn = -1.0 if (am_lo % 2 == 1) else 1.0
                        rr = sgn * ar_buf[row + am_lo]
                        ii = -sgn * ai_buf[row + am_lo]
                    ammr, ammi = c0 * rr, c0 * ii
                if l1 - 1 >= m:
                    c0 = -cm * sqrt(float((l1 - m1) * (l1 - m1 - 1)))
                    apmr, apmi = c0 * ar_buf[row + m], c0 * ai_buf[row + m]
            axxr = 0.25 * (appr + 2.0 * apmr + ammr)
            axxi = 0.25 * (appi + 2.0 * apmi + ammi)
            ayyr = -0.25 * (appr - 2.0 * apmr + ammr)
            ayyi = -0.25 * (appi - 2.0 * apmi + ammi)
            axyr, axyi = 0.25 * (appi - ammi), -0.25 * (appr - ammr)
            if m == 0:
                hxx[base] = axxr
                hxy[base] = axyr
                hxz[base] = axzr
                hyy[base] = ayyr
                hyz[base] = ayzr
                hzz[base] = azzr
            else:
                bp, bm = base + m, base - m
                hxx[bp] = sq2 * axxr
                hxy[bp] = sq2 * axyr
                hxz[bp] = sq2 * axzr
                hyy[bp] = sq2 * ayyr
                hyz[bp] = sq2 * ayzr
                hzz[bp] = sq2 * azzr
                hxx[bm] = sq2 * axxi
                hxy[bm] = sq2 * axyi
                hxz[bm] = sq2 * axzi
                hyy[bm] = sq2 * ayyi
                hyz[bm] = sq2 * ayzi
                hzz[bm] = sq2 * azzi
