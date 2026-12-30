# SPDX-License-Identifier: MIT
"""Checked non-polyhedral Loopty math helpers for universal O(p) local layers.

Provides ``@kernel(non_polyhedral=True)`` sub-kernels (lowered to verified LIR
ASTs and compiled inside the universal target-specific :class:`StageBundle`):

- :func:`yukawa_target_ratios_knl`: unconditionally stable downward continued
  fraction for Yukawa target ratios :math:`r_\\ell(z) = i_\\ell/i_{\\ell-1}`
  and scaled :math:`\\bar{i}_0(z) = e^{-z} i_0(z)`.
- :func:`spherical_jn_all_knl`: full-FP64 downward Miller recurrence for
  spherical Bessel :math:`j_0(z), \\dots, j_p(z)`.
- :func:`spherical_yn_all_knl`: stable upward recurrence for spherical Neumann
  :math:`y_0(z), \\dots, y_p(z)`.
- :func:`eval_solid_harmonics_knl`: trig-free real Schmidt semi-normalized
  solid harmonics :math:`\\Phi_{\\ell,m}(x, y, z)` and optional Cartesian
  gradient.
- :func:`eval_solid_harmonics_hess_knl`: solid harmonics, gradient, and
  6-component Cartesian Hessian via exact index-shift identities.
"""

from __future__ import annotations

from loopty import Arr, Fin, Int, Real, dims, kernel
from loopty.math import cos, exp, sin, sqrt


(_h_p, _h_s2, _h_m, _h_g) = dims("h_p h_s2 h_m h_g")

_SQRT2: float = 1.4142135623730950488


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
                    * (
                        (1.0 / 120.0)
                        + z2 * ((1.0 / 5040.0) + z2 * (1.0 / 362880.0))
                    )
                )
            )
        else:
            i0_bar_out[0] = (1.0 - exp(-2.0 * z)) / (2.0 * z)
        l_start = max(order + 36, int(1.5 * z) + 36)
        r_next = 0.0
        r_rat[0] = 0.0
        ell = l_start
        while ell >= 1:
            rl = z / (float(2 * ell + 1) + z * r_next)
            if ell <= order:
                r_rat[ell] = rl
            r_next = rl
            ell = ell - 1


@kernel(non_polyhedral=True)
def spherical_jn_all_knl(
    z: Real,
    order: Int,
    jl: Arr[Fin[_h_p], Real],  # pyright: ignore
) -> None:
    """Evaluate spherical Bessel ``j_0(z) .. j_order(z)`` via downward Miller."""
    if z <= 1e-14:
        jl[0] = 1.0
        for ell in range(1, order + 1):
            jl[ell] = 0.0
    elif z < 1e-5:
        z2 = z * z
        term = 1.0
        for ell in range(order + 1):
            if ell > 0:
                term = term * (z / float(2 * ell + 1))
            c1 = 2.0 * float(2 * ell + 3)
            c2 = c1 * 4.0 * float(2 * ell + 5)
            jl[ell] = term * (1.0 - z2 / c1 + (z2 * z2) / c2)
    else:
        l_start = max(order + 32, int(1.4 * z) + 32)
        f_next = 0.0
        f_curr = 1e-30
        inv_z = 1.0 / z
        f1 = 0.0
        ell = l_start
        while ell >= 1:
            if ell <= order:
                jl[ell] = f_curr
            if ell == 1:
                f1 = f_curr
            f_prev = float(2 * ell + 1) * inv_z * f_curr - f_next
            if abs(f_prev) > 1e100:
                sc = 1e-100
                f_prev = f_prev * sc
                f_curr = f_curr * sc
                f1 = f1 * sc
                k = ell
                while k <= order:
                    jl[k] = jl[k] * sc
                    k = k + 1
            f_next = f_curr
            f_curr = f_prev
            ell = ell - 1
        f0 = f_curr
        jl[0] = f0
        s = sin(z)
        c = cos(z)
        j0 = s * inv_z
        j1 = (s * inv_z - c) * inv_z
        scale = (j0 / f0) if (abs(f0) >= abs(f1)) else (j1 / f1)
        for ell2 in range(order + 1):
            jl[ell2] = jl[ell2] * scale


@kernel(non_polyhedral=True)
def spherical_yn_all_knl(
    z: Real,
    order: Int,
    yl: Arr[Fin[_h_p], Real],  # pyright: ignore
) -> None:
    """Evaluate spherical Neumann ``y_0(z) .. y_order(z)`` via upward recurrence."""
    inv_z = 1.0 / z
    s = sin(z)
    c = cos(z)
    yl[0] = -c * inv_z
    if order >= 1:
        yl[1] = (-c * inv_z - s) * inv_z
        for ell in range(1, order):
            yl[ell + 1] = float(2 * ell + 1) * inv_z * yl[ell] - yl[ell - 1]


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
    stride = order + 1
    r2 = x * x + y * y + z * z
    ar_buf[0] = 1.0
    ai_buf[0] = 0.0

    for m in range(1, order + 1):
        c = sqrt(float(2 * m - 1) / float(2 * m))
        prev = (m - 1) * stride + (m - 1)
        pr = ar_buf[prev]
        pi = ai_buf[prev]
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
            i1 = (ell - 1) * stride + m
            i2 = (ell - 2) * stride + m
            ar_buf[i0] = (c1 * z * ar_buf[i1] - c2 * r2 * ar_buf[i2]) * inv_d
            ai_buf[i0] = (c1 * z * ai_buf[i1] - c2 * r2 * ai_buf[i2]) * inv_d

    sq2 = 1.4142135623730950488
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
                azr = 0.0
                azi = 0.0
                if ell - 1 >= m:
                    cz = sqrt(float(ell * ell - m * m))
                    azr = cz * ar_buf[(ell - 1) * stride + m]
                    azi = cz * ai_buf[(ell - 1) * stride + m]
                apr = 0.0
                api = 0.0
                if ell - m >= 2:
                    cp = -sqrt(float((ell - m) * (ell - m - 1)))
                    apr = cp * ar_buf[(ell - 1) * stride + (m + 1)]
                    api = cp * ai_buf[(ell - 1) * stride + (m + 1)]
                amr = 0.0
                ami = 0.0
                if m == 0:
                    if ell >= 2:
                        cm = -sqrt(float(ell * (ell - 1)))
                        amr = cm * ar_buf[(ell - 1) * stride + 1]
                        ami = -cm * ai_buf[(ell - 1) * stride + 1]
                else:
                    cm = sqrt(float((ell + m) * (ell + m - 1)))
                    amr = cm * ar_buf[(ell - 1) * stride + (m - 1)]
                    ami = cm * ai_buf[(ell - 1) * stride + (m - 1)]
                axr = 0.5 * (apr + amr)
                axi = 0.5 * (api + ami)
                ayr = 0.5 * (api - ami)
                ayi = -0.5 * (apr - amr)
                if m == 0:
                    gx[base] = axr
                    gy[base] = ayr
                    gz[base] = azr
                else:
                    gx[base + m] = sq2 * axr
                    gy[base + m] = sq2 * ayr
                    gz[base + m] = sq2 * azr
                    gx[base - m] = sq2 * axi
                    gy[base - m] = sq2 * ayi
                    gz[base - m] = sq2 * azi


@kernel(non_polyhedral=True)
def eval_solid_harmonics_hess_knl(
    x: Real,
    y: Real,
    z: Real,
    order: Int,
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
    eval_solid_harmonics_knl(
        x, y, z, order, 1, ar_buf, ai_buf, phi, gx, gy, gz
    )
    stride = order + 1
    sq2 = 1.4142135623730950488

    for ell in range(order + 1):
        base = ell * ell + ell
        for m in range(ell + 1):
            azzr = 0.0
            azzi = 0.0
            apzr = 0.0
            apzi = 0.0
            amzr = 0.0
            amzi = 0.0
            if ell - 1 >= m:
                cz = sqrt(float(ell * ell - m * m))
                l1 = ell - 1
                # dz(A_{l-1, m})
                if l1 - 1 >= m:
                    c0 = sqrt(float(l1 * l1 - m * m))
                    azzr = cz * c0 * ar_buf[(l1 - 1) * stride + m]
                    azzi = cz * c0 * ai_buf[(l1 - 1) * stride + m]
                # dp(A_{l-1, m}) -> needs A_{l-2, m+1}
                mp1 = m + 1
                if l1 - 1 >= mp1:
                    c0 = -sqrt(float((l1 - m) * (l1 - m - 1)))
                    apzr = cz * c0 * ar_buf[(l1 - 1) * stride + mp1]
                    apzi = cz * c0 * ai_buf[(l1 - 1) * stride + mp1]
                # dm(A_{l-1, m}) -> needs A_{l-2, m-1}
                mm1 = m - 1
                amm1 = -mm1 if mm1 < 0 else mm1
                if l1 - 1 >= amm1:
                    c0 = sqrt(float((l1 + m) * (l1 + m - 1)))
                    if mm1 >= 0:
                        rr = ar_buf[(l1 - 1) * stride + mm1]
                        ii = ai_buf[(l1 - 1) * stride + mm1]
                    else:
                        sgn = -1.0 if (amm1 % 2 == 1) else 1.0
                        rr = sgn * ar_buf[(l1 - 1) * stride + amm1]
                        ii = -sgn * ai_buf[(l1 - 1) * stride + amm1]
                    amzr = cz * c0 * rr
                    amzi = cz * c0 * ii

            axzr = 0.5 * (apzr + amzr)
            axzi = 0.5 * (apzi + amzi)
            ayzr = 0.5 * (apzi - amzi)
            ayzi = -0.5 * (apzr - amzr)

            appr = 0.0
            appi = 0.0
            if ell - m >= 2:
                cp = -sqrt(float((ell - m) * (ell - m - 1)))
                l1 = ell - 1
                m1 = m + 1
                mp2 = m1 + 1
                if l1 - 1 >= mp2:
                    c0 = -sqrt(float((l1 - m1) * (l1 - m1 - 1)))
                    appr = cp * c0 * ar_buf[(l1 - 1) * stride + mp2]
                    appi = cp * c0 * ai_buf[(l1 - 1) * stride + mp2]

            ammr = 0.0
            ammi = 0.0
            apmr = 0.0
            apmi = 0.0
            if ell + m >= 2:
                cm = sqrt(float((ell + m) * (ell + m - 1)))
                l1 = ell - 1
                m1 = m - 1
                # dm(A_{l-1, m-1}) -> needs A_{l-2, m-2}
                m_lo = m1 - 1
                am_lo = -m_lo if m_lo < 0 else m_lo
                if l1 - 1 >= am_lo:
                    c0 = sqrt(float((l1 + m1) * (l1 + m1 - 1)))
                    if m_lo >= 0:
                        rr = ar_buf[(l1 - 1) * stride + m_lo]
                        ii = ai_buf[(l1 - 1) * stride + m_lo]
                    else:
                        sgn = -1.0 if (am_lo % 2 == 1) else 1.0
                        rr = sgn * ar_buf[(l1 - 1) * stride + am_lo]
                        ii = -sgn * ai_buf[(l1 - 1) * stride + am_lo]
                    ammr = cm * c0 * rr
                    ammi = cm * c0 * ii
                # dp(A_{l-1, m-1}) -> needs A_{l-2, m}
                if l1 - 1 >= m:
                    c0 = -sqrt(float((l1 - m1) * (l1 - m1 - 1)))
                    apmr = cm * c0 * ar_buf[(l1 - 1) * stride + m]
                    apmi = cm * c0 * ai_buf[(l1 - 1) * stride + m]

            axxr = 0.25 * (appr + 2.0 * apmr + ammr)
            axxi = 0.25 * (appi + 2.0 * apmi + ammi)
            ayyr = -0.25 * (appr - 2.0 * apmr + ammr)
            ayyi = -0.25 * (appi - 2.0 * apmi + ammi)
            axyr = 0.25 * (appi - ammi)
            axyi = -0.25 * (appr - ammr)

            if m == 0:
                hxx[base] = axxr
                hxy[base] = axyr
                hxz[base] = axzr
                hyy[base] = ayyr
                hyz[base] = ayzr
                hzz[base] = azzr
            else:
                hxx[base + m] = sq2 * axxr
                hxy[base + m] = sq2 * axyr
                hxz[base + m] = sq2 * axzr
                hyy[base + m] = sq2 * ayyr
                hyz[base + m] = sq2 * ayzr
                hzz[base + m] = sq2 * azzr
                hxx[base - m] = sq2 * axxi
                hxy[base - m] = sq2 * axyi
                hxz[base - m] = sq2 * axzi
                hyy[base - m] = sq2 * ayyi
                hyz[base - m] = sq2 * ayzi
                hzz[base - m] = sq2 * azzi
