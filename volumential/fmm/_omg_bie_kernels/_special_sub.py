# SPDX-License-Identifier: MIT
"""Shared Loopty LIR sub-kernels for 2D/3D Green's functions and LU factoring.

Provides single-source-of-truth checked ``@kernel(non_polyhedral=True)``
sub-kernels reused across pair evaluation, leaf List-1 projection, and batched
linear algebra:

- 2D modified Bessel :math:`K_0, K_1` (series + Chebyshev Clenshaw),
- 2D Hankel :math:`H_0^{(1)}, H_1^{(1)}` via :func:`loopty.special.hankel_01`,
- unified 2D/3D real & complex scalar Green's kernels (Laplace, Yukawa,
  Helmholtz, anisotropic diffusion),
- unified 2D/3D vector Green's kernels (Stokeslet/Stresslet, Kelvinlet/Navier),
- dtype-polymorphic partial-pivoted in-place LU factorization.
"""

from __future__ import annotations

import math

import numpy as np
from loopty import (
    Arr,
    DType,
    Fin,
    Int,
    Real,
    dims,
    kernel,
    local_scratch,
)
from loopty.special import hankel_01


_T_lir = DType("T_lir", default=Real, kind="real_or_complex")

(_n_lu_w_d, _n_piv_w_d) = dims("n_lu_w_d n_piv_w_d")

_HANKEL01_BESSEL_PT = hankel_01(
    kind="bessel", parallel=False, name="omg_h01_bessel_pt"
)

# 17-term Chebyshev tables for sqrt(x) exp(x) K_{0,1}(x) on [2, 8] and [8, inf)
OMG_K0_LO: np.ndarray = np.array([
    1.21178026048336029e00, -2.23565260569979912e-02, 7.73418115469336242e-04,
    -4.28100668886981648e-05, 3.08170017373879882e-06, -2.63936721942189618e-07,
    2.56371303010345912e-08, -2.74270584021962804e-09, 3.16942811864732073e-10,
    -3.90233727684704599e-11, 5.06727992899413948e-12, -6.88299090925551497e-13,
    9.75690116935284556e-14, -1.41520782021336129e-14, 2.50126716724373482e-15,
    5.32253979452648559e-16, 6.77562581205058730e-16,
], dtype=np.float64)
OMG_K0_HI: np.ndarray = np.array([
    1.24399065086846194e00, -9.17485269102552917e-03, 1.44455093177430681e-04,
    -4.01361417520947914e-06, 1.56783181104458436e-07, -7.77011033292751563e-09,
    4.61118176322289044e-10, -3.15861585253220664e-11, 2.43492807616054460e-12,
    -2.07232923631796858e-13, 1.85995010243085051e-14, -1.22777605076193780e-15,
    3.52659078410343822e-16, 2.28575328599296912e-16, 4.04904867804468847e-16,
    9.11035952560054845e-16, 5.11029127511285249e-16,
], dtype=np.float64)
OMG_K1_LO: np.ndarray = np.array([
    1.38721567034869420e00, 7.57198995319939422e-02, -1.44105155647541506e-03,
    6.65011695515099364e-05, -4.36998470975571178e-06, 3.54027750226748594e-07,
    -3.31116378498814586e-08, 3.44597715068777467e-09, -3.89893450858380675e-10,
    4.72083287494275691e-11, -6.04875626710482322e-12, 8.13571432445314713e-13,
    -1.13791329300404286e-13, 1.66402839220288161e-14, -2.04411651004514100e-15,
    1.25063358362186741e-15, 3.86945377700238388e-16,
], dtype=np.float64)
OMG_K1_HI: np.ndarray = np.array([
    1.28189654171869516e00, 2.83288781304973890e-02, -2.47537067390524840e-04,
    5.77197245189107451e-06, -2.06893922125192033e-07, 9.73998353865781897e-09,
    -5.58533689886577544e-10, 3.73296687678917160e-11, -2.82520412293465853e-12,
    2.37326498322812860e-13, -2.24134436500796301e-14, 2.86045696932834459e-15,
    -9.14301314397187696e-17, 1.24083749811046910e-16, 3.72251249433140731e-16,
    8.78382334188726827e-16, 4.55517976280027422e-16,
], dtype=np.float64)
OMG_BESSEL_K_TABLE: np.ndarray = np.ascontiguousarray(
    np.concatenate([OMG_K0_LO, OMG_K0_HI, OMG_K1_LO, OMG_K1_HI]), dtype=np.float64
)


@kernel(non_polyhedral=True)
def _omg_bessel_k01_sub(
    x: Real,  # pyright: ignore
    k_tbl: Arr[Fin[68], Real],  # pyright: ignore
    out2: Arr[Fin[2], Real],  # pyright: ignore
) -> None:
    """Evaluate modified Bessel ``(K_0(x), K_1(x))`` for ``x > 0``."""
    if x <= 2.0:
        lx = math.log(0.5 * x) + 0.57721566490153286061
        y = 0.25 * x * x
        term = 1.0
        i0 = 1.0
        k0_s = 0.0
        i1 = 1.0
        k1_s = 1.0
        hk = 0.0
        for k in range(1, 15):
            inv_k = 1.0 / float(k)
            hk += inv_k
            term_i0 = term * y * inv_k * inv_k
            i0 += term_i0
            k0_s += term_i0 * hk
            inv_kp1 = 1.0 / float(k + 1)
            term_i1 = term_i0 * inv_kp1
            i1 += term_i1
            k1_s += term_i1 * (2.0 * hk + inv_kp1)
            term = term_i0
            if term_i0 < 1e-18:
                break
        out2[0] = -lx * i0 + k0_s
        out2[1] = 1.0 / x + (0.5 * x) * (lx * i1 - 0.5 * k1_s)
    elif x > 700.0:
        out2[0] = 0.0
        out2[1] = 0.0
    else:
        sc = math.exp(-x) / math.sqrt(x)
        inv_x2 = 2.0 / x
        if x <= 8.0:
            u = (inv_x2 - 0.625) * (1.0 / 0.375)
            o0 = 0
            o1 = 34
        else:
            u = (inv_x2 - 0.125) * 8.0
            o0 = 17
            o1 = 51
        b1 = 0.0
        b2 = 0.0
        for step in range(16):
            k = 16 - step
            b0 = 2.0 * u * b1 - b2 + k_tbl[o0 + k]
            b2 = b1
            b1 = b0
        out2[0] = sc * (u * b1 - b2 + k_tbl[o0])
        b1 = 0.0
        b2 = 0.0
        for step in range(16):
            k = 16 - step
            b0 = 2.0 * u * b1 - b2 + k_tbl[o1 + k]
            b2 = b1
            b1 = b0
        out2[1] = sc * (u * b1 - b2 + k_tbl[o1])


@kernel(non_polyhedral=True)
def _omg_eval_scalar_greens_sub(
    dim: Int,  # pyright: ignore
    family_code: Int,  # pyright: ignore
    param: Real,  # pyright: ignore
    dx: Real,  # pyright: ignore
    dy: Real,  # pyright: ignore
    dz: Real,  # pyright: ignore
    a_inv: Arr[Fin[9], Real],  # pyright: ignore
    aniso_pref: Real,  # pyright: ignore
    k_tbl: Arr[Fin[68], Real],  # pyright: ignore
    out4: Arr[Fin[4], Real],  # pyright: ignore
) -> None:
    """Evaluate 2D/3D scalar ``(G_re, G_im, dlf_re, dlf_im)`` for all 4 PDEs.

    Family codes: ``0`` = Laplace, ``1`` = Yukawa, ``2`` = Helmholtz,
    ``3`` = anisotropic diffusion. Dipole gradient satisfies
    ``grad_y G = (dlf_re + i * dlf_im) * (x - y)``.
    """
    inv_4pi = 1.0 / (4.0 * 3.14159265358979323846)
    inv_2pi = 1.0 / (2.0 * 3.14159265358979323846)
    out4[0] = 0.0
    out4[1] = 0.0
    out4[2] = 0.0
    out4[3] = 0.0
    r2 = dx * dx + dy * dy + dz * dz
    if r2 > 1e-28:
        if dim == 3:
            if family_code == 3:
                qx = a_inv[0] * dx + a_inv[1] * dy + a_inv[2] * dz
                qy = a_inv[3] * dx + a_inv[4] * dy + a_inv[5] * dz
                qz = a_inv[6] * dx + a_inv[7] * dy + a_inv[8] * dz
                q = dx * qx + dy * qy + dz * qz
                if q > 1e-28:
                    inv_sq = 1.0 / math.sqrt(q)
                    out4[0] = aniso_pref * inv_sq
                    out4[2] = aniso_pref * inv_sq / q
            else:
                r = math.sqrt(r2)
                base = inv_4pi / r
                if family_code == 0:
                    out4[0] = base
                    out4[2] = base / r2
                elif family_code == 1:
                    kr = param * r
                    e = math.exp(-kr)
                    out4[0] = base * e
                    out4[2] = (base / r2) * (1.0 + kr) * e
                elif family_code == 2:
                    kr = param * r
                    ck = math.cos(kr)
                    sk = math.sin(kr)
                    out4[0] = base * ck
                    out4[1] = base * sk
                    b3 = base / r2
                    out4[2] = b3 * (ck + kr * sk)
                    out4[3] = b3 * (sk - kr * ck)
        elif family_code == 3:
            q = (
                dx * (a_inv[0] * dx + a_inv[1] * dy)
                + dy * (a_inv[2] * dx + a_inv[3] * dy)
            )
            if q > 1e-28:
                out4[0] = -0.5 * aniso_pref * math.log(q)
                out4[2] = aniso_pref / q
        else:
            r = math.sqrt(r2)
            if family_code == 0:
                out4[0] = -math.log(r) * inv_2pi
                out4[2] = inv_2pi / r2
            elif family_code == 1:
                k01 = local_scratch((2,), Real)
                kr = param * r
                _omg_bessel_k01_sub(kr, k_tbl, k01)
                out4[0] = k01[0] * inv_2pi
                out4[2] = param * k01[1] * inv_2pi / r
            elif family_code == 2:
                x1 = local_scratch((1,), Real, init=None)
                j0 = local_scratch((1,), Real, init=None)
                j1 = local_scratch((1,), Real, init=None)
                y0 = local_scratch((1,), Real, init=None)
                y1 = local_scratch((1,), Real, init=None)
                x1[0] = param * r
                _HANKEL01_BESSEL_PT(x1, j0, j1, y0, y1, 1)  # pyright: ignore[reportCallIssue]
                out4[0] = -0.25 * y0[0]
                out4[1] = 0.25 * j0[0]
                sc = 0.25 * param / r
                out4[2] = -sc * y1[0]
                out4[3] = sc * j1[0]


@kernel(non_polyhedral=True)
def _omg_eval_vec_greens_sub(
    dim: Int,  # pyright: ignore
    vec_family: Int,  # pyright: ignore
    mu: Real,  # pyright: ignore
    nu: Real,  # pyright: ignore
    beta: Real,  # pyright: ignore
    gamma: Real,  # pyright: ignore
    dx: Real,  # pyright: ignore
    dy: Real,  # pyright: ignore
    dz: Real,  # pyright: ignore
    nx: Real,  # pyright: ignore
    ny: Real,  # pyright: ignore
    nz: Real,  # pyright: ignore
    k_out: Arr[Fin[9], Real],  # pyright: ignore
) -> None:
    """Evaluate 2D/3D Stokes (``0``) / Navier (``1``) SL+DL tensor into ``k_out``."""
    pi = 3.14159265358979323846
    for q in range(9):
        k_out[q] = 0.0
    r2 = dx * dx + dy * dy + (dz * dz if dim == 3 else 0.0)
    if r2 > 1e-28:
        rv = local_scratch((3,), Real)
        nv = local_scratch((3,), Real)
        rv[0] = dx
        rv[1] = dy
        rv[2] = dz if dim == 3 else 0.0
        nv[0] = nx
        nv[1] = ny
        nv[2] = nz if dim == 3 else 0.0
        om = 1.0 - nu
        om2 = 1.0 - 2.0 * nu
        kap_nav = 3.0 - 4.0 * nu
        if dim == 2:
            inv_r2 = 1.0 / r2
            inv_r4 = inv_r2 * inv_r2
            mlog_r = -0.5 * math.log(r2)
            if vec_family == 0:
                if gamma != 0.0:
                    c_sl = gamma / (4.0 * pi * mu)
                    for ci in range(2):
                        for cj in range(2):
                            v = rv[ci] * rv[cj] * inv_r2
                            if ci == cj:
                                v += mlog_r
                            k_out[2 * ci + cj] += c_sl * v
                if beta != 0.0:
                    rdn = dx * nx + dy * ny
                    c_dl = (beta / pi) * rdn * inv_r4
                    for ci in range(2):
                        for cj in range(2):
                            k_out[2 * ci + cj] += c_dl * rv[ci] * rv[cj]
            else:
                if gamma != 0.0:
                    c_sl = gamma / (8.0 * pi * mu * om)
                    for ci in range(2):
                        for cj in range(2):
                            v = rv[ci] * rv[cj] * inv_r2
                            if ci == cj:
                                v += kap_nav * mlog_r
                            k_out[2 * ci + cj] += c_sl * v
                if beta != 0.0:
                    rdn = dx * nx + dy * ny
                    c_dl = beta / (4.0 * pi * om)
                    c_d1 = c_dl * om2 * rdn * inv_r2
                    c_d2 = c_dl * 2.0 * rdn * inv_r4
                    c_as = c_dl * om2 * inv_r2
                    for ci in range(2):
                        for cj in range(2):
                            v = c_d2 * rv[ci] * rv[cj] + c_as * (
                                nv[ci] * rv[cj] - rv[ci] * nv[cj]
                            )
                            if ci == cj:
                                v += c_d1
                            k_out[2 * ci + cj] += v
        else:
            ir = 1.0 / math.sqrt(r2)
            ir3 = ir / r2
            ir5 = ir3 / r2
            if vec_family == 0:
                if gamma != 0.0:
                    c_sl = gamma / (8.0 * pi * mu)
                    for ci in range(3):
                        for cj in range(3):
                            v = rv[ci] * rv[cj] * ir3
                            if ci == cj:
                                v += ir
                            k_out[3 * ci + cj] += c_sl * v
                if beta != 0.0:
                    rdn = dx * nx + dy * ny + dz * nz
                    c_dl = beta * (3.0 / (4.0 * pi)) * rdn * ir5
                    for ci in range(3):
                        for cj in range(3):
                            k_out[3 * ci + cj] += c_dl * rv[ci] * rv[cj]
            else:
                if gamma != 0.0:
                    c_sl = gamma / (16.0 * pi * mu * om)
                    for ci in range(3):
                        for cj in range(3):
                            v = rv[ci] * rv[cj] * ir3
                            if ci == cj:
                                v += kap_nav * ir
                            k_out[3 * ci + cj] += c_sl * v
                if beta != 0.0:
                    rdn = dx * nx + dy * ny + dz * nz
                    c_dl = beta / (8.0 * pi * om)
                    c_d1 = c_dl * om2 * rdn * ir3
                    c_d3 = c_dl * 3.0 * rdn * ir5
                    c_as = c_dl * om2 * ir3
                    for ci in range(3):
                        for cj in range(3):
                            v = c_d3 * rv[ci] * rv[cj] + c_as * (
                                nv[ci] * rv[cj] - rv[ci] * nv[cj]
                            )
                            if ci == cj:
                                v += c_d1
                            k_out[3 * ci + cj] += v


@kernel(non_polyhedral=True)
def _omg_lu_factor_sub(
    n: Int,  # pyright: ignore
    wbase: Int,  # pyright: ignore
    pbase: Int,  # pyright: ignore
    lu_work: Arr[Fin[_n_lu_w_d], _T_lir],  # pyright: ignore
    piv_work: Arr[Fin[_n_piv_w_d], np.int64],  # pyright: ignore
    fail_out: Arr[Fin[1], np.int32],  # pyright: ignore
) -> None:
    """In-place partial-pivoted LU factorization for real or complex ``T_lir``."""
    fail = 0
    for col in range(n):
        p_row = col
        max_a = abs(lu_work[wbase + col * n + col])
        for r in range(col + 1, n):
            v = abs(lu_work[wbase + r * n + col])
            if v > max_a:
                max_a = v
                p_row = r
        if not (max_a > 1e-13):
            fail = 1
            break
        if p_row != col:
            r1 = wbase + col * n
            r2 = wbase + p_row * n
            for j in range(n):
                t = lu_work[r1 + j]
                lu_work[r1 + j] = lu_work[r2 + j]
                lu_work[r2 + j] = t
            tp = piv_work[pbase + col]
            piv_work[pbase + col] = piv_work[pbase + p_row]
            piv_work[pbase + p_row] = tp
        rc = wbase + col * n
        inv_p = 1.0 / lu_work[rc + col]
        for r in range(col + 1, n):
            rr = wbase + r * n
            f = lu_work[rr + col] * inv_p
            lu_work[rr + col] = f
            if abs(f) > 0.0:
                for j in range(col + 1, n):
                    lu_work[rr + j] -= f * lu_work[rc + j]
    fail_out[0] = fail


_omg_lu_factor_sub_c16 = _omg_lu_factor_sub.specialize(T_lir=np.dtype("<c16"))
