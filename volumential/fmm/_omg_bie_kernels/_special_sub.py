# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportGeneralTypeIssues=false
"""Shared Loopty LIR sub-kernels for 2D/3D Green's functions and LU factoring."""

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, DType, Fin, Int, Real, dims, kernel, local_scratch
from loopty.special import hankel_01


_T_lir = DType("T_lir", default=Real, kind="real_or_complex")
_n_lu_w_d, _n_piv_w_d, _n_idx_d = dims("n_lu_w_d n_piv_w_d n_idx_d")
_H01_PT = hankel_01(kind="bessel", parallel=False, name="omg_h01_bessel_pt")

# 4x17 Chebyshev coeffs for sqrt(x) exp(x) K_{0,1}(x) on [2, 8] and [8, inf)
OMG_BESSEL_K_TABLE: np.ndarray = np.ascontiguousarray([
    1.2117802604833603, -2.235652605699799e-2, 7.734181154693362e-4,
    -4.2810066888698165e-5, 3.081700173738799e-6, -2.639367219421896e-7,
    2.563713030103459e-8, -2.742705840219628e-9, 3.169428118647321e-10,
    -3.902337276847046e-11, 5.0672799289941395e-12, -6.882990909255515e-13,
    9.756901169352846e-14, -1.415207820213361e-14, 2.501267167243735e-15,
    5.322539794526486e-16, 6.775625812050587e-16, 1.243990650868462,
    -9.174852691025529e-3, 1.4445509317743068e-4, -4.013614175209479e-6,
    1.5678318110445844e-7, -7.770110332927516e-9, 4.6111817632228904e-10,
    -3.1586158525322066e-11, 2.4349280761605446e-12, -2.0723292363179686e-13,
    1.8599501024308505e-14, -1.2277760507619378e-15, 3.526590784103438e-16,
    2.285753285992969e-16, 4.0490486780446885e-16, 9.110359525600548e-16,
    5.1102912751128525e-16, 1.3872156703486942, 7.571989953199394e-2,
    -1.441051556475415e-3, 6.650116955150994e-5, -4.369984709755712e-6,
    3.540277502267486e-7, -3.311163784988146e-8, 3.4459771506877747e-9,
    -3.898934508583807e-10, 4.720832874942757e-11, -6.048756267104823e-12,
    8.135714324453147e-13, -1.1379132930040429e-13, 1.6640283922028816e-14,
    -2.044116510045141e-15, 1.2506335836218674e-15, 3.869453777002384e-16,
    1.2818965417186952, 2.832887813049739e-2, -2.4753706739052484e-4,
    5.7719724518910745e-6, -2.0689392212519203e-7, 9.739983538657819e-9,
    -5.585336898865775e-10, 3.7329668767891716e-11, -2.8252041229346585e-12,
    2.3732649832281286e-13, -2.241344365007963e-14, 2.8604569693283446e-15,
    -9.143013143971877e-17, 1.240837498110469e-16, 3.7225124943314073e-16,
    8.783823341887268e-16, 4.555179762800274e-16,
], dtype=np.float64)


@kernel(non_polyhedral=True)
def _omg_bessel_k01_sub(
    x: Real, k_tbl: Arr[Fin[68], Real], out2: Arr[Fin[2], Real],
) -> None:
    """Evaluate modified Bessel ``(K_0(x), K_1(x))`` for ``x > 0``."""
    if x <= 2.0:
        lx = math.log(0.5 * x) + 0.57721566490153286061
        y, t, i0, k0s, i1, k1s, hk = 0.25 * x * x, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0
        for k in range(1, 15):
            ik, ik1 = 1.0 / float(k), 1.0 / float(k + 1)
            hk += ik
            t = t * y * ik * ik
            i0, k0s, t1 = i0 + t, k0s + t * hk, t * ik1
            i1, k1s = i1 + t1, k1s + t1 * (2.0 * hk + ik1)
            if t < 1e-18:
                break
        out2[0] = -lx * i0 + k0s
        out2[1] = 1.0 / x + (0.5 * x) * (lx * i1 - 0.5 * k1s)
    elif x > 700.0:
        out2[0] = 0.0
        out2[1] = 0.0
    else:
        sc, ix2 = math.exp(-x) / math.sqrt(x), 2.0 / x
        u = (ix2 - 0.625) / 0.375 if x <= 8.0 else (ix2 - 0.125) * 8.0
        o0 = 0 if x <= 8.0 else 17
        o1 = 34 if x <= 8.0 else 51
        for j in range(2):
            off, b1, b2 = (o0 if j == 0 else o1), 0.0, 0.0
            for step in range(16):
                b0 = 2.0 * u * b1 - b2 + k_tbl[off + 16 - step]
                b2, b1 = b1, b0
            out2[j] = sc * (u * b1 - b2 + k_tbl[off])


@kernel(non_polyhedral=True)
def _omg_eval_scalar_greens_sub(
    dim: Int, family_code: Int, param: Real, dx: Real, dy: Real, dz: Real,
    a_inv: Arr[Fin[9], Real], aniso_pref: Real, k_tbl: Arr[Fin[68], Real],
    out4: Arr[Fin[4], Real],
) -> None:
    """Evaluate 2D/3D scalar ``(G_re, G_im, dlf_re, dlf_im)`` for all 4 PDEs."""
    inv_4pi = 1.0 / (4.0 * 3.14159265358979323846)
    inv_2pi = 2.0 * inv_4pi
    for k in range(4):
        out4[k] = 0.0
    if family_code == 3:
        if dim == 3:
            q = (
                dx * (a_inv[0] * dx + a_inv[1] * dy + a_inv[2] * dz)
                + dy * (a_inv[3] * dx + a_inv[4] * dy + a_inv[5] * dz)
                + dz * (a_inv[6] * dx + a_inv[7] * dy + a_inv[8] * dz)
            )
            if q > 1e-28:
                isq = 1.0 / math.sqrt(q)
                out4[0] = aniso_pref * isq
                out4[2] = aniso_pref * isq / q
        else:
            q = (
                dx * (a_inv[0] * dx + a_inv[1] * dy)
                + dy * (a_inv[2] * dx + a_inv[3] * dy)
            )
            if q > 1e-28:
                out4[0] = -0.5 * aniso_pref * math.log(q)
                out4[2] = aniso_pref / q
    else:
        r2 = dx * dx + dy * dy + dz * dz
        if r2 > 1e-28:
            r = math.sqrt(r2)
            if dim == 3:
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
                    kr, b3 = param * r, base / r2
                    ck, sk = math.cos(kr), math.sin(kr)
                    out4[0] = base * ck
                    out4[1] = base * sk
                    out4[2] = b3 * (ck + kr * sk)
                    out4[3] = b3 * (sk - kr * ck)
            elif family_code == 0:
                out4[0] = -math.log(r) * inv_2pi
                out4[2] = inv_2pi / r2
            elif family_code == 1:
                k01 = local_scratch((2,), Real)
                _omg_bessel_k01_sub(param * r, k_tbl, k01)
                out4[0] = k01[0] * inv_2pi
                out4[2] = param * k01[1] * inv_2pi / r
            elif family_code == 2:
                x1 = local_scratch((1,), Real, init=None)
                j0 = local_scratch((1,), Real, init=None)
                j1 = local_scratch((1,), Real, init=None)
                y0 = local_scratch((1,), Real, init=None)
                y1 = local_scratch((1,), Real, init=None)
                x1[0] = param * r
                _H01_PT(x1, j0, j1, y0, y1, 1)  # pyright: ignore[reportCallIssue]
                sc = 0.25 * param / r
                out4[0] = -0.25 * y0[0]
                out4[1] = 0.25 * j0[0]
                out4[2] = -sc * y1[0]
                out4[3] = sc * j1[0]


@kernel(non_polyhedral=True)
def _omg_eval_vec_greens_sub(
    dim: Int, vec_family: Int, mu: Real, nu: Real, beta: Real, gamma: Real,
    dx: Real, dy: Real, dz: Real, nx: Real, ny: Real, nz: Real,
    k_out: Arr[Fin[9], Real],
) -> None:
    """Evaluate 2D/3D Stokes (``0``) / Navier (``1``) SL+DL tensor into ``k_out``."""
    pi = 3.14159265358979323846
    for q in range(9):
        k_out[q] = 0.0
    dz_e = dz if dim == 3 else 0.0
    r2 = dx * dx + dy * dy + dz_e * dz_e
    if r2 > 1e-28:
        rv = local_scratch((3,), Real)
        nv = local_scratch((3,), Real)
        rv[0] = dx
        rv[1] = dy
        rv[2] = dz_e
        nv[0] = nx
        nv[1] = ny
        nv[2] = nz if dim == 3 else 0.0
        om, om2 = 1.0 - nu, 1.0 - 2.0 * nu
        kap = 1.0 if vec_family == 0 else (3.0 - 4.0 * nu)
        rdn = dx * nx + dy * ny + dz_e * nv[2]
        sl_d, sl_rr, c_sl, c_d2, c_as = 0.0, 0.0, 0.0, 0.0, 0.0
        if dim == 2:
            ir2 = 1.0 / r2
            sl_d, sl_rr = -0.5 * math.log(r2), ir2
            c_sl = gamma / ((4.0 if vec_family == 0 else 8.0 * om) * pi * mu)
            c_d2 = beta * rdn * ir2 * ir2 / (
                pi if vec_family == 0 else 2.0 * pi * om
            )
            c_as = 0.0 if vec_family == 0 else (beta * om2 / (4.0 * pi * om)) * ir2
        else:
            ir = 1.0 / math.sqrt(r2)
            ir3 = ir / r2
            sl_d, sl_rr = ir, ir3
            c_sl = gamma / ((8.0 if vec_family == 0 else 16.0 * om) * pi * mu)
            c_d2 = (
                beta * 3.0 * rdn * (ir3 / r2)
                / (4.0 * pi if vec_family == 0 else 8.0 * pi * om)
            )
            c_as = 0.0 if vec_family == 0 else (beta * om2 / (8.0 * pi * om)) * ir3
        c_d1 = c_as * rdn
        for ci in range(dim):
            for cj in range(dim):
                acc = 0.0
                if gamma != 0.0:
                    acc += c_sl * (
                        rv[ci] * rv[cj] * sl_rr + (kap * sl_d if ci == cj else 0.0)
                    )
                if beta != 0.0:
                    acc += c_d2 * rv[ci] * rv[cj]
                    if vec_family != 0:
                        acc += c_as * (nv[ci] * rv[cj] - rv[ci] * nv[cj])
                        if ci == cj:
                            acc += c_d1
                k_out[dim * ci + cj] = acc


@kernel(non_polyhedral=True)
def _omg_csr_lb_sub(
    lo_in: Int, hi_in: Int, target: Int,
    d_indices: Arr[Fin[_n_idx_d], np.int32], pos_out: Arr[Fin[1], np.int64],
) -> None:
    """Binary search lower bound for *target* in sorted ``d_indices[lo:hi]``."""
    lo, hi = lo_in, hi_in
    while lo < hi:
        mid = lo + (hi - lo) // 2
        if d_indices[mid] < target:
            lo = mid + 1
        else:
            hi = mid
    pos_out[0] = lo


@kernel(non_polyhedral=True)
def _omg_lu_factor_sub(
    n: Int, wbase: Int, pbase: Int, lu_work: Arr[Fin[_n_lu_w_d], _T_lir],
    piv_work: Arr[Fin[_n_piv_w_d], np.int64], fail_out: Arr[Fin[1], np.int32],
) -> None:
    """In-place partial-pivoted LU factorization for real or complex ``T_lir``."""
    fail = 0
    for col in range(n):
        p_row, max_a = col, abs(lu_work[wbase + col * n + col])
        for r in range(col + 1, n):
            v = abs(lu_work[wbase + r * n + col])
            if v > max_a:
                max_a, p_row = v, r
        if not (max_a > 1e-13):
            fail = 1
            break
        if p_row != col:
            r1, r2 = wbase + col * n, wbase + p_row * n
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
