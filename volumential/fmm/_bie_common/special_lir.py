# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
"""Shared Loopty LIR spherical Bessel and solid-harmonic primitives."""

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, Const, Fin, Int, Real, dims, kernel


MAX_ORDER: int = 32
MAX_ORDER_P2: int = MAX_ORDER + 2
MAX_MODES: int = (MAX_ORDER + 1) * (MAX_ORDER + 1)

_M_PI: float = math.pi
(_n_bes,) = dims("n_bes")


def build_sh_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build immutable recurrence coefficient tables for solid harmonics."""
    sh_fac = np.ones(MAX_ORDER_P2, dtype=np.float64)
    sh_f1 = np.zeros(MAX_ORDER_P2, dtype=np.float64)
    sh_c1 = np.zeros((MAX_ORDER_P2, MAX_ORDER_P2), dtype=np.float64)
    sh_c2 = np.zeros((MAX_ORDER_P2, MAX_ORDER_P2), dtype=np.float64)
    for m in range(MAX_ORDER + 1):
        if m > 0:
            sh_fac[m] = math.sqrt((2.0 * m + 1.0) / (2.0 * m))
        sh_f1[m] = math.sqrt(2.0 * m + 3.0)
        for ell in range(m + 2, MAX_ORDER + 1):
            denom = float(ell * ell - m * m)
            sh_c1[ell, m] = math.sqrt((4.0 * ell * ell - 1.0) / denom)
            sh_c2[ell, m] = math.sqrt(
                (2.0 * ell + 1.0)
                * float((ell - 1) * (ell - 1) - m * m)
                / ((2.0 * ell - 3.0) * denom)
            )
    for arr in (sh_fac, sh_f1, sh_c1, sh_c2):
        arr.setflags(write=False)
    return sh_fac, sh_f1, sh_c1, sh_c2


@kernel(non_polyhedral=True)
def spherical_ij_sub(
    is_modified: Const[bool],
    order: Int,
    z: Real,
    out: Arr[Fin[_n_bes], Real],
) -> None:
    """Evaluate spherical Bessel ``i_0..i_order`` or ``j_0..j_order``."""
    if z <= 1e-14:
        out[0] = 1.0
        for ell in range(1, order + 1):
            out[ell] = 0.0
    elif z < 1e-4:
        z2 = z * z
        df = 1.0
        zp = 1.0
        for ell in range(order + 1):
            if ell > 0:
                df = df * float(2 * ell + 1)
                zp = zp * z
            sgn = 1.0 if is_modified else -1.0
            t1 = sgn * z2 / (2.0 * float(2 * ell + 3))
            t2 = sgn * t1 * z2 / (4.0 * float(2 * ell + 5))
            out[ell] = (zp / df) * (1.0 + t1 + t2)
    else:
        max_extra = 220 if is_modified else 240
        extra = min(28 + int(2.5 * z), max_extra)
        top = order + extra
        inv_z = 1.0 / z
        f_next = 0.0
        f_curr = 1.0
        ell = top
        while ell >= 0:
            if ell <= order:
                out[ell] = f_curr
            if ell == 0:
                break
            if is_modified:
                f_prev = f_next + float(2 * ell + 1) * inv_z * f_curr
            else:
                f_prev = float(2 * ell + 1) * inv_z * f_curr - f_next
            if abs(f_prev) > 1e100:
                sc = 1e-100
                f_prev = f_prev * sc
                f_curr = f_curr * sc
                for k in range(ell, order + 1):
                    out[k] = out[k] * sc
            f_next = f_curr
            f_curr = f_prev
            ell = ell - 1
        if is_modified:
            scale = (math.sinh(z) * inv_z) / out[0]
        else:
            sz = math.sin(z)
            cz = math.cos(z)
            j0 = sz * inv_z
            j1 = (j0 - cz) * inv_z
            scale = j0 / out[0]
            if order >= 1 and abs(j1) > abs(j0):
                scale = j1 / out[1]
        for k in range(order + 1):
            out[k] = out[k] * scale


spherical_in_sub = spherical_ij_sub.specialize(is_modified=True)
spherical_jn_sub = spherical_ij_sub.specialize(is_modified=False)


@kernel(non_polyhedral=True)
def spherical_kn_sub(
    order_p1: Int, z: Real, out: Arr[Fin[_n_bes], Real]
) -> None:
    """Evaluate modified spherical Bessel ``k_0(z) .. k_{order_p1}(z)``."""
    inv_z = 1.0 / z
    k0 = (0.5 * _M_PI * inv_z) * math.exp(-z)
    out[0] = k0
    if order_p1 >= 1:
        out[1] = k0 * (1.0 + inv_z)
        for ell in range(1, order_p1):
            out[ell + 1] = out[ell - 1] + float(2 * ell + 1) * inv_z * out[ell]


@kernel(non_polyhedral=True)
def spherical_yn_sub(
    order_p1: Int, z: Real, out: Arr[Fin[_n_bes], Real]
) -> None:
    """Evaluate spherical Neumann ``y_0(z) .. y_{order_p1}(z)``."""
    inv_z = 1.0 / z
    sz = math.sin(z)
    cz = math.cos(z)
    out[0] = -cz * inv_z
    if order_p1 >= 1:
        out[1] = (-cz * inv_z - sz) * inv_z
        for ell in range(1, order_p1):
            out[ell + 1] = float(2 * ell + 1) * inv_z * out[ell] - out[ell - 1]
