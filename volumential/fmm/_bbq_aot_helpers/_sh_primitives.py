# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
"""Loopty v0.20.0 spherical-harmonic and Miller spherical-Bessel sub-kernels.

Provides thread-safe, zero-global-state Loopty ``@kernel(non_polyhedral=True)``
sub-kernels used across all Fast BBQ spherical-harmonic, octree FMM, QBX, and
target-specific addition-theorem kernels:

- Downward Miller spherical Bessel ``i_n``, ``j_n`` (with ``1e100`` rescaling
  and small-argument Taylor series) and upward ``k_n``, ``y_n``.
- Pole-free real orthonormal Cartesian solid harmonics (value-only and
  value+gradient variants) using immutable precomputed recurrence tables.
- Regular spherical-harmonic/Bessel basis evaluation and generic
  ``Real | Complex`` outgoing-expansion accumulation.
"""

from __future__ import annotations

import math

import numpy as np
from loopty import Arr, Const, DType, Fin, Int, Real, kernel, local_scratch


MAX_ORDER: int = 32
MAX_ORDER_P2: int = MAX_ORDER + 2
MAX_MODES: int = (MAX_ORDER + 1) * (MAX_ORDER + 1)

_M_PI: float = math.pi
_SQRT2: float = math.sqrt(2.0)
_C0_SH: float = 1.0 / math.sqrt(4.0 * math.pi)
_INV_4PI: float = 1.0 / (4.0 * math.pi)

T_RC = DType("T_RC", kind="real_or_complex")


def build_sh_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build immutable recurrence coefficient tables for solid harmonics.

    Returns ``(sh_fac, sh_f1, sh_c1, sh_c2)`` as contiguous read-only
    ``float64`` arrays of shapes ``(34,)``, ``(34,)``, ``(34, 34)``,
    ``(34, 34)``.
    """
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
def bbq_spherical_in_sub(
    order: Int,
    z: Real,
    out: Arr[Fin[34], Real],
) -> None:
    """Evaluate modified spherical Bessel ``i_0(z) .. i_order(z)`` via Miller."""
    if z < 1e-4:
        z2 = z * z
        df = 1.0
        zp = 1.0
        for ell in range(order + 1):
            if ell > 0:
                df = df * float(2 * ell + 1)
                zp = zp * z
            t1 = z2 / (2.0 * float(2 * ell + 3))
            t2 = t1 * z2 / (4.0 * float(2 * ell + 5))
            out[ell] = (zp / df) * (1.0 + t1 + t2)
    else:
        extra = 28 + int(2.5 * z)
        extra = min(extra, 220)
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
            f_prev = f_next + float(2 * ell + 1) * inv_z * f_curr
            if abs(f_prev) > 1e100:
                sc = 1e-100
                f_prev = f_prev * sc
                f_curr = f_curr * sc
                for k in range(ell, order + 1):
                    out[k] = out[k] * sc
            f_next = f_curr
            f_curr = f_prev
            ell = ell - 1
        i0 = math.sinh(z) * inv_z
        scale = i0 / out[0]
        for k in range(order + 1):
            out[k] = out[k] * scale


@kernel(non_polyhedral=True)
def bbq_spherical_kn_sub(
    order_p1: Int,
    z: Real,
    out: Arr[Fin[34], Real],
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
def bbq_spherical_jn_sub(
    order_p1: Int,
    z: Real,
    out: Arr[Fin[34], Real],
) -> None:
    """Evaluate spherical Bessel ``j_0(z) .. j_{order_p1}(z)`` via Miller."""
    if z < 1e-4:
        z2 = z * z
        df = 1.0
        zp = 1.0
        for ell in range(order_p1 + 1):
            if ell > 0:
                df = df * float(2 * ell + 1)
                zp = zp * z
            t1 = -z2 / (2.0 * float(2 * ell + 3))
            t2 = -t1 * z2 / (4.0 * float(2 * ell + 5))
            out[ell] = (zp / df) * (1.0 + t1 + t2)
    else:
        extra = 28 + int(2.5 * z)
        extra = min(extra, 240)
        top = order_p1 + extra
        inv_z = 1.0 / z
        f_next = 0.0
        f_curr = 1.0
        ell = top
        while ell >= 0:
            if ell <= order_p1:
                out[ell] = f_curr
            if ell == 0:
                break
            f_prev = float(2 * ell + 1) * inv_z * f_curr - f_next
            if abs(f_prev) > 1e100:
                sc = 1e-100
                f_prev = f_prev * sc
                f_curr = f_curr * sc
                for k in range(ell, order_p1 + 1):
                    out[k] = out[k] * sc
            f_next = f_curr
            f_curr = f_prev
            ell = ell - 1
        sz = math.sin(z)
        cz = math.cos(z)
        j0 = sz * inv_z
        j1 = (j0 - cz) * inv_z
        scale = j0 / out[0]
        if order_p1 >= 1 and abs(j1) > abs(j0):
            scale = j1 / out[1]
        for k in range(order_p1 + 1):
            out[k] = out[k] * scale


@kernel(non_polyhedral=True)
def bbq_spherical_yn_sub(
    order_p1: Int,
    z: Real,
    out: Arr[Fin[34], Real],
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


@kernel(non_polyhedral=True)
def bbq_eval_solid_harm_val_sub(
    dx: Real,
    dy: Real,
    dz: Real,
    inv_r: Real,
    order: Int,
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    val: Arr[Fin[1089], Real],
) -> None:
    """Evaluate pole-free Cartesian real orthonormal solid harmonics (values)."""
    x = dx * inv_r
    y = dy * inv_r
    z = dz * inv_r
    r2 = x * x + y * y + z * z

    z_re = _C0_SH
    z_im = 0.0
    for m in range(order + 1):
        if m > 0:
            fac = sh_fac[m]
            oz_r = z_re
            oz_i = z_im
            z_re = fac * (x * oz_r - y * oz_i)
            z_im = fac * (x * oz_i + y * oz_r)
        base = m * m + m
        if m == 0:
            val[base] = z_re
        else:
            val[base + m] = _SQRT2 * z_re
            val[base - m] = _SQRT2 * z_im

        p2_r = z_re
        p2_i = z_im
        if m + 1 <= order:
            f1 = sh_f1[m]
            p1_r = f1 * z * p2_r
            p1_i = f1 * z * p2_i
            ell1 = m + 1
            b1 = ell1 * ell1 + ell1
            if m == 0:
                val[b1] = p1_r
            else:
                val[b1 + m] = _SQRT2 * p1_r
                val[b1 - m] = _SQRT2 * p1_i

            for ell in range(m + 2, order + 1):
                c1 = sh_c1[ell, m]
                c2 = sh_c2[ell, m]
                pl_r = c1 * z * p1_r - c2 * r2 * p2_r
                pl_i = c1 * z * p1_i - c2 * r2 * p2_i
                bl = ell * ell + ell
                if m == 0:
                    val[bl] = pl_r
                else:
                    val[bl + m] = _SQRT2 * pl_r
                    val[bl - m] = _SQRT2 * pl_i
                p2_r = p1_r
                p2_i = p1_i
                p1_r = pl_r
                p1_i = pl_i


@kernel(non_polyhedral=True)
def bbq_eval_solid_harm_grad_sub(
    dx: Real,
    dy: Real,
    dz: Real,
    inv_r: Real,
    order: Int,
    need_grad: Int,
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    val: Arr[Fin[1089], Real],
    gx: Arr[Fin[1089], Real],
    gy: Arr[Fin[1089], Real],
    gz: Arr[Fin[1089], Real],
) -> None:
    """Evaluate Cartesian real orthonormal solid harmonics and exact gradients."""
    x = dx * inv_r
    y = dy * inv_r
    z = dz * inv_r
    r2 = x * x + y * y + z * z

    z_re = _C0_SH
    z_im = 0.0
    dx_re = 0.0
    dx_im = 0.0
    dy_re = 0.0
    dy_im = 0.0
    dz_re = 0.0
    dz_im = 0.0

    for m in range(order + 1):
        if m > 0:
            fac = sh_fac[m]
            oz_r = z_re
            oz_i = z_im
            z_re = fac * (x * oz_r - y * oz_i)
            z_im = fac * (x * oz_i + y * oz_r)
            if need_grad != 0:
                odx_r = dx_re
                odx_i = dx_im
                pdy_r = dy_re
                pdy_i = dy_im
                odz_r = dz_re
                odz_i = dz_im
                dx_re = fac * (oz_r + x * odx_r - y * odx_i)
                dx_im = fac * (oz_i + x * odx_i + y * odx_r)
                dy_re = fac * (-oz_i + x * pdy_r - y * pdy_i)
                dy_im = fac * (oz_r + x * pdy_i + y * pdy_r)
                dz_re = fac * (x * odz_r - y * odz_i)
                dz_im = fac * (x * odz_i + y * odz_r)

        base = m * m + m
        if m == 0:
            val[base] = z_re
            if need_grad != 0:
                gx[base] = dx_re * inv_r
                gy[base] = dy_re * inv_r
                gz[base] = dz_re * inv_r
        else:
            val[base + m] = _SQRT2 * z_re
            val[base - m] = _SQRT2 * z_im
            if need_grad != 0:
                gx[base + m] = _SQRT2 * dx_re * inv_r
                gy[base + m] = _SQRT2 * dy_re * inv_r
                gz[base + m] = _SQRT2 * dz_re * inv_r
                gx[base - m] = _SQRT2 * dx_im * inv_r
                gy[base - m] = _SQRT2 * dy_im * inv_r
                gz[base - m] = _SQRT2 * dz_im * inv_r

        p2_r = z_re
        p2_i = z_im
        dx2_r = dx_re
        dx2_i = dx_im
        dy2_r = dy_re
        dy2_i = dy_im
        dz2_r = dz_re
        dz2_i = dz_im

        if m + 1 <= order:
            f1 = sh_f1[m]
            p1_r = f1 * z * p2_r
            p1_i = f1 * z * p2_i
            dx1_r = 0.0
            dx1_i = 0.0
            dy1_r = 0.0
            dy1_i = 0.0
            dz1_r = 0.0
            dz1_i = 0.0
            if need_grad != 0:
                dx1_r = f1 * z * dx2_r
                dx1_i = f1 * z * dx2_i
                dy1_r = f1 * z * dy2_r
                dy1_i = f1 * z * dy2_i
                dz1_r = f1 * (p2_r + z * dz2_r)
                dz1_i = f1 * (p2_i + z * dz2_i)
            ell1 = m + 1
            b1 = ell1 * ell1 + ell1
            if m == 0:
                val[b1] = p1_r
                if need_grad != 0:
                    gx[b1] = dx1_r * inv_r
                    gy[b1] = dy1_r * inv_r
                    gz[b1] = dz1_r * inv_r
            else:
                val[b1 + m] = _SQRT2 * p1_r
                val[b1 - m] = _SQRT2 * p1_i
                if need_grad != 0:
                    gx[b1 + m] = _SQRT2 * dx1_r * inv_r
                    gy[b1 + m] = _SQRT2 * dy1_r * inv_r
                    gz[b1 + m] = _SQRT2 * dz1_r * inv_r
                    gx[b1 - m] = _SQRT2 * dx1_i * inv_r
                    gy[b1 - m] = _SQRT2 * dy1_i * inv_r
                    gz[b1 - m] = _SQRT2 * dz1_i * inv_r

            for ell in range(m + 2, order + 1):
                c1 = sh_c1[ell, m]
                c2 = sh_c2[ell, m]
                pl_r = c1 * z * p1_r - c2 * r2 * p2_r
                pl_i = c1 * z * p1_i - c2 * r2 * p2_i
                dxl_r = 0.0
                dxl_i = 0.0
                dyl_r = 0.0
                dyl_i = 0.0
                dzl_r = 0.0
                dzl_i = 0.0
                if need_grad != 0:
                    dxl_r = c1 * z * dx1_r - c2 * (2.0 * x * p2_r + r2 * dx2_r)
                    dxl_i = c1 * z * dx1_i - c2 * (2.0 * x * p2_i + r2 * dx2_i)
                    dyl_r = c1 * z * dy1_r - c2 * (2.0 * y * p2_r + r2 * dy2_r)
                    dyl_i = c1 * z * dy1_i - c2 * (2.0 * y * p2_i + r2 * dy2_i)
                    dzl_r = c1 * (p1_r + z * dz1_r) - c2 * (
                        2.0 * z * p2_r + r2 * dz2_r
                    )
                    dzl_i = c1 * (p1_i + z * dz1_i) - c2 * (
                        2.0 * z * p2_i + r2 * dz2_i
                    )
                bl = ell * ell + ell
                if m == 0:
                    val[bl] = pl_r
                    if need_grad != 0:
                        gx[bl] = dxl_r * inv_r
                        gy[bl] = dyl_r * inv_r
                        gz[bl] = dzl_r * inv_r
                else:
                    val[bl + m] = _SQRT2 * pl_r
                    val[bl - m] = _SQRT2 * pl_i
                    if need_grad != 0:
                        gx[bl + m] = _SQRT2 * dxl_r * inv_r
                        gy[bl + m] = _SQRT2 * dyl_r * inv_r
                        gz[bl + m] = _SQRT2 * dzl_r * inv_r
                        gx[bl - m] = _SQRT2 * dxl_i * inv_r
                        gy[bl - m] = _SQRT2 * dyl_i * inv_r
                        gz[bl - m] = _SQRT2 * dzl_i * inv_r
                p2_r = p1_r
                p2_i = p1_i
                p1_r = pl_r
                p1_i = pl_i
                if need_grad != 0:
                    dx2_r = dx1_r
                    dx2_i = dx1_i
                    dy2_r = dy1_r
                    dy2_i = dy1_i
                    dz2_r = dz1_r
                    dz2_i = dz1_i
                    dx1_r = dxl_r
                    dx1_i = dxl_i
                    dy1_r = dyl_r
                    dy1_i = dyl_i
                    dz1_r = dzl_r
                    dz1_i = dzl_i


@kernel(non_polyhedral=True)
def bbq_eval_reg_basis_val_sub(
    dx: Real,
    dy: Real,
    dz: Real,
    radius: Real,
    order: Int,
    kernel_code: Int,
    param: Real,
    reg_scale_ell: Arr[Fin[34], Real],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    val_out: Arr[Fin[1089], Real],
) -> None:
    """Evaluate regular Laplace/Yukawa/Helmholtz basis values at one point."""
    inv_r = 1.0 / radius
    bbq_eval_solid_harm_val_sub(
        dx=dx,
        dy=dy,
        dz=dz,
        inv_r=inv_r,
        order=order,
        sh_fac=sh_fac,
        sh_f1=sh_f1,
        sh_c1=sh_c1,
        sh_c2=sh_c2,
        val=val_out,
    )
    if kernel_code != 0:
        r2 = dx * dx + dy * dy + dz * dz
        r = math.sqrt(r2)
        z = param * r
        bes = local_scratch((34,), Real)
        if kernel_code == 1:
            bbq_spherical_in_sub(order=order + 1, z=z, out=bes)
        else:
            bbq_spherical_jn_sub(order_p1=order + 1, z=z, out=bes)
        safe_r = r if r > 1e-30 else 1.0
        rho = safe_r * inv_r
        rho_pow = 1.0
        dfact = 1.0
        pow_zr = 1.0
        z_r = param * radius
        for ell in range(order + 1):
            if ell > 0:
                rho_pow = rho_pow * rho
                dfact = dfact * float(2 * ell + 1)
                pow_zr = pow_zr * z_r
            sc = reg_scale_ell[ell]
            ratio = 1.0
            if r > 1e-7 * radius:
                ratio = (bes[ell] / sc) / rho_pow
            else:
                ratio = ((pow_zr / dfact) / sc) if kernel_code == 1 else 1.0
            i0 = ell * ell
            i1 = (ell + 1) * (ell + 1)
            for idx in range(i0, i1):
                val_out[idx] = ratio * val_out[idx]


@kernel(non_polyhedral=True)
def bbq_eval_reg_basis_grad_sub(
    dx: Real,
    dy: Real,
    dz: Real,
    radius: Real,
    order: Int,
    kernel_code: Int,
    param: Real,
    need_grad: Int,
    reg_scale_ell: Arr[Fin[34], Real],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    val_out: Arr[Fin[1089], Real],
    gx_out: Arr[Fin[1089], Real],
    gy_out: Arr[Fin[1089], Real],
    gz_out: Arr[Fin[1089], Real],
) -> None:
    """Evaluate regular Laplace/Yukawa/Helmholtz basis values and gradients."""
    inv_r = 1.0 / radius
    bbq_eval_solid_harm_grad_sub(
        dx=dx,
        dy=dy,
        dz=dz,
        inv_r=inv_r,
        order=order,
        need_grad=need_grad,
        sh_fac=sh_fac,
        sh_f1=sh_f1,
        sh_c1=sh_c1,
        sh_c2=sh_c2,
        val=val_out,
        gx=gx_out,
        gy=gy_out,
        gz=gz_out,
    )
    if kernel_code != 0:
        r2 = dx * dx + dy * dy + dz * dz
        r = math.sqrt(r2)
        z = param * r
        bes = local_scratch((34,), Real)
        if kernel_code == 1:
            bbq_spherical_in_sub(order=order + 1, z=z, out=bes)
        else:
            bbq_spherical_jn_sub(order_p1=order + 1, z=z, out=bes)
        safe_r = r if r > 1e-30 else 1.0
        rho = safe_r * inv_r
        ux = dx / safe_r
        uy = dy / safe_r
        uz = dz / safe_r
        rho_pow = 1.0
        dfact = 1.0
        pow_zr = 1.0
        z_r = param * radius
        for ell in range(order + 1):
            if ell > 0:
                rho_pow = rho_pow * rho
                dfact = dfact * float(2 * ell + 1)
                pow_zr = pow_zr * z_r
            sc = reg_scale_ell[ell]
            ratio = 1.0
            dratio_dr = 0.0
            if r > 1e-7 * radius:
                bl = bes[ell]
                bl1 = bes[ell + 1]
                ratio = (bl / sc) / rho_pow
                if kernel_code == 1:
                    dratio_dr = (param * bl1 / sc) / rho_pow
                else:
                    dratio_dr = (-param * bl1 / sc) / rho_pow
            else:
                ratio = ((pow_zr / dfact) / sc) if kernel_code == 1 else 1.0
                dratio_dr = 0.0
            i0 = ell * ell
            i1 = (ell + 1) * (ell + 1)
            for idx in range(i0, i1):
                f = val_out[idx]
                val_out[idx] = ratio * f
                if need_grad != 0:
                    df_r = dratio_dr * f
                    gx_out[idx] = ratio * gx_out[idx] + df_r * ux
                    gy_out[idx] = ratio * gy_out[idx] + df_r * uy
                    gz_out[idx] = ratio * gz_out[idx] + df_r * uz


@kernel(non_polyhedral=True)
def bbq_accum_outgoing_sub(
    is_complex: Const[bool],
    dx: Real,
    dy: Real,
    dz: Real,
    nx: Real,
    ny: Real,
    nz: Real,
    radius: Real,
    order: Int,
    kernel_code: Int,
    param: Real,
    need_g: Int,
    out_scale_ell: Arr[Fin[34], Real],
    sh_fac: Arr[Fin[34], Real],
    sh_f1: Arr[Fin[34], Real],
    sh_c1: Arr[Fin[34], Fin[34], Real],
    sh_c2: Arr[Fin[34], Fin[34], Real],
    w_sl: T_RC,
    w_dl: T_RC,
    loc: Arr[Fin[1089], T_RC],
) -> None:
    """Accumulate outgoing Laplace/Yukawa/Helmholtz basis into ``loc``."""
    fval = local_scratch((1089,), Real)
    gx = local_scratch((1089,), Real)
    gy = local_scratch((1089,), Real)
    gz = local_scratch((1089,), Real)
    inv_r = 1.0 / radius
    bbq_eval_solid_harm_grad_sub(
        dx=dx,
        dy=dy,
        dz=dz,
        inv_r=inv_r,
        order=order,
        need_grad=need_g,
        sh_fac=sh_fac,
        sh_f1=sh_f1,
        sh_c1=sh_c1,
        sh_c2=sh_c2,
        val=fval,
        gx=gx,
        gy=gy,
        gz=gz,
    )
    r2 = dx * dx + dy * dy + dz * dz
    r = math.sqrt(r2 if r2 > 1e-30 else 1e-30)
    inv_dist = 1.0 / r
    inv_r2 = inv_dist * inv_dist
    ndot_dir = (dx * nx + dy * ny + dz * nz) if need_g != 0 else 0.0

    if is_complex:
        ndot_u = ndot_dir * inv_dist
        jn = local_scratch((34,), Real)
        yn = local_scratch((34,), Real)
        bbq_spherical_jn_sub(order_p1=order + 1, z=param * r, out=jn)
        bbq_spherical_yn_sub(order_p1=order + 1, z=param * r, out=yn)
        inv_rho = radius * inv_dist
        inv_rho_pow = 1.0
        for ell in range(order + 1):
            if ell > 0:
                inv_rho_pow = inv_rho_pow * inv_rho
            sc = out_scale_ell[ell] * inv_rho_pow
            ql: T_RC = complex(-sc * yn[ell], sc * jn[ell])
            i0 = ell * ell
            i1 = (ell + 1) * (ell + 1)
            if need_g == 0:
                cf: T_RC = w_sl * ql
                for idx in range(i0, i1):
                    loc[idx] = loc[idx] + cf * fval[idx]
            else:
                qpl: T_RC = complex(
                    sc * param * yn[ell + 1], -sc * param * jn[ell + 1]
                )
                cf = w_sl * ql + w_dl * qpl * ndot_u
                cg: T_RC = w_dl * ql
                for idx in range(i0, i1):
                    dn_f = gx[idx] * nx + gy[idx] * ny + gz[idx] * nz
                    loc[idx] = loc[idx] + cf * fval[idx] + cg * dn_f
    elif kernel_code == 0:
        r_over_d = radius * inv_dist
        r2_over_d2 = r_over_d * r_over_d
        pow_b = r_over_d
        ndot_r2 = ndot_dir * inv_r2
        for ell in range(order + 1):
            sc = pow_b * inv_r / float(2 * ell + 1)
            i0 = ell * ell
            i1 = (ell + 1) * (ell + 1)
            if need_g == 0:
                c_sl = w_sl * sc
                for idx in range(i0, i1):
                    loc[idx] = loc[idx] + c_sl * fval[idx]
            else:
                c_sl = w_sl * sc
                c_dl = w_dl * sc
                fac_r = -float(2 * ell + 1) * ndot_r2
                for idx in range(i0, i1):
                    fv = fval[idx]
                    dn_f = gx[idx] * nx + gy[idx] * ny + gz[idx] * nz
                    loc[idx] = loc[idx] + c_sl * fv + c_dl * (
                        dn_f + fac_r * fv
                    )
            pow_b = pow_b * r2_over_d2
    else:
        kn = local_scratch((34,), Real)
        bbq_spherical_kn_sub(order_p1=order + 1, z=param * r, out=kn)
        inv_rho = radius * inv_dist
        inv_rho_pow = 1.0
        ndot_u = ndot_dir * inv_dist
        for ell in range(order + 1):
            if ell > 0:
                inv_rho_pow = inv_rho_pow * inv_rho
            sc = out_scale_ell[ell]
            ql_r = sc * kn[ell] * inv_rho_pow
            qpl_r = -sc * param * kn[ell + 1] * inv_rho_pow
            i0 = ell * ell
            i1 = (ell + 1) * (ell + 1)
            if need_g == 0:
                c_sl = w_sl * ql_r
                for idx in range(i0, i1):
                    loc[idx] = loc[idx] + c_sl * fval[idx]
            else:
                c_f = w_sl * ql_r + w_dl * qpl_r * ndot_u
                c_g = w_dl * ql_r
                for idx in range(i0, i1):
                    dn_f = gx[idx] * nx + gy[idx] * ny + gz[idx] * nz
                    loc[idx] = loc[idx] + c_f * fval[idx] + c_g * dn_f


accum_outgoing_f64_sub = bbq_accum_outgoing_sub.specialize(
    T_RC=np.float64, is_complex=False
)
accum_outgoing_c128_sub = bbq_accum_outgoing_sub.specialize(
    T_RC=np.complex128, is_complex=True
)
