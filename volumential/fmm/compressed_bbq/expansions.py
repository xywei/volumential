# SPDX-License-Identifier: MIT
"""Pole-free analytic local-ball PDE expansions (BBQ) for 3D kernels."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import special

from volumential.fmm.compressed_bbq.kernels import BBQKernelSpec, KernelFamily


def eval_solid_harmonics_and_grad(
    xyz: np.ndarray, radius: float, order: int
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate pole-free Cartesian regular solid harmonics and gradients."""
    pts = np.asarray(xyz, dtype=np.float64)
    inv_r = 1.0 / float(radius)
    x, y, z = pts[:, 0] * inv_r, pts[:, 1] * inv_r, pts[:, 2] * inv_r
    r2, n_pts, n_modes = x * x + y * y + z * z, len(x), (order + 1) ** 2
    val = np.empty((n_pts, n_modes), dtype=np.float64)
    gx, gy, gz = (np.empty((n_pts, n_modes), dtype=np.float64) for _ in range(3))
    sqrt2, z_xy = math.sqrt(2.0), x + 1j * y

    def _store(
        ell: int,
        m: int,
        f: np.ndarray,
        fx: np.ndarray,
        fy: np.ndarray,
        fz: np.ndarray,
    ) -> None:
        base = ell * ell + ell
        sc = 1.0 if m == 0 else sqrt2
        val[:, base + m] = sc * np.real(f)
        gx[:, base + m] = sc * np.real(fx) * inv_r
        gy[:, base + m] = sc * np.real(fy) * inv_r
        gz[:, base + m] = sc * np.real(fz) * inv_r
        if m != 0:
            val[:, base - m] = sqrt2 * np.imag(f)
            gx[:, base - m] = sqrt2 * np.imag(fx) * inv_r
            gy[:, base - m] = sqrt2 * np.imag(fy) * inv_r
            gz[:, base - m] = sqrt2 * np.imag(fz) * inv_r

    z_mm = np.full(n_pts, 1.0 / math.sqrt(4.0 * math.pi) + 0j, dtype=np.complex128)
    dx_mm, dy_mm, dz_mm = (np.zeros(n_pts, dtype=np.complex128) for _ in range(3))
    for m in range(order + 1):
        if m > 0:
            fac = math.sqrt((2 * m + 1) / (2.0 * m))
            oz, odx, ody, odz = z_mm, dx_mm, dy_mm, dz_mm
            z_mm = fac * z_xy * oz
            dx_mm = fac * (oz + z_xy * odx)
            dy_mm = fac * (1j * oz + z_xy * ody)
            dz_mm = fac * (z_xy * odz)
        _store(m, m, z_mm, dx_mm, dy_mm, dz_mm)
        p2, dx2, dy2, dz2 = z_mm, dx_mm, dy_mm, dz_mm
        if m + 1 <= order:
            f1 = math.sqrt(2 * m + 3)
            p1, dx1, dy1, dz1 = (
                f1 * z * p2,
                f1 * z * dx2,
                f1 * z * dy2,
                f1 * (p2 + z * dz2),
            )
            _store(m + 1, m, p1, dx1, dy1, dz1)
            for ell in range(m + 2, order + 1):
                denom = ell * ell - m * m
                c1 = math.sqrt((4 * ell * ell - 1) / denom)
                c2 = math.sqrt(
                    ((2 * ell + 1) * ((ell - 1) ** 2 - m * m))
                    / ((2 * ell - 3) * denom)
                )
                pl = c1 * z * p1 - c2 * r2 * p2
                dxl = c1 * z * dx1 - c2 * (2.0 * x * p2 + r2 * dx2)
                dyl = c1 * z * dy1 - c2 * (2.0 * y * p2 + r2 * dy2)
                dzl = c1 * (p1 + z * dz1) - c2 * (2.0 * z * p2 + r2 * dz2)
                _store(ell, m, pl, dxl, dyl, dzl)
                p2, dx2, dy2, dz2, p1, dx1, dy1, dz1 = (
                    p1,
                    dx1,
                    dy1,
                    dz1,
                    pl,
                    dxl,
                    dyl,
                    dzl,
                )
    return val, np.stack([gx, gy, gz], axis=-1)


def eval_bbq_regular_basis(
    xyz: np.ndarray,
    radius: float,
    order: int,
    *,
    family: KernelFamily = "laplace",
    param: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate regular local-ball PDE basis inside ``B(c, radius)``."""
    f_val, f_grad = eval_solid_harmonics_and_grad(xyz, radius, order)
    if family in ("laplace", "stokeslet"):
        return f_val, f_grad
    r = np.linalg.norm(np.asarray(xyz, dtype=np.float64), axis=-1)
    safe_r = np.where(r > 1e-30, r, 1.0)
    rho, z, z_r = safe_r / float(radius), param * safe_r, param * float(radius)
    out = np.empty_like(f_val)
    is_yuk = family == "yukawa"
    dfact, pow_zr, rho_pow = 1.0, 1.0, np.ones_like(rho)
    for ell in range(order + 1):
        if ell > 0:
            dfact *= 2 * ell + 1
            pow_zr *= z_r
            rho_pow = rho_pow * rho
        scale = float(special.spherical_in(ell, z_r)) if is_yuk else (pow_zr / dfact)
        bess = (
            special.spherical_in(ell, z) if is_yuk else special.spherical_jn(ell, z)
        )
        lim0 = (pow_zr / dfact) / max(scale, 1e-300) if is_yuk else 1.0
        ratio = np.where(
            r > 1e-8 * radius, (bess / max(scale, 1e-300)) / rho_pow, lim0
        )
        out[:, ell * ell : (ell + 1) ** 2] = (
            ratio[:, None] * f_val[:, ell * ell : (ell + 1) ** 2]
        )
    return out, None


def eval_bbq_outgoing_and_grad(
    xyz: np.ndarray,
    radius: float,
    order: int,
    *,
    family: KernelFamily = "laplace",
    param: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate singular outgoing local-ball harmonics and exact gradients."""
    pts = np.asarray(xyz, dtype=np.float64)
    f_val, f_grad = eval_solid_harmonics_and_grad(pts, radius, order)
    r2 = np.sum(pts * pts, axis=-1)
    r = np.sqrt(np.maximum(r2, 1e-30))
    inv_r = 1.0 / float(radius)

    if family in ("laplace", "stokeslet"):
        out, grad = np.empty_like(f_val), np.empty_like(f_grad)
        r_over_r = float(radius) / r
        y_over_r2 = pts / np.maximum(r2, 1e-30)[:, None]
        pow_base, r2_rat = r_over_r.copy(), r_over_r * r_over_r
        for ell in range(order + 1):
            i0, i1 = ell * ell, (ell + 1) ** 2
            scale = (pow_base * (inv_r / (2 * ell + 1)))[:, None]
            out[:, i0:i1] = scale * f_val[:, i0:i1]
            grad[:, i0:i1, :] = scale[:, :, None] * (
                f_grad[:, i0:i1, :]
                - (2 * ell + 1) * f_val[:, i0:i1, None] * y_over_r2[:, None, :]
            )
            pow_base = pow_base * r2_rat
        return out, grad

    is_yuk = family == "yukawa"
    dt = np.float64 if is_yuk else np.complex128
    out, grad = np.empty(f_val.shape, dtype=dt), np.empty(f_grad.shape, dtype=dt)
    u_dir, z, z_r = pts / r[:, None], param * r, param * float(radius)
    rad_all = [
        special.spherical_kn(ell, z)
        if is_yuk
        else (special.spherical_jn(ell, z) + 1j * special.spherical_yn(ell, z))
        for ell in range(order + 2)
    ]
    dfact, pow_zr, inv_rho_pow, inv_rho = (
        1.0,
        1.0,
        np.ones_like(r),
        float(radius) / r,
    )
    for ell in range(order + 1):
        if ell > 0:
            dfact *= 2 * ell + 1
            pow_zr *= z_r
            inv_rho_pow = inv_rho_pow * inv_rho
        i0, i1 = ell * ell, (ell + 1) ** 2
        scale = (
            (2.0 * param / math.pi) * float(special.spherical_in(ell, z_r))
            if is_yuk
            else (1j * param * (pow_zr / dfact))
        )
        q_l = scale * rad_all[ell] * inv_rho_pow
        qp_l = -scale * param * rad_all[ell + 1] * inv_rho_pow
        out[:, i0:i1] = q_l[:, None] * f_val[:, i0:i1]
        grad[:, i0:i1, :] = (
            q_l[:, None, None] * f_grad[:, i0:i1, :]
            + (qp_l[:, None] * f_val[:, i0:i1])[:, :, None] * u_dir[:, None, :]
        )
    return out, grad


@dataclass(frozen=True)
class LocalBallExpansion:
    """Precomputed local-ball PDE expansion for :math:`O(1)` target evaluation."""

    center: np.ndarray
    radius: float
    order: int
    spec: BBQKernelSpec
    coeffs: np.ndarray

    @property
    def n_modes(self) -> int:
        """Number of scalar spherical modes ``(order + 1) ** 2``."""
        return (self.order + 1) * (self.order + 1)

    def evaluate(self, targets: np.ndarray) -> np.ndarray:
        """Evaluate the local-ball potential at arbitrary targets inside the ball."""
        t_pts = np.asarray(targets, dtype=np.float64)
        if t_pts.ndim == 1:
            t_pts = t_pts[None, :]
        xmc = t_pts - self.center[None, :]
        if self.spec.is_stokeslet:
            b_val, b_grad = eval_solid_harmonics_and_grad(
                xmc, self.radius, self.order
            )
            h_val = b_val @ self.coeffs[:, :3]
            h_grad = np.einsum("mnd,nk->mdk", b_grad, self.coeffs)
            return 0.5 * (
                h_val
                + h_grad[:, :, 3]
                - np.einsum("mb,mab->ma", xmc, h_grad[:, :, :3])
            )
        b_val, _ = eval_bbq_regular_basis(
            xmc,
            self.radius,
            self.order,
            family=self.spec.family,
            param=self.spec.param,
        )
        return b_val @ self.coeffs
