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
    """Evaluate pole-free Cartesian regular solid harmonics and gradients.

    Computes normalized real regular solid harmonics
    :math:`R_\\ell^m(x) = (|x|/R)^\\ell S_\\ell^m(\\hat{x})` for
    :math:`0 \\le \\ell \\le p`, :math:`-\\ell \\le m \\le \\ell` (total
    :math:`(p + 1)^2` modes) together with their exact Cartesian gradients
    :math:`\\nabla_x R_\\ell^m(x)` via pure polynomial recurrence without
    polar singularities.

    Parameters
    ----------
    xyz:
        Displacement coordinates :math:`x - c` of shape ``(N, 3)``.
    radius:
        Ball scaling radius :math:`R > 0`.
    order:
        Maximum spherical harmonic degree :math:`p \\ge 0`.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``(val, grad)`` of shapes ``(N, (p+1)^2)`` and ``(N, (p+1)^2, 3)``.
    """
    pts = np.asarray(xyz, dtype=np.float64)
    inv_r = 1.0 / float(radius)
    x = pts[:, 0] * inv_r
    y = pts[:, 1] * inv_r
    z = pts[:, 2] * inv_r
    r2 = x * x + y * y + z * z
    n_pts = len(x)
    n_modes = (order + 1) * (order + 1)

    val = np.empty((n_pts, n_modes), dtype=np.float64)
    gx = np.empty((n_pts, n_modes), dtype=np.float64)
    gy = np.empty((n_pts, n_modes), dtype=np.float64)
    gz = np.empty((n_pts, n_modes), dtype=np.float64)

    sqrt2 = math.sqrt(2.0)
    z_xy = x + 1j * y
    c0 = 1.0 / math.sqrt(4.0 * math.pi)

    def _store(
        ell: int,
        m_idx: int,
        f: np.ndarray,
        fx: np.ndarray,
        fy: np.ndarray,
        fz: np.ndarray,
    ) -> None:
        base = ell * ell + ell
        if m_idx == 0:
            val[:, base] = np.real(f)
            gx[:, base] = np.real(fx) * inv_r
            gy[:, base] = np.real(fy) * inv_r
            gz[:, base] = np.real(fz) * inv_r
        else:
            val[:, base + m_idx] = sqrt2 * np.real(f)
            gx[:, base + m_idx] = sqrt2 * np.real(fx) * inv_r
            gy[:, base + m_idx] = sqrt2 * np.real(fy) * inv_r
            gz[:, base + m_idx] = sqrt2 * np.real(fz) * inv_r
            val[:, base - m_idx] = sqrt2 * np.imag(f)
            gx[:, base - m_idx] = sqrt2 * np.imag(fx) * inv_r
            gy[:, base - m_idx] = sqrt2 * np.imag(fy) * inv_r
            gz[:, base - m_idx] = sqrt2 * np.imag(fz) * inv_r

    z_mm = np.full(n_pts, c0 + 0j, dtype=np.complex128)
    dx_mm = np.zeros(n_pts, dtype=np.complex128)
    dy_mm = np.zeros(n_pts, dtype=np.complex128)
    dz_mm = np.zeros(n_pts, dtype=np.complex128)

    for m_idx in range(order + 1):
        if m_idx > 0:
            fac = math.sqrt((2 * m_idx + 1) / (2.0 * m_idx))
            oz, odx, ody, odz = z_mm, dx_mm, dy_mm, dz_mm
            z_mm = fac * z_xy * oz
            dx_mm = fac * (oz + z_xy * odx)
            dy_mm = fac * (1j * oz + z_xy * ody)
            dz_mm = fac * (z_xy * odz)
        _store(m_idx, m_idx, z_mm, dx_mm, dy_mm, dz_mm)
        p2, dx2, dy2, dz2 = z_mm, dx_mm, dy_mm, dz_mm
        if m_idx + 1 <= order:
            f1 = math.sqrt(2 * m_idx + 3)
            p1 = f1 * z * p2
            dx1 = f1 * z * dx2
            dy1 = f1 * z * dy2
            dz1 = f1 * (p2 + z * dz2)
            _store(m_idx + 1, m_idx, p1, dx1, dy1, dz1)
            for ell in range(m_idx + 2, order + 1):
                c1 = math.sqrt((4 * ell * ell - 1) / (ell * ell - m_idx * m_idx))
                c2 = math.sqrt(
                    ((2 * ell + 1) * ((ell - 1) * (ell - 1) - m_idx * m_idx))
                    / ((2 * ell - 3) * (ell * ell - m_idx * m_idx))
                )
                pl = c1 * z * p1 - c2 * r2 * p2
                dxl = c1 * z * dx1 - c2 * (2.0 * x * p2 + r2 * dx2)
                dyl = c1 * z * dy1 - c2 * (2.0 * y * p2 + r2 * dy2)
                dzl = c1 * (p1 + z * dz1) - c2 * (2.0 * z * p2 + r2 * dz2)
                _store(ell, m_idx, pl, dxl, dyl, dzl)
                p2, dx2, dy2, dz2 = p1, dx1, dy1, dz1
                p1, dx1, dy1, dz1 = pl, dxl, dyl, dzl

    return val, np.stack([gx, gy, gz], axis=-1)


def eval_bbq_regular_basis(
    xyz: np.ndarray,
    radius: float,
    order: int,
    *,
    family: KernelFamily = "laplace",
    param: float = 0.0,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate regular local-ball PDE basis inside ``B(c, radius)``.

    Returns ``(basis, grad_basis)`` where ``grad_basis`` is populated for
    Laplace and Stokeslet (used by the exact 4-Laplace velocity formula).
    """
    f_val, f_grad = eval_solid_harmonics_and_grad(xyz, radius, order)
    if family in ("laplace", "stokeslet"):
        return f_val, f_grad

    pts = np.asarray(xyz, dtype=np.float64)
    r = np.linalg.norm(pts, axis=-1)
    safe_r = np.where(r > 1e-30, r, 1.0)
    rho = safe_r / float(radius)
    out = np.empty_like(f_val)
    z = param * safe_r
    z_r = param * float(radius)

    if family == "yukawa":
        dfact = 1.0
        pow_zr = 1.0
        rho_pow = np.ones_like(rho)
        for ell in range(order + 1):
            if ell > 0:
                dfact *= 2 * ell + 1
                pow_zr *= z_r
                rho_pow = rho_pow * rho
            i0, i1 = ell * ell, (ell + 1) * (ell + 1)
            scale = float(special.spherical_in(ell, z_r))
            il_val = special.spherical_in(ell, z)
            lim0 = (pow_zr / dfact) / max(scale, 1e-300)
            ratio = np.where(
                r > 1e-8 * radius,
                (il_val / max(scale, 1e-300)) / rho_pow,
                lim0,
            )
            out[:, i0:i1] = ratio[:, None] * f_val[:, i0:i1]
        return out, None

    # Helmholtz: scale by (k R)^l / (2l + 1)!! to stay nonzero for all k R
    dfact = 1.0
    pow_zr = 1.0
    rho_pow = np.ones_like(rho)
    for ell in range(order + 1):
        if ell > 0:
            dfact *= 2 * ell + 1
            pow_zr *= z_r
            rho_pow = rho_pow * rho
        i0, i1 = ell * ell, (ell + 1) * (ell + 1)
        scale = pow_zr / dfact
        jl_val = special.spherical_jn(ell, z)
        ratio = np.where(
            r > 1e-8 * radius,
            (jl_val / max(scale, 1e-300)) / rho_pow,
            1.0,
        )
        out[:, i0:i1] = ratio[:, None] * f_val[:, i0:i1]
    return out, None


def eval_bbq_outgoing_and_grad(
    xyz: np.ndarray,
    radius: float,
    order: int,
    *,
    family: KernelFamily = "laplace",
    param: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate singular outgoing local-ball harmonics and exact gradients.

    Satisfies the exact addition theorem for :math:`|x - c| < |y - c|`:

    .. math::

        G(x - y) = \\sum_{\\ell=0}^{\\infty} \\sum_{m=-\\ell}^{\\ell}
                   \\Phi_{\\ell m}^{\\mathrm{reg}}(x - c)\\,
                   \\Phi_{\\ell m}^{\\mathrm{out}}(y - c).
    """
    pts = np.asarray(xyz, dtype=np.float64)
    f_val, f_grad = eval_solid_harmonics_and_grad(pts, radius, order)
    r2 = np.sum(pts * pts, axis=-1)
    r = np.sqrt(np.maximum(r2, 1e-30))
    inv_r = 1.0 / float(radius)

    if family in ("laplace", "stokeslet"):
        out = np.empty_like(f_val)
        grad = np.empty_like(f_grad)
        r_over_r = float(radius) / r
        y_over_r2 = pts / np.maximum(r2, 1e-30)[:, None]
        pow_base = r_over_r.copy()
        r2_over_r2 = r_over_r * r_over_r
        for ell in range(order + 1):
            i0, i1 = ell * ell, (ell + 1) * (ell + 1)
            scale = (pow_base * (inv_r / (2 * ell + 1)))[:, None]
            out[:, i0:i1] = scale * f_val[:, i0:i1]
            grad[:, i0:i1, :] = scale[:, :, None] * (
                f_grad[:, i0:i1, :]
                - (2 * ell + 1) * f_val[:, i0:i1, None] * y_over_r2[:, None, :]
            )
            pow_base = pow_base * r2_over_r2
        return out, grad

    rho = r * inv_r
    u_dir = pts / r[:, None]
    z = param * r
    z_r = param * float(radius)

    if family == "yukawa":
        out = np.empty_like(f_val)
        grad = np.empty_like(f_grad)
        kn_all = [special.spherical_kn(ell, z) for ell in range(order + 2)]
        pref = 2.0 * param / math.pi
        inv_rho_pow = np.ones_like(rho)
        inv_rho = 1.0 / rho
        for ell in range(order + 1):
            if ell > 0:
                inv_rho_pow = inv_rho_pow * inv_rho
            i0, i1 = ell * ell, (ell + 1) * (ell + 1)
            scale = pref * float(special.spherical_in(ell, z_r))
            q_l = scale * kn_all[ell] * inv_rho_pow
            qp_l = -scale * param * kn_all[ell + 1] * inv_rho_pow
            out[:, i0:i1] = q_l[:, None] * f_val[:, i0:i1]
            grad[:, i0:i1, :] = (
                q_l[:, None, None] * f_grad[:, i0:i1, :]
                + (qp_l[:, None] * f_val[:, i0:i1])[:, :, None]
                * u_dir[:, None, :]
            )
        return out, grad

    # Helmholtz (complex)
    out_c = np.empty(f_val.shape, dtype=np.complex128)
    grad_c = np.empty(f_grad.shape, dtype=np.complex128)
    hn_all = [
        special.spherical_jn(ell, z) + 1j * special.spherical_yn(ell, z)
        for ell in range(order + 2)
    ]
    dfact = 1.0
    pow_zr = 1.0
    inv_rho_pow = np.ones_like(rho)
    inv_rho = 1.0 / rho
    for ell in range(order + 1):
        if ell > 0:
            dfact *= 2 * ell + 1
            pow_zr *= z_r
            inv_rho_pow = inv_rho_pow * inv_rho
        i0, i1 = ell * ell, (ell + 1) * (ell + 1)
        scale_c = 1j * param * (pow_zr / dfact)
        q_l = scale_c * hn_all[ell] * inv_rho_pow
        qp_l = -scale_c * param * hn_all[ell + 1] * inv_rho_pow
        out_c[:, i0:i1] = q_l[:, None] * f_val[:, i0:i1]
        grad_c[:, i0:i1, :] = (
            q_l[:, None, None] * f_grad[:, i0:i1, :]
            + (qp_l[:, None] * f_val[:, i0:i1])[:, :, None]
            * u_dir[:, None, :]
        )
    return out_c, grad_c


@dataclass(frozen=True)
class LocalBallExpansion:
    """Precomputed local-ball PDE expansion for :math:`O(1)` target evaluation.

    Stores the :math:`(p + 1)^2` expansion coefficients (or 4 scalar harmonic
    expansions for the 3D Stokeslet) around ``center`` of validity radius
    ``radius``.  Any target :math:`x \\in B(\\text{center}, \\text{radius})`
    is evaluated in :math:`O((p + 1)^2)` FLOPs with zero quadrature.
    """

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
        """Evaluate the local-ball potential at arbitrary targets inside the ball.

        Parameters
        ----------
        targets:
            Target coordinates of shape ``(M, 3)``.

        Returns
        -------
        np.ndarray
            Scalar potential of shape ``(M,)`` or 3D Stokeslet velocity of
            shape ``(M, 3)``.
        """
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
