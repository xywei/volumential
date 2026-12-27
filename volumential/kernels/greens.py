# SPDX-License-Identifier: MIT
"""Analytical 2D/3D free-space Green's function and direct evaluators.

Consolidates vectorized NumPy/SciPy single-layer, double-layer, radial-
derivative, vector Stokes/Navier tensor, and 3D Legendre addition-theorem
evaluators shared across FMM, BBQ, target-specific, and BIE multigrid solvers.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import (
    hankel1,
    kn,
    kv,
    spherical_in,
    spherical_jn,
    spherical_kn,
    spherical_yn,
)


_INV_2PI: float = 1.0 / (2.0 * math.pi)
_INV_4PI: float = 1.0 / (4.0 * math.pi)


def eval_scalar_sl_greens(
    diff: np.ndarray,
    *,
    dim: int,
    family: str,
    param: complex | float = 0.0,
    aniso_metric_inv: np.ndarray | None = None,
    aniso_prefactor: float | None = None,
    diag_tol_sq: float = 1e-28,
) -> np.ndarray:
    """Evaluate 2D/3D scalar single-layer Green's kernel :math:`G(x - y)`.

    Parameters
    ----------
    diff:
        Displacement array ``x - y`` of shape ``(..., dim)``.
    dim:
        Spatial dimension (``2`` or ``3``).
    family:
        Kernel family: ``'laplace'``, ``'yukawa'``, ``'helmholtz'``, or
        (in 3D) ``'anisotropic_diffusion'``.
    param:
        Screening parameter ``kappa`` (Yukawa) or wavenumber ``k`` (Helmholtz).
    aniso_metric_inv:
        Inverse diffusion tensor :math:`A^{-1}` of shape ``(3, 3)`` for
        ``family='anisotropic_diffusion'``.
    aniso_prefactor:
        Prefactor :math:`1/(4\\pi\\sqrt{\\det A})` for anisotropic diffusion.
    diag_tol_sq:
        Squared-distance threshold below which diagonal entries evaluate to 0.
    """
    r2 = np.sum(diff * diff, axis=-1)
    nz = r2 > diag_tol_sq
    r = np.sqrt(np.where(nz, r2, 1.0))

    if dim == 3:
        if family == "anisotropic_diffusion":
            assert aniso_metric_inv is not None and aniso_prefactor is not None
            quad = np.einsum("...i,ij,...j->...", diff, aniso_metric_inv, diff)
            q_nz = quad > diag_tol_sq
            return np.where(
                q_nz,
                aniso_prefactor / np.sqrt(np.where(q_nz, quad, 1.0)),
                0.0,
            )
        base = np.where(nz, _INV_4PI / r, 0.0)
        if family == "laplace":
            return base
        if family == "yukawa":
            return base * np.exp(-float(np.real(param)) * r)
        if family == "helmholtz":
            return base * np.exp(1j * param * r)
        raise ValueError(f"Unsupported 3D scalar Green's family: {family!r}")

    if dim == 2:
        if family == "laplace":
            return np.where(nz, -np.log(r) * _INV_2PI, 0.0)
        if family == "yukawa":
            return np.where(nz, kn(0, float(np.real(param)) * r) * _INV_2PI, 0.0)
        if family == "helmholtz":
            return np.where(nz, 0.25j * hankel1(0, param * r), 0.0 + 0.0j)
        raise ValueError(f"Unsupported 2D scalar Green's family: {family!r}")

    raise ValueError(f"Unsupported spatial dimension dim={dim!r}")


def eval_scalar_dl_grad_y(
    diff: np.ndarray,
    *,
    dim: int,
    family: str,
    param: complex | float = 0.0,
    aniso_metric_inv: np.ndarray | None = None,
    aniso_prefactor: float | None = None,
    diag_tol_sq: float = 1e-28,
) -> np.ndarray:
    """Evaluate dipole gradient :math:`\\nabla_y G(\\mathbf{x}-\\mathbf{y})`."""
    r2 = np.sum(diff * diff, axis=-1)
    nz = r2 > diag_tol_sq
    safe_r2 = np.where(nz, r2, 1.0)
    r = np.sqrt(safe_r2)

    if dim == 3:
        if family == "anisotropic_diffusion":
            assert aniso_metric_inv is not None and aniso_prefactor is not None
            quad = np.einsum("...i,ij,...j->...", diff, aniso_metric_inv, diff)
            q_nz = quad > diag_tol_sq
            safe_q = np.where(q_nz, quad, 1.0)
            fac = np.where(
                q_nz, aniso_prefactor / (safe_q * np.sqrt(safe_q)), 0.0
            )
            return diff * fac[..., None]
        base = np.where(nz, _INV_4PI / (r * safe_r2), 0.0)
        if family == "laplace":
            fac = base
        elif family == "yukawa":
            kr = float(np.real(param)) * r
            fac = base * (1.0 + kr) * np.exp(-kr)
        elif family == "helmholtz":
            kr = param * r
            fac = base * (1.0 - 1j * kr) * np.exp(1j * kr)
        else:
            raise ValueError(
                f"Unsupported 3D scalar Green's family: {family!r}"
            )
        return diff * fac[..., None]

    if dim == 2:
        if family == "laplace":
            fac = np.where(nz, _INV_2PI / safe_r2, 0.0)
        elif family == "yukawa":
            kap = float(np.real(param))
            kr = np.where(nz, kap * r, 1.0)
            fac = np.where(nz, kap * kn(1, kr) * _INV_2PI / r, 0.0)
        elif family == "helmholtz":
            kr = np.where(nz, param * r, 1.0)
            fac = np.where(nz, 0.25j * param * hankel1(1, kr) / r, 0.0 + 0.0j)
        else:
            raise ValueError(
                f"Unsupported 2D scalar Green's family: {family!r}"
            )
        return diff * fac[..., None]

    raise ValueError(f"Unsupported spatial dimension dim={dim!r}")


def eval_vector_sl_greens_3d(
    diff: np.ndarray,
    *,
    family: str,
    mu: float = 1.0,
    nu: float = 0.3,
    diag_tol_sq: float = 1e-28,
) -> np.ndarray:
    """Evaluate the 3D Stokeslet or Navier Kelvinlet :math:`3 \\times 3` tensor.

    Parameters
    ----------
    diff:
        Displacement array ``x - y`` of shape ``(..., 3)``.
    family:
        ``'stokes'`` or ``'navier_elasticity'``.
    mu:
        Dynamic viscosity (Stokes) or shear modulus (Navier elasticity).
    nu:
        Poisson ratio for Navier linear elasticity.
    diag_tol_sq:
        Squared-distance threshold below which diagonal entries evaluate to 0.
    """
    d = np.asarray(diff, dtype=np.float64)
    r2 = np.sum(d * d, axis=-1)
    nz = r2 > diag_tol_sq
    sr2 = np.where(nz, r2, 1.0)
    ir = np.where(nz, 1.0 / np.sqrt(sr2), 0.0)
    ir3 = ir / sr2
    rr = d[..., :, None] * d[..., None, :]
    eye3 = np.eye(3, dtype=np.float64)
    if family == "stokes":
        pref = 1.0 / (8.0 * math.pi * float(mu))
        return pref * (ir[..., None, None] * eye3 + rr * ir3[..., None, None])
    if family == "navier_elasticity":
        pref = 1.0 / (16.0 * math.pi * float(mu) * (1.0 - float(nu)))
        kap = 3.0 - 4.0 * float(nu)
        return pref * (
            (kap * ir)[..., None, None] * eye3 + rr * ir3[..., None, None]
        )
    raise ValueError(f"Unsupported 3D vector Green's family: {family!r}")


def eval_vector_dl_tensor_3d(
    diff: np.ndarray,
    *,
    family: str,
    nu: float = 0.3,
    diag_tol_sq: float = 1e-28,
) -> np.ndarray:
    """Evaluate dipole-separated 3D vector DL tensor :math:`\\mathcal{D}_{ija}`."""
    d = np.asarray(diff, dtype=np.float64)
    r2 = np.sum(d * d, axis=-1)
    nz = r2 > diag_tol_sq
    sr2 = np.where(nz, r2, 1.0)
    ir = np.where(nz, 1.0 / np.sqrt(sr2), 0.0)
    ir3 = ir / sr2
    ir5 = ir3 / sr2
    r_ija = (
        d[..., :, None, None]
        * d[..., None, :, None]
        * d[..., None, None, :]
    )
    if family == "stokes":
        return (3.0 * _INV_4PI) * r_ija * ir5[..., None, None, None]
    if family == "navier_elasticity":
        om = 1.0 - float(nu)
        om2 = 1.0 - 2.0 * float(nu)
        pref = 1.0 / (8.0 * math.pi * om)
        eye3 = np.eye(3, dtype=np.float64)
        term_d1 = eye3[:, :, None] * d[..., None, None, :]
        term_ia = eye3[:, None, :] * d[..., None, :, None]
        term_ja = eye3[None, :, :] * d[..., :, None, None]
        return pref * (
            3.0 * r_ija * ir5[..., None, None, None]
            + om2 * (term_d1 + term_ia - term_ja) * ir3[..., None, None, None]
        )
    raise ValueError(f"Unsupported 3D vector Green's family: {family!r}")


def eval_vector_dl_greens_3d(
    diff: np.ndarray,
    n_src: np.ndarray,
    *,
    family: str,
    nu: float = 0.3,
    diag_tol_sq: float = 1e-28,
) -> np.ndarray:
    """Evaluate 3D Stokes Stresslet or Navier traction double-layer tensor."""
    d = np.asarray(diff, dtype=np.float64)
    r2 = np.sum(d * d, axis=-1)
    nz = r2 > diag_tol_sq
    sr2 = np.where(nz, r2, 1.0)
    ir = np.where(nz, 1.0 / np.sqrt(sr2), 0.0)
    ir3 = ir / sr2
    ir5 = ir3 / sr2
    rdn = np.sum(d * n_src, axis=-1)
    rr = d[..., :, None] * d[..., None, :]
    if family == "stokes":
        fac = (3.0 * _INV_4PI) * rdn * ir5
        return rr * fac[..., None, None]
    if family == "navier_elasticity":
        om = 1.0 - float(nu)
        om2 = 1.0 - 2.0 * float(nu)
        pref = 1.0 / (8.0 * math.pi * om)
        eye3 = np.eye(3, dtype=np.float64)
        nr_asym = (
            n_src[..., :, None] * d[..., None, :]
            - d[..., :, None] * n_src[..., None, :]
        )
        return pref * (
            (om2 * rdn * ir3)[..., None, None] * eye3
            + (3.0 * rdn * ir5)[..., None, None] * rr
            + (om2 * ir3)[..., None, None] * nr_asym
        )
    raise ValueError(f"Unsupported 3D vector Green's family: {family!r}")


def eval_scalar_radial_derivatives(
    r2: np.ndarray,
    *,
    dim: int,
    family: str,
    kappa: float = 0.0,
    helmholtz_k: complex = 0.0j,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate radial derivative factors ``(a0, a1, a2, a3)`` for 2D/3D kernels.

    Satisfies ``G(r) = a0``, ``dG/dx_a = a1 * dx_a``,
    ``d2G/dx_a dx_b = a1 * delta_ab + a2 * dx_a dx_b``, and
    ``d3G/dx_a dx_b dx_c = a2 * (delta_ab dx_c + ...) + a3 * dx_a dx_b dx_c``
    for the unscaled FMM kernel convention (``log(r)`` / ``K_0(kr)`` /
    ``H_0^(1)(kr)`` in 2D and ``1/r`` / ``e^{-kr}/r`` / ``e^{ikr}/r`` in 3D).
    """
    mask = r2 > 0.0
    safe_r2 = np.where(mask, r2, 1.0)
    r = np.sqrt(safe_r2)
    inv_r = np.where(mask, 1.0 / r, 0.0)
    inv_r2 = inv_r * inv_r

    if dim == 2:
        if family == "laplace":
            a0 = np.where(mask, 0.5 * np.log(safe_r2), 0.0)
            a1 = inv_r2
            a2 = -2.0 * inv_r2 * inv_r2
            a3 = 8.0 * inv_r2 * inv_r2 * inv_r2
            return a0, a1, a2, a3
        if family == "yukawa":
            kr = kappa * r
            safe_kr = np.where(mask, kr, 1.0)
            k0 = np.where(mask, kv(0, safe_kr), 0.0)
            k1 = np.where(mask, kv(1, safe_kr), 0.0)
            k2 = k0 + np.where(mask, 2.0 / safe_kr * k1, 0.0)
            k3 = k1 + np.where(mask, 4.0 / safe_kr * k2, 0.0)
            return (
                k0,
                -kappa * k1 * inv_r,
                (kappa * kappa) * k2 * inv_r2,
                -(kappa**3) * k3 * inv_r2 * inv_r,
            )
        z = helmholtz_k * r
        safe_z = np.where(mask, z, 1.0 + 0.0j)
        h0 = np.where(mask, hankel1(0, safe_z), 0.0 + 0.0j)
        h1 = np.where(mask, hankel1(1, safe_z), 0.0 + 0.0j)
        h2 = np.where(mask, 2.0 / safe_z * h1 - h0, 0.0 + 0.0j)
        h3 = np.where(mask, 4.0 / safe_z * h2 - h1, 0.0 + 0.0j)
        return (
            h0,
            -helmholtz_k * h1 * inv_r,
            (helmholtz_k**2) * h2 * inv_r2,
            -(helmholtz_k**3) * h3 * inv_r2 * inv_r,
        )

    inv_r3 = inv_r2 * inv_r
    inv_r5 = inv_r3 * inv_r2
    inv_r7 = inv_r5 * inv_r2
    if family == "laplace":
        return inv_r, -inv_r3, 3.0 * inv_r5, -15.0 * inv_r7
    if family == "yukawa":
        w = kappa * r
        em = np.where(mask, np.exp(-w), 0.0)
        return (
            em * inv_r,
            -(1.0 + w) * em * inv_r3,
            (3.0 + 3.0 * w + w * w) * em * inv_r5,
            -(15.0 + 15.0 * w + 6.0 * w * w + w**3) * em * inv_r7,
        )
    w = -1j * helmholtz_k * r
    em = np.where(mask, np.exp(1j * helmholtz_k * r), 0.0 + 0.0j)
    return (
        em * inv_r,
        -(1.0 + w) * em * inv_r3,
        (3.0 + 3.0 * w + w * w) * em * inv_r5,
        -(15.0 + 15.0 * w + 6.0 * w * w + w**3) * em * inv_r7,
    )


def direct_scalar_eval_numpy(
    dim: int,
    src: np.ndarray,
    tgt: np.ndarray,
    q: np.ndarray | None,
    dip: np.ndarray | None,
    *,
    kernel: str,
    kappa: float,
    helmholtz_k: complex,
    scale: complex,
    pg: int,
    chunk: int = 128,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized NumPy/SciPy direct scalar summation for ``pg in {1, 2, 3}``."""
    is_cplx = kernel == "helmholtz"
    dt = np.complex128 if is_cplx else np.float64
    n_tgt = int(tgt.shape[1])
    if q is not None:
        nd = int(q.shape[0])
    else:
        assert dip is not None
        nd = int(dip.shape[0])
    n_hess = 3 if dim == 2 else 6
    pot = np.zeros((nd, n_tgt), dtype=dt)
    grad = np.zeros((nd, dim, n_tgt), dtype=dt) if pg >= 2 else None
    hess = np.zeros((nd, n_hess, n_tgt), dtype=dt) if pg == 3 else None
    sc = scale if is_cplx else float(scale.real)
    pairs = (
        ((0, 0), (0, 1), (1, 1))
        if dim == 2
        else ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
    )

    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        dx = tgt[0, i0:i1, None] - src[0, None, :]
        dy = tgt[1, i0:i1, None] - src[1, None, :]
        if dim == 2:
            r2 = dx * dx + dy * dy
            d_list: tuple[np.ndarray, ...] = (dx, dy)
        else:
            dz = tgt[2, i0:i1, None] - src[2, None, :]
            r2 = dx * dx + dy * dy + dz * dz
            d_list = (dx, dy, dz)

        a0, a1, a2, a3 = eval_scalar_radial_derivatives(
            r2, dim=dim, family=kernel, kappa=kappa, helmholtz_k=helmholtz_k
        )

        if q is not None:
            pot[:, i0:i1] += sc * (q @ a0.T)
            if grad is not None:
                for a in range(dim):
                    grad[:, a, i0:i1] += sc * (q @ (a1 * d_list[a]).T)
            if hess is not None:
                for h_i, (a, b) in enumerate(pairs):
                    mat = (a1 if a == b else 0.0) + a2 * d_list[a] * d_list[b]
                    hess[:, h_i, i0:i1] += sc * (q @ mat.T)
        if dip is not None:
            for b in range(dim):
                pot[:, i0:i1] -= sc * (dip[:, b, :] @ (a1 * d_list[b]).T)
            if grad is not None:
                for a in range(dim):
                    acc = np.zeros((nd, i1 - i0), dtype=dt)
                    for b in range(dim):
                        mat = (a1 if a == b else 0.0) + a2 * d_list[a] * d_list[b]
                        acc -= dip[:, b, :] @ mat.T
                    grad[:, a, i0:i1] += sc * acc
            if hess is not None:
                for h_i, (a, b) in enumerate(pairs):
                    acc = np.zeros((nd, i1 - i0), dtype=dt)
                    for c in range(dim):
                        t_a2 = (
                            (d_list[c] if a == b else 0.0)
                            + (d_list[b] if a == c else 0.0)
                            + (d_list[a] if b == c else 0.0)
                        )
                        mat = a2 * t_a2 + a3 * d_list[a] * d_list[b] * d_list[c]
                        acc -= dip[:, c, :] @ mat.T
                    hess[:, h_i, i0:i1] += sc * acc
    return pot, grad, hess


def eval_addition_theorem_layer_3d(
    targets: np.ndarray,
    centers: np.ndarray,
    sources: np.ndarray,
    src_normals: np.ndarray,
    src_weights: np.ndarray,
    *,
    family: str,
    param: float,
    beta_dl: complex | float,
    gamma_sl: complex | float,
    order: int,
    is_complex: bool = False,
) -> np.ndarray:
    """Pure-NumPy ``O(p)`` Legendre addition-theorem evaluator for 3D SL + DL."""
    a = targets - centers
    rx = np.linalg.norm(a, axis=-1)
    safe_rx = np.where(rx > 1e-15, rx, 1.0)
    a_hat = np.where(rx[:, None] > 1e-15, a / safe_rx[:, None], 0.0)

    b = sources[None, :, :] - centers[:, None, :]
    ry = np.linalg.norm(b, axis=-1)
    inv_ry = 1.0 / np.maximum(ry, 1e-30)
    b_hat = b * inv_ry[:, :, None]
    mu = np.clip(np.sum(a_hat[:, None, :] * b_hat, axis=-1), -1.0, 1.0)
    nu_b = np.sum(b_hat * src_normals[None, :, :], axis=-1)
    nu_perp = (
        np.sum(a_hat[:, None, :] * src_normals[None, :, :], axis=-1)
        - mu * nu_b
    )

    has_sl = abs(complex(gamma_sl)) > 0.0
    has_dl = abs(complex(beta_dl)) > 0.0
    use_cplx = is_complex or bool(np.iscomplexobj(src_weights))
    dt = np.complex128 if use_cplx else np.float64
    s_sl = np.zeros((len(targets), len(sources)), dtype=dt)
    s_dl = np.zeros((len(targets), len(sources)), dtype=dt)

    pl_m2 = np.zeros_like(mu)
    pl_m1 = np.ones_like(mu)
    dpl_m2 = np.zeros_like(mu)
    dpl_m1 = np.zeros_like(mu)

    if family == "laplace":
        rho = rx[:, None] * inv_ry
        rhol = np.ones_like(rho)
        for ell in range(order + 1):
            if ell == 0:
                pl = np.ones_like(mu)
                dpl = np.zeros_like(mu)
            elif ell == 1:
                pl = mu
                dpl = np.ones_like(mu)
            else:
                pl = (
                    (2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2
                ) / float(ell)
                dpl = (2 * ell - 1) * pl_m1 + dpl_m2
            if has_sl:
                s_sl += rhol * pl
            if has_dl:
                s_dl += rhol * (-(ell + 1) * nu_b * pl + nu_perp * dpl)
            rhol = rhol * rho
            pl_m2, pl_m1 = pl_m1, pl
            dpl_m2, dpl_m1 = dpl_m1, dpl
        bc = (
            complex(beta_dl)
            if dt == np.complex128
            else float(complex(beta_dl).real)
        )
        gc = (
            complex(gamma_sl)
            if dt == np.complex128
            else float(complex(gamma_sl).real)
        )
        k_mat = (_INV_4PI * inv_ry) * (gc * s_sl + bc * inv_ry * s_dl)
        return k_mat @ src_weights

    if family == "yukawa":
        kap = float(param)
        w = kap * ry
        inv_w = 1.0 / np.maximum(w, 1e-30)
        pref = kap / (2.0 * math.pi * math.pi)
        for ell in range(order + 1):
            if ell == 0:
                pl = np.ones_like(mu)
                dpl = np.zeros_like(mu)
            elif ell == 1:
                pl = mu
                dpl = np.ones_like(mu)
            else:
                pl = (
                    (2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2
                ) / float(ell)
                dpl = (2 * ell - 1) * pl_m1 + dpl_m2
            rg = pref * (2 * ell + 1) * spherical_in(ell, kap * rx)[:, None]
            kl = spherical_kn(ell, w)
            if has_sl:
                s_sl += rg * kl * pl
            if has_dl:
                dkl = -spherical_kn(ell + 1, w) + ell * inv_w * kl
                s_dl += rg * (
                    kap * dkl * nu_b * pl + inv_ry * kl * nu_perp * dpl
                )
            pl_m2, pl_m1 = pl_m1, pl
            dpl_m2, dpl_m1 = dpl_m1, dpl
        bc = (
            complex(beta_dl)
            if dt == np.complex128
            else float(complex(beta_dl).real)
        )
        gc = (
            complex(gamma_sl)
            if dt == np.complex128
            else float(complex(gamma_sl).real)
        )
        return (gc * s_sl + bc * s_dl) @ src_weights

    kv_val = float(param)
    w = kv_val * ry
    inv_w = 1.0 / np.maximum(w, 1e-30)
    pref = kv_val * _INV_4PI
    for ell in range(order + 1):
        if ell == 0:
            pl = np.ones_like(mu)
            dpl = np.zeros_like(mu)
        elif ell == 1:
            pl = mu
            dpl = np.ones_like(mu)
        else:
            pl = (
                (2 * ell - 1) * mu * pl_m1 - (ell - 1) * pl_m2
            ) / float(ell)
            dpl = (2 * ell - 1) * pl_m1 + dpl_m2
        rg = pref * (2 * ell + 1) * spherical_jn(ell, kv_val * rx)[:, None]
        jl = spherical_jn(ell, w)
        yl = spherical_yn(ell, w)
        ihl = -yl + 1j * jl
        if has_sl:
            s_sl += rg * ihl * pl
        if has_dl:
            djl = -spherical_jn(ell + 1, w) + ell * inv_w * jl
            dyl = -spherical_yn(ell + 1, w) + ell * inv_w * yl
            dihl = -dyl + 1j * djl
            s_dl += rg * (
                kv_val * dihl * nu_b * pl + inv_ry * ihl * nu_perp * dpl
            )
        pl_m2, pl_m1 = pl_m1, pl
        dpl_m2, dpl_m1 = dpl_m1, dpl
    return (complex(gamma_sl) * s_sl + complex(beta_dl) * s_dl) @ src_weights
