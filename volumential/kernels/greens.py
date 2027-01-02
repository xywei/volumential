# SPDX-License-Identifier: MIT
"""Analytical 2D/3D free-space Green's function and direct evaluators."""

from __future__ import annotations

import math

import numpy as np
from scipy import special as _sp


_INV_2PI, _INV_4PI = 1.0 / (2.0 * math.pi), 1.0 / (4.0 * math.pi)
_INV_8PI, _INV_16PI = 1.0 / (8.0 * math.pi), 1.0 / (16.0 * math.pi)

def _inv_r_powers(diff: np.ndarray, tol_sq: float):
    d = np.asarray(diff, dtype=np.float64)
    r2 = np.sum(d * d, axis=-1)
    nz = r2 > tol_sq
    sr2 = np.where(nz, r2, 1.0)
    ir = np.where(nz, 1.0 / np.sqrt(sr2), 0.0)
    ir3 = ir / sr2
    return d, nz, sr2, ir, ir3, ir3 / sr2

def _eval_scalar_greens(
    diff: np.ndarray, *, dim: int, family: str, param: complex | float = 0.0,
    aniso_metric_inv: np.ndarray | None = None,
    aniso_prefactor: float | None = None, diag_tol_sq: float = 1e-28,
    grad: bool = False,
) -> np.ndarray:
    if family == "anisotropic_diffusion":
        assert aniso_metric_inv is not None and aniso_prefactor is not None
        q = np.einsum("...i,ij,...j->...", diff, aniso_metric_inv, diff)
        qnz = q > diag_tol_sq
        sq = np.where(qnz, q, 1.0)
        rq = np.sqrt(sq)
        if dim == 3:
            ex = aniso_prefactor / (sq * rq if grad else rq)
        elif dim == 2 and not grad:
            ex = -_INV_2PI * np.log(rq) * aniso_prefactor
        elif dim == 1 and not grad:
            ex = -0.5 * rq * aniso_prefactor
        else:
            raise ValueError(f"Unsupported anisotropic dim={dim!r}, grad={grad}")
        val = np.where(qnz, ex, 0.0)
        return diff * val[..., None] if grad else val
    r2 = np.sum(diff * diff, axis=-1)
    nz = r2 > diag_tol_sq
    sr2 = np.where(nz, r2, 1.0)
    r = np.sqrt(sr2)
    if dim == 1 and not grad:
        r1 = np.abs(diff[..., 0])
        if family == "laplace":
            return -0.5 * r1
        if family == "yukawa":
            return (0.5 / (kap := float(np.real(param)))) * np.exp(-kap * r1)
        if family == "helmholtz":
            return (0.5j / param) * np.exp(1j * param * r1)
    if dim == 3:
        base = np.where(nz, _INV_4PI / (r * sr2 if grad else r), 0.0)
        if family == "laplace":
            val = base
        elif family == "yukawa":
            kr = float(np.real(param)) * r
            val = base * ((1.0 + kr) if grad else 1.0) * np.exp(-kr)
        elif family == "helmholtz":
            kr = param * r
            val = base * ((1.0 - 1j * kr) if grad else 1.0) * np.exp(1j * kr)
        else:
            raise ValueError(f"Unsupported 3D scalar Green's family: {family!r}")
        return diff * val[..., None] if grad else val
    if dim == 2:
        if family == "laplace":
            val = np.where(nz, (_INV_2PI / sr2) if grad else (-np.log(r) * _INV_2PI),
                           0.0)
        elif family in ("yukawa", "helmholtz"):
            yuk = family == "yukawa"
            p: float | complex = float(np.real(param)) if yuk else param
            kr = np.where(nz, p * r, 1.0) if grad else p * r
            fn, c0 = (_sp.kn, _INV_2PI) if yuk else (_sp.hankel1, 0.25j)
            ex = (p * fn(1, kr) * c0 / r) if grad else (fn(0, kr) * c0)
            val = np.where(nz, ex, 0.0 if yuk else 0.0j)
        else:
            raise ValueError(f"Unsupported 2D scalar Green's family: {family!r}")
        return diff * val[..., None] if grad else val
    raise ValueError(f"Unsupported spatial dimension dim={dim!r}")

def eval_scalar_sl_greens(
    diff: np.ndarray, *, dim: int, family: str, param: complex | float = 0.0,
    aniso_metric_inv: np.ndarray | None = None,
    aniso_prefactor: float | None = None, diag_tol_sq: float = 1e-28,
) -> np.ndarray:
    """Evaluate 2D/3D scalar single-layer Green's kernel :math:`G(x - y)`."""
    return _eval_scalar_greens(
        diff, dim=dim, family=family, param=param, diag_tol_sq=diag_tol_sq,
        aniso_metric_inv=aniso_metric_inv, aniso_prefactor=aniso_prefactor,
    )

def eval_scalar_dl_grad_y(
    diff: np.ndarray, *, dim: int, family: str, param: complex | float = 0.0,
    aniso_metric_inv: np.ndarray | None = None,
    aniso_prefactor: float | None = None, diag_tol_sq: float = 1e-28,
) -> np.ndarray:
    """Evaluate dipole gradient :math:`\\nabla_y G(\\mathbf{x}-\\mathbf{y})`."""
    return _eval_scalar_greens(
        diff, dim=dim, family=family, param=param, diag_tol_sq=diag_tol_sq,
        aniso_metric_inv=aniso_metric_inv, aniso_prefactor=aniso_prefactor,
        grad=True,
    )

def _eval_vector_sl_greens(
    diff: np.ndarray, dim: int, family: str, mu: float, nu: float, tol_sq: float,
) -> np.ndarray:
    d, nz, sr2, ir, ir3, _ = _inv_r_powers(diff, tol_sq)
    rr, eye = d[..., :, None] * d[..., None, :], np.eye(dim, dtype=np.float64)
    if family == "stokes":
        pref, kap = (_INV_4PI if dim == 2 else _INV_8PI) / float(mu), 1.0
    elif family == "navier_elasticity":
        om = 1.0 - float(nu)
        pref = (_INV_8PI if dim == 2 else _INV_16PI) / (float(mu) * om)
        kap = 3.0 - 4.0 * float(nu)
    else:
        raise ValueError(f"Unsupported {dim}D vector Green's family: {family!r}")
    if dim == 2:
        c_e = np.where(nz, -kap * np.log(np.sqrt(sr2)), 0.0)
        c_r = np.where(nz, 1.0 / sr2, 0.0)
    else:
        c_e, c_r = kap * ir, ir3
    return pref * (c_e[..., None, None] * eye + c_r[..., None, None] * rr)

def eval_vector_sl_greens_3d(
    diff: np.ndarray, *, family: str, mu: float = 1.0, nu: float = 0.3,
    diag_tol_sq: float = 1e-28,
) -> np.ndarray:
    """Evaluate the 3D Stokeslet or Navier Kelvinlet :math:`3 \\times 3` tensor."""
    return _eval_vector_sl_greens(diff, 3, family, mu, nu, diag_tol_sq)

def eval_vector_dl_tensor_3d(
    diff: np.ndarray, *, family: str, nu: float = 0.3, diag_tol_sq: float = 1e-28,
) -> np.ndarray:
    """Evaluate dipole-separated 3D vector DL tensor :math:`\\mathcal{D}_{ija}`."""
    d, _, _, _, ir3, ir5 = _inv_r_powers(diff, diag_tol_sq)
    t5 = (
        d[..., :, None, None] * d[..., None, :, None] * d[..., None, None, :]
        * ir5[..., None, None, None]
    )
    if family == "stokes":
        return (3.0 * _INV_4PI) * t5
    if family == "navier_elasticity":
        om, om2, e3 = 1.0 - float(nu), 1.0 - 2.0 * float(nu), np.eye(3)
        lin = (
            e3[:, :, None] * d[..., None, None, :]
            + e3[:, None, :] * d[..., None, :, None]
            - e3[None, :, :] * d[..., :, None, None]
        )
        return (_INV_8PI / om) * (3.0 * t5 + om2 * lin * ir3[..., None, None, None])
    raise ValueError(f"Unsupported 3D vector Green's family: {family!r}")

def eval_vector_dl_greens_3d(
    diff: np.ndarray, n_src: np.ndarray, *, family: str, nu: float = 0.3,
    diag_tol_sq: float = 1e-28,
) -> np.ndarray:
    """Evaluate 3D Stokes Stresslet or Navier traction double-layer tensor."""
    d, _, _, _, ir3, ir5 = _inv_r_powers(diff, diag_tol_sq)
    dn, rr = np.sum(d * n_src, axis=-1), d[..., :, None] * d[..., None, :]
    t1 = (dn * ir5)[..., None, None] * rr
    if family == "stokes":
        return (3.0 * _INV_4PI) * t1
    if family == "navier_elasticity":
        om, om2 = 1.0 - float(nu), 1.0 - 2.0 * float(nu)
        skew = (n_src[..., :, None] * d[..., None, :]
                - d[..., :, None] * n_src[..., None, :])
        return (_INV_8PI / om) * (
            3.0 * t1 + om2 * (dn * ir3)[..., None, None] * np.eye(3)
            + om2 * ir3[..., None, None] * skew
        )
    raise ValueError(f"Unsupported 3D vector Green's family: {family!r}")

def eval_scalar_radial_derivatives(
    r2: np.ndarray, *, dim: int, family: str, kappa: float = 0.0,
    helmholtz_k: complex = 0.0j,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate radial derivative factors ``(a0, a1, a2, a3)`` for 2D/3D kernels."""
    mask = r2 > 0.0
    sr2 = np.where(mask, r2, 1.0)
    r = np.sqrt(sr2)
    ir = np.where(mask, 1.0 / r, 0.0)
    ir2 = ir * ir
    if dim == 2:
        if family == "laplace":
            ir4 = ir2 * ir2
            a0 = np.where(mask, 0.5 * np.log(sr2), 0.0)
            return a0, ir2, -2 * ir4, 8 * ir4 * ir2
        yuk = family == "yukawa"
        p: float | complex = kappa if yuk else helmholtz_k
        z0: float | complex = 0.0 if yuk else 0.0j
        sz = np.where(mask, p * r, 1.0 + z0)
        fn, sgn = (_sp.kv, 1.0) if yuk else (_sp.hankel1, -1.0)
        f0, f1 = np.where(mask, fn(0, sz), z0), np.where(mask, fn(1, sz), z0)
        f2 = np.where(mask, 2.0 / sz * f1 + sgn * f0, z0)
        f3 = np.where(mask, 4.0 / sz * f2 + sgn * f1, z0)
        return f0, -p * f1 * ir, (p * p) * f2 * ir2, -(p**3) * f3 * ir2 * ir
    ir3, ir5, ir7 = ir2 * ir, ir2 * ir2 * ir, ir2 * ir2 * ir2 * ir
    if family == "laplace":
        return ir, -ir3, 3.0 * ir5, -15.0 * ir7
    w: np.ndarray = kappa * r if family == "yukawa" else (-1j * helmholtz_k) * r
    em = np.where(mask, np.exp(-w), 0.0 if family == "yukawa" else 0.0j)
    w2 = w * w
    return (
        em * ir, -(1 + w) * em * ir3, (3 + 3 * w + w2) * em * ir5,
        -(15 + 15 * w + 6 * w2 + w2 * w) * em * ir7,
    )

def _h2(a1, a2, dl, a: int, b: int):
    return (a1 if a == b else 0.0) + a2 * dl[a] * dl[b]

def _h3(a2, a3, dl, a: int, b: int, c: int):
    t2 = (dl[c] * (a == b)) + (dl[b] * (a == c)) + (dl[a] * (b == c))
    return a2 * t2 + a3 * dl[a] * dl[b] * dl[c]

def direct_scalar_eval_numpy(
    dim: int, src: np.ndarray, tgt: np.ndarray, q: np.ndarray | None,
    dip: np.ndarray | None, *, kernel: str, kappa: float, helmholtz_k: complex,
    scale: complex, pg: int, chunk: int = 128,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Vectorized NumPy/SciPy direct scalar summation for ``pg in {1, 2, 3}``."""
    cplx, n_tgt = kernel == "helmholtz", int(tgt.shape[1])
    dt = np.complex128 if cplx else np.float64
    src0 = q if q is not None else dip
    assert src0 is not None
    nd = int(src0.shape[0])
    pairs = tuple((a, b) for a in range(dim) for b in range(a, dim))
    pot = np.zeros((nd, n_tgt), dtype=dt)
    grad = np.zeros((nd, dim, n_tgt), dtype=dt) if pg >= 2 else None
    hess = np.zeros((nd, len(pairs), n_tgt), dtype=dt) if pg == 3 else None
    sc = scale if cplx else float(scale.real)
    for i0 in range(0, n_tgt, chunk):
        i1 = min(n_tgt, i0 + chunk)
        dl = tuple(tgt[a, i0:i1, None] - src[a, None, :] for a in range(dim))
        a0, a1, a2, a3 = eval_scalar_radial_derivatives(
            np.add.reduce([d * d for d in dl]), dim=dim, family=kernel,
            kappa=kappa, helmholtz_k=helmholtz_k,
        )
        if q is not None:
            pot[:, i0:i1] += sc * (q @ a0.T)
            if grad is not None:
                for a in range(dim):
                    grad[:, a, i0:i1] += sc * (q @ (a1 * dl[a]).T)
            if hess is not None:
                for hi, (a, b) in enumerate(pairs):
                    hess[:, hi, i0:i1] += sc * (q @ _h2(a1, a2, dl, a, b).T)
        if dip is not None:
            pot[:, i0:i1] -= sc * sum(dip[:, b] @ (a1 * dl[b]).T for b in range(dim))
            if grad is not None:
                for a in range(dim):
                    grad[:, a, i0:i1] -= sc * sum(
                        dip[:, b] @ _h2(a1, a2, dl, a, b).T for b in range(dim))
            if hess is not None:
                for hi, (a, b) in enumerate(pairs):
                    hess[:, hi, i0:i1] -= sc * sum(
                        dip[:, c] @ _h3(a2, a3, dl, a, b, c).T for c in range(dim))
    return pot, grad, hess

def eval_addition_theorem_layer_3d(
    targets: np.ndarray, centers: np.ndarray, sources: np.ndarray,
    src_normals: np.ndarray, src_weights: np.ndarray, *, family: str,
    param: float, beta_dl: complex | float, gamma_sl: complex | float,
    order: int, is_complex: bool = False,
) -> np.ndarray:
    """Pure-NumPy ``O(p)`` Legendre addition-theorem evaluator for 3D SL + DL."""
    a, b = targets - centers, sources[None, :, :] - centers[:, None, :]
    rx, ry = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    ah = np.where(rx[:, None] > 1e-15, a / np.where(rx > 1e-15, rx, 1.0)[:, None], 0)
    iry = 1.0 / np.maximum(ry, 1e-30)
    bh = b * iry[:, :, None]
    mu = np.clip(np.sum(ah[:, None, :] * bh, axis=-1), -1.0, 1.0)
    nb = np.sum(bh * src_normals[None, :, :], axis=-1)
    np_ = np.sum(ah[:, None, :] * src_normals[None, :, :], axis=-1) - mu * nb
    sl_on, dl_on = abs(complex(gamma_sl)) > 0.0, abs(complex(beta_dl)) > 0.0
    cplx = is_complex or family == "helmholtz" or bool(np.iscomplexobj(src_weights))
    dt, shp = (np.complex128 if cplx else np.float64), (len(targets), len(sources))
    s_sl, s_dl = np.zeros(shp, dtype=dt), np.zeros(shp, dtype=dt)
    z0, o1 = np.zeros_like(mu), np.ones_like(mu)
    pl2, pl1, dp2, dp1 = z0, o1, z0, z0
    rho, rhol, pv = rx[:, None] * iry, np.ones(shp), float(param)
    w, iw = pv * ry, 1.0 / np.maximum(pv * ry, 1e-30)
    pf = pv / (2.0 * math.pi**2) if family == "yukawa" else pv * _INV_4PI
    for ell in range(order + 1):
        pl, dpl = (
            (o1, z0) if ell == 0 else (mu, o1) if ell == 1 else
            (((2 * ell - 1) * mu * pl1 - (ell - 1) * pl2) / float(ell),
             (2 * ell - 1) * pl1 + dp2)
        )
        if family == "laplace":
            if sl_on:
                s_sl += rhol * pl
            if dl_on:
                s_dl += rhol * (-(ell + 1) * nb * pl + np_ * dpl)
            rhol = rhol * rho
        else:
            cl = pf * (2 * ell + 1)
            if family == "yukawa":
                rg = cl * _sp.spherical_in(ell, pv * rx)[:, None]
                rad = _sp.spherical_kn(ell, w)
                dr = (-_sp.spherical_kn(ell + 1, w) + ell * iw * rad) if dl_on else 0
            else:
                rg = cl * _sp.spherical_jn(ell, pv * rx)[:, None]
                rad = -_sp.spherical_yn(ell, w) + 1j * _sp.spherical_jn(ell, w)
                dr = (
                    _sp.spherical_yn(ell + 1, w) - 1j * _sp.spherical_jn(ell + 1, w)
                    + ell * iw * rad
                ) if dl_on else 0
            if sl_on:
                s_sl += rg * rad * pl
            if dl_on:
                s_dl += rg * (pv * dr * nb * pl + iry * rad * np_ * dpl)
        pl2, pl1, dp2, dp1 = pl1, pl, dp1, dpl
    cast = complex if dt == np.complex128 else (lambda v: float(complex(v).real))
    gc, bc = cast(gamma_sl), cast(beta_dl)
    out = gc * s_sl + (bc * iry * s_dl if family == "laplace" else bc * s_dl)
    return (((_INV_4PI * iry) * out) if family == "laplace" else out) @ src_weights
