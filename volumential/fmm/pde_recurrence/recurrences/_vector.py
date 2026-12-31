# SPDX-License-Identifier: MIT
"""Vector PDE recurrences, unified dispatcher, grid P2M/L2P, and conditioning."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import leggauss

from volumential.fmm.pde_recurrence.recurrences import _scalar as _sc
from volumential.fmm.pde_recurrence.symmetry import detect_pde_symmetry


_Arr = np.ndarray

@dataclass(frozen=True)
class StokesBasisEvaluation:
    """Evaluated Stokes velocity, pressure, and optional stress/traction."""

    velocity: _Arr
    pressure: _Arr
    stress: _Arr | None = None
    traction: _Arr | None = None

def _eval_stokes_nd(
    dim: int, pts: _Arr, order: int, *, viscosity: float = 1.0,
    radius: float | None = None, return_stress: bool = False,
    normals: _Arr | None = None,
) -> StokesBasisEvaluation:
    """Unified 2D Goursat / 3D Lamb Stokes velocity, pressure, and traction."""
    p, mu = int(order), float(viscosity)
    if p < 0 or mu <= 0.0:
        raise ValueError(f"Invalid order={order!r} or viscosity={viscosity!r}")
    xa, r_sc = _sc._as_points(pts, dim), _sc._default_radius(dim, radius)
    n_pts, r2 = xa.shape[0], np.sum(xa * xa, axis=1)
    phi, gphi = _sc._eval_laplace_nd(dim, xa, p + 1, radius=r_sc, return_grad=True)
    assert isinstance(phi, _Arr) and isinstance(gphi, _Arr)
    need_h, hphi = return_stress or (normals is not None), None
    if need_h:
        hphi = np.empty((n_pts, phi.shape[1], dim, dim))
        for i in range(dim):
            for j in range(i, dim):
                dp = tuple((k == i) + (k == j) for k in range(dim))
                hphi[:, :, i, j] = hphi[:, :, j, i] = _sc._eval_laplace_nd(
                    dim, xa, p + 1, radius=r_sc, deriv=dp)
    n_irr = 2 * (p + 1) if dim == 2 else (p + 2) ** 2 - 1
    u_l, q_l = [gphi[:, 1 : 1 + n_irr] * r_sc], [np.zeros((n_pts, n_irr))]
    gu_l = [hphi[:, 1 : 1 + n_irr] * r_sc] if hphi is not None else []
    if dim == 3 and p >= 1:
        n_tor, e3 = (p + 1) ** 2 - 1, np.eye(3)
        gc = gphi[:, 1 : 1 + n_tor]
        xbc = np.broadcast_to(xa[:, None], gc.shape)
        u_l.append(np.cross(xbc, gc, axis=-1))
        q_l.append(np.zeros((n_pts, n_tor)))
        if hphi is not None:
            gu_l.append(np.stack([
                np.cross(np.broadcast_to(e3[j][None, None], gc.shape), gc, axis=-1)
                + np.cross(xbc, hphi[:, 1 : 1 + n_tor, :, j], axis=-1)
                for j in range(3)], axis=-1))
    q0 = mu * (1 / math.sqrt(math.pi) if dim == 2 else math.sqrt(3 / (4 * math.pi)))
    u_l.append(np.zeros((n_pts, 1, dim)))
    q_l.append(np.full((n_pts, 1), q0))
    if need_h:
        gu_l.append(np.zeros((n_pts, 1, dim, dim)))
    sc, eye_d = 1.0 / r_sc, np.eye(dim)
    for n in range(1, p):
        sl = _sc._harmonic_slice(dim, n)
        al, be = (((n + 2) / (4 * n * (n + 1)), -0.5 / (n + 1)) if dim == 2
                  else ((n + 3) / (2 * (n + 1) * (2 * n + 3)),
                        -n / ((n + 1) * (2 * n + 3))))
        pn, gpn = phi[:, sl], gphi[:, sl]
        u_l.append(sc * (
            al * r2[:, None, None] * gpn + be * pn[:, :, None] * xa[:, None]))
        q_l.append((sc * mu) * pn)
        if hphi is not None:
            gu_l.append(sc * (
                al * (2 * gpn[:, :, :, None] * xa[:, None, None]
                      + r2[:, None, None, None] * hphi[:, sl])
                + be * (pn[:, :, None, None] * eye_d
                        + xa[:, None, :, None] * gpn[:, :, None])))
    vel, pres, stress, traction = (
        np.concatenate(u_l, 1), np.concatenate(q_l, 1), None, None)
    if need_h:
        gu = np.concatenate(gu_l, 1)
        stress = mu * (gu + np.swapaxes(gu, -1, -2))
        for i in range(dim):
            stress[:, :, i, i] -= pres
        if normals is not None:
            traction = np.einsum(
                "nmij,nj->nmi", stress, _sc._as_points(normals, dim))
    return StokesBasisEvaluation(
        vel, pres, stress if return_stress else None, traction)

eval_stokes_2d = _sc._bind_fn(_eval_stokes_nd, "eval_stokes_2d", "2D Stokes.", 2)
eval_stokes_3d = _sc._bind_fn(_eval_stokes_nd, "eval_stokes_3d", "3D Stokes.", 3)

def eval_navier_3d(
    pts: _Arr, order: int, *, poisson_ratio: float = 0.25,
    radius: float | None = None,
) -> _Arr:
    """Evaluate 3D Navier linear elasticity Papkovich--Neuber / Lamb basis."""
    p, nu = int(order), float(poisson_ratio)
    if p < 0 or not (-1.0 < nu < 0.5):
        raise ValueError(f"Invalid order={order!r} or poisson_ratio={nu!r}")
    xyz, r_sc = _sc._as_points(pts, 3), _sc._default_radius(3, radius)
    r2 = np.sum(xyz * xyz, axis=1)
    phi, gphi = _sc._eval_laplace_nd(3, xyz, p + 1, radius=r_sc, return_grad=True)
    assert isinstance(phi, _Arr) and isinstance(gphi, _Arr)
    blks = [gphi[:, 1 : (p + 2) ** 2] * r_sc]
    if p >= 1:
        gc = gphi[:, 1 : (p + 1) ** 2]
        blks.extend((np.cross(np.broadcast_to(xyz[:, None], gc.shape), gc, axis=-1),
                     (xyz / r_sc)[:, None]))
    for n in range(1, p):
        sl, be = slice(n * n, (n + 1) ** 2), (
            6 * n + 2 - 4 * nu * (2 * n + 1)) / (n + 5 - 4 * nu)
        blks.append((1.0 / (r_sc * max(1.0, abs(be)))) * (
            -r2[:, None, None] * gphi[:, sl] + be * phi[:, sl, None] * xyz[:, None]))
    return np.concatenate(blks, axis=1)

def eval_maxwell_3d(
    pts: _Arr, order: int, k: float, *, radius: float | None = None
) -> _Arr:
    """Evaluate 3D time-harmonic Maxwell Debye regular vector wave basis."""
    p, kv = int(order), float(k)
    if p < 1 or kv < 0.0:
        raise ValueError(f"Invalid Maxwell order={order!r} or k={k!r}")
    xyz, r_sc = _sc._as_points(pts, 3), _sc._default_radius(3, radius)
    inv_r, r2, k2 = 1.0 / r_sc, np.sum(xyz * xyz, axis=1), kv * kv
    fn = _sc.reduced_spherical_bessel_j(p + 1, kv * np.sqrt(r2))
    rn = _sc._radial_l2_norms_bessel(
        3, p, "helmholtz", _sc._quantize_param(kv * r_sc))
    raw = _sc._laplace_3d_raw_cs(
        xyz[:, 0] * inv_r, xyz[:, 1] * inv_r, xyz[:, 2] * inv_r, p)
    gr_nz, mdeg = (_sc._laplace_3d_raw_grad(raw, p, inv_r)[:, 1:],
                   _sc._mode_degrees(3, p)[1:])
    df, ns = mdeg.astype(np.float64), np.arange(1, p + 1, dtype=np.int32)
    mw = np.sqrt((2 * df + 1) / (2 * math.pi * df * (df + 1))) / rn[mdeg]
    mw[ns * (ns + 1) - 1] *= math.sqrt(0.5)
    fn_m, fn1_m, den = fn[:, mdeg], fn[:, mdeg + 1], 2.0 * df[None] + 3.0
    m_m = (-(fn_m * mw[None]))[:, :, None] * np.cross(
        np.broadcast_to(xyz[:, None], gr_nz.shape), gr_nz, axis=-1)
    cg = (df[None] + 1.0) * fn_m - (k2 * r2[:, None] / den) * fn1_m
    cx = (df[None] * k2 / den) * fn1_m
    n_m = (cg[:, :, None] * gr_nz + (cx * raw[:, 1:])[:, :, None] * xyz[:, None]) * (
        r_sc * mw[None, :, None])
    return np.concatenate([m_m, n_m], axis=1)

def eval_pde_recurrence_basis(
    pts: _Arr, order: int, pde: Any, *, dim: int | None = None,
    radius: float | None = None, return_grad: bool = False,
    equilibrate: bool = False, **kwargs: Any,
) -> Any:
    """Evaluate the appropriate :math:`L^2(B^d)` recurrence basis for *pde*."""
    sym = detect_pde_symmetry(pde, dim=dim, **kwargs)
    if not sym.has_recurrence:
        raise ValueError(f"PDE has no recurrence ({sym.reason}); use Legendre.")
    if sym.family == "stokes":
        return _eval_stokes_nd(
            sym.dim, pts, order, viscosity=sym.viscosity or 1.0, radius=radius)
    if sym.family == "navier":
        return eval_navier_3d(
            pts, order, poisson_ratio=0.25 if sym.poisson_ratio is None
            else sym.poisson_ratio, radius=radius)
    if sym.family == "maxwell":
        return eval_maxwell_3d(
            pts, order, 1.0 if sym.k is None else sym.k, radius=radius)

    def _iso(x_i: _Arr, r_i: float | None, eq: bool = False) -> Any:
        """Evaluate isotropic scalar basis for *sym*."""
        kw = {"radius": r_i, "return_grad": return_grad, "equilibrate": eq}
        if sym.family == "polyharmonic":
            return _sc.eval_polyharmonic(
                x_i, order, dim=sym.dim,
                polyharmonic_order=sym.polyharmonic_order or 2, **kw)
        if sym.family == "multi_helmholtz":
            assert isinstance(sym.effective_wavenumber, tuple)
            return _sc.eval_multi_helmholtz(
                x_i, order, sym.effective_wavenumber, dim=sym.dim, **kw)
        prm = (sym.k or 0.0) if sym.family == "helmholtz" else (sym.kappa or 0.0)
        return _sc._eval_scalar_iso(sym.family, sym.dim, x_i, order, prm, **kw)

    return (_iso(pts, radius, equilibrate)
            if sym.affine_matrix is None and sym.drift_vector is None
            else _sc._apply_affine_and_gauge(
                pts, sym, _iso, radius=radius, return_grad=return_grad,
                equilibrate=equilibrate))

@dataclass(frozen=True)
class GridP2ML2POperators:
    """Volume-grid ``P2M`` and ``L2P`` operators on a :math:`q^d` GL grid."""

    p2m: _Arr
    l2p: _Arr
    nodes: _Arr
    weights: _Arr
    dim: int
    order: int
    q_order: int

def build_grid_p2m_l2p(
    pde: Any, order: int, q_order: int, *, dim: int = 3,
    half_extent: float = 1.0, radius: float | None = None, **kwargs: Any,
) -> GridP2ML2POperators:
    """Build volume-grid ``P2M`` and ``L2P`` matrices on a :math:`q^d` GL grid."""
    q, h = int(q_order), float(half_extent)
    if q < 1 or h <= 0.0 or dim not in (2, 3):
        raise ValueError(f"Invalid grid args: q={q!r}, h={h!r}, dim={dim!r}")
    t1, w1 = leggauss(q)
    x1, w1s = h * t1, h * w1
    nodes = np.column_stack(
        [g.ravel() for g in np.meshgrid(*([x1] * dim), indexing="ij")])
    w2 = np.multiply.outer(w1s, w1s)
    wts = (w2 if dim == 2 else np.multiply.outer(w2, w1s)).ravel()
    r_sc = math.sqrt(float(dim)) * h if radius is None else float(radius)
    l2p = eval_pde_recurrence_basis(
        nodes, order, pde, dim=dim, radius=r_sc, **kwargs)
    if not isinstance(l2p, _Arr) or l2p.ndim != 2:
        raise TypeError("build_grid_p2m_l2p expects a scalar PDE family.")
    c = np.ascontiguousarray
    return GridP2ML2POperators(
        c(l2p.T * wts[None], np.float64), c(l2p, np.float64),
        c(nodes, np.float64), c(wts, np.float64), dim, int(order), q)

@dataclass(frozen=True)
class ConditioningReport:
    """Numerical conditioning audit of a recurrence basis on cube and ball."""

    family: str
    dim: int
    order: int
    n_modes: int
    cond_ball: float
    cond_ball_equilibrated: float
    cond_cube: float
    cond_cube_equilibrated: float

def _sample_unit_ball_quadrature(dim: int, order: int) -> tuple[_Arr, _Arr]:
    """Generate a deterministic high-order quadrature rule on the unit ball."""
    p = int(order)
    tr, wr = leggauss(max(p + 6, 12))
    r, w_rad = 0.5 * (tr + 1.0), 0.5 * wr * (0.5 * (tr + 1.0)) ** (dim - 1)
    if dim == 2:
        nth = max(2 * p + 6, 24)
        rr, tt = np.meshgrid(
            r, np.linspace(0.0, 2.0 * math.pi, nth, endpoint=False), indexing="ij")
        w2 = np.broadcast_to(w_rad[:, None] * (2.0 * math.pi / nth), rr.shape)
        return np.column_stack([(rr * np.cos(tt)).ravel(),
                                (rr * np.sin(tt)).ravel()]), w2.ravel()
    n_mu, n_phi = max(p + 4, 10), max(2 * p + 4, 20)
    mu, w_mu = leggauss(n_mu)
    phi, sh = np.linspace(0.0, 2.0 * math.pi, n_phi, endpoint=False), (
        r.size, n_mu, n_phi)
    rs = r[:, None, None] * np.sqrt(np.maximum(1.0 - mu * mu, 0.0))[None, :, None]
    pts = np.column_stack([
        (rs * np.cos(phi)[None, None]).ravel(),
        (rs * np.sin(phi)[None, None]).ravel(),
        np.broadcast_to(r[:, None, None] * mu[None, :, None], sh).ravel()])
    wts = np.broadcast_to(
        w_rad[:, None, None] * w_mu[None, :, None] * (2.0 * math.pi / n_phi), sh
    ).ravel()
    return pts, wts

def _weighted_cond_pair(mat: _Arr, weights: _Arr) -> tuple[float, float]:
    """Return ``(raw_cond, equilibrated_cond)`` for weighted basis matrix *mat*."""
    wm = mat * np.sqrt(np.maximum(weights, 0.0))[:, None]
    sv = np.linalg.svd(wm, compute_uv=False)
    se = np.linalg.svd(_sc._column_equilibrate(wm)[0], compute_uv=False)
    return (float(sv[0] / sv[-1]) if (sv.size and sv[-1] > 0.0) else float("inf"),
            float(se[0] / se[-1]) if (se.size and se[-1] > 0.0) else float("inf"))

def measure_basis_conditioning(
    pde: Any, order: int, *, dim: int = 3, radius: float | None = None, **kwargs: Any
) -> ConditioningReport:
    """Measure weighted :math:`L^2` condition numbers on ball and cube."""
    sym = detect_pde_symmetry(pde, dim=dim, **kwargs)
    r_sc, p = _sc._default_radius(sym.dim, radius), int(order)
    bu, bwu = _sample_unit_ball_quadrature(sym.dim, p)
    vb = eval_pde_recurrence_basis(bu * r_sc, p, sym, radius=r_sc)
    assert isinstance(vb, _Arr) and vb.ndim == 2
    cb, cbe = _weighted_cond_pair(vb, bwu * (r_sc**sym.dim))
    q_c = min(max(p + 3, 8), 24 if sym.dim == 3 else 48)
    grid = build_grid_p2m_l2p(sym, p, q_c, dim=sym.dim, half_extent=1.0, radius=r_sc)
    cc, cce = _weighted_cond_pair(grid.l2p, grid.weights)
    return ConditioningReport(
        sym.family, sym.dim, p, int(vb.shape[1]), cb, cbe, cc, cce)
