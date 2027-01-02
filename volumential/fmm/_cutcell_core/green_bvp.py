# SPDX-License-Identifier: MIT
"""Unified Green-identity cut-cell particular solutions, volume & BVP solvers."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy import arange, asarray, atleast_2d, concatenate as cat, empty, where
from numpy.linalg import norm

from . import (
    agglomerated_ext as _ae,
    basis as _cb,
    greens as _cg,
    intrinsic_bie as _ib,
    quadrature as _cq,
)
from .domains import SmoothDomain3D


_a = np.ndarray
nz, nsum, vstack, zeros = np.nonzero, np.sum, np.vstack, np.zeros


def _rel_err(pred, ref) -> float:
    return float(np.max(np.abs(pred - ref)) / max(float(np.max(np.abs(ref))), 1e-30))

def _inv_laplacian_almansi_monomial(coeffs: _a) -> _a:
    deg = coeffs.shape[0] - 1
    tot, u = np.indices((deg + 1,) * 3).sum(0), zeros((deg + 3,) * 3, float)
    for d in range(deg + 1):
        if not np.any(p_d := where(tot == d, coeffs, 0.0)):
            continue
        mk, laps = d // 2, [p_d]
        for _ in range(mk):
            laps.append(_cb._laplacian_monomial(laps[-1]))
        hs = [np.zeros_like(p_d) for _ in range(mk + 1)]
        for k in range(mk, -1, -1):
            dh, ck, rhs = d - 2 * k, 1.0, laps[k].copy()
            for j in range(1, k + 1):
                ck *= 2 * j * (2 * dh + 2 * j + 1)
            for m in range(k + 1, mk + 1):
                t = hs[m]
                for _ in range(m):
                    t = _cb._mul_r2_same_shape(t)[: deg + 1, : deg + 1, : deg + 1]
                for _ in range(k):
                    t = _cb._laplacian_monomial(t)
                rhs = rhs - t
            hs[k] = hk = rhs / ck
            if np.any(hk):
                t = hk[: dh + 1, : dh + 1, : dh + 1].copy()
                for _ in range(k + 1):
                    t = _cb._mul_r2_same_shape(t)
                s0, s1, s2 = t.shape
                u[:s0, :s1, :s2] += t / (2 * (k + 1) * (2 * dh + 2 * k + 3))
    return u

def _normal_aligned_cauchy_monomial(coeffs: _a, lam_s: float) -> _a:
    deg = coeffs.shape[0] - 1
    n_lim, d1 = deg + (0 if abs(lam_s) == 0 else 44), deg + 1
    u = zeros((n_lim + 3, d1, d1), float)
    fn, lc = max(float(np.max(np.abs(coeffs))), 1e-30), max(abs(lam_s), 1.0)
    w = arange(2, d1, dtype=float) * arange(1, d1 - 1) if d1 > 2 else None
    last_n = deg + 2
    for n in range(n_lim + 1):
        rhs = coeffs[n].copy() if n <= deg else zeros((d1, d1), float)
        if n >= 2:
            un, lap = u[n], np.zeros_like(u[n])
            if w is not None:
                lap[:-2, :] += un[2:, :] * w[:, None]
                lap[:, :-2] += un[:, 2:] * w[None, :]
            rhs = rhs - lap - lam_s * un
        u[n + 2] = unx = rhs / float((n + 2) * (n + 1))
        last_n = n + 2
        if n > deg + 2 and max(
            float(np.max(np.abs(unx))), float(np.max(np.abs(u[n + 1])))
        ) * lc < 1e-18 * fn:
            break
    return u[: last_n + 1]

def _kernel_pde_lambda(kernel: str, k_or_kappa: float) -> float:
    k, p = kernel.lower(), float(k_or_kappa)
    if k == "laplace":
        return 0.0
    if k in ("yukawa", "helmholtz"):
        return -(p * p) if k == "yukawa" else p * p
    raise ValueError(f"unsupported kernel {kernel!r}")

@dataclass(frozen=True)
class ParticularSolution:
    """Exact polynomial particular solution ``L u_p = f`` on a 3D box."""

    monomial_coeffs: _a
    center: _a
    box_width: float
    kernel: str
    k_or_kappa: float
    regime: str
    rotation: _a

    def eval_value_and_grad(self, pts: _a) -> tuple[_a, _a]:
        """Evaluate ``u_p(x)`` and physical gradient ``grad u_p(x)`` at ``pts``."""
        p, ih = atleast_2d(asarray(pts, float)), 2.0 / float(self.box_width)
        val, gs = _cb._eval_monomial_3d_val_and_grad(
            self.monomial_coeffs, ((p - self.center[None]) @ self.rotation) * ih
        )
        return val, (gs * ih) @ self.rotation.T

    def precompute_axis_face_polys(
        self, axis: int, face_coord: float, side: int
    ) -> tuple[_a, _a] | None:
        """Return 2D ``(c_val, c_du_dn)`` face polynomials when axis-aligned."""
        if not np.allclose(self.rotation, np.eye(3), atol=1e-14):
            return None
        ih = 2.0 / float(self.box_width)
        sc = (float(face_coord) - float(self.center[axis])) * ih
        d_ax = self.monomial_coeffs.shape[axis]
        pc, dpc = sc ** arange(d_ax, dtype=float), zeros(d_ax, float)
        if d_ax > 1:
            dpc[1:] = arange(1, d_ax, dtype=float) * pc[:-1]
        return (
            np.tensordot(pc, mc := self.monomial_coeffs, ([0], [axis])),
            float(side) * ih * np.tensordot(dpc, mc, ([0], [axis])),
        )

    def eval_axis_face_val_and_du_dn(
        self, axis: int, c_val: _a, c_dn: _a, pts: _a
    ) -> tuple[_a, _a]:
        """Evaluate ``(u_p, du_p/dn)`` on an axis-aligned face via fast 2D BLAS."""
        oth, ih = [d for d in range(3) if d != axis], 2.0 / float(self.box_width)
        pu, pv = (
            np.vander((pts[:, oth[k]] - float(self.center[oth[k]])) * ih,
                      N=c_val.shape[k], increasing=True) for k in (0, 1)
        )
        return nsum((pu @ c_val) * pv, 1), nsum((pu @ c_dn) * pv, 1)

    def verify_pde_residual(
        self, source_monomial_coeffs: _a, n_probe: int = 64
    ) -> float:
        """Compute relative PDE residual ``||L u_p - f|| / ||f||`` on cube."""
        s = np.random.default_rng(1234).uniform(-0.9, 0.9, size=(n_probe, 3))
        hw = 0.5 * float(self.box_width)
        lam_s = _kernel_pde_lambda(self.kernel, self.k_or_kappa) * hw * hw
        lhs = (1.0 / (hw * hw)) * (
            _cb._eval_monomial_3d(_cb._laplacian_monomial(self.monomial_coeffs), s)
            + lam_s * _cb._eval_monomial_3d(self.monomial_coeffs, s)
        )
        return _rel_err(lhs, _cb._eval_monomial_3d(source_monomial_coeffs, s))

def polynomial_particular_solution(
    monomial_coeffs: _a, kernel: str = "laplace", k_or_kappa: float = 0.0, *,
    box_width: float = 1.0,
    center: _a | tuple[float, float, float] = (0.0, 0.0, 0.0),
    mode: str = "auto", rotation: _a | None = None,
) -> ParticularSolution:
    """Construct exact polynomial particular solution ``L u_p = f``."""
    kern, c_in = kernel.lower(), asarray(monomial_coeffs, float)
    c_ctr, h = asarray(center, float), float(box_width)
    hw, rot = 0.5 * h, np.eye(3) if rotation is None else asarray(rotation, float)
    lam_s, f_s = _kernel_pde_lambda(kern, k_or_kappa) * hw * hw, c_in * (hw * hw)
    def _mk(uc, reg):
        return ParticularSolution(uc, c_ctr.copy(), h, kern, float(k_or_kappa),
                                  reg, rot.copy())
    if mode == "normal_aligned":
        return _mk(_normal_aligned_cauchy_monomial(f_s, lam_s), "normal_aligned")
    if abs(lam_s) == 0.0:
        return _mk(_inv_laplacian_almansi_monomial(f_s), "laplace_almansi")
    if mode == "neumann" or (mode == "auto" and abs(float(k_or_kappa)) * h >= 6.0):
        uc, term = np.zeros_like(f_s), f_s / lam_s
        for _ in range((c_in.shape[0] - 1) // 2 + 1):
            uc, term = uc + term, -_cb._laplacian_monomial(term) / lam_s
            if not np.any(term):
                break
        return _mk(uc, "neumann")
    if abs(lam_s) <= 0.25 or mode == "laplace_dominant":
        terms, cur = [], _inv_laplacian_almansi_monomial(f_s)
        fn = max(float(np.max(np.abs(f_s))), 1e-30)
        for _ in range(12):
            terms.append(cur)
            if float(np.max(np.abs(cur))) * abs(lam_s) < 1e-17 * fn:
                break
            cur = -lam_s * _inv_laplacian_almansi_monomial(cur)
        uc = zeros((max(t.shape[0] for t in terms),) * 3, float)
        for t in terms:
            uc[: t.shape[0], : t.shape[1], : t.shape[2]] += t
        return _mk(uc, "laplace_dominant_series")
    return _mk(_normal_aligned_cauchy_monomial(f_s, lam_s), "normal_aligned")

@dataclass(frozen=True)
class CurvedCapLayerData:
    """Equivalent single/double layer data on the curved cap ``Gamma cap K``."""

    points: _a
    normals: _a
    weights: _a
    u_p: _a
    du_p_dn: _a

@dataclass(frozen=True)
class ExteriorCapResult:
    """Result of :func:`exterior_cap_green_correction`."""

    total_correction: _a
    flat_face_contribution: _a
    curved_cap_contribution: _a
    cap_layer_data: CurvedCapLayerData

def _choose_route(route: str, theta: float, switch_threshold: float) -> str:
    if route not in {"dual_switch", "interior", "exterior_cap"}:
        raise ValueError(f"unsupported route {route!r}")
    return route if route != "dual_switch" else (
        "interior" if theta < switch_threshold else "exterior_cap"
    )

def _eval_face_u_du(psol, axis, fp_fast, pts, nrm):
    if fp_fast is not None:
        return psol.eval_axis_face_val_and_du_dn(axis, fp_fast[0], fp_fast[1], pts)
    up, gp = psol.eval_value_and_grad(pts)
    return up, nsum(gp * nrm, 1)

def _normal_psol(mono, ctr, h, new_c, mn, kern, kp):
    rot = _cb._orthonormal_frame_from_normal(mn)
    cr = _cb._recenter_and_rotate_monomial(mono, ctr, 0.5 * h, new_c, 0.5 * h, rot)
    return polynomial_particular_solution(
        cr, kern, kp, box_width=h, center=new_c, mode="normal_aligned", rotation=rot
    )

def _ext_psol(mono, ctr, h, bq, kern, kp, pb):
    if 1.0 - bq.volume_fraction < 0.25 and bq.volume_fraction < 1.0:
        return _normal_psol(
            mono, ctr, h, bq.exterior_centroid, bq.mean_normal, kern, kp)
    return pb

def _eval_surface_batch_far(
    tgts, pts, nrm, wts, u_p, du_dn, kern, kp, *, u_tgt=None
):
    gm, dgd, dgl, dgr = _cg.eval_sl_dl_kernels(
        tgts[:, None] - pts[None], nrm[None], kern, kp, sign=-1.0
    )
    assert dgd is not None and dgl is not None and dgr is not None
    w_du, w_u = wts * du_dn, wts * u_p
    if u_tgt is None:
        return gm @ w_du - dgd @ w_u
    out = gm @ w_du - dgl @ w_u + u_tgt * (dgl @ wts)
    return out if kern.lower() == "laplace" else (out - dgr @ w_u)

def _accum_panel(
    acc, nt, ut, p_lo, p_hi, cut, base_pnw, eval_ud, use_sinh, kern, kp,
    *, alt_q=None, sinh_q=None, base_ud=None,
):
    pf, nf, wf = base_pnw
    f_far = (np.ones(len(nt), bool) if (not use_sinh and alt_q is None)
             else (_cb._box_dist(nt, p_lo[None], p_hi[None]) >= cut))
    if np.any(f_far):
        uf, duf = eval_ud(pf, nf) if base_ud is None else base_ud
        acc[f_far] += _eval_surface_batch_far(
            nt[f_far], pf, nf, wf, uf, duf, kern, kp, u_tgt=ut[f_far]
        )
    if not np.any(f_near := ~f_far):
        return
    if not use_sinh:
        po, no, wo = base_pnw if alt_q is None else alt_q()
        if len(wo):
            uo, duo = (base_ud if (alt_q is None and base_ud is not None)
                       else eval_ud(po, no))
            acc[f_near] += _eval_surface_batch_far(
                nt[f_near], po, no, wo, uo, duo, kern, kp, u_tgt=ut[f_near]
            )
    elif sinh_q is not None:
        for i in nz(f_near)[0]:
            pq, nq, wq = sinh_q(xt := nt[i])
            if len(wq):
                uq, duq = eval_ud(pq, nq)
                gv, _, dgl, dgr = _cg.eval_sl_dl_kernels(
                    xt[None] - pq, nq, kern, kp, sign=-1.0
                )
                assert dgl is not None and dgr is not None
                acc[i] += nsum(wq * (gv * duq - dgl * (uq - ut[i]) - dgr * uq))

def _eval_cut_region_green(
    tgts, bmin, bmax, h, domain, psol, bq, kern, kp, *, region_sign,
    quad_order, near_tol, sinh_n_per, fq_ord, cq_ord, use_flat_sinh, use_cap_sinh,
    cap_u=None, cap_du_in=None,
):
    ext = region_sign > 0.0
    faces = bq.ext_faces_by_side if ext else bq.in_faces_by_side
    fp_a = bq.ext_face_points if ext else bq.in_face_points
    fn_a = bq.ext_face_normals if ext else bq.in_face_normals
    fw_a = bq.ext_face_weights if ext else bq.in_face_weights
    csgn = -1.0 if ext else 1.0
    cn = csgn * bq.cap_normals
    if len(bq.cap_weights):
        if cap_u is None or cap_du_in is None:
            cu, cg = psol.eval_value_and_grad(bq.cap_points)
            cdu = nsum(cg * cn, 1)
        else:
            cu, cdu = cap_u, csgn * cap_du_in
    else:
        cu = cdu = empty(0, float)
    dt = np.complex128 if kern == "helmholtz" else np.float64
    f_out, c_out = zeros(len(tgts), dt), zeros(len(tgts), dt)
    far_m = _cb._box_dist(tgts, bmin[None], bmax[None]) >= near_tol * 3**0.5 * h
    if np.any(far_m):
        ft = tgts[far_m]
        if len(fw_a):
            fu, fg = psol.eval_value_and_grad(fp_a)
            f_out[far_m] = _eval_surface_batch_far(
                ft, fp_a, fn_a, fw_a, fu, nsum(fg * fn_a, 1), kern, kp
            )
        if len(bq.cap_weights):
            c_out[far_m] = _eval_surface_batch_far(
                ft, bq.cap_points, cn, bq.cap_weights, cu, cdu, kern, kp
            )
    if not len(near_i := nz(~far_m)[0]):
        return f_out, c_out
    nt = tgts[near_i]
    ut = psol.eval_value_and_grad(nt)[0]
    if rp := [p for p in (fp_a, bq.cap_points) if len(p)]:
        ar = vstack(rp)
        ut = where(_cb._box_dist(nt, ar.min(0)[None], ar.max(0)[None]) >= 0.05 * h,
                   0.0, ut)
    af, ac = zeros(len(near_i), dt), zeros(len(near_i), dt)
    for ax, side, pf, nf, wf in faces:
        fc = float(bmin[ax] if side < 0 else bmax[ax])
        fp = psol.precompute_axis_face_polys(ax, fc, side)
        _accum_panel(
            af, nt, ut, pf.min(0), pf.max(0), 0.65 * h, (pf, nf, wf),
            lambda p, n, a=ax, f=fp: _eval_face_u_du(psol, a, f, p, n),
            use_flat_sinh, kern, kp,
            alt_q=None if fq_ord == quad_order else (
                lambda a=ax, s=side: _cq._face_quadrature(
                    bmin, bmax, a, s, domain, region_sign, fq_ord)),
            sinh_q=lambda xt, a=ax, s=side: _cq._face_quadrature(
                bmin, bmax, a, s, domain, region_sign, fq_ord,
                target=xt, sinh_n_per=sinh_n_per),
        )
    if len(bq.cap_weights):
        def _cu(p, n):
            u, g = psol.eval_value_and_grad(p)
            return u, nsum(g * n, 1)
        def _cq_fn(xt=None):
            kw = {} if xt is None else {"target": xt, "sinh_n_per": sinh_n_per}
            p, n, w = _cq._curved_cap_quadrature(bmin, bmax, domain, cq_ord, **kw)
            return p, csgn * n, w
        _accum_panel(
            ac, nt, ut, bq.cap_points.min(0), bq.cap_points.max(0), 0.65 * h,
            (bq.cap_points, cn, bq.cap_weights), _cu, use_cap_sinh, kern, kp,
            alt_q=None if cq_ord == quad_order else _cq_fn,
            sinh_q=_cq_fn, base_ud=(cu, cdu),
        )
    f_out[near_i], c_out[near_i] = af, ac
    return f_out, c_out

def _full_box_green_potential(
    targets, box_center, box_width, psol, kernel, kp, *, quad_order=12,
    near_tol=1.5, sinh_n_per=12, flat_quad_order=None, use_flat_sinh=True,
):
    tgts, h = atleast_2d(asarray(targets, float)), float(box_width)
    bmin, bmax, kern = box_center - 0.5 * h, box_center + 0.5 * h, kernel.lower()
    dt = np.complex128 if kern == "helmholtz" else np.float64
    out = zeros(len(tgts), dt)
    if not len(tgts):
        return out
    n_f = max(quad_order, 16) if flat_quad_order is None else int(flat_quad_order)
    t, w = _cb._cached_leggauss(n_f)
    wf, fdata = np.outer(0.5 * h * w, 0.5 * h * w).ravel(), []
    for ax in range(3):
        oth = [d for d in range(3) if d != ax]
        uu, vv = np.meshgrid(0.5 * h * t + box_center[oth[0]],
                             0.5 * h * t + box_center[oth[1]], indexing="ij")
        for side, coord in ((-1, float(bmin[ax])), (1, float(bmax[ax]))):
            pf = _cq._assemble_3d_points(ax, coord, uu.ravel(), vv.ravel())
            nf = np.zeros_like(pf)
            nf[:, ax] = float(side)
            fp = psol.precompute_axis_face_polys(ax, coord, side)
            uf, duf = _eval_face_u_du(psol, ax, fp, pf, nf)
            fdata.append((ax, side, coord, fp, pf, nf, wf, uf, duf))
    far_m = _cb._box_dist(tgts, bmin[None], bmax[None]) >= near_tol * 3**0.5 * h
    if np.any(far_m):
        out[far_m] = _eval_surface_batch_far(
            tgts[far_m], vstack([d[4] for d in fdata]),
            vstack([d[5] for d in fdata]), cat([d[6] for d in fdata]),
            cat([d[7] for d in fdata]), cat([d[8] for d in fdata]), kern, kp,
        )
    if np.all(far_m):
        return out
    ni = nz(~far_m)[0]
    nt, acc = tgts[ni], zeros(len(ni), dt)
    ut = psol.eval_value_and_grad(nt)[0]
    for ax, side, fc, fp, pf, nf, wi, uf, duf in fdata:
        flo, fhi = bmin.copy(), bmax.copy()
        flo[ax] = fhi[ax] = fc
        _accum_panel(
            acc, nt, ut, flo, fhi, 0.55 * h, (pf, nf, wi),
            lambda p, n, a=ax, f=fp: _eval_face_u_du(psol, a, f, p, n),
            use_flat_sinh, kern, kp,
            sinh_q=lambda xt, a=ax, s=side: _cq._plain_face_quadrature_near(
                xt, bmin, bmax, a, s, quad_order, sinh_n_per=sinh_n_per
            ), base_ud=(uf, duf),
        )
    out[ni] = acc
    return out

def _prep_bq(box_center, box_width, domain, bq, qo, fqo, cqo):
    ctr, h = asarray(box_center, float), float(box_width)
    bq_u = bq or _cq.build_cutcell_boundary_quadrature(ctr, h, domain, quad_order=qo)
    return ctr, h, bq_u, int(qo if fqo is None else fqo), int(
        qo if cqo is None else cqo)

def exterior_cap_green_correction(
    targets: _a, box_center: _a | tuple[float, float, float], box_width: float,
    domain: SmoothDomain3D, particular_sol: ParticularSolution,
    kernel: str = "laplace", k_or_kappa: float = 0.0, *,
    boundary_quad: _cq.CutCellBoundaryQuadrature | None = None, quad_order: int = 12,
    near_tol: float = 1.5, sinh_n_per: int = 14, flat_quad_order: int | None = None,
    cap_quad_order: int | None = None, use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> ExteriorCapResult:
    """Compute exact exterior-cap Green subtraction ``-int_{K_ext} G f_tilde dy``."""
    kern, tgts = kernel.lower(), atleast_2d(asarray(targets, float))
    ctr, h, bq, fq, cq = _prep_bq(box_center, box_width, domain, boundary_quad,
                                  quad_order, flat_quad_order, cap_quad_order)
    if len(bq.cap_weights):
        cu, cg = particular_sol.eval_value_and_grad(bq.cap_points)
        cdu = nsum(cg * bq.cap_normals, 1)
    else:
        cu = cdu = empty(0, float)
    lay = CurvedCapLayerData(bq.cap_points, bq.cap_normals, bq.cap_weights, cu, cdu)
    fo, co = _eval_cut_region_green(
        tgts, ctr - 0.5 * h, ctr + 0.5 * h, h, domain, particular_sol, bq, kern,
        k_or_kappa, region_sign=+1.0, quad_order=quad_order, near_tol=near_tol,
        sinh_n_per=sinh_n_per, fq_ord=fq, cq_ord=cq, use_flat_sinh=use_flat_sinh,
        use_cap_sinh=use_cap_sinh, cap_u=cu, cap_du_in=cdu,
    )
    return ExteriorCapResult(-(fo + co), -fo, -co, lay)

def direct_interior_green_potential(
    targets: _a, box_center: _a | tuple[float, float, float], box_width: float,
    domain: SmoothDomain3D, monomial_coeffs: _a, kernel: str = "laplace",
    k_or_kappa: float = 0.0, *,
    boundary_quad: _cq.CutCellBoundaryQuadrature | None = None, quad_order: int = 12,
    near_tol: float = 1.5, sinh_n_per: int = 14, flat_quad_order: int | None = None,
    cap_quad_order: int | None = None, use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> _a:
    """Route 1: Direct interior Green potential on ``partial K_in``."""
    tgts, kern = atleast_2d(asarray(targets, float)), kernel.lower()
    ctr, h, bq, fq, cq = _prep_bq(box_center, box_width, domain, boundary_quad,
                                  quad_order, flat_quad_order, cap_quad_order)
    if bq.volume_fraction <= 0.0:
        return zeros(len(tgts), np.complex128 if kern == "helmholtz" else np.float64)
    psol = _normal_psol(monomial_coeffs, ctr, h, bq.interior_centroid,
                        bq.mean_normal, kern, k_or_kappa)
    fo, co = _eval_cut_region_green(
        tgts, ctr - 0.5 * h, ctr + 0.5 * h, h, domain, psol, bq, kern, k_or_kappa,
        region_sign=-1.0, quad_order=quad_order, near_tol=near_tol,
        sinh_n_per=sinh_n_per, fq_ord=fq, cq_ord=cq, use_flat_sinh=use_flat_sinh,
        use_cap_sinh=use_cap_sinh,
    )
    return fo + co

def cut_cell_volume_potential_dual_switch(
    targets: _a, box_center: _a | tuple[float, float, float], box_width: float,
    domain: SmoothDomain3D, monomial_coeffs: _a, kernel: str = "laplace",
    k_or_kappa: float = 0.0, *, route: str = "dual_switch",
    switch_threshold: float = 0.5,
    boundary_quad: _cq.CutCellBoundaryQuadrature | None = None, quad_order: int = 12,
    near_tol: float = 1.5, sinh_n_per: int = 14, flat_quad_order: int | None = None,
    cap_quad_order: int | None = None, use_flat_sinh: bool = True,
    use_cap_sinh: bool = True,
) -> tuple[_a, str, float]:
    """Evaluate cut-cell potential via Route 1, Route 2, or ``theta=0.5`` switch."""
    ctr, h, bq, _, _ = _prep_bq(box_center, box_width, domain, boundary_quad,
                                quad_order, flat_quad_order, cap_quad_order)
    th = bq.volume_fraction
    kw = {"boundary_quad": bq, "quad_order": quad_order, "near_tol": near_tol,
          "sinh_n_per": sinh_n_per, "flat_quad_order": flat_quad_order,
          "cap_quad_order": cap_quad_order, "use_flat_sinh": use_flat_sinh,
          "use_cap_sinh": use_cap_sinh}
    if _choose_route(route, th, switch_threshold) == "interior":
        return direct_interior_green_potential(
            targets, ctr, h, domain, monomial_coeffs, kernel, k_or_kappa, **kw
        ), "interior", th
    pb = polynomial_particular_solution(monomial_coeffs, kernel, k_or_kappa,
                                        box_width=h, center=ctr)
    full = _full_box_green_potential(
        targets, ctr, h, pb, kernel, k_or_kappa, quad_order=quad_order,
        near_tol=near_tol, sinh_n_per=sinh_n_per, flat_quad_order=flat_quad_order,
        use_flat_sinh=use_flat_sinh,
    )
    pe = _ext_psol(monomial_coeffs, ctr, h, bq, kernel, k_or_kappa, pb)
    ext = exterior_cap_green_correction(targets, ctr, h, domain, pe,
                                        kernel, k_or_kappa, **kw)
    return full + ext.total_correction, "exterior_cap", th

@dataclass(frozen=True)
class VolumePotentialResult3D:
    """Output of :func:`solve_cutcell_volume_potential_3d`."""

    potentials: _a
    box_width: float
    n_interior_boxes: int
    n_cut_boxes: int
    n_route1_boxes: int
    n_route2_boxes: int
    max_condition_number: float
    min_volume_fraction: float
    max_fit_residual: float = 0.0
    max_divergence_defect: float = 0.0

def _classify_grid_boxes(
    domain: SmoothDomain3D, n_per_axis: int, padding_fraction: float = 0.08, *,
    grid_offset=(0.0, 0.0, 0.0),
):
    pad = padding_fraction * float(np.max(domain.bbox_max - domain.bbox_min))
    dlo, dhi = domain.bbox_min - pad, domain.bbox_max + pad
    h, off = float(np.max(dhi - dlo)) / n_per_axis, asarray(grid_offset, float)
    if off.shape != (3,):
        raise ValueError(f"grid_offset must have shape (3,), got {off.shape}")
    ph = np.remainder(off, h)
    start = dlo + where((ph <= 1e-12 * h) | (ph >= (1 - 1e-12) * h), 0.0, ph - h)
    cnt = np.maximum(1, np.ceil((dhi - start) / h).astype(np.int64))
    axes = [start[d] + (arange(cnt[d], dtype=float) + 0.5) * h for d in range(3)]
    ctrs = np.stack([g.ravel() for g in np.meshgrid(*axes, indexing="ij")], 1)
    probe = _cb._grid_3d(np.linspace(-0.5 * h, 0.5 * h, 4))
    pall = (ctrs[:, None] + probe[None]).reshape(-1, 3)
    vall = domain.phi(pall).reshape(len(ctrs), -1)
    gall = norm(domain.grad_phi(pall), axis=1).reshape(len(ctrs), -1)
    margin = 1.15 * np.max(gall, 1) * (0.5 * math.sqrt(3) * h / 3.0)
    is_int, is_ext = np.max(vall, 1) < -margin, np.min(vall, 1) > margin
    return ctrs, h, is_int, ~(is_int | is_ext)

def _fit_monomial_on_interior_box_with_residual(box_c, box_w, source_fn, degree):
    s, w = _cb._gl_cube_3d(degree + 1)
    vals = source_fn(box_c[None] + (0.5 * box_w) * s)
    exps = _cb._total_degree_exponents(degree)
    vl = _cb._eval_orthonormal_legendre_3d(s, degree)
    lc, cl = vl.T @ (vals * w), zeros((degree + 1,) * 3, float)
    cl[exps[:, 0], exps[:, 1], exps[:, 2]] = lc
    return _cb._apply_mode3(_cb._legendre_to_monomial_1d(degree), cl), _rel_err(
        vl @ lc, vals)

def _fit_monomial_on_interior_box(box_center, box_width, source_fn, degree):
    return _fit_monomial_on_interior_box_with_residual(
        box_center, box_width, source_fn, degree
    )[0]

def _resolve_cutcell_quadrature_orders(
    domain, box_width, degree, quad_order, sinh_n_per, cut_centers=None
):
    bq, bs = max(int(degree) + 4, 12), 14
    if quad_order is not None and sinh_n_per is not None:
        return int(quad_order), int(sinh_n_per)
    h, params, cr = float(box_width), domain.geometry_params, 0.0
    if isinstance(rm := params.get("minor_radius"), int | float):
        rmin = max(float(rm), 1e-30)
        amp = abs(float(v)) if isinstance(
            v := params.get("wave_amp", 0.0), int | float) else 0.0
        nw = max(abs(int(v)) if isinstance(v := params.get(k, 0), int | float) else 0
                 for k in ("m", "n"))
        cr = (h / max(rmin - amp, 1e-6 * rmin)) * (1.0 + 0.25 * nw * amp / rmin)
    elif isinstance(rr := params.get("radius"), int | float):
        cr = h / max(float(rr), 1e-30)
    elif cut_centers is not None and len(cut_centers):
        sc = cut_centers[:: max(1, len(cut_centers) // 16)][:16]
        offs = _cb._grid_3d(asarray((-0.5, 0.5), float))
        nc = domain.outward_normal(sc)
        ncor = domain.outward_normal((sc[:, None] + h * offs[None]).reshape(-1, 3))
        cr = float(np.max(norm(ncor.reshape(len(sc), 8, 3) - nc[:, None], axis=2)))
    aq, as_ = (max(bq, 20), max(bs, 20)) if cr > 0.65 else (bq, bs)
    return (aq if quad_order is None else int(quad_order),
            as_ if sinh_n_per is None else int(sinh_n_per))

def _eval_point_sources_chunked(
    targets, src_pts, src_weights, kernel, k_or_kappa, *,
    tgt_chunk=128, src_chunk=16384,
):
    return _cg.eval_point_sources_chunked(
        targets, src_pts, src_weights, kernel, k_or_kappa, sign=-1.0,
        tgt_chunk=tgt_chunk, src_chunk=src_chunk,
    )

def _eval_full_boxes_fast(
    targets, box_centers, box_monos, box_psols, box_width, kernel, k_or_kappa, *,
    quad_order=12, near_tol=1.5, sinh_n_per=14, flat_quad_order=None,
    use_flat_sinh=True,
):
    kern, tgts = kernel.lower(), atleast_2d(asarray(targets, float))
    out = zeros(len(tgts), np.complex128 if kern == "helmholtz" else np.float64)
    if not len(tgts) or not len(box_centers):
        return out
    h = float(box_width)
    r_near = min(near_tol, 0.9) * math.sqrt(3) * h
    r_vfar, kh = max(4.2 * h, 1.35 * r_near), abs(float(k_or_kappa)) * h
    svf, wvf = _cb._gl_cube_3d(max(6, math.ceil(6 + 0.8 * kh)))
    smf, wmf = _cb._gl_cube_3d(max(10, min(quad_order, math.ceil(10 + 1.0 * kh))))
    wvf, wmf, rvf, rmf = (wvf * (0.5 * h) ** 3, wmf * (0.5 * h) ** 3,
                          0.5 * h * svf, 0.5 * h * smf)
    d_mat = _cb._box_dist(tgts[:, None], (box_centers - 0.5 * h)[None],
                          (box_centers + 0.5 * h)[None])
    if np.any(any_vf := np.any(d_mat >= r_vfar, 0)):
        vbi = nz(any_vf)[0]
        vfm = d_mat[:, vbi] >= r_vfar
        vfp = (box_centers[vbi, None] + rvf[None]).reshape(-1, 3)
        vfv = vstack([_cb._eval_monomial_3d(box_monos[bi], svf) * wvf
                      for bi in vbi]).reshape(-1)
        nq = len(wvf)
        if float(np.mean(vfm)) > 0.5:
            out += _cg.eval_point_sources_chunked(
                tgts, vfp, vfv, kern, k_or_kappa, sign=-1.0,
                src_chunk=2048, box_mask=vfm, n_per_box=nq,
            )
        else:
            for li in range(len(vbi)):
                if len(ti := nz(vfm[:, li])[0]):
                    out[ti] += _eval_point_sources_chunked(
                        tgts[ti], vfp[li * nq : (li + 1) * nq],
                        vfv[li * nq : (li + 1) * nq], kern, k_or_kappa,
                    )
    for bi in nz(np.any(mfm := (d_mat >= r_near) & (d_mat < r_vfar), 0))[0]:
        ti = nz(mfm[:, bi])[0]
        out[ti] += _eval_point_sources_chunked(
            tgts[ti], box_centers[bi][None] + rmf,
            _cb._eval_monomial_3d(box_monos[bi], smf) * wmf, kern, k_or_kappa,
        )
    for bi in nz(np.any(nm := d_mat < r_near, 0))[0]:
        ti = nz(nm[:, bi])[0]
        out[ti] += _full_box_green_potential(
            tgts[ti], box_centers[bi], h, box_psols[bi], kern, k_or_kappa,
            quad_order=quad_order, near_tol=near_tol, sinh_n_per=sinh_n_per,
            flat_quad_order=flat_quad_order, use_flat_sinh=use_flat_sinh,
        )
    return out

def _init_grid(dom, n_ax, goff, src_fn, deg, kern, kp, qo_in, so_in):
    ctrs, h, is_int, is_cut = _classify_grid_boxes(dom, n_ax, grid_offset=goff)
    int_c, cut_c = ctrs[is_int], ctrs[is_cut]
    qo, so = _resolve_cutcell_quadrature_orders(dom, h, deg, qo_in, so_in,
                                                cut_centers=cut_c)
    fc, fm, fp = [], [], []
    def _add(bc, cm=None):
        res = 0.0
        if cm is None:
            cm, res = _fit_monomial_on_interior_box_with_residual(bc, h, src_fn, deg)
        fc.append(bc)
        fm.append(cm)
        fp.append(pb := polynomial_particular_solution(cm, kern, kp, box_width=h,
                                                       center=bc))
        return res, pb
    mres = max((_add(bc)[0] for bc in int_c), default=0.0)
    return h, int_c, cut_c, qo, so, fc, fm, fp, _add, mres

def _warn_fit_res(mres: float, noise_floor: float, ctx: str = "") -> None:
    if mres > (rtol := max(5e-5, 10.0 * float(noise_floor))):
        warnings.warn(
            f"Source fit residual max_fit_residual={mres:.2e} > {rtol:.1e}{ctx}.",
            UserWarning, stacklevel=3,
        )

def solve_cutcell_volume_potential_3d(
    domain: SmoothDomain3D, source_fn: Callable[[_a], _a], targets: _a, *,
    n_per_axis: int = 8, degree: int = 8, kernel: str = "laplace",
    k_or_kappa: float = 0.0, route: str = "dual_switch",
    switch_threshold: float = 0.5, quad_order: int | None = None,
    near_tol: float = 1.5, sinh_n_per: int | None = None,
    cond_target: float = 200.0, flat_quad_order: int | None = None,
    cap_quad_order: int | None = None, use_flat_sinh: bool = True,
    use_cap_sinh: bool = True, extension_method: str = "legendre_agglomerated",
    grid_offset: tuple[float, float, float] | _a = (0.0, 0.0, 0.0),
    noise_floor: float = 0.0, extension_reg: str = "none",
    sobolev_order: float = 2.0, reg_lambda: float | None = None,
    max_ext_amp: float | None = 25.0,
) -> VolumePotentialResult3D:
    """End-to-end 3D cut-cell free-space volume potential solver."""
    if extension_method not in {"legendre_agglomerated", "naive_monomial"}:
        raise ValueError(f"unsupported extension_method {extension_method!r}")
    _choose_route(route, 0.5, switch_threshold)
    _ae._validate_extension_reg_args(extension_reg, noise_floor, sobolev_order,
                                     reg_lambda, max_ext_amp)
    tgts, kern = atleast_2d(asarray(targets, float)), kernel.lower()
    h, int_c, cut_c, qo, so, fc, fm, fp, add_box, mres = _init_grid(
        domain, n_per_axis, grid_offset, source_fn, degree, kern, k_or_kappa,
        quad_order, sinh_n_per,
    )
    tot = zeros(len(tgts), np.complex128 if kern == "helmholtz" else np.float64)
    mcond, mth, mdiv, ndef, nr1, nr2, nac, nfc = 0.0, 1.0, 0.0, 0, 0, 0, 0, 0
    for bc in cut_c:
        bq = _cq.build_cutcell_boundary_quadrature(bc, h, domain, quad_order=qo,
                                                   warn_on_defect=False)
        mdiv, ndef = max(mdiv, bq.divergence_defect), ndef + int(
            bq.divergence_defect > 1e-9)
        if (th := bq.volume_fraction) <= 1e-15:
            continue
        if th >= 1.0 - 1e-15:
            mres, nfc = max(mres, add_box(bc)[0]), nfc + 1
            continue
        nac, mth = nac + 1, min(mth, th)
        fit = (
            _ae.fit_naive_monomial_extension(bc, h, domain, source_fn, degree)
            if extension_method == "naive_monomial"
            else _ae.fit_legendre_agglomerated_extension(
                bc, h, domain, source_fn, degree, theta_est=th,
                cond_target=cond_target, interior_box_centers=int_c,
                noise_floor=noise_floor, extension_reg=extension_reg,
                sobolev_order=sobolev_order, reg_lambda=reg_lambda,
                max_ext_amp=max_ext_amp, interior_only_reg=True,
            )
        )
        mcond, mres = max(mcond, fit.condition_number), max(mres, fit.fit_residual)
        qkw = {"boundary_quad": bq, "quad_order": qo, "near_tol": near_tol,
               "sinh_n_per": so, "flat_quad_order": flat_quad_order,
               "cap_quad_order": cap_quad_order, "use_flat_sinh": use_flat_sinh,
               "use_cap_sinh": use_cap_sinh}
        if _choose_route(route, th, switch_threshold) == "interior":
            tot += direct_interior_green_potential(
                tgts, bc, h, domain, fit.monomial_coeffs, kern, k_or_kappa, **qkw)
            nr1 += 1
        else:
            _, pb = add_box(bc, fit.monomial_coeffs)
            pe = _ext_psol(fit.monomial_coeffs, bc, h, bq, kern, k_or_kappa, pb)
            tot += exterior_cap_green_correction(
                tgts, bc, h, domain, pe, kern, k_or_kappa, **qkw
            ).total_correction
            nr2 += 1
    if fc:
        tot += _eval_full_boxes_fast(
            tgts, asarray(fc, float), fm, fp, h, kern, k_or_kappa, quad_order=qo,
            near_tol=near_tol, sinh_n_per=so, flat_quad_order=flat_quad_order,
            use_flat_sinh=use_flat_sinh,
        )
    if mdiv > 1e-9:
        warnings.warn(
            f"Cut-cell closure defect max_divergence_defect={mdiv:.2e} > 1.0e-9 "
            f"({ndef} box(es)); refine grid or increase quad_order.",
            UserWarning, stacklevel=2,
        )
    _warn_fit_res(mres, noise_floor, f" (n_per_axis={n_per_axis}, degree={degree})")
    return VolumePotentialResult3D(tot, h, len(int_c) + nfc, nac, nr1, nr2, mcond,
                                   mth if nac else 1.0, mres, mdiv)

@dataclass(frozen=True)
class BVPResult3D:
    """Output of :func:`solve_cutcell_bvp_3d`."""

    solution: _a
    particular_potential: _a
    homogeneous_potential: _a
    mode: str
    box_width: float
    n_active_boxes: int
    n_cut_boxes: int
    max_condition_number: float
    bie_boundary_residual: float
    cost_scope: str = "full_bvp_with_exact_cap_and_bie"
    bie_offnode_residual: float = 0.0
    gauss_identity_error: float = 0.0
    max_fit_residual: float = 0.0
    max_divergence_defect: float = 0.0

def _solve_bie_for_particular(op, bc_fn, tgts, u_all):
    nt, ns = len(tgts), len(op.boundary_points)
    g_res = bc_fn(op.boundary_points) - u_all[nt : nt + ns]
    u_bie, b_res = op.solve_and_evaluate(g_res, tgts, warn_tol=None)
    off_d = (bc_fn(op.offnode_boundary_points) - u_all[nt + ns :]
             if len(op.offnode_boundary_points) else None)
    off_res = op.evaluate_offnode_residual(g_res, offnode_data=off_d, warn_tol=None)
    if off_res > 1e-8:
        warnings.warn(
            f"BIE off-node residual bie_offnode_residual={off_res:.2e} > 1.0e-8; "
            "increase bie_order or duffy_order.", UserWarning, stacklevel=3,
        )
    return u_all[:nt], u_bie, b_res, off_res

def solve_cutcell_bvp_3d(
    domain: SmoothDomain3D, source_fn: Callable[[_a], _a],
    dirichlet_bc_fn: Callable[[_a], _a], targets: _a, *, n_per_axis: int = 8,
    degree: int = 8, kernel: str = "laplace", k_or_kappa: float = 0.0,
    mode: str = "fused_cap_bie", quad_order: int | None = None,
    near_tol: float = 1.5, sinh_n_per: int | None = None,
    cond_target: float = 200.0,
    bie_operator: _ib.IntrinsicBIEOperator | None = None,
    bie_order: int | None = None, duffy_order: int | str = "auto",
    grid_offset: tuple[float, float, float] | _a = (0.0, 0.0, 0.0),
    noise_floor: float = 0.0, extension_reg: str = "none",
    sobolev_order: float = 2.0, reg_lambda: float | None = None,
    max_ext_amp: float | None = 25.0,
) -> BVPResult3D:
    """Solve 3D interior Dirichlet BVP ``L u = f`` in ``Omega``, ``u = g``."""
    if mode not in {"extension_only", "fused_cap_bie"}:
        raise ValueError(f"unsupported BVP mode {mode!r}")
    _ae._validate_extension_reg_args(extension_reg, noise_floor, sobolev_order,
                                     reg_lambda, max_ext_amp)
    tgts, kern = atleast_2d(asarray(targets, float)), kernel.lower()
    op = bie_operator or _ib.build_intrinsic_bie_operator(
        domain, kern, k_or_kappa, bie_order=bie_order, duffy_order=duffy_order
    )
    spts, opts = op.boundary_points, op.offnode_boundary_points
    if mode == "fused_cap_bie":
        ereg, enf, elam = extension_reg, noise_floor, reg_lambda
        if extension_reg != "none":
            warnings.warn(
                f"extension_reg={extension_reg!r} is bypassed in "
                "mode='fused_cap_bie'.", UserWarning, stacklevel=2,
            )
            ereg, enf, elam = "none", 0.0, None
        _, h_e, _, _ = _classify_grid_boxes(domain, n_per_axis,
                                            grid_offset=grid_offset)
        ins = spts - 1e-11 * h_e * domain.outward_normal(spts)
        apts = (vstack((tgts, ins, opts - 1e-11 * h_e * domain.outward_normal(opts)))
                if len(opts) else vstack((tgts, ins)))
        vol = solve_cutcell_volume_potential_3d(
            domain, source_fn, apts, n_per_axis=n_per_axis, degree=degree,
            kernel=kern, k_or_kappa=k_or_kappa, quad_order=quad_order,
            near_tol=near_tol, sinh_n_per=sinh_n_per, cond_target=cond_target,
            grid_offset=grid_offset, noise_floor=enf, extension_reg=ereg,
            sobolev_order=sobolev_order, reg_lambda=elam, max_ext_amp=max_ext_amp,
        )
        up, ub, br, or_ = _solve_bie_for_particular(
            op, dirichlet_bc_fn, tgts, vol.potentials
        )
        return BVPResult3D(
            up + ub, up, ub, mode, vol.box_width,
            vol.n_interior_boxes + vol.n_cut_boxes, vol.n_cut_boxes,
            vol.max_condition_number, br, "full_bvp_with_exact_cap_and_bie",
            or_, op.gauss_identity_error, vol.max_fit_residual,
            vol.max_divergence_defect,
        )
    h, int_c, cut_c, qo, so, ac, am, ap, add_box, mres = _init_grid(
        domain, n_per_axis, grid_offset, source_fn, degree, kern, k_or_kappa,
        quad_order, sinh_n_per,
    )
    mcond, ncu, probe = 0.0, 0, _cb._grid_3d(np.linspace(-0.5 * h, 0.5 * h, 5))
    for bc in cut_c:
        pp = domain.phi(bc[None] + probe)
        if np.all(pp > 0) and float(np.min(pp)) > 0.4 * float(
            np.max(norm(domain.grad_phi(bc[None] + probe), axis=1))) * h:
            continue
        ncu += 1
        fit = _ae.fit_legendre_agglomerated_extension(
            bc, h, domain, source_fn, degree, cond_target=cond_target,
            interior_box_centers=int_c, noise_floor=noise_floor,
            extension_reg=extension_reg, sobolev_order=sobolev_order,
            reg_lambda=reg_lambda, max_ext_amp=max_ext_amp, interior_only_reg=False,
        )
        mcond, mres = max(mcond, fit.condition_number), max(mres, fit.fit_residual)
        add_box(bc, fit.monomial_coeffs)
    _warn_fit_res(mres, noise_floor)
    ae = vstack((tgts, spts, opts)) if len(opts) else vstack((tgts, spts))
    uall = _eval_full_boxes_fast(
        ae, asarray(ac, float), am, ap, h, kern, k_or_kappa,
        quad_order=qo, near_tol=near_tol, sinh_n_per=so,
    )
    up, ub, br, or_ = _solve_bie_for_particular(op, dirichlet_bc_fn, tgts, uall)
    return BVPResult3D(
        up + ub, up, ub, mode, h, len(ac), ncu, mcond, br,
        "volume_extension_only_excluding_boundary_solve", or_,
        op.gauss_identity_error, mres, 0.0,
    )

@dataclass(frozen=True)
class CutCellWorkOverhead:
    """Counted arithmetic work and storage overhead vs an uncut 3D boxcode."""

    n_per_axis: int
    degree: int
    mode: str
    n_active_boxes: int
    n_cut_boxes: int
    cut_box_fraction: float
    uncut_work_flops: int
    extension_apply_flops: int
    particular_sol_flops: int
    flat_face_flops: int
    curved_cap_layer_flops: int
    cutcell_addon_flops: int
    work_ratio: float
    uncut_storage_bytes: int
    cutcell_addon_bytes: int
    storage_ratio: float
    cost_scope: str = "volume_extension_only_excluding_boundary_solve"

    def to_dict(self) -> dict[str, int | float | str]:
        """Serialize counted overhead report to a JSON-ready dictionary."""
        return {f: getattr(self, f) for f in self.__dataclass_fields__}

def estimate_cutcell_work_overhead(
    domain: SmoothDomain3D, n_per_axis: int, degree: int, *,
    mode: str = "extension_only", quad_order: int | None = None,
) -> CutCellWorkOverhead:
    """Count arithmetic work and storage overhead vs an uncut 3D boxcode."""
    if mode not in {"extension_only", "exact_volume"}:
        raise ValueError(f"unsupported overhead mode {mode!r}")
    q, qo = int(degree), int(degree) + 2 if quad_order is None else int(quad_order)
    _, _, is_int, is_cut = _classify_grid_boxes(domain, n_per_axis)
    nc, na = int(nsum(is_cut)), max(int(nsum(is_int)) + int(nsum(is_cut)), 1)
    uf, nm = na * (54 * q**6 + 378 * (q + 2) ** 3), math.comb(q + 3, 3)
    ef = nc * 4 * nm * nm
    if mode == "extension_only":
        pf = ff = cf = 0
        af, ab = ef, nc * nm * 8
        scope = "volume_extension_only_excluding_boundary_solve"
    else:
        pf, ff = nc * 12 * q**4, nc * 96 * q**5
        cf = nc * (56 * q**3 * qo**2 + 2 * qo**2 * (q + 2) ** 3)
        af, ab = ef + pf + ff + cf, nc * (nm + 7 * round(2.5 * qo**2)) * 8
        scope = "standalone_exact_volume_potential"
    ub = na * (2 * q**3 + 2 * (q + 2) ** 3) * 8
    return CutCellWorkOverhead(
        int(n_per_axis), q, mode, na, nc, float(nc / na), int(uf), int(ef),
        int(pf), int(ff), int(cf), int(af), float((uf + af) / max(uf, 1)),
        int(ub), int(ab), float((ub + ab) / max(ub, 1)), scope,
    )
