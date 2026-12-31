# SPDX-License-Identifier: MIT
"""2D L-shape RCIP/Almansi and 3D ball/cube closed-loop composite LS solvers."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy.special import sph_harm_y, spherical_jn, spherical_yn

from volumential.fmm.composite_ls_solver._core import (
    QuadraticCoeff,
    _ang,
    _build_2d_boxes_to_targets,
    _eval_box_potential,
    _get_gl,
    _get_gl_full,
    _rel_err,
    _run_gmres,
    _uniform_2d_box_nodes,
)


type _Arr = np.ndarray
type _Fn1 = Callable[[_Arr], _Arr]
type _Fn2 = Callable[[_Arr, _Arr], _Arr]
type _Panels = list[tuple[complex, complex]] | tuple[tuple[complex, complex], ...]


def _panel_geom(
    panels: _Panels, xi: _Arr, wi: _Arr
) -> tuple[_Arr, _Arr, _Arr, _Arr]:
    """Compute concatenated ``(z, w, tangent, normal)`` nodes across panels."""
    n_gl = len(xi)
    z = np.concatenate([0.5 * (a + b) + 0.5 * (b - a) * xi for a, b in panels])
    w = np.concatenate([0.5 * abs(b - a) * wi for a, b in panels])
    t = np.concatenate([np.full(n_gl, (b - a) / abs(b - a)) for a, b in panels])
    return z, w, t, np.imag(t) - 1j * np.real(t)


def _cauchy_weights(
    za: complex, zb: complex, z_tgt: _Arr, leg_inv: _Arr, *, self_: bool
) -> _Arr:
    """Helsing-Ojala exact Legendre recurrence for ``int d(zeta)/(zeta - z)``."""
    tt, n_gl = (z_tgt - 0.5 * (za + zb)) / (0.5 * (zb - za)), leg_inv.shape[0]
    q = np.zeros((len(z_tgt), n_gl), dtype=np.complex128)
    q[:, 0] = np.log(
        np.abs((1.0 - tt.real) / (1.0 + tt.real)) if self_
        else (1.0 - tt) / (-1.0 - tt)
    )
    if n_gl > 1:
        q[:, 1] = tt * q[:, 0] + 2.0
    for k in range(1, n_gl - 1):
        q[:, k + 1] = ((2 * k + 1) * tt * q[:, k] - k * q[:, k - 1]) / (k + 1)
    return q @ leg_inv


def _build_cauchy_matrix(
    panels: _Panels, z_src: _Arr, w_src: _Arr, t_src: _Arr, leg_inv: _Arr,
    z_tgt: _Arr, *, include_self: bool = False, real_only: bool = False,
) -> _Arr:
    """Assemble close-evaluated Cauchy or real double-layer matrix from panels."""
    n_gl, sc = leg_inv.shape[0], -1.0 / (2j * np.pi)
    diff = z_src[None] - z_tgt[:, None]
    if include_self:
        np.fill_diagonal(diff, 1.0)
    proj = np.real if real_only else (lambda a: a)
    mat = proj(sc * ((t_src * w_src)[None] / diff))
    for j, (za, zb) in enumerate(panels):
        sl_j = slice(j * n_gl, (j + 1) * n_gl)
        if include_self:
            mat[sl_j, sl_j] = proj(
                sc * _cauchy_weights(za, zb, z_tgt[sl_j], leg_inv, self_=True)
            )
        mask = np.abs((z_tgt - 0.5 * (za + zb)) / (0.5 * (zb - za))) < 1.8
        if include_self:
            mask[sl_j] = False
        ic = np.where(mask)[0]
        if len(ic) > 0:
            mat[ic, sl_j] = proj(
                sc * _cauchy_weights(za, zb, z_tgt[ic], leg_inv, self_=False)
            )
    return mat


def _rcip_corner_op(
    z_prev: complex, z_corn: complex, z_next: complex, n_sub: int, n_gl: int
) -> tuple[_Arr, list[tuple[_Arr | None, _Arr]]]:
    """Compute Helsing-Ojala RCIP compressed inverse ``R`` and back-factors."""
    xi, wi, leg_inv = _get_gl_full(n_gl)
    pl = legvander(0.5 * (xi - 1.0), n_gl - 1) @ leg_inv
    pr = legvander(0.5 * (xi + 1.0), n_gl - 1) @ leg_inv
    prol = np.zeros((4 * n_gl, 2 * n_gl))
    prol[:n_gl, :n_gl], prol[n_gl : 2 * n_gl, n_gl:] = pr, pl
    prol[2 * n_gl : 3 * n_gl, :n_gl], prol[3 * n_gl :, n_gl:] = pl, pr
    w_c = np.concatenate(
        [0.5 * abs(z_corn - z_prev) * wi, 0.5 * abs(z_next - z_corn) * wi]
    )
    pw_t = (prol.T * np.tile(0.5 * w_c, 2)[None]) / w_c[:, None]
    m0, m1 = 0.5 * (z_prev + z_corn), 0.5 * (z_corn + z_next)
    segs = [(m0, z_corn), (z_corn, m1), (z_prev, m0), (m1, z_next)]
    z4, w4, t4, _ = _panel_geom(segs, xi, wi)
    k4 = -2.0 * _build_cauchy_matrix(
        segs, z4, w4, t4, leg_inv, z4, include_self=True, real_only=True
    )
    bid = np.repeat(np.arange(4), n_gl) % 2
    k4[bid[:, None] == bid[None]] = 0.0
    k_io, k_oi = k4[: 2 * n_gl, 2 * n_gl :], k4[2 * n_gl :, : 2 * n_gl]
    k_oo, r_mat = k4[2 * n_gl :, 2 * n_gl :], np.eye(2 * n_gl)
    back: list[tuple[_Arr | None, _Arr]] = []
    for lvl in range(n_sub):
        r_prev = None if lvl == 0 else np.linalg.inv(r_mat)
        a_lvl = np.eye(4 * n_gl) + k4 if r_prev is None else np.block(
            [[r_prev, k_io], [k_oi, np.eye(2 * n_gl) + k_oo]]
        )
        a_inv_p = np.linalg.solve(a_lvl, prol)
        r_mat = pw_t @ a_inv_p
        back.append((r_prev, a_inv_p))
    return r_mat, back


@dataclass(frozen=True)
class LShapeRCIPBoundary:
    """RCIP-compressed boundary discretization of the 2D 270-degree L-shape."""

    n_gl: int
    n_coarse_dofs: int
    n_fine_dofs: int
    z_coarse: _Arr
    w_coarse: _Arr
    n_coarse: _Arr
    z_fine: _Arr
    w_fine: _Arr
    t_fine: _Arr
    n_fine: _Arr
    fine_panels: tuple[tuple[complex, complex], ...]
    rcip_operator: _Arr
    reconstruct_mat: _Arr
    trace_mat: _Arr
    leg_inv: _Arr


_LSHAPE_BDY_CACHE: dict[tuple[int, int, int], LShapeRCIPBoundary] = {}


def build_lshape_rcip_boundary(
    n_gl: int = 16, n_sub_reentrant: int = 28, n_sub_convex: int = 16
) -> LShapeRCIPBoundary:
    """Build (and cache) the RCIP-compressed boundary of the 2D L-shape."""
    if n_sub_reentrant < 1 or n_sub_convex < 1:
        raise ValueError(
            f"RCIP counts must be >= 1, got {n_sub_reentrant}, {n_sub_convex}"
        )
    key = (n_gl, n_sub_reentrant, n_sub_convex)
    if key in _LSHAPE_BDY_CACHE:
        return _LSHAPE_BDY_CACHE[key]
    xi, wi, leg_inv = _get_gl_full(n_gl)
    verts = [1.0 + 0j, 0j, 1j, -1.0 + 1j, -1.0 - 1j, 1.0 - 1j]
    coarse, corners = [], []
    for e in range(6):
        v0, v1 = verts[e], verts[(e + 1) % 6]
        ns = 4 if abs(v1 - v0) > 1.5 else 2
        corners.append((len(coarse) - 1, len(coarse)))
        coarse.extend(
            (v0 + s / ns * (v1 - v0), v0 + (s + 1) / ns * (v1 - v0))
            for s in range(ns)
        )
    corners[0] = (len(coarse) - 1, 0)
    n_cp = len(coarse)
    n_c, r_glob = n_cp * n_gl, np.eye(n_cp * n_gl)
    op_re = (*_rcip_corner_op(0.5 + 0j, 0j, 0.5j, n_sub_reentrant, n_gl),
             n_sub_reentrant)
    op_co = (*_rcip_corner_op(0.5j, 1j, -0.5 + 1j, n_sub_convex, n_gl), n_sub_convex)
    c_fine: dict[int, tuple[list[tuple[Any, _Arr]], list[int]]] = {}
    for ci, (pi, po) in enumerate(corners):
        rc, bm, ns = op_re if ci == 1 else op_co
        cols = [*range(pi * n_gl, (pi + 1) * n_gl),
                *range(po * n_gl, (po + 1) * n_gl)]
        r_glob[np.ix_(cols, cols)] = rc
        ca, zc, cb = coarse[pi][0], coarse[pi][1], coarse[po][1]
        cmap, in_s, out_s = np.eye(2 * n_gl), [], []
        for lvl in range(ns - 1, -1, -1):
            r_prev, a_inv_p = bm[lvl]
            sol = a_inv_p @ cmap
            ma, mb = 0.5 * (ca + zc), 0.5 * (zc + cb)
            in_s.append(((ca, ma), sol[2 * n_gl : 3 * n_gl]))
            out_s.append(((mb, cb), sol[3 * n_gl :]))
            if lvl == 0:
                in_s.append(((ma, zc), sol[:n_gl]))
                out_s.append(((zc, mb), sol[n_gl : 2 * n_gl]))
            else:
                assert r_prev is not None
                cmap = r_prev @ sol[: 2 * n_gl]
            ca, cb = ma, mb
        c_fine[pi], c_fine[po] = (in_s, cols), (out_s[::-1], cols)
    z_c, w_c, _, n_cv = _panel_geom(coarse, xi, wi)
    dc = z_c[:, None] - z_c[None]
    r2_c = np.abs(dc) ** 2
    np.fill_diagonal(r2_c, 1.0)
    k_c = (-1.0 / np.pi) * (
        (dc.real * n_cv.real[None] + dc.imag * n_cv.imag[None]) / r2_c
    ) * w_c[None]
    np.fill_diagonal(k_c, 0.0)
    for pi, po in corners:
        si, so = slice(pi * n_gl, (pi + 1) * n_gl), slice(po * n_gl, (po + 1) * n_gl)
        k_c[si, so] = k_c[so, si] = 0.0
    n_fp = sum(len(c_fine[p][0]) if p in c_fine else 1 for p in range(n_cp))
    fine, rec, fp = [], np.zeros((n_fp * n_gl, n_c)), 0
    for p, pan in enumerate(coarse):
        items, cols = c_fine[p] if p in c_fine else (
            [(pan, np.eye(n_gl))], list(range(p * n_gl, (p + 1) * n_gl))
        )
        for seg, blk in items:
            fine.append(seg)
            rec[fp * n_gl : (fp + 1) * n_gl, cols] = blk
            fp += 1
    z_f, w_f, t_f, n_fv = _panel_geom(fine, xi, wi)
    c_mat = _build_cauchy_matrix(
        fine, z_f, w_f, t_f, leg_inv, z_f, include_self=True
    )
    bdy = LShapeRCIPBoundary(
        n_gl, n_c, n_fp * n_gl, z_c, w_c, n_cv, z_f, w_f, t_f, n_fv, tuple(fine),
        np.eye(n_c) + k_c @ r_glob, rec, -0.5 * rec + c_mat @ rec, leg_inv,
    )
    _LSHAPE_BDY_CACHE[key] = bdy
    return bdy


def _eval_lshape_dl(bdy: LShapeRCIPBoundary, z_tgt: _Arr, sigma_fine: _Arr) -> _Arr:
    """Evaluate double-layer potential ``w = D[sigma]`` at interior targets."""
    out = np.empty(len(z_tgt), dtype=np.float64)
    for i in range(0, len(z_tgt), 512):
        sl = slice(i, i + 512)
        out[sl] = _build_cauchy_matrix(
            bdy.fine_panels, bdy.z_fine, bdy.w_fine, bdy.t_fine, bdy.leg_inv,
            z_tgt[sl], real_only=True,
        ) @ sigma_fine
    return out


def _almansi_2d_grad(
    dx: _Arr, dy: _Arr, a0: _Arr, a1x: _Arr, a1y: _Arr, a2: float,
) -> tuple[_Arr, _Arr]:
    """Evaluate ``grad_y K_c^(1)(x, y)`` for 2D Laplace Almansi peeling."""
    r2 = dx * dx + dy * dy
    lr = 0.5 * np.log(np.maximum(r2, 1e-300))
    ch = (2.0 * lr - 1.0) / (8.0 * np.pi)
    fl = r2 * (-4.0 * lr + 3.0) / (64.0 * np.pi)
    dfl = (-4.0 * lr + 1.0) / (32.0 * np.pi)
    ci, dxy = -r2 * dfl, dx * dy * dfl
    gx = a0 * dx * ch - a1x * (fl + dx * dx * dfl) - a1y * dxy + a2 * dx * ci
    gy = a0 * dy * ch - a1x * dxy - a1y * (fl + dy * dy * dfl) + a2 * dy * ci
    zm = r2 < 1e-28
    return (np.where(zm, 0.0, gx), np.where(zm, 0.0, gy)) if np.any(zm) else (gx, gy)


def _build_lshape_almansi_lift(
    bdy: LShapeRCIPBoundary, x_tgt: _Arr, y_tgt: _Arr, coeff: QuadraticCoeff,
) -> tuple[_Arr, _Arr]:
    """Build boundary-to-target Almansi Green-lift matrices ``(M_w, M_wstar)``."""
    a0 = coeff.eval_2d(x_tgt, y_tgt)
    a1x = -(coeff.c1[0] + 2.0 * coeff.c2 * x_tgt)
    a1y = -(coeff.c1[1] + 2.0 * coeff.c2 * y_tgt)
    gx, gy = _almansi_2d_grad(
        x_tgt[:, None] - bdy.z_fine.real[None],
        y_tgt[:, None] - bdy.z_fine.imag[None],
        a0[:, None], a1x[:, None], a1y[:, None], coeff.c2,
    )
    wf = bdy.w_fine[None]
    m_w = wf * (gx * bdy.n_fine.real[None] + gy * bdy.n_fine.imag[None])
    m_s = wf * (gx * bdy.t_fine.real[None] + gy * bdy.t_fine.imag[None])
    z_tgt, n_gl, (xq, wq) = x_tgt + 1j * y_tgt, bdy.n_gl, _get_gl(16)
    uq = 0.5 * (xq + 1.0)
    sg, wsg = uq**3, 3.0 * (uq * uq) * (0.5 * wq)
    for j, (za, zb) in enumerate(bdy.fine_panels):
        zm, zh = 0.5 * (za + zb), 0.5 * (zb - za)
        ic = np.where(np.abs((z_tgt - zm) / zh) < 1.6)[0]
        if len(ic) == 0:
            continue
        sl_j, td = slice(j * n_gl, (j + 1) * n_gl), (zb - za) / abs(zb - za)
        nd = td.imag - 1j * td.real
        tp = np.clip(np.real((z_tgt[ic] - zm) / zh), -1.0, 1.0)
        m_w[ic, sl_j] = m_s[ic, sl_j] = 0.0
        for side in (-1.0, 1.0):
            ls = (1.0 + tp) if side < 0.0 else (1.0 - tp)
            act = ls > 1e-15
            if not np.any(act):
                continue
            ia, la = ic[act], ls[act, None]
            tv, wv = tp[act, None] + side * la * sg[None], (la * abs(zh)) * wsg[None]
            zy = zm + zh * tv
            gxc, gyc = _almansi_2d_grad(
                x_tgt[ia, None] - zy.real, y_tgt[ia, None] - zy.imag,
                a0[ia, None], a1x[ia, None], a1y[ia, None], coeff.c2,
            )
            nt = np.stack([(gxc * nd.real + gyc * nd.imag) * wv,
                           (gxc * td.real + gyc * td.imag) * wv])
            blk = np.einsum("cmq,mqk->cmk", nt, legvander(tv, n_gl - 1))
            blk = blk @ bdy.leg_inv
            m_w[ia, sl_j] += blk[0]
            m_s[ia, sl_j] += blk[1]
    return m_w, m_s


@dataclass(frozen=True)
class UniformLShapeBoxMesh:
    """Strictly uniform (zero-grading) box mesh tiling the 2D L-shape."""

    n_per_unit: int
    box_order: int
    box_h: float
    box_centers: _Arr
    box_grid_idx: _Arr
    nodes_x: _Arr
    nodes_y: _Arr
    weights: _Arr
    near_tables: dict[tuple[int, int], _Arr]
    v_inv: _Arr
    w_1d: _Arr


def build_lshape_uniform_boxes(
    n_per_unit: int = 2, box_order: int = 8
) -> UniformLShapeBoxMesh:
    """Tile the 2D L-shape ``[-1,1]^2 \\ (0,1)^2`` with uniform square boxes."""
    h, rng = 1.0 / n_per_unit, range(-n_per_unit, n_per_unit)
    idx = np.asarray(
        [(ix, iy) for ix in rng for iy in rng if not (ix >= 0 and iy >= 0)],
        dtype=np.int64,
    )
    ctr = (idx + 0.5) * h
    nx, ny, w, v_inv, xi, wi = _uniform_2d_box_nodes(ctr, h, box_order)
    near = {
        (dx, dy): _eval_box_potential(
            (xi + 2.0 * dx, xi + 2.0 * dy), h, box_order, v_inv, tensor=True
        )
        for dx in (-1, 0, 1) for dy in (-1, 0, 1)
    }
    return UniformLShapeBoxMesh(
        n_per_unit, box_order, h, ctr, idx, nx, ny, w, near, v_inv, wi
    )


class ExactLShapeSingularSolution:
    """Exact analytic ``r^(2/3)``-singular solution of ``(-Delta + c(x)) u = f``."""

    def __init__(
        self, coeff: QuadraticCoeff, *, sing_amp: float = 1.0, cascade_depth: int = 3
    ) -> None:
        self.coeff, self.sing_amp = coeff, float(sing_amp)
        self.cascade_depth = int(cascade_depth)
        self._layers: list[list[tuple[float, float, float, bool]]] = [
            [(self.sing_amp, 2.0 / 3.0, 2.0 / 3.0, True)]
        ]
        c0, (c1x, c1y), c2 = coeff.c0, coeff.c1, coeff.c2
        for _ in range(self.cascade_depth):
            acc: dict[tuple[int, int, bool], float] = {}
            for a, b, m, s in self._layers[-1]:
                b3, m3, sg = round(3.0 * b), round(3.0 * m), 1.0 if s else -1.0
                for fac, db, dm, flp in (
                    (c0, 0, 0, False), (c2, 6, 0, False),
                    (0.5 * c1y, 3, 3, False), (0.5 * c1y, 3, -3, False),
                    (0.5 * sg * c1x, 3, 3, True), (-0.5 * sg * c1x, 3, -3, True),
                ):
                    av, nv, ns = fac * a, m3 + dm, (not s if flp else s)
                    if abs(av) < 1e-16:
                        continue
                    if nv < 0:
                        nv, av = -nv, (-av if ns else av)
                    if not (nv == 0 and ns):
                        acc[(b3 + db, nv, ns)] = acc.get((b3 + db, nv, ns), 0.0) + av
            nxt: list[tuple[float, float, float, bool]] = []
            for (b3, m3, s), val in acc.items():
                if abs(val) > 1e-16:
                    bv, mv = b3 / 3.0, m3 / 3.0
                    den = -((bv + 2.0) ** 2 - mv * mv)
                    if abs(den) < 1e-12:
                        raise ValueError(f"Resonant polar harmonic: {bv}, {mv}")
                    nxt.append((val / den, bv + 2.0, mv, s))
            self._layers.append(nxt)

    @staticmethod
    def _eval_terms(
        terms: list[tuple[float, float, float, bool]], x: _Arr, y: _Arr
    ) -> _Arr:
        """Evaluate a polar harmonic expansion in ``phi = theta - pi/2``."""
        r, th = np.hypot(x, y), np.mod(np.arctan2(y, x), 2.0 * np.pi)
        th = np.where((np.abs(y) < 1e-14) & (x > 0.0), 2.0 * np.pi, th)
        phi, out = th - 0.5 * np.pi, np.zeros_like(r, dtype=np.float64)
        for a, b, m, s in terms:
            out += a * (r**b) * (np.sin(m * phi) if s else np.cos(m * phi))
        return out

    @staticmethod
    def _u_sm(x: _Arr, y: _Arr) -> tuple[_Arr, _Arr]:
        """Smooth bulk component and its negative Laplacian."""
        r2 = (x + 0.35) ** 2 + (y + 0.4) ** 2
        gv, wv = np.exp(-0.6 * r2), 0.35 * np.cos(1.1 * x - 0.8 * y)
        return gv + wv, -(1.44 * r2 - 2.4) * gv + 1.85 * wv

    def eval_u(self, x: _Arr, y: _Arr) -> _Arr:
        """Evaluate the exact singular solution ``u_exact(x, y)``."""
        return self._u_sm(x, y)[0] + sum(
            (1.0 if i % 2 == 0 else -1.0) * self._eval_terms(lay, x, y)
            for i, lay in enumerate(self._layers)
        )

    def eval_rhs(self, x: _Arr, y: _Arr) -> _Arr:
        """Evaluate the ``C^6``-smooth forcing ``f = (-Delta + c(x)) u_exact``."""
        u_sm, neg_lap = self._u_sm(x, y)
        sgn = 1.0 if self.cascade_depth % 2 == 0 else -1.0
        return neg_lap + self.coeff.eval_2d(x, y) * (
            u_sm + sgn * self._eval_terms(self._layers[-1], x, y)
        )


@dataclass(frozen=True)
class CompositeLSSolveResult:
    """Result summary for the 2D L-shape closed-loop Lippmann-Schwinger solve."""

    rel_err_interior: float
    max_err_interior: float
    l2_density_err: float
    gmres_iters: int
    gmres_residual: float
    n_volume_boxes: int
    n_volume_dofs: int
    n_boundary_dofs: int
    zero_volume_grading: bool
    lift_depth: int
    solve_ms: float
    setup_ms: float
    u_interior: _Arr
    u_exact_interior: _Arr | None


def solve_lshape_composite_ls(
    coeff: QuadraticCoeff, rhs_fn: _Fn2, bc_fn: _Fn2, *,
    n_per_unit: int = 4, box_order: int = 8, lift_depth: int = 1,
    n_gl_bdy: int = 16, n_sub_reentrant: int = 28, n_sub_convex: int = 16,
    rtol: float = 1e-12, maxiter: int = 80, exact_fn: _Fn2 | None = None,
    check_targets: tuple[_Arr, _Arr] | None = None,
    bdy: LShapeRCIPBoundary | None = None,
) -> CompositeLSSolveResult:
    """Solve ``(-Delta + c(x)) u = f`` on the 2D L-shape via closed-loop GMRES."""
    if lift_depth not in (0, 1):
        raise ValueError(f"lift_depth must be 0 or 1, got {lift_depth}")
    t_s0 = time.perf_counter()
    if bdy is None:
        bdy = build_lshape_rcip_boundary(n_gl_bdy, n_sub_reentrant, n_sub_convex)
    mesh = build_lshape_uniform_boxes(n_per_unit=n_per_unit, box_order=box_order)
    xb_c, yb_c = bdy.z_coarse.real, bdy.z_coarse.imag
    n_loc, n_b = box_order * box_order, len(mesh.box_centers)
    dx, dy = mesh.nodes_x[:, None] - mesh.nodes_x[None], (
        mesh.nodes_y[:, None] - mesh.nodes_y[None]
    )
    r2 = dx * dx + dy * dy
    np.fill_diagonal(r2, 1.0)
    v_vol_op = (-0.25 / np.pi) * np.log(r2) * mesh.weights[None]
    d_g = mesh.box_grid_idx[:, None, :] - mesh.box_grid_idx[None, :, :]
    for bi, bj in np.argwhere(np.all(np.abs(d_g) <= 1, axis=-1)):
        v_vol_op[bi * n_loc : (bi + 1) * n_loc, bj * n_loc : (bj + 1) * n_loc] = (
            mesh.near_tables[(int(d_g[bi, bj, 0]), int(d_g[bi, bj, 1]))]
        )
    def _box_to(xt_: _Arr, yt_: _Arr) -> _Arr:
        return _build_2d_boxes_to_targets(
            mesh.box_centers, mesh.nodes_x, mesh.nodes_y, mesh.weights,
            mesh.box_h, box_order, mesh.v_inv, xt_, yt_,
        )
    v_bdy_op = _box_to(xb_c, yb_c)
    n_vol, n_bdy = len(mesh.nodes_x), bdy.n_coarse_dofs
    c_vol = coeff.eval_2d(mesh.nodes_x, mesh.nodes_y)
    dl_vol: _Arr | None = None
    lifts: tuple[_Arr, _Arr, _Arr, _Arr] | None = None
    if lift_depth == 0:
        dl_vol = _build_cauchy_matrix(
            bdy.fine_panels, bdy.z_fine, bdy.w_fine, bdy.t_fine, bdy.leg_inv,
            mesh.nodes_x + 1j * mesh.nodes_y, real_only=True,
        )
    else:
        lifts = (
            *_build_lshape_almansi_lift(bdy, mesh.nodes_x, mesh.nodes_y, coeff),
            *_build_lshape_almansi_lift(bdy, xb_c, yb_c, coeff),
        )
    setup_ms = (time.perf_counter() - t_s0) * 1e3
    rhs_vec = np.concatenate(
        [rhs_fn(mesh.nodes_x, mesh.nodes_y), -2.0 * bc_fn(xb_c, yb_c)]
    )
    def _matvec(x_vec: _Arr) -> _Arr:
        rho_b, sig_t = x_vec[:n_vol], x_vec[n_vol:]
        v_v, b_res = v_vol_op @ rho_b, (
            bdy.rcip_operator @ sig_t - 2.0 * (v_bdy_op @ rho_b)
        )
        if lifts is None:
            assert dl_vol is not None
            return np.concatenate([
                rho_b + c_vol * (v_v + dl_vol @ (bdy.reconstruct_mat @ sig_t)), b_res
            ])
        mw_v, ms_v, mw_b, ms_b = lifts
        fb = bdy.trace_mat @ sig_t
        return np.concatenate([
            rho_b + c_vol * (v_v - (mw_v @ fb.real + ms_v @ fb.imag)),
            b_res + 2.0 * (mw_b @ fb.real + ms_b @ fb.imag),
        ])
    sol, n_iters, res_norm, solve_ms = _run_gmres(
        _matvec, rhs_vec, rtol=rtol, maxiter=maxiter, label="L-shape"
    )
    xt, yt = check_targets if check_targets is not None else np.array([
        [-0.45, 0.55], [-0.65, 0.25], [-0.25, 0.72], [-0.55, -0.55],
        [-0.25, -0.30], [-0.08, -0.06], [0.35, -0.45], [0.65, -0.25],
        [0.20, -0.75], [-0.04, 0.12],
    ]).T
    rho_sol, sig_t = sol[:n_vol], sol[n_vol:]
    sig_f = bdy.reconstruct_mat @ sig_t
    u_tgt = _box_to(xt, yt) @ rho_sol + _eval_lshape_dl(bdy, xt + 1j * yt, sig_f)
    if lift_depth == 1:
        f_sol = bdy.trace_mat @ sig_t
        mw1_t, ms1_t = _build_lshape_almansi_lift(bdy, xt, yt, coeff)
        u_tgt -= mw1_t @ f_sol.real + ms1_t @ f_sol.imag
    l2_err = rel_err = max_err = float("nan")
    u_ex: _Arr | None = None
    if exact_fn is not None:
        u_ex = exact_fn(xt, yt)
        err = u_tgt - u_ex
        rel_err, max_err = _rel_err(err, u_ex), float(np.max(np.abs(err)))
        xo, yo, w_ov, _, xi_o, _ = _uniform_2d_box_nodes(
            mesh.box_centers, mesh.box_h, 2 * box_order
        )
        ip = legvander(xi_o, box_order - 1) @ mesh.v_inv
        rho_ov = np.einsum(
            "ik,bkl,jl->bij", ip, rho_sol.reshape(-1, box_order, box_order), ip
        ).ravel()
        u_ref = exact_fn(xo, yo) - (
            _eval_lshape_dl(bdy, xo + 1j * yo, sig_f) if lift_depth == 1 else 0.0
        )
        rho_ref, sw = rhs_fn(xo, yo) - coeff.eval_2d(xo, yo) * u_ref, np.sqrt(w_ov)
        l2_err = _rel_err(sw * (rho_ov - rho_ref), sw * rho_ref)
    return CompositeLSSolveResult(
        rel_err, max_err, l2_err, n_iters, res_norm, n_b, n_vol, n_bdy, True,
        lift_depth, solve_ms, setup_ms, u_tgt, u_ex,
    )


def compare_lshape_naive_vs_composite(
    coeff: QuadraticCoeff | None = None,
    *, n_per_unit_list: tuple[int, ...] = (2, 4), box_order: int = 8,
) -> dict[str, Any]:
    """Compare naive unfitted boxcode GMRES against lifted composite GMRES."""
    if coeff is None:
        coeff = QuadraticCoeff(c0=1.5, c1=(0.4, -0.3), c2=0.6)
    exact, bdy = ExactLShapeSingularSolution(coeff), build_lshape_rcip_boundary()
    cp_k = ("rel_err_interior", "max_err_interior", "l2_density_err",
            "gmres_iters", "gmres_residual")
    naive, lifted = [], []
    for n_pu in n_per_unit_list:
        for depth, bucket in ((0, naive), (1, lifted)):
            r = solve_lshape_composite_ls(
                coeff, exact.eval_rhs, exact.eval_u, n_per_unit=n_pu,
                box_order=box_order, lift_depth=depth, exact_fn=exact.eval_u,
                bdy=bdy,
            )
            d = asdict(r)
            bucket.append({
                "n_per_unit": n_pu, "h": 1.0 / n_pu, "n_boxes": r.n_volume_boxes,
                "n_vol_dofs": r.n_volume_dofs, "n_bdy_dofs": r.n_boundary_dofs,
                **{k: d[k] for k in cp_k}, "solve_ms": round(r.solve_ms, 2),
            })
    def _rate(k: str) -> float:
        if len(naive) < 2 or naive[0][k] <= 0.0 or naive[-1][k] <= 0.0:
            return float("nan")
        dh = math.log(naive[0]["h"] / naive[-1]["h"])
        return float(math.log(naive[0][k] / naive[-1][k]) / dh)
    summary = []
    for nr, lr in zip(naive, lifted, strict=True):
        ne, le = nr["rel_err_interior"], lr["rel_err_interior"]
        nd, ld = nr["l2_density_err"], lr["l2_density_err"]
        summary.append({
            "n_per_unit": nr["n_per_unit"], "h": nr["h"], "n_boxes": nr["n_boxes"],
            "naive_rel_err": ne, "lifted_rel_err": le,
            "pot_error_reduction": float(ne / max(le, 1e-16)),
            "naive_l2_density_err": nd, "lifted_l2_density_err": ld,
            "density_error_reduction": float(nd / max(ld, 1e-16)),
            "naive_gmres_iters": nr["gmres_iters"],
            "lifted_gmres_iters": lr["gmres_iters"],
        })
    return {
        "domain": "2D_270deg_L_shape",
        "method_context": (
            "Truncated 1-step Multiple Reciprocity Method (Nowak & Brebbia 1989) "
            "with Almansi polynomial peeling coupled to unfitted coarse-box "
            "volume potentials"
        ),
        "box_order": box_order, "zero_volume_grading": True,
        "naive_lift0": naive, "composite_lifted": lifted,
        "per_level_summary": summary,
        "naive_empirical_density_rate": _rate("l2_density_err"),
        "naive_empirical_pot_rate": _rate("rel_err_interior"),
        "error_reduction_factor": summary[-1]["pot_error_reduction"],
        "density_error_reduction_factor": summary[-1]["density_error_reduction"],
    }


def _sphere_gl_grid(n_theta: int, l_max: int) -> tuple[_Arr, _Arr, _Arr, _Arr]:
    """Return unit-sphere GL-tensor ``(xyz, weights, y_mat, ell_arr)``."""
    mu, w_mu = _get_gl(n_theta)
    n_phi = 2 * n_theta
    tg, pg = np.meshgrid(np.arccos(mu), _ang(n_phi), indexing="ij")
    th, ph = tg.ravel(), pg.ravel()
    w_s2 = np.outer(w_mu, np.full(n_phi, 2.0 * np.pi / n_phi)).ravel()
    st = np.sin(th)
    xyz = np.stack([st * np.cos(ph), st * np.sin(ph), np.cos(th)], -1)
    return xyz, w_s2, *_real_spherical_harmonics_basis(th, ph, l_max)


def _cart_to_sph(pts: _Arr) -> tuple[_Arr, _Arr, _Arr]:
    """Convert 3D Cartesian points ``(..., 3)`` to spherical ``(r, theta, phi)``."""
    r = np.linalg.norm(pts, axis=-1)
    th = np.arccos(np.clip(pts[:, 2] / np.maximum(r, 1e-300), -1.0, 1.0))
    return r, th, np.mod(np.arctan2(pts[:, 1], pts[:, 0]), 2.0 * np.pi)


def _real_spherical_harmonics_basis(
    theta: _Arr, phi: _Arr, l_max: int
) -> tuple[_Arr, _Arr]:
    """Evaluate orthonormal real spherical harmonics ``Y_{l,m}(theta, phi)``."""
    ls = np.arange(l_max + 1, dtype=np.int64)
    ell_arr = np.repeat(ls, 2 * ls + 1)
    m_arr = np.concatenate([np.arange(-ell, ell + 1) for ell in range(l_max + 1)])
    am = np.abs(m_arr)
    yc = sph_harm_y(ell_arr[None], am[None], theta[:, None], phi[:, None])
    s2 = np.where(am % 2 == 1, -math.sqrt(2.0), math.sqrt(2.0))[None]
    ym = np.where(
        m_arr[None] == 0, yc.real,
        np.where(m_arr[None] > 0, s2 * yc.real, s2 * yc.imag),
    )
    return ym, ell_arr


def _ball_radial_basis(r: _Arr, ells: _Arr, k: float) -> _Arr:
    """Evaluate normalized radial harmonic/Helmholtz modes ``(M, L)``."""
    if k == 0.0:
        return r[:, None] ** ells[None]
    return spherical_jn(ells[None], k * r[:, None]) / spherical_jn(ells, k)[None]


def _cmm(a: _Arr, b: _Arr) -> _Arr:
    """Real-split complex matmul avoiding small-ZGEMM thread overhead."""
    if not (np.iscomplexobj(a) or np.iscomplexobj(b)):
        return a @ b
    ar, ai = np.ascontiguousarray(a.real), np.ascontiguousarray(a.imag)
    br, bi = np.ascontiguousarray(b.real), np.ascontiguousarray(b.imag)
    return (ar @ br - ai @ bi) + 1j * (ar @ bi + ai @ br)


def _eval_3d_almansi_green_lift(
    x_tgt: _Arr, x_bdy: _Arr, n_bdy: _Arr, w_bdy_quad: _Arr, w_trace: _Arr,
    dn_w_trace: _Arr, coeff: QuadraticCoeff, *, wavenumber: float = 0.0,
) -> _Arr:
    """Lift ``int_Omega G(x-y) c(y) w(y) dy`` to ``partial Omega`` in 3D."""
    diff = x_tgt[:, None, :] - x_bdy[None, :, :]
    r2 = np.sum(diff * diff, axis=-1)
    r = np.sqrt(np.maximum(r2, 1e-300))
    inv_r = np.where(r > 1e-14, 1.0 / r, 0.0)
    a0 = coeff.eval_points(x_tgt)[:, None]
    a1 = -(np.asarray(coeff.c1, dtype=np.float64)[None] + 2.0 * coeff.c2 * x_tgt)
    a1_z, a1_n = np.einsum("md,mnd->mn", a1, diff), np.einsum("md,nd->mn", a1, n_bdy)
    zn_r = np.einsum("mnd,nd->mn", diff, n_bdy) * inv_r
    if wavenumber == 0.0:
        h1, dh1 = r / (8.0 * np.pi), 1.0 / (8.0 * np.pi)
        fl, dfl = r / (16.0 * np.pi), 1.0 / (16.0 * np.pi)
        ki, dki = r2 * r / (48.0 * np.pi), r2 / (16.0 * np.pi)
    else:
        k, kr = wavenumber, wavenumber * r
        e = np.exp(1j * kr)
        h1, dh1 = (-1j / (8.0 * np.pi * k)) * e, e / (8.0 * np.pi)
        fl, dfl = (-1j / (16.0 * np.pi * k)) * e, e / (16.0 * np.pi)
        ki = ((-2j * kr * kr + 3.0 * kr + 3j) / (48.0 * np.pi * k**3)) * e
        dki = ((2.0 * kr * kr - 1j * kr) / (48.0 * np.pi * k**2)) * e
    k_val = a0 * h1 + a1_z * fl + coeff.c2 * ki
    dn_k = -a0 * zn_r * dh1 - (a1_n * fl + a1_z * zn_r * dfl) - coeff.c2 * zn_r * dki
    w = w_bdy_quad[None]
    return _cmm(dn_k * w, w_trace) - _cmm(k_val * w, dn_w_trace)


@dataclass(frozen=True)
class Ball3DCompositeLSResult:
    """Result summary for 3D closed-loop variable-coefficient GMRES solve."""

    pde: str
    wavenumber: float
    rel_err_interior: float
    max_err_interior: float
    gmres_iters: int
    gmres_residual: float
    n_volume_dofs: int
    n_boundary_dofs: int
    lift_enabled: bool
    solve_ms: float


def _build_radial_green(
    r_nodes: _Arr, ell: int, k: float, r_targets: _Arr | None = None
) -> _Arr:
    """Exact 1D radial volume Green's operator for spherical mode ``ell``."""
    n_r = len(r_nodes)
    ri = (r_nodes if r_targets is None else r_targets)[:, None]
    leg_inv = np.linalg.inv(legvander(2.0 * r_nodes - 1.0, n_r - 1))
    xq, wq = _get_gl(max(18 if r_targets is not None else 16, n_r + 6))
    sl, wl = 0.5 * ri * (xq + 1.0), 0.5 * ri * wq
    sr, wr = 0.5 * (1.0 - ri) * xq + 0.5 * (1.0 + ri), 0.5 * (1.0 - ri) * wq
    if k == 0.0:
        kl = (sl ** (ell + 2)) / ((2 * ell + 1) * (ri ** (ell + 1)))
        kr = (ri**ell) * (sr**2) / ((2 * ell + 1) * (sr ** (ell + 1)))
    else:
        h_ri = spherical_jn(ell, k * ri) + 1j * spherical_yn(ell, k * ri)
        h_sr = spherical_jn(ell, k * sr) + 1j * spherical_yn(ell, k * sr)
        kl = (1j * k) * spherical_jn(ell, k * sl) * h_ri * (sl * sl)
        kr = (1j * k) * spherical_jn(ell, k * ri) * h_sr * (sr * sr)
    return (
        np.einsum("mq,mqj->mj", kl * wl, legvander(2.0 * sl - 1.0, n_r - 1))
        + np.einsum("mq,mqj->mj", kr * wr, legvander(2.0 * sr - 1.0, n_r - 1))
    ) @ leg_inv


def _ball_3d_polar_lift_counts(l_bdy: int) -> tuple[int, int, int]:
    """Return ``(n_gamma_near, n_gamma_bdy, n_alpha)`` for polar 3D lifting."""
    return max(22, 2 * l_bdy + 10), max(20, 2 * l_bdy + 8), max(22, 2 * l_bdy + 2)


def solve_ball_3d_composite_ls(
    coeff: QuadraticCoeff, rhs_fn: _Fn1, bc_fn: _Fn1, *, wavenumber: float = 0.0,
    n_radial: int = 10, l_max: int = 8, n_theta_bdy: int = 20,
    lift_enabled: bool = True, rtol: float = 1e-12, maxiter: int = 80,
    exact_fn: _Fn1 | None = None,
) -> Ball3DCompositeLSResult:
    """Solve 3D variable-coefficient Laplace or Helmholtz PDE in the unit ball."""
    is_helm, l_bdy = wavenumber > 0.0, min(l_max, n_theta_bdy - 2)
    dtype = np.complex128 if is_helm else np.float64
    x_s2, w_s2, y_s2, ell_bdy = _sphere_gl_grid(n_theta_bdy, l_bdy)
    unit_v, w_ang, y_vol, _ = _sphere_gl_grid(l_max + 2, l_max)
    x_c, w_c, y_c, _ = _sphere_gl_grid(l_bdy + 2, l_bdy)
    ang_to_m, c_to_m = y_vol.T * w_ang[None], y_c.T * w_c[None]
    xi_r, wi_r = _get_gl(n_radial)
    r_nodes, r_w = 0.5 * (xi_r + 1.0), 0.5 * wi_r
    pts_vol = (r_nodes[:, None, None] * unit_v[None, :, :]).reshape(-1, 3)
    n_bdy, n_ang = len(ell_bdy), len(unit_v)
    n_vol, c_vol = n_radial * n_ang, coeff.eval_points(pts_vol)
    g_rad = [
        _build_radial_green(r_nodes, ell, wavenumber) for ell in range(l_max + 1)
    ]
    ells = np.arange(l_bdy + 1, dtype=np.int64)
    rad_l = _ball_radial_basis(r_nodes, ells, wavenumber)
    if not is_helm:
        v_bdy_rad = (r_nodes[None] ** (ells[:, None] + 2)) * r_w[None] / (
            2 * ells[:, None] + 1
        )
        dl_l, dtn_l = -(ells + 1.0) / (2.0 * ells + 1.0), ells.astype(np.float64)
    else:
        k = wavenumber
        jl_k, jl_p = spherical_jn(ells, k), spherical_jn(ells, k, derivative=True)
        hl_k = jl_k + 1j * spherical_yn(ells, k)
        hl_p = jl_p + 1j * spherical_yn(ells, k, derivative=True)
        v_bdy_rad = (1j * k) * hl_k[:, None] * (rad_l * jl_k[None]).T * (
            r_nodes**2 * r_w
        )[None]
        dl_l, dtn_l = 1j * (k * k) * jl_k * hl_p, k * jl_p / jl_k
    dl_eig, dtn_eig, rad_modes = dl_l[ell_bdy], dtn_l[ell_bdy], rad_l[:, ell_bdy]
    n_g_near, n_g_bdy, n_a_lift = _ball_3d_polar_lift_counts(l_bdy)
    def _polar_lift(x_tgt: _Arr, n_g: int, n_a: int) -> _Arr:
        xu, wu = _get_gl(n_g)
        uq, al = 0.5 * (xu + 1.0), _ang(n_a)
        tq = uq * uq
        cg = np.repeat(1.0 - 2.0 * tq**2, n_a)[:, None]
        sg1 = (2.0 * tq * np.sqrt(np.maximum(1.0 - tq**2, 0.0)))[:, None]
        sca, ssa = (sg1 * np.cos(al)).reshape(-1, 1), (
            sg1 * np.sin(al)
        ).reshape(-1, 1)
        wp = np.outer(4.0 * tq * uq * wu, np.full(n_a, 2.0 * np.pi / n_a)).ravel()
        out = np.zeros((len(x_tgt), n_bdy), dtype=dtype)
        for i, xt in enumerate(x_tgt):
            rt = float(np.linalg.norm(xt))
            e3 = np.array([0.0, 0.0, 1.0]) if rt < 1e-14 else xt / rt
            ref = [1.0, 0.0, 0.0] if abs(e3[0]) < 0.9 else [0.0, 1.0, 0.0]
            e1 = np.cross(e3, ref)
            e1 /= np.linalg.norm(e1)
            yp = cg * e3 + sca * e1 + ssa * np.cross(e3, e1)
            yb, _ = _real_spherical_harmonics_basis(*_cart_to_sph(yp)[1:], l_bdy)
            out[i] = _eval_3d_almansi_green_lift(
                xt[None], yp, yp, wp, yb, yb * dtn_eig[None],
                coeff, wavenumber=wavenumber,
            )[0]
        return out
    lifts: tuple[_Arr, _Arr] | None = None
    if lift_enabled:
        lv = np.zeros((n_vol, n_bdy), dtype=dtype)
        far = np.linalg.norm(pts_vol, axis=-1) <= 0.52
        if np.any(far):
            lv[far] = _eval_3d_almansi_green_lift(
                pts_vol[far], x_s2, x_s2, w_s2, y_s2, y_s2 * dtn_eig[None],
                coeff, wavenumber=wavenumber,
            )
        if np.any(~far):
            lv[~far] = _polar_lift(pts_vol[~far], n_g_near, n_a_lift)
        lifts = (lv, _cmm(c_to_m, _polar_lift(x_c, n_g_bdy, n_a_lift)))
    y_vol_bdy = y_vol[:, :n_bdy]
    rhs_vec = np.concatenate([
        np.asarray(rhs_fn(pts_vol), dtype=dtype),
        _cmm(c_to_m, np.asarray(bc_fn(x_c), dtype=dtype)),
    ])
    def _matvec(x_vec: _Arr) -> _Arr:
        rho_b, sig = x_vec[:n_vol], x_vec[n_vol:]
        rm = _cmm(rho_b.reshape(n_radial, n_ang), ang_to_m.T)
        vm, vb = np.zeros_like(rm, dtype=dtype), np.zeros(n_bdy, dtype=dtype)
        for ell in range(l_max + 1):
            sl = slice(ell * ell, (ell + 1) ** 2)
            vm[:, sl] = _cmm(g_rad[ell], rm[:, sl])
            if ell <= l_bdy:
                vb[sl] = _cmm(v_bdy_rad[ell : ell + 1], rm[:, sl])[0]
        v_vol, w0_bdy = _cmm(vm, y_vol.T).ravel(), dl_eig * sig
        if lifts is None:
            w0_v = _cmm(rad_modes * w0_bdy[None], y_vol_bdy.T).ravel()
            return np.concatenate([rho_b + c_vol * (v_vol + w0_v), w0_bdy + vb])
        return np.concatenate([
            rho_b + c_vol * (v_vol - _cmm(lifts[0], w0_bdy)),
            w0_bdy + vb - _cmm(lifts[1], w0_bdy),
        ])
    sol, n_iters, res_norm, solve_ms = _run_gmres(
        _matvec, rhs_vec, rtol=rtol, maxiter=maxiter, label="3D Ball"
    )
    chk = np.array([
        [0.25, -0.30, 0.18], [-0.40, 0.22, -0.25], [0.10, 0.45, 0.30],
        [-0.18, -0.35, 0.42], [0.52, -0.10, -0.20], [0.05, 0.12, -0.55],
    ])
    rho_m, w0_sol = sol[:n_vol].reshape(n_radial, n_ang) @ ang_to_m.T, (
        dl_eig * sol[n_vol:]
    )
    r_chk, th_chk, ph_chk = _cart_to_sph(chk)
    yc_v, _ = _real_spherical_harmonics_basis(th_chk, ph_chk, l_max)
    v_chk = np.zeros(len(chk), dtype=dtype)
    for ell in range(l_max + 1):
        sl = slice(ell * ell, (ell + 1) ** 2)
        g_e = _build_radial_green(r_nodes, ell, wavenumber, r_chk)
        v_chk += np.sum(_cmm(g_e, rho_m[:, sl]) * yc_v[:, sl], axis=1)
    rad_c = _ball_radial_basis(r_chk, ells, wavenumber)[:, ell_bdy]
    u_chk = v_chk + (rad_c * yc_v[:, :n_bdy]) @ w0_sol
    if lift_enabled:
        u_chk -= _eval_3d_almansi_green_lift(
            chk, x_s2, x_s2, w_s2, y_s2 @ w0_sol, y_s2 @ (dtn_eig * w0_sol),
            coeff, wavenumber=wavenumber,
        )
    rel_err = max_err = float("nan")
    if exact_fn is not None:
        u_ex = np.asarray(exact_fn(chk), dtype=dtype)
        err = u_chk - u_ex
        rel_err, max_err = _rel_err(err, u_ex), float(np.max(np.abs(err)))
    return Ball3DCompositeLSResult(
        "helmholtz_3d" if is_helm else "laplace_3d", float(wavenumber),
        rel_err, max_err, n_iters, res_norm, n_vol, n_bdy, lift_enabled, solve_ms,
    )


def make_3d_ball_manufactured_problem(
    coeff: QuadraticCoeff, *, wavenumber: float = 0.0
) -> tuple[_Fn1, _Fn1, _Fn1]:
    """Build exact 3D variable-coefficient Laplace or Helmholtz test problem."""
    is_helm, ctr = wavenumber > 0.0, np.array([-0.10, 0.08, -0.06])
    ls, cols = np.array([1, 2, 3, 4]), np.array([2, 7, 10, 23])
    amps = np.array([0.45, 0.60, -0.45, 0.35])
    def exact_u(pts: _Arr) -> _Arr:
        u_sm = np.exp(-0.25 * np.sum((pts - ctr[None]) ** 2, -1))
        r, th, ph = _cart_to_sph(pts)
        ym, _ = _real_spherical_harmonics_basis(th, ph, 4)
        base = u_sm.astype(np.complex128) if is_helm else u_sm
        return base + (_ball_radial_basis(r, ls, wavenumber) * ym[:, cols]) @ amps
    def rhs_f(pts: _Arr) -> _Arr:
        r2 = np.sum((pts - ctr[None]) ** 2, -1)
        u_sm = np.exp(-0.25 * r2)
        nl = -(0.25 * r2 - 1.5) * u_sm
        bulk = (nl - wavenumber**2 * u_sm).astype(np.complex128) if is_helm else nl
        return bulk + coeff.eval_points(pts) * exact_u(pts)
    return exact_u, rhs_f, exact_u


def verify_cube_3d_almansi_green_lift(
    coeff: QuadraticCoeff, *, n_face_gl: int = 16, box_order_ref: int = 10
) -> dict[str, Any]:
    """Verify exact 6-face 3D Almansi Green lifting on ``[-0.5, 0.5]^3``."""
    t0 = time.perf_counter()
    xi_f, wi_f = _get_gl(n_face_gl)
    uf, vf = (a.ravel() for a in np.meshgrid(0.5 * xi_f, 0.5 * xi_f, indexing="ij"))
    x_f, n_f = np.zeros((6, len(uf), 3)), np.zeros((6, len(uf), 3))
    for k, (ax, sgn) in enumerate((a, s) for a in range(3) for s in (-1.0, 1.0)):
        x_f[k, :, ax], n_f[k, :, ax] = 0.5 * sgn, sgn
        x_f[k, :, (ax + 1) % 3], x_f[k, :, (ax + 2) % 3] = uf, vf
    x_f, n_f = x_f.reshape(-1, 3), n_f.reshape(-1, 3)
    w_f = np.tile(np.outer(0.5 * wi_f, 0.5 * wi_f).ravel(), 6)
    pole = np.array([1.35, 1.15, -1.05])
    def _wg(pts: _Arr) -> tuple[_Arr, _Arr]:
        dp, x0, x1, x2 = pts - pole[None], pts[:, 0], pts[:, 1], pts[:, 2]
        r = np.linalg.norm(dp, axis=-1)
        gw = -0.6 * dp / ((r**3)[:, None]) + np.column_stack([
            0.8 * x0 + 0.5 * x1 * x2, -0.8 * x1 + 0.5 * x0 * x2, 0.5 * x0 * x1
        ])
        return 0.6 / r + 0.4 * (x0 * x0 - x1 * x1) + 0.5 * x0 * x1 * x2, gw
    wf, gwf = _wg(x_f)
    chk = np.array([
        [0.12, -0.18, 0.20], [-0.22, 0.14, -0.16], [0.24, 0.18, -0.10],
        [-0.14, -0.20, 0.22], [0.02, 0.05, -0.24],
    ])
    v_lift = _eval_3d_almansi_green_lift(
        chk, x_f, n_f, w_f, wf, np.sum(gwf * n_f, -1), coeff
    )
    xr, _, leg_r = _get_gl_full(box_order_ref)
    g3 = np.meshgrid(0.5 * xr, 0.5 * xr, 0.5 * xr, indexing="ij")
    pts_r = np.stack([a.ravel() for a in g3], -1)
    v_ref = _eval_box_potential(
        (chk[:, 0] / 0.5, chk[:, 1] / 0.5, chk[:, 2] / 0.5),
        1.0, box_order_ref, leg_r, tensor=False,
    ) @ (coeff.eval_points(pts_r) * _wg(pts_r)[0])
    err = v_lift - v_ref
    return {
        "domain": "cube_3d_[-0.5,0.5]^3", "n_surface_nodes": len(x_f),
        "n_volume_boxes": 0, "rel_err_vs_3d_box_ref": _rel_err(err, v_ref),
        "max_err_vs_3d_box_ref": float(np.max(np.abs(err))),
        "eval_ms": round((time.perf_counter() - t0) * 1e3, 2),
    }
