# SPDX-License-Identifier: MIT
"""Intrinsic 2D/3D local-ball quadrature, correction plans, and evaluators."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy import special
from scipy.spatial import KDTree as cKDTree

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.unified_boxcode import _local_ball_kernels as _lbk
from volumential.fmm.unified_boxcode.local_ball_layer.meshes import (
    CurvePanelMesh2D,
    LayerKernelKind,
    PotentialKind,
    SurfacePanelMesh3D,
)
from volumential.fmm.unified_boxcode.windows import (
    KernelKind,
    eval_free_space_kernel,
)


def _lagrange_matrix_1d(src_nodes: np.ndarray, eval_pts: np.ndarray) -> np.ndarray:
    """Build 1D barycentric Lagrange interpolation matrix ``(M, len(src))``."""
    x, t = np.asarray(src_nodes, np.float64), np.asarray(eval_pts, np.float64)
    dx = x[:, None] - x[None]
    np.fill_diagonal(dx, 1.0)
    dt = t[:, None] - x[None]
    exact = np.abs(dt) < 1e-14
    terms = (1.0 / np.prod(dx, axis=1))[None] / np.where(exact, 1.0, dt)
    mat = terms / np.sum(terms, axis=1, keepdims=True)
    er = np.any(exact, axis=1)
    mat[er] = exact[er].astype(np.float64)
    return np.ascontiguousarray(mat, np.float64)


def _graded_rule_1d(
    a: float, b: float, sing_at_left: bool, *, n_grade: int, q_sub: int,
    ratio: float = 0.25,
) -> tuple[np.ndarray, np.ndarray]:
    """Composite dyadically graded Gauss--Legendre rule on ``[a, b]``."""
    gl_x, gl_w = leggauss(q_sub)
    length = b - a
    cuts = np.array([0.0, *(ratio**k for k in range(n_grade - 1, -1, -1))])
    x0, x1 = (
        (a + cuts[:-1] * length, a + cuts[1:] * length)
        if sing_at_left
        else (b - cuts[1:] * length, b - cuts[:-1] * length)
    )
    mid, half = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
    return (
        (mid[:, None] + half[:, None] * gl_x[None]).ravel(),
        (half[:, None] * gl_w[None]).ravel(),
    )


def _build_d4_permutations(q_ord: int) -> tuple[np.ndarray, np.ndarray]:
    """Return all 8 :math:`D_4` node permutations and corner permutations."""
    perms = np.empty((8, q_ord * q_ord), np.int32)
    c_perms = np.empty((8, 4), np.int32)
    g = np.arange(q_ord, dtype=np.int32)
    iu, iv = np.meshgrid(g, g, indexing="ij")
    cu, cv = np.array([0, 1, 0, 1], np.int32), np.array([0, 0, 1, 1], np.int32)
    for pid in range(8):
        swap, fu, fv = bool(pid & 4), bool(pid & 2), bool(pid & 1)
        su, sv = (q_ord - 1 - iu if fu else iu), (q_ord - 1 - iv if fv else iv)
        scu, scv = (1 - cu if fu else cu), (1 - cv if fv else cv)
        if swap:
            su, sv, scu, scv = sv, su, scv, scu
        perms[pid], c_perms[pid] = (su * q_ord + sv).ravel(), scv * 2 + scu
    return perms, c_perms


def _duffy_square_rule(
    xi0: float, eta0: float, *, n_rad: int, n_ang: int,
    delta_sinh: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build polar/sinh Duffy rule on ``[-1, 1]^2`` around ``(xi0, eta0)``."""
    gl_s, gw_s = leggauss(n_rad)
    gl_th, gw_th = leggauss(n_ang)
    if delta_sinh is not None:
        d = max(float(delta_sinh), 1e-4)
        t_max = math.asinh(1.0 / d)
        tau = 0.5 * t_max * (gl_s + 1.0)
        s_vals, ds_w = d * np.sinh(tau), 0.5 * t_max * d * np.cosh(tau) * gw_s
    else:
        s_vals, ds_w = 0.5 * (gl_s + 1.0), 0.5 * gw_s
    xi_l, eta_l, w_l = [], [], []
    for h_p, s_p, par0, is_xi in (
        (1.0 - xi0, 1.0, eta0, True), (1.0 + xi0, -1.0, eta0, True),
        (1.0 - eta0, 1.0, xi0, False), (1.0 + eta0, -1.0, xi0, False),
    ):
        if h_p <= 1e-12:
            continue
        p0, p1 = math.asinh((-1.0 - par0) / h_p), math.asinh((1.0 - par0) / h_p)
        if p0 < -0.25 and p1 > 0.25 and (p1 - p0) > 2.5 and n_ang >= 8:
            gx_l, gw_l = leggauss(n_ang // 2)
            gx_h, gw_h = leggauss(n_ang - n_ang // 2)
            psi = np.concatenate([0.5 * p0 * (1.0 - gx_l), 0.5 * p1 * (1.0 + gx_h)])
            w_psi = np.concatenate([0.5 * (-p0) * gw_l, 0.5 * p1 * gw_h])
        else:
            ph = 0.5 * (p1 - p0)
            psi, w_psi = 0.5 * (p0 + p1) + ph * gl_th, ph * gw_th
        ss = s_vals[:, None]
        par = par0 + ss * (h_p * np.sinh(psi))[None]
        b0 = xi0 if is_xi else eta0
        perp = np.broadcast_to(b0 + ss * (s_p * h_p), par.shape)
        w_tri = (ds_w * s_vals)[:, None] * (w_psi * h_p * h_p * np.cosh(psi))[None]
        xi_l.append((perp if is_xi else par).ravel())
        eta_l.append((par if is_xi else perp).ravel())
        w_l.append(w_tri.ravel())
    return np.concatenate(xi_l), np.concatenate(eta_l), np.concatenate(w_l)


def _build_3d_ref_duffy_tables(
    quad_order: int, tol: float
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Build canonical SW-quadrant Duffy and sinh-Duffy interpolation tables."""
    gl_x = leggauss(quad_order)[0]
    hq = quad_order // 2
    n_t, n_b = hq * hq, quad_order * quad_order
    nr_s, na_s, nr_n, na_n = (10, 16, 10, 12) if tol < 1e-7 else (8, 12, 8, 10)
    tabs = {
        nm: (np.empty((n_t, m, n_b)), np.empty((n_t, m)))
        for nm, m in (
            ("self", 4 * nr_s * na_s), ("edge1", 3 * nr_n * na_n),
            ("edge2", 3 * nr_n * na_n), ("corner", 2 * nr_n * na_n),
        )
    }
    for a in range(n_t):
        xi_a, eta_a = float(gl_x[a // hq]), float(gl_x[a % hq])
        for nm, x0, y0, nr, na, dl in (
            ("self", xi_a, eta_a, nr_s, na_s, None),
            ("edge1", -1.0, eta_a, nr_n, na_n, max(0.5 * (1.0 + xi_a), 0.01)),
            ("edge2", xi_a, -1.0, nr_n, na_n, max(0.5 * (1.0 + eta_a), 0.01)),
            ("corner", -1.0, -1.0, nr_n, na_n,
             max(0.5 * math.hypot(1.0 + xi_a, 1.0 + eta_a), 0.01)),
        ):
            xs, ys, ws = _duffy_square_rule(x0, y0, n_rad=nr, n_ang=na,
                                            delta_sinh=dl)
            lu, lv = _lagrange_matrix_1d(gl_x, xs), _lagrange_matrix_1d(gl_x, ys)
            tabs[nm][0][a] = (lu[:, :, None] * lv[:, None, :]).reshape(len(xs), n_b)
            tabs[nm][1][a] = ws
    return {k: (np.ascontiguousarray(v[0]), np.ascontiguousarray(v[1]))
            for k, v in tabs.items()}


def _build_3d_quadrant_topology(
    mesh: SurfacePanelMesh3D,
) -> dict[str, np.ndarray]:
    """Build ``D_4``-canonical 4-quadrant local-ball topology for *mesh*."""
    q_ord, n_p = mesh.quad_order, mesh.n_panels
    hq, n_q = q_ord // 2, 4 * n_p
    d4_p, d4_c = _build_d4_permutations(q_ord)
    qkeys = np.rint(mesh.panel_corners / max(mesh.min_panel_h * 1e-4, 1e-10)).astype(
        np.int64
    )
    vmap: dict[tuple[int, ...], int] = {}
    pan_vids, v2p = np.empty((n_p, 4), np.int32), {}
    for p in range(n_p):
        for ci in range(4):
            vid = vmap.setdefault(tuple(map(int, qkeys[p, ci])), len(vmap))
            pan_vids[p, ci] = vid
            v2p.setdefault(vid, []).append(p)

    sw = (np.arange(hq, dtype=np.int32)[:, None] * q_ord + np.arange(hq)).ravel()
    qt_pan, qt_nod = np.empty(n_q, np.int32), np.empty((n_q, hq * hq), np.int32)
    qs_pan, qs_prm = np.zeros((n_q, 4), np.int32), np.zeros((n_q, 4), np.int32)
    q_msk = np.zeros((n_q, 4))

    def _orient(pan: int, v00: int, vo: int | None = None, sl: int = 0) -> int:
        pv = pan_vids[pan]
        for pid in range(8):
            cp = d4_c[pid]
            if pv[cp[0]] == v00 and (vo is None or pv[cp[sl]] == vo):
                return pid
        raise RuntimeError(f"Failed to orient neighbor panel {pan} for vertex {v00}")

    for p in range(n_p):
        pv = pan_vids[p]
        for q_off, spid in enumerate((0, 2, 1, 3)):
            qi, cp = 4 * p + q_off, d4_c[spid]
            vc, ve2, ve1 = int(pv[cp[0]]), int(pv[cp[1]]), int(pv[cp[2]])
            qt_pan[qi], qt_nod[qi] = p, d4_p[spid, sw]
            qs_pan[qi, 0], qs_prm[qi, 0], q_msk[qi, 0] = p, spid, 1.0
            e1 = e2 = cor = -1
            for nb in v2p[vc]:
                if nb != p:
                    nbv = set(pan_vids[nb].tolist())
                    if ve1 in nbv:
                        e1 = nb
                    elif ve2 in nbv:
                        e2 = nb
                    else:
                        cor = nb
            for sl_i, nbp, vo, c_sl in (
                (1, e1, ve1, 2), (2, e2, ve2, 1), (3, cor, None, 0)
            ):
                if nbp >= 0:
                    qs_pan[qi, sl_i], q_msk[qi, sl_i] = nbp, 1.0
                    qs_prm[qi, sl_i] = _orient(nbp, vc, vo, c_sl)

    q2f = (qt_pan[:, None] * (q_ord * q_ord) + qt_nod).reshape(-1)
    f2q = np.empty_like(q2f)
    f2q[q2f] = np.arange(len(q2f), dtype=np.int32)
    return {
        k: np.ascontiguousarray(v) for k, v in (
            ("d4_perms", d4_p), ("quad_t_pan", qt_pan), ("quad_t_nodes", qt_nod),
            ("quad_s_pans", qs_pan), ("quad_s_perms", qs_prm), ("quad_masks", q_msk),
            ("quad_to_flat", q2f), ("flat_to_quad", f2q),
        )
    }


def _eval_dl_kernel_2d(
    dx: np.ndarray, dy: np.ndarray, nx: np.ndarray, ny: np.ndarray, *,
    kernel_type: KernelKind, param: float,
) -> np.ndarray:
    """Evaluate 2D double-layer kernel :math:`\\partial_{n_y} G(x - y)`."""
    r2, ndot = dx * dx + dy * dy, dx * nx + dy * ny
    nz, sr2 = r2 > 1e-28, np.where(r2 > 1e-28, r2, 1.0)
    if kernel_type == "laplace":
        return np.where(nz, ndot / (2.0 * math.pi * sr2), 0.0)
    r = np.sqrt(sr2)
    fac = (
        param * special.k1(param * r) / (2.0 * math.pi * r)
        if kernel_type == "yukawa"
        else 0.25j * param * special.hankel1(1, param * r) / r
    )
    return np.where(nz, fac * ndot, 0.0)


@dataclass(frozen=True)
class LocalBallPlan2D:
    """Precomputed 2D panel-local singular correction plan."""

    c_re: np.ndarray
    c_im: np.ndarray | None
    pan_nbrs: np.ndarray
    mask_r: float
    setup_ms: float
    is_stokeslet: bool = False


@dataclass(frozen=True)
class LocalBallPlan3D:
    """Precomputed 3D quadrant Duffy / sinh-Duffy local-ball correction plan."""

    c_re: np.ndarray
    c_im: np.ndarray | None
    topo: dict[str, np.ndarray]
    is_stokeslet: bool
    mask_r: float
    setup_ms: float


def _clamp_mask_radius(
    pts: np.ndarray, r_cand: float, nl_fn: Callable[[np.ndarray], np.ndarray]
) -> float:
    """Shrink *r_cand* below the nearest non-local node pair distance."""
    pairs = cKDTree(pts).query_pairs(r=r_cand, output_type="ndarray")
    if len(pairs) == 0:
        return r_cand
    nl = nl_fn(pairs)
    if not np.any(nl):
        return r_cand
    bad = pairs[nl]
    return max(
        0.0,
        0.9 * float(np.min(np.linalg.norm(pts[bad[:, 0]] - pts[bad[:, 1]], axis=1))),
    )


def _safe_local_mask_radius_2d(
    mesh: CurvePanelMesh2D, requested_r: float
) -> float:
    """Clamp *requested_r* so no non-neighbor panel node lies inside ``mask_r``."""
    q, n_p = mesh.quad_order, mesh.n_panels
    return 0.0 if requested_r <= 0.0 else _clamp_mask_radius(
        mesh.nodes, min(float(requested_r), 0.92 * mesh.min_panel_h),
        lambda p: np.minimum(
            (p[:, 0] // q - p[:, 1] // q) % n_p, (p[:, 1] // q - p[:, 0] // q) % n_p
        ) > 1,
    )


def _safe_local_mask_radius_3d(
    mesh: SurfacePanelMesh3D, topo: dict[str, np.ndarray], requested_r: float
) -> float:
    """Clamp *requested_r* so no non-local panel node lies inside ``mask_r``."""
    if requested_r <= 0.0:
        return 0.0
    n_b = mesh.quad_order * mesh.quad_order
    f2q, q_sp, q_m = (
        topo["flat_to_quad"] // (n_b // 4), topo["quad_s_pans"], topo["quad_masks"]
    )
    return _clamp_mask_radius(
        mesh.nodes, min(float(requested_r), 0.48 * mesh.min_panel_h),
        lambda p: ~(
            np.any((q_sp[f2q[p[:, 0]]] == (p[:, 1] // n_b)[:, None])
                   & (q_m[f2q[p[:, 0]]] > 0.5), axis=1)
            & np.any((q_sp[f2q[p[:, 1]]] == (p[:, 0] // n_b)[:, None])
                     & (q_m[f2q[p[:, 1]]] > 0.5), axis=1)
        ),
    )


def _apply_complex_blocks(
    c_re: np.ndarray, c_im: np.ndarray | None, sigma: np.ndarray,
    apply_real: Callable[[np.ndarray, np.ndarray], np.ndarray],
) -> np.ndarray:
    """Apply real/complex operator ``(c_re + i c_im)`` to real/complex *sigma*."""
    s_re = np.ascontiguousarray(np.real(sigma), np.float64)
    out_re, out_im = apply_real(c_re, s_re), (
        apply_real(c_im, s_re) if c_im is not None else None
    )
    if np.iscomplexobj(sigma):
        s_im = np.ascontiguousarray(np.imag(sigma), np.float64)
        add_im = apply_real(c_re, s_im)
        out_im = add_im if out_im is None else (out_im + add_im)
        out_re = out_re - apply_real(c_im, s_im) if c_im is not None else out_re
    return (out_re + 1j * out_im) if out_im is not None else out_re


def _apply_local_ball_core(
    c_re: np.ndarray, c_im: np.ndarray | None, density: np.ndarray, *,
    dim: int, is_stokeslet: bool, n_p: int, n_q: int, n_t: int, n_b: int,
    s_pans: np.ndarray, s_perms: np.ndarray, perms: np.ndarray,
    f2q: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    """Unified 2D/3D local-ball block contraction using compiled Loopty-C."""
    t0, use_c = time.perf_counter(), native_c_available()
    n_vec = dim if is_stokeslet else 1
    is_mrhs = density.ndim == (3 if is_stokeslet else 2)
    n_rhs = int(density.shape[-1]) if is_mrhs else 1
    fn = (
        {
            (2, False): _lbk.compile_local_ball_apply_2d_mrhs_c,
            (2, True): _lbk.compile_local_ball_apply_2d_stokeslet_mrhs_c,
            (3, False): _lbk.compile_local_ball_apply_3d_scalar_mrhs_c,
            (3, True): _lbk.compile_local_ball_apply_3d_stokeslet_mrhs_c,
        }[(dim, is_stokeslet)]("float64")
        if use_c
        else None
    )

    def _run(c_blk: np.ndarray, s_r: np.ndarray) -> np.ndarray:
        c5 = c_blk if is_stokeslet else c_blk[:, :, None]
        s_p = np.ascontiguousarray(
            np.moveaxis(s_r.reshape(n_p, n_b, n_vec, n_rhs), 2, 1), np.float64
        )
        if fn is not None:
            q_out = np.empty((n_q, n_vec, n_t, n_rhs), np.float64)
            fn(c5, s_pans, s_perms, perms, s_p, np.float64(0.0), q_out)
        else:
            sg = s_p[s_pans]
            if is_stokeslet:
                e = np.einsum
                q_out = np.stack([
                    e("psab,psbr->par", c5[:, :, 0], sg[:, :, 0])
                    + e("psab,psbr->par", c5[:, :, 1], sg[:, :, 1]),
                    e("psab,psbr->par", c5[:, :, 1], sg[:, :, 0])
                    + e("psab,psbr->par", c5[:, :, 2], sg[:, :, 1]),
                ], axis=1)
            else:
                q_out = np.einsum("psab,psbr->par", c_blk, sg[:, :, 0])[:, None]
        res = np.moveaxis(q_out, 1, 2).reshape(-1, n_vec, n_rhs)
        res = res[f2q] if f2q is not None else res
        if is_stokeslet:
            return np.ascontiguousarray(res if is_mrhs else res[:, :, 0])
        return np.ascontiguousarray(res[:, 0, :] if is_mrhs else res[:, 0, 0])

    return (
        _apply_complex_blocks(c_re, c_im, density, _run),
        (time.perf_counter() - t0) * 1e3,
    )


def build_local_ball_plan_2d(
    mesh: CurvePanelMesh2D, *, kernel_type: LayerKernelKind,
    param: float = 0.0, potential_kind: PotentialKind = "single",
    tol: float = 1e-6, mask_r: float = 0.0,
) -> LocalBallPlan2D:
    """Build exact 2D graded Gauss--Legendre local-ball correction matrices."""
    t0, n_p, q = time.perf_counter(), mesh.n_panels, mesh.quad_order
    gl_x = leggauss(q)[0]
    is_stokes = kernel_type == "stokeslet" or potential_kind == "stokeslet"
    is_cplx = (not is_stokes) and (kernel_type == "helmholtz")
    eff_mask_r = _safe_local_mask_radius_2d(mesh, mask_r)
    sub_r2 = max(1e-28, eff_mask_r * eff_mask_r)
    if potential_kind == "double" and not is_stokes:
        ng_s, qs_s, ng_n, qs_n = (3, 14, 3, 14) if tol < 1e-7 else (2, 12, 2, 12)
    else:
        ng_s, qs_s, ng_n, qs_n = (12, 8, 6, 12) if tol < 1e-7 else (9, 6, 5, 10)
    sr = [
        (np.concatenate([xl, xr]), np.concatenate([wl, wr]))
        for xa in gl_x
        for (xl, wl), (xr, wr) in [(
            _graded_rule_1d(-1.0, float(xa), False, n_grade=ng_s, q_sub=qs_s),
            _graded_rule_1d(float(xa), 1.0, True, n_grade=ng_s, q_sub=qs_s),
        )]
    ]
    s_xi, s_w = np.stack([r[0] for r in sr]), np.stack([r[1] for r in sr])
    s_l = np.stack([_lagrange_matrix_1d(gl_x, r[0]) for r in sr])
    xi_l, w_l = _graded_rule_1d(-1.0, 1.0, False, n_grade=ng_n, q_sub=qs_n)
    xi_r, w_r = _graded_rule_1d(-1.0, 1.0, True, n_grade=ng_n, q_sub=qs_n)
    l_l, l_r = _lagrange_matrix_1d(gl_x, xi_l), _lagrange_matrix_1d(gl_x, xi_r)
    th_m = 0.5 * (mesh.theta_edges[:-1] + mesh.theta_edges[1:])
    th_h = 0.5 * (mesh.theta_edges[1:] - mesh.theta_edges[:-1])
    ar = np.arange(n_p, dtype=np.int32)
    pan_nbrs = np.ascontiguousarray(
        np.column_stack([(ar - 1) % n_p, ar, (ar + 1) % n_p]), np.int32
    )
    nodes_p, norms_p = mesh.nodes.reshape(n_p, q, 2), mesh.normals.reshape(n_p, q, 2)
    w_p = mesh.quad_weights.reshape(n_p, q)
    scalar_k: KernelKind = (
        "laplace" if kernel_type in ("laplace", "stokeslet")
        else ("yukawa" if kernel_type == "yukawa" else "helmholtz")
    )
    inv_4pi, n_comp = 1.0 / (4.0 * math.pi), (3 if is_stokes else 1)
    c_all = np.zeros(
        (n_p, 3, n_comp, q, q), dtype=np.complex128 if is_cplx else np.float64
    )

    def _eval_k(
        dx: np.ndarray, dy: np.ndarray, nx: np.ndarray, ny: np.ndarray, r2m: float
    ) -> tuple[np.ndarray, ...]:
        r2 = dx * dx + dy * dy
        nz, sr2 = r2 > r2m, np.where(r2 > r2m, r2, 1.0)
        if is_stokes:
            lt = np.where(nz, -0.5 * inv_4pi * np.log(sr2), 0.0)
            ir2 = np.where(nz, inv_4pi / sr2, 0.0)
            return (lt + dx * dx * ir2, dx * dy * ir2, lt + dy * dy * ir2)
        kv = (
            _eval_dl_kernel_2d(dx, dy, nx, ny, kernel_type=scalar_k, param=param)
            if potential_kind == "double"
            else eval_free_space_kernel(
                np.sqrt(sr2), dim=2, kernel_type=scalar_k, param=param
            )
        )
        return (np.where(nz, kv, 0.0),)

    for p0 in range(0, n_p, 256):
        pids = np.arange(p0, min(n_p, p0 + 256))
        tx, ty = nodes_p[pids, :, 0], nodes_p[pids, :, 1]
        for slot, xi_s, w_s, l_s, is_self in (
            (1, s_xi, s_w, s_l, True), (0, xi_l[None], w_l[None], l_l, False),
            (2, xi_r[None], w_r[None], l_r, False),
        ):
            nids = pids if is_self else pan_nbrs[pids, slot]
            yc, yn, ys = mesh.eval_param(
                th_m[nids, None, None] + th_h[nids, None, None] * xi_s[None]
            )
            wf = ys * th_h[nids, None, None] * w_s[None]
            ks = _eval_k(
                tx[:, :, None] - yc[:, :, :, 0], ty[:, :, None] - yc[:, :, :, 1],
                yn[:, :, :, 0], yn[:, :, :, 1], 1e-28,
            )
            ksm = _eval_k(
                tx[:, :, None] - nodes_p[nids, None, :, 0],
                ty[:, :, None] - nodes_p[nids, None, :, 1],
                norms_p[nids, None, :, 0], norms_p[nids, None, :, 1], sub_r2,
            )
            for c in range(n_comp):
                ws = (
                    np.einsum("pqm,qmb->pqb", ks[c] * wf, l_s)
                    if is_self else (ks[c] * wf) @ l_s
                )
                c_all[pids, slot, c] = ws - ksm[c] * w_p[nids, None]

    c_out = c_all if is_stokes else c_all[:, :, 0]
    c_im = np.ascontiguousarray(np.imag(c_out), np.float64) if is_cplx else None
    return LocalBallPlan2D(
        c_re=np.ascontiguousarray(np.real(c_out), np.float64), c_im=c_im,
        pan_nbrs=pan_nbrs, mask_r=eff_mask_r,
        setup_ms=(time.perf_counter() - t0) * 1e3, is_stokeslet=is_stokes,
    )


def apply_local_ball_2d(
    plan: LocalBallPlan2D, sigma: np.ndarray
) -> tuple[np.ndarray, float]:
    """Apply 2D local-ball correction plan to scalar or Stokeslet density."""
    n_p, q = plan.c_re.shape[0], plan.c_re.shape[-1]
    return _apply_local_ball_core(
        plan.c_re, plan.c_im, sigma, dim=2, is_stokeslet=plan.is_stokeslet,
        n_p=n_p, n_q=n_p, n_t=q, n_b=q, s_pans=plan.pan_nbrs,
        s_perms=np.zeros((n_p, 3), np.int32),
        perms=np.arange(q, dtype=np.int32)[None], f2q=None,
    )


def build_local_ball_plan_3d(
    mesh: SurfacePanelMesh3D, *, kernel_type: LayerKernelKind,
    param: float = 0.0, potential_kind: PotentialKind = "single",
    tol: float = 1e-6, mask_r: float = 0.0,
) -> LocalBallPlan3D:
    """Build 3D quadrant Duffy + sinh-Duffy local-ball correction plan."""
    if not native_c_available():
        raise RuntimeError(
            "3D local-ball Duffy builder requires the Native-C Loopty backend"
        )
    t0, topo = time.perf_counter(), _build_3d_quadrant_topology(mesh)
    eff_r = _safe_local_mask_radius_3d(mesh, topo, mask_r)
    sub_r2 = max(1e-28, eff_r * eff_r)
    ref_tabs = _build_3d_ref_duffy_tables(mesh.quad_order, tol)
    n_q, n_t, n_b = (
        len(topo["quad_t_pan"]), (mesh.quad_order // 2) ** 2,
        mesh.quad_order * mesh.quad_order,
    )
    pan_data = np.ascontiguousarray(np.stack([
        mesh.panel_nodes[:, :, 0], mesh.panel_nodes[:, :, 1],
        mesh.panel_nodes[:, :, 2], mesh.panel_jacobians, mesh.panel_weights,
        mesh.panel_normals[:, :, 0], mesh.panel_normals[:, :, 1],
        mesh.panel_normals[:, :, 2],
    ], axis=1), np.float64)
    is_st = kernel_type == "stokeslet" or potential_kind == "stokeslet"
    if is_st:
        fn, n_comp, inv_s, is_cplx = (
            _lbk.compile_local_ball_build_3d_stokeslet_c(), 6, 1.0 / (8.0 * math.pi),
            False,
        )
    else:
        kid = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[kernel_type]
        fn = _lbk.compile_local_ball_build_3d_scalar_c(
            kid, int(potential_kind == "double")
        )
        n_comp, inv_s, is_cplx = 2, 1.0 / (4.0 * math.pi), kid == 2

    c_all = np.empty((n_q, 4, n_comp, n_t, n_b), np.float64)
    for si, nm in enumerate(("self", "edge1", "edge2", "corner")):
        l_ref, w_ref = ref_tabs[nm]
        c_slot = np.empty((n_q, n_comp, n_t, n_b), np.float64)
        fn(
            pan_data, topo["quad_t_pan"], topo["quad_t_nodes"],
            *(np.ascontiguousarray(topo[k][:, si])
              for k in ("quad_s_pans", "quad_s_perms", "quad_masks")),
            topo["d4_perms"], l_ref, w_ref, np.float64(param), np.float64(inv_s),
            np.float64(sub_r2), np.float64(1e-28), np.float64(1.0), np.float64(0.0),
            c_slot,
        )
        c_all[:, si] = c_slot
    c_re = c_all if is_st else c_all[:, :, 0]
    return LocalBallPlan3D(
        c_re=np.ascontiguousarray(c_re, np.float64),
        c_im=np.ascontiguousarray(c_all[:, :, 1]) if is_cplx else None,
        topo=topo, is_stokeslet=is_st, mask_r=eff_r,
        setup_ms=(time.perf_counter() - t0) * 1e3,
    )


def apply_local_ball_3d(
    plan: LocalBallPlan3D, density: np.ndarray
) -> tuple[np.ndarray, float]:
    """Apply 3D quadrant local-ball correction blocks to scalar or Stokes density."""
    topo = plan.topo
    n_q, n_t = len(topo["quad_t_pan"]), topo["quad_t_nodes"].shape[1]
    return _apply_local_ball_core(
        plan.c_re, plan.c_im, density, dim=3, is_stokeslet=plan.is_stokeslet,
        n_p=n_q // 4, n_q=n_q, n_t=n_t, n_b=n_t * 4,
        s_pans=topo["quad_s_pans"], s_perms=topo["quad_s_perms"],
        perms=topo["d4_perms"], f2q=topo["flat_to_quad"],
    )
