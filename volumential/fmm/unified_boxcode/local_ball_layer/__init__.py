# SPDX-License-Identifier: MIT
"""Local-Ball Singular Quadrature + Unified List-1 + FMM Layer-Potential Engine."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal, cast

import numpy as np
from loopty import Rows
from loopty.ir.dim_generic import stencil_offsets
from numpy.polynomial.legendre import leggauss
from scipy import special
from scipy.spatial import KDTree as cKDTree

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm.unified_boxcode import (
    _local_ball_kernels as _lbk,
    proxy_list1 as _pl1,
    windows as _w,
)
from volumential.fmm.unified_boxcode.local_ball_layer import (
    far_field as _ff,
    meshes as _m,
)
from volumential.fmm.unified_boxcode.local_ball_layer.far_field import (
    SparseSurfaceFarFieldBridge,
)
from volumential.fmm.unified_boxcode.local_ball_layer.meshes import (
    VALID_LAYER_KERNELS,
    VALID_LAYER_LIST1_MODES,
    CurvePanelMesh2D,
    LayerKernelKind,
    LayerList1Mode,
    PotentialKind,
    SurfacePanelMesh3D,
    make_bumpy_sphere_mesh_3d,
    make_circle_mesh_2d,
    make_sphere_mesh_3d,
    make_star_curve_mesh_2d,
    make_torus_mesh_3d,
)
from volumential.fmm.unified_boxcode.proxy_list1 import (
    BoxPartition,
    ProxyWindowedList1Plan,
)
from volumential.fmm.unified_boxcode.windows import KernelKind, WindowKind


if TYPE_CHECKING:
    import pyopencl as cl

_f64 = lambda a: np.ascontiguousarray(a, np.float64)  # noqa: E731
_i32 = lambda a: np.ascontiguousarray(a, np.int32)  # noqa: E731
_F0, _F1, _FE = np.float64(0.0), np.float64(1.0), np.float64(1e-28)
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
@dataclass(frozen=True)
class QBXReferenceResult:
    """Measured wall-clock breakdown for the QBX-equivalent reference model."""
    model_label: str
    level_qbx: int
    level_qbx_max: int
    p_qbx: int
    stage2_factor: int
    n_stage2_sources: int
    timing_ms: dict[str, float]
    metrics: dict[str, Any]
@dataclass(frozen=True)
class LocalBallLayerResult:
    """Result container returned by :class:`LocalBallLayerSolver`."""
    potential: np.ndarray
    list1_mode_used: Literal["cheb_direct", "proxy_windowed"]
    timing_ms: dict[str, float]
    metrics: dict[str, Any]
def _lagrange_1d(src: np.ndarray, ev: np.ndarray) -> np.ndarray:
    x, t = np.asarray(src, float), np.asarray(ev, float)
    dx, dt = x[:, None] - x[None], t[:, None] - x[None]
    np.fill_diagonal(dx, 1.0)
    ex = np.abs(dt) < 1e-14
    tr = (1.0 / np.prod(dx, 1))[None] / np.where(ex, 1.0, dt)
    mat, er = tr / np.sum(tr, 1, keepdims=True), np.any(ex, 1)
    mat[er] = ex[er].astype(float)
    return _f64(mat)
def _graded_1d(
    a: float, b: float, left: bool, ng: int, qs: int, ratio: float = 0.25
) -> tuple[np.ndarray, np.ndarray]:
    gx, gw, ln = *leggauss(qs), b - a
    c = np.array([0.0, *(ratio**k for k in range(ng - 1, -1, -1))])
    x0, x1 = (a + c[:-1] * ln, a + c[1:] * ln) if left else (
        b - c[1:] * ln, b - c[:-1] * ln
    )
    m, h = 0.5 * (x0 + x1), 0.5 * (x1 - x0)
    return ((m[:, None] + h[:, None] * gx[None]).ravel(),
            (h[:, None] * gw[None]).ravel())
def _d4_perms(q: int) -> tuple[np.ndarray, np.ndarray]:
    ps, cp = np.empty((8, q * q), np.int32), np.empty((8, 4), np.int32)
    r = np.arange(q, dtype=np.int32)
    iu, iv = np.meshgrid(r, r, indexing="ij")
    cu, cv = np.array([0, 1, 0, 1], np.int32), np.array([0, 0, 1, 1], np.int32)
    for pid in range(8):
        fu, fv = bool(pid & 2), bool(pid & 1)
        su, sv = (q - 1 - iu if fu else iu), (q - 1 - iv if fv else iv)
        scu, scv = (1 - cu if fu else cu), (1 - cv if fv else cv)
        if pid & 4:
            su, sv, scu, scv = sv, su, scv, scu
        ps[pid], cp[pid] = (su * q + sv).ravel(), scv * 2 + scu
    return ps, cp
def _duffy_rule(
    xi0: float, eta0: float, nr: int, na: int, d_sinh: float | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    gs, gws, gth, gwth = *leggauss(nr), *leggauss(na)
    if d_sinh is not None:
        d = max(float(d_sinh), 1e-4)
        tm = math.asinh(1.0 / d)
        tau = 0.5 * tm * (gs + 1.0)
        sv, dsw = d * np.sinh(tau), 0.5 * tm * d * np.cosh(tau) * gws
    else:
        sv, dsw = 0.5 * (gs + 1.0), 0.5 * gws
    xl, el, wl = [], [], []
    for hp, sp, p_0, is_x in (
        (1.0 - xi0, 1.0, eta0, True), (1.0 + xi0, -1.0, eta0, True),
        (1.0 - eta0, 1.0, xi0, False), (1.0 + eta0, -1.0, xi0, False),
    ):
        if hp <= 1e-12:
            continue
        p0, p1 = math.asinh((-1.0 - p_0) / hp), math.asinh((1.0 - p_0) / hp)
        if p0 < -0.25 and p1 > 0.25 and (p1 - p0) > 2.5 and na >= 8:
            gxl, gwl, gxh, gwh = *leggauss(na // 2), *leggauss(na - na // 2)
            psi = np.r_[0.5 * p0 * (1.0 - gxl), 0.5 * p1 * (1.0 + gxh)]
            wp = np.r_[0.5 * (-p0) * gwl, 0.5 * p1 * gwh]
        else:
            ph = 0.5 * (p1 - p0)
            psi, wp = 0.5 * (p0 + p1) + ph * gth, ph * gwth
        ss, par = sv[:, None], p_0 + sv[:, None] * (hp * np.sinh(psi))[None]
        perp = np.broadcast_to((xi0 if is_x else eta0) + ss * (sp * hp), par.shape)
        wt = (dsw * sv)[:, None] * (wp * hp * hp * np.cosh(psi))[None]
        xl.append((perp if is_x else par).ravel())
        el.append((par if is_x else perp).ravel())
        wl.append(wt.ravel())
    return np.concatenate(xl), np.concatenate(el), np.concatenate(wl)
def _eval_dl_2d(
    dx: np.ndarray, dy: np.ndarray, nx: np.ndarray, ny: np.ndarray,
    ktype: KernelKind, param: float,
) -> np.ndarray:
    r2, nd = dx * dx + dy * dy, dx * nx + dy * ny
    nz, sr2 = r2 > 1e-28, np.where(r2 > 1e-28, r2, 1.0)
    if ktype == "laplace":
        return np.where(nz, nd / (2.0 * math.pi * sr2), 0.0)
    r = np.sqrt(sr2)
    fac = (param * special.k1(param * r) / (2.0 * math.pi * r) if ktype == "yukawa"
           else 0.25j * param * special.hankel1(1, param * r) / r)
    return np.where(nz, fac * nd, 0.0)
def _clamp_mask_r(
    pts: np.ndarray, rc: float, nl_fn: Callable[[np.ndarray], np.ndarray]
) -> float:
    pairs = cKDTree(pts).query_pairs(r=rc, output_type="ndarray")
    if not len(pairs) or not np.any(nl := nl_fn(pairs)):
        return rc
    b = pairs[nl]
    return max(0.0, 0.9 * float(np.min(np.linalg.norm(
        pts[b[:, 0]] - pts[b[:, 1]], axis=1
    ))))
def _apply_local_ball_core(
    c_re: np.ndarray, c_im: np.ndarray | None, dens: np.ndarray, *,
    dim: int, is_st: bool, np_: int, nq: int, nt: int, nb: int,
    sp: np.ndarray, spr: np.ndarray | None, perms: np.ndarray | None,
    f2q: np.ndarray | None,
) -> tuple[np.ndarray, float]:
    t0, nv = time.perf_counter(), (dim if is_st else 1)
    is_m = dens.ndim == (3 if is_st else 2)
    nr = int(dens.shape[-1]) if is_m else 1
    fn = ({(2, False): _lbk.compile_local_ball_apply_2d_mrhs_c,
           (2, True): _lbk.compile_local_ball_apply_2d_stokeslet_mrhs_c,
           (3, False): _lbk.compile_local_ball_apply_3d_scalar_mrhs_c,
           (3, True): _lbk.compile_local_ball_apply_3d_stokeslet_mrhs_c}[
               (dim, is_st)
           ]("float64") if native_c_available() else None)
    def _run(cb: np.ndarray, sr: np.ndarray) -> np.ndarray:
        c5, s_p = (cb if is_st else cb[:, :, None]), _f64(
            np.moveaxis(sr.reshape(np_, nb, nv, nr), 2, 1)
        )
        if fn is not None:
            qo = np.empty((nq, nv, nt, nr))
            if spr is not None and perms is not None:
                fn(c5, sp, s_p, _F0, qo, spr, perms)
            else:
                fn(c5, sp, s_p, _F0, qo)
        else:
            sg, e = s_p[sp], np.einsum
            qo = (np.stack([
                e("psab,psbr->par", c5[:, :, 0], sg[:, :, 0])
                + e("psab,psbr->par", c5[:, :, 1], sg[:, :, 1]),
                e("psab,psbr->par", c5[:, :, 1], sg[:, :, 0])
                + e("psab,psbr->par", c5[:, :, 2], sg[:, :, 1]),
            ], 1) if is_st else e("psab,psbr->par", cb, sg[:, :, 0])[:, None])
        res = np.moveaxis(qo, 1, 2).reshape(-1, nv, nr)
        res = res[f2q] if f2q is not None else res
        return np.ascontiguousarray(
            (res if is_m else res[:, :, 0]) if is_st
            else (res[:, 0, :] if is_m else res[:, 0, 0])
        )
    rc = lambda cb: _pl1._apply_complex_linear(dens, lambda s: _run(cb, s))  # noqa: E731
    return (rc(c_re) + (1j * rc(c_im) if c_im is not None else 0),
            (time.perf_counter() - t0) * 1e3)
def build_local_ball_plan_2d(
    mesh: CurvePanelMesh2D, *, kernel_type: LayerKernelKind,
    param: float = 0.0, potential_kind: PotentialKind = "single",
    tol: float = 1e-6, mask_r: float = 0.0,
) -> LocalBallPlan2D:
    """Build exact 2D graded Gauss--Legendre local-ball correction matrices."""
    t0, np_, q = time.perf_counter(), mesh.n_panels, mesh.quad_order
    gx = leggauss(q)[0]
    is_st = kernel_type == "stokeslet" or potential_kind == "stokeslet"
    is_c = (not is_st) and (kernel_type == "helmholtz")
    er = 0.0 if mask_r <= 0.0 else _clamp_mask_r(
        mesh.nodes, min(float(mask_r), 0.92 * mesh.min_panel_h),
        lambda p: np.minimum((p[:, 0] // q - p[:, 1] // q) % np_,
                             (p[:, 1] // q - p[:, 0] // q) % np_) > 1,
    )
    sub_r2 = max(1e-28, er * er)
    ngs, qss, ngn, qsn = (
        ((3, 14, 3, 14) if tol < 1e-7 else (2, 12, 2, 12))
        if (potential_kind == "double" and not is_st)
        else ((12, 8, 6, 12) if tol < 1e-7 else (9, 6, 5, 10))
    )
    sr = [(np.r_[xl, xr], np.r_[wl, wr]) for xa in gx
          for (xl, wl), (xr, wr) in [(
              _graded_1d(-1.0, float(xa), False, ngs, qss),
              _graded_1d(float(xa), 1.0, True, ngs, qss),
          )]]
    s_xi, s_w, s_l = (np.stack([r[0] for r in sr]), np.stack([r[1] for r in sr]),
                      np.stack([_lagrange_1d(gx, r[0]) for r in sr]))
    xil, wl, xir, wr = (*_graded_1d(-1.0, 1.0, False, ngn, qsn),
                        *_graded_1d(-1.0, 1.0, True, ngn, qsn))
    ll, lr = _lagrange_1d(gx, xil), _lagrange_1d(gx, xir)
    thm, thh = (0.5 * (mesh.theta_edges[:-1] + mesh.theta_edges[1:]),
                0.5 * (mesh.theta_edges[1:] - mesh.theta_edges[:-1]))
    ar = np.arange(np_, dtype=np.int32)
    pnbr = _i32(np.column_stack([(ar - 1) % np_, ar, (ar + 1) % np_]))
    np2, nm2 = mesh.nodes.reshape(np_, q, 2), mesh.normals.reshape(np_, q, 2)
    wp = mesh.quad_weights.reshape(np_, q)
    sk: KernelKind = ("laplace" if kernel_type in ("laplace", "stokeslet")
                      else cast(KernelKind, kernel_type))
    i4p, nc = 1.0 / (4.0 * math.pi), (3 if is_st else 1)
    call = np.zeros((np_, 3, nc, q, q), np.complex128 if is_c else float)
    def _ek(dx, dy, nx, ny, r2m):
        r2 = dx * dx + dy * dy
        nz, sr2 = r2 > r2m, np.where(r2 > r2m, r2, 1.0)
        if is_st:
            lt, ir2 = (np.where(nz, -0.5 * i4p * np.log(sr2), 0.0),
                       np.where(nz, i4p / sr2, 0.0))
            return (lt + dx * dx * ir2, dx * dy * ir2, lt + dy * dy * ir2)
        kv = (_eval_dl_2d(dx, dy, nx, ny, sk, param) if potential_kind == "double"
              else _w.eval_free_space_kernel(np.sqrt(sr2), dim=2, kernel_type=sk,
                                             param=param))
        return (np.where(nz, kv, 0.0),)
    for p0 in range(0, np_, 256):
        pids = np.arange(p0, min(np_, p0 + 256))
        tx, ty = np2[pids, :, 0], np2[pids, :, 1]
        for sl, xs, ws, ls, is_s in (
            (1, s_xi, s_w, s_l, True), (0, xil[None], wl[None], ll, False),
            (2, xir[None], wr[None], lr, False),
        ):
            nids = pids if is_s else pnbr[pids, sl]
            yc, yn, ys = mesh.eval_param(
                thm[nids, None, None] + thh[nids, None, None] * xs[None]
            )
            wf = ys * thh[nids, None, None] * ws[None]
            ks = _ek(tx[:, :, None] - yc[:, :, :, 0],
                     ty[:, :, None] - yc[:, :, :, 1],
                     yn[:, :, :, 0], yn[:, :, :, 1], 1e-28)
            ksm = _ek(tx[:, :, None] - np2[nids, None, :, 0],
                      ty[:, :, None] - np2[nids, None, :, 1],
                      nm2[nids, None, :, 0], nm2[nids, None, :, 1], sub_r2)
            for c in range(nc):
                wsum = (np.einsum("pqm,qmb->pqb", ks[c] * wf, ls)
                        if is_s else (ks[c] * wf) @ ls)
                call[pids, sl, c] = wsum - ksm[c] * wp[nids, None]
    co = call if is_st else call[:, :, 0]
    return LocalBallPlan2D(
        _f64(np.real(co)), _f64(np.imag(co)) if is_c else None, pnbr, er,
        (time.perf_counter() - t0) * 1e3, is_st,
    )
def apply_local_ball_2d(
    plan: LocalBallPlan2D, sigma: np.ndarray
) -> tuple[np.ndarray, float]:
    """Apply 2D local-ball correction plan to scalar or Stokeslet density."""
    np_, q = plan.c_re.shape[0], plan.c_re.shape[-1]
    return _apply_local_ball_core(
        plan.c_re, plan.c_im, sigma, dim=2, is_st=plan.is_stokeslet, np_=np_,
        nq=np_, nt=q, nb=q, sp=plan.pan_nbrs, spr=None, perms=None, f2q=None,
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
    t0, q, np_ = time.perf_counter(), mesh.quad_order, mesh.n_panels
    hq, nq, nb, nt = q // 2, 4 * np_, q * q, (q // 2) ** 2
    d4p, d4c = _d4_perms(q)
    qk = np.rint(mesh.panel_corners / max(mesh.min_panel_h * 1e-4, 1e-10)).astype(
        np.int64
    )
    pvids = np.unique(qk.reshape(-1, 3), axis=0, return_inverse=True)[1].reshape(
        np_, 4
    ).astype(np.int32)
    v2p: dict[int, list[int]] = {}
    for p in range(np_):
        for vid in pvids[p]:
            v2p.setdefault(int(vid), []).append(p)
    sw = (np.arange(hq, dtype=np.int32)[:, None] * q + np.arange(hq)).ravel()
    qtp, qtn = np.empty(nq, np.int32), np.empty((nq, nt), np.int32)
    qsp, qspr, qm = (np.zeros((nq, 4), np.int32), np.zeros((nq, 4), np.int32),
                     np.zeros((nq, 4)))
    for p in range(np_):
        pv = pvids[p]
        for qo, spid in enumerate((0, 2, 1, 3)):
            qi, cp = 4 * p + qo, d4c[spid]
            vc, ve2, ve1 = int(pv[cp[0]]), int(pv[cp[1]]), int(pv[cp[2]])
            qtp[qi], qtn[qi] = p, d4p[spid, sw]
            qsp[qi, 0], qspr[qi, 0], qm[qi, 0] = p, spid, 1.0
            nbrs = [-1, -1, -1]
            for nb_p in v2p[vc]:
                if nb_p != p:
                    nbv = pvids[nb_p]
                    nbrs[0 if ve1 in nbv else (1 if ve2 in nbv else 2)] = nb_p
            for sli, (nbp, vo, csl) in enumerate(
                ((nbrs[0], ve1, 2), (nbrs[1], ve2, 1), (nbrs[2], None, 0)), 1
            ):
                if nbp >= 0:
                    qsp[qi, sli], qm[qi, sli], pvn = nbp, 1.0, pvids[nbp]
                    qspr[qi, sli] = next(
                        pid for pid in range(8) if pvn[d4c[pid, 0]] == vc
                        and (vo is None or pvn[d4c[pid, csl]] == vo)
                    )
    q2f = (qtp[:, None] * nb + qtn).reshape(-1)
    f2q = np.empty_like(q2f)
    f2q[q2f] = np.arange(len(q2f), dtype=np.int32)
    topo = {k: np.ascontiguousarray(v) for k, v in (
        ("d4_perms", d4p), ("quad_t_pan", qtp), ("quad_t_nodes", qtn),
        ("quad_s_pans", qsp), ("quad_s_perms", qspr), ("quad_masks", qm),
        ("quad_to_flat", q2f), ("flat_to_quad", f2q),
    )}
    fq = f2q // nt
    er = 0.0 if mask_r <= 0.0 else _clamp_mask_r(
        mesh.nodes, min(float(mask_r), 0.48 * mesh.min_panel_h),
        lambda p: ~(
            np.any((qsp[fq[p[:, 0]]] == (p[:, 1] // nb)[:, None])
                   & (qm[fq[p[:, 0]]] > 0.5), 1)
            & np.any((qsp[fq[p[:, 1]]] == (p[:, 0] // nb)[:, None])
                     & (qm[fq[p[:, 1]]] > 0.5), 1)
        ),
    )
    gx, (nrs, nas, nrn, nan) = leggauss(q)[0], (
        (10, 16, 10, 12) if tol < 1e-7 else (8, 12, 8, 10)
    )
    pd = _f64(np.stack([
        *(mesh.panel_nodes[:, :, a] for a in range(3)), mesh.panel_jacobians,
        mesh.panel_weights, *(mesh.panel_normals[:, :, a] for a in range(3)),
    ], 1))
    is_st = kernel_type == "stokeslet" or potential_kind == "stokeslet"
    if is_st:
        fn, nc, inv_s, is_c = (
            _lbk.compile_local_ball_build_3d_stokeslet_c(), 6, 1.0 / (8.0 * math.pi),
            False,
        )
    else:
        kid = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[kernel_type]
        fn, nc, inv_s, is_c = (
            _lbk.compile_local_ball_build_3d_scalar_c(
                kid, int(potential_kind == "double")
            ), 2, 1.0 / (4.0 * math.pi), kid == 2,
        )
    call = np.empty((nq, 4, nc, nt, nb))
    slots = (
        (4 * nrs * nas, nrs, nas, lambda x, e: (x, e, None)),
        (3 * nrn * nan, nrn, nan, lambda x, e: (-1.0, e, max(0.5 * (1 + x), 0.01))),
        (3 * nrn * nan, nrn, nan, lambda x, e: (x, -1.0, max(0.5 * (1 + e), 0.01))),
        (2 * nrn * nan, nrn, nan,
         lambda x, e: (-1.0, -1.0, max(0.5 * math.hypot(1 + x, 1 + e), 0.01))),
    )
    for si, (m_c, nr, na, cfg_fn) in enumerate(slots):
        lr, wr, cs = (np.empty((nt, m_c, nb)), np.empty((nt, m_c)),
                      np.empty((nq, nc, nt, nb)))
        for a in range(nt):
            x0, y0, dl = cfg_fn(float(gx[a // hq]), float(gx[a % hq]))
            xs, ys, ws = _duffy_rule(x0, y0, nr, na, dl)
            lr[a] = (_lagrange_1d(gx, xs)[:, :, None]
                     * _lagrange_1d(gx, ys)[:, None, :]).reshape(len(xs), nb)
            wr[a] = ws
        fn(pd, qtp, qtn, *(np.ascontiguousarray(topo[k][:, si])
                           for k in ("quad_s_pans", "quad_s_perms", "quad_masks")),
           d4p, _f64(lr), _f64(wr), np.float64(param), np.float64(inv_s),
           np.float64(max(1e-28, er * er)), _FE, _F1, _F0, cs)
        call[:, si] = cs
    return LocalBallPlan3D(
        _f64(call if is_st else call[:, :, 0]),
        _f64(call[:, :, 1]) if is_c else None, topo, is_st, er,
        (time.perf_counter() - t0) * 1e3,
    )
def apply_local_ball_3d(
    plan: LocalBallPlan3D, density: np.ndarray
) -> tuple[np.ndarray, float]:
    """Apply 3D quadrant local-ball correction blocks to scalar or Stokes density."""
    tp = plan.topo
    nq, nt = len(tp["quad_t_pan"]), tp["quad_t_nodes"].shape[1]
    return _apply_local_ball_core(
        plan.c_re, plan.c_im, density, dim=3, is_st=plan.is_stokeslet,
        np_=nq // 4, nq=nq, nt=nt, nb=nt * 4, sp=tp["quad_s_pans"],
        spr=tp["quad_s_perms"], perms=tp["d4_perms"], f2q=tp["flat_to_quad"],
    )
def qbx_max_allowed_level(
    mesh: CurvePanelMesh2D | SurfacePanelMesh3D, *, clearance_factor: float = 1.5
) -> int:
    """Return maximum uniform tree depth permitted by QBX ball clearance."""
    w = max(float(np.max(mesh.nodes.max(0) - mesh.nodes.min(0))) * 1.04, 1e-6)
    return max(0, math.floor(
        math.log2(max(w / max(clearance_factor * mesh.max_panel_h, 1e-12), 1.0))
    ))
def evaluate_qbx_equivalent_reference(
    queue: cl.CommandQueue, mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
    density: np.ndarray, *, kernel_type: LayerKernelKind = "laplace",
    param: float = 0.0, tol: float = 1e-6, level: int | None = None,
    stage2_factor: int = 4, n_repeats: int = 3,
) -> QBXReferenceResult:
    """Measure AVX-512 wall-clock cost of a synthetic QBX cost model."""
    dim, lmax = mesh.dim, qbx_max_allowed_level(mesh)
    elv = lmax if level is None else int(level)
    if lmax < 2 or not (2 <= elv <= lmax):
        raise ValueError(
            f"QBX level {elv} violates clearance bounds "
            f"[2, qbx_max_allowed_level={lmax}] for {mesh.name!r}."
        )
    pq = (14 if dim == 2 else 12) if tol < 1e-7 else (10 if dim == 2 else 8)
    is_st = kernel_type == "stokeslet"
    sk: KernelKind = "laplace" if is_st else cast(KernelKind, kernel_type)
    ep, dens = (0.0 if is_st else float(param)), np.asarray(density)
    nr = int(dens.shape[-1]) if dens.ndim == (3 if is_st else 2) else 1
    nc = ((dim + 1) if is_st else (2 if kernel_type == "helmholtz" else 1)) * nr
    pts_s, w, pt = _pl1._shifted_box_partition(mesh.nodes, elv)
    rq, np_, q, g1 = (0.5 * mesh.min_panel_h, mesh.n_panels, mesh.quad_order,
                      leggauss(mesh.quad_order)[0])
    if dim == 2:
        up, npn = _lagrange_1d(g1, leggauss(stage2_factor * q)[0]), q
    else:
        u1 = _lagrange_1d(g1, leggauss(round(math.sqrt(stage2_factor)) * q)[0])
        up, npn = np.kron(u1, u1), q * q
    s2 = np.einsum("ab,pbd->pad", up, pts_s.reshape(np_, npn, dim)).reshape(-1, dim)
    ps2 = _pl1.build_box_partition(
        s2, level=elv, domain_lo=np.zeros(dim), domain_width=w
    )
    cgt, blk = pt.direct_chunks, pt.direct_chunks.blk
    tcx, tdx = (np.full((cgt.n_chunks, dim, blk), -100.0 * w),
                np.zeros((cgt.n_chunks, dim, blk)))
    ct, lt = cgt.pt_to_slot // blk, cgt.pt_to_slot % blk
    tcx[ct, :, lt], tdx[ct, :, lt] = (
        (pts_s + rq * mesh.normals)[pt.order], (-rq * mesh.normals)[pt.order]
    )
    cgs = _pl1._build_chunked_point_grid(
        ps2.pts_sorted, ps2.box_offsets, [[] for _ in range(ps2.n_boxes)], blk=blk
    )
    nsc, sxyz = cgs.n_chunks, _f64(np.stack(cgs.chunk_axes, 1))
    sbcs, tbcs = (_pl1._box_chunk_starts(ps2.box_offsets, blk)[1],
                  _pl1._box_chunk_starts(pt.box_offsets, blk)[1])
    ns, st = pt.n_side, _pl1._grid_strides(pt.n_side, dim)
    s2m = {int(f): i for i, f in enumerate(ps2.box_ijk.astype(np.int64) @ st)}
    ost, cl, cc = (np.array(stencil_offsets(dim, radius=1, kind="box"), np.int64),
                   [], np.empty(cgt.n_chunks, np.int32))
    for tb in range(pt.n_boxes):
        if (c1 := int(tbcs[tb + 1])) > (c0 := int(tbcs[tb])):
            nbs = pt.box_ijk[tb].astype(np.int64)[None] + ost
            scp = [np.arange(int(sbcs[s]), int(sbcs[s + 1]), dtype=np.int32)
                   for s in (s2m.get(int(f), -1) for f in
                             nbs[np.all((nbs >= 0) & (nbs < ns), 1)] @ st)
                   if s >= 0 and sbcs[s + 1] > sbcs[s]]
            cand = np.concatenate(scp) if scp else np.empty(0, np.int32)
            cl.extend([cand] * (c1 - c0))
            cc[c0:c1] = len(cand)
    cnbr = Rows(_i32(np.concatenate(cl)) if cl else np.empty(0, np.int32),
                offsets=np.r_[np.int32(0), np.cumsum(cc, dtype=np.int32)])
    qf = _w.select_window_parameters(
        dim, tol, kernel_type=sk, param_h=abs(ep) * pt.h
    ).q_far + (2 if is_st else 0)
    fb = SparseSurfaceFarFieldBridge(
        queue, pt, q_far=qf, tol=tol, kernel_type=sk, param=ep
    )
    tile, ws1 = min(nc, 8), np.ones((np_, npn, nc))
    fnq = _lbk.compile_qbx_p2qbxl_mrhs_c(dim, pq, tile, blk, "float64")
    wf = _f64(np.ones((mesh.n_nodes, (dim + 1) * nr if is_st else nr))[pt.order])
    cs, ls, recs = cgs.pt_to_slot // blk, cgs.pt_to_slot % blk, []
    for rep in range(n_repeats + 1):
        t0 = time.perf_counter()
        s2w = np.einsum("ab,pbc->pac", up, ws1).reshape(len(s2), nc)[ps2.order]
        tup, t1 = (time.perf_counter() - t0) * 1e3, time.perf_counter()
        for cs0 in range(0, nc, tile):
            ce = min(nc, cs0 + tile)
            sw3, p3 = np.zeros((nsc, tile, blk)), np.empty((cgt.n_chunks, tile, blk))
            sw3[cs, : ce - cs0, ls] = s2w[:, cs0:ce]
            fnq(tcx, tdx, sxyz, sw3, cnbr, _FE, _F1, _F0, p3)
        tl1 = (time.perf_counter() - t1) * 1e3
        tf = (fb.evaluate_values_and_grads(pt, wf)[2] if is_st
              else fb.evaluate_values(pt, wf)[1])
        if rep > 0:
            recs.append((tup, tl1, tf))
    mu, ml, mf = (float(np.median([r[i] for r in recs])) for i in range(3))
    return QBXReferenceResult(
        "qbx_synthetic_arithmetic_model", elv, lmax, pq, int(stage2_factor), len(s2),
        {"stage2_upsample_ms": mu, "p2qbxl_list1_ms": ml, "far_field_fmm_ms": mf,
         "total_ms": mu + ml + mf},
        {"dim": dim, "geometry": mesh.name, "kernel_type": kernel_type,
         "n_nodes": mesh.n_nodes, "n_rhs": nr, "n_channels": nc,
         "n_boxes": pt.n_boxes, "h_qbx": pt.h,
         "avg_leaf_density_stage1": pt.avg_leaf_density,
         "avg_leaf_density_stage2": ps2.avg_leaf_density,
         "max_panel_h": mesh.max_panel_h,
         "n_qbx_modes": 2 * (pq + 1) if dim == 2 else (pq + 1) ** 2},
    )
def _pack_stokes_laplace(pts: np.ndarray, f3: np.ndarray) -> np.ndarray:
    p = np.concatenate([f3, np.einsum("na,nar->nr", pts, f3)[:, None]], 1)
    return _f64(np.moveaxis(p, 2, 1).reshape(len(pts), -1))
def _recombine_stokes(
    pts: np.ndarray, vals: np.ndarray, grads: np.ndarray, dim: int, nr: int,
    *, k0: float = 0.0, f3: np.ndarray | None = None,
) -> np.ndarray:
    va = np.moveaxis(vals.reshape(len(pts), nr, dim + 1)[:, :, :dim], 1, 2)
    va = va - k0 * f3 if (k0 != 0.0 and f3 is not None) else va
    g = grads.reshape(len(pts), dim, nr, dim + 1)
    return np.ascontiguousarray(0.5 * (
        va - np.einsum("nb,narb->nar", pts, g[:, :, :, :dim]) + g[:, :, :, dim]
    ))
def _eval_proxy_vg(
    part: BoxPartition, plan: ProxyWindowedList1Plan, cols: np.ndarray,
    vt: tuple[np.ndarray, ...], dt: tuple[np.ndarray, ...],
    key: Literal["re", "im"] = "re",
) -> tuple[np.ndarray, np.ndarray]:
    qa = np.stack([
        _pl1._run_cheb_mode_op(
            part, plan.mode_axes, plan.q_ord, _f64(cols[:, c]),
            backend="loopty-c", queue=None, transform="cpu", cheb_tables=vt,
        ) for c in range(cols.shape[1])
    ])
    um = _pl1._apply_real_smooth_orbits_mrhs(
        qa, plan, key, backend="loopty-c", queue=None, transform="cpu"
    )
    buf = _ff._interp_vg_modes(part, plan.mode_axes, um, vt, dt)
    return buf[:, 0], buf[:, 1:]
def _run_chunk_p2p(
    cg: Any, dim: int, f3: np.ndarray, *, u_init: np.ndarray | None = None,
    pa: np.ndarray | None = None, pb: np.ndarray | None = None, r_cut: float = 0.0,
    er2: float = 1e-28, is_short: bool = False, dl_kid: int = -1, param: float = 0.0,
) -> np.ndarray:
    blk, nin, nr = cg.blk, int(f3.shape[1]), int(f3.shape[2])
    ci, li = cg.pt_to_slot // blk, cg.pt_to_slot % blk
    no = (2 if dl_kid == 2 else 1) if dl_kid >= 0 else dim
    cxyz, csrc = (_f64(np.stack(cg.chunk_axes[:dim], 1)),
                  np.zeros((cg.n_chunks, nin, nr, blk)))
    uio = (np.zeros if u_init is not None else np.empty)((cg.n_chunks, no, nr, blk))
    csrc[ci, :, :, li] = f3
    if u_init is not None:
        uio[ci, :, :, li] = u_init
    i4p, rc2 = 1.0 / (4.0 * math.pi), (0.0 if dl_kid >= 0 else float(r_cut * r_cut))
    if dl_kid >= 0:
        fn, ipi, irc = _lbk.compile_direct_p2p_dl_3d_c(dl_kid, blk), i4p, 0.0
    else:
        irc = (1.0 / (rc2 if dim == 2 else r_cut)) if is_short else 0.0
        ipi = i4p if dim == 2 else 0.5 * i4p
        fn = ((_lbk.compile_microcore_short_2d_stokeslet_mrhs_c if dim == 2
               else _lbk.compile_microcore_short_3d_stokeslet_mrhs_c)(len(pa), blk)
              if (is_short and pa is not None)
              else (_lbk.compile_direct_p2p_2d_stokeslet_mrhs_c if dim == 2
                    else _lbk.compile_direct_p2p_3d_stokeslet_mrhs_c)(blk))
    pab = (
        _f64(np.stack([pa, pb]))
        if (is_short and pa is not None and pb is not None) else None
    )
    args = (
        cxyz, csrc, cg.chunk_nbrs, np.float64(rc2), np.float64(irc),
        np.float64(ipi), np.float64(0.5), np.float64(er2), np.float64(param),
        _F1, _F0, uio,
    )
    if pab is not None:
        fn(*args, pab)
    else:
        fn(*args)
    return uio[ci, :, :, li]
def _lbl_cfg_init(s: Any) -> None:
    kt, pk = s.kernel_type, s.potential_kind
    for bad, msg in (
        (not (0.0 < s.tol <= 0.1), f"tol must lie in (0,0.1], {s.tol!r}"),
        (kt not in VALID_LAYER_KERNELS,
         f"Unsupported kernel_type={kt!r}; supported {sorted(VALID_LAYER_KERNELS)} "
         "(4th-order biharmonic needs separate boundary-condition operators)"),
        (pk not in _m.VALID_POTENTIAL_KINDS, f"Unsupported potential_kind={pk!r}"),
        (kt == "stokeslet" and pk == "double",
         "potential_kind='double' (stresslet) is not supported for stokeslet"),
        (pk == "stokeslet" and kt != "stokeslet",
         "potential_kind='stokeslet' requires kernel_type='stokeslet'"),
        (s.list1_mode not in VALID_LAYER_LIST1_MODES,
         f"Unsupported list1_mode={s.list1_mode!r}"),
        (s.window_kind not in _w.VALID_WINDOW_KINDS,
         f"Unsupported window_kind={s.window_kind!r}"),
        (kt == "yukawa" and s.kappa <= 0.0, "kappa must be > 0 for yukawa"),
        (kt == "helmholtz" and s.helmholtz_k <= 0.0,
         "helmholtz_k must be > 0 for helmholtz"),
        (s.r_ball is not None and s.r_ball <= 0.0,
         f"r_ball must be positive, got {s.r_ball!r}"),
    ):
        if bad:
            raise ValueError(msg)
@dataclass(frozen=True)
class LocalBallLayerConfig:
    """Configuration for :class:`LocalBallLayerSolver`."""
    tol: float = 1e-6
    kernel_type: LayerKernelKind = "laplace"
    potential_kind: PotentialKind = "single"
    kappa: float = 0.0
    helmholtz_k: float = 0.0
    list1_mode: LayerList1Mode = "auto"
    window_kind: WindowKind = "pswf0"
    level: int | None = None
    r_ball: float | None = None
    q_ord: int | None = None
    q_far: int | None = None
    target_leaf_density: int = 64
    sub_div: int = 2
    def __post_init__(self) -> None:
        _lbl_cfg_init(self)
    @property
    def kernel_param(self) -> float:
        """Return active PDE parameter (``kappa``, ``helmholtz_k``, or ``0.0``)."""
        return (float(self.kappa) if self.kernel_type == "yukawa"
                else (float(self.helmholtz_k) if self.kernel_type == "helmholtz"
                      else 0.0))
class LocalBallLayerSolver:
    """End-to-end 2D curve & 3D surface local-ball + unified List-1 + FMM solver."""
    def __init__(
        self, queue: cl.CommandQueue | None,
        mesh: CurvePanelMesh2D | SurfacePanelMesh3D,
        config: LocalBallLayerConfig | None = None,
    ) -> None:
        t0, self.queue, self.mesh = time.perf_counter(), queue, mesh
        self.config = cfg = LocalBallLayerConfig() if config is None else config
        self.dim = dim = mesh.dim
        self.is_stokeslet = (
            cfg.kernel_type == "stokeslet" or cfg.potential_kind == "stokeslet"
        )
        tb = max(1.0, mesh.n_nodes / max(1, cfg.target_leaf_density))
        self.level = (
            max(2, min(7 if dim == 2 else 5, round(math.log(tb, 1 << (dim - 1)))))
            if cfg.level is None else int(cfg.level)
        )
        _, _, self.partition = _pl1._shifted_box_partition(mesh.nodes, self.level)
        sk: KernelKind = (
            "laplace" if self.is_stokeslet else cast(KernelKind, cfg.kernel_type)
        )
        param = 0.0 if self.is_stokeslet else cfg.kernel_param
        self._scalar_kernel: KernelKind = sk
        self._param = param
        sel = _w.select_window_parameters(
            dim, cfg.tol, kernel_type=sk, param_h=abs(param) * self.partition.h,
            window_kind=cfg.window_kind,
        )
        gp = 2 if (self.is_stokeslet or cfg.potential_kind == "double") else 0
        self.q_far = sel.q_far + gp if cfg.q_far is None else int(cfg.q_far)
        raw_m = (_pl1.select_list1_mode(
            dim, self.partition.avg_leaf_density, cfg.tol, kernel_type=sk
        ) if cfg.list1_mode == "auto" else cfg.list1_mode)
        ok_p = raw_m == "proxy_windowed" and (
            cfg.list1_mode != "auto" or (
                (sel.q_ord if cfg.q_ord is None else cfg.q_ord) + gp
            ) ** dim <= _pl1.MAX_PROXY_NODAL_POINTS
        )
        self.list1_mode_used: Literal["cheb_direct", "proxy_windowed"] = (
            "proxy_windowed" if ok_p else "cheb_direct"
        )
        req_r = min(
            float(cfg.r_ball) if cfg.r_ball is not None
            else (0.85 if dim == 2 else 0.45) * mesh.min_panel_h,
            (0.95 if cfg.r_ball is not None else 0.9) * self.partition.h,
        )
        self.proxy_plan: ProxyWindowedList1Plan | None = None
        self._vt = self._dt = None
        if ok_p:
            rr = (float(cfg.r_ball) / self.partition.h
                  if (cfg.r_ball is not None and cfg.r_ball <= self.partition.h)
                  else None)
            eff_q = (int(cfg.q_ord) if cfg.q_ord is not None else min(
                sel.q_ord + (gp if dim == 2 else min(gp, 1)),
                round(_pl1.MAX_PROXY_NODAL_POINTS ** (1.0 / dim)),
            ))
            plan = _pl1.build_proxy_list1_plan(
                self.partition, tol=cfg.tol, kernel_type=sk, param=param,
                window_kind=cfg.window_kind, r_cut_ratio=rr, q_ord=eff_q,
                sub_div=cfg.sub_div,
            )
            self.proxy_plan = plan
            if gp:
                self._vt, self._dt = _ff._build_cheb_val_deriv_tables_c(
                    self.partition, plan.q_ord
                )
        pkw: dict[str, Any] = {
            "kernel_type": cfg.kernel_type, "param": param,
            "potential_kind": cfg.potential_kind, "tol": cfg.tol,
            "mask_r": req_r if not ok_p else 0.0,
        }
        self.local_plan_2d = (
            build_local_ball_plan_2d(cast(CurvePanelMesh2D, mesh), **pkw)
            if dim == 2 else None
        )
        self.local_plan_3d = (
            build_local_ball_plan_3d(cast(SurfacePanelMesh3D, mesh), **pkw)
            if dim == 3 else None
        )
        pmr = (self.local_plan_2d.mask_r if self.local_plan_2d is not None
               else cast(LocalBallPlan3D, self.local_plan_3d).mask_r)
        self.r_ball = (self.proxy_plan.r_cut if (ok_p and self.proxy_plan)
                       else (req_r if ok_p else pmr))
        self._min_r = self.r_ball if self.r_ball > 0.0 else None
        self.far_bridge: _ff._SurfaceFarFieldBridgeBase | None = (
            None if self.level < 2 else (
                _ff._NativeCPUSurfaceFarFieldBridge(
                    self.partition, q_far=self.q_far, kernel_type=sk, param=param
                ) if queue is None else SparseSurfaceFarFieldBridge(
                    queue, self.partition, q_far=self.q_far, tol=cfg.tol,
                    kernel_type=sk, param=param,
                )
            )
        )
        self.setup_ms = (time.perf_counter() - t0) * 1e3
    def _dl_l1(self, dip: np.ndarray) -> tuple[np.ndarray, float]:
        t0, part, dim = time.perf_counter(), self.partition, self.dim
        if self.list1_mode_used == "proxy_windowed":
            assert self.proxy_plan and self._vt and self._dt
            plan, vt, dt = self.proxy_plan, self._vt, self._dt
            def _sm(dr: np.ndarray) -> np.ndarray:
                pr = -np.einsum("naa->n", _eval_proxy_vg(part, plan, dr, vt, dt)[1])
                return pr if not plan.window.is_complex else (
                    pr - 1j * np.einsum(
                        "naa->n", _eval_proxy_vg(part, plan, dr, vt, dt, "im")[1]
                    )
                )
            psm, sc, rc = (_pl1._apply_complex_linear(dip, _sm), plan.subcell,
                           plan.r_cut)
            pc_a, dc = np.column_stack(sc.pts_axes), dip[sc.order_c]
            if len(pairs := cKDTree(pc_a).query_pairs(r=rc, output_type="ndarray")):
                ia, ja = (np.r_[pairs[:, 0], pairs[:, 1]],
                          np.r_[pairs[:, 1], pairs[:, 0]])
                df = pc_a[ia] - pc_a[ja]
                r2 = np.sum(df * df, 1)
                ok = (r2 > 1e-28) & (r2 < rc * rc)
                iv, rv = ia[ok], np.sqrt(r2[ok])
                nd, pv, wp = (np.sum(df[ok] * dc[ja[ok]], 1),
                              np.polynomial.polynomial.polyval, plan.window)
                if dim == 3:
                    u, pc = rv / rc, wp.poly_coeffs
                    dpc = pc[1:] * np.arange(1, len(pc), dtype=float)
                    ksh = ((pv(u, pc) - u * pv(u, dpc))
                           / (4.0 * math.pi * rv**3)) * nd
                else:
                    s, pl, pr = (rv / rc) ** 2, wp.poly_coeffs, wp.poly_coeffs_aux
                    assert pr is not None
                    dpl = pv(s, pl[1:] * np.arange(1, len(pl), dtype=float))
                    dpr = pv(s, pr[1:] * np.arange(1, len(pr), dtype=float))
                    ksh = (-2.0 / (rc * rc)) * (
                        (-0.25 / math.pi) * (pv(s, pl) / s + np.log(s) * dpl) + dpr
                    ) * nd
                ac = np.zeros(len(part.pts_sorted), dtype=psm.dtype)
                np.add.at(ac, iv, ksh)
                psm = psm + ac[sc.inv_order_c]
            return psm, (time.perf_counter() - t0) * 1e3
        er2 = max(1e-28, 0.0 if self._min_r is None else self._min_r**2)
        if dim == 3:
            kid = {"laplace": 0, "yukawa": 1, "helmholtz": 2}[self._scalar_kernel]
            def _r3(dr: np.ndarray) -> np.ndarray:
                o = _run_chunk_p2p(part.direct_chunks, 3, dr[:, :, None],
                                   er2=er2, dl_kid=kid, param=self._param)
                return _f64(o[:, 0, 0]) + (1j * o[:, 1, 0] if kid == 2 else 0)
            return (np.ascontiguousarray(_pl1._apply_complex_linear(dip, _r3)),
                    (time.perf_counter() - t0) * 1e3)
        pts, offs = part.pts_sorted, part.box_offsets
        is_c = self._scalar_kernel == "helmholtz" or bool(np.iscomplexobj(dip))
        o2 = np.zeros(len(pts), np.complex128 if is_c else float)
        for sa, ta in part.offset_pairs.values():
            for sb, tb in zip(sa, ta, strict=True):
                s0, s1 = int(offs[sb]), int(offs[sb + 1])
                t0i, t1i = int(offs[tb]), int(offs[tb + 1])
                dx = pts[t0i:t1i, None, 0] - pts[None, s0:s1, 0]
                dy = pts[t0i:t1i, None, 1] - pts[None, s0:s1, 1]
                ds = dip[s0:s1]
                km = _eval_dl_2d(dx, dy, ds[None, :, 0], ds[None, :, 1],
                                 self._scalar_kernel, self._param)
                o2[t0i:t1i] += np.sum(np.where(dx * dx + dy * dy > er2, km, 0.0), 1)
        return o2, (time.perf_counter() - t0) * 1e3
    def evaluate(self, density: np.ndarray) -> LocalBallLayerResult:
        """Evaluate the on-surface layer potential for *density*."""
        t_all, dens, part, dim = (
            time.perf_counter(), np.asarray(density), self.partition, self.dim
        )
        if self.is_stokeslet and (
            dens.ndim not in (2, 3) or dens.shape[1] != dim
        ):
            raise ValueError(
                f"Stokeslet forces shape must be (N,{dim}[,K]), got {dens.shape}"
            )
        ub, b_ms = (
            apply_local_ball_2d(cast(LocalBallPlan2D, self.local_plan_2d), dens)
            if dim == 2 else apply_local_ball_3d(
                cast(LocalBallPlan3D, self.local_plan_3d), dens
            )
        )
        sq2, fb = False, self.far_bridge
        if self.is_stokeslet:
            is_m, qw = dens.ndim == 3, self.mesh.quad_weights
            nr = int(dens.shape[2]) if is_m else 1
            fs = _f64((dens * (qw[:, None, None] if is_m else qw[:, None]))[
                part.order
            ])
            f3, t1 = (fs if is_m else fs[:, :, None]), time.perf_counter()
            if self.list1_mode_used == "proxy_windowed":
                assert self.proxy_plan and self._vt and self._dt
                plan, pts = self.proxy_plan, part.pts_sorted
                vs, gs = _eval_proxy_vg(
                    part, plan, _pack_stokes_laplace(pts, f3), self._vt, self._dt
                )
                usm = _recombine_stokes(
                    pts, vs, gs, dim, nr,
                    k0=float(np.real(plan.window.k_smooth_zero)), f3=f3,
                )
                sc, w = plan.subcell, plan.window
                pa = _f64(w.poly_coeffs_aux if dim == 2 else w.poly_coeffs)
                pb = (np.r_[pa[1:] * np.arange(1, len(pa), dtype=float), 0.0]
                      if dim == 2 else pa * (1.0 - np.arange(len(pa), dtype=float)))
                o3 = np.ascontiguousarray(_run_chunk_p2p(
                    sc.micro_chunks, dim, _f64(f3[sc.order_c]),
                    u_init=_f64(usm[sc.order_c]), pa=pa, pb=pb, r_cut=plan.r_cut,
                    is_short=True,
                )[sc.inv_order_c])
            else:
                er2 = max(1e-28, 0.0 if self._min_r is None else self._min_r**2)
                o3 = _run_chunk_p2p(part.direct_chunks, dim, f3, er2=er2)
            ul1, l1_ms = (o3 if is_m else o3[:, :, 0]), (
                time.perf_counter() - t1
            ) * 1e3
            if fb is not None:
                vs, gs, f_ms = fb.evaluate_values_and_grads(
                    part, _pack_stokes_laplace(part.pts_sorted, f3)
                )
                uf3 = _recombine_stokes(part.pts_sorted, vs, gs, dim, nr)
                ufar = uf3 if is_m else uf3[:, :, 0]
            else:
                ufar, f_ms = np.zeros_like(ul1), 0.0
        elif self.config.potential_kind == "double":
            if dens.ndim not in (1, 2):
                raise ValueError(f"Double-layer expects 1D/2D, got {dens.shape}")
            is_m, sq2 = dens.ndim == 2, dens.ndim != 2
            d2 = dens if is_m else dens[:, None]
            nr = int(d2.shape[1])
            dips = [np.ascontiguousarray(
                ((d2[:, r] * self.mesh.quad_weights)[:, None]
                 * self.mesh.normals)[part.order]
            ) for r in range(nr)]
            l1r = [self._dl_l1(d) for d in dips]
            ul1, l1_ms = np.column_stack([x[0] for x in l1r]), sum(x[1] for x in l1r)
            if fb is not None:
                _, gf, f_ms = fb.evaluate_values_and_grads(
                    part, np.ascontiguousarray(np.concatenate(dips, 1))
                )
                ufar = np.column_stack([
                    -sum(gf[:, a, r * dim + a] for a in range(dim))
                    for r in range(nr)
                ])
            else:
                ufar, f_ms = np.zeros_like(ul1), 0.0
        else:
            is_m = dens.ndim == 2
            nr = int(dens.shape[1]) if is_m else 1
            ws = np.ascontiguousarray((
                dens * (self.mesh.quad_weights[:, None]
                        if is_m else self.mesh.quad_weights)
            )[part.order])
            if self.list1_mode_used == "proxy_windowed":
                assert self.proxy_plan is not None
                ul1, st = _pl1.apply_proxy_list1(
                    part, self.proxy_plan, ws, backend="loopty-c", queue=self.queue,
                    exclude_self=True,
                )
                l1_ms = st["total_list1_ms"]
            else:
                ul1, l1_ms = _pl1.apply_direct_list1(
                    part, ws, kernel_type=self._scalar_kernel, param=self._param,
                    backend="loopty-c", queue=self.queue, exclude_self=True,
                    tol=self.config.tol, min_r=self._min_r,
                )
            ufar, f_ms = (fb.evaluate_values(part, ws) if fb is not None
                          else (np.zeros_like(ul1), 0.0))
        off = (ul1 + ufar)[part.inv_order]
        m: dict[str, Any] = {
            "dim": dim, "geometry": self.mesh.name,
            "kernel_type": self.config.kernel_type,
            "potential_kind": self.config.potential_kind,
            "n_nodes": self.mesh.n_nodes, "n_panels": self.mesh.n_panels,
            "n_rhs": int(nr), "level": self.level, "n_boxes": part.n_boxes,
            "avg_leaf_density": part.avg_leaf_density, "h": part.h,
            "r_ball": self.r_ball, "q_far": self.q_far,
        }
        if self.proxy_plan is not None:
            m.update(q_ord=self.proxy_plan.q_ord, r_cut=self.proxy_plan.r_cut,
                     window_kind=self.proxy_plan.window.window_kind)
        return LocalBallLayerResult(
            np.ascontiguousarray(ub + (off[:, 0] if sq2 else off)),
            self.list1_mode_used,
            {"local_ball_ms": b_ms, "list1_off_ball_ms": l1_ms,
             "far_field_fmm_ms": f_ms,
             "total_ms": (time.perf_counter() - t_all) * 1e3,
             "setup_ms": self.setup_ms}, m,
        )
__all__ = [
    "VALID_LAYER_KERNELS", "VALID_LAYER_LIST1_MODES", "CurvePanelMesh2D",
    "LayerKernelKind", "LayerList1Mode", "LocalBallLayerConfig",
    "LocalBallLayerResult", "LocalBallLayerSolver", "LocalBallPlan2D",
    "LocalBallPlan3D", "PotentialKind", "QBXReferenceResult",
    "SparseSurfaceFarFieldBridge", "SurfacePanelMesh3D", "apply_local_ball_2d",
    "apply_local_ball_3d", "build_local_ball_plan_2d", "build_local_ball_plan_3d",
    "evaluate_qbx_equivalent_reference", "make_bumpy_sphere_mesh_3d",
    "make_circle_mesh_2d", "make_sphere_mesh_3d", "make_star_curve_mesh_2d",
    "make_torus_mesh_3d", "qbx_max_allowed_level",
]
