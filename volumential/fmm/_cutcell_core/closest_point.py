# SPDX-License-Identifier: MIT
"""Shared rounding-aware distance tolerances, 2x2 abs-eig solver, and validator."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np


_FP64_UNIT_ROUNDOFF: float = 2.0**-53
def position_rounding_slack(d2: np.ndarray | float, eta_x: float) -> np.ndarray:
    """Return twice the float64 rounding bound on a squared distance *d2*."""
    u = _FP64_UNIT_ROUNDOFF
    s = np.sqrt(np.maximum(np.asarray(d2, float), 0.0)) * (1.0 + 4.0 * u) + eta_x
    return 2.02 * (2.0 * eta_x * s + eta_x * eta_x + 6.0 * u * (s + eta_x) ** 2)
def _sqdist_rounding_tolerance(q_old: float, coord_scale: float) -> float:
    return float(position_rounding_slack(
        float(q_old), 16.0 * _FP64_UNIT_ROUNDOFF * max(float(coord_scale), 1e-30)
    ))
def _solve_2x2_abs_eig_step(
    h11: float, h12: float, h22: float, g1: float, g2: float, floor_ev: float
) -> tuple[float, float]:
    ev, vec = np.linalg.eigh(np.array([[h11, h12], [h12, h22]], float))
    den = np.maximum(np.abs(ev), max(floor_ev, 1e-30))
    st = vec @ ((vec.T @ np.array([-g1, -g2])) / den)
    return float(st[0]), float(st[1])
def _solve_2x2_metric_abs_eig_step(
    a11: np.ndarray, a12: np.ndarray, a22: np.ndarray,
    e11: np.ndarray, e12: np.ndarray, e22: np.ndarray,
    g1: np.ndarray, g2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    e11s = np.maximum(e11, 1.0e-300)
    l1 = np.sqrt(e11s)
    l2, l3 = e12 / l1, np.sqrt(np.maximum(e22 - (e12 / l1) ** 2, 1.0e-300))
    b11, b12 = a11 / e11s, (a12 / l1 - a11 / e11s * l2) / l3
    b22 = (a22 - 2.0 * l2 * a12 / l1 + l2 * l2 * b11) / (l3 * l3)
    th = 0.5 * np.arctan2(2.0 * b12, b11 - b22)
    cq, sq = np.cos(th), np.sin(th)
    la = b11 * cq * cq + 2.0 * b12 * cq * sq + b22 * sq * sq
    lb = b11 * sq * sq - 2.0 * b12 * cq * sq + b22 * cq * cq
    y1, y2 = g1 / l1, (g2 - l2 * g1 / l1) / l3
    z1 = (cq * y1 + sq * y2) / np.maximum(np.abs(la), 1.0e-9)
    z2 = (cq * y2 - sq * y1) / np.maximum(np.abs(lb), 1.0e-9)
    dv = (sq * z1 + cq * z2) / l3
    return ((cq * z1 - sq * z2) - l2 * dv) / l1, dv
@lru_cache(maxsize=32)
def _sample_surface_param_cached(
    surf_param: Callable[
        [np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray, np.ndarray]
    ], n_per_axis: int,
) -> np.ndarray:
    t1 = (np.arange(int(n_per_axis), dtype=float) + 0.5) / float(n_per_axis)
    uu, vv = np.meshgrid(t1, t1, indexing="ij")
    arr = np.asarray(surf_param(uu.ravel(), vv.ravel())[0], float).copy()
    arr.setflags(write=False)
    return arr
def _as_points_3d(arr: np.ndarray, name: str) -> np.ndarray:
    pts = np.asarray(arr, float)
    if pts.ndim == 1 and pts.shape[0] == 3:
        return pts[None, :]
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"{name} must have shape (3,) or (n, 3); got {pts.shape}")
    return pts

@dataclass(frozen=True)
class ClosestPointValidationReport:
    """Structured diagnostic report for closest-point / foot-point validation."""

    valid: bool
    n_targets: int
    on_surface_ok: bool
    orthogonality_ok: bool
    global_min_ok: bool
    sign_ok: bool
    global_min_checked: bool
    max_surface_residual: float
    max_phi_residual: float
    max_parametric_residual: float
    max_orthogonality_residual: float
    max_global_excess: float
    max_sign_violation: float
    failing_indices: tuple[int, ...]
    surface_failing_indices: tuple[int, ...]
    orthogonality_failing_indices: tuple[int, ...]
    global_min_failing_indices: tuple[int, ...]
    sign_failing_indices: tuple[int, ...]
    message: str

def _nrm1(x: np.ndarray) -> np.ndarray:
    return np.linalg.norm(x, axis=1)

def validate_closest_points(
    targets: np.ndarray, foot_points: np.ndarray, domain: Any, *,
    normals: np.ndarray | None = None, surface_nodes: np.ndarray | None = None,
    parametric_uv: np.ndarray | None = None, sample_surface_if_missing: bool = True,
    n_surface_samples_per_axis: int = 24, tol_surf: float = 1e-10,
    tol_orth: float = 1e-10, tol_orth_abs: float = 1e-14, tol_global: float = 1e-3,
    tol_global_abs: float = 1e-10, tol_sign: float = 1e-7, dist_eps: float = 1e-13,
    phi_eps: float = 1e-14, raise_on_failure: bool = True,
) -> ClosestPointValidationReport:
    """Independently validate closest-point / foot-point projections on *domain*."""
    tgts, fps = _as_points_3d(targets, "targets"), _as_points_3d(foot_points, "foot")
    tols = (tol_surf, tol_orth, tol_orth_abs, tol_global, tol_global_abs, tol_sign,
            dist_eps, phi_eps)
    if fps.shape != tgts.shape or n_surface_samples_per_axis < 2 or any(
        v < 0.0 or not math.isfinite(v) for v in tols
    ):
        raise ValueError("invalid shapes or tolerances for validate_closest_points")
    n_pts, sp_fn = len(tgts), domain.surface_parametrization
    nrm_in = None if normals is None else _as_points_3d(normals, "normals")
    if nrm_in is not None and nrm_in.shape != tgts.shape:
        raise ValueError(f"normals shape {nrm_in.shape} != targets {tgts.shape}")
    uv_in: np.ndarray | None = None
    if parametric_uv is not None:
        if sp_fn is None:
            raise ValueError("parametric_uv requires domain.surface_parametrization")
        uv = np.asarray(parametric_uv, float)
        uv_in = uv[None, :] if (uv.ndim == 1 and uv.shape[0] == 2) else uv
        if uv_in.ndim != 2 or uv_in.shape != (n_pts, 2):
            raise ValueError(f"parametric_uv shape {uv_in.shape} incompatible")
    ref: np.ndarray | None = None
    if surface_nodes is not None:
        ref = _as_points_3d(surface_nodes, "surface_nodes")
        if len(ref) == 0 or not bool(np.all(np.isfinite(ref))):
            raise ValueError("surface_nodes must be non-empty and finite")
    elif sample_surface_if_missing and sp_fn is not None:
        ref = _sample_surface_param_cached(sp_fn, int(n_surface_samples_per_axis))
    if n_pts == 0:
        return ClosestPointValidationReport(
            True, 0, True, True, True, True, ref is not None,
            0.0, 0.0, 0.0, 0.0, 0.0, 0.0, (), (), (), (), (), "ok",
        )
    fin = np.all(np.isfinite(tgts), 1) & np.all(np.isfinite(fps), 1)
    for opt in (nrm_in, uv_in):
        if opt is not None:
            fin &= np.all(np.isfinite(opt), 1)
    ts, fs = np.where(fin[:, None], tgts, 0.0), np.where(fin[:, None], fps, 0.0)
    span = float(np.max(domain.bbox_max - domain.bbox_min))
    ds = 0.5 * span if math.isfinite(span) and span > 0.0 else 1.0
    cn = np.maximum(_nrm1(ts), _nrm1(fs))
    cs, e64 = np.maximum(cn, ds), 2.0 * _FP64_UNIT_ROUNDOFF
    slim, deps = tol_surf * ds + 64 * e64 * cn, dist_eps * ds
    peps, gabs = phi_eps * ds + 16 * e64 * cn, tol_global_abs * ds + 64 * e64 * cn
    pfp, gfp = domain.phi(fs), domain.grad_phi(fs)
    gm, pabs = _nrm1(gfp), np.where(fin, np.abs(pfp), np.inf)
    gok = gm >= 1e-30
    sres = np.where(fin & gok, np.abs(pfp) / np.maximum(gm, 1e-300), np.inf)
    pres, sfail = np.zeros(n_pts), (~fin) | (~np.isfinite(sres)) | (sres > slim)
    if uv_in is not None and sp_fn is not None:
        uvs = np.where(fin[:, None], uv_in, 0.0)
        pres = np.where(fin, _nrm1(fs - sp_fn(uvs[:, 0], uvs[:, 1])[0]), np.inf)
        sfail |= (~np.isfinite(pres)) | (pres > slim)
    ndom = gfp / np.maximum(gm[:, None], 1e-300)
    if nrm_in is None:
        nhat, nok, nal = ndom, gok, np.zeros(n_pts)
    else:
        ns = np.where(fin[:, None], nrm_in, 0.0)
        nm = _nrm1(ns)
        nhat, nok = ns / np.maximum(nm[:, None], 1e-300), (nm >= 1e-30) & gok
        nal = np.where(fin & nok, np.maximum(0, 1 - np.sum(nhat * ndom, 1)), np.inf)
    diff = ts - fs
    dist, pn = _nrm1(diff), np.sum(diff * nhat, axis=1)
    tn, ao = _nrm1(diff - pn[:, None] * nhat), fin & (dist > deps)
    orel = np.where(fin, np.where(ao, tn / np.maximum(dist, 1e-300), 0.0), np.inf)
    ofail = (~fin) | (ao & ((~nok) | (tn > tol_orth * dist + tol_orth_abs * cs)))
    if ref is not None:
        mnd = np.empty(n_pts)
        for s0 in range(0, n_pts, 128):
            d = ts[s0 : s0 + 128, None] - ref[None]
            mnd[s0 : s0 + 128] = np.sqrt(np.maximum(np.min(np.sum(d * d, 2), 1), 0))
        gfail = (~fin) | (dist > (1.0 + tol_global) * mnd + gabs)
        gden = np.maximum(mnd, np.maximum(gabs, 1e-30))
        gex = np.where(fin, np.maximum(0.0, (dist - mnd) / gden), np.inf)
    else:
        gfail, gex = np.zeros(n_pts, bool), np.zeros(n_pts)
    sest = domain.phi(ts) / np.maximum(_nrm1(domain.grad_phi(ts)), 1e-300)
    isi, ise = ao & (sest < -peps), ao & (sest > peps)
    stol = tol_sign * dist + tol_orth_abs * cs
    sv = np.where(isi, np.maximum(0, pn), 0) + np.where(ise, np.maximum(0, -pn), 0)
    srat = np.where(isi | ise, sv / np.maximum(dist, 1e-300), 0.0)
    sgr = np.where(fin, np.maximum(srat, nal), np.inf)
    sgfail = (~fin) | (isi & ((~nok) | (pn > stol)))
    sgfail |= ise & ((~nok) | (pn < -stol))
    if nrm_in is not None:
        sgfail |= (~nok) | (nal > max(tol_sign, 1e-7))
    msks = (sfail, ofail, gfail, sgfail)
    si, oi, gi, sgi = (tuple(int(i) for i in np.nonzero(m)[0]) for m in msks)
    ai = tuple(int(i) for i in np.nonzero(sfail | ofail | gfail | sgfail)[0])
    ms, mp, mpar, mo, mg, msg = (
        float(np.max(a)) for a in (sres, pabs, pres, orel, gex, sgr)
    )
    msg_s = "ok" if not ai else (
        f"Closest-point validation failed on {domain.name!r} "
        f"({len(ai)}/{n_pts}, first={ai[:8]}): " + "; ".join(
            f"{lb} (max={mv:.3e} > tol={tl:.1e}, count={len(ix)})"
            for lb, ix, mv, tl in (
                ("on_surface", si, max(ms, mpar), tol_surf),
                ("orthogonality", oi, mo, tol_orth),
                ("global_min", gi, mg, tol_global), ("sign", sgi, msg, tol_sign),
            ) if ix
        )
    )
    rep = ClosestPointValidationReport(
        not ai, n_pts, not si, not oi, not gi, not sgi, ref is not None,
        ms, mp, mpar, mo, mg, msg, ai, si, oi, gi, sgi, msg_s,
    )
    if ai and raise_on_failure:
        raise ValueError(msg_s)
    return rep
