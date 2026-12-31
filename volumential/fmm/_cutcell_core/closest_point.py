# SPDX-License-Identifier: MIT
"""Shared rounding-aware distance tolerances, 2x2 abs-eig solver, and foot validator.
"""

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
    d2_a = np.maximum(np.asarray(d2, dtype=np.float64), 0.0)
    s = np.sqrt(d2_a) * (1.0 + 4.0 * _FP64_UNIT_ROUNDOFF) + float(eta_x)
    return 2.02 * (
        2.0 * eta_x * s + eta_x * eta_x + 6.0 * _FP64_UNIT_ROUNDOFF
        * (s + eta_x) ** 2
    )


def _sqdist_rounding_tolerance(q_old: float, coord_scale: float) -> float:
    eta_x = 16.0 * _FP64_UNIT_ROUNDOFF * max(float(coord_scale), 1e-30)
    return float(position_rounding_slack(float(q_old), eta_x))


def _solve_2x2_abs_eig_step(
    h11: float, h12: float, h22: float, g1: float, g2: float, floor_ev: float
) -> tuple[float, float]:
    ev, vec = np.linalg.eigh(np.array([[h11, h12], [h12, h22]], dtype=np.float64))
    step = vec @ ((vec.T @ np.array([-g1, -g2])) / np.maximum(
        np.abs(ev), max(floor_ev, 1e-30)
    ))
    return float(step[0]), float(step[1])


def _solve_2x2_metric_abs_eig_step(
    a11: np.ndarray, a12: np.ndarray, a22: np.ndarray,
    e11: np.ndarray, e12: np.ndarray, e22: np.ndarray,
    g1: np.ndarray, g2: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    e11s = np.maximum(e11, 1.0e-300)
    l1 = np.sqrt(e11s)
    l2 = e12 / l1
    l3 = np.sqrt(np.maximum(e22 - l2 * l2, 1.0e-300))
    b11 = a11 / e11s
    b12 = (a12 / l1 - b11 * l2) / l3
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
    ],
    n_per_axis: int,
) -> np.ndarray:
    t1 = (np.arange(int(n_per_axis), dtype=np.float64) + 0.5) / float(n_per_axis)
    uu, vv = np.meshgrid(t1, t1, indexing="ij")
    arr = np.asarray(surf_param(uu.ravel(), vv.ravel())[0], dtype=np.float64).copy()
    arr.setflags(write=False)
    return arr


def _as_points_3d(arr: np.ndarray, name: str) -> np.ndarray:
    pts = np.asarray(arr, dtype=np.float64)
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
    tgts, fps = _as_points_3d(targets, "targets"), _as_points_3d(
        foot_points, "foot_points"
    )
    if fps.shape != tgts.shape:
        raise ValueError(f"foot_points shape {fps.shape} != targets {tgts.shape}")
    for nm, v in (
        ("tol_surf", tol_surf), ("tol_orth", tol_orth), (
            "tol_orth_abs", tol_orth_abs
        ),
        ("tol_global", tol_global), ("tol_global_abs", tol_global_abs),
        ("tol_sign", tol_sign), ("dist_eps", dist_eps), ("phi_eps", phi_eps),
    ):
        if v < 0.0 or not math.isfinite(v):
            raise ValueError(f"{nm} must be finite and non-negative")
    if n_surface_samples_per_axis < 2:
        raise ValueError("n_surface_samples_per_axis must be >= 2")

    n_pts = len(tgts)
    nrm_in = None if normals is None else _as_points_3d(normals, "normals")
    if nrm_in is not None and nrm_in.shape != tgts.shape:
        raise ValueError(f"normals shape {nrm_in.shape} != targets {tgts.shape}")

    uv_in: np.ndarray | None = None
    if parametric_uv is not None:
        if domain.surface_parametrization is None:
            raise ValueError("parametric_uv requires domain.surface_parametrization")
        uv: np.ndarray = np.asarray(parametric_uv, dtype=np.float64)
        if uv.ndim == 1 and uv.shape[0] == 2:
            uv = uv[None, :]
        if uv.ndim != 2 or uv.shape != (n_pts, 2):
            raise ValueError(
                f"parametric_uv shape {uv.shape} incompatible "
                f"with targets"
            )
        uv_in = uv

    ref_nodes: np.ndarray | None = None
    if surface_nodes is not None:
        ref_nodes = _as_points_3d(surface_nodes, "surface_nodes")
        if len(ref_nodes) == 0 or not bool(np.all(np.isfinite(ref_nodes))):
            raise ValueError("surface_nodes must be non-empty and finite")
    elif sample_surface_if_missing and domain.surface_parametrization is not None:
        ref_nodes = _sample_surface_param_cached(
            domain.surface_parametrization, int(n_surface_samples_per_axis)
        )

    if n_pts == 0:
        return ClosestPointValidationReport(
            True, 0, True, True, True, True, ref_nodes is not None, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0, (), (), (), (), (), "ok"
        )

    fin = np.all(np.isfinite(tgts), axis=1) & np.all(np.isfinite(fps), axis=1)
    if nrm_in is not None:
        fin &= np.all(np.isfinite(nrm_in), axis=1)
    if uv_in is not None:
        fin &= np.all(np.isfinite(uv_in), axis=1)

    ts, fs = np.where(fin[:, None], tgts, 0.0), np.where(fin[:, None], fps, 0.0)
    span = float(np.max(domain.bbox_max - domain.bbox_min))
    dom_s = 0.5 * span if math.isfinite(span) and span > 0.0 else 1.0
    cnorm = np.maximum(np.linalg.norm(ts, axis=1), np.linalg.norm(fs, axis=1))
    cscale, eps64 = np.maximum(cnorm, dom_s), 2.0 * _FP64_UNIT_ROUNDOFF
    slim = tol_surf * dom_s + 64.0 * eps64 * cnorm
    deps, peps = dist_eps * dom_s, phi_eps * dom_s + 16.0 * eps64 * cnorm
    gabs = tol_global_abs * dom_s + 64.0 * eps64 * cnorm

    phi_fp, g_fp = domain.phi(fs), domain.grad_phi(fs)
    gmag = np.linalg.norm(g_fp, axis=1)
    pabs = np.where(fin, np.abs(phi_fp), np.inf)
    sres = np.where(
        fin & (gmag >= 1e-30), np.abs(phi_fp) / np.maximum(gmag, 1e-300), np.inf
    )
    pres, sfail = np.zeros(n_pts), (~fin) | (~np.isfinite(sres)) | (sres > slim)
    if uv_in is not None and domain.surface_parametrization is not None:
        uvs = np.where(fin[:, None], uv_in, 0.0)
        pres = np.where(
            fin,
            np.linalg.norm(
                fs - domain.surface_parametrization(uvs[:, 0], uvs[:, 1])[0], axis=1
            ),
            np.inf
        )
        sfail |= (~np.isfinite(pres)) | (pres > slim)

    ndom = g_fp / np.maximum(gmag[:, None], 1e-300)
    if nrm_in is None:
        nhat, nok, nalign = ndom, gmag >= 1e-30, np.zeros(n_pts)
    else:
        ns = np.where(fin[:, None], nrm_in, 0.0)
        nmag = np.linalg.norm(ns, axis=1)
        nhat, nok = ns / np.maximum(
            nmag[:, None], 1e-300
        ), (nmag >= 1e-30) & (gmag >= 1e-30)
        nalign = np.where(
            fin & nok, np.maximum(0.0, 1.0 - np.sum(nhat * ndom, axis=1)), np.inf
        )

    diff = ts - fs
    dist, proj_n = np.linalg.norm(diff, axis=1), np.sum(diff * nhat, axis=1)
    tnorm = np.linalg.norm(diff - proj_n[:, None] * nhat, axis=1)
    aorth = fin & (dist > deps)
    orel = np.where(
        fin, np.where(aorth, tnorm / np.maximum(dist, 1e-300), 0.0), np.inf
    )
    ofail = (~fin) | (
        aorth & ((~nok) | (tnorm > tol_orth * dist + tol_orth_abs * cscale))
    )

    if ref_nodes is not None:
        mnd = np.empty(n_pts)
        for s0 in range(0, n_pts, 128):
            d = ts[s0 : s0 + 128, None, :] - ref_nodes[None, :, :]
            mnd[s0 : s0 + 128] = np.sqrt(np.maximum(
                np.min(np.sum(d * d, axis=2), axis=1), 0.0
            ))
        gfail = (~fin) | (dist > (1.0 + tol_global) * mnd + gabs)
        gex = np.where(
            fin,
            np.maximum(0.0, (dist - mnd) / np.maximum(mnd, np.maximum(gabs, 1e-30))),
            np.inf
        )
    else:
        gfail, gex = np.zeros(n_pts, dtype=bool), np.zeros(n_pts)

    sest = domain.phi(ts) / np.maximum(
        np.linalg.norm(domain.grad_phi(ts), axis=1), 1e-300
    )
    is_i, is_e = (
        fin & (sest < -peps) & (dist > deps), fin & (sest > peps) & (dist > deps)
    )
    stol = tol_sign * dist + tol_orth_abs * cscale
    sviol = np.where(is_i, np.maximum(0.0, proj_n), 0.0) + np.where(
        is_e, np.maximum(0.0, -proj_n), 0.0
    )
    sgrel = np.where(
        fin,
        np.maximum(
            np.where(is_i | is_e, sviol / np.maximum(dist, 1e-300), 0.0), nalign
        ),
        np.inf
    )
    sgfail = (~fin) | (is_i & ((~nok) | (proj_n > stol))) | (
        is_e & ((~nok) | (proj_n < -stol))
    )
    if nrm_in is not None:
        sgfail |= (~nok) | (nalign > max(tol_sign, 1e-7))

    si, oi, gi, sgi = (tuple(int(i) for i in np.nonzero(m)[0]) for m in (
        sfail, ofail, gfail, sgfail
    ))
    ai = tuple(int(i) for i in np.nonzero(sfail | ofail | gfail | sgfail)[0])
    ms, mp, mpar, mo, mg, msg = (float(np.max(a)) for a in (
        sres, pabs, pres, orel, gex, sgrel
    ))
    if not ai:
        msg_s = "ok"
    else:
        parts = [
            f"{lbl} (max={mv:.3e} > tol={tl:.1e}, count={len(ix)})"
            for lbl, ix, mv, tl in (
                ("on_surface", si, max(ms, mpar), tol_surf),
                ("orthogonality", oi, mo, tol_orth),
                ("global_min", gi, mg, tol_global),
                ("sign", sgi, msg, tol_sign),
            )
            if ix
        ]
        msg_s = (
            f"Closest-point validation failed on {domain.name!r} "
            f"({len(ai)}/{n_pts}, first={ai[:8]}): "
            + "; ".join(parts)
        )
    rep = ClosestPointValidationReport(
        not ai, n_pts, not si, not oi, not gi, not sgi, ref_nodes is not None,
        ms, mp, mpar, mo, mg, msg, ai, si, oi, gi, sgi, msg_s,
    )
    if ai and raise_on_failure:
        raise ValueError(msg_s)
    return rep
