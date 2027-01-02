# SPDX-License-Identifier: MIT
"""Pure-NumPy O(p) target-specific fallback evaluators across all 3D PDEs."""

from __future__ import annotations

import math

import numpy as np
from numpy.polynomial.legendre import legvander
from scipy import special

from volumential.fmm.universal_target_specific._specs import (
    _INV_4PI,
    _INV_8PI,
    UniversalPDESpec,
)
from volumential.fmm.universal_target_specific._zonal import (
    ScalarZonalTable,
    _auto_build_table_for_data,
    _numpy_auto_zonal_scalar,
)


def _legendre_s_d(
    alpha: np.ndarray, rho2: np.ndarray, n_max: int, need_d: bool, lam: float = 0.5
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute Gegenbauer/Legendre ``S_l`` and optionally derivative ``D_l``."""
    s = np.zeros((n_max + 1, alpha.shape[0]))
    s[0] = 1.0
    if n_max >= 1:
        s[1] = 2.0 * lam * alpha
    for ell in range(2, n_max + 1):
        s[ell] = (
            2.0 * (ell + lam - 1.0) * alpha * s[ell - 1]
            - (ell + 2.0 * lam - 2.0) * rho2 * s[ell - 2]
        ) / ell
    if not need_d:
        return s, None
    d = np.zeros((n_max + 2, alpha.shape[0]))
    d[1] = 2.0 * lam
    for ell in range(2, n_max + 2):
        d[ell] = alpha * d[ell - 1] + (ell - 1 + 2.0 * lam) * s[ell - 1]
    return s, d


def _legendre_pp(p_mat: np.ndarray, t_cos: np.ndarray) -> np.ndarray:
    """Compute Legendre derivatives ``P'_l(t)`` from ``P_l(t)``."""
    pp = np.zeros_like(p_mat)
    if p_mat.shape[1] > 1:
        pp[:, 1] = 1.0
    for ell in range(2, p_mat.shape[1]):
        pp[:, ell] = t_cos * pp[:, ell - 1] + ell * p_mat[:, ell - 1]
    return pp


def _numpy_ts_fallback(
    spec: UniversalPDESpec, order: int, c_arr: np.ndarray, s_arr: np.ndarray,
    q_arr: np.ndarray | None, n_arr: np.ndarray | None, d_arr: np.ndarray | None,
    s_off: np.ndarray | None, t_arr: np.ndarray, t_off: np.ndarray,
    zonal_table: ScalarZonalTable | None,
) -> np.ndarray:
    """Pure-NumPy fallback implementing all 3D PDE O(p) target-specific paths."""
    if spec.kind == "windowed_rke_erf":
        tbl = zonal_table or _auto_build_table_for_data(
            spec, order, c_arr, s_arr, t_arr, s_off, t_off
        )
        return _numpy_auto_zonal_scalar(
            tbl, c_arr, s_arr, q_arr, n_arr, d_arr, s_off, t_arr, t_off
        )
    if spec.kind == "modified_biharmonic":
        vl = _numpy_ts_fallback(
            UniversalPDESpec("laplace"), order, c_arr, s_arr, q_arr, n_arr, d_arr,
            s_off, t_arr, t_off, None,
        )
        vy = _numpy_ts_fallback(
            UniversalPDESpec("yukawa", kappa=spec.kappa), order, c_arr, s_arr,
            q_arr, n_arr, d_arr, s_off, t_arr, t_off, None,
        )
        return (vl - vy) / (spec.kappa * spec.kappa)

    has_d = n_arr is not None and d_arr is not None
    out = np.zeros(
        (t_arr.shape[0], 3) if spec.is_vector else (t_arr.shape[0],),
        dtype=np.complex128 if spec.is_complex else np.float64,
    )
    mm = spec.whitening_matrix if spec.kind == "anisotropic_diffusion" else None
    drift = (
        np.asarray(spec.drift, dtype=np.float64)
        if spec.kind == "advection_diffusion"
        else None
    )
    ls_row = np.arange(order + 1, dtype=np.float64)[None, :]
    for b in range(c_arr.shape[0]):
        c, t0, t1 = c_arr[b], int(t_off[b]), int(t_off[b + 1])
        s0, s1 = (
            (0, s_arr.shape[0])
            if s_off is None
            else (int(s_off[b]), int(s_off[b + 1]))
        )
        vs = s_arr[s0:s1] - c[None, :]
        ns = n_arr[s0:s1] if n_arr is not None else None
        if mm is not None:
            vs, ns = vs @ mm.T, (None if ns is None else ns @ mm.T)
        r2s = np.sum(vs * vs, axis=1)
        rs = np.sqrt(r2s)
        ir, ir2 = 1.0 / rs, 1.0 / r2s
        vh = vs * ir[:, None]
        for it in range(t0, t1):
            u = mm @ (t_arr[it] - c) if mm is not None else (t_arr[it] - c)
            r2 = float(u @ u)
            r = math.sqrt(r2)
            uh = u / r if r > 1e-15 else np.zeros(3)
            tc, al, rh2 = vh @ uh, (vs @ u) * ir2, r2 * ir2
            if spec.kind in (
                "laplace", "anisotropic_diffusion", "fractional_laplacian"
            ):
                is_f = spec.kind == "fractional_laplacian"
                lam = spec.fractional_lambda if is_f else 0.5
                det_s = spec.det_a_sqrt if mm is not None else 1.0
                pref = spec.fractional_prefactor if is_f else (_INV_4PI / det_s)
                rp = np.power(r2s, -lam) if is_f else ir
                sl, dl = _legendre_s_d(al, rh2, order, has_d, lam=lam)
                val = (
                    q_arr[s0:s1] * rp * np.sum(sl, 0)
                    if q_arr is not None
                    else np.zeros_like(rs)
                )
                if has_d and ns is not None and d_arr is not None and dl is not None:
                    val = val + d_arr[s0:s1] * (rp * ir2) * (
                        np.sum(dl[: order + 1], 0) * (ns @ u)
                        - np.sum(dl[1 : order + 2], 0) * np.sum(ns * vs, 1)
                    )
                out[it] = pref * float(np.sum(val))
            elif spec.kind in ("yukawa", "advection_diffusion", "helmholtz"):
                is_h = spec.kind == "helmholtz"
                kap = (
                    float(spec.wavenumber)
                    if is_h
                    else (
                        float(np.linalg.norm(drift))
                        if drift is not None
                        else float(spec.kappa)
                    )
                )
                pm = legvander(tc, order)
                fn_r = special.spherical_jn if is_h else special.spherical_in
                fr = np.array(
                    [float(fn_r(ell, kap * r)) for ell in range(order + 1)]
                )
                gs = np.stack([
                    (
                        special.spherical_jn(ell, kap * rs)
                        + 1j * special.spherical_yn(ell, kap * rs)
                    )
                    if is_h
                    else ((2.0 / math.pi) * special.spherical_kn(ell, kap * rs))
                    for ell in range(order + 2)
                ], axis=1)
                w_m = (2.0 * ls_row + 1.0) * fr[None, :]
                sm = np.sum(w_m * gs[:, : order + 1] * pm, axis=1)
                dt_v = np.complex128 if is_h else np.float64
                vb = (
                    q_arr[s0:s1] * sm
                    if q_arr is not None
                    else np.zeros(rs.shape[0], dtype=dt_v)
                )
                if has_d and ns is not None and d_arr is not None:
                    nv = np.sum(ns * vh, 1)
                    nup = (ns @ uh - tc * nv) * ir
                    g0, g1 = gs[:, : order + 1], gs[:, 1 : order + 2]
                    dg = (ls_row * ir[:, None]) * g0 - kap * g1
                    pp = _legendre_pp(pm, tc)
                    dt_t = dg * nv[:, None] * pm + g0 * nup[:, None] * pp
                    sd = np.sum(w_m * dt_t, axis=1)
                    bn = ns @ drift if drift is not None else 0.0
                    vb = vb + d_arr[s0:s1] * (sd - bn * sm)
                if is_h:
                    out[it] = (1j * kap * _INV_4PI) * complex(np.sum(vb))
                else:
                    gu = math.exp(float(drift @ u)) if drift is not None else 1.0
                    gv = np.exp(-(vs @ drift)) if drift is not None else 1.0
                    out[it] = (kap * _INV_4PI) * gu * float(np.sum(gv * vb))
            elif spec.kind == "biharmonic":
                sl, dl = _legendre_s_d(al, rh2, order, has_d)
                ls = np.arange(order + 1, dtype=np.float64)[:, None]
                ch, cl = rh2[None, :] / (2.0 * ls + 3.0), 1.0 / (2.0 * ls - 1.0)
                val = (
                    q_arr[s0:s1] * rs * np.sum((ch - cl) * sl, 0)
                    if q_arr is not None
                    else np.zeros_like(rs)
                )
                if has_d and ns is not None and d_arr is not None and dl is not None:
                    d1 = dl[1 : order + 2]
                    sdu = np.sum((ch - cl) * dl[: order + 1], 0)
                    sdv = np.sum(ch * d1 - cl * (d1 - 2.0 * sl), 0)
                    val = val + d_arr[s0:s1] * ir * (
                        sdu * (ns @ u) - sdv * np.sum(ns * vs, 1)
                    )
                out[it] = -_INV_8PI * float(np.sum(val))
            elif spec.kind in ("stokes", "navier_elasticity"):
                assert q_arr is not None
                fs, (c1, c2) = q_arr.reshape(-1, 3)[s0:s1], spec.c1_c2
                sl, dl = _legendre_s_d(al, rh2, order + 2, True)
                assert dl is not None
                el = np.zeros((order + 3, rs.shape[0]))
                for ell in range(2, order + 3):
                    el[ell] = al * el[ell - 1] + (ell + 1) * dl[ell - 1]
                ai, avv, auv, auu = (np.zeros_like(rs) for _ in range(4))
                for ell in range(order + 1):
                    dm1 = dl[ell - 1] if ell >= 1 else 0.0
                    em1 = el[ell - 1] if ell >= 1 else 0.0
                    em2 = el[ell - 2] if ell >= 2 else 0.0
                    cf = c2 / (2 * ell + 3)
                    ai += (c1 + c2) * sl[ell] - cf * (2.0 * sl[ell] - rh2 * dm1)
                    avv -= cf * (rh2 * el[ell])
                    auv -= cf * (2.0 * dl[ell] - rh2 * em1)
                    auu -= cf * (rh2 * em2 - 4.0 * dm1)
                for ell in range(2, order + 3):
                    cf = c2 / (2 * ell - 1)
                    ai -= cf * dl[ell - 1]
                    avv += cf * el[ell]
                    auv -= cf * el[ell - 1]
                    auu += cf * el[ell - 2]
                ir3, uf, vf = ir * ir2, fs @ u, np.sum(fs * vs, 1)
                out[it] = np.sum(
                    (ai * ir)[:, None] * fs
                    + ((auu * uf + auv * vf) * ir3)[:, None] * u[None, :]
                    + ((auv * uf + avv * vf) * ir3)[:, None] * vs,
                    axis=0,
                )
    return out
