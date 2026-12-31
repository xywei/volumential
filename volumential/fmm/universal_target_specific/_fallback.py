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
    alpha: np.ndarray,
    rho2: np.ndarray,
    n_max: int,
    need_d: bool,
    lam: float = 0.5,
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
    spec: UniversalPDESpec,
    order: int,
    c_arr: np.ndarray,
    s_arr: np.ndarray,
    q_arr: np.ndarray | None,
    n_arr: np.ndarray | None,
    d_arr: np.ndarray | None,
    s_off: np.ndarray | None,
    t_arr: np.ndarray,
    t_off: np.ndarray,
    zonal_table: ScalarZonalTable | None,
) -> np.ndarray:
    """Pure-NumPy fallback implementing all 3D PDE O(p) target-specific paths."""
    if spec.kind == "windowed_rke_erf":
        tbl = (
            zonal_table
            if zonal_table is not None
            else _auto_build_table_for_data(
                spec, order, c_arr, s_arr, t_arr, s_off, t_off
            )
        )
        return _numpy_auto_zonal_scalar(
            tbl, c_arr, s_arr, q_arr, n_arr, d_arr, s_off, t_arr, t_off
        )
    if spec.kind == "modified_biharmonic":
        v_l = _numpy_ts_fallback(
            UniversalPDESpec("laplace"),
            order,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            t_arr,
            t_off,
            None,
        )
        v_y = _numpy_ts_fallback(
            UniversalPDESpec("yukawa", kappa=spec.kappa),
            order,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            t_arr,
            t_off,
            None,
        )
        return (v_l - v_y) / (spec.kappa * spec.kappa)

    has_dip = n_arr is not None and d_arr is not None
    out = np.zeros(
        (t_arr.shape[0], 3) if spec.is_vector else (t_arr.shape[0],),
        dtype=np.complex128 if spec.is_complex else np.float64,
    )
    m_mat = spec.whitening_matrix if spec.kind == "anisotropic_diffusion" else None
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
        if m_mat is not None:
            vs = vs @ m_mat.T
            if ns is not None:
                ns = ns @ m_mat.T
        r2_s = np.sum(vs * vs, axis=1)
        r_s = np.sqrt(r2_s)
        inv_r, inv_r2 = 1.0 / r_s, 1.0 / r2_s
        v_hat = vs * inv_r[:, None]

        for it in range(t0, t1):
            u = m_mat @ (t_arr[it] - c) if m_mat is not None else (t_arr[it] - c)
            r2 = float(u @ u)
            r = math.sqrt(r2)
            u_hat = u / r if r > 1e-15 else np.zeros(3)
            t_cos, alpha, rho2 = v_hat @ u_hat, (vs @ u) * inv_r2, r2 * inv_r2

            if spec.kind in (
                "laplace",
                "anisotropic_diffusion",
                "fractional_laplacian",
            ):
                lam = (
                    spec.fractional_lambda
                    if spec.kind == "fractional_laplacian"
                    else 0.5
                )
                pref = (
                    spec.fractional_prefactor
                    if spec.kind == "fractional_laplacian"
                    else (_INV_4PI / (spec.det_a_sqrt if m_mat is not None else 1.0))
                )
                r_pow = (
                    np.power(r2_s, -lam)
                    if spec.kind == "fractional_laplacian"
                    else inv_r
                )
                s_l, d_l = _legendre_s_d(alpha, rho2, order, has_dip, lam=lam)
                val = (
                    q_arr[s0:s1] * r_pow * np.sum(s_l, axis=0)
                    if q_arr is not None
                    else np.zeros_like(r_s)
                )
                if (
                    has_dip
                    and ns is not None
                    and d_arr is not None
                    and d_l is not None
                ):
                    val = val + d_arr[s0:s1] * (r_pow * inv_r2) * (
                        np.sum(d_l[: order + 1], axis=0) * (ns @ u)
                        - np.sum(d_l[1 : order + 2], axis=0)
                        * np.sum(ns * vs, axis=1)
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
                p_mat = legvander(t_cos, order)
                f_r = np.array(
                    [
                        float(
                            special.spherical_jn(ell, kap * r)
                            if is_h
                            else special.spherical_in(ell, kap * r)
                        )
                        for ell in range(order + 1)
                    ]
                )
                g_s = np.stack(
                    [
                        (
                            special.spherical_jn(ell, kap * r_s)
                            + 1j * special.spherical_yn(ell, kap * r_s)
                        )
                        if is_h
                        else ((2.0 / math.pi) * special.spherical_kn(ell, kap * r_s))
                        for ell in range(order + 2)
                    ],
                    axis=1,
                )
                sum_m = np.sum(
                    (2.0 * ls_row + 1.0)
                    * f_r[None, :]
                    * g_s[:, : order + 1]
                    * p_mat,
                    axis=1,
                )
                val_b = (
                    q_arr[s0:s1] * sum_m
                    if q_arr is not None
                    else np.zeros(
                        r_s.shape[0], dtype=np.complex128 if is_h else np.float64
                    )
                )
                if has_dip and ns is not None and d_arr is not None:
                    nv = np.sum(ns * v_hat, axis=1)
                    nu_p = (ns @ u_hat - t_cos * nv) * inv_r
                    dg = (ls_row * inv_r[:, None]) * g_s[:, : order + 1] - kap * g_s[
                        :, 1 : order + 2
                    ]
                    sum_d = np.sum(
                        (2.0 * ls_row + 1.0)
                        * f_r[None, :]
                        * (
                            dg * nv[:, None] * p_mat
                            + g_s[:, : order + 1]
                            * nu_p[:, None]
                            * _legendre_pp(p_mat, t_cos)
                        ),
                        axis=1,
                    )
                    bn = ns @ drift if drift is not None else 0.0
                    val_b = val_b + d_arr[s0:s1] * (sum_d - bn * sum_m)
                if is_h:
                    out[it] = (1j * kap * _INV_4PI) * complex(np.sum(val_b))
                else:
                    g_u = math.exp(float(drift @ u)) if drift is not None else 1.0
                    g_v = np.exp(-(vs @ drift)) if drift is not None else 1.0
                    out[it] = (kap * _INV_4PI) * g_u * float(np.sum(g_v * val_b))

            elif spec.kind == "biharmonic":
                s_l, d_l = _legendre_s_d(alpha, rho2, order, has_dip)
                ls = np.arange(order + 1, dtype=np.float64)[:, None]
                c_hi, c_lo = rho2[None, :] / (2.0 * ls + 3.0), 1.0 / (2.0 * ls - 1.0)
                val = (
                    q_arr[s0:s1] * r_s * np.sum((c_hi - c_lo) * s_l, axis=0)
                    if q_arr is not None
                    else np.zeros_like(r_s)
                )
                if (
                    has_dip
                    and ns is not None
                    and d_arr is not None
                    and d_l is not None
                ):
                    s_du = np.sum((c_hi - c_lo) * d_l[: order + 1], axis=0)
                    s_dv = np.sum(
                        c_hi * d_l[1 : order + 2]
                        - c_lo * (d_l[1 : order + 2] - 2.0 * s_l),
                        axis=0,
                    )
                    val = val + d_arr[s0:s1] * inv_r * (
                        s_du * (ns @ u) - s_dv * np.sum(ns * vs, axis=1)
                    )
                out[it] = -_INV_8PI * float(np.sum(val))

            elif spec.kind in ("stokes", "navier_elasticity"):
                assert q_arr is not None
                fs, (c1, c2) = q_arr.reshape(-1, 3)[s0:s1], spec.c1_c2
                s_l, d_l = _legendre_s_d(alpha, rho2, order + 2, True)
                assert d_l is not None
                e_l = np.zeros((order + 3, r_s.shape[0]))
                for ell in range(2, order + 3):
                    e_l[ell] = alpha * e_l[ell - 1] + (ell + 1) * d_l[ell - 1]
                a_i, a_vv, a_uv, a_uu = (np.zeros_like(r_s) for _ in range(4))
                for ell in range(order + 1):
                    dm1 = d_l[ell - 1] if ell >= 1 else 0.0
                    em1 = e_l[ell - 1] if ell >= 1 else 0.0
                    em2 = e_l[ell - 2] if ell >= 2 else 0.0
                    cf = c2 / (2 * ell + 3)
                    a_i += (c1 + c2) * s_l[ell] - cf * (2.0 * s_l[ell] - rho2 * dm1)
                    a_vv -= cf * (rho2 * e_l[ell])
                    a_uv -= cf * (2.0 * d_l[ell] - rho2 * em1)
                    a_uu -= cf * (rho2 * em2 - 4.0 * dm1)
                for ell in range(2, order + 3):
                    cf = c2 / (2 * ell - 1)
                    a_i -= cf * d_l[ell - 1]
                    a_vv += cf * e_l[ell]
                    a_uv -= cf * e_l[ell - 1]
                    a_uu += cf * e_l[ell - 2]
                inv_r3 = inv_r * inv_r2
                uf, vf = fs @ u, np.sum(fs * vs, axis=1)
                out[it] = np.sum(
                    (a_i * inv_r)[:, None] * fs
                    + ((a_uu * uf + a_uv * vf) * inv_r3)[:, None] * u[None, :]
                    + ((a_uv * uf + a_vv * vf) * inv_r3)[:, None] * vs,
                    axis=0,
                )
    return out
