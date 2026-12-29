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
    """Pure-NumPy fallback implementing all 9 PDE O(p) target-specific evaluators."""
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

    has_dip = n_arr is not None and d_arr is not None
    out_dtype = np.complex128 if spec.is_complex else np.float64
    out_shape = (t_arr.shape[0], 3) if spec.is_vector else (t_arr.shape[0],)
    out = np.zeros(out_shape, dtype=out_dtype)

    use_aniso = spec.kind == "anisotropic_diffusion"
    m_mat = spec.whitening_matrix if use_aniso else None
    drift_vec = (
        np.asarray(spec.drift, dtype=np.float64)
        if spec.kind == "advection_diffusion"
        else None
    )

    for b in range(c_arr.shape[0]):
        c = c_arr[b]
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        vs = s_arr[s0:s1] - c[None, :]
        ns = n_arr[s0:s1] if n_arr is not None else None
        if use_aniso and m_mat is not None:
            vs = vs @ m_mat.T
            if ns is not None:
                ns = ns @ m_mat.T

        r2_src = np.sum(vs * vs, axis=1)
        r_src = np.sqrt(r2_src)
        inv_r_src = 1.0 / r_src
        inv_r2_src = 1.0 / r2_src
        v_hat = vs * inv_r_src[:, None]

        for it in range(t0, t1):
            u = t_arr[it] - c
            if use_aniso and m_mat is not None:
                u = m_mat @ u
            r2 = float(u @ u)
            r = math.sqrt(r2)
            u_hat = u / r if r > 1e-15 else np.zeros(3)
            t_cos = v_hat @ u_hat
            alpha = (vs @ u) * inv_r2_src
            rho2 = r2 * inv_r2_src

            if spec.kind in ("laplace", "anisotropic_diffusion"):
                pref = _INV_4PI / (spec.det_a_sqrt if use_aniso else 1.0)
                s_arr_l = np.zeros((order + 1, r_src.shape[0]))
                s_arr_l[0] = 1.0
                if order >= 1:
                    s_arr_l[1] = alpha
                for ell in range(2, order + 1):
                    s_arr_l[ell] = (
                        (2 * ell - 1) * alpha * s_arr_l[ell - 1]
                        - (ell - 1) * rho2 * s_arr_l[ell - 2]
                    ) / ell
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * inv_r_src * np.sum(s_arr_l, axis=0)
                if has_dip and ns is not None and d_arr is not None:
                    d_arr_l = np.zeros((order + 2, r_src.shape[0]))
                    d_arr_l[1] = 1.0
                    for ell in range(2, order + 2):
                        d_arr_l[ell] = (
                            alpha * d_arr_l[ell - 1] + ell * s_arr_l[ell - 1]
                        )
                    nu = ns @ u
                    nv = np.sum(ns * vs, axis=1)
                    val += (
                        d_arr[s0:s1]
                        * (inv_r_src * inv_r2_src)
                        * (
                            np.sum(d_arr_l[: order + 1], axis=0) * nu
                            - np.sum(d_arr_l[1 : order + 2], axis=0) * nv
                        )
                    )
                out[it] = pref * float(np.sum(val))

            elif spec.kind in ("yukawa", "advection_diffusion"):
                kap = (
                    float(np.linalg.norm(drift_vec))
                    if drift_vec is not None
                    else float(spec.kappa)
                )
                p_mat = legvander(t_cos, order)
                il_r = np.array(
                    [
                        float(special.spherical_in(ell, kap * r))
                        for ell in range(order + 1)
                    ]
                )
                kl_src = np.stack(
                    [
                        (2.0 / math.pi) * special.spherical_kn(ell, kap * r_src)
                        for ell in range(order + 2)
                    ],
                    axis=1,
                )
                w_l = (
                    (2.0 * np.arange(order + 1) + 1.0)[None, :]
                    * il_r[None, :]
                    * kl_src[:, : order + 1]
                )
                sum_m = np.sum(w_l * p_mat, axis=1)
                g_u = (
                    math.exp(float(drift_vec @ u)) if drift_vec is not None else 1.0
                )
                g_v = (
                    np.exp(-(vs @ drift_vec))
                    if drift_vec is not None
                    else np.ones_like(r_src)
                )
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * sum_m
                if has_dip and ns is not None and d_arr is not None:
                    pp = np.zeros_like(p_mat)
                    if order >= 1:
                        pp[:, 1] = 1.0
                    for ell in range(2, order + 1):
                        pp[:, ell] = t_cos * pp[:, ell - 1] + ell * p_mat[:, ell - 1]
                    nv = np.sum(ns * v_hat, axis=1)
                    nu_perp = (ns @ u_hat - t_cos * nv) * inv_r_src
                    ls = np.arange(order + 1, dtype=np.float64)[None, :]
                    dkl = (ls * inv_r_src[:, None]) * kl_src[
                        :, : order + 1
                    ] - kap * kl_src[:, 1 : order + 2]
                    sum_d = np.sum(
                        (2.0 * ls + 1.0)
                        * il_r[None, :]
                        * (
                            dkl * nv[:, None] * p_mat
                            + kl_src[:, : order + 1] * nu_perp[:, None] * pp
                        ),
                        axis=1,
                    )
                    bn = ns @ drift_vec if drift_vec is not None else 0.0
                    val += d_arr[s0:s1] * (sum_d - bn * sum_m)
                out[it] = (kap * _INV_4PI) * g_u * float(np.sum(g_v * val))

            elif spec.kind == "helmholtz":
                k_w = float(spec.wavenumber)
                p_mat = legvander(t_cos, order)
                jl_r = np.array(
                    [
                        float(special.spherical_jn(ell, k_w * r))
                        for ell in range(order + 1)
                    ]
                )
                hl_src = np.stack(
                    [
                        special.spherical_jn(ell, k_w * r_src)
                        + 1j * special.spherical_yn(ell, k_w * r_src)
                        for ell in range(order + 2)
                    ],
                    axis=1,
                )
                ls = np.arange(order + 1, dtype=np.float64)[None, :]
                sum_m = np.sum(
                    (2.0 * ls + 1.0)
                    * jl_r[None, :]
                    * hl_src[:, : order + 1]
                    * p_mat,
                    axis=1,
                )
                val_c = np.zeros(r_src.shape[0], dtype=np.complex128)
                if q_arr is not None:
                    val_c += q_arr[s0:s1] * sum_m
                if has_dip and ns is not None and d_arr is not None:
                    pp = np.zeros_like(p_mat)
                    if order >= 1:
                        pp[:, 1] = 1.0
                    for ell in range(2, order + 1):
                        pp[:, ell] = t_cos * pp[:, ell - 1] + ell * p_mat[:, ell - 1]
                    nv = np.sum(ns * v_hat, axis=1)
                    nu_perp = (ns @ u_hat - t_cos * nv) * inv_r_src
                    dhl = (ls * inv_r_src[:, None]) * hl_src[
                        :, : order + 1
                    ] - k_w * hl_src[:, 1 : order + 2]
                    sum_d = np.sum(
                        (2.0 * ls + 1.0)
                        * jl_r[None, :]
                        * (
                            dhl * nv[:, None] * p_mat
                            + hl_src[:, : order + 1] * nu_perp[:, None] * pp
                        ),
                        axis=1,
                    )
                    val_c += d_arr[s0:s1] * sum_d
                out[it] = (1j * k_w * _INV_4PI) * complex(np.sum(val_c))

            elif spec.kind == "biharmonic":
                s_l = np.zeros((order + 1, r_src.shape[0]))
                s_l[0] = 1.0
                if order >= 1:
                    s_l[1] = alpha
                for ell in range(2, order + 1):
                    s_l[ell] = (
                        (2 * ell - 1) * alpha * s_l[ell - 1]
                        - (ell - 1) * rho2 * s_l[ell - 2]
                    ) / ell
                ls = np.arange(order + 1, dtype=np.float64)[:, None]
                c_hi = rho2[None, :] / (2.0 * ls + 3.0)
                c_lo = 1.0 / (2.0 * ls - 1.0)
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * r_src * np.sum((c_hi - c_lo) * s_l, axis=0)
                if has_dip and ns is not None and d_arr is not None:
                    d_l = np.zeros((order + 2, r_src.shape[0]))
                    d_l[1] = 1.0
                    for ell in range(2, order + 2):
                        d_l[ell] = alpha * d_l[ell - 1] + ell * s_l[ell - 1]
                    nu = ns @ u
                    nv = np.sum(ns * vs, axis=1)
                    s_du = np.sum((c_hi - c_lo) * d_l[: order + 1], axis=0)
                    s_dv = np.sum(
                        c_hi * d_l[1 : order + 2]
                        - c_lo * (d_l[1 : order + 2] - 2.0 * s_l),
                        axis=0,
                    )
                    val += d_arr[s0:s1] * inv_r_src * (s_du * nu - s_dv * nv)
                out[it] = -_INV_8PI * float(np.sum(val))

            elif spec.kind == "modified_biharmonic":
                lap_spec = UniversalPDESpec(kind="laplace")
                yuk_spec = UniversalPDESpec(kind="yukawa", kappa=spec.kappa)
                v_lap = _numpy_ts_fallback(
                    lap_spec,
                    order,
                    c_arr[b : b + 1],
                    s_arr[s0:s1],
                    None if q_arr is None else q_arr[s0:s1],
                    None if n_arr is None else n_arr[s0:s1],
                    None if d_arr is None else d_arr[s0:s1],
                    None,
                    t_arr[it : it + 1],
                    np.array([0, 1], dtype=np.int32),
                    None,
                )[0]
                v_yuk = _numpy_ts_fallback(
                    yuk_spec,
                    order,
                    c_arr[b : b + 1],
                    s_arr[s0:s1],
                    None if q_arr is None else q_arr[s0:s1],
                    None if n_arr is None else n_arr[s0:s1],
                    None if d_arr is None else d_arr[s0:s1],
                    None,
                    t_arr[it : it + 1],
                    np.array([0, 1], dtype=np.int32),
                    None,
                )[0]
                out[it] = (v_lap - v_yuk) / (spec.kappa * spec.kappa)

            elif spec.kind in ("stokes", "navier_elasticity"):
                assert q_arr is not None
                fs = q_arr.reshape(-1, 3)[s0:s1]
                c1, c2 = spec.c1_c2
                s_l = np.zeros((order + 3, r_src.shape[0]))
                d_l = np.zeros((order + 3, r_src.shape[0]))
                e_l = np.zeros((order + 3, r_src.shape[0]))
                s_l[0] = 1.0
                s_l[1] = alpha
                for ell in range(2, order + 3):
                    s_l[ell] = (
                        (2 * ell - 1) * alpha * s_l[ell - 1]
                        - (ell - 1) * rho2 * s_l[ell - 2]
                    ) / ell
                d_l[1] = 1.0
                for ell in range(2, order + 3):
                    d_l[ell] = alpha * d_l[ell - 1] + ell * s_l[ell - 1]
                for ell in range(2, order + 3):
                    e_l[ell] = alpha * e_l[ell - 1] + (ell + 1) * d_l[ell - 1]

                a_i = np.zeros(r_src.shape[0])
                a_vv = np.zeros(r_src.shape[0])
                a_uv = np.zeros(r_src.shape[0])
                a_uu = np.zeros(r_src.shape[0])
                for ell in range(order + 1):
                    dm1 = d_l[ell - 1] if ell >= 1 else 0.0
                    em1 = e_l[ell - 1] if ell >= 1 else 0.0
                    em2 = e_l[ell - 2] if ell >= 2 else 0.0
                    coef = c2 / (2 * ell + 3)
                    a_i += (c1 + c2) * s_l[ell] - coef * (
                        2.0 * s_l[ell] - rho2 * dm1
                    )
                    a_vv -= coef * (rho2 * e_l[ell])
                    a_uv -= coef * (2.0 * d_l[ell] - rho2 * em1)
                    a_uu -= coef * (rho2 * em2 - 4.0 * dm1)
                for ell in range(2, order + 3):
                    coef = c2 / (2 * ell - 1)
                    a_i -= coef * d_l[ell - 1]
                    a_vv += coef * e_l[ell]
                    a_uv -= coef * e_l[ell - 1]
                    a_uu += coef * e_l[ell - 2]
                a_i *= inv_r_src
                inv_r3_src = inv_r_src * inv_r2_src
                a_vv *= inv_r3_src
                a_uv *= inv_r3_src
                a_uu *= inv_r3_src
                uf = fs @ u
                vf = np.sum(fs * vs, axis=1)
                cu = a_uu * uf + a_uv * vf
                cv = a_uv * uf + a_vv * vf
                out[it] = np.sum(
                    a_i[:, None] * fs + cu[:, None] * u[None, :] + cv[:, None] * vs,
                    axis=0,
                )

            elif spec.kind == "fractional_laplacian":
                lam = spec.fractional_lambda
                c_s = spec.fractional_prefactor
                s_l = np.zeros((order + 1, r_src.shape[0]))
                s_l[0] = 1.0
                if order >= 1:
                    s_l[1] = 2.0 * lam * alpha
                for ell in range(2, order + 1):
                    s_l[ell] = (
                        2.0 * (ell + lam - 1.0) * alpha * s_l[ell - 1]
                        - (ell + 2.0 * lam - 2.0) * rho2 * s_l[ell - 2]
                    ) / ell
                r_pow = np.power(r2_src, -lam)
                val = np.zeros(r_src.shape[0])
                if q_arr is not None:
                    val += q_arr[s0:s1] * r_pow * np.sum(s_l, axis=0)
                if has_dip and ns is not None and d_arr is not None:
                    d_l = np.zeros((order + 2, r_src.shape[0]))
                    d_l[1] = 2.0 * lam
                    for ell in range(2, order + 2):
                        d_l[ell] = (
                            alpha * d_l[ell - 1]
                            + (ell - 1 + 2.0 * lam) * s_l[ell - 1]
                        )
                    nu = ns @ u
                    nv = np.sum(ns * vs, axis=1)
                    val += (
                        d_arr[s0:s1]
                        * (r_pow * inv_r2_src)
                        * (
                            np.sum(d_l[: order + 1], axis=0) * nu
                            - np.sum(d_l[1 : order + 2], axis=0) * nv
                        )
                    )
                out[it] = c_s * float(np.sum(val))

    return out

