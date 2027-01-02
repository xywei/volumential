# SPDX-License-Identifier: MIT
"""Pure-NumPy O(p) target-specific fallback evaluators across all 3D PDEs."""

from __future__ import annotations

import numpy as np

from volumential.fmm.universal_target_specific._backend import _legendre_s_d
from volumential.fmm.universal_target_specific._specs import (
    _INV_8PI,
    UniversalPDESpec,
)
from volumential.fmm.universal_target_specific._zonal import (
    ScalarZonalTable,
    _auto_build_table_for_data,
    _numpy_auto_zonal_scalar,
)
from volumential.kernels.greens import eval_addition_theorem_layer_3d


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
        args = (order, c_arr, s_arr, q_arr, n_arr, d_arr, s_off, t_arr, t_off, None)
        vl = _numpy_ts_fallback(UniversalPDESpec("laplace"), *args)
        vy = _numpy_ts_fallback(UniversalPDESpec("yukawa", kappa=spec.kappa), *args)
        return (vl - vy) / (spec.kappa * spec.kappa)

    has_d = n_arr is not None and d_arr is not None
    out = np.zeros(
        (t_arr.shape[0], 3) if spec.is_vector else (t_arr.shape[0],),
        dtype=np.complex128 if spec.is_complex else np.float64,
    )
    add_kinds = (
        "laplace", "anisotropic_diffusion", "yukawa",
        "advection_diffusion", "helmholtz",
    )
    mm = spec.whitening_matrix if spec.kind == "anisotropic_diffusion" else None
    bv = (
        np.asarray(spec.drift, dtype=np.float64)
        if spec.kind == "advection_diffusion" else None
    )
    for b in range(c_arr.shape[0]):
        c, t0, t1 = c_arr[b], int(t_off[b]), int(t_off[b + 1])
        s0, s1 = (
            (0, s_arr.shape[0]) if s_off is None
            else (int(s_off[b]), int(s_off[b + 1]))
        )
        if t1 <= t0 or s1 <= s0:
            continue
        if spec.kind in add_kinds:
            tb, sb, cb = t_arr[t0:t1], s_arr[s0:s1], c
            nb_a = n_arr[s0:s1] if n_arr is not None else np.zeros_like(sb)
            if mm is not None:
                tb, sb, cb, nb_a = tb @ mm.T, sb @ mm.T, c @ mm.T, nb_a @ mm.T
            c_rep = np.broadcast_to(cb, tb.shape)
            bn_norm = float(np.linalg.norm(bv)) if bv is not None else 0.0
            fam = (
                "laplace" if (spec.kind in ("laplace", "anisotropic_diffusion")
                              or (bv is not None and bn_norm <= 1e-15))
                else ("helmholtz" if spec.kind == "helmholtz" else "yukawa")
            )
            prm = (
                float(spec.wavenumber) if fam == "helmholtz"
                else (bn_norm if bv is not None else float(spec.kappa))
            )
            has_bv = bv is not None and bn_norm > 1e-15
            gv = np.exp(-((sb - cb) @ bv)) if (has_bv and bv is not None) else 1.0
            gu = np.exp((tb - cb) @ bv) if (has_bv and bv is not None) else 1.0
            w_sl = q_arr[s0:s1] * gv if q_arr is not None else None
            if has_d and d_arr is not None and bv is not None and bn_norm > 1e-15:
                sub = -(nb_a @ bv) * d_arr[s0:s1] * gv
                w_sl = sub if w_sl is None else (w_sl + sub)
            res = np.zeros(t1 - t0, dtype=out.dtype)
            if w_sl is not None:
                res += eval_addition_theorem_layer_3d(
                    tb, c_rep, sb, nb_a, w_sl, family=fam, param=prm,
                    beta_dl=0.0, gamma_sl=1.0, order=order,
                    is_complex=spec.is_complex,
                )
            if has_d and d_arr is not None:
                res += eval_addition_theorem_layer_3d(
                    tb, c_rep, sb, nb_a, d_arr[s0:s1] * gv, family=fam, param=prm,
                    beta_dl=1.0, gamma_sl=0.0, order=order,
                    is_complex=spec.is_complex,
                )
            out[t0:t1] = gu * res / (spec.det_a_sqrt if mm is not None else 1.0)
            continue

        vs = s_arr[s0:s1] - c[None, :]
        ns = n_arr[s0:s1] if n_arr is not None else None
        r2s = np.sum(vs * vs, axis=1)
        rs = np.sqrt(r2s)
        ir, ir2 = 1.0 / rs, 1.0 / r2s
        for it in range(t0, t1):
            u = t_arr[it] - c
            al, rh2 = (vs @ u) * ir2, float(u @ u) * ir2
            if spec.kind == "fractional_laplacian":
                lam = spec.fractional_lambda
                rp = np.power(r2s, -lam)
                sl, dl = _legendre_s_d(al, rh2, order, has_d, lam=lam)
                val = q_arr[s0:s1] * rp * np.sum(sl, 0) if q_arr is not None else 0.0
                if has_d and ns is not None and d_arr is not None and dl is not None:
                    val = val + d_arr[s0:s1] * (rp * ir2) * (
                        np.sum(dl[: order + 1], 0) * (ns @ u)
                        - np.sum(dl[1 : order + 2], 0) * np.sum(ns * vs, 1)
                    )
                out[it] = spec.fractional_prefactor * float(np.sum(val))
            elif spec.kind == "biharmonic":
                sl, dl = _legendre_s_d(al, rh2, order, has_d)
                ls = np.arange(order + 1, dtype=np.float64)[:, None]
                ch, cl = rh2[None, :] / (2.0 * ls + 3.0), 1.0 / (2.0 * ls - 1.0)
                val = (
                    q_arr[s0:s1] * rs * np.sum((ch - cl) * sl, 0)
                    if q_arr is not None else 0.0
                )
                if has_d and ns is not None and d_arr is not None and dl is not None:
                    d1 = dl[1 : order + 2]
                    sdu = np.sum((ch - cl) * dl[: order + 1], 0)
                    sdv = np.sum(ch * d1 - cl * (d1 - 2.0 * sl), 0)
                    val = val + d_arr[s0:s1] * ir * (
                        sdu * (ns @ u) - sdv * np.sum(ns * vs, 1)
                    )
                out[it] = -_INV_8PI * float(np.sum(val))
            else:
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
