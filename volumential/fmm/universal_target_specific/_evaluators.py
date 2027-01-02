# SPDX-License-Identifier: MIT
"""Public O(p) target-specific, O(p^2) shared-ball, and direct evaluators."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy import special

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._bie_common.dispatch import as_f64
from volumential.fmm._universal_ts_kernels import (
    load_universal_ts_aot_helpers as _load_uts_aot_helpers,
)
from volumential.fmm.universal_target_specific._backend import (
    _gegenbauer_to_legendre_matrix,
    _normalize_batched_inputs,
    _resolve_uts_real_dtype,
    _run_uts_poly_kernel,
    _set_uts_omp_threads,
)
from volumential.fmm.universal_target_specific._fallback import _numpy_ts_fallback
from volumential.fmm.universal_target_specific._specs import (
    _INV_4PI,
    _INV_8PI,
    UniversalPDESpec,
)
from volumential.fmm.universal_target_specific._zonal import (
    AutomaticZonalExtractor,
    ScalarZonalTable,
    _auto_build_table_for_data,
)
from volumential.kernels.greens import (
    eval_scalar_dl_grad_y,
    eval_scalar_sl_greens,
)


def _out_dtype(spec: UniversalPDESpec, real_dt: np.dtype[Any]) -> np.dtype[Any]:
    return (
        np.dtype(np.complex64 if real_dt == np.float32 else np.complex128)
        if spec.is_complex else real_dt
    )


def _split_opt_complex(
    arr: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if arr is None:
        return None, None
    return as_f64(np.real(arr)).ravel(), as_f64(np.imag(arr)).ravel()


def _compute_grad_via_dispatch(
    spec: UniversalPDESpec, eval_scalar_fn: Any, eval_shift_fn: Any,
    s_arr: np.ndarray, strengths: np.ndarray | None, t_arr: np.ndarray,
    t_off: np.ndarray, *, normals: np.ndarray | None, dipoles: np.ndarray | None,
    real_dt: np.dtype[Any],
) -> np.ndarray:
    nt, out_dt = int(t_arr.shape[0]), _out_dtype(spec, real_dt)
    if nt == 0:
        return np.zeros((0, 3, 3) if spec.is_vector else (0, 3), dtype=out_dt)
    if (
        not spec.is_vector and not (normals is not None and dipoles is not None)
        and strengths is not None
    ):
        neg_q, grad = -np.asarray(strengths), np.empty((nt, 3), dtype=out_dt)
        for d in range(3):
            ed = np.zeros((int(s_arr.shape[0]), 3), dtype=np.float64)
            ed[:, d] = 1.0
            grad[:, d] = eval_scalar_fn(ed, neg_q)
        return grad
    h = 1e-4 * max(
        float(np.mean(np.linalg.norm(s_arr - np.mean(t_arr, 0), axis=1))), 0.1
    )
    grad = np.zeros((nt, 3, 3) if spec.is_vector else (nt, 3), dtype=out_dt)
    for d in range(3):
        sh = np.zeros((1, 3), dtype=np.float64)
        sh[0, d] = h
        deriv = (
            -eval_shift_fn(t_arr + 2.0 * sh, t_off)
            + 8.0 * eval_shift_fn(t_arr + sh, t_off)
            - 8.0 * eval_shift_fn(t_arr - sh, t_off)
            + eval_shift_fn(t_arr - 2.0 * sh, t_off)
        ) / (12.0 * h)
        grad[..., d] = deriv.astype(out_dt, copy=False)
    return grad


@dataclass(frozen=True)
class _EvalCtx:
    spec: UniversalPDESpec
    p: int
    c_arr: np.ndarray
    s_arr: np.ndarray
    strengths: np.ndarray | None
    t_arr: np.ndarray
    s_off: np.ndarray | None
    t_off: np.ndarray
    nb: int
    nss: int
    normals: np.ndarray | None
    dipoles: np.ndarray | None
    nt_threads: int
    use_c: bool
    zonal_table: ScalarZonalTable | None
    real_dt: np.dtype[Any]


def _eval_values(ctx: _EvalCtx, *, shared_ball: bool) -> np.ndarray:
    spec, p = ctx.spec, ctx.p
    nt, out_dt = int(ctx.t_arr.shape[0]), _out_dtype(spec, ctx.real_dt)
    if spec.kind == "windowed_rke_erf":
        tbl = ctx.zonal_table or _auto_build_table_for_data(
            spec, p, ctx.c_arr, ctx.s_arr, ctx.t_arr, ctx.s_off, ctx.t_off
        )
        return AutomaticZonalExtractor._eval_scalar(
            tbl, ctx.s_arr, ctx.strengths, ctx.t_arr, ctx.c_arr,
            normals=ctx.normals, dipoles=ctx.dipoles, src_offsets=ctx.s_off,
            tgt_offsets=ctx.t_off, n_threads=ctx.nt_threads, use_c=ctx.use_c,
            shared_ball=shared_ball,
        ).astype(out_dt, copy=False)
    aot = _load_uts_aot_helpers() if ctx.use_c else None
    zero_dr = (
        spec.kind == "advection_diffusion"
        and float(np.linalg.norm(np.asarray(spec.drift, dtype=np.float64))) <= 1e-15
    )
    is_poly = not shared_ball and (
        spec.kind in (
            "laplace", "anisotropic_diffusion", "biharmonic",
            "stokes", "navier_elasticity", "fractional_laplacian",
        ) or zero_dr
    )
    if (is_poly and not (ctx.use_c and native_c_available())) or (
        not is_poly and aot is None
    ):
        dt64 = np.complex128 if spec.is_complex else np.float64
        q_fb = (
            None if ctx.strengths is None else np.asarray(ctx.strengths, dtype=dt64)
        )
        n_fb = (
            None if ctx.normals is None
            else np.asarray(ctx.normals, dtype=np.float64).reshape(-1, 3)
        )
        d_fb = (
            None if ctx.dipoles is None
            else np.asarray(ctx.dipoles, dtype=dt64).ravel()
        )
        return _numpy_ts_fallback(
            spec, p, ctx.c_arr, ctx.s_arr, q_fb, n_fb, d_fb,
            ctx.s_off, ctx.t_arr, ctx.t_off, ctx.zonal_table,
        ).astype(out_dt, copy=False)

    na = None if ctx.normals is None else as_f64(ctx.normals).reshape(-1, 3)
    if spec.is_vector:
        if ctx.strengths is None:
            raise ValueError(f"{spec.kind} requires force strengths (N_s, 3)")
        if nt == 0 or ctx.s_arr.shape[0] == 0:
            return np.zeros((nt, 3), dtype=out_dt)
        c1, c2 = spec.c1_c2
        if shared_ball:
            assert aot is not None
            ov = np.zeros((nt, 3))
            aot.sb_elasticity(
                ctx.nb, p, float(c1), float(c2), ctx.c_arr, ctx.s_arr,
                as_f64(ctx.strengths).reshape(-1, 3), ctx.s_off, ctx.nss,
                ctx.t_arr, ctx.t_off, ctx.nt_threads, ov,
            )
            return ov.astype(out_dt, copy=False)
        par = ctx.nt_threads > 1 and ctx.nb >= 2
        if par:
            _set_uts_omp_threads(ctx.nt_threads)
        return _run_uts_poly_kernel(
            "ts_elasticity_3d", parallel=par, has_ord1=(p >= 1), n_balls=ctx.nb,
            n_src_shared=ctx.nss, s_off=ctx.s_off, t_off=ctx.t_off, n_rec=p + 1,
            centers=ctx.c_arr, sources=ctx.s_arr, targets=ctx.t_arr,
            forces=np.ascontiguousarray(ctx.strengths, dtype=ctx.real_dt).reshape(
                -1, 3
            ),
            scalars=(("c1", float(c1)), ("c2", float(c2)), ("ord_f", float(p))),
            dtype=ctx.real_dt,
        )
    if spec.is_complex:
        assert aot is not None
        qr, qi = _split_opt_complex(ctx.strengths)
        dr, di = _split_opt_complex(ctx.dipoles)
        ore, oim = np.zeros(nt), np.zeros(nt)
        aot.bessel(
            "sb_helmholtz_3d" if shared_ball else "ts_helmholtz_3d",
            ctx.nb, p, float(spec.wavenumber), ctx.c_arr, ctx.s_arr, qr, qi, na,
            dr, di, ctx.s_off, ctx.nss, ctx.t_arr, ctx.t_off, ctx.nt_threads,
            ore, oim,
        )
        return (ore + 1j * oim).astype(out_dt, copy=False)
    if nt == 0 or ctx.s_arr.shape[0] == 0:
        return np.zeros(nt, dtype=out_dt)

    qa = None if ctx.strengths is None else as_f64(ctx.strengths).ravel()
    da = None if ctx.dipoles is None else as_f64(ctx.dipoles).ravel()
    hd = na is not None and da is not None
    if is_poly:
        par = ctx.nt_threads > 1 and ctx.nb >= 2
        if par:
            _set_uts_omp_threads(ctx.nt_threads)
        pc: dict[str, Any] = {
            "parallel": par, "has_ord1": (p >= 1), "n_balls": ctx.nb,
            "n_src_shared": ctx.nss, "s_off": ctx.s_off, "t_off": ctx.t_off,
            "n_rec": max(0, p - 1),
            "charges": (
                np.zeros(ctx.s_arr.shape[0], dtype=ctx.real_dt) if qa is None else qa
            ),
            "normals": na if hd else None, "dipoles": da if hd else None,
            "dtype": ctx.real_dt,
        }
        if spec.kind in ("laplace", "anisotropic_diffusion") or zero_dr:
            if spec.kind == "anisotropic_diffusion":
                mm = spec.whitening_matrix
                cu, su, tu = ctx.c_arr @ mm.T, ctx.s_arr @ mm.T, ctx.t_arr @ mm.T
                pc["normals"] = None if not hd or na is None else (na @ mm.T)
                pref = _INV_4PI / spec.det_a_sqrt
            else:
                cu, su, tu, pref = ctx.c_arr, ctx.s_arr, ctx.t_arr, _INV_4PI
            return _run_uts_poly_kernel(
                "ts_laplace_3d", centers=cu, sources=su, targets=tu,
                scalars=(("lam", 0.5), ("c_s", float(pref))), **pc,
            )
        is_b = spec.kind == "biharmonic"
        kn = "ts_biharmonic_3d" if is_b else "ts_fractional_laplacian_3d"
        sc = (
            (("lam", 0.5), ("c_s", -_INV_8PI)) if is_b
            else (
                ("lam", float(spec.fractional_lambda)),
                ("c_s", float(spec.fractional_prefactor)),
            )
        )
        return _run_uts_poly_kernel(
            kn, centers=ctx.c_arr, sources=ctx.s_arr, targets=ctx.t_arr,
            scalars=sc, **pc,
        )

    assert aot is not None
    out = np.zeros(nt)
    com = (
        ctx.c_arr, ctx.s_arr, qa, na, da, ctx.s_off, ctx.nss, ctx.t_arr, ctx.t_off
    )
    if spec.kind in ("laplace", "anisotropic_diffusion") or zero_dr:
        mm = spec.whitening_matrix if spec.kind == "anisotropic_diffusion" else None
        pf = _INV_4PI / (spec.det_a_sqrt if mm is not None else 1.0)
        kw = (
            {"aux_flag": 1, "aux_vec": as_f64(mm).reshape(9)}
            if mm is not None else {}
        )
        aot.sb_scalar(
            "sb_laplace_3d", ctx.nb, p, com, ctx.nt_threads, out, p0=pf, **kw
        )
    elif spec.kind in ("yukawa", "advection_diffusion"):
        bv = None if spec.kind == "yukawa" else as_f64(spec.drift)
        kap = float(spec.kappa) if bv is None else float(np.linalg.norm(bv))
        if shared_ball:
            kw = {}
            if bv is not None:
                av = np.zeros(9)
                av[:3] = bv[:3]
                kw = {"aux_flag": 1, "aux_vec": av}
            aot.sb_scalar(
                "sb_yukawa_3d", ctx.nb, p, com, ctx.nt_threads, out, p0=kap, **kw
            )
        else:
            aot.bessel(
                "ts_yukawa_3d", ctx.nb, p, kap, ctx.c_arr, ctx.s_arr, qa, None,
                na, da, None, ctx.s_off, ctx.nss, ctx.t_arr, ctx.t_off,
                ctx.nt_threads, out, drift=bv,
            )
    elif spec.kind == "biharmonic":
        aot.sb_scalar("sb_biharmonic_3d", ctx.nb, p, com, ctx.nt_threads, out)
    elif spec.kind == "modified_biharmonic":
        ol = _eval_values(
            replace(
                ctx, spec=UniversalPDESpec("laplace"), real_dt=np.dtype(np.float64)
            ),
            shared_ball=shared_ball,
        )
        oy = _eval_values(
            replace(
                ctx, spec=UniversalPDESpec("yukawa", kappa=spec.kappa),
                real_dt=np.dtype(np.float64),
            ),
            shared_ball=shared_ball,
        )
        out[:] = (ol - oy) / (spec.kappa * spec.kappa)
    elif spec.kind == "fractional_laplacian":
        gam = _gegenbauer_to_legendre_matrix(p, spec.fractional_lambda)
        aot.sb_scalar(
            "sb_fractional_laplacian_3d", ctx.nb, p, com, ctx.nt_threads, out,
            p0=spec.fractional_lambda, p1=spec.fractional_prefactor,
            gamma_mat=as_f64(gam).ravel(),
        )
    return out.astype(out_dt, copy=False)


def _eval_expansion_public(
    shared_ball: bool, spec: UniversalPDESpec, sources: np.ndarray,
    strengths: np.ndarray | None, targets: np.ndarray, centers: np.ndarray,
    order: int, *, normals: np.ndarray | None, dipoles: np.ndarray | None,
    src_offsets: np.ndarray | None, tgt_offsets: np.ndarray | None,
    n_threads: int, use_c: bool, zonal_table: ScalarZonalTable | None,
    precision: str, return_grad: bool,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    p = int(order)
    if p < 0 or p > 60:
        raise ValueError(f"order must lie in [0, 60], got {p}")
    rdt = _resolve_uts_real_dtype(
        precision, sources, strengths, targets, centers, normals, dipoles
    )
    ca, sa, ta, so, to, nb, nss = _normalize_batched_inputs(
        sources, targets, centers, src_offsets, tgt_offsets
    )
    ctx = _EvalCtx(
        spec, p, ca, sa, strengths, ta, so, to, nb, nss, normals, dipoles,
        max(1, int(n_threads)), use_c, zonal_table, rdt,
    )
    val = _eval_values(ctx, shared_ball=shared_ball)
    if not return_grad:
        return val
    return val, _compute_grad_via_dispatch(
        spec,
        lambda ed, nq: _eval_values(
            replace(ctx, strengths=None, normals=ed, dipoles=nq),
            shared_ball=shared_ball,
        ),
        lambda ts, tos: _eval_values(
            replace(ctx, t_arr=ts, t_off=tos, real_dt=np.dtype(np.float64)),
            shared_ball=shared_ball,
        ),
        sa, strengths, ta, to, normals=normals, dipoles=dipoles, real_dt=rdt,
    )


def evaluate_target_specific(
    spec: UniversalPDESpec, sources: np.ndarray, strengths: np.ndarray | None,
    targets: np.ndarray, centers: np.ndarray, order: int, *,
    normals: np.ndarray | None = None, dipoles: np.ndarray | None = None,
    src_offsets: np.ndarray | None = None, tgt_offsets: np.ndarray | None = None,
    n_threads: int = 1, use_c: bool = True,
    zonal_table: ScalarZonalTable | None = None,
    precision: str = "auto", return_grad: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate the universal :math:`O(p)` target-specific local expansion."""
    return _eval_expansion_public(
        False, spec, sources, strengths, targets, centers, order,
        normals=normals, dipoles=dipoles, src_offsets=src_offsets,
        tgt_offsets=tgt_offsets, n_threads=n_threads, use_c=use_c,
        zonal_table=zonal_table, precision=precision, return_grad=return_grad,
    )


def evaluate_shared_ball(
    spec: UniversalPDESpec, sources: np.ndarray, strengths: np.ndarray | None,
    targets: np.ndarray, centers: np.ndarray, order: int, *,
    normals: np.ndarray | None = None, dipoles: np.ndarray | None = None,
    src_offsets: np.ndarray | None = None, tgt_offsets: np.ndarray | None = None,
    n_threads: int = 1, use_c: bool = True,
    zonal_table: ScalarZonalTable | None = None,
    precision: str = "auto", return_grad: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate the :math:`O(p^2)` orthonormal sphere local expansion baseline."""
    return _eval_expansion_public(
        True, spec, sources, strengths, targets, centers, order,
        normals=normals, dipoles=dipoles, src_offsets=src_offsets,
        tgt_offsets=tgt_offsets, n_threads=n_threads, use_c=use_c,
        zonal_table=zonal_table, precision=precision, return_grad=return_grad,
    )


def _direct_scalar_kernel_pair(
    spec: UniversalPDESpec, disp: np.ndarray, nb_a: np.ndarray | None, hd: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    k = spec.kind
    if k in ("laplace", "yukawa", "helmholtz", "anisotropic_diffusion"):
        kw: dict[str, Any] = {"dim": 3, "family": k, "diag_tol_sq": 0.0}
        if k == "anisotropic_diffusion":
            mm = spec.whitening_matrix
            kw["aniso_metric_inv"], kw["aniso_prefactor"] = (
                mm.T @ mm, _INV_4PI / spec.det_a_sqrt
            )
        elif k in ("yukawa", "helmholtz"):
            kw["param"] = float(spec.kappa if k == "yukawa" else spec.wavenumber)
        g_sl = eval_scalar_sl_greens(disp, **kw)
        if not (hd and nb_a is not None):
            return g_sl, None
        gy = eval_scalar_dl_grad_y(disp, **kw)
        n_eff = (
            nb_a @ kw["aniso_metric_inv"] if k == "anisotropic_diffusion" else nb_a
        )
        return g_sl, np.einsum("ijb,jb->ij", gy, n_eff)
    r = np.linalg.norm(disp, axis=-1)
    nd = np.einsum("jb,ijb->ij", nb_a, disp) if (hd and nb_a is not None) else None
    if k == "advection_diffusion":
        bv = np.asarray(spec.drift, dtype=np.float64)
        bn = float(np.linalg.norm(bv))
        g_sl = _INV_4PI * np.exp(np.einsum("a,ija->ij", bv, disp) - bn * r) / r
        g_dl = (
            None if (nd is None or nb_a is None)
            else g_sl * ((1.0 + bn * r) * nd / (r * r) - (nb_a @ bv)[None, :])
        )
        return g_sl, g_dl
    g_sl = spec.radial_kernel_scalar(r)
    if nd is None:
        return g_sl, None
    if k == "biharmonic":
        dg: Any = -_INV_8PI
    elif k == "modified_biharmonic":
        kap = float(spec.kappa)
        dg = -_INV_4PI / (kap * kap) * (
            -np.expm1(-kap * r) - kap * r * np.exp(-kap * r)
        ) / (r * r)
    elif k == "fractional_laplacian":
        lam = spec.fractional_lambda
        dg = -2.0 * lam * spec.fractional_prefactor * np.power(r, -2.0 * lam - 1.0)
    else:
        sig, u = float(spec.sigma), r / float(spec.sigma)
        c_erf = 2.0 / (math.sqrt(math.pi) * sig)
        dg = _INV_4PI * (c_erf * np.exp(-(u * u)) * r - special.erf(u)) / (r * r)
    return g_sl, -dg * nd / r


def _eval_direct_values(
    spec: UniversalPDESpec, s_arr: np.ndarray, strengths: np.ndarray | None,
    t_arr: np.ndarray, *, normals: np.ndarray | None, dipoles: np.ndarray | None,
    s_off: np.ndarray | None, t_off: np.ndarray, real_dt: np.dtype[Any],
) -> np.ndarray:
    nt, nb = t_arr.shape[0], len(t_off) - 1
    hd = normals is not None and dipoles is not None
    na = (
        None if normals is None
        else np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    )
    dt64 = np.complex128 if spec.is_complex else np.float64
    out = np.zeros((nt, 3) if spec.is_vector else nt, dtype=dt64)
    for b in range(nb):
        s0, s1 = (
            (0, s_arr.shape[0]) if s_off is None
            else (int(s_off[b]), int(s_off[b + 1]))
        )
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        if t1 <= t0 or s1 <= s0:
            continue
        disp = t_arr[t0:t1, None, :] - s_arr[None, s0:s1, :]
        if spec.is_vector:
            assert strengths is not None
            out[t0:t1] = np.einsum(
                "ijab,jb->ia", spec.tensor_kernel_eval(disp),
                np.asarray(strengths, dtype=np.float64).reshape(-1, 3)[s0:s1],
            )
            continue
        g_sl, g_dl = _direct_scalar_kernel_pair(
            spec, disp, None if na is None else na[s0:s1], hd
        )
        res = np.zeros(t1 - t0, dtype=dt64)
        if strengths is not None:
            res += g_sl @ np.asarray(strengths, dtype=dt64).ravel()[s0:s1]
        if g_dl is not None and dipoles is not None:
            res += g_dl @ np.asarray(dipoles, dtype=dt64).ravel()[s0:s1]
        out[t0:t1] = res
    return out.astype(_out_dtype(spec, real_dt), copy=False)


def evaluate_direct(
    spec: UniversalPDESpec, sources: np.ndarray, strengths: np.ndarray | None,
    targets: np.ndarray, *, normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None, src_offsets: np.ndarray | None = None,
    tgt_offsets: np.ndarray | None = None, precision: str = "auto",
    return_grad: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate exact direct :math:`O(N_s N_t)` Green's function reference."""
    rdt = _resolve_uts_real_dtype(
        precision, sources, strengths, targets, normals, dipoles
    )
    sa = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    ta = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    to = (
        np.array([0, ta.shape[0]], dtype=np.int32)
        if tgt_offsets is None else np.asarray(tgt_offsets, dtype=np.int32)
    )
    so = None if src_offsets is None else np.asarray(src_offsets, dtype=np.int32)
    val = _eval_direct_values(
        spec, sa, strengths, ta, normals=normals, dipoles=dipoles,
        s_off=so, t_off=to, real_dt=rdt,
    )
    if not return_grad:
        return val
    return val, _compute_grad_via_dispatch(
        spec,
        lambda ed, nq: _eval_direct_values(
            spec, sa, None, ta, normals=ed, dipoles=nq,
            s_off=so, t_off=to, real_dt=rdt,
        ),
        lambda ts, tos: _eval_direct_values(
            spec, sa, strengths, ts, normals=normals, dipoles=dipoles,
            s_off=so, t_off=tos, real_dt=np.dtype(np.float64),
        ),
        sa, strengths, ta, to, normals=normals, dipoles=dipoles, real_dt=rdt,
    )
