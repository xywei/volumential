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


def _out_dtype(spec: UniversalPDESpec, real_dt: np.dtype[Any]) -> np.dtype[Any]:
    """Return output NumPy dtype matching ``(spec, real_dt)``."""
    return (
        np.dtype(np.complex64 if real_dt == np.float32 else np.complex128)
        if spec.is_complex else real_dt
    )


def _split_opt_complex(
    arr: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Split optional complex array into contiguous ``(real, imag)`` views."""
    if arr is None:
        return None, None
    return as_f64(np.real(arr)).ravel(), as_f64(np.imag(arr)).ravel()


def _compute_grad_via_dispatch(
    spec: UniversalPDESpec, eval_scalar_fn: Any, eval_shift_fn: Any,
    s_arr: np.ndarray, strengths: np.ndarray | None, t_arr: np.ndarray,
    t_off: np.ndarray, *, normals: np.ndarray | None, dipoles: np.ndarray | None,
    real_dt: np.dtype[Any],
) -> np.ndarray:
    """Compute target gradient ``grad_x u(x)`` across all 11 PDEs."""
    nt, out_dt = int(t_arr.shape[0]), _out_dtype(spec, real_dt)
    if nt == 0:
        return np.zeros((0, 3, 3) if spec.is_vector else (0, 3), dtype=out_dt)
    if (
        not spec.is_vector
        and not (normals is not None and dipoles is not None)
        and strengths is not None
    ):
        neg_q, grad = -np.asarray(strengths), np.empty((nt, 3), dtype=out_dt)
        for d in range(3):
            ed = np.zeros((int(s_arr.shape[0]), 3), dtype=np.float64)
            ed[:, d] = 1.0
            grad[:, d] = eval_scalar_fn(ed, neg_q)
        return grad
    rad_m = float(np.mean(np.linalg.norm(s_arr - np.mean(t_arr, 0), axis=1)))
    h = 1e-4 * max(rad_m, 0.1)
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
    """Bundled normalized inputs for internal UTS evaluation dispatch."""

    spec: UniversalPDESpec
    p: int
    c_arr: np.ndarray
    s_arr: np.ndarray
    strengths: np.ndarray | None
    t_arr: np.ndarray
    s_off: np.ndarray | None
    t_off: np.ndarray
    n_balls: int
    n_src_shared: int
    normals: np.ndarray | None
    dipoles: np.ndarray | None
    nt_threads: int
    use_c: bool
    zonal_table: ScalarZonalTable | None
    real_dt: np.dtype[Any]


def _eval_helmholtz_aot(
    aot: Any, stage: str, ctx: _EvalCtx, na: np.ndarray | None,
    nt: int, out_dt: np.dtype[Any],
) -> np.ndarray:
    """Shared TS/SB complex Helmholtz StageBundle dispatch."""
    qr, qi = _split_opt_complex(ctx.strengths)
    dr, di = _split_opt_complex(ctx.dipoles)
    ore, oim = np.zeros(nt), np.zeros(nt)
    aot[stage](
        ctx.n_balls, ctx.p, float(ctx.spec.wavenumber), ctx.c_arr, ctx.s_arr,
        qr, qi, na, dr, di, ctx.s_off, ctx.n_src_shared, ctx.t_arr, ctx.t_off,
        ctx.nt_threads, ore, oim,
    )
    return (ore + 1j * oim).astype(out_dt, copy=False)


def _eval_rke_zonal(ctx: _EvalCtx, *, shared_ball: bool) -> np.ndarray:
    """Shared TS/SB windowed-RKE automatic zonal table dispatch."""
    tbl = ctx.zonal_table or _auto_build_table_for_data(
        ctx.spec, ctx.p, ctx.c_arr, ctx.s_arr, ctx.t_arr, ctx.s_off, ctx.t_off
    )
    fn = (
        AutomaticZonalExtractor.evaluate_scalar_shared_ball
        if shared_ball else AutomaticZonalExtractor.evaluate_scalar
    )
    return fn(
        tbl, ctx.s_arr, ctx.strengths, ctx.t_arr, ctx.c_arr,
        normals=ctx.normals, dipoles=ctx.dipoles, src_offsets=ctx.s_off,
        tgt_offsets=ctx.t_off, n_threads=ctx.nt_threads, use_c=ctx.use_c,
    ).astype(_out_dtype(ctx.spec, ctx.real_dt), copy=False)


def _eval_ts_values(ctx: _EvalCtx) -> np.ndarray:
    """Internal target-specific O(p) value evaluator (fp64 or fp32)."""
    spec, p = ctx.spec, ctx.p
    nt, out_dt = int(ctx.t_arr.shape[0]), _out_dtype(spec, ctx.real_dt)
    if spec.kind == "windowed_rke_erf":
        return _eval_rke_zonal(ctx, shared_ball=False)

    use_l = bool(ctx.use_c and native_c_available())
    aot = _load_uts_aot_helpers() if ctx.use_c else None
    zero_dr = (
        spec.kind == "advection_diffusion"
        and float(np.linalg.norm(np.asarray(spec.drift, dtype=np.float64))) <= 1e-15
    )
    is_poly = (
        spec.kind in (
            "laplace", "anisotropic_diffusion", "biharmonic",
            "stokes", "navier_elasticity", "fractional_laplacian",
        )
        or zero_dr
    )
    if (is_poly and not use_l) or (not is_poly and aot is None):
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
    par = ctx.nt_threads > 1 and ctx.n_balls >= 2
    if par and is_poly:
        _set_uts_omp_threads(ctx.nt_threads)
    if spec.is_vector:
        if ctx.strengths is None:
            raise ValueError(
                f"{spec.kind} requires force strengths of shape (N_s, 3)"
            )
        if nt == 0 or ctx.s_arr.shape[0] == 0:
            return np.zeros((nt, 3), dtype=out_dt)
        c1, c2 = spec.c1_c2
        f_arr = np.ascontiguousarray(ctx.strengths, dtype=ctx.real_dt).reshape(-1, 3)
        return _run_uts_poly_kernel(
            "ts_elasticity_3d", parallel=par, has_ord1=(p >= 1),
            n_balls=ctx.n_balls, n_src_shared=ctx.n_src_shared, s_off=ctx.s_off,
            t_off=ctx.t_off, n_rec=p + 1, centers=ctx.c_arr, sources=ctx.s_arr,
            targets=ctx.t_arr, forces=f_arr,
            scalars=(("c1", float(c1)), ("c2", float(c2)), ("ord_f", float(p))),
            dtype=ctx.real_dt,
        )
    if spec.is_complex:
        return _eval_helmholtz_aot(aot, "ts_helmholtz_3d", ctx, na, nt, out_dt)
    if nt == 0 or ctx.s_arr.shape[0] == 0:
        return np.zeros(nt, dtype=out_dt)
    qa = None if ctx.strengths is None else as_f64(ctx.strengths).ravel()
    da = None if ctx.dipoles is None else as_f64(ctx.dipoles).ravel()
    hd = na is not None and da is not None
    pc: dict[str, Any] = {
        "parallel": par, "has_ord1": (p >= 1), "n_balls": ctx.n_balls,
        "n_src_shared": ctx.n_src_shared, "s_off": ctx.s_off, "t_off": ctx.t_off,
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
            scalars=(("prefactor", float(pref)),), **pc,
        )
    if spec.kind == "biharmonic":
        return _run_uts_poly_kernel(
            "ts_biharmonic_3d", centers=ctx.c_arr, sources=ctx.s_arr,
            targets=ctx.t_arr, **pc,
        )
    if spec.kind == "fractional_laplacian":
        sc = (
            ("lam", float(spec.fractional_lambda)),
            ("c_s", float(spec.fractional_prefactor)),
        )
        return _run_uts_poly_kernel(
            "ts_fractional_laplacian_3d", centers=ctx.c_arr, sources=ctx.s_arr,
            targets=ctx.t_arr, scalars=sc, **pc,
        )
    assert aot is not None
    out64 = np.zeros(nt)
    com = (
        ctx.c_arr, ctx.s_arr, qa, na, da, ctx.s_off, ctx.n_src_shared,
        ctx.t_arr, ctx.t_off,
    )
    if spec.kind in ("yukawa", "advection_diffusion"):
        bv = None if spec.kind == "yukawa" else as_f64(spec.drift)
        kap = float(spec.kappa) if bv is None else float(np.linalg.norm(bv))
        aot["ts_yukawa_3d"](ctx.n_balls, p, kap, *com, bv, ctx.nt_threads, out64)
    elif spec.kind == "modified_biharmonic":
        ol = _eval_ts_values(replace(
            ctx, spec=UniversalPDESpec("laplace"), real_dt=np.dtype(np.float64)
        ))
        oy = np.zeros(nt)
        aot["ts_yukawa_3d"](
            ctx.n_balls, p, float(spec.kappa), *com, None, ctx.nt_threads, oy
        )
        out64[:] = (ol - oy) / (spec.kappa * spec.kappa)
    return out64.astype(out_dt, copy=False)


def _eval_sb_values(ctx: _EvalCtx) -> np.ndarray:
    """Internal shared-ball O(p^2) value evaluator (fp64 or fp32)."""
    spec, p = ctx.spec, ctx.p
    nt, out_dt = int(ctx.t_arr.shape[0]), _out_dtype(spec, ctx.real_dt)
    if spec.kind == "windowed_rke_erf":
        return _eval_rke_zonal(ctx, shared_ball=True)
    aot = _load_uts_aot_helpers() if ctx.use_c else None
    if aot is None:
        return _eval_ts_values(replace(ctx, use_c=False))
    na = None if ctx.normals is None else as_f64(ctx.normals).reshape(-1, 3)
    if spec.is_vector:
        if ctx.strengths is None:
            raise ValueError(
                f"{spec.kind} requires force strengths of shape (N_s, 3)"
            )
        ov, (c1, c2) = np.zeros((nt, 3)), spec.c1_c2
        aot["sb_elasticity_3d"](
            ctx.n_balls, p, float(c1), float(c2), ctx.c_arr, ctx.s_arr,
            as_f64(ctx.strengths).reshape(-1, 3), ctx.s_off, ctx.n_src_shared,
            ctx.t_arr, ctx.t_off, ctx.nt_threads, ov,
        )
        return ov.astype(out_dt, copy=False)
    if spec.is_complex:
        return _eval_helmholtz_aot(aot, "sb_helmholtz_3d", ctx, na, nt, out_dt)
    qa = None if ctx.strengths is None else as_f64(ctx.strengths).ravel()
    da = None if ctx.dipoles is None else as_f64(ctx.dipoles).ravel()
    out = np.zeros(nt)
    com = (
        ctx.c_arr, ctx.s_arr, qa, na, da, ctx.s_off, ctx.n_src_shared,
        ctx.t_arr, ctx.t_off,
    )
    if spec.kind in ("laplace", "anisotropic_diffusion"):
        mm = spec.whitening_matrix if spec.kind == "anisotropic_diffusion" else None
        pf = _INV_4PI / (spec.det_a_sqrt if mm is not None else 1.0)
        aot["sb_laplace_3d"](ctx.n_balls, p, *com, mm, pf, ctx.nt_threads, out)
    elif spec.kind in ("yukawa", "advection_diffusion"):
        bv = None if spec.kind == "yukawa" else as_f64(spec.drift)
        bn = float(spec.kappa) if bv is None else float(np.linalg.norm(bv))
        if bv is not None and bn <= 1e-15:
            aot["sb_laplace_3d"](
                ctx.n_balls, p, *com, None, _INV_4PI, ctx.nt_threads, out
            )
        else:
            aot["sb_yukawa_3d"](ctx.n_balls, p, bn, *com, bv, ctx.nt_threads, out)
    elif spec.kind == "biharmonic":
        aot["sb_biharmonic_3d"](ctx.n_balls, p, *com, ctx.nt_threads, out)
    elif spec.kind == "modified_biharmonic":
        ol, oy = np.zeros(nt), np.zeros(nt)
        aot["sb_laplace_3d"](
            ctx.n_balls, p, *com, None, _INV_4PI, ctx.nt_threads, ol
        )
        aot["sb_yukawa_3d"](
            ctx.n_balls, p, float(spec.kappa), *com, None, ctx.nt_threads, oy
        )
        out[:] = (ol - oy) / (spec.kappa * spec.kappa)
    elif spec.kind == "fractional_laplacian":
        gam = _gegenbauer_to_legendre_matrix(p, spec.fractional_lambda)
        aot["sb_fractional_laplacian_3d"](
            ctx.n_balls, p, spec.fractional_lambda, spec.fractional_prefactor,
            gam, *com, ctx.nt_threads, out,
        )
    return out.astype(out_dt, copy=False)


def _eval_expansion_public(
    eval_fn: Any, spec: UniversalPDESpec, sources: np.ndarray,
    strengths: np.ndarray | None, targets: np.ndarray, centers: np.ndarray,
    order: int, *, normals: np.ndarray | None, dipoles: np.ndarray | None,
    src_offsets: np.ndarray | None, tgt_offsets: np.ndarray | None,
    n_threads: int, use_c: bool, zonal_table: ScalarZonalTable | None,
    precision: str, return_grad: bool,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Shared validation, precision inference, and optional gradient wrapper."""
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
    val = eval_fn(ctx)
    if not return_grad:
        return val
    return val, _compute_grad_via_dispatch(
        spec,
        lambda ed, nq: eval_fn(replace(ctx, strengths=None, normals=ed, dipoles=nq)),
        lambda ts, tos: eval_fn(
            replace(ctx, t_arr=ts, t_off=tos, real_dt=np.dtype(np.float64))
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
        _eval_ts_values, spec, sources, strengths, targets, centers, order,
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
        _eval_sb_values, spec, sources, strengths, targets, centers, order,
        normals=normals, dipoles=dipoles, src_offsets=src_offsets,
        tgt_offsets=tgt_offsets, n_threads=n_threads, use_c=use_c,
        zonal_table=zonal_table, precision=precision, return_grad=return_grad,
    )


def _direct_scalar_kernel_pair(
    spec: UniversalPDESpec, disp: np.ndarray, nb_a: np.ndarray | None, hd: bool,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Evaluate direct scalar ``(G_sl, G_dl)`` kernel matrices for one ball."""
    k = spec.kind
    if k == "anisotropic_diffusion":
        mm = spec.whitening_matrix
        dw = np.einsum("ab,ijb->ija", mm, disp)
        r, pref = np.linalg.norm(dw, axis=-1), _INV_4PI / spec.det_a_sqrt
        nd = (
            np.einsum("jb,ijb->ij", nb_a @ mm.T, dw)
            if (hd and nb_a is not None) else None
        )
        return pref / r, None if nd is None else (pref * nd / (r**3))
    r = np.linalg.norm(disp, axis=-1)
    nd = np.einsum("jb,ijb->ij", nb_a, disp) if (hd and nb_a is not None) else None
    if k == "laplace":
        return _INV_4PI / r, None if nd is None else (_INV_4PI * nd / (r**3))
    if k in ("yukawa", "helmholtz"):
        p = float(spec.wavenumber) if k == "helmholtz" else float(spec.kappa)
        z = (1j * p) if k == "helmholtz" else (-p)
        ek = _INV_4PI * np.exp(z * r)
        return ek / r, None if nd is None else (ek * (1.0 - z * r) * nd / (r**3))
    if k == "biharmonic":
        return -_INV_8PI * r, None if nd is None else (_INV_8PI * nd / r)
    if k == "modified_biharmonic":
        kap = float(spec.kappa)
        ik2, em1 = 1.0 / (kap * kap), np.expm1(-kap * r)
        g_dl = (
            None if nd is None
            else (_INV_4PI * ik2 * (-em1 - kap * r * np.exp(-kap * r)) * nd / (r**3))
        )
        return -_INV_4PI * ik2 * em1 / r, g_dl
    if k == "advection_diffusion":
        bv = np.asarray(spec.drift, dtype=np.float64)
        bn = float(np.linalg.norm(bv))
        g_sl = _INV_4PI * np.exp(np.einsum("a,ija->ij", bv, disp) - bn * r) / r
        g_dl = (
            None if (nd is None or nb_a is None)
            else g_sl * ((1.0 + bn * r) * nd / (r * r) - (nb_a @ bv)[None, :])
        )
        return g_sl, g_dl
    if k == "fractional_laplacian":
        lam, cs = spec.fractional_lambda, spec.fractional_prefactor
        g_dl = (
            None if nd is None
            else (2.0 * lam * cs * np.power(r, -2.0 * lam - 2.0) * nd)
        )
        return cs * np.power(r, -2.0 * lam), g_dl
    sig, u = float(spec.sigma), r / float(spec.sigma)
    c_erf = 2.0 / (math.sqrt(math.pi) * sig)
    dg = _INV_4PI * (c_erf * np.exp(-(u * u)) * r - special.erf(u)) / (r * r)
    return spec.radial_kernel_scalar(r), None if nd is None else (-dg * nd / r)


def _eval_direct_values(
    spec: UniversalPDESpec, s_arr: np.ndarray, strengths: np.ndarray | None,
    t_arr: np.ndarray, *, normals: np.ndarray | None, dipoles: np.ndarray | None,
    s_off: np.ndarray | None, t_off: np.ndarray, real_dt: np.dtype[Any],
) -> np.ndarray:
    """Internal direct Green's function reference evaluator."""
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
            (0, s_arr.shape[0])
            if s_off is None else (int(s_off[b]), int(s_off[b + 1]))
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
        qb = (
            None if strengths is None
            else np.asarray(strengths, dtype=dt64).ravel()[s0:s1]
        )
        db = (
            None if dipoles is None
            else np.asarray(dipoles, dtype=dt64).ravel()[s0:s1]
        )
        g_sl, g_dl = _direct_scalar_kernel_pair(
            spec, disp, None if na is None else na[s0:s1], hd
        )
        res = np.zeros(t1 - t0, dtype=dt64)
        if qb is not None:
            res += g_sl @ qb
        if g_dl is not None and db is not None:
            res += g_dl @ db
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
