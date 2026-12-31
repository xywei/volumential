# SPDX-License-Identifier: MIT
"""Public O(p) target-specific, O(p^2) shared-ball, and direct evaluators."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from scipy import special

from volumential._runtime.native_c_backend import native_c_available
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
        if spec.is_complex
        else real_dt
    )


def _split_opt_complex(
    arr: np.ndarray | None,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Split optional complex array into contiguous ``(real, imag)`` views."""
    if arr is None:
        return None, None
    return (
        np.ascontiguousarray(np.real(arr), dtype=np.float64).ravel(),
        np.ascontiguousarray(np.imag(arr), dtype=np.float64).ravel(),
    )


def _compute_grad_via_dispatch(
    spec: UniversalPDESpec,
    eval_scalar_fn: Any,
    eval_shift_fn: Any,
    s_arr: np.ndarray,
    strengths: np.ndarray | None,
    t_arr: np.ndarray,
    t_off: np.ndarray,
    *,
    normals: np.ndarray | None,
    dipoles: np.ndarray | None,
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
        neg_q = -np.asarray(strengths)
        grad = np.empty((nt, 3), dtype=out_dt)
        for d in range(3):
            e_d = np.zeros((int(s_arr.shape[0]), 3), dtype=np.float64)
            e_d[:, d] = 1.0
            grad[:, d] = eval_scalar_fn(e_d, neg_q)
        return grad
    h = 1e-4 * max(
        float(np.mean(np.linalg.norm(s_arr - np.mean(t_arr, axis=0), axis=1))), 0.1
    )
    grad = np.zeros((nt, 3, 3) if spec.is_vector else (nt, 3), dtype=out_dt)
    inv_12h = 1.0 / (12.0 * h)
    for d in range(3):
        sh = np.zeros((1, 3), dtype=np.float64)
        sh[0, d] = h
        deriv = (
            -eval_shift_fn(t_arr + 2.0 * sh, t_off)
            + 8.0 * eval_shift_fn(t_arr + sh, t_off)
            - 8.0 * eval_shift_fn(t_arr - sh, t_off)
            + eval_shift_fn(t_arr - 2.0 * sh, t_off)
        ) * inv_12h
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


def _eval_ts_values(ctx: _EvalCtx) -> np.ndarray:
    """Internal target-specific O(p) value evaluator (fp64 or fp32)."""
    spec, p = ctx.spec, ctx.p
    nt, out_dt = int(ctx.t_arr.shape[0]), _out_dtype(spec, ctx.real_dt)
    if spec.kind == "windowed_rke_erf":
        tbl = ctx.zonal_table or _auto_build_table_for_data(
            spec, p, ctx.c_arr, ctx.s_arr, ctx.t_arr, ctx.s_off, ctx.t_off
        )
        return AutomaticZonalExtractor.evaluate_scalar(
            tbl,
            ctx.s_arr,
            ctx.strengths,
            ctx.t_arr,
            ctx.c_arr,
            normals=ctx.normals,
            dipoles=ctx.dipoles,
            src_offsets=ctx.s_off,
            tgt_offsets=ctx.t_off,
            n_threads=ctx.nt_threads,
            use_c=ctx.use_c,
        ).astype(out_dt, copy=False)

    use_loopty = bool(ctx.use_c and native_c_available())
    aot = _load_uts_aot_helpers() if ctx.use_c else None
    is_zero_drift = (
        spec.kind == "advection_diffusion"
        and float(np.linalg.norm(np.asarray(spec.drift, dtype=np.float64))) <= 1e-15
    )
    is_poly_kind = (
        spec.kind
        in (
            "laplace",
            "anisotropic_diffusion",
            "biharmonic",
            "stokes",
            "navier_elasticity",
            "fractional_laplacian",
        )
        or is_zero_drift
    )
    if (is_poly_kind and not use_loopty) or (not is_poly_kind and aot is None):
        dt64 = np.complex128 if spec.is_complex else np.float64
        res = _numpy_ts_fallback(
            spec,
            p,
            ctx.c_arr,
            ctx.s_arr,
            None if ctx.strengths is None else np.asarray(ctx.strengths, dtype=dt64),
            None
            if ctx.normals is None
            else np.asarray(ctx.normals, dtype=np.float64).reshape(-1, 3),
            None
            if ctx.dipoles is None
            else np.asarray(ctx.dipoles, dtype=dt64).ravel(),
            ctx.s_off,
            ctx.t_arr,
            ctx.t_off,
            ctx.zonal_table,
        )
        return res.astype(out_dt, copy=False)

    n_arr = (
        None
        if ctx.normals is None
        else np.ascontiguousarray(ctx.normals, dtype=np.float64).reshape(-1, 3)
    )
    par = ctx.nt_threads > 1 and ctx.n_balls >= 2
    if par and is_poly_kind:
        _set_uts_omp_threads(ctx.nt_threads)

    if spec.is_vector:
        if ctx.strengths is None:
            raise ValueError(
                f"{spec.kind} requires force strengths of shape (N_s, 3)"
            )
        if nt == 0 or ctx.s_arr.shape[0] == 0:
            return np.zeros((nt, 3), dtype=out_dt)
        c1, c2 = spec.c1_c2
        return _run_uts_poly_kernel(
            "ts_elasticity_3d",
            parallel=par,
            has_ord1=(p >= 1),
            n_balls=ctx.n_balls,
            n_src_shared=ctx.n_src_shared,
            s_off=ctx.s_off,
            t_off=ctx.t_off,
            n_rec=p + 1,
            centers=ctx.c_arr,
            sources=ctx.s_arr,
            targets=ctx.t_arr,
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
        out_re, out_im = (
            np.zeros(nt, dtype=np.float64),
            np.zeros(nt, dtype=np.float64),
        )
        aot["ts_helmholtz_3d"](
            ctx.n_balls,
            p,
            float(spec.wavenumber),
            ctx.c_arr,
            ctx.s_arr,
            qr,
            qi,
            n_arr,
            dr,
            di,
            ctx.s_off,
            ctx.n_src_shared,
            ctx.t_arr,
            ctx.t_off,
            ctx.nt_threads,
            out_re,
            out_im,
        )
        return (out_re + 1j * out_im).astype(out_dt, copy=False)

    if nt == 0 or ctx.s_arr.shape[0] == 0:
        return np.zeros(nt, dtype=out_dt)

    q_arr = (
        None
        if ctx.strengths is None
        else np.ascontiguousarray(ctx.strengths, dtype=np.float64).ravel()
    )
    d_arr = (
        None
        if ctx.dipoles is None
        else np.ascontiguousarray(ctx.dipoles, dtype=np.float64).ravel()
    )
    has_dip = n_arr is not None and d_arr is not None
    q_use = (
        np.zeros(ctx.s_arr.shape[0], dtype=ctx.real_dt) if q_arr is None else q_arr
    )
    poly_common: dict[str, Any] = {
        "parallel": par,
        "has_ord1": (p >= 1),
        "n_balls": ctx.n_balls,
        "n_src_shared": ctx.n_src_shared,
        "s_off": ctx.s_off,
        "t_off": ctx.t_off,
        "n_rec": max(0, p - 1),
        "charges": q_use,
        "normals": n_arr if has_dip else None,
        "dipoles": d_arr if has_dip else None,
        "dtype": ctx.real_dt,
    }
    if spec.kind in ("laplace", "anisotropic_diffusion") or is_zero_drift:
        if spec.kind == "anisotropic_diffusion":
            m_mat = spec.whitening_matrix
            c_use, s_use, t_use = (
                ctx.c_arr @ m_mat.T,
                ctx.s_arr @ m_mat.T,
                ctx.t_arr @ m_mat.T,
            )
            poly_common["normals"] = (
                None if not has_dip or n_arr is None else (n_arr @ m_mat.T)
            )
            pref = _INV_4PI / spec.det_a_sqrt
        else:
            c_use, s_use, t_use, pref = ctx.c_arr, ctx.s_arr, ctx.t_arr, _INV_4PI
        return _run_uts_poly_kernel(
            "ts_laplace_3d",
            centers=c_use,
            sources=s_use,
            targets=t_use,
            scalars=(("prefactor", float(pref)),),
            **poly_common,  # type: ignore[arg-type]
        )
    if spec.kind == "biharmonic":
        return _run_uts_poly_kernel(
            "ts_biharmonic_3d",
            centers=ctx.c_arr,
            sources=ctx.s_arr,
            targets=ctx.t_arr,
            **poly_common,
        )  # type: ignore[arg-type]
    if spec.kind == "fractional_laplacian":
        return _run_uts_poly_kernel(
            "ts_fractional_laplacian_3d",
            centers=ctx.c_arr,
            sources=ctx.s_arr,
            targets=ctx.t_arr,
            scalars=(
                ("lam", float(spec.fractional_lambda)),
                ("c_s", float(spec.fractional_prefactor)),
            ),
            **poly_common,  # type: ignore[arg-type]
        )

    assert aot is not None
    out64 = np.zeros(nt, dtype=np.float64)
    common = (
        ctx.c_arr,
        ctx.s_arr,
        q_arr,
        n_arr,
        d_arr,
        ctx.s_off,
        ctx.n_src_shared,
        ctx.t_arr,
        ctx.t_off,
    )
    if spec.kind in ("yukawa", "advection_diffusion"):
        b_vec = (
            None
            if spec.kind == "yukawa"
            else np.ascontiguousarray(spec.drift, dtype=np.float64)
        )
        kap = float(spec.kappa) if b_vec is None else float(np.linalg.norm(b_vec))
        aot["ts_yukawa_3d"](
            ctx.n_balls, p, kap, *common, b_vec, ctx.nt_threads, out64
        )
    elif spec.kind == "modified_biharmonic":
        out_lap = _eval_ts_values(
            replace(
                ctx, spec=UniversalPDESpec("laplace"), real_dt=np.dtype(np.float64)
            )
        )
        out_yuk = np.zeros(nt, dtype=np.float64)
        aot["ts_yukawa_3d"](
            ctx.n_balls, p, float(spec.kappa), *common, None, ctx.nt_threads, out_yuk
        )
        out64[:] = (out_lap - out_yuk) / (spec.kappa * spec.kappa)
    return out64.astype(out_dt, copy=False)


def _eval_sb_values(ctx: _EvalCtx) -> np.ndarray:
    """Internal shared-ball O(p^2) value evaluator (fp64 or fp32)."""
    spec, p = ctx.spec, ctx.p
    nt, out_dt = int(ctx.t_arr.shape[0]), _out_dtype(spec, ctx.real_dt)
    if spec.kind == "windowed_rke_erf":
        tbl = ctx.zonal_table or _auto_build_table_for_data(
            spec, p, ctx.c_arr, ctx.s_arr, ctx.t_arr, ctx.s_off, ctx.t_off
        )
        return AutomaticZonalExtractor.evaluate_scalar_shared_ball(
            tbl,
            ctx.s_arr,
            ctx.strengths,
            ctx.t_arr,
            ctx.c_arr,
            normals=ctx.normals,
            dipoles=ctx.dipoles,
            src_offsets=ctx.s_off,
            tgt_offsets=ctx.t_off,
            n_threads=ctx.nt_threads,
            use_c=ctx.use_c,
        ).astype(out_dt, copy=False)

    aot = _load_uts_aot_helpers() if ctx.use_c else None
    if aot is None:
        return _eval_ts_values(replace(ctx, use_c=False))

    n_arr = (
        None
        if ctx.normals is None
        else np.ascontiguousarray(ctx.normals, dtype=np.float64).reshape(-1, 3)
    )
    if spec.is_vector:
        if ctx.strengths is None:
            raise ValueError(
                f"{spec.kind} requires force strengths of shape (N_s, 3)"
            )
        out_v = np.zeros((nt, 3), dtype=np.float64)
        c1, c2 = spec.c1_c2
        aot["sb_elasticity_3d"](
            ctx.n_balls,
            p,
            float(c1),
            float(c2),
            ctx.c_arr,
            ctx.s_arr,
            np.ascontiguousarray(ctx.strengths, dtype=np.float64).reshape(-1, 3),
            ctx.s_off,
            ctx.n_src_shared,
            ctx.t_arr,
            ctx.t_off,
            ctx.nt_threads,
            out_v,
        )
        return out_v.astype(out_dt, copy=False)

    if spec.is_complex:
        qr, qi = _split_opt_complex(ctx.strengths)
        dr, di = _split_opt_complex(ctx.dipoles)
        out_re, out_im = (
            np.zeros(nt, dtype=np.float64),
            np.zeros(nt, dtype=np.float64),
        )
        aot["sb_helmholtz_3d"](
            ctx.n_balls,
            p,
            float(spec.wavenumber),
            ctx.c_arr,
            ctx.s_arr,
            qr,
            qi,
            n_arr,
            dr,
            di,
            ctx.s_off,
            ctx.n_src_shared,
            ctx.t_arr,
            ctx.t_off,
            ctx.nt_threads,
            out_re,
            out_im,
        )
        return (out_re + 1j * out_im).astype(out_dt, copy=False)

    q_arr = (
        None
        if ctx.strengths is None
        else np.ascontiguousarray(ctx.strengths, dtype=np.float64).ravel()
    )
    d_arr = (
        None
        if ctx.dipoles is None
        else np.ascontiguousarray(ctx.dipoles, dtype=np.float64).ravel()
    )
    out = np.zeros(nt, dtype=np.float64)
    common = (
        ctx.c_arr,
        ctx.s_arr,
        q_arr,
        n_arr,
        d_arr,
        ctx.s_off,
        ctx.n_src_shared,
        ctx.t_arr,
        ctx.t_off,
    )
    if spec.kind == "laplace":
        aot["sb_laplace_3d"](
            ctx.n_balls, p, *common, None, _INV_4PI, ctx.nt_threads, out
        )
    elif spec.kind == "anisotropic_diffusion":
        aot["sb_laplace_3d"](
            ctx.n_balls,
            p,
            *common,
            spec.whitening_matrix,
            _INV_4PI / spec.det_a_sqrt,
            ctx.nt_threads,
            out,
        )
    elif spec.kind == "yukawa":
        aot["sb_yukawa_3d"](
            ctx.n_balls, p, float(spec.kappa), *common, None, ctx.nt_threads, out
        )
    elif spec.kind == "advection_diffusion":
        b_vec = np.ascontiguousarray(spec.drift, dtype=np.float64)
        b_norm = float(np.linalg.norm(b_vec))
        if b_norm <= 1e-15:
            aot["sb_laplace_3d"](
                ctx.n_balls, p, *common, None, _INV_4PI, ctx.nt_threads, out
            )
        else:
            aot["sb_yukawa_3d"](
                ctx.n_balls, p, b_norm, *common, b_vec, ctx.nt_threads, out
            )
    elif spec.kind == "biharmonic":
        aot["sb_biharmonic_3d"](ctx.n_balls, p, *common, ctx.nt_threads, out)
    elif spec.kind == "modified_biharmonic":
        out_lap, out_yuk = (
            np.zeros(nt, dtype=np.float64),
            np.zeros(nt, dtype=np.float64),
        )
        aot["sb_laplace_3d"](
            ctx.n_balls, p, *common, None, _INV_4PI, ctx.nt_threads, out_lap
        )
        aot["sb_yukawa_3d"](
            ctx.n_balls, p, float(spec.kappa), *common, None, ctx.nt_threads, out_yuk
        )
        out[:] = (out_lap - out_yuk) / (spec.kappa * spec.kappa)
    elif spec.kind == "fractional_laplacian":
        gam = _gegenbauer_to_legendre_matrix(p, spec.fractional_lambda)
        aot["sb_fractional_laplacian_3d"](
            ctx.n_balls,
            p,
            spec.fractional_lambda,
            spec.fractional_prefactor,
            gam,
            *common,
            ctx.nt_threads,
            out,
        )
    return out.astype(out_dt, copy=False)


def _eval_expansion_public(
    eval_fn: Any,
    spec: UniversalPDESpec,
    sources: np.ndarray,
    strengths: np.ndarray | None,
    targets: np.ndarray,
    centers: np.ndarray,
    order: int,
    *,
    normals: np.ndarray | None,
    dipoles: np.ndarray | None,
    src_offsets: np.ndarray | None,
    tgt_offsets: np.ndarray | None,
    n_threads: int,
    use_c: bool,
    zonal_table: ScalarZonalTable | None,
    precision: str,
    return_grad: bool,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Shared validation, precision inference, and optional gradient wrapper."""
    p = int(order)
    if p < 0 or p > 60:
        raise ValueError(f"order must lie in [0, 60], got {p}")
    real_dt = _resolve_uts_real_dtype(
        precision, sources, strengths, targets, centers, normals, dipoles
    )
    c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
        _normalize_batched_inputs(
            sources, targets, centers, src_offsets, tgt_offsets
        )
    )
    ctx = _EvalCtx(
        spec,
        p,
        c_arr,
        s_arr,
        strengths,
        t_arr,
        s_off,
        t_off,
        n_balls,
        n_src_shared,
        normals,
        dipoles,
        max(1, int(n_threads)),
        use_c,
        zonal_table,
        real_dt,
    )
    val = eval_fn(ctx)
    if not return_grad:
        return val
    grad = _compute_grad_via_dispatch(
        spec,
        lambda e_d, neg_q: eval_fn(
            replace(ctx, strengths=None, normals=e_d, dipoles=neg_q)
        ),
        lambda t_sh, to_sh: eval_fn(
            replace(ctx, t_arr=t_sh, t_off=to_sh, real_dt=np.dtype(np.float64))
        ),
        s_arr,
        strengths,
        t_arr,
        t_off,
        normals=normals,
        dipoles=dipoles,
        real_dt=real_dt,
    )
    return val, grad


def evaluate_target_specific(
    spec: UniversalPDESpec,
    sources: np.ndarray,
    strengths: np.ndarray | None,
    targets: np.ndarray,
    centers: np.ndarray,
    order: int,
    *,
    normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    src_offsets: np.ndarray | None = None,
    tgt_offsets: np.ndarray | None = None,
    n_threads: int = 1,
    use_c: bool = True,
    zonal_table: ScalarZonalTable | None = None,
    precision: str = "auto",
    return_grad: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate the universal :math:`O(p)` target-specific local expansion."""
    return _eval_expansion_public(
        _eval_ts_values,
        spec,
        sources,
        strengths,
        targets,
        centers,
        order,
        normals=normals,
        dipoles=dipoles,
        src_offsets=src_offsets,
        tgt_offsets=tgt_offsets,
        n_threads=n_threads,
        use_c=use_c,
        zonal_table=zonal_table,
        precision=precision,
        return_grad=return_grad,
    )


def evaluate_shared_ball(
    spec: UniversalPDESpec,
    sources: np.ndarray,
    strengths: np.ndarray | None,
    targets: np.ndarray,
    centers: np.ndarray,
    order: int,
    *,
    normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    src_offsets: np.ndarray | None = None,
    tgt_offsets: np.ndarray | None = None,
    n_threads: int = 1,
    use_c: bool = True,
    zonal_table: ScalarZonalTable | None = None,
    precision: str = "auto",
    return_grad: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate the :math:`O(p^2)` orthonormal sphere local expansion baseline."""
    return _eval_expansion_public(
        _eval_sb_values,
        spec,
        sources,
        strengths,
        targets,
        centers,
        order,
        normals=normals,
        dipoles=dipoles,
        src_offsets=src_offsets,
        tgt_offsets=tgt_offsets,
        n_threads=n_threads,
        use_c=use_c,
        zonal_table=zonal_table,
        precision=precision,
        return_grad=return_grad,
    )


def _eval_direct_values(
    spec: UniversalPDESpec,
    s_arr: np.ndarray,
    strengths: np.ndarray | None,
    t_arr: np.ndarray,
    *,
    normals: np.ndarray | None,
    dipoles: np.ndarray | None,
    s_off: np.ndarray | None,
    t_off: np.ndarray,
    real_dt: np.dtype[Any],
) -> np.ndarray:
    """Internal direct Green's function reference evaluator."""
    nt, n_balls = t_arr.shape[0], len(t_off) - 1
    has_dip = normals is not None and dipoles is not None
    n_arr = (
        None
        if normals is None
        else np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    )
    dt64 = np.complex128 if spec.is_complex else np.float64
    out = np.zeros((nt, 3) if spec.is_vector else nt, dtype=dt64)

    for b in range(n_balls):
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        if t1 <= t0 or s1 <= s0:
            continue
        disp = t_arr[t0:t1, None, :] - s_arr[None, s0:s1, :]
        if spec.is_vector:
            assert strengths is not None
            out[t0:t1] = np.einsum(
                "ijab,jb->ia",
                spec.tensor_kernel_eval(disp),
                np.asarray(strengths, dtype=np.float64).reshape(-1, 3)[s0:s1],
            )
            continue
        q_b = (
            None
            if strengths is None
            else np.asarray(strengths, dtype=dt64).ravel()[s0:s1]
        )
        d_b = (
            None
            if dipoles is None
            else np.asarray(dipoles, dtype=dt64).ravel()[s0:s1]
        )
        n_b = None if n_arr is None else n_arr[s0:s1]
        if spec.kind == "anisotropic_diffusion":
            m_mat = spec.whitening_matrix
            disp_w = np.einsum("ab,ijb->ija", m_mat, disp)
            r, pref = np.linalg.norm(disp_w, axis=-1), _INV_4PI / spec.det_a_sqrt
            nd = (
                np.einsum("jb,ijb->ij", n_b @ m_mat.T, disp_w)
                if (has_dip and n_b is not None)
                else None
            )
            g_sl, g_dl = pref / r, None if nd is None else (pref * nd / (r**3))
        else:
            r = np.linalg.norm(disp, axis=-1)
            nd = (
                np.einsum("jb,ijb->ij", n_b, disp)
                if (has_dip and n_b is not None)
                else None
            )
            if spec.kind == "laplace":
                g_sl, g_dl = (
                    _INV_4PI / r,
                    None if nd is None else (_INV_4PI * nd / (r**3)),
                )
            elif spec.kind == "yukawa":
                kap = float(spec.kappa)
                ek = _INV_4PI * np.exp(-kap * r)
                g_sl, g_dl = (
                    ek / r,
                    None if nd is None else (ek * (1.0 + kap * r) * nd / (r**3)),
                )
            elif spec.kind == "helmholtz":
                kw = float(spec.wavenumber)
                ek = _INV_4PI * np.exp(1j * kw * r)
                g_sl, g_dl = (
                    ek / r,
                    None if nd is None else (ek * (1.0 - 1j * kw * r) * nd / (r**3)),
                )
            elif spec.kind == "biharmonic":
                g_sl, g_dl = (
                    -_INV_8PI * r,
                    None if nd is None else (_INV_8PI * nd / r),
                )
            elif spec.kind == "modified_biharmonic":
                kap = float(spec.kappa)
                inv_k2, em1 = 1.0 / (kap * kap), np.expm1(-kap * r)
                g_sl = -_INV_4PI * inv_k2 * em1 / r
                g_dl = (
                    None
                    if nd is None
                    else (
                        _INV_4PI
                        * inv_k2
                        * (-em1 - kap * r * np.exp(-kap * r))
                        * nd
                        / (r**3)
                    )
                )
            elif spec.kind == "advection_diffusion":
                b_vec = np.asarray(spec.drift, dtype=np.float64)
                bnorm = float(np.linalg.norm(b_vec))
                g_sl = (
                    _INV_4PI
                    * np.exp(np.einsum("a,ija->ij", b_vec, disp) - bnorm * r)
                    / r
                )
                g_dl = (
                    None
                    if (nd is None or n_b is None)
                    else g_sl
                    * ((1.0 + bnorm * r) * nd / (r * r) - (n_b @ b_vec)[None, :])
                )
            elif spec.kind == "fractional_laplacian":
                lam, c_s = spec.fractional_lambda, spec.fractional_prefactor
                g_sl = c_s * np.power(r, -2.0 * lam)
                g_dl = (
                    None
                    if nd is None
                    else (2.0 * lam * c_s * np.power(r, -2.0 * lam - 2.0) * nd)
                )
            else:
                sig = float(spec.sigma)
                u = r / sig
                g_sl = spec.radial_kernel_scalar(r)
                dg_dr = (
                    _INV_4PI
                    * (
                        (2.0 / (math.sqrt(math.pi) * sig)) * np.exp(-(u * u)) * r
                        - special.erf(u)
                    )
                    / (r * r)
                )
                g_dl = None if nd is None else (-dg_dr * nd / r)
        res = np.zeros(t1 - t0, dtype=dt64)
        if q_b is not None:
            res += g_sl @ q_b
        if g_dl is not None and d_b is not None:
            res += g_dl @ d_b
        out[t0:t1] = res
    return out.astype(_out_dtype(spec, real_dt), copy=False)


def evaluate_direct(
    spec: UniversalPDESpec,
    sources: np.ndarray,
    strengths: np.ndarray | None,
    targets: np.ndarray,
    *,
    normals: np.ndarray | None = None,
    dipoles: np.ndarray | None = None,
    src_offsets: np.ndarray | None = None,
    tgt_offsets: np.ndarray | None = None,
    precision: str = "auto",
    return_grad: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """Evaluate exact direct :math:`O(N_s N_t)` Green's function reference."""
    real_dt = _resolve_uts_real_dtype(
        precision, sources, strengths, targets, normals, dipoles
    )
    s_arr = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    t_arr = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    t_off = (
        np.array([0, t_arr.shape[0]], dtype=np.int32)
        if tgt_offsets is None
        else np.asarray(tgt_offsets, dtype=np.int32)
    )
    s_off = None if src_offsets is None else np.asarray(src_offsets, dtype=np.int32)
    val = _eval_direct_values(
        spec,
        s_arr,
        strengths,
        t_arr,
        normals=normals,
        dipoles=dipoles,
        s_off=s_off,
        t_off=t_off,
        real_dt=real_dt,
    )
    if not return_grad:
        return val
    grad = _compute_grad_via_dispatch(
        spec,
        lambda e_d, neg_q: _eval_direct_values(
            spec,
            s_arr,
            None,
            t_arr,
            normals=e_d,
            dipoles=neg_q,
            s_off=s_off,
            t_off=t_off,
            real_dt=real_dt,
        ),
        lambda t_sh, to_sh: _eval_direct_values(
            spec,
            s_arr,
            strengths,
            t_sh,
            normals=normals,
            dipoles=dipoles,
            s_off=s_off,
            t_off=to_sh,
            real_dt=np.dtype(np.float64),
        ),
        s_arr,
        strengths,
        t_arr,
        t_off,
        normals=normals,
        dipoles=dipoles,
        real_dt=real_dt,
    )
    return val, grad
