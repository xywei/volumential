# SPDX-License-Identifier: MIT
"""Public O(p) target-specific, O(p^2) shared-ball, and direct evaluators."""

from __future__ import annotations

import math

import numpy as np
from scipy import special

from volumential._runtime.native_c_backend import native_c_available
from volumential.fmm._universal_ts_kernels import (
    load_universal_ts_aot_helpers as _load_uts_aot_helpers,
)
from volumential.fmm.universal_target_specific._backend import (
    _gegenbauer_to_legendre_matrix,
    _normalize_batched_inputs,
    _run_uts_poly_kernel,
    _set_uts_omp_threads,
)
from volumential.fmm.universal_target_specific._fallback import (
    _numpy_ts_fallback,
)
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


# ---------------------------------------------------------------------------
# 6. Public Evaluators: O(p) Target-Specific, O(p^2) Shared-Ball, and Direct
# ---------------------------------------------------------------------------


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
) -> np.ndarray:
    """Evaluate the universal :math:`O(p)` target-specific local expansion.

    Parameters
    ----------
    spec:
        :class:`UniversalPDESpec` selecting one of the 9 PDE families.
    sources:
        Source coordinates of shape ``(N_s, 3)``.
    strengths:
        Monopole source charges of shape ``(N_s,)`` (complex allowed for
        Helmholtz) or force vectors ``(N_s, 3)`` for Stokes / Navier elasticity.
        May be ``None`` for pure double-layer scalar evaluation.
    targets:
        Target coordinates of shape ``(M, 3)``, ``(B, M, 3)``, or CSR flat
        ``(N_t, 3)`` paired with ``tgt_offsets``.
    centers:
        Ball center ``(3,)`` or centers ``(B, 3)``.
    order:
        Expansion order :math:`p \\ge 0`.
    normals:
        Optional source unit normals ``(N_s, 3)`` for normal-dipole evaluation.
    dipoles:
        Optional scalar dipole densities ``(N_s,)``.
    src_offsets:
        Optional CSR source offsets ``(B + 1,)`` (``None`` shares all sources).
    tgt_offsets:
        Optional CSR target offsets ``(B + 1,)``.
    n_threads:
        OpenMP thread count (default ``1``).
    use_c:
        Use compiled C99+OpenMP backend when available (default ``True``).
    zonal_table:
        Optional precomputed :class:`ScalarZonalTable` for ``windowed_rke_erf``.

    Returns
    -------
    np.ndarray
        Evaluated potential of shape ``(N_t,)`` (scalar) or ``(N_t, 3)`` (vector).
    """
    p = int(order)
    if p < 0 or p > 60:
        raise ValueError(f"order must lie in [0, 60], got {p}")
    c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
        _normalize_batched_inputs(
            sources, targets, centers, src_offsets, tgt_offsets
        )
    )
    nt = int(t_arr.shape[0])
    nt_threads = max(1, int(n_threads))

    if spec.kind == "windowed_rke_erf":
        tbl = (
            zonal_table
            if zonal_table is not None
            else _auto_build_table_for_data(
                spec, p, c_arr, s_arr, t_arr, s_off, t_off
            )
        )
        return AutomaticZonalExtractor.evaluate_scalar(
            tbl,
            s_arr,
            strengths,
            t_arr,
            c_arr,
            normals=normals,
            dipoles=dipoles,
            src_offsets=s_off,
            tgt_offsets=t_off,
            n_threads=nt_threads,
            use_c=use_c,
        )

    use_loopty = bool(use_c and native_c_available())
    aot = _load_uts_aot_helpers() if use_c else None
    is_poly_kind = spec.kind in (
        "laplace",
        "anisotropic_diffusion",
        "biharmonic",
        "stokes",
        "navier_elasticity",
        "fractional_laplacian",
    ) or (
        spec.kind == "advection_diffusion"
        and float(np.linalg.norm(np.asarray(spec.drift, dtype=np.float64))) <= 1e-15
    )

    if (is_poly_kind and not use_loopty) or (not is_poly_kind and aot is None):
        q_fb = (
            None
            if strengths is None
            else np.asarray(
                strengths, dtype=np.complex128 if spec.is_complex else np.float64
            )
        )
        n_fb = (
            None
            if normals is None
            else np.asarray(normals, dtype=np.float64).reshape(-1, 3)
        )
        d_fb = (
            None
            if dipoles is None
            else np.asarray(
                dipoles, dtype=np.complex128 if spec.is_complex else np.float64
            ).ravel()
        )
        return _numpy_ts_fallback(
            spec, p, c_arr, s_arr, q_fb, n_fb, d_fb, s_off, t_arr, t_off, zonal_table
        )

    n_arr = (
        None
        if normals is None
        else np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
    )
    par = nt_threads > 1 and n_balls >= 2
    if par and is_poly_kind:
        _set_uts_omp_threads(nt_threads)

    if spec.is_vector:
        if strengths is None:
            raise ValueError(
                f"{spec.kind} requires force strengths of shape (N_s, 3)"
            )
        f_arr = np.ascontiguousarray(strengths, dtype=np.float64).reshape(-1, 3)
        if nt == 0 or s_arr.shape[0] == 0:
            return np.zeros((nt, 3), dtype=np.float64)
        c1, c2 = spec.c1_c2
        return _run_uts_poly_kernel(
            "ts_elasticity_3d",
            parallel=par,
            has_ord1=(p >= 1),
            n_balls=n_balls,
            n_src_shared=n_src_shared,
            s_off=s_off,
            t_off=t_off,
            n_rec=p + 1,
            centers=c_arr,
            sources=s_arr,
            targets=t_arr,
            forces=f_arr,
            scalars=(("c1", float(c1)), ("c2", float(c2)), ("ord_f", float(p))),
        )

    if spec.is_complex:
        assert aot is not None
        qr = (
            None
            if strengths is None
            else np.ascontiguousarray(np.real(strengths), dtype=np.float64).ravel()
        )
        qi = (
            None
            if strengths is None
            else np.ascontiguousarray(np.imag(strengths), dtype=np.float64).ravel()
        )
        dr = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.real(dipoles), dtype=np.float64).ravel()
        )
        di = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.imag(dipoles), dtype=np.float64).ravel()
        )
        out_re = np.zeros(nt, dtype=np.float64)
        out_im = np.zeros(nt, dtype=np.float64)
        aot["ts_helmholtz_3d"](
            n_balls,
            p,
            float(spec.wavenumber),
            c_arr,
            s_arr,
            qr,
            qi,
            n_arr,
            dr,
            di,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out_re,
            out_im,
        )
        return out_re + 1j * out_im

    q_arr = (
        None
        if strengths is None
        else np.ascontiguousarray(strengths, dtype=np.float64).ravel()
    )
    d_arr = (
        None
        if dipoles is None
        else np.ascontiguousarray(dipoles, dtype=np.float64).ravel()
    )
    out = np.zeros(nt, dtype=np.float64)
    if nt == 0 or s_arr.shape[0] == 0:
        return out

    has_dip = n_arr is not None and d_arr is not None

    if spec.kind in ("laplace", "anisotropic_diffusion") or (
        spec.kind == "advection_diffusion"
        and float(np.linalg.norm(np.asarray(spec.drift, dtype=np.float64))) <= 1e-15
    ):
        if spec.kind == "anisotropic_diffusion":
            m_mat = spec.whitening_matrix
            c_use = np.ascontiguousarray(c_arr @ m_mat.T, dtype=np.float64)
            s_use = np.ascontiguousarray(s_arr @ m_mat.T, dtype=np.float64)
            t_use = np.ascontiguousarray(t_arr @ m_mat.T, dtype=np.float64)
            n_use = (
                None
                if n_arr is None
                else np.ascontiguousarray(n_arr @ m_mat.T, dtype=np.float64)
            )
            pref = _INV_4PI / spec.det_a_sqrt
        else:
            c_use, s_use, t_use, n_use = c_arr, s_arr, t_arr, n_arr
            pref = _INV_4PI
        q_use = (
            np.zeros(s_arr.shape[0], dtype=np.float64) if q_arr is None else q_arr
        )
        return _run_uts_poly_kernel(
            "ts_laplace_3d_full" if has_dip else "ts_laplace_3d_mono",
            parallel=par,
            has_ord1=(p >= 1),
            n_balls=n_balls,
            n_src_shared=n_src_shared,
            s_off=s_off,
            t_off=t_off,
            n_rec=max(0, p - 1),
            centers=c_use,
            sources=s_use,
            targets=t_use,
            charges=q_use,
            normals=n_use if has_dip else None,
            dipoles=d_arr if has_dip else None,
            scalars=(("prefactor", float(pref)),),
        )
    elif spec.kind == "yukawa":
        assert aot is not None
        aot["ts_yukawa_3d"](
            n_balls,
            p,
            float(spec.kappa),
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            None,
            nt_threads,
            out,
        )
    elif spec.kind == "advection_diffusion":
        assert aot is not None
        b_vec = np.ascontiguousarray(spec.drift, dtype=np.float64)
        b_norm = float(np.linalg.norm(b_vec))
        aot["ts_yukawa_3d"](
            n_balls,
            p,
            b_norm,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            b_vec,
            nt_threads,
            out,
        )
    elif spec.kind == "biharmonic":
        q_use = (
            np.zeros(s_arr.shape[0], dtype=np.float64) if q_arr is None else q_arr
        )
        return _run_uts_poly_kernel(
            "ts_biharmonic_3d_full" if has_dip else "ts_biharmonic_3d_mono",
            parallel=par,
            has_ord1=(p >= 1),
            n_balls=n_balls,
            n_src_shared=n_src_shared,
            s_off=s_off,
            t_off=t_off,
            n_rec=max(0, p - 1),
            centers=c_arr,
            sources=s_arr,
            targets=t_arr,
            charges=q_use,
            normals=n_arr if has_dip else None,
            dipoles=d_arr if has_dip else None,
        )
    elif spec.kind == "modified_biharmonic":
        assert aot is not None
        aot["ts_modified_biharmonic_3d"](
            n_balls,
            p,
            float(spec.kappa),
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out,
        )
    elif spec.kind == "fractional_laplacian":
        q_use = (
            np.zeros(s_arr.shape[0], dtype=np.float64) if q_arr is None else q_arr
        )
        return _run_uts_poly_kernel(
            "ts_fractional_laplacian_3d_full"
            if has_dip
            else "ts_fractional_laplacian_3d_mono",
            parallel=par,
            has_ord1=(p >= 1),
            n_balls=n_balls,
            n_src_shared=n_src_shared,
            s_off=s_off,
            t_off=t_off,
            n_rec=max(0, p - 1),
            centers=c_arr,
            sources=s_arr,
            targets=t_arr,
            charges=q_use,
            normals=n_arr if has_dip else None,
            dipoles=d_arr if has_dip else None,
            scalars=(
                ("lam", float(spec.fractional_lambda)),
                ("c_s", float(spec.fractional_prefactor)),
            ),
        )
    return out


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
) -> np.ndarray:
    """Evaluate the full :math:`O(p^2)` orthonormal sphere local expansion baseline.

    Algebraically identical (to floating-point roundoff, :math:`\\le 10^{-12}`)
    to :func:`evaluate_target_specific` across all 9 PDE families while forming
    explicit :math:`O((p+1)^2)` ball-centered spherical-harmonic local moments
    (P2L in :math:`O(N_s p^2)` followed by L2P in :math:`O(M p^2)`).
    """
    p = int(order)
    if p < 0 or p > 60:
        raise ValueError(f"order must lie in [0, 60], got {p}")
    c_arr, s_arr, t_arr, s_off, t_off, n_balls, n_src_shared = (
        _normalize_batched_inputs(
            sources, targets, centers, src_offsets, tgt_offsets
        )
    )
    nt = int(t_arr.shape[0])
    nt_threads = max(1, int(n_threads))

    if spec.kind == "windowed_rke_erf":
        tbl = (
            zonal_table
            if zonal_table is not None
            else _auto_build_table_for_data(
                spec, p, c_arr, s_arr, t_arr, s_off, t_off
            )
        )
        return AutomaticZonalExtractor.evaluate_scalar_shared_ball(
            tbl,
            s_arr,
            strengths,
            t_arr,
            c_arr,
            normals=normals,
            dipoles=dipoles,
            src_offsets=s_off,
            tgt_offsets=t_off,
            n_threads=nt_threads,
            use_c=use_c,
        )

    aot = _load_uts_aot_helpers() if use_c else None
    if aot is None:
        return evaluate_target_specific(
            spec,
            sources,
            strengths,
            targets,
            centers,
            p,
            normals=normals,
            dipoles=dipoles,
            src_offsets=src_offsets,
            tgt_offsets=tgt_offsets,
            n_threads=nt_threads,
            use_c=False,
            zonal_table=zonal_table,
        )

    n_arr = (
        None
        if normals is None
        else np.ascontiguousarray(normals, dtype=np.float64).reshape(-1, 3)
    )

    if spec.is_vector:
        if strengths is None:
            raise ValueError(
                f"{spec.kind} requires force strengths of shape (N_s, 3)"
            )
        f_arr = np.ascontiguousarray(strengths, dtype=np.float64).reshape(-1, 3)
        out = np.zeros((nt, 3), dtype=np.float64)
        c1, c2 = spec.c1_c2
        aot["sb_elasticity_3d"](
            n_balls,
            p,
            float(c1),
            float(c2),
            c_arr,
            s_arr,
            f_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out,
        )
        return out

    if spec.is_complex:
        qr = (
            None
            if strengths is None
            else np.ascontiguousarray(np.real(strengths), dtype=np.float64).ravel()
        )
        qi = (
            None
            if strengths is None
            else np.ascontiguousarray(np.imag(strengths), dtype=np.float64).ravel()
        )
        dr = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.real(dipoles), dtype=np.float64).ravel()
        )
        di = (
            None
            if dipoles is None
            else np.ascontiguousarray(np.imag(dipoles), dtype=np.float64).ravel()
        )
        out_re = np.zeros(nt, dtype=np.float64)
        out_im = np.zeros(nt, dtype=np.float64)
        aot["sb_helmholtz_3d"](
            n_balls,
            p,
            float(spec.wavenumber),
            c_arr,
            s_arr,
            qr,
            qi,
            n_arr,
            dr,
            di,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out_re,
            out_im,
        )
        return out_re + 1j * out_im

    q_arr = (
        None
        if strengths is None
        else np.ascontiguousarray(strengths, dtype=np.float64).ravel()
    )
    d_arr = (
        None
        if dipoles is None
        else np.ascontiguousarray(dipoles, dtype=np.float64).ravel()
    )
    out = np.zeros(nt, dtype=np.float64)

    if spec.kind == "laplace":
        aot["sb_laplace_3d"](
            n_balls,
            p,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            None,
            _INV_4PI,
            nt_threads,
            out,
        )
    elif spec.kind == "anisotropic_diffusion":
        m_mat = spec.whitening_matrix
        aot["sb_laplace_3d"](
            n_balls,
            p,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            m_mat,
            _INV_4PI / spec.det_a_sqrt,
            nt_threads,
            out,
        )
    elif spec.kind == "yukawa":
        aot["sb_yukawa_3d"](
            n_balls,
            p,
            float(spec.kappa),
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            None,
            nt_threads,
            out,
        )
    elif spec.kind == "advection_diffusion":
        b_vec = np.ascontiguousarray(spec.drift, dtype=np.float64)
        b_norm = float(np.linalg.norm(b_vec))
        if b_norm <= 1e-15:
            aot["sb_laplace_3d"](
                n_balls,
                p,
                c_arr,
                s_arr,
                q_arr,
                n_arr,
                d_arr,
                s_off,
                n_src_shared,
                t_arr,
                t_off,
                None,
                _INV_4PI,
                nt_threads,
                out,
            )
        else:
            aot["sb_yukawa_3d"](
                n_balls,
                p,
                b_norm,
                c_arr,
                s_arr,
                q_arr,
                n_arr,
                d_arr,
                s_off,
                n_src_shared,
                t_arr,
                t_off,
                b_vec,
                nt_threads,
                out,
            )
    elif spec.kind == "biharmonic":
        aot["sb_biharmonic_3d"](
            n_balls,
            p,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out,
        )
    elif spec.kind == "modified_biharmonic":
        out_lap = np.zeros(nt, dtype=np.float64)
        out_yuk = np.zeros(nt, dtype=np.float64)
        aot["sb_laplace_3d"](
            n_balls,
            p,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            None,
            _INV_4PI,
            nt_threads,
            out_lap,
        )
        aot["sb_yukawa_3d"](
            n_balls,
            p,
            float(spec.kappa),
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            None,
            nt_threads,
            out_yuk,
        )
        out[:] = (out_lap - out_yuk) / (spec.kappa * spec.kappa)
    elif spec.kind == "fractional_laplacian":
        gam = _gegenbauer_to_legendre_matrix(p, spec.fractional_lambda)
        aot["sb_fractional_laplacian_3d"](
            n_balls,
            p,
            spec.fractional_lambda,
            spec.fractional_prefactor,
            gam,
            c_arr,
            s_arr,
            q_arr,
            n_arr,
            d_arr,
            s_off,
            n_src_shared,
            t_arr,
            t_off,
            nt_threads,
            out,
        )
    return out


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
) -> np.ndarray:
    """Evaluate exact direct :math:`O(N_s N_t)` Green's function reference."""
    s_arr = np.asarray(sources, dtype=np.float64).reshape(-1, 3)
    t_arr = np.asarray(targets, dtype=np.float64).reshape(-1, 3)
    nt = t_arr.shape[0]
    n_balls = 1 if tgt_offsets is None else (len(tgt_offsets) - 1)
    t_off = (
        np.array([0, nt], dtype=np.int32)
        if tgt_offsets is None
        else np.asarray(tgt_offsets, dtype=np.int32)
    )
    s_off = None if src_offsets is None else np.asarray(src_offsets, dtype=np.int32)
    has_dip = normals is not None and dipoles is not None
    n_arr = (
        None
        if normals is None
        else np.asarray(normals, dtype=np.float64).reshape(-1, 3)
    )

    out_dtype = np.complex128 if spec.is_complex else np.float64
    out_shape = (nt, 3) if spec.is_vector else (nt,)
    out = np.zeros(out_shape, dtype=out_dtype)

    for b in range(n_balls):
        s0 = 0 if s_off is None else int(s_off[b])
        s1 = s_arr.shape[0] if s_off is None else int(s_off[b + 1])
        t0, t1 = int(t_off[b]), int(t_off[b + 1])
        if t1 <= t0 or s1 <= s0:
            continue
        disp = t_arr[t0:t1, None, :] - s_arr[None, s0:s1, :]  # (Mt, Ns, 3)
        if spec.is_vector:
            assert strengths is not None
            fs = np.asarray(strengths, dtype=np.float64).reshape(-1, 3)[s0:s1]
            k_mat = spec.tensor_kernel_eval(disp)  # (Mt, Ns, 3, 3)
            out[t0:t1] = np.einsum("ijab,jb->ia", k_mat, fs)
            continue

        q_b = (
            None
            if strengths is None
            else np.asarray(strengths, dtype=out_dtype).ravel()[s0:s1]
        )
        d_b = (
            None
            if dipoles is None
            else np.asarray(dipoles, dtype=out_dtype).ravel()[s0:s1]
        )
        n_b = None if n_arr is None else n_arr[s0:s1]

        if spec.kind == "anisotropic_diffusion":
            m_mat = spec.whitening_matrix
            disp_w = np.einsum("ab,ijb->ija", m_mat, disp)
            r = np.linalg.norm(disp_w, axis=-1)
            pref = _INV_4PI / spec.det_a_sqrt
            res = np.zeros(t1 - t0, dtype=np.float64)
            if q_b is not None:
                res += (pref / r) @ q_b
            if has_dip and n_b is not None and d_b is not None:
                nw = n_b @ m_mat.T
                nd = np.einsum("jb,ijb->ij", nw, disp_w)
                res += (pref * nd / (r**3)) @ d_b
            out[t0:t1] = res
            continue

        r = np.linalg.norm(disp, axis=-1)
        nd = (
            np.einsum("jb,ijb->ij", n_b, disp)
            if (has_dip and n_b is not None)
            else None
        )
        res = np.zeros(t1 - t0, dtype=out_dtype)

        if spec.kind == "laplace":
            if q_b is not None:
                res += (_INV_4PI / r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_4PI * nd / (r**3)) @ d_b
        elif spec.kind == "yukawa":
            kap = float(spec.kappa)
            ek = np.exp(-kap * r)
            if q_b is not None:
                res += (_INV_4PI * ek / r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_4PI * ek * (1.0 + kap * r) * nd / (r**3)) @ d_b
        elif spec.kind == "helmholtz":
            kw = float(spec.wavenumber)
            ek = np.exp(1j * kw * r)
            if q_b is not None:
                res += (_INV_4PI * ek / r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_4PI * ek * (1.0 - 1j * kw * r) * nd / (r**3)) @ d_b
        elif spec.kind == "biharmonic":
            if q_b is not None:
                res += (-_INV_8PI * r) @ q_b
            if nd is not None and d_b is not None:
                res += (_INV_8PI * nd / r) @ d_b
        elif spec.kind == "modified_biharmonic":
            kap = float(spec.kappa)
            inv_k2 = 1.0 / (kap * kap)
            if q_b is not None:
                res += (-_INV_4PI * inv_k2 * np.expm1(-kap * r) / r) @ q_b
            if nd is not None and d_b is not None:
                ek = np.exp(-kap * r)
                k_dip = (
                    _INV_4PI * inv_k2 * (1.0 - ek * (1.0 + kap * r)) * nd / (r**3)
                )
                res += k_dip @ d_b
        elif spec.kind == "advection_diffusion":
            b_vec = np.asarray(spec.drift, dtype=np.float64)
            bnorm = float(np.linalg.norm(b_vec))
            bdotd = np.einsum("a,ija->ij", b_vec, disp)
            g_val = _INV_4PI * np.exp(bdotd - bnorm * r) / r
            if q_b is not None:
                res += g_val @ q_b
            if nd is not None and n_b is not None and d_b is not None:
                bn = n_b @ b_vec
                # n_y . grad_y (exp(b.(x-y) - |b|r)/(4pi r))
                k_dip = g_val * ((1.0 + bnorm * r) * nd / (r * r) - bn[None, :])
                res += k_dip @ d_b
        elif spec.kind == "fractional_laplacian":
            lam = spec.fractional_lambda
            c_s = spec.fractional_prefactor
            if q_b is not None:
                res += (c_s * np.power(r, -2.0 * lam)) @ q_b
            if nd is not None and d_b is not None:
                res += (2.0 * lam * c_s * np.power(r, -2.0 * lam - 2.0) * nd) @ d_b
        elif spec.kind == "windowed_rke_erf":
            sig = float(spec.sigma)
            if q_b is not None:
                res += spec.radial_kernel_scalar(r) @ q_b
            if nd is not None and d_b is not None:
                # d/dy_a (erf(r/sig)/(4pi r)) = -(x_a - y_a)/r * dG/dr
                u = r / sig
                gauss = (2.0 / (math.sqrt(math.pi) * sig)) * np.exp(-(u * u))
                dg_dr = _INV_4PI * (gauss * r - special.erf(u)) / (r * r)
                res += (-dg_dr * nd / r) @ d_b
        out[t0:t1] = res

    return out

