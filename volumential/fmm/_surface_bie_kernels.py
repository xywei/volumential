# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels for compiled 3D surface BIE operators.

Replaces the raw inline C99 + ``ctypes.CDLL`` loops in
:mod:`volumential.fmm.fast_surface_bie` with symbolic, precision-generic
(``float32``/``float64`` and ``complex64``/``complex128`` via
``split_complex()``), multi-target (``c``/``opencl``/``wasm``) Loopty
``@kernel`` definitions and checked :class:`~loopty.Schedule` builders:

1. :func:`dense_csr_apply_kernel`: target-grouped dense ``(n_b, n_b)`` CSR
   block matrix-vector product.
2. :func:`mode_v_proj_kernel`: batched low-rank mode projection
   ``z[m] = V[m, :] . x[src[m], :]`` shared by UV and Row-ID blocks.
3. :func:`uv_modes_csr_accum_kernel`: unit-stride rank-1 ``U^T`` CSR
   accumulation ``y[i, :] += U_T[m, :] * z[m]``.
4. :func:`row_id_skel_csr_add_kernel` and :func:`row_id_rest_csr_add_kernel`:
   Row-ID skeleton and interpolative CSR accumulation.
5. :func:`far_direct_apply_real_kernel` and
   :func:`far_direct_apply_helmholtz_kernel`: panel-excluding direct Laplace,
   Yukawa, and Helmholtz far-field layer-potential evaluators.
6. :func:`coarse_far_matrix_real_kernel` and
   :func:`coarse_far_matrix_helmholtz_kernel`: panel-excluding coarse-grid
   Galerkin far-field matrix builders.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Ragged,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
)
from loopty.math import cos, exp, sin, sqrt, where

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


(
    _n_panels,
    _n_b,
    _n_c,
    _n_dblks,
    _n_modes,
) = dims("n_panels n_b n_c n_dblks n_modes")

_r_dense = Ragged("sbie_dense")
_r_uv = Ragged("sbie_uv")
_r_id_skel = Ragged("sbie_id_skel")
_r_id_rest = Ragged("sbie_id_rest")
_r_far = Ragged("sbie_far")

_T_sbie = DType("T_sbie")
_T_r = DType("T_r")

_INV_4PI: float = 1.0 / (4.0 * math.pi)


# ---------------------------------------------------------------------------
# 1. Near-Field Dense & Low-Rank (UV + Row-ID) CSR Loopty @kernels
# ---------------------------------------------------------------------------


@kernel
def dense_csr_apply_kernel(
    blk_src: Arr[Fin[_n_panels], _r_dense, Fin[_n_panels]],  # pyright: ignore
    blk_id: Arr[Fin[_n_panels], _r_dense, Fin[_n_dblks]],  # pyright: ignore
    blocks_t: Arr[Fin[_n_dblks], Fin[_n_b], Fin[_n_b], _T_sbie],  # pyright: ignore
    x: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
    y: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
):
    """Apply target-grouped transposed dense ``(n_b, n_b)`` CSR blocks to ``x``."""
    for i in y.dom:
        for a in y.dom[0]:
            y[i, a] = 0.0
        for k in blk_src.dom[i]:
            j = let(blk_src[i, k])
            b = let(blk_id[i, k])
            for c in x.dom[0]:
                xc = let(x[j, c])
                for a in y.dom[0]:
                    y[i, a] += blocks_t[b, c, a] * xc


@kernel
def mode_v_proj_kernel(
    mode_src: Arr[Fin[_n_modes], Fin[_n_panels]],  # pyright: ignore
    v_modes: Arr[Fin[_n_modes], Fin[_n_b], _T_sbie],  # pyright: ignore
    x: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
    z: Arr[Fin[_n_modes], _T_sbie],  # pyright: ignore
):
    """Project source panels onto low-rank modes ``z[m] = V[m, :] . x[src[m]]``."""
    for m in z.dom:
        j = let(mode_src[m])
        z[m] = reduce_sum(v_modes[m, c] * x[j, c] for c in x.dom[0])


@kernel
def uv_modes_csr_accum_kernel(
    mode_id: Arr[Fin[_n_panels], _r_uv, Fin[_n_modes]],  # pyright: ignore
    u_t_modes: Arr[Fin[_n_modes], Fin[_n_b], _T_sbie],  # pyright: ignore
    z: Arr[Fin[_n_modes], _T_sbie],  # pyright: ignore
    y: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
):
    """Accumulate unit-stride transposed ``U^T`` mode products into ``y``."""
    for i in y.dom:
        for e in mode_id.dom[i]:
            m = let(mode_id[i, e])
            zm = let(z[m])
            for a in y.dom[0]:
                y[i, a] += u_t_modes[m, a] * zm


@kernel
def row_id_skel_csr_add_kernel(
    skel_row: Arr[Fin[_n_panels], _r_id_skel, Fin[_n_b]],  # pyright: ignore
    skel_mid: Arr[Fin[_n_panels], _r_id_skel, Fin[_n_modes]],  # pyright: ignore
    z: Arr[Fin[_n_modes], _T_sbie],  # pyright: ignore
    y: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
):
    """Accumulate Row-ID skeleton entries ``y[i, skel] += z[m]``."""
    for i in y.dom:
        for e in skel_row.dom[i]:
            r_idx = let(skel_row[i, e])
            m = let(skel_mid[i, e])
            y[i, r_idx] += z[m]


@kernel
def row_id_rest_csr_add_kernel(
    rest_row: Arr[Fin[_n_panels], _r_id_rest, Fin[_n_b]],  # pyright: ignore
    rest_mid: Arr[Fin[_n_panels], _r_id_rest, Fin[_n_modes]],  # pyright: ignore
    t_val: Arr[Fin[_n_panels], _r_id_rest, _T_sbie],  # pyright: ignore
    z: Arr[Fin[_n_modes], _T_sbie],  # pyright: ignore
    y: Arr[Fin[_n_panels], Fin[_n_b], _T_sbie],  # pyright: ignore
):
    """Accumulate Row-ID interpolative entries ``y[i, rest] += T * z[m]``."""
    for i in y.dom:
        for e in rest_row.dom[i]:
            r_idx = let(rest_row[i, e])
            m = let(rest_mid[i, e])
            y[i, r_idx] += t_val[i, e] * z[m]


# ---------------------------------------------------------------------------
# 2. Panel-Excluding Direct Far-Field Apply & Coarse-Matrix @kernels
# ---------------------------------------------------------------------------


@kernel
def far_direct_apply_real_kernel(
    far_src: Arr[Fin[_n_panels], _r_far, Fin[_n_panels]],  # pyright: ignore
    px: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    py: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    pz: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    nx: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    ny: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    nz: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    sw: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    param: _T_r,  # pyright: ignore
    beta_dl: _T_r,  # pyright: ignore
    gamma_sl: _T_r,  # pyright: ignore
    out: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Evaluate real panel-excluding Laplace/Yukawa far-field potentials."""
    for i in out.dom:
        for a in out.dom[0]:
            tx = let(px[i, a])
            ty = let(py[i, a])
            tz = let(pz[i, a])
            out[i, a] = 0.0
            for k in far_src.dom[i]:
                j = let(far_src[i, k])
                for c in px.dom[0]:
                    dx = let(tx - px[j, c])
                    dy = let(ty - py[j, c])
                    dz = let(tz - pz[j, c])
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    valid = let(r2 > 1e-28)
                    safe_r2 = let(where(valid, r2, 1.0))
                    inv_r = let(1.0 / sqrt(safe_r2))
                    inv_r2 = let(1.0 / safe_r2)
                    ndot = let(dx * nx[j, c] + dy * ny[j, c] + dz * nz[j, c])
                    if is_yukawa:
                        r = let(safe_r2 * inv_r)
                        kr = let(param * r)
                        em = let(exp(-kr) * _INV_4PI * inv_r)
                        kval = let(
                            gamma_sl * em + beta_dl * em * (1.0 + kr) * ndot * inv_r2
                        )
                    else:
                        kval = let(
                            gamma_sl * _INV_4PI * inv_r
                            + beta_dl * _INV_4PI * ndot * inv_r * inv_r2
                        )
                    out[i, a] += where(valid, kval * sw[j, c], 0.0)


@kernel
def far_direct_apply_helmholtz_kernel(
    far_src: Arr[Fin[_n_panels], _r_far, Fin[_n_panels]],  # pyright: ignore
    px: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    py: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    pz: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    nx: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    ny: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    nz: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    sw_re: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    sw_im: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    param: _T_r,  # pyright: ignore
    beta_re: _T_r,  # pyright: ignore
    beta_im: _T_r,  # pyright: ignore
    gamma_re: _T_r,  # pyright: ignore
    gamma_im: _T_r,  # pyright: ignore
    out_re: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    out_im: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
):
    """Evaluate complex panel-excluding Helmholtz far-field potentials."""
    for i in out_re.dom:
        for a in out_re.dom[0]:
            tx = let(px[i, a])
            ty = let(py[i, a])
            tz = let(pz[i, a])
            out_re[i, a] = 0.0
            out_im[i, a] = 0.0
            for k in far_src.dom[i]:
                j = let(far_src[i, k])
                for c in px.dom[0]:
                    dx = let(tx - px[j, c])
                    dy = let(ty - py[j, c])
                    dz = let(tz - pz[j, c])
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    valid = let(r2 > 1e-28)
                    safe_r2 = let(where(valid, r2, 1.0))
                    inv_r = let(1.0 / sqrt(safe_r2))
                    inv_r2 = let(1.0 / safe_r2)
                    r = let(safe_r2 * inv_r)
                    kr = let(param * r)
                    cs = let(cos(kr))
                    sn = let(sin(kr))
                    scale = let(_INV_4PI * inv_r)
                    sr = let(scale * cs)
                    si = let(scale * sn)
                    sl_r = let(gamma_re * sr - gamma_im * si)
                    sl_i = let(gamma_re * si + gamma_im * sr)
                    ndot = let(dx * nx[j, c] + dy * ny[j, c] + dz * nz[j, c])
                    dfac = let(scale * ndot * inv_r2)
                    dr = let(dfac * (cs + kr * sn))
                    di = let(dfac * (sn - kr * cs))
                    dl_r = let(beta_re * dr - beta_im * di)
                    dl_i = let(beta_re * di + beta_im * dr)
                    kv_r = let(sl_r + dl_r)
                    kv_i = let(sl_i + dl_i)
                    wr = let(sw_re[j, c])
                    wi = let(sw_im[j, c])
                    out_re[i, a] += where(valid, kv_r * wr - kv_i * wi, 0.0)
                    out_im[i, a] += where(valid, kv_r * wi + kv_i * wr, 0.0)


@kernel
def coarse_far_matrix_real_kernel(
    far_src: Arr[Fin[_n_panels], _r_far, Fin[_n_panels]],  # pyright: ignore
    px: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    py: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    pz: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    nx: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    ny: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    nz: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    weights: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    param: _T_r,  # pyright: ignore
    beta_dl: _T_r,  # pyright: ignore
    gamma_sl: _T_r,  # pyright: ignore
    mat: Arr[Fin[_n_panels], Fin[_n_c], Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Assemble real coarse-grid panel-excluding far-field matrix blocks."""
    for i in px.dom:
        for a in px.dom[0]:
            tx = let(px[i, a])
            ty = let(py[i, a])
            tz = let(pz[i, a])
            for k in far_src.dom[i]:
                j = let(far_src[i, k])
                for c in px.dom[0]:
                    dx = let(tx - px[j, c])
                    dy = let(ty - py[j, c])
                    dz = let(tz - pz[j, c])
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    valid = let(r2 > 1e-28)
                    safe_r2 = let(where(valid, r2, 1.0))
                    inv_r = let(1.0 / sqrt(safe_r2))
                    inv_r2 = let(1.0 / safe_r2)
                    ndot = let(dx * nx[j, c] + dy * ny[j, c] + dz * nz[j, c])
                    if is_yukawa:
                        r = let(safe_r2 * inv_r)
                        kr = let(param * r)
                        em = let(exp(-kr) * _INV_4PI * inv_r)
                        kval = let(
                            gamma_sl * em + beta_dl * em * (1.0 + kr) * ndot * inv_r2
                        )
                    else:
                        kval = let(
                            gamma_sl * _INV_4PI * inv_r
                            + beta_dl * _INV_4PI * ndot * inv_r * inv_r2
                        )
                    mat[i, a, j, c] = where(valid, kval * weights[j, c], 0.0)


@kernel
def coarse_far_matrix_helmholtz_kernel(
    far_src: Arr[Fin[_n_panels], _r_far, Fin[_n_panels]],  # pyright: ignore
    px: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    py: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    pz: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    nx: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    ny: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    nz: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    weights: Arr[Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    param: _T_r,  # pyright: ignore
    beta_re: _T_r,  # pyright: ignore
    beta_im: _T_r,  # pyright: ignore
    gamma_re: _T_r,  # pyright: ignore
    gamma_im: _T_r,  # pyright: ignore
    mat_re: Arr[Fin[_n_panels], Fin[_n_c], Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
    mat_im: Arr[Fin[_n_panels], Fin[_n_c], Fin[_n_panels], Fin[_n_c], _T_r],  # pyright: ignore
):
    """Assemble complex Helmholtz coarse-grid panel-excluding far matrix."""
    for i in px.dom:
        for a in px.dom[0]:
            tx = let(px[i, a])
            ty = let(py[i, a])
            tz = let(pz[i, a])
            for k in far_src.dom[i]:
                j = let(far_src[i, k])
                for c in px.dom[0]:
                    dx = let(tx - px[j, c])
                    dy = let(ty - py[j, c])
                    dz = let(tz - pz[j, c])
                    r2 = let(dx * dx + dy * dy + dz * dz)
                    valid = let(r2 > 1e-28)
                    safe_r2 = let(where(valid, r2, 1.0))
                    inv_r = let(1.0 / sqrt(safe_r2))
                    inv_r2 = let(1.0 / safe_r2)
                    r = let(safe_r2 * inv_r)
                    kr = let(param * r)
                    cs = let(cos(kr))
                    sn = let(sin(kr))
                    scale = let(_INV_4PI * inv_r)
                    sr = let(scale * cs)
                    si = let(scale * sn)
                    sl_r = let(gamma_re * sr - gamma_im * si)
                    sl_i = let(gamma_re * si + gamma_im * sr)
                    ndot = let(dx * nx[j, c] + dy * ny[j, c] + dz * nz[j, c])
                    dfac = let(scale * ndot * inv_r2)
                    dr = let(dfac * (cs + kr * sn))
                    di = let(dfac * (sn - kr * cs))
                    dl_r = let(beta_re * dr - beta_im * di)
                    dl_i = let(beta_re * di + beta_im * dr)
                    w = let(weights[j, c])
                    mat_re[i, a, j, c] = where(valid, (sl_r + dl_r) * w, 0.0)
                    mat_im[i, a, j, c] = where(valid, (sl_i + dl_i) * w, 0.0)


# ---------------------------------------------------------------------------
# 3. Multi-Target Checked Schedule & Native-C Compilation Registry
# ---------------------------------------------------------------------------

_SURFACE_BIE_KERNELS: dict[str, Any] = {
    "dense_csr_apply": dense_csr_apply_kernel,
    "mode_v_proj": mode_v_proj_kernel,
    "uv_modes_csr_accum": uv_modes_csr_accum_kernel,
    "row_id_skel_csr_add": row_id_skel_csr_add_kernel,
    "row_id_rest_csr_add": row_id_rest_csr_add_kernel,
    "far_direct_apply_real": far_direct_apply_real_kernel,
    "far_direct_apply_helmholtz": far_direct_apply_helmholtz_kernel,
    "coarse_far_matrix_real": coarse_far_matrix_real_kernel,
    "coarse_far_matrix_helmholtz": coarse_far_matrix_helmholtz_kernel,
}

_COMPLEX_ELIGIBLE = frozenset(
    {
        "dense_csr_apply",
        "mode_v_proj",
        "uv_modes_csr_accum",
        "row_id_skel_csr_add",
        "row_id_rest_csr_add",
    }
)

_OUTER_LOOP_NAME: dict[str, str] = {
    "dense_csr_apply": "i",
    "mode_v_proj": "m",
    "uv_modes_csr_accum": "i",
    "row_id_skel_csr_add": "i",
    "row_id_rest_csr_add": "i",
    "far_direct_apply_real": "i",
    "far_direct_apply_helmholtz": "i",
    "coarse_far_matrix_real": "i",
    "coarse_far_matrix_helmholtz": "i",
}


def _make_cached_registry(
    kernels: dict[str, Any],
    complex_eligible: frozenset[str],
    outer_loop: dict[str, str],
    complex_dtype_param: str,
    yukawa_kinds: frozenset[str],
    label: str,
) -> tuple[Any, Any, Any]:
    """Build ``(specialize_fn, schedule_fn, native_c_fn)`` for a Loopty registry."""

    def _spec(kind: str, dtype_str: str, *, is_yukawa: bool = False) -> Any:
        """Specialize one symbolic ``@kernel`` for dtype and flags."""
        if kind not in kernels:
            raise ValueError(f"Unknown {label} kernel kind: {kind!r}")
        kern, dt = kernels[kind], np.dtype(dtype_str)
        if kind in complex_eligible:
            return kern.specialize(**{complex_dtype_param: dt})
        if kind in yukawa_kinds:
            return kern.specialize(T_r=dt, is_yukawa=bool(is_yukawa))
        return kern.specialize(T_r=dt)

    def _eff_dt(kind: str, dtype_str: str) -> str:
        return (
            "<f8"
            if kind not in complex_eligible and np.dtype(dtype_str).kind == "c"
            else dtype_str
        )

    def _apply_c(
        sched: Schedule, kind: str, dtype_str: str, *, parallel: bool
    ) -> Schedule:
        if kind in complex_eligible and np.dtype(dtype_str).kind == "c":
            sched = sched.split_complex()
        if parallel:
            sched = sched.parallel(sched.loop(outer_loop[kind]))
        return sched.with_host_isa()

    @lru_cache(maxsize=128)
    def _sched(
        kind: str,
        dtype_str: str = "<f8",
        *,
        target: str = "c",
        parallel: bool = True,
        is_yukawa: bool = False,
    ) -> Schedule:
        """Build a checked multi-target :class:`~loopty.Schedule`."""
        edt = _eff_dt(kind, dtype_str)
        s = Schedule(_spec(kind, edt, is_yukawa=is_yukawa), target=target)
        if target == "c":
            return _apply_c(s, kind, edt, parallel=parallel)
        if kind in complex_eligible and np.dtype(edt).kind == "c":
            s = s.split_complex()
        return (
            s.on_groups(s.loop(outer_loop[kind]), axis=0)
            if target == "opencl"
            else s
        )

    @lru_cache(maxsize=128)
    def _native(
        kind: str,
        dtype_str: str = "<f8",
        *,
        parallel: bool = True,
        is_yukawa: bool = False,
    ) -> NativeCKernel:
        """Compile and cache one Native-C Loopty kernel."""
        edt = _eff_dt(kind, dtype_str)
        return compile_native_c_kernel(
            _spec(kind, edt, is_yukawa=is_yukawa),
            lambda s: _apply_c(s, kind, edt, parallel=parallel),
        ).auto_checking_once()

    return _spec, _sched, _native


(
    _specialize_surface_bie_kernel,
    surface_bie_schedule,
    native_c_surface_bie_kernel,
) = _make_cached_registry(
    _SURFACE_BIE_KERNELS,
    _COMPLEX_ELIGIBLE,
    _OUTER_LOOP_NAME,
    "T_sbie",
    frozenset({"far_direct_apply_real", "coarse_far_matrix_real"}),
    "surface-BIE",
)


def make_rows(offsets: np.ndarray, values: np.ndarray) -> Rows:
    """Wrap contiguous CSR ``(offsets, values)`` into a Loopty :class:`Rows`.

    Marks immutable CSR offset and integer index arrays read-only so Loopty's
    ``auto_checking_once()`` memoizes index-range verification across calls.
    """
    offs = np.array(offsets, dtype=np.int64, copy=True, order="C")
    offs.setflags(write=False)
    val_arr = np.asarray(values)
    if val_arr.dtype.kind in ("i", "u"):
        vals = np.array(val_arr, copy=True, order="C")
        vals.setflags(write=False)
    else:
        vals = np.ascontiguousarray(val_arr)
    return Rows(vals, offsets=offs)


__all__ = [
    "coarse_far_matrix_helmholtz_kernel",
    "coarse_far_matrix_real_kernel",
    "dense_csr_apply_kernel",
    "far_direct_apply_helmholtz_kernel",
    "far_direct_apply_real_kernel",
    "make_rows",
    "mode_v_proj_kernel",
    "native_c_surface_bie_kernel",
    "row_id_rest_csr_add_kernel",
    "row_id_skel_csr_add_kernel",
    "surface_bie_schedule",
    "uv_modes_csr_accum_kernel",
]
