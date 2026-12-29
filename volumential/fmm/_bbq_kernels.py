# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels for Fast BBQ (Ball + RKE) 3D surface evaluation.

Replaces the polyhedral and affine numerical loops previously embedded as raw
inline C99 in :mod:`volumential.fmm.bbq_fast_eval` with symbolic,
precision-generic (``float32``/``float64`` and ``complex64``/``complex128``
via ``split_complex()``), multi-target (``c``/``opencl``/``wasm``) Loopty
``@kernel`` definitions and checked :class:`~loopty.Schedule` builders:

1. :func:`bbq_l2p_add_real_kernel` and :func:`bbq_l2p_add_complex_kernel`:
   batched regular-basis L2P accumulation into panel targets (real basis matrix
   with real or complex local expansion coefficients).
2. :func:`octree_m2l_apply_mats_kernel`: target-grouped CSR octree M2L
   translation matrix application (real and complex via ``split_complex()``).
3. :func:`bbq_smooth_rows_apply_real_kernel` and
   :func:`bbq_smooth_rows_apply_helmholtz_kernel`: CSR smooth-quadrature row
   evaluation for Laplace, Yukawa, and Helmholtz single/double/CFIE layers.
4. :func:`bbq_bp_loc_reduce_csr_kernel` and
   :func:`bbq_real_e_complex_l2p_csr_kernel`: factored shared-ball P2L mode
   reduction and real-basis complex L2P accumulation used alongside
   :mod:`volumential.fmm._surface_bie_kernels` for hybrid near-field apply.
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
    scratch,
)
from loopty.math import cos, exp, sin, sqrt, where

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


(
    _n_balls,
    _m_b,
    _n_modes,
    _n_tgt_boxes,
    _n_src_boxes,
    _n_grps,
    _n_panels,
    _n_b,
    _m_src,
    _n_loc,
    _n_bp_rows,
) = dims(
    "n_balls m_b n_modes n_tgt_boxes n_src_boxes n_grps "
    "n_panels n_b m_src n_loc n_bp_rows"
)

_r_m2l = Ragged("bbq_m2l")
_r_smooth = Ragged("bbq_smooth")
_r_loc = Ragged("bbq_bp_loc")
_r_l2p = Ragged("bbq_bp_l2p")

_T_bbq = DType("T_bbq")
_T_r = DType("T_r")

_INV_4PI: float = 1.0 / (4.0 * math.pi)


# ---------------------------------------------------------------------------
# 1. Batched Ball L2P & Octree M2L Matrix-Apply Loopty @kernels
# ---------------------------------------------------------------------------


@kernel
def bbq_l2p_add_real_kernel(
    reg_mats: Arr[Fin[_n_balls], Fin[_m_b], Fin[_n_modes], _T_r],  # pyright: ignore
    loc_coeffs: Arr[Fin[_n_balls], Fin[_n_modes], _T_r],  # pyright: ignore
    out: Arr[Fin[_n_balls], Fin[_m_b], _T_r],  # pyright: ignore
):
    """Accumulate real ball local expansions into panel target nodes."""
    for b in out.dom:
        for a in out.dom[0]:
            out[b, a] += reduce_sum(
                reg_mats[b, a, c] * loc_coeffs[b, c] for c in loc_coeffs.dom[0]
            )


@kernel
def bbq_l2p_add_complex_kernel(
    reg_mats: Arr[Fin[_n_balls], Fin[_m_b], Fin[_n_modes], _T_r],  # pyright: ignore
    loc_re: Arr[Fin[_n_balls], Fin[_n_modes], _T_r],  # pyright: ignore
    loc_im: Arr[Fin[_n_balls], Fin[_n_modes], _T_r],  # pyright: ignore
    out_re: Arr[Fin[_n_balls], Fin[_m_b], _T_r],  # pyright: ignore
    out_im: Arr[Fin[_n_balls], Fin[_m_b], _T_r],  # pyright: ignore
):
    """Accumulate complex ball local expansions via real regular basis."""
    for b in out_re.dom:
        for a in out_re.dom[0]:
            out_re[b, a] += reduce_sum(
                reg_mats[b, a, c] * loc_re[b, c] for c in loc_re.dom[0]
            )
            out_im[b, a] += reduce_sum(
                reg_mats[b, a, c] * loc_im[b, c] for c in loc_im.dom[0]
            )


@kernel
def octree_m2l_apply_mats_kernel(
    pair_src: Arr[Fin[_n_tgt_boxes], _r_m2l, Fin[_n_src_boxes]],  # pyright: ignore
    pair_grp: Arr[Fin[_n_tgt_boxes], _r_m2l, Fin[_n_grps]],  # pyright: ignore
    t_mats: Arr[Fin[_n_grps], Fin[_n_modes], Fin[_n_modes], _T_bbq],  # pyright: ignore
    mult_in: Arr[Fin[_n_src_boxes], Fin[_n_modes], _T_bbq],  # pyright: ignore
    loc_out: Arr[Fin[_n_tgt_boxes], Fin[_n_modes], _T_bbq],  # pyright: ignore
):
    """Apply precomputed octree M2L translation matrices grouped by target box."""
    for b in loc_out.dom:
        for k in pair_src.dom[b]:
            s = let(pair_src[b, k])
            g = let(pair_grp[b, k])
            for a in loc_out.dom[0]:
                loc_out[b, a] += reduce_sum(
                    t_mats[g, a, c] * mult_in[s, c] for c in mult_in.dom[0]
                )


# ---------------------------------------------------------------------------
# 2. Smooth Quadrature Row Evaluators (Laplace, Yukawa, Helmholtz)
# ---------------------------------------------------------------------------


@kernel
def bbq_smooth_rows_apply_real_kernel(
    task_tgt_local: Arr[Fin[_n_panels], _r_smooth, Fin[_n_b]],  # pyright: ignore
    task_src_panel: Arr[Fin[_n_panels], _r_smooth, Fin[_n_panels]],  # pyright: ignore
    tx: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    ty: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    tz: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    sx: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    sy: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    sz: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    snx: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    sny: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    snz: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    sw: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    param: _T_r,  # pyright: ignore
    beta_dl: _T_r,  # pyright: ignore
    gamma_sl: _T_r,  # pyright: ignore
    out: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    *,
    is_yukawa: Const[bool] = False,  # pyright: ignore
):
    """Evaluate real Laplace/Yukawa smooth quadrature rows grouped by panel."""
    for i in out.dom:
        acc = scratch((Fin[1],), dtype=_T_r)
        for k in task_tgt_local.dom[i]:
            a = let(task_tgt_local[i, k])
            j = let(task_src_panel[i, k])
            x0 = let(tx[i, a])
            y0 = let(ty[i, a])
            z0 = let(tz[i, a])
            acc[0] = 0.0
            for c in sx.dom[0]:
                dx = let(x0 - sx[j, c])
                dy = let(y0 - sy[j, c])
                dz = let(z0 - sz[j, c])
                r2 = let(dx * dx + dy * dy + dz * dz)
                valid = let(r2 > 1e-28)
                safe_r2 = let(where(valid, r2, 1.0))
                inv_r = let(1.0 / sqrt(safe_r2))
                inv_r2 = let(1.0 / safe_r2)
                ndot = let(dx * snx[j, c] + dy * sny[j, c] + dz * snz[j, c])
                if is_yukawa:
                    r = let(safe_r2 * inv_r)
                    kr = let(param * r)
                    em = let(exp(-kr) * _INV_4PI * inv_r)
                    kval = let(
                        gamma_sl * em
                        + beta_dl * em * (1.0 + kr) * ndot * inv_r2
                    )
                else:
                    kval = let(
                        gamma_sl * _INV_4PI * inv_r
                        + beta_dl * _INV_4PI * ndot * inv_r * inv_r2
                    )
                acc[0] += where(valid, kval * sw[j, c], 0.0)
            out[i, a] += acc[0]


@kernel
def bbq_smooth_rows_apply_helmholtz_kernel(
    task_tgt_local: Arr[Fin[_n_panels], _r_smooth, Fin[_n_b]],  # pyright: ignore
    task_src_panel: Arr[Fin[_n_panels], _r_smooth, Fin[_n_panels]],  # pyright: ignore
    tx: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    ty: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    tz: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    sx: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    sy: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    sz: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    snx: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    sny: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    snz: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    sw_re: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    sw_im: Arr[Fin[_n_panels], Fin[_m_src], _T_r],  # pyright: ignore
    param: _T_r,  # pyright: ignore
    beta_re: _T_r,  # pyright: ignore
    beta_im: _T_r,  # pyright: ignore
    gamma_re: _T_r,  # pyright: ignore
    gamma_im: _T_r,  # pyright: ignore
    out_re: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    out_im: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
):
    """Evaluate complex Helmholtz smooth quadrature rows grouped by panel."""
    for i in out_re.dom:
        acc = scratch((Fin[2],), dtype=_T_r)
        for k in task_tgt_local.dom[i]:
            a = let(task_tgt_local[i, k])
            j = let(task_src_panel[i, k])
            x0 = let(tx[i, a])
            y0 = let(ty[i, a])
            z0 = let(tz[i, a])
            acc[0] = 0.0
            acc[1] = 0.0
            for c in sx.dom[0]:
                dx = let(x0 - sx[j, c])
                dy = let(y0 - sy[j, c])
                dz = let(z0 - sz[j, c])
                r2 = let(dx * dx + dy * dy + dz * dz)
                valid = let(r2 > 1e-28)
                safe_r2 = let(where(valid, r2, 1.0))
                inv_r = let(1.0 / sqrt(safe_r2))
                inv_r2 = let(1.0 / safe_r2)
                r = let(safe_r2 * inv_r)
                kr = let(param * r)
                cs = let(cos(kr))
                sn = let(sin(kr))
                sc = let(_INV_4PI * inv_r)
                sr = let(sc * cs)
                si = let(sc * sn)
                sl_r = let(gamma_re * sr - gamma_im * si)
                sl_i = let(gamma_re * si + gamma_im * sr)
                ndot = let(dx * snx[j, c] + dy * sny[j, c] + dz * snz[j, c])
                df = let(sc * ndot * inv_r2)
                dr = let(df * (cs + kr * sn))
                di = let(df * (sn - kr * cs))
                dl_r = let(beta_re * dr - beta_im * di)
                dl_i = let(beta_re * di + beta_im * dr)
                kv_r = let(sl_r + dl_r)
                kv_i = let(sl_i + dl_i)
                wr = let(sw_re[j, c])
                wi = let(sw_im[j, c])
                acc[0] += where(valid, kv_r * wr - kv_i * wi, 0.0)
                acc[1] += where(valid, kv_r * wi + kv_i * wr, 0.0)
            out_re[i, a] += acc[0]
            out_im[i, a] += acc[1]


# ---------------------------------------------------------------------------
# 3. Factored Shared-Ball P2L Mode Reduction & Real-E Complex L2P @kernels
# ---------------------------------------------------------------------------


@kernel
def bbq_bp_loc_reduce_csr_kernel(
    row_ids: Arr[Fin[_n_loc], _r_loc, Fin[_n_bp_rows]],  # pyright: ignore
    z_bp: Arr[Fin[_n_bp_rows], _T_bbq],  # pyright: ignore
    loc_flat: Arr[Fin[_n_loc], _T_bbq],  # pyright: ignore
):
    """Reduce projected shared-ball P2L rows into per-ball local modes."""
    for m in loc_flat.dom:
        loc_flat[m] = 0.0
        for e in row_ids.dom[m]:
            r = let(row_ids[m, e])
            loc_flat[m] += z_bp[r]


@kernel
def bbq_real_e_complex_l2p_csr_kernel(
    loc_id: Arr[Fin[_n_panels], _r_l2p, Fin[_n_loc]],  # pyright: ignore
    e_t_modes: Arr[Fin[_n_loc], Fin[_n_b], _T_r],  # pyright: ignore
    loc_re: Arr[Fin[_n_loc], _T_r],  # pyright: ignore
    loc_im: Arr[Fin[_n_loc], _T_r],  # pyright: ignore
    y_re: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
    y_im: Arr[Fin[_n_panels], Fin[_n_b], _T_r],  # pyright: ignore
):
    """Accumulate complex shared-ball L2P using real transposed basis rows."""
    for i in y_re.dom:
        for e in loc_id.dom[i]:
            m = let(loc_id[i, e])
            lr = let(loc_re[m])
            li = let(loc_im[m])
            for a in y_re.dom[0]:
                ev = let(e_t_modes[m, a])
                y_re[i, a] += ev * lr
                y_im[i, a] += ev * li


# ---------------------------------------------------------------------------
# 4. Multi-Target Checked Schedule & Native-C Compilation Registry
# ---------------------------------------------------------------------------

_BBQ_KERNELS: dict[str, Any] = {
    "bbq_l2p_add_real": bbq_l2p_add_real_kernel,
    "bbq_l2p_add_complex": bbq_l2p_add_complex_kernel,
    "octree_m2l_apply_mats": octree_m2l_apply_mats_kernel,
    "bbq_smooth_rows_apply_real": bbq_smooth_rows_apply_real_kernel,
    "bbq_smooth_rows_apply_helmholtz": bbq_smooth_rows_apply_helmholtz_kernel,
    "bbq_bp_loc_reduce_csr": bbq_bp_loc_reduce_csr_kernel,
    "bbq_real_e_complex_l2p_csr": bbq_real_e_complex_l2p_csr_kernel,
}

_BBQ_COMPLEX_ELIGIBLE = frozenset(
    {
        "octree_m2l_apply_mats",
        "bbq_bp_loc_reduce_csr",
    }
)

_BBQ_OUTER_LOOP: dict[str, str] = {
    "bbq_l2p_add_real": "b",
    "bbq_l2p_add_complex": "b",
    "octree_m2l_apply_mats": "b",
    "bbq_smooth_rows_apply_real": "i",
    "bbq_smooth_rows_apply_helmholtz": "i",
    "bbq_bp_loc_reduce_csr": "m",
    "bbq_real_e_complex_l2p_csr": "i",
}


def _specialize_bbq_kernel(
    kind: str,
    dtype_str: str,
    *,
    is_yukawa: bool = False,
) -> Any:
    """Specialize one symbolic BBQ ``@kernel`` for dtype and flags."""
    if kind not in _BBQ_KERNELS:
        raise ValueError(f"Unknown BBQ kernel kind: {kind!r}")
    kern = _BBQ_KERNELS[kind]
    dt = np.dtype(dtype_str)
    if kind in _BBQ_COMPLEX_ELIGIBLE:
        return kern.specialize(T_bbq=dt)
    if kind == "bbq_smooth_rows_apply_real":
        return kern.specialize(T_r=dt, is_yukawa=bool(is_yukawa))
    return kern.specialize(T_r=dt)


def _apply_bbq_c_schedule(
    sched: Schedule,
    kind: str,
    dtype_str: str,
    *,
    parallel: bool,
) -> Schedule:
    """Apply checked CPU schedule (``split_complex`` + outer parallelism)."""
    if kind in _BBQ_COMPLEX_ELIGIBLE and np.dtype(dtype_str).kind == "c":
        sched = sched.split_complex()
    if parallel:
        sched = sched.parallel(sched.loop(_BBQ_OUTER_LOOP[kind]))
    return sched.with_host_isa()


@lru_cache(maxsize=128)
def bbq_schedule(
    kind: str,
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    parallel: bool = True,
    is_yukawa: bool = False,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for Fast BBQ."""
    eff_dt = (
        "<f8"
        if kind not in _BBQ_COMPLEX_ELIGIBLE and np.dtype(dtype_str).kind == "c"
        else dtype_str
    )
    kern = _specialize_bbq_kernel(kind, eff_dt, is_yukawa=is_yukawa)
    sched = Schedule(kern, target=target)
    if target == "c":
        return _apply_bbq_c_schedule(sched, kind, eff_dt, parallel=parallel)
    if kind in _BBQ_COMPLEX_ELIGIBLE and np.dtype(eff_dt).kind == "c":
        sched = sched.split_complex()
    if target == "opencl":
        return sched.on_groups(sched.loop(_BBQ_OUTER_LOOP[kind]), axis=0)
    return sched


@lru_cache(maxsize=128)
def native_c_bbq_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    parallel: bool = True,
    is_yukawa: bool = False,
) -> NativeCKernel:
    """Compile and cache one Native-C Fast BBQ Loopty kernel."""
    eff_dt = (
        "<f8"
        if kind not in _BBQ_COMPLEX_ELIGIBLE and np.dtype(dtype_str).kind == "c"
        else dtype_str
    )
    kern = _specialize_bbq_kernel(kind, eff_dt, is_yukawa=is_yukawa)
    return compile_native_c_kernel(
        kern,
        lambda s: _apply_bbq_c_schedule(s, kind, eff_dt, parallel=parallel),
    ).auto_checking_once()


def make_bbq_rows(offsets: np.ndarray, values: np.ndarray) -> Rows:
    """Wrap CSR ``(offsets, values)`` into a read-only Loopty :class:`Rows`."""
    offs = np.array(offsets, dtype=np.int64, copy=True, order="C")
    offs.setflags(write=False)
    vals = np.array(values, dtype=np.int32, copy=True, order="C")
    vals.setflags(write=False)
    return Rows(vals, offsets=offs)


__all__ = [
    "bbq_bp_loc_reduce_csr_kernel",
    "bbq_l2p_add_complex_kernel",
    "bbq_l2p_add_real_kernel",
    "bbq_real_e_complex_l2p_csr_kernel",
    "bbq_schedule",
    "bbq_smooth_rows_apply_helmholtz_kernel",
    "bbq_smooth_rows_apply_real_kernel",
    "make_bbq_rows",
    "native_c_bbq_kernel",
    "octree_m2l_apply_mats_kernel",
]
