# SPDX-License-Identifier: MIT
"""Idiomatic Loopty kernels and verified AOT helpers for universal O(p) local layers.

Replaces the raw inline C99 + ``CachedNativeLibrary`` harness in
:mod:`volumential.fmm.universal_target_specific` with:

1. Symbolic, precision-generic, multi-target (``c``/``opencl``/``wasm``)
   Loopty ``@kernel`` definitions for polynomial-recurrence target-specific
   :math:`O(p)` local expansions (:func:`ts_laplace_3d_mono_kernel`,
   :func:`ts_laplace_3d_full_kernel`, :func:`ts_biharmonic_3d_mono_kernel`,
   :func:`ts_biharmonic_3d_full_kernel`, :func:`ts_elasticity_3d_kernel`,
   :func:`ts_fractional_laplacian_3d_mono_kernel`,
   :func:`ts_fractional_laplacian_3d_full_kernel`).
2. SHA-256 verified AOT external C99 helpers via
   :func:`volumential._native.build_external_c_aot_library`
   (:class:`~loopty.backends.aot.AOTExternalCModule`) with explicit
   ``"external-c-unverified"`` manifest provenance for genuinely non-polyhedral
   algorithmic routines (dynamic-start spherical Bessel/Hankel Miller
   recurrences, binary-search piecewise-Chebyshev tables, and triangular
   solid-harmonic / Hessian shared-ball baselines).
"""

from __future__ import annotations

import hashlib
import math
import sys
import threading
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    scratch,
)
from loopty.math import pow as lpow, sqrt, where

from volumential._native.builder import (
    build_external_c_aot_library,
    default_aot_output_dir,
)
from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential._runtime.native_compile import load_verified_aot_library


_SHARED_LIB_SUFFIX: str = (
    ".dylib"
    if sys.platform == "darwin"
    else (".dll" if sys.platform == "win32" else ".so")
)

_INV_8PI: float = 1.0 / (8.0 * math.pi)

(_n_balls, _n_src, _n_tgt, _n_rec) = dims("n_balls n_src n_tgt n_rec")
_r_src = Ragged("uts_src")
_r_tgt = Ragged("uts_tgt")
_T_ts = DType("T_ts")


# ---------------------------------------------------------------------------
# 1. Pure Polyhedral Target-Specific O(p) Loopty @kernels
# ---------------------------------------------------------------------------


@kernel
def ts_laplace_3d_mono_kernel(
    centers: Arr[Fin[_n_balls], Fin[3], _T_ts],  # pyright: ignore
    sources: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    charges: Arr[Fin[_n_src], _T_ts],  # pyright: ignore
    src_idx: Arr[Fin[_n_balls], _r_src, Fin[_n_src]],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], _T_ts],  # pyright: ignore
    tgt_idx: Arr[Fin[_n_balls], _r_tgt, Distinct[Fin[_n_tgt]]],  # pyright: ignore
    l_vals: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_l: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    prefactor: _T_ts,  # pyright: ignore
    out: Arr[Fin[_n_tgt], _T_ts],  # pyright: ignore
    *,
    has_ord1: Const[bool] = True,  # pyright: ignore
):
    """Evaluate monopole O(p) target-specific 3D Laplace local expansion."""
    for b in centers.dom:
        cx = let(centers[b, 0])
        cy = let(centers[b, 1])
        cz = let(centers[b, 2])
        s_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        ab = scratch((Fin[2],), dtype=_T_ts)
        acc = scratch((Fin[1],), dtype=_T_ts)
        for kt in tgt_idx.dom[b]:
            it = let(tgt_idx[b, kt])
            ux = let(targets[it, 0] - cx)
            uy = let(targets[it, 1] - cy)
            uz = let(targets[it, 2] - cz)
            r2 = let(ux * ux + uy * uy + uz * uz)
            out[it] = 0.0
            for ks in src_idx.dom[b]:
                j = let(src_idx[b, ks])
                vx = let(sources[j, 0] - cx)
                vy = let(sources[j, 1] - cy)
                vz = let(sources[j, 2] - cz)
                rsq = let(vx * vx + vy * vy + vz * vz)
                inv_rsq = let(1.0 / rsq)
                inv_r = let(sqrt(inv_rsq))
                alpha = let((ux * vx + uy * vy + uz * vz) * inv_rsq)
                rho2 = let(r2 * inv_rsq)
                ab[0] = alpha
                ab[1] = rho2
                s_buf[0] = 1.0
                s_buf[1] = ab[0]
                acc[0] = 1.0 + ab[0] if has_ord1 else 1.0
                for k in l_vals.dom:
                    lf = let(l_vals[k])
                    s_next = let(
                        (
                            (2.0 * lf - 1.0) * ab[0] * s_buf[k + 1]
                            - (lf - 1.0) * ab[1] * s_buf[k]
                        )
                        * inv_l[k]
                    )
                    s_buf[k + 2] = s_next
                    if has_ord1:
                        acc[0] += s_next
                out[it] += charges[j] * inv_r * acc[0]
            out[it] = prefactor * out[it]


@kernel
def ts_laplace_3d_full_kernel(
    centers: Arr[Fin[_n_balls], Fin[3], _T_ts],  # pyright: ignore
    sources: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    charges: Arr[Fin[_n_src], _T_ts],  # pyright: ignore
    normals: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    dipoles: Arr[Fin[_n_src], _T_ts],  # pyright: ignore
    src_idx: Arr[Fin[_n_balls], _r_src, Fin[_n_src]],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], _T_ts],  # pyright: ignore
    tgt_idx: Arr[Fin[_n_balls], _r_tgt, Distinct[Fin[_n_tgt]]],  # pyright: ignore
    l_vals: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_l: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    prefactor: _T_ts,  # pyright: ignore
    out: Arr[Fin[_n_tgt], _T_ts],  # pyright: ignore
    *,
    has_ord1: Const[bool] = True,  # pyright: ignore
):
    """Evaluate monopole+dipole O(p) target-specific 3D Laplace expansion."""
    for b in centers.dom:
        cx = let(centers[b, 0])
        cy = let(centers[b, 1])
        cz = let(centers[b, 2])
        s_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        d_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        ab = scratch((Fin[2],), dtype=_T_ts)
        acc = scratch((Fin[3],), dtype=_T_ts)
        for kt in tgt_idx.dom[b]:
            it = let(tgt_idx[b, kt])
            ux = let(targets[it, 0] - cx)
            uy = let(targets[it, 1] - cy)
            uz = let(targets[it, 2] - cz)
            r2 = let(ux * ux + uy * uy + uz * uz)
            out[it] = 0.0
            for ks in src_idx.dom[b]:
                j = let(src_idx[b, ks])
                vx = let(sources[j, 0] - cx)
                vy = let(sources[j, 1] - cy)
                vz = let(sources[j, 2] - cz)
                rsq = let(vx * vx + vy * vy + vz * vz)
                inv_rsq = let(1.0 / rsq)
                inv_r = let(sqrt(inv_rsq))
                alpha = let((ux * vx + uy * vy + uz * vz) * inv_rsq)
                rho2 = let(r2 * inv_rsq)
                ab[0] = alpha
                ab[1] = rho2
                s_buf[0] = 1.0
                s_buf[1] = ab[0]
                d_buf[0] = 1.0
                d_buf[1] = 3.0 * ab[0]
                acc[0] = 1.0 + ab[0] if has_ord1 else 1.0
                acc[1] = 1.0 if has_ord1 else 0.0
                acc[2] = 1.0 + d_buf[1] if has_ord1 else 1.0
                for k in l_vals.dom:
                    lf = let(l_vals[k])
                    s_next = let(
                        (
                            (2.0 * lf - 1.0) * ab[0] * s_buf[k + 1]
                            - (lf - 1.0) * ab[1] * s_buf[k]
                        )
                        * inv_l[k]
                    )
                    d_prev = let(d_buf[k + 1])
                    d_next = let(ab[0] * d_prev + (lf + 1.0) * s_next)
                    s_buf[k + 2] = s_next
                    d_buf[k + 2] = d_next
                    if has_ord1:
                        acc[0] += s_next
                        acc[1] += d_prev
                        acc[2] += d_next
                nx = let(normals[j, 0])
                ny = let(normals[j, 1])
                nz = let(normals[j, 2])
                nu = let(nx * ux + ny * uy + nz * uz)
                nv = let(nx * vx + ny * vy + nz * vz)
                mono = let(charges[j] * inv_r * acc[0])
                dip = let(
                    dipoles[j] * (inv_r * inv_rsq) * (acc[1] * nu - acc[2] * nv)
                )
                out[it] += mono + dip
            out[it] = prefactor * out[it]


@kernel
def ts_biharmonic_3d_mono_kernel(
    centers: Arr[Fin[_n_balls], Fin[3], _T_ts],  # pyright: ignore
    sources: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    charges: Arr[Fin[_n_src], _T_ts],  # pyright: ignore
    src_idx: Arr[Fin[_n_balls], _r_src, Fin[_n_src]],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], _T_ts],  # pyright: ignore
    tgt_idx: Arr[Fin[_n_balls], _r_tgt, Distinct[Fin[_n_tgt]]],  # pyright: ignore
    l_vals: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_l: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_2lp3: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_2lm1: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    out: Arr[Fin[_n_tgt], _T_ts],  # pyright: ignore
    *,
    has_ord1: Const[bool] = True,  # pyright: ignore
):
    """Evaluate monopole O(p) target-specific 3D biharmonic kernel."""
    for b in centers.dom:
        cx = let(centers[b, 0])
        cy = let(centers[b, 1])
        cz = let(centers[b, 2])
        s_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        ab = scratch((Fin[2],), dtype=_T_ts)
        acc = scratch((Fin[2],), dtype=_T_ts)
        for kt in tgt_idx.dom[b]:
            it = let(tgt_idx[b, kt])
            ux = let(targets[it, 0] - cx)
            uy = let(targets[it, 1] - cy)
            uz = let(targets[it, 2] - cz)
            r2 = let(ux * ux + uy * uy + uz * uz)
            out[it] = 0.0
            for ks in src_idx.dom[b]:
                j = let(src_idx[b, ks])
                vx = let(sources[j, 0] - cx)
                vy = let(sources[j, 1] - cy)
                vz = let(sources[j, 2] - cz)
                rsq = let(vx * vx + vy * vy + vz * vz)
                inv_rsq = let(1.0 / rsq)
                rad_s = let(sqrt(rsq))
                ab[0] = (ux * vx + uy * vy + uz * vz) * inv_rsq
                ab[1] = r2 * inv_rsq
                s_buf[0] = 1.0
                s_buf[1] = ab[0]
                acc[0] = 0.0
                acc[1] = 0.0
                for k in l_vals.dom:
                    lf = let(l_vals[k])
                    s_buf[k + 2] = (
                        (2.0 * lf - 1.0) * ab[0] * s_buf[k + 1]
                        - (lf - 1.0) * ab[1] * s_buf[k]
                    ) * inv_l[k]
                    sk = let(s_buf[k + 2])
                    acc[0] += sk * inv_2lp3[k]
                    acc[1] += sk * inv_2lm1[k]
                sum_m = (
                    let(
                        (ab[1] / 3.0 + 1.0)
                        + (ab[1] / 5.0 - 1.0) * ab[0]
                        + ab[1] * acc[0]
                        - acc[1]
                    )
                    if has_ord1
                    else let(ab[1] / 3.0 + 1.0)
                )
                out[it] += charges[j] * rad_s * sum_m
            out[it] = -_INV_8PI * out[it]


@kernel
def ts_biharmonic_3d_full_kernel(
    centers: Arr[Fin[_n_balls], Fin[3], _T_ts],  # pyright: ignore
    sources: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    charges: Arr[Fin[_n_src], _T_ts],  # pyright: ignore
    normals: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    dipoles: Arr[Fin[_n_src], _T_ts],  # pyright: ignore
    src_idx: Arr[Fin[_n_balls], _r_src, Fin[_n_src]],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], _T_ts],  # pyright: ignore
    tgt_idx: Arr[Fin[_n_balls], _r_tgt, Distinct[Fin[_n_tgt]]],  # pyright: ignore
    l_vals: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_l: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_2lp3: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_2lm1: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    out: Arr[Fin[_n_tgt], _T_ts],  # pyright: ignore
    *,
    has_ord1: Const[bool] = True,  # pyright: ignore
):
    """Evaluate monopole+dipole O(p) target-specific 3D biharmonic kernel."""
    for b in centers.dom:
        cx = let(centers[b, 0])
        cy = let(centers[b, 1])
        cz = let(centers[b, 2])
        s_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        d_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        ab = scratch((Fin[2],), dtype=_T_ts)
        acc = scratch((Fin[6],), dtype=_T_ts)
        for kt in tgt_idx.dom[b]:
            it = let(tgt_idx[b, kt])
            ux = let(targets[it, 0] - cx)
            uy = let(targets[it, 1] - cy)
            uz = let(targets[it, 2] - cz)
            r2 = let(ux * ux + uy * uy + uz * uz)
            out[it] = 0.0
            for ks in src_idx.dom[b]:
                j = let(src_idx[b, ks])
                vx = let(sources[j, 0] - cx)
                vy = let(sources[j, 1] - cy)
                vz = let(sources[j, 2] - cz)
                rsq = let(vx * vx + vy * vy + vz * vz)
                inv_rsq = let(1.0 / rsq)
                rad_s = let(sqrt(rsq))
                inv_r = let(1.0 / rad_s)
                ab[0] = (ux * vx + uy * vy + uz * vz) * inv_rsq
                ab[1] = r2 * inv_rsq
                s_buf[0] = 1.0
                s_buf[1] = ab[0]
                d_buf[0] = 1.0
                d_buf[1] = 3.0 * ab[0]
                acc[0] = 0.0
                acc[1] = 0.0
                acc[2] = 0.0
                acc[3] = 0.0
                acc[4] = 0.0
                acc[5] = 0.0
                for k in l_vals.dom:
                    lf = let(l_vals[k])
                    s_buf[k + 2] = (
                        (2.0 * lf - 1.0) * ab[0] * s_buf[k + 1]
                        - (lf - 1.0) * ab[1] * s_buf[k]
                    ) * inv_l[k]
                    d_buf[k + 2] = (
                        ab[0] * d_buf[k + 1] + (lf + 1.0) * s_buf[k + 2]
                    )
                    sk = let(s_buf[k + 2])
                    dk_m1 = let(d_buf[k + 1])
                    dk = let(d_buf[k + 2])
                    c_hi = let(inv_2lp3[k])
                    c_lo = let(inv_2lm1[k])
                    acc[0] += sk * c_hi
                    acc[1] += sk * c_lo
                    acc[2] += dk_m1 * c_hi
                    acc[3] += dk_m1 * c_lo
                    acc[4] += dk * c_hi
                    acc[5] += (dk - 2.0 * sk) * c_lo
                sum_m = (
                    let(
                        (ab[1] / 3.0 + 1.0)
                        + (ab[1] / 5.0 - 1.0) * ab[0]
                        + ab[1] * acc[0]
                        - acc[1]
                    )
                    if has_ord1
                    else let(ab[1] / 3.0 + 1.0)
                )
                sum_du = (
                    let((ab[1] / 5.0 - 1.0) + ab[1] * acc[2] - acc[3])
                    if has_ord1
                    else let(0.0)
                )
                sum_dv = (
                    let(
                        (ab[1] / 3.0 - 1.0)
                        + ((ab[1] / 5.0) * d_buf[1] - (d_buf[1] - 2.0 * ab[0]))
                        + ab[1] * acc[4]
                        - acc[5]
                    )
                    if has_ord1
                    else let(ab[1] / 3.0 - 1.0)
                )
                nx = let(normals[j, 0])
                ny = let(normals[j, 1])
                nz = let(normals[j, 2])
                nu = let(nx * ux + ny * uy + nz * uz)
                nv = let(nx * vx + ny * vy + nz * vz)
                out[it] += (
                    charges[j] * rad_s * sum_m
                    + dipoles[j] * inv_r * (sum_du * nu - sum_dv * nv)
                )
            out[it] = -_INV_8PI * out[it]


@kernel
def ts_elasticity_3d_kernel(
    centers: Arr[Fin[_n_balls], Fin[3], _T_ts],  # pyright: ignore
    sources: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    forces: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    src_idx: Arr[Fin[_n_balls], _r_src, Fin[_n_src]],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], _T_ts],  # pyright: ignore
    tgt_idx: Arr[Fin[_n_balls], _r_tgt, Distinct[Fin[_n_tgt]]],  # pyright: ignore
    l_vals: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_l: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_2lp3: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_2lm1: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    c1: _T_ts,  # pyright: ignore
    c2: _T_ts,  # pyright: ignore
    ord_f: _T_ts,  # pyright: ignore
    out: Arr[Fin[_n_tgt], Fin[3], _T_ts],  # pyright: ignore
    *,
    has_ord1: Const[bool] = True,  # pyright: ignore
):
    """Evaluate O(p) target-specific 3D Stokeslet and Navier Kelvinlet."""
    c12 = let(c1 + c2)
    for b in centers.dom:
        cx = let(centers[b, 0])
        cy = let(centers[b, 1])
        cz = let(centers[b, 2])
        s_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        d_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        e_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        ab = scratch((Fin[2],), dtype=_T_ts)
        acc = scratch((Fin[8],), dtype=_T_ts)
        for kt in tgt_idx.dom[b]:
            it = let(tgt_idx[b, kt])
            ux = let(targets[it, 0] - cx)
            uy = let(targets[it, 1] - cy)
            uz = let(targets[it, 2] - cz)
            r2 = let(ux * ux + uy * uy + uz * uz)
            out[it, 0] = 0.0
            out[it, 1] = 0.0
            out[it, 2] = 0.0
            for ks in src_idx.dom[b]:
                j = let(src_idx[b, ks])
                vx = let(sources[j, 0] - cx)
                vy = let(sources[j, 1] - cy)
                vz = let(sources[j, 2] - cz)
                fx = let(forces[j, 0])
                fy = let(forces[j, 1])
                fz = let(forces[j, 2])
                rsq = let(vx * vx + vy * vy + vz * vz)
                inv_rsq = let(1.0 / rsq)
                inv_r = let(sqrt(inv_rsq))
                inv_r3 = let(inv_r * inv_rsq)
                ab[0] = (ux * vx + uy * vy + uz * vz) * inv_rsq
                ab[1] = r2 * inv_rsq
                s_buf[0] = 1.0
                s_buf[1] = ab[0]
                d_buf[0] = 0.0
                d_buf[1] = 1.0
                e_buf[0] = 0.0
                e_buf[1] = 0.0
                acc[0] = (
                    (c12 - (2.0 / 3.0) * c2)
                    + c12 * ab[0]
                    - (c2 / 5.0) * (2.0 * ab[0])
                    if has_ord1
                    else (c12 - (2.0 / 3.0) * c2)
                )
                acc[1] = 0.0
                acc[2] = -(c2 / 5.0) * 2.0 if has_ord1 else 0.0
                acc[3] = 0.0
                acc[4] = 0.0
                acc[5] = 0.0
                acc[6] = 0.0
                acc[7] = 0.0
                for k in l_vals.dom:
                    lf = let(l_vals[k])
                    s_buf[k + 2] = (
                        (2.0 * lf - 1.0) * ab[0] * s_buf[k + 1]
                        - (lf - 1.0) * ab[1] * s_buf[k]
                    ) * inv_l[k]
                    d_buf[k + 2] = ab[0] * d_buf[k + 1] + lf * s_buf[k + 1]
                    e_buf[k + 2] = (
                        ab[0] * e_buf[k + 1] + (lf + 1.0) * d_buf[k + 1]
                    )
                    c_hi = let(where(lf <= ord_f, c2 * inv_2lp3[k], 0.0))
                    c_lo = let(c2 * inv_2lm1[k])
                    sk = let(s_buf[k + 2])
                    dk_m1 = let(d_buf[k + 1])
                    dk = let(d_buf[k + 2])
                    ek_m2 = let(e_buf[k])
                    ek_m1 = let(e_buf[k + 1])
                    ek = let(e_buf[k + 2])
                    acc[0] += (
                        where(lf <= ord_f, c12 * sk, 0.0)
                        - 2.0 * c_hi * sk
                        - c_lo * dk_m1
                    )
                    acc[1] += c_lo * ek
                    acc[2] += -2.0 * c_hi * dk - c_lo * ek_m1
                    acc[3] += 4.0 * c_hi * dk_m1 + c_lo * ek_m2
                    acc[4] += c_hi * dk_m1
                    acc[5] += c_hi * ek
                    acc[6] += c_hi * ek_m1
                    acc[7] += c_hi * ek_m2
                a_iso = let((acc[0] + ab[1] * acc[4]) * inv_r)
                a_vv = let((acc[1] - ab[1] * acc[5]) * inv_r3)
                a_uv = let((acc[2] + ab[1] * acc[6]) * inv_r3)
                a_uu = let((acc[3] - ab[1] * acc[7]) * inv_r3)
                uf = let(ux * fx + uy * fy + uz * fz)
                vf = let(vx * fx + vy * fy + vz * fz)
                cu = let(a_uu * uf + a_uv * vf)
                cv = let(a_uv * uf + a_vv * vf)
                out[it, 0] += a_iso * fx + cu * ux + cv * vx
                out[it, 1] += a_iso * fy + cu * uy + cv * vy
                out[it, 2] += a_iso * fz + cu * uz + cv * vz


@kernel
def ts_fractional_laplacian_3d_mono_kernel(
    centers: Arr[Fin[_n_balls], Fin[3], _T_ts],  # pyright: ignore
    sources: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    charges: Arr[Fin[_n_src], _T_ts],  # pyright: ignore
    src_idx: Arr[Fin[_n_balls], _r_src, Fin[_n_src]],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], _T_ts],  # pyright: ignore
    tgt_idx: Arr[Fin[_n_balls], _r_tgt, Distinct[Fin[_n_tgt]]],  # pyright: ignore
    l_vals: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_l: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    lam: _T_ts,  # pyright: ignore
    c_s: _T_ts,  # pyright: ignore
    out: Arr[Fin[_n_tgt], _T_ts],  # pyright: ignore
    *,
    has_ord1: Const[bool] = True,  # pyright: ignore
):
    """Evaluate monopole O(p) target-specific 3D fractional Laplacian."""
    two_lam = let(2.0 * lam)
    for b in centers.dom:
        cx = let(centers[b, 0])
        cy = let(centers[b, 1])
        cz = let(centers[b, 2])
        s_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        ab = scratch((Fin[2],), dtype=_T_ts)
        acc = scratch((Fin[1],), dtype=_T_ts)
        for kt in tgt_idx.dom[b]:
            it = let(tgt_idx[b, kt])
            ux = let(targets[it, 0] - cx)
            uy = let(targets[it, 1] - cy)
            uz = let(targets[it, 2] - cz)
            r2 = let(ux * ux + uy * uy + uz * uz)
            out[it] = 0.0
            for ks in src_idx.dom[b]:
                j = let(src_idx[b, ks])
                vx = let(sources[j, 0] - cx)
                vy = let(sources[j, 1] - cy)
                vz = let(sources[j, 2] - cz)
                rsq = let(vx * vx + vy * vy + vz * vz)
                inv_rsq = let(1.0 / rsq)
                r_pow = let(lpow(rsq, -lam))
                ab[0] = (ux * vx + uy * vy + uz * vz) * inv_rsq
                ab[1] = r2 * inv_rsq
                s_buf[0] = 1.0
                s_buf[1] = two_lam * ab[0]
                acc[0] = 1.0 + s_buf[1] if has_ord1 else 1.0
                for k in l_vals.dom:
                    lf = let(l_vals[k])
                    s_next = let(
                        (
                            2.0 * (lf + lam - 1.0) * ab[0] * s_buf[k + 1]
                            - (lf + two_lam - 2.0) * ab[1] * s_buf[k]
                        )
                        * inv_l[k]
                    )
                    s_buf[k + 2] = s_next
                    if has_ord1:
                        acc[0] += s_next
                out[it] += charges[j] * r_pow * acc[0]
            out[it] = c_s * out[it]


@kernel
def ts_fractional_laplacian_3d_full_kernel(
    centers: Arr[Fin[_n_balls], Fin[3], _T_ts],  # pyright: ignore
    sources: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    charges: Arr[Fin[_n_src], _T_ts],  # pyright: ignore
    normals: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    dipoles: Arr[Fin[_n_src], _T_ts],  # pyright: ignore
    src_idx: Arr[Fin[_n_balls], _r_src, Fin[_n_src]],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], _T_ts],  # pyright: ignore
    tgt_idx: Arr[Fin[_n_balls], _r_tgt, Distinct[Fin[_n_tgt]]],  # pyright: ignore
    l_vals: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_l: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    lam: _T_ts,  # pyright: ignore
    c_s: _T_ts,  # pyright: ignore
    out: Arr[Fin[_n_tgt], _T_ts],  # pyright: ignore
    *,
    has_ord1: Const[bool] = True,  # pyright: ignore
):
    """Evaluate monopole+dipole O(p) target-specific 3D fractional Laplacian."""
    two_lam = let(2.0 * lam)
    for b in centers.dom:
        cx = let(centers[b, 0])
        cy = let(centers[b, 1])
        cz = let(centers[b, 2])
        s_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        d_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        ab = scratch((Fin[2],), dtype=_T_ts)
        acc = scratch((Fin[3],), dtype=_T_ts)
        for kt in tgt_idx.dom[b]:
            it = let(tgt_idx[b, kt])
            ux = let(targets[it, 0] - cx)
            uy = let(targets[it, 1] - cy)
            uz = let(targets[it, 2] - cz)
            r2 = let(ux * ux + uy * uy + uz * uz)
            out[it] = 0.0
            for ks in src_idx.dom[b]:
                j = let(src_idx[b, ks])
                vx = let(sources[j, 0] - cx)
                vy = let(sources[j, 1] - cy)
                vz = let(sources[j, 2] - cz)
                rsq = let(vx * vx + vy * vy + vz * vz)
                inv_rsq = let(1.0 / rsq)
                r_pow = let(lpow(rsq, -lam))
                ab[0] = (ux * vx + uy * vy + uz * vz) * inv_rsq
                ab[1] = r2 * inv_rsq
                s_buf[0] = 1.0
                s_buf[1] = two_lam * ab[0]
                d_buf[0] = two_lam
                d_buf[1] = ab[0] * two_lam + (1.0 + two_lam) * s_buf[1]
                acc[0] = 1.0 + s_buf[1] if has_ord1 else 1.0
                acc[1] = two_lam if has_ord1 else 0.0
                acc[2] = two_lam + d_buf[1] if has_ord1 else two_lam
                for k in l_vals.dom:
                    lf = let(l_vals[k])
                    s_next = let(
                        (
                            2.0 * (lf + lam - 1.0) * ab[0] * s_buf[k + 1]
                            - (lf + two_lam - 2.0) * ab[1] * s_buf[k]
                        )
                        * inv_l[k]
                    )
                    d_prev = let(d_buf[k + 1])
                    d_next = let(ab[0] * d_prev + (lf + two_lam) * s_next)
                    s_buf[k + 2] = s_next
                    d_buf[k + 2] = d_next
                    if has_ord1:
                        acc[0] += s_next
                        acc[1] += d_prev
                        acc[2] += d_next
                nx = let(normals[j, 0])
                ny = let(normals[j, 1])
                nz = let(normals[j, 2])
                nu = let(nx * ux + ny * uy + nz * uz)
                nv = let(nx * vx + ny * vy + nz * vz)
                out[it] += (
                    charges[j] * r_pow * acc[0]
                    + dipoles[j] * (r_pow * inv_rsq) * (acc[1] * nu - acc[2] * nv)
                )
            out[it] = c_s * out[it]


# ---------------------------------------------------------------------------
# 2. Multi-Target Checked Schedule & Native-C Compilation Registry
# ---------------------------------------------------------------------------

_UNIVERSAL_TS_KERNELS: dict[str, Any] = {
    "ts_laplace_3d_mono": ts_laplace_3d_mono_kernel,
    "ts_laplace_3d_full": ts_laplace_3d_full_kernel,
    "ts_biharmonic_3d_mono": ts_biharmonic_3d_mono_kernel,
    "ts_biharmonic_3d_full": ts_biharmonic_3d_full_kernel,
    "ts_elasticity_3d": ts_elasticity_3d_kernel,
    "ts_fractional_laplacian_3d_mono": ts_fractional_laplacian_3d_mono_kernel,
    "ts_fractional_laplacian_3d_full": ts_fractional_laplacian_3d_full_kernel,
}


def _specialize_uts_kernel(
    kind: str,
    dtype_str: str,
    *,
    has_ord1: bool = True,
) -> Any:
    """Specialize one target-specific O(p) ``@kernel`` for dtype and flags."""
    if kind not in _UNIVERSAL_TS_KERNELS:
        raise ValueError(f"Unknown universal TS kernel kind: {kind!r}")
    return _UNIVERSAL_TS_KERNELS[kind].specialize(
        T_ts=np.dtype(dtype_str),
        has_ord1=bool(has_ord1),
    )


def _apply_uts_c_schedule(sched: Schedule, kern: Any, *, parallel: bool) -> Schedule:
    """Apply checked CPU schedule (finite scratch bound + outer parallelism)."""
    sched = sched.assume(kern.n_rec <= 64)
    if parallel:
        sched = sched.parallel(sched.loop("b"))
    return sched.with_host_isa()


@lru_cache(maxsize=128)
def universal_ts_schedule(
    kind: str,
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    parallel: bool = True,
    has_ord1: bool = True,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for O(p) TS kernels."""
    kern = _specialize_uts_kernel(kind, dtype_str, has_ord1=has_ord1)
    sched = Schedule(kern, target=target)
    if target == "c":
        return _apply_uts_c_schedule(sched, kern, parallel=parallel)
    sched = sched.assume(kern.n_rec <= 64)
    if target == "opencl":
        return sched.on_groups(sched.loop("b"), axis=0)
    return sched


@lru_cache(maxsize=128)
def native_c_universal_ts_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    parallel: bool = True,
    has_ord1: bool = True,
) -> NativeCKernel:
    """Compile and cache one Native-C universal target-specific Loopty kernel."""
    kern = _specialize_uts_kernel(kind, dtype_str, has_ord1=has_ord1)
    return compile_native_c_kernel(
        kern,
        lambda s: _apply_uts_c_schedule(s, kern, parallel=parallel),
    ).auto_checking_once()


def make_uts_rows(offsets: np.ndarray, values: np.ndarray) -> Rows:
    """Wrap CSR ``(offsets, values)`` into a read-only Loopty :class:`Rows`."""
    offs = np.array(offsets, dtype=np.int64, copy=True, order="C")
    offs.setflags(write=False)
    vals = np.array(values, dtype=np.int32, copy=True, order="C")
    vals.setflags(write=False)
    return Rows(vals, offsets=offs)


@lru_cache(maxsize=64)
def cached_l_tables(
    n_rec: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached read-only ``(l_vals, inv_l, inv_2lp3, inv_2lm1)``."""
    if n_rec <= 0:
        empty = np.empty(0, dtype=np.float64)
        empty.setflags(write=False)
        return empty, empty, empty, empty
    lv = np.arange(2, n_rec + 2, dtype=np.float64)
    tbls = (
        np.ascontiguousarray(lv),
        np.ascontiguousarray(1.0 / lv),
        np.ascontiguousarray(1.0 / (2.0 * lv + 3.0)),
        np.ascontiguousarray(1.0 / (2.0 * lv - 1.0)),
    )
    for arr in tbls:
        arr.setflags(write=False)
    return tbls


# ---------------------------------------------------------------------------
# 3. Verified AOT External C99 Helpers via volumential._native (AOTExternalCModule)
#    (Bessel/Hankel Miller recurrences, binary-search Chebyshev tables,
#     triangular solid-harmonic / Hessian shared-ball baselines)
# ---------------------------------------------------------------------------

_UNIVERSAL_TS_EXT_C_SOURCE: str = r"""
#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifndef M_PI
#define M_PI 3.14159265358979323846264338327950288
#endif

#define INV_4PI 0.0795774715459476678844418816862571810
#define INV_8PI 0.0397887357729738339422209408431285905
#define MAX_P_STACK 64

/* =========================================================================
 * Helper: Unconditionally stable Yukawa target ratios r_l(z) = i_l/i_{l-1}
 * and scaled i0_bar(z) = exp(-z) * i_0(z).
 * ========================================================================= */
static void yukawa_target_ratios(
    double z, int p, double *r_rat, double *i0_bar_out
) {
    if (z <= 1e-14) {
        *i0_bar_out = 1.0;
        for (int l = 0; l <= p; ++l) {
            r_rat[l] = 0.0;
        }
        return;
    }
    if (z < 1e-4) {
        double z2 = z * z;
        *i0_bar_out = exp(-z) * (1.0 + z2 * (1.0 / 6.0 + z2 / 120.0));
    } else {
        *i0_bar_out = (-expm1(-2.0 * z)) / (2.0 * z);
    }
    int l_start = p + 36;
    int z_pad = (int)(1.5 * z) + 36;
    if (z_pad > l_start) l_start = z_pad;
    double r_next = 0.0;
    r_rat[0] = 0.0;
    for (int l = l_start; l >= 1; --l) {
        double rl = z / ((double)(2 * l + 1) + z * r_next);
        if (l <= p) {
            r_rat[l] = rl;
        }
        r_next = rl;
    }
}

/* =========================================================================
 * Helper: Full-FP64 spherical Bessel j_l(z) via downward Miller recurrence.
 * ========================================================================= */
static void spherical_jn_all(double z, int p, double *jl) {
    if (z <= 1e-14) {
        jl[0] = 1.0;
        for (int l = 1; l <= p; ++l) jl[l] = 0.0;
        return;
    }
    if (z < 1e-5) {
        double z2 = z * z;
        double term = 1.0;
        for (int l = 0; l <= p; ++l) {
            if (l > 0) term *= z / (double)(2 * l + 1);
            double c1 = 2.0 * (double)(2 * l + 3);
            double c2 = c1 * 4.0 * (double)(2 * l + 5);
            jl[l] = term * (1.0 - z2 / c1 + (z2 * z2) / c2);
        }
        return;
    }
    int l_start = p + 32;
    int z_pad = (int)(1.4 * z) + 32;
    if (z_pad > l_start) l_start = z_pad;

    double f_next = 0.0;
    double f_curr = 1e-30;
    double inv_z = 1.0 / z;
    double f0 = 0.0, f1 = 0.0;

    for (int l = l_start; l >= 1; --l) {
        if (l <= p) jl[l] = f_curr;
        if (l == 1) f1 = f_curr;
        double f_prev = (double)(2 * l + 1) * inv_z * f_curr - f_next;
        if (fabs(f_prev) > 1e100) {
            double sc = 1e-100;
            f_prev *= sc;
            f_curr *= sc;
            f1 *= sc;
            for (int k = l; k <= p; ++k) jl[k] *= sc;
        }
        f_next = f_curr;
        f_curr = f_prev;
    }
    f0 = f_curr;
    jl[0] = f0;

    double s = sin(z), c = cos(z);
    double j0 = s * inv_z;
    double j1 = (s * inv_z - c) * inv_z;
    double scale = (fabs(f0) >= fabs(f1)) ? (j0 / f0) : (j1 / f1);
    for (int l = 0; l <= p; ++l) {
        jl[l] *= scale;
    }
}

/* =========================================================================
 * Helper: Full-FP64 spherical Neumann y_l(z) via stable upward recurrence.
 * ========================================================================= */
static void spherical_yn_all(double z, int p, double *yl) {
    double inv_z = 1.0 / z;
    double s = sin(z), c = cos(z);
    yl[0] = -c * inv_z;
    if (p == 0) return;
    yl[1] = (-c * inv_z - s) * inv_z;
    for (int l = 1; l < p; ++l) {
        yl[l + 1] = (double)(2 * l + 1) * inv_z * yl[l] - yl[l - 1];
    }
}

/* =========================================================================
 * Helper: Real Schmidt semi-normalized solid harmonics Phi_{l,m}(x, y, z)
 * for 0 <= l <= p, packed at index l*l + (l + m), and optional Cartesian
 * gradient grad_Phi via exact index-shift identities.
 * ========================================================================= */
static void eval_solid_harmonics(
    double x, double y, double z, int p,
    double *ar_buf, double *ai_buf,
    double *phi, double *gx, double *gy, double *gz
) {
    int stride = p + 1;
    double r2 = x * x + y * y + z * z;
    ar_buf[0] = 1.0;
    ai_buf[0] = 0.0;

    for (int m = 1; m <= p; ++m) {
        double c = sqrt((double)(2 * m - 1) / (double)(2 * m));
        double pr = ar_buf[(m - 1) * stride + (m - 1)];
        double pi = ai_buf[(m - 1) * stride + (m - 1)];
        ar_buf[m * stride + m] = c * (x * pr - y * pi);
        ai_buf[m * stride + m] = c * (x * pi + y * pr);
    }
    for (int m = 0; m < p; ++m) {
        double c = sqrt((double)(2 * m + 1));
        ar_buf[(m + 1) * stride + m] = c * z * ar_buf[m * stride + m];
        ai_buf[(m + 1) * stride + m] = c * z * ai_buf[m * stride + m];
    }
    for (int m = 0; m < p - 1; ++m) {
        for (int l = m + 2; l <= p; ++l) {
            double c1 = (double)(2 * l - 1);
            double c2 = sqrt((double)((l - 1) * (l - 1) - m * m));
            double inv_d = 1.0 / sqrt((double)(l * l - m * m));
            int i0 = l * stride + m;
            int i1 = (l - 1) * stride + m;
            int i2 = (l - 2) * stride + m;
            ar_buf[i0] = (c1 * z * ar_buf[i1] - c2 * r2 * ar_buf[i2]) * inv_d;
            ai_buf[i0] = (c1 * z * ai_buf[i1] - c2 * r2 * ai_buf[i2]) * inv_d;
        }
    }

    const double sq2 = 1.4142135623730950488;
    for (int l = 0; l <= p; ++l) {
        int base = l * l + l;
        phi[base] = ar_buf[l * stride];
        for (int m = 1; m <= l; ++m) {
            phi[base + m] = sq2 * ar_buf[l * stride + m];
            phi[base - m] = sq2 * ai_buf[l * stride + m];
        }
    }

    if (gx == NULL) return;

    for (int l = 0; l <= p; ++l) {
        int base = l * l + l;
        for (int m = 0; m <= l; ++m) {
            double azr = 0.0, azi = 0.0;
            if (l - 1 >= m) {
                double cz = sqrt((double)(l * l - m * m));
                azr = cz * ar_buf[(l - 1) * stride + m];
                azi = cz * ai_buf[(l - 1) * stride + m];
            }
            double apr = 0.0, api = 0.0;
            if (l - m >= 2) {
                double cp = -sqrt((double)((l - m) * (l - m - 1)));
                apr = cp * ar_buf[(l - 1) * stride + (m + 1)];
                api = cp * ai_buf[(l - 1) * stride + (m + 1)];
            }
            double amr = 0.0, ami = 0.0;
            if (m == 0) {
                if (l >= 2) {
                    double cm = -sqrt((double)(l * (l - 1)));
                    amr = cm * ar_buf[(l - 1) * stride + 1];
                    ami = -cm * ai_buf[(l - 1) * stride + 1];
                }
            } else {
                double cm = sqrt((double)((l + m) * (l + m - 1)));
                amr = cm * ar_buf[(l - 1) * stride + (m - 1)];
                ami = cm * ai_buf[(l - 1) * stride + (m - 1)];
            }
            double axr = 0.5 * (apr + amr);
            double axi = 0.5 * (api + ami);
            /* ay = -0.5i * (ap - am) */
            double ayr = 0.5 * (api - ami);
            double ayi = -0.5 * (apr - amr);

            if (m == 0) {
                gx[base] = axr;
                gy[base] = ayr;
                gz[base] = azr;
            } else {
                gx[base + m] = sq2 * axr;
                gy[base + m] = sq2 * ayr;
                gz[base + m] = sq2 * azr;
                gx[base - m] = sq2 * axi;
                gy[base - m] = sq2 * ayi;
                gz[base - m] = sq2 * azi;
            }
        }
    }
}

/* Helper to read A_{l,m} for signed m in [-l, l] */
static inline void get_A_signed(
    const double *ar, const double *ai, int stride, int l, int m,
    double *re, double *im
) {
    if (l < 0 || m > l || m < -l) {
        *re = 0.0;
        *im = 0.0;
        return;
    }
    if (m >= 0) {
        *re = ar[l * stride + m];
        *im = ai[l * stride + m];
    } else {
        int am = -m;
        double sgn = (am & 1) ? -1.0 : 1.0;
        *re = sgn * ar[l * stride + am];
        *im = -sgn * ai[l * stride + am];
    }
}

static inline void get_dz_A(
    const double *ar, const double *ai, int stride, int l, int m,
    double *re, double *im
) {
    if (l - 1 < abs(m)) { *re = 0.0; *im = 0.0; return; }
    double c = sqrt((double)(l * l - m * m));
    double rr, ii;
    get_A_signed(ar, ai, stride, l - 1, m, &rr, &ii);
    *re = c * rr;
    *im = c * ii;
}

static inline void get_dp_A(
    const double *ar, const double *ai, int stride, int l, int m,
    double *re, double *im
) {
    if (l - 1 < abs(m + 1)) { *re = 0.0; *im = 0.0; return; }
    double c = -sqrt((double)((l - m) * (l - m - 1)));
    double rr, ii;
    get_A_signed(ar, ai, stride, l - 1, m + 1, &rr, &ii);
    *re = c * rr;
    *im = c * ii;
}

static inline void get_dm_A(
    const double *ar, const double *ai, int stride, int l, int m,
    double *re, double *im
) {
    if (l - 1 < abs(m - 1)) { *re = 0.0; *im = 0.0; return; }
    double c = sqrt((double)((l + m) * (l + m - 1)));
    double rr, ii;
    get_A_signed(ar, ai, stride, l - 1, m - 1, &rr, &ii);
    *re = c * rr;
    *im = c * ii;
}

static void eval_solid_harmonics_hess(
    double x, double y, double z, int p,
    double *ar_buf, double *ai_buf,
    double *phi, double *gx, double *gy, double *gz,
    double *hxx, double *hxy, double *hxz,
    double *hyy, double *hyz, double *hzz
) {
    eval_solid_harmonics(x, y, z, p, ar_buf, ai_buf, phi, gx, gy, gz);
    int stride = p + 1;
    const double sq2 = 1.4142135623730950488;

    for (int l = 0; l <= p; ++l) {
        int base = l * l + l;
        for (int m = 0; m <= l; ++m) {
            double azzr = 0.0, azzi = 0.0;
            double apzr = 0.0, apzi = 0.0;
            double amzr = 0.0, amzi = 0.0;
            if (l - 1 >= m) {
                double cz = sqrt((double)(l * l - m * m));
                double r0, i0;
                get_dz_A(ar_buf, ai_buf, stride, l - 1, m, &r0, &i0);
                azzr = cz * r0; azzi = cz * i0;
                get_dp_A(ar_buf, ai_buf, stride, l - 1, m, &r0, &i0);
                apzr = cz * r0; apzi = cz * i0;
                get_dm_A(ar_buf, ai_buf, stride, l - 1, m, &r0, &i0);
                amzr = cz * r0; amzi = cz * i0;
            }
            double axzr = 0.5 * (apzr + amzr);
            double axzi = 0.5 * (apzi + amzi);
            double ayzr = 0.5 * (apzi - amzi);
            double ayzi = -0.5 * (apzr - amzr);

            double appr = 0.0, appi = 0.0;
            if (l - m >= 2) {
                double cp = -sqrt((double)((l - m) * (l - m - 1)));
                double r0, i0;
                get_dp_A(ar_buf, ai_buf, stride, l - 1, m + 1, &r0, &i0);
                appr = cp * r0; appi = cp * i0;
            }
            double ammr = 0.0, ammi = 0.0;
            double apmr = 0.0, apmi = 0.0;
            if (l + m >= 2) {
                double cm = sqrt((double)((l + m) * (l + m - 1)));
                double r0, i0;
                get_dm_A(ar_buf, ai_buf, stride, l - 1, m - 1, &r0, &i0);
                ammr = cm * r0; ammi = cm * i0;
                get_dp_A(ar_buf, ai_buf, stride, l - 1, m - 1, &r0, &i0);
                apmr = cm * r0; apmi = cm * i0;
            }
            double axxr = 0.25 * (appr + 2.0 * apmr + ammr);
            double axxi = 0.25 * (appi + 2.0 * apmi + ammi);
            double ayyr = -0.25 * (appr - 2.0 * apmr + ammr);
            double ayyi = -0.25 * (appi - 2.0 * apmi + ammi);
            /* axy = -0.25i * (app - amm) */
            double axyr = 0.25 * (appi - ammi);
            double axyi = -0.25 * (appr - ammr);

            if (m == 0) {
                hxx[base] = axxr; hxy[base] = axyr; hxz[base] = axzr;
                hyy[base] = ayyr; hyz[base] = ayzr; hzz[base] = azzr;
            } else {
                hxx[base + m] = sq2 * axxr;
                hxy[base + m] = sq2 * axyr;
                hxz[base + m] = sq2 * axzr;
                hyy[base + m] = sq2 * ayyr;
                hyz[base + m] = sq2 * ayzr;
                hzz[base + m] = sq2 * azzr;
                hxx[base - m] = sq2 * axxi;
                hxy[base - m] = sq2 * axyi;
                hxz[base - m] = sq2 * axzi;
                hyy[base - m] = sq2 * ayyi;
                hyz[base - m] = sq2 * ayzi;
                hzz[base - m] = sq2 * azzi;
            }
        }
    }
}

/* =========================================================================
 * 2. Target-Specific O(p): Yukawa & Advection-Diffusion
 *    drift != NULL applies gauge exp(b . (u - v)) with kappa = ||b||.
 * ========================================================================= */
void ts_yukawa_3d(
    int n_balls, int order, double kappa,
    const double *centers,
    const double *sources, const void *charges_v,
    const void *normals_v, const void *dipoles_v,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    const void *drift_v,
    int n_threads, double *out
) {
    const double *charges = (const double *)charges_v;
    const double *normals = (const double *)normals_v;
    const double *dipoles = (const double *)dipoles_v;
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    const double *drift = (const double *)drift_v;
    int has_dip = (normals != NULL && dipoles != NULL);
    int has_drift = (drift != NULL);
    double bx = has_drift ? drift[0] : 0.0;
    double by = has_drift ? drift[1] : 0.0;
    double bz = has_drift ? drift[2] : 0.0;

    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double r_rat[MAX_P_STACK + 4];
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;
            double z = kappa * r;
            double i0_bar = 1.0;
            yukawa_target_ratios(z, order, r_rat, &i0_bar);

            double gauge_u = has_drift ? exp(bx * ux + by * uy + bz * uz) : 1.0;
            double acc = 0.0;

            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double R = sqrt(vx * vx + vy * vy + vz * vz);
                double inv_R = 1.0 / R;
                double vhx = vx * inv_R, vhy = vy * inv_R, vhz = vz * inv_R;
                double t = uhx * vhx + uhy * vhy + uhz * vhz;
                double Z = kappa * R;
                double inv_Z = 1.0 / Z;

                double gauge_v = has_drift
                    ? exp(-(bx * vx + by * vy + bz * vz)) : 1.0;
                double w_l = i0_bar * inv_Z * exp(-kappa * (R - r));
                double q_curr = 1.0 + inv_Z; /* q_1 */

                double p_m2 = 1.0;
                double p_m1 = t;
                double pp_m1 = 0.0;

                double sum_m = w_l; /* l = 0: (2*0+1) * w_0 * P_0 */
                double sum_d = 0.0;
                double nv = 0.0, nu_perp = 0.0, bn = 0.0;
                if (has_dip) {
                    double nx = normals[3 * j + 0];
                    double ny = normals[3 * j + 1];
                    double nz = normals[3 * j + 2];
                    nv = nx * vhx + ny * vhy + nz * vhz;
                    double nu = nx * uhx + ny * uhy + nz * uhz;
                    nu_perp = (nu - t * nv) * inv_R;
                    bn = has_drift ? (bx * nx + by * ny + bz * nz) : 0.0;
                    sum_d = w_l * (-kappa * q_curr) * nv; /* l = 0 */
                }

                for (int l = 1; l <= order; ++l) {
                    double pl = (l == 1) ? t : (((double)(2 * l - 1) * t * p_m1
                                - (double)(l - 1) * p_m2) / (double)l);
                    w_l *= r_rat[l] * q_curr;
                    double q_next = (double)(2 * l + 1) * inv_Z + 1.0 / q_curr;
                    double term = (double)(2 * l + 1) * w_l;
                    sum_m += term * pl;

                    if (has_dip) {
                        double ppl = (l == 1) ? 1.0 : (t * pp_m1 + (double)l * p_m1);
                        double rad = ((double)l * inv_R - kappa * q_next) * nv;
                        sum_d += term * (rad * pl + nu_perp * ppl);
                        pp_m1 = ppl;
                    }
                    if (l >= 2) {
                        p_m2 = p_m1;
                        p_m1 = pl;
                    }
                    q_curr = q_next;
                }
                double mono = (charges != NULL) ? (charges[j] * sum_m) : 0.0;
                double dip = 0.0;
                if (has_dip) {
                    dip = dipoles[j] * (sum_d - bn * sum_m);
                }
                acc += gauge_v * (mono + dip);
            }
            out[it] = (kappa * INV_4PI) * gauge_u * acc;
        }
    }
}

/* =========================================================================
 * 3. Target-Specific O(p): 3D Helmholtz (complex)
 * ========================================================================= */
void ts_helmholtz_3d(
    int n_balls, int order, double wavenumber,
    const double *centers,
    const double *sources, const void *charges_re_v, const void *charges_im_v,
    const void *normals_v, const void *dipoles_re_v, const void *dipoles_im_v,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out_re, double *out_im
) {
    const double *charges_re = (const double *)charges_re_v;
    const double *charges_im = (const double *)charges_im_v;
    const double *normals = (const double *)normals_v;
    const double *dipoles_re = (const double *)dipoles_re_v;
    const double *dipoles_im = (const double *)dipoles_im_v;
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    int has_dip = (normals != NULL && dipoles_re != NULL);
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double jl_r[MAX_P_STACK + 4];
        double jl_R[MAX_P_STACK + 4];
        double yl_R[MAX_P_STACK + 4];

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;
            spherical_jn_all(wavenumber * r, order, jl_r);

            double acc_re = 0.0, acc_im = 0.0;
            int p_src = has_dip ? (order + 1) : order;

            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double R = sqrt(vx * vx + vy * vy + vz * vz);
                double inv_R = 1.0 / R;
                double vhx = vx * inv_R, vhy = vy * inv_R, vhz = vz * inv_R;
                double t = uhx * vhx + uhy * vhy + uhz * vhz;

                double Z = wavenumber * R;
                spherical_jn_all(Z, p_src, jl_R);
                spherical_yn_all(Z, p_src, yl_R);

                double p_m2 = 1.0, p_m1 = t, pp_m1 = 0.0;
                double sm_re = jl_r[0] * jl_R[0];
                double sm_im = jl_r[0] * yl_R[0];
                double sd_re = 0.0, sd_im = 0.0;
                double nv = 0.0, nu_perp = 0.0;

                if (has_dip) {
                    double nx = normals[3 * j + 0];
                    double ny = normals[3 * j + 1];
                    double nz = normals[3 * j + 2];
                    nv = nx * vhx + ny * vhy + nz * vhz;
                    double nu = nx * uhx + ny * uhy + nz * uhz;
                    nu_perp = (nu - t * nv) * inv_R;
                    sd_re = jl_r[0] * (-wavenumber * jl_R[1]) * nv;
                    sd_im = jl_r[0] * (-wavenumber * yl_R[1]) * nv;
                }

                for (int l = 1; l <= order; ++l) {
                    double pl = (l == 1) ? t : (((double)(2 * l - 1) * t * p_m1
                                - (double)(l - 1) * p_m2) / (double)l);
                    double fac = (double)(2 * l + 1) * jl_r[l];
                    sm_re += fac * jl_R[l] * pl;
                    sm_im += fac * yl_R[l] * pl;
                    if (has_dip) {
                        double ppl = (l == 1) ? 1.0 : (t * pp_m1 + (double)l * p_m1);
                        double dhr = ((double)l * inv_R) * jl_R[l]
                            - wavenumber * jl_R[l + 1];
                        double dhi = ((double)l * inv_R) * yl_R[l]
                            - wavenumber * yl_R[l + 1];
                        sd_re += fac * (dhr * nv * pl + jl_R[l] * nu_perp * ppl);
                        sd_im += fac * (dhi * nv * pl + yl_R[l] * nu_perp * ppl);
                        pp_m1 = ppl;
                    }
                    if (l >= 2) {
                        p_m2 = p_m1;
                        p_m1 = pl;
                    }
                }
                /* Multiply sum by (i * k / 4pi) => (-k/4pi * im, +k/4pi * re) */
                if (charges_re != NULL) {
                    double qr = charges_re[j];
                    double qi = (charges_im != NULL) ? charges_im[j] : 0.0;
                    acc_re += qr * (-sm_im) - qi * sm_re;
                    acc_im += qr * sm_re + qi * (-sm_im);
                }
                if (has_dip) {
                    double dr = dipoles_re[j];
                    double di = (dipoles_im != NULL) ? dipoles_im[j] : 0.0;
                    acc_re += dr * (-sd_im) - di * sd_re;
                    acc_im += dr * sd_re + di * (-sd_im);
                }
            }
            double pref = wavenumber * INV_4PI;
            out_re[it] = pref * acc_re;
            out_im[it] = pref * acc_im;
        }
    }
}

/* =========================================================================
 * 5. Target-Specific O(p): 3D Modified Biharmonic (Laplace - Yukawa) / k^2
 * ========================================================================= */
void ts_modified_biharmonic_3d(
    int n_balls, int order, double kappa,
    const double *centers,
    const double *sources, const void *charges_v,
    const void *normals_v, const void *dipoles_v,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    const double *charges = (const double *)charges_v;
    const double *normals = (const double *)normals_v;
    const double *dipoles = (const double *)dipoles_v;
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    int has_dip = (normals != NULL && dipoles != NULL);
    double inv_k2 = 1.0 / (kappa * kappa);
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double r_rat[MAX_P_STACK + 4];
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r2 = ux * ux + uy * uy + uz * uz;
            double r = sqrt(r2);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;
            double i0_bar = 1.0;
            yukawa_target_ratios(kappa * r, order, r_rat, &i0_bar);

            double acc = 0.0;
            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double R2 = vx * vx + vy * vy + vz * vz;
                double invR2 = 1.0 / R2;
                double R = sqrt(R2);
                double invR = 1.0 / R;
                double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
                double t = uhx * vhx + uhy * vhy + uhz * vhz;
                double alpha = (ux * vx + uy * vy + uz * vz) * invR2;
                double rho2 = r2 * invR2;

                double Z = kappa * R;
                double inv_Z = 1.0 / Z;
                double w_l = i0_bar * inv_Z * exp(-kappa * (R - r));
                double q_curr = 1.0 + inv_Z;

                /* Laplace part */
                double sm2 = 1.0, sm1 = alpha;
                double lap_m = (order >= 1) ? (1.0 + alpha) : 1.0;
                double d_curr = 1.0;
                double lap_du = (order >= 1) ? 1.0 : 0.0;
                double lap_dv = 1.0;
                if (has_dip && order >= 1) {
                    double d2 = 3.0 * alpha;
                    lap_dv += d2;
                    d_curr = d2;
                }

                /* Yukawa part */
                double p_m2 = 1.0, p_m1 = t, pp_m1 = 0.0;
                double yuk_m = w_l;
                double yuk_d = 0.0;
                double nv_hat = 0.0, nu_perp = 0.0;
                double nu = 0.0, nv = 0.0;
                if (has_dip) {
                    double nx = normals[3 * j + 0];
                    double ny = normals[3 * j + 1];
                    double nz = normals[3 * j + 2];
                    nu = nx * ux + ny * uy + nz * uz;
                    nv = nx * vx + ny * vy + nz * vz;
                    nv_hat = nv * invR;
                    nu_perp = (nx * uhx + ny * uhy + nz * uhz - t * nv_hat) * invR;
                    yuk_d = w_l * (-kappa * q_curr) * nv_hat;
                }

                for (int l = 1; l <= order; ++l) {
                    double pl = (l == 1) ? t : (((double)(2 * l - 1) * t * p_m1
                                - (double)(l - 1) * p_m2) / (double)l);
                    w_l *= r_rat[l] * q_curr;
                    double q_next = (double)(2 * l + 1) * inv_Z + 1.0 / q_curr;
                    double term = (double)(2 * l + 1) * w_l;
                    yuk_m += term * pl;

                    if (l >= 2) {
                        double sl = ((double)(2 * l - 1) * alpha * sm1
                                   - (double)(l - 1) * rho2 * sm2) / (double)l;
                        lap_m += sl;
                        if (has_dip) {
                            lap_du += d_curr;
                            double d_next = alpha * d_curr + (double)(l + 1) * sl;
                            lap_dv += d_next;
                            d_curr = d_next;
                        }
                        sm2 = sm1;
                        sm1 = sl;
                    }
                    if (has_dip) {
                        double ppl = (l == 1) ? 1.0 : (t * pp_m1 + (double)l * p_m1);
                        double rad = ((double)l * invR - kappa * q_next) * nv_hat;
                        yuk_d += term * (rad * pl + nu_perp * ppl);
                        pp_m1 = ppl;
                    }
                    if (l >= 2) {
                        p_m2 = p_m1;
                        p_m1 = pl;
                    }
                    q_curr = q_next;
                }

                double mono = (charges != NULL)
                    ? (charges[j] * (invR * lap_m - kappa * yuk_m))
                    : 0.0;
                double dip = 0.0;
                if (has_dip) {
                    double lap_dip = (invR * invR2) * (lap_du * nu - lap_dv * nv);
                    dip = dipoles[j] * (lap_dip - kappa * yuk_d);
                }
                acc += mono + dip;
            }
            out[it] = (INV_4PI * inv_k2) * acc;
        }
    }
}

/* =========================================================================
 * 8. Target-Specific O(p): Automatic Formula-Free Piecewise-Chebyshev Table
 *    (Scalar monopole + optional normal dipole, ZERO quadrature at runtime!)
 * ========================================================================= */
void ts_auto_zonal_scalar_3d(
    int n_balls, int order, int n_panels, int n_r, int n_R, double r_max,
    const double *panel_edges,
    const double *coeffs, const double *dcoeffs_dR,
    const double *centers,
    const double *sources, const void *charges_v,
    const void *normals_v, const void *dipoles_v,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    const double *charges = (const double *)charges_v;
    const double *normals = (const double *)normals_v;
    const double *dipoles = (const double *)dipoles_v;
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    int has_dip = (normals != NULL && dipoles != NULL && dcoeffs_dR != NULL);
    int n_l = order + 1;
    int stride_l = n_r * n_R;
    int stride_k = n_l * stride_l;
    int a_stride_k = n_l * n_R;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double *A_tab = (double *)malloc(
            (size_t)(n_panels * a_stride_k) * sizeof(double)
        );
        double *dA_tab = has_dip
            ? (double *)malloc((size_t)(n_panels * a_stride_k) * sizeof(double))
            : NULL;
        double *Tr = (double *)malloc((size_t)n_r * sizeof(double));
        double *TR = (double *)malloc((size_t)n_R * sizeof(double));

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;

            /* Evaluate Chebyshev basis T_a(2*r/r_max - 1) ONCE for this target */
            double xr = (2.0 * r / r_max) - 1.0;
            Tr[0] = 1.0;
            if (n_r > 1) Tr[1] = xr;
            for (int a = 2; a < n_r; ++a) {
                Tr[a] = 2.0 * xr * Tr[a - 1] - Tr[a - 2];
            }

            /* Contract C[k, l, a, b] along a -> A_tab[k, l, b] ONCE per target */
            for (int k = 0; k < n_panels; ++k) {
                for (int l = 0; l < n_l; ++l) {
                    const double *c_ptr = coeffs + k * stride_k + l * stride_l;
                    double *a_ptr = A_tab + k * a_stride_k + l * n_R;
                    for (int bb = 0; bb < n_R; ++bb) {
                        double s = 0.0;
                        for (int a = 0; a < n_r; ++a) {
                            s += c_ptr[a * n_R + bb] * Tr[a];
                        }
                        a_ptr[bb] = s;
                    }
                    if (has_dip) {
                        const double *dc_ptr = (
                            dcoeffs_dR + k * stride_k + l * stride_l
                        );
                        double *da_ptr = dA_tab + k * a_stride_k + l * n_R;
                        for (int bb = 0; bb < n_R; ++bb) {
                            double s = 0.0;
                            for (int a = 0; a < n_r; ++a) {
                                s += dc_ptr[a * n_R + bb] * Tr[a];
                            }
                            da_ptr[bb] = s;
                        }
                    }
                }
            }

            double acc = 0.0;
            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double R = sqrt(vx * vx + vy * vy + vz * vz);
                double invR = 1.0 / R;
                double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
                double t = uhx * vhx + uhy * vhy + uhz * vhz;

                /* Locate panel via binary search */
                int lo = 0, hi = n_panels - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (R > panel_edges[2 * mid + 1]) lo = mid + 1;
                    else hi = mid;
                }
                double Ra = panel_edges[2 * lo + 0];
                double Rb = panel_edges[2 * lo + 1];
                double xR = (2.0 * R - (Ra + Rb)) / (Rb - Ra);
                TR[0] = 1.0;
                if (n_R > 1) TR[1] = xR;
                for (int bb = 2; bb < n_R; ++bb) {
                    TR[bb] = 2.0 * xR * TR[bb - 1] - TR[bb - 2];
                }

                const double *a_panel = A_tab + lo * a_stride_k;
                const double *da_panel = has_dip ? (dA_tab + lo * a_stride_k) : NULL;

                double p_m2 = 1.0, p_m1 = t, pp_m1 = 0.0;
                double sum_m = 0.0, sum_d = 0.0;
                double nv = 0.0, nu_perp = 0.0;
                if (has_dip) {
                    double nx = normals[3 * j + 0];
                    double ny = normals[3 * j + 1];
                    double nz = normals[3 * j + 2];
                    nv = nx * vhx + ny * vhy + nz * vhz;
                    nu_perp = (nx * uhx + ny * uhy + nz * uhz - t * nv) * invR;
                }

                for (int l = 0; l < n_l; ++l) {
                    double pl;
                    if (l == 0) pl = 1.0;
                    else if (l == 1) pl = t;
                    else {
                        pl = ((double)(2 * l - 1) * t * p_m1
                            - (double)(l - 1) * p_m2) / (double)l;
                    }
                    const double *a_row = a_panel + l * n_R;
                    double gl = 0.0;
                    for (int bb = 0; bb < n_R; ++bb) gl += a_row[bb] * TR[bb];
                    sum_m += gl * pl;

                    if (has_dip) {
                        double ppl;
                        if (l == 0) ppl = 0.0;
                        else if (l == 1) ppl = 1.0;
                        else ppl = t * pp_m1 + (double)l * p_m1;
                        const double *da_row = da_panel + l * n_R;
                        double dgl = 0.0;
                        for (int bb = 0; bb < n_R; ++bb) dgl += da_row[bb] * TR[bb];
                        sum_d += dgl * nv * pl + gl * nu_perp * ppl;
                        pp_m1 = ppl;
                    }
                    if (l >= 2) {
                        p_m2 = p_m1;
                        p_m1 = pl;
                    }
                }
                double mono = (charges != NULL) ? (charges[j] * sum_m) : 0.0;
                double dip = has_dip ? (dipoles[j] * sum_d) : 0.0;
                acc += mono + dip;
            }
            out[it] = acc;
        }
        free(A_tab);
        free(dA_tab);
        free(Tr);
        free(TR);
    }
}

/* =========================================================================
 * 9. Target-Specific O(p): Automatic Formula-Free 3x3 Vector 5-Invariant
 * ========================================================================= */
void ts_auto_zonal_vector_3d(
    int n_balls, int order, int n_panels, int n_r, int n_R, double r_max,
    const double *panel_edges,
    const double *coeffs, /* shape (5, K, p+1, n_r, n_R) */
    const double *centers,
    const double *sources, const double *forces,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    int n_l = order + 1;
    int stride_l = n_r * n_R;
    int stride_k = n_l * stride_l;
    int stride_inv = n_panels * stride_k;
    int a_stride_k = n_l * n_R;
    int a_stride_inv = n_panels * a_stride_k;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double *A_tab = (double *)malloc(
            (size_t)(5 * a_stride_inv) * sizeof(double)
        );
        double *Tr = (double *)malloc((size_t)n_r * sizeof(double));
        double *TR = (double *)malloc((size_t)n_R * sizeof(double));

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;

            double xr = (2.0 * r / r_max) - 1.0;
            Tr[0] = 1.0;
            if (n_r > 1) Tr[1] = xr;
            for (int a = 2; a < n_r; ++a) Tr[a] = 2.0 * xr * Tr[a - 1] - Tr[a - 2];

            for (int inv = 0; inv < 5; ++inv) {
                for (int k = 0; k < n_panels; ++k) {
                    for (int l = 0; l < n_l; ++l) {
                        const double *c_ptr = (
                            coeffs + inv * stride_inv + k * stride_k
                            + l * stride_l
                        );
                        double *a_ptr = (
                            A_tab + inv * a_stride_inv + k * a_stride_k
                            + l * n_R
                        );
                        for (int bb = 0; bb < n_R; ++bb) {
                            double s = 0.0;
                            for (int a = 0; a < n_r; ++a) {
                                s += c_ptr[a * n_R + bb] * Tr[a];
                            }
                            a_ptr[bb] = s;
                        }
                    }
                }
            }

            double ox = 0.0, oy = 0.0, oz = 0.0;
            for (int j = s0; j < s1; ++j) {
                double vx = sources[3 * j + 0] - cx;
                double vy = sources[3 * j + 1] - cy;
                double vz = sources[3 * j + 2] - cz;
                double fx = forces[3 * j + 0];
                double fy = forces[3 * j + 1];
                double fz = forces[3 * j + 2];
                double R = sqrt(vx * vx + vy * vy + vz * vz);
                double invR = 1.0 / R;
                double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
                double t = uhx * vhx + uhy * vhy + uhz * vhz;

                int lo = 0, hi = n_panels - 1;
                while (lo < hi) {
                    int mid = (lo + hi) >> 1;
                    if (R > panel_edges[2 * mid + 1]) lo = mid + 1;
                    else hi = mid;
                }
                double Ra = panel_edges[2 * lo + 0];
                double Rb = panel_edges[2 * lo + 1];
                double xR = (2.0 * R - (Ra + Rb)) / (Rb - Ra);
                TR[0] = 1.0;
                if (n_R > 1) TR[1] = xR;
                for (int bb = 2; bb < n_R; ++bb) {
                    TR[bb] = 2.0 * xR * TR[bb - 1] - TR[bb - 2];
                }

                double p_m2 = 1.0, p_m1 = t;
                double al[5] = {0.0, 0.0, 0.0, 0.0, 0.0};
                for (int l = 0; l < n_l; ++l) {
                    double pl;
                    if (l == 0) pl = 1.0;
                    else if (l == 1) pl = t;
                    else {
                        pl = (
                            (double)(2 * l - 1) * t * p_m1
                            - (double)(l - 1) * p_m2
                        ) / (double)l;
                    }
                    for (int inv = 0; inv < 5; ++inv) {
                        const double *row = (
                            A_tab + inv * a_stride_inv
                            + lo * a_stride_k + l * n_R
                        );
                        double gl = 0.0;
                        for (int bb = 0; bb < n_R; ++bb) gl += row[bb] * TR[bb];
                        al[inv] += gl * pl;
                    }
                    if (l >= 2) { p_m2 = p_m1; p_m1 = pl; }
                }
                double uf = uhx * fx + uhy * fy + uhz * fz;
                double vf = vhx * fx + vhy * fy + vhz * fz;
                /* K = a0 I + a1 u u^T + a2 v v^T + a3 u v^T + a4 v u^T */
                double cu = al[1] * uf + al[3] * vf;
                double cv = al[4] * uf + al[2] * vf;
                ox += al[0] * fx + cu * uhx + cv * vhx;
                oy += al[0] * fy + cu * uhy + cv * vhy;
                oz += al[0] * fz + cu * uhz + cv * vhz;
            }
            out[3 * it + 0] = ox;
            out[3 * it + 1] = oy;
            out[3 * it + 2] = oz;
        }
        free(A_tab);
        free(Tr);
        free(TR);
    }
}

/* =========================================================================
 * SHARED-BALL O(p^2) ORTHONORMAL SPHERE LOCAL EXPANSION BASELINES
 * ========================================================================= */

/* 1. Shared-Ball O(p^2): Laplace & Anisotropic Diffusion */
void sb_laplace_3d(
    int n_balls, int order,
    const double *centers,
    const double *sources, const void *charges_v,
    const void *normals_v, const void *dipoles_v,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    const void *aniso_mat_v, double prefactor,
    int n_threads, double *out
) {
    const double *charges = (const double *)charges_v;
    const double *normals = (const double *)normals_v;
    const double *dipoles = (const double *)dipoles_v;
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    const double *aniso_mat = (const double *)aniso_mat_v;
    int has_dip = (normals != NULL && dipoles != NULL);
    int use_aniso = (aniso_mat != NULL);
    double m00 = 1.0, m01 = 0.0, m02 = 0.0;
    double m10 = 0.0, m11 = 1.0, m12 = 0.0;
    double m20 = 0.0, m21 = 0.0, m22 = 1.0;
    if (use_aniso) {
        m00 = aniso_mat[0]; m01 = aniso_mat[1]; m02 = aniso_mat[2];
        m10 = aniso_mat[3]; m11 = aniso_mat[4]; m12 = aniso_mat[5];
        m20 = aniso_mat[6]; m21 = aniso_mat[7]; m22 = aniso_mat[8];
    }
    int n_modes = (order + 1) * (order + 1);
    int stride = order + 1;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double *L = (double *)calloc((size_t)n_modes, sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;

        /* P2L: O(N_s * p^2) */
        for (int j = s0; j < s1; ++j) {
            double vx0 = sources[3 * j + 0] - cx;
            double vy0 = sources[3 * j + 1] - cy;
            double vz0 = sources[3 * j + 2] - cz;
            double vx = use_aniso ? (m00 * vx0 + m01 * vy0 + m02 * vz0) : vx0;
            double vy = use_aniso ? (m10 * vx0 + m11 * vy0 + m12 * vz0) : vy0;
            double vz = use_aniso ? (m20 * vx0 + m21 * vy0 + m22 * vz0) : vz0;
            double R2 = vx * vx + vy * vy + vz * vz;
            double invR2 = 1.0 / R2;
            double invR = sqrt(invR2);
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;

            /* Evaluate unit-sphere harmonics Phi(v_hat) to stay O(1) */
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            double qj = (charges != NULL) ? charges[j] : 0.0;
            double dj = has_dip ? dipoles[j] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0;
            if (has_dip) {
                double nx0 = normals[3 * j + 0];
                double ny0 = normals[3 * j + 1];
                double nz0 = normals[3 * j + 2];
                nx = use_aniso ? (m00 * nx0 + m01 * ny0 + m02 * nz0) : nx0;
                ny = use_aniso ? (m10 * nx0 + m11 * ny0 + m12 * nz0) : ny0;
                nz = use_aniso ? (m20 * nx0 + m21 * ny0 + m22 * nz0) : nz0;
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
            }
            /* R^{-l-1} * Phi(v_hat) = R^{-(2l+1)} * Phi(v) */
            double invR_lp1 = invR;
            for (int l = 0; l <= order; ++l) {
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                double invR_lp2 = invR_lp1 * invR;
                for (int idx = i0; idx < i1; ++idx) {
                    double contrib = qj * invR_lp1 * phi[idx];
                    if (has_dip) {
                        /* grad_v(R^{-(2l+1)} Phi(v)) */
                        double n_grad = nx * gx[idx] + ny * gy[idx] + nz * gz[idx];
                        double d_val = invR_lp2 * (
                            n_grad - (double)(2 * l + 1) * nv_hat * phi[idx]
                        );
                        contrib += dj * d_val;
                    }
                    L[idx] += contrib;
                }
                invR_lp1 = invR_lp2;
            }
        }

        /* L2P: O(M * p^2) */
        for (int it = t0; it < t1; ++it) {
            double ux0 = targets[3 * it + 0] - cx;
            double uy0 = targets[3 * it + 1] - cy;
            double uz0 = targets[3 * it + 2] - cz;
            double ux = use_aniso ? (m00 * ux0 + m01 * uy0 + m02 * uz0) : ux0;
            double uy = use_aniso ? (m10 * ux0 + m11 * uy0 + m12 * uz0) : uy0;
            double uz = use_aniso ? (m20 * ux0 + m21 * uy0 + m22 * uz0) : uz0;
            eval_solid_harmonics(ux, uy, uz, order, ar, ai, phi, NULL, NULL, NULL);
            double acc = 0.0;
            for (int idx = 0; idx < n_modes; ++idx) {
                acc += phi[idx] * L[idx];
            }
            out[it] = prefactor * acc;
        }

        free(L); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
    }
}

/* 2. Shared-Ball O(p^2): Yukawa & Advection-Diffusion */
void sb_yukawa_3d(
    int n_balls, int order, double kappa,
    const double *centers,
    const double *sources, const void *charges_v,
    const void *normals_v, const void *dipoles_v,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    const void *drift_v,
    int n_threads, double *out
) {
    const double *charges = (const double *)charges_v;
    const double *normals = (const double *)normals_v;
    const double *dipoles = (const double *)dipoles_v;
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    const double *drift = (const double *)drift_v;
    int has_dip = (normals != NULL && dipoles != NULL);
    int has_drift = (drift != NULL);
    double bx = has_drift ? drift[0] : 0.0;
    double by = has_drift ? drift[1] : 0.0;
    double bz = has_drift ? drift[2] : 0.0;
    int n_modes = (order + 1) * (order + 1);
    int stride = order + 1;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        /* Choose ball scaling radius r_ref from max target radius */
        double r_ref = 0.0;
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            if (r > r_ref) r_ref = r;
        }
        if (r_ref < 1e-6) r_ref = 0.25;

        double r_rat_ref[MAX_P_STACK + 4];
        double i0_bar_ref = 1.0;
        yukawa_target_ratios(kappa * r_ref, order, r_rat_ref, &i0_bar_ref);

        double *L = (double *)calloc((size_t)n_modes, sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;

        /* P2L: L[l,m] accumulates (2l+1) * (i_l(k r_ref) * k_l(k R)) * Phi(v_hat) */
        for (int j = s0; j < s1; ++j) {
            double vx = sources[3 * j + 0] - cx;
            double vy = sources[3 * j + 1] - cy;
            double vz = sources[3 * j + 2] - cz;
            double R = sqrt(vx * vx + vy * vy + vz * vz);
            double invR = 1.0 / R;
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            double gauge_v = has_drift ? exp(-(bx * vx + by * vy + bz * vz)) : 1.0;
            double qj = (charges != NULL) ? charges[j] : 0.0;
            double dj = has_dip ? dipoles[j] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0, bn = 0.0;
            if (has_dip) {
                nx = normals[3 * j + 0];
                ny = normals[3 * j + 1];
                nz = normals[3 * j + 2];
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
                bn = has_drift ? (bx * nx + by * ny + bz * nz) : 0.0;
            }

            double Z = kappa * R;
            double inv_Z = 1.0 / Z;
            double w_l = i0_bar_ref * inv_Z * exp(-kappa * (R - r_ref));
            double q_curr = 1.0 + inv_Z;

            for (int l = 0; l <= order; ++l) {
                if (l > 0) {
                    w_l *= r_rat_ref[l] * q_curr;
                    q_curr = (double)(2 * l + 1) * inv_Z + 1.0 / q_curr;
                }
                double c_l = (double)(2 * l + 1) * w_l * gauge_v;
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                for (int idx = i0; idx < i1; ++idx) {
                    double contrib = qj * c_l * phi[idx];
                    if (has_dip) {
                        /* grad_v(k_l(kR) Phi(v_hat)) */
                        double n_grad = nx * gx[idx] + ny * gy[idx] + nz * gz[idx];
                        double d_val = c_l * (
                            (-kappa * q_curr * nv_hat - bn) * phi[idx]
                            + invR * n_grad
                        );
                        contrib += dj * d_val;
                    }
                    L[idx] += contrib;
                }
            }
        }

        /* L2P: O(M * p^2) */
        double r_rat_u[MAX_P_STACK + 4];
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;
            double gauge_u = has_drift ? exp(bx * ux + by * uy + bz * uz) : 1.0;

            double i0_bar_u = 1.0;
            yukawa_target_ratios(kappa * r, order, r_rat_u, &i0_bar_u);
            if (r > 1e-15) {
                eval_solid_harmonics(
                    uhx, uhy, uhz, order, ar, ai, phi, NULL, NULL, NULL
                );
            } else {
                phi[0] = 1.0;
                for (int idx = 1; idx < n_modes; ++idx) phi[idx] = 0.0;
            }

            /* Ratio i_l(k r) / i_l(k r_ref) */
            double sc = (i0_bar_u / i0_bar_ref) * exp(kappa * (r - r_ref));
            double acc = sc * phi[0] * L[0];
            for (int l = 1; l <= order; ++l) {
                sc *= (r_rat_ref[l] > 0.0) ? (r_rat_u[l] / r_rat_ref[l]) : 0.0;
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                double s_l = 0.0;
                for (int idx = i0; idx < i1; ++idx) s_l += phi[idx] * L[idx];
                acc += sc * s_l;
            }
            out[it] = (kappa * INV_4PI) * gauge_u * acc;
        }

        free(L); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
    }
}

/* 3. Shared-Ball O(p^2): 3D Helmholtz (complex) */
void sb_helmholtz_3d(
    int n_balls, int order, double wavenumber,
    const double *centers,
    const double *sources, const void *charges_re_v, const void *charges_im_v,
    const void *normals_v, const void *dipoles_re_v, const void *dipoles_im_v,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out_re, double *out_im
) {
    const double *charges_re = (const double *)charges_re_v;
    const double *charges_im = (const double *)charges_im_v;
    const double *normals = (const double *)normals_v;
    const double *dipoles_re = (const double *)dipoles_re_v;
    const double *dipoles_im = (const double *)dipoles_im_v;
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    int has_dip = (normals != NULL && dipoles_re != NULL);
    int n_modes = (order + 1) * (order + 1);
    int stride = order + 1;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        double r_ref = 0.0;
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            if (r > r_ref) r_ref = r;
        }
        if (r_ref < 1e-6) r_ref = 0.25;

        double scale_l[MAX_P_STACK + 4];
        scale_l[0] = 1.0;
        double kr_ref = wavenumber * r_ref;
        for (int l = 1; l <= order; ++l) {
            scale_l[l] = scale_l[l - 1] * kr_ref / (double)(2 * l + 1);
        }

        double *L_re = (double *)calloc((size_t)n_modes, sizeof(double));
        double *L_im = (double *)calloc((size_t)n_modes, sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;

        double jl_R[MAX_P_STACK + 4], yl_R[MAX_P_STACK + 4];
        int p_src = has_dip ? (order + 1) : order;

        for (int j = s0; j < s1; ++j) {
            double vx = sources[3 * j + 0] - cx;
            double vy = sources[3 * j + 1] - cy;
            double vz = sources[3 * j + 2] - cz;
            double R = sqrt(vx * vx + vy * vy + vz * vz);
            double invR = 1.0 / R;
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            double Z = wavenumber * R;
            spherical_jn_all(Z, p_src, jl_R);
            spherical_yn_all(Z, p_src, yl_R);

            double qr = (charges_re != NULL) ? charges_re[j] : 0.0;
            double qi = (charges_im != NULL) ? charges_im[j] : 0.0;
            double dr = has_dip ? dipoles_re[j] : 0.0;
            double di = (has_dip && dipoles_im != NULL) ? dipoles_im[j] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0;
            if (has_dip) {
                nx = normals[3 * j + 0];
                ny = normals[3 * j + 1];
                nz = normals[3 * j + 2];
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
            }

            for (int l = 0; l <= order; ++l) {
                double fac = (double)(2 * l + 1) * scale_l[l];
                double hr = fac * jl_R[l];
                double hi = fac * yl_R[l];
                double dhr = has_dip ? (-wavenumber * fac * jl_R[l + 1]) : 0.0;
                double dhi = has_dip ? (-wavenumber * fac * yl_R[l + 1]) : 0.0;
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                for (int idx = i0; idx < i1; ++idx) {
                    double vr = hr * phi[idx];
                    double vi = hi * phi[idx];
                    double cr = qr * vr - qi * vi;
                    double ci = qr * vi + qi * vr;
                    if (has_dip) {
                        double n_grad = nx * gx[idx] + ny * gy[idx] + nz * gz[idx];
                        double dvr = dhr * nv_hat * phi[idx] + hr * invR * n_grad;
                        double dvi = dhi * nv_hat * phi[idx] + hi * invR * n_grad;
                        cr += dr * dvr - di * dvi;
                        ci += dr * dvi + di * dvr;
                    }
                    L_re[idx] += cr;
                    L_im[idx] += ci;
                }
            }
        }

        double jl_r[MAX_P_STACK + 4];
        double pref = wavenumber * INV_4PI;
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            double uhx = ux * inv_r, uhy = uy * inv_r, uhz = uz * inv_r;
            spherical_jn_all(wavenumber * r, order, jl_r);
            if (r > 1e-15) {
                eval_solid_harmonics(
                    uhx, uhy, uhz, order, ar, ai, phi, NULL, NULL, NULL
                );
            } else {
                phi[0] = 1.0;
                for (int idx = 1; idx < n_modes; ++idx) phi[idx] = 0.0;
            }
            double sm_re = 0.0, sm_im = 0.0;
            for (int l = 0; l <= order; ++l) {
                double sc = jl_r[l] / scale_l[l];
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                double lr = 0.0, li = 0.0;
                for (int idx = i0; idx < i1; ++idx) {
                    lr += phi[idx] * L_re[idx];
                    li += phi[idx] * L_im[idx];
                }
                sm_re += sc * lr;
                sm_im += sc * li;
            }
            /* Multiply by i * k / 4pi */
            out_re[it] = pref * (-sm_im);
            out_im[it] = pref * sm_re;
        }

        free(L_re); free(L_im); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
    }
}

/* 4. Shared-Ball O(p^2): 3D Biharmonic (2-mode Almansi expansion) */
void sb_biharmonic_3d(
    int n_balls, int order,
    const double *centers,
    const double *sources, const void *charges_v,
    const void *normals_v, const void *dipoles_v,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    const double *charges = (const double *)charges_v;
    const double *normals = (const double *)normals_v;
    const double *dipoles = (const double *)dipoles_v;
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    int has_dip = (normals != NULL && dipoles != NULL);
    int n_modes = (order + 1) * (order + 1);
    int stride = order + 1;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        /* L1: coeff of r^2 Phi_{lm}(u) (factor R^{-(2l+1)}/(2l+3))
           L2: coeff of Phi_{lm}(u)     (factor -R^{-(2l-1)}/(2l-1)) */
        double *L1 = (double *)calloc((size_t)n_modes, sizeof(double));
        double *L2 = (double *)calloc((size_t)n_modes, sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;

        for (int j = s0; j < s1; ++j) {
            double vx = sources[3 * j + 0] - cx;
            double vy = sources[3 * j + 1] - cy;
            double vz = sources[3 * j + 2] - cz;
            double R = sqrt(vx * vx + vy * vy + vz * vz);
            double invR = 1.0 / R;
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            double qj = (charges != NULL) ? charges[j] : 0.0;
            double dj = has_dip ? dipoles[j] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0;
            if (has_dip) {
                nx = normals[3 * j + 0];
                ny = normals[3 * j + 1];
                nz = normals[3 * j + 2];
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
            }

            double invR_lp1 = invR;
            double invR_lm1 = R;
            for (int l = 0; l <= order; ++l) {
                double c_hi = 1.0 / (double)(2 * l + 3);
                double c_lo = -1.0 / (double)(2 * l - 1);
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                for (int idx = i0; idx < i1; ++idx) {
                    double p_val = phi[idx];
                    double v1 = qj * invR_lp1 * p_val;
                    double v2 = qj * invR_lm1 * p_val;
                    if (has_dip) {
                        double n_grad = nx * gx[idx] + ny * gy[idx] + nz * gz[idx];
                        v1 += dj * (invR_lp1 * invR) * (
                            n_grad - (double)(2 * l + 1) * nv_hat * p_val
                        );
                        v2 += dj * (invR_lm1 * invR) * (
                            n_grad - (double)(2 * l - 1) * nv_hat * p_val
                        );
                    }
                    L1[idx] += c_hi * v1;
                    L2[idx] += c_lo * v2;
                }
                invR_lm1 *= invR;
                invR_lp1 *= invR;
            }
        }

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r2 = ux * ux + uy * uy + uz * uz;
            eval_solid_harmonics(ux, uy, uz, order, ar, ai, phi, NULL, NULL, NULL);
            double s1_acc = 0.0, s2_acc = 0.0;
            for (int idx = 0; idx < n_modes; ++idx) {
                s1_acc += phi[idx] * L1[idx];
                s2_acc += phi[idx] * L2[idx];
            }
            out[it] = -INV_8PI * (r2 * s1_acc + s2_acc);
        }

        free(L1); free(L2); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
    }
}

/* 5. Shared-Ball O(p^2): 3D Stokeslet & 3D Navier Kelvinlet (3x3)
 *    Exact P2L + L2P matching ts_elasticity_3d to machine precision! */
void sb_elasticity_3d(
    int n_balls, int order, double c1, double c2,
    const double *centers,
    const double *sources, const double *forces,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    int p2 = order + 2;
    int n_modes_p = (order + 1) * (order + 1);
    int n_modes_p2 = (p2 + 1) * (p2 + 1);
    int stride = p2 + 1;
    double c12 = c1 + c2;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        /* MA[3 * idx + comp] for l <= p, MB[3 * idx + comp] for 2 <= l <= p+2 */
        double *MA = (double *)calloc((size_t)(3 * n_modes_p), sizeof(double));
        double *MA_sc = (double *)calloc((size_t)(3 * n_modes_p), sizeof(double));
        double *MB_sc = (double *)calloc((size_t)(3 * n_modes_p2), sizeof(double));

        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *gx = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *gy = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *gz = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hxx = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hxy = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hxz = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hyy = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hyz = (double *)malloc((size_t)n_modes_p2 * sizeof(double));
        double *hzz = (double *)malloc((size_t)n_modes_p2 * sizeof(double));

        /* P2L: O(N_s * p^2) */
        for (int j = s0; j < s1; ++j) {
            double vx = sources[3 * j + 0] - cx;
            double vy = sources[3 * j + 1] - cy;
            double vz = sources[3 * j + 2] - cz;
            double fx = forces[3 * j + 0];
            double fy = forces[3 * j + 1];
            double fz = forces[3 * j + 2];
            double R = sqrt(vx * vx + vy * vy + vz * vz);
            double invR = 1.0 / R;
            eval_solid_harmonics(
                vx * invR, vy * invR, vz * invR, p2,
                ar, ai, phi, NULL, NULL, NULL
            );

            double invR_lp1 = invR;
            double invR_lm1 = R;
            for (int l = 0; l <= p2; ++l) {
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                if (l <= order) {
                    double w_sc = invR_lp1 / (double)(2 * l + 3);
                    for (int idx = i0; idx < i1; ++idx) {
                        double pval = phi[idx];
                        double a = invR_lp1 * pval;
                        double asc = w_sc * pval;
                        MA[3 * idx + 0] += a * fx;
                        MA[3 * idx + 1] += a * fy;
                        MA[3 * idx + 2] += a * fz;
                        MA_sc[3 * idx + 0] += asc * fx;
                        MA_sc[3 * idx + 1] += asc * fy;
                        MA_sc[3 * idx + 2] += asc * fz;
                    }
                }
                if (l >= 2) {
                    double w_b = invR_lm1 / (double)(2 * l - 1);
                    for (int idx = i0; idx < i1; ++idx) {
                        double bval = w_b * phi[idx];
                        MB_sc[3 * idx + 0] += bval * fx;
                        MB_sc[3 * idx + 1] += bval * fy;
                        MB_sc[3 * idx + 2] += bval * fz;
                    }
                }
                invR_lm1 *= invR;
                invR_lp1 *= invR;
            }
        }

        /* L2P: O(M * p^2) */
        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r2 = ux * ux + uy * uy + uz * uz;

            eval_solid_harmonics_hess(
                ux, uy, uz, p2, ar, ai, phi, gx, gy, gz,
                hxx, hxy, hxz, hyy, hyz, hzz
            );

            double Fx = 0.0, Fy = 0.0, Fz = 0.0;
            double psi[3] = {0.0, 0.0, 0.0};
            double gpsi[3][3] = {{0.0}};
            double h_r2_sum[3] = {0.0, 0.0, 0.0};
            double h_chi_sum[3] = {0.0, 0.0, 0.0};

            for (int idx = 0; idx < n_modes_p; ++idx) {
                double pval = phi[idx];
                Fx += pval * MA[3 * idx + 0];
                Fy += pval * MA[3 * idx + 1];
                Fz += pval * MA[3 * idx + 2];

                double m0 = MA_sc[3 * idx + 0];
                double m1 = MA_sc[3 * idx + 1];
                double m2 = MA_sc[3 * idx + 2];
                psi[0] += pval * m0;
                psi[1] += pval * m1;
                psi[2] += pval * m2;

                double g0 = gx[idx], g1 = gy[idx], g2 = gz[idx];
                gpsi[0][0] += g0 * m0; gpsi[0][1] += g1 * m0; gpsi[0][2] += g2 * m0;
                gpsi[1][0] += g0 * m1; gpsi[1][1] += g1 * m1; gpsi[1][2] += g2 * m1;
                gpsi[2][0] += g0 * m2; gpsi[2][1] += g1 * m2; gpsi[2][2] += g2 * m2;

                h_r2_sum[0] += hxx[idx] * m0 + hxy[idx] * m1 + hxz[idx] * m2;
                h_r2_sum[1] += hxy[idx] * m0 + hyy[idx] * m1 + hyz[idx] * m2;
                h_r2_sum[2] += hxz[idx] * m0 + hyz[idx] * m1 + hzz[idx] * m2;
            }
            for (int idx = 4; idx < n_modes_p2; ++idx) {
                double m0 = MB_sc[3 * idx + 0];
                double m1 = MB_sc[3 * idx + 1];
                double m2 = MB_sc[3 * idx + 2];
                h_chi_sum[0] += hxx[idx] * m0 + hxy[idx] * m1 + hxz[idx] * m2;
                h_chi_sum[1] += hxy[idx] * m0 + hyy[idx] * m1 + hyz[idx] * m2;
                h_chi_sum[2] += hxz[idx] * m0 + hyz[idx] * m1 + hzz[idx] * m2;
            }

            /* Combine harmonic and biharmonic Hessian contributions */
            double div_psi = gpsi[0][0] + gpsi[1][1] + gpsi[2][2];
            double u_dot_ga0 = ux * gpsi[0][0] + uy * gpsi[1][0] + uz * gpsi[2][0];
            double u_dot_ga1 = ux * gpsi[0][1] + uy * gpsi[1][1] + uz * gpsi[2][1];
            double u_dot_ga2 = ux * gpsi[0][2] + uy * gpsi[1][2] + uz * gpsi[2][2];

            out[3 * it + 0] = c12 * Fx - c2 * (
                2.0 * psi[0] + 2.0 * ux * div_psi + 2.0 * u_dot_ga0
                + r2 * h_r2_sum[0] - h_chi_sum[0]
            );
            out[3 * it + 1] = c12 * Fy - c2 * (
                2.0 * psi[1] + 2.0 * uy * div_psi + 2.0 * u_dot_ga1
                + r2 * h_r2_sum[1] - h_chi_sum[1]
            );
            out[3 * it + 2] = c12 * Fz - c2 * (
                2.0 * psi[2] + 2.0 * uz * div_psi + 2.0 * u_dot_ga2
                + r2 * h_r2_sum[2] - h_chi_sum[2]
            );
        }

        free(MA); free(MA_sc); free(MB_sc);
        free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
        free(hxx); free(hxy); free(hxz); free(hyy); free(hyz); free(hzz);
    }
}

/* 6. Shared-Ball O(p^3) / Ball-Harmonic: Fractional Laplacian
 *    Exact Gegenbauer-to-Legendre expansion matching ts_fractional_laplacian_3d! */
void sb_fractional_laplacian_3d(
    int n_balls, int order, double lam, double c_s,
    const double *gamma_mat, /* (p+1)x(p+1) connection matrix Gamma_{l,k} */
    const double *centers,
    const double *sources, const void *charges_v,
    const void *normals_v, const void *dipoles_v,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    const double *charges = (const double *)charges_v;
    const double *normals = (const double *)normals_v;
    const double *dipoles = (const double *)dipoles_v;
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    int has_dip = (normals != NULL && dipoles != NULL);
    int n_l = order + 1;
    int n_modes = n_l * n_l;
    int n_jmax = order / 2 + 1;
    int stride = n_l;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        /* L[j * n_modes + idx] for 2*j + k <= order */
        double *L = (double *)calloc((size_t)(n_jmax * n_modes), sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;

        for (int s = s0; s < s1; ++s) {
            double vx = sources[3 * s + 0] - cx;
            double vy = sources[3 * s + 1] - cy;
            double vz = sources[3 * s + 2] - cz;
            double R2 = vx * vx + vy * vy + vz * vz;
            double R = sqrt(R2);
            double invR = 1.0 / R;
            double invR2 = invR * invR;
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            double qj = (charges != NULL) ? charges[s] : 0.0;
            double dj = has_dip ? dipoles[s] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0;
            if (has_dip) {
                nx = normals[3 * s + 0];
                ny = normals[3 * s + 1];
                nz = normals[3 * s + 2];
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
            }

            double r_base = pow(R2, -lam); /* R^{-2 lam} */
            double invR_k = 1.0;
            for (int k = 0; k <= order; ++k) {
                int i0 = k * k;
                int i1 = (k + 1) * (k + 1);
                double invR_2j = 1.0;
                for (int j = 0; k + 2 * j <= order; ++j) {
                    int l = k + 2 * j;
                    double gam = gamma_mat[l * n_l + k];
                    double r_fac = gam * r_base * invR_k * invR_2j;
                    double exp_pow = 2.0 * lam + (double)(2 * k + 2 * j);
                    double *Lj = L + j * n_modes;
                    for (int idx = i0; idx < i1; ++idx) {
                        double pval = phi[idx];
                        double contrib = qj * r_fac * pval;
                        if (has_dip) {
                            double n_grad = (
                                nx * gx[idx] + ny * gy[idx] + nz * gz[idx]
                            );
                            contrib += dj * (r_fac * invR) * (
                                n_grad - exp_pow * nv_hat * pval
                            );
                        }
                        Lj[idx] += contrib;
                    }
                    invR_2j *= invR2;
                }
                invR_k *= invR;
            }
        }

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r2 = ux * ux + uy * uy + uz * uz;
            eval_solid_harmonics(ux, uy, uz, order, ar, ai, phi, NULL, NULL, NULL);

            double acc = 0.0;
            double r2_pow = 1.0;
            for (int j = 0; j < n_jmax; ++j) {
                int k_max = order - 2 * j;
                int n_m = (k_max + 1) * (k_max + 1);
                const double *Lj = L + j * n_modes;
                double sj = 0.0;
                for (int idx = 0; idx < n_m; ++idx) {
                    sj += phi[idx] * Lj[idx];
                }
                acc += r2_pow * sj;
                r2_pow *= r2;
            }
            out[it] = c_s * acc;
        }

        free(L); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
    }
}

/* 7. Shared-Ball O(p^2 * rank): Separable SVD Orthonormal Sphere Expansion
 *    for arbitrary smooth radial kernels (e.g. windowed RKE erf(r/sigma)/r). */
void sb_auto_zonal_scalar_3d(
    int n_balls, int order, int n_panels, int n_r, int n_R, int max_rank,
    double r_max,
    const double *panel_edges,
    const int32_t *svd_ranks, /* (p+1,) */
    const double *svd_u,      /* (p+1, max_rank, n_r) Cheb coeffs in r */
    const double *svd_v,      /* (p+1, max_rank, n_panels, n_R) Cheb coeffs in R */
    const double *svd_dv,     /* optional d/dR of svd_v */
    const double *centers,
    const double *sources, const void *charges_v,
    const void *normals_v, const void *dipoles_v,
    const void *src_offsets_v, int n_src_shared,
    const double *targets, const int32_t *tgt_offsets,
    int n_threads, double *out
) {
    const double *charges = (const double *)charges_v;
    const double *normals = (const double *)normals_v;
    const double *dipoles = (const double *)dipoles_v;
    const int32_t *src_offsets = (const int32_t *)src_offsets_v;
    int has_dip = (normals != NULL && dipoles != NULL && svd_dv != NULL);
    int n_l = order + 1;
    int n_modes = n_l * n_l;
    int stride = n_l;
    int b;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) num_threads(n_threads) \
        if (n_threads > 1 && n_balls >= 2)
#endif
    for (b = 0; b < n_balls; ++b) {
        double cx = centers[3 * b + 0];
        double cy = centers[3 * b + 1];
        double cz = centers[3 * b + 2];
        int s0 = (src_offsets != NULL) ? src_offsets[b] : 0;
        int s1 = (src_offsets != NULL) ? src_offsets[b + 1] : n_src_shared;
        int t0 = tgt_offsets[b];
        int t1 = tgt_offsets[b + 1];

        /* L[alpha * n_modes + idx] */
        double *L = (double *)calloc((size_t)(max_rank * n_modes), sizeof(double));
        double *ar = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *ai = (double *)malloc((size_t)(stride * stride) * sizeof(double));
        double *phi = (double *)malloc((size_t)n_modes * sizeof(double));
        size_t m_bytes = (size_t)n_modes * sizeof(double);
        double *gx = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gy = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *gz = has_dip ? (double *)malloc(m_bytes) : NULL;
        double *Tr = (double *)malloc((size_t)n_r * sizeof(double));
        double *TR = (double *)malloc((size_t)n_R * sizeof(double));

        for (int j = s0; j < s1; ++j) {
            double vx = sources[3 * j + 0] - cx;
            double vy = sources[3 * j + 1] - cy;
            double vz = sources[3 * j + 2] - cz;
            double R = sqrt(vx * vx + vy * vy + vz * vz);
            double invR = 1.0 / R;
            double vhx = vx * invR, vhy = vy * invR, vhz = vz * invR;
            eval_solid_harmonics(vhx, vhy, vhz, order, ar, ai, phi, gx, gy, gz);

            int lo = 0, hi = n_panels - 1;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (R > panel_edges[2 * mid + 1]) lo = mid + 1;
                else hi = mid;
            }
            double Ra = panel_edges[2 * lo + 0];
            double Rb = panel_edges[2 * lo + 1];
            double xR = (2.0 * R - (Ra + Rb)) / (Rb - Ra);
            TR[0] = 1.0;
            if (n_R > 1) TR[1] = xR;
            for (int bb = 2; bb < n_R; ++bb) {
                TR[bb] = 2.0 * xR * TR[bb - 1] - TR[bb - 2];
            }

            double qj = (charges != NULL) ? charges[j] : 0.0;
            double dj = has_dip ? dipoles[j] : 0.0;
            double nx = 0.0, ny = 0.0, nz = 0.0, nv_hat = 0.0;
            if (has_dip) {
                nx = normals[3 * j + 0];
                ny = normals[3 * j + 1];
                nz = normals[3 * j + 2];
                nv_hat = nx * vhx + ny * vhy + nz * vhz;
            }

            for (int l = 0; l <= order; ++l) {
                int rk = svd_ranks[l];
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                for (int al = 0; al < rk; ++al) {
                    const double *v_ptr = (
                        svd_v + ((l * max_rank + al) * n_panels + lo) * n_R
                    );
                    double v_val = 0.0;
                    for (int bb = 0; bb < n_R; ++bb) v_val += v_ptr[bb] * TR[bb];
                    double dv_val = 0.0;
                    if (has_dip) {
                        const double *dv_ptr = (
                            svd_dv + ((l * max_rank + al) * n_panels + lo) * n_R
                        );
                        for (int bb = 0; bb < n_R; ++bb) {
                            dv_val += dv_ptr[bb] * TR[bb];
                        }
                    }
                    double *La = L + al * n_modes;
                    for (int idx = i0; idx < i1; ++idx) {
                        double pval = phi[idx];
                        double contrib = qj * v_val * pval;
                        if (has_dip) {
                            /* grad_v(v(R) Phi(v_hat)) */
                            double n_grad = (
                                nx * gx[idx] + ny * gy[idx] + nz * gz[idx]
                            );
                            double rad_d = (
                                (dv_val - (double)l * v_val * invR) * nv_hat * pval
                            );
                            contrib += dj * (rad_d + (v_val * invR) * n_grad);
                        }
                        La[idx] += contrib;
                    }
                }
            }
        }

        for (int it = t0; it < t1; ++it) {
            double ux = targets[3 * it + 0] - cx;
            double uy = targets[3 * it + 1] - cy;
            double uz = targets[3 * it + 2] - cz;
            double r = sqrt(ux * ux + uy * uy + uz * uz);
            double inv_r = (r > 1e-15) ? (1.0 / r) : 0.0;
            if (r > 1e-15) {
                eval_solid_harmonics(
                    ux * inv_r, uy * inv_r, uz * inv_r, order,
                    ar, ai, phi, NULL, NULL, NULL
                );
            } else {
                phi[0] = 1.0;
                for (int idx = 1; idx < n_modes; ++idx) phi[idx] = 0.0;
            }
            double xr = (2.0 * r / r_max) - 1.0;
            Tr[0] = 1.0;
            if (n_r > 1) Tr[1] = xr;
            for (int a = 2; a < n_r; ++a) Tr[a] = 2.0 * xr * Tr[a - 1] - Tr[a - 2];

            double acc = 0.0;
            for (int l = 0; l <= order; ++l) {
                int rk = svd_ranks[l];
                int i0 = l * l;
                int i1 = (l + 1) * (l + 1);
                for (int al = 0; al < rk; ++al) {
                    const double *u_ptr = svd_u + (l * max_rank + al) * n_r;
                    double u_val = 0.0;
                    for (int a = 0; a < n_r; ++a) u_val += u_ptr[a] * Tr[a];
                    const double *La = L + al * n_modes;
                    double s_lm = 0.0;
                    for (int idx = i0; idx < i1; ++idx) s_lm += phi[idx] * La[idx];
                    acc += u_val * s_lm;
                }
            }
            out[it] = acc;
        }

        free(L); free(ar); free(ai); free(phi);
        free(gx); free(gy); free(gz);
        free(Tr); free(TR);
    }
}

void set_omp_threads_uts_c(int32_t num_threads) {
#ifdef _OPENMP
    if (num_threads > 0) omp_set_num_threads(num_threads);
#else
    (void)num_threads;
#endif
}
"""


def _uts_ext_func_specs() -> tuple[dict[str, Any], ...]:
    """Return exact C99 function descriptors for the verified AOT helper bundle."""
    i32 = "int32"
    f64 = "float64"
    cf64 = "const double *"
    ci32 = "const int32_t *"
    cvp = "const void *"
    pf64 = "double *"
    return (
        {
            "name": "ts_yukawa_3d",
            "arg_names": (
                "n_balls", "order", "kappa", "centers", "sources", "charges",
                "normals", "dipoles", "src_offsets", "n_src_shared",
                "targets", "tgt_offsets", "drift", "n_threads", "out",
            ),
            "arg_dtypes": (
                i32, i32, f64, cf64, cf64, cvp,
                cvp, cvp, cvp, i32,
                cf64, ci32, cvp, i32, pf64,
            ),
        },
        {
            "name": "ts_helmholtz_3d",
            "arg_names": (
                "n_balls", "order", "wavenumber", "centers", "sources",
                "charges_re", "charges_im", "normals", "dipoles_re",
                "dipoles_im", "src_offsets", "n_src_shared", "targets",
                "tgt_offsets", "n_threads", "out_re", "out_im",
            ),
            "arg_dtypes": (
                i32, i32, f64, cf64, cf64,
                cvp, cvp, cvp, cvp,
                cvp, cvp, i32, cf64,
                ci32, i32, pf64, pf64,
            ),
        },
        {
            "name": "ts_modified_biharmonic_3d",
            "arg_names": (
                "n_balls", "order", "kappa", "centers", "sources", "charges",
                "normals", "dipoles", "src_offsets", "n_src_shared",
                "targets", "tgt_offsets", "n_threads", "out",
            ),
            "arg_dtypes": (
                i32, i32, f64, cf64, cf64, cvp,
                cvp, cvp, cvp, i32,
                cf64, ci32, i32, pf64,
            ),
        },
        {
            "name": "ts_auto_zonal_scalar_3d",
            "arg_names": (
                "n_balls", "order", "n_panels", "n_r", "n_R", "r_max",
                "panel_edges", "coeffs", "dcoeffs_dR", "centers", "sources",
                "charges", "normals", "dipoles", "src_offsets", "n_src_shared",
                "targets", "tgt_offsets", "n_threads", "out",
            ),
            "arg_dtypes": (
                i32, i32, i32, i32, i32, f64,
                cf64, cf64, cf64, cf64, cf64,
                cvp, cvp, cvp, cvp, i32,
                cf64, ci32, i32, pf64,
            ),
        },
        {
            "name": "ts_auto_zonal_vector_3d",
            "arg_names": (
                "n_balls", "order", "n_panels", "n_r", "n_R", "r_max",
                "panel_edges", "coeffs", "centers", "sources", "forces",
                "src_offsets", "n_src_shared", "targets", "tgt_offsets",
                "n_threads", "out",
            ),
            "arg_dtypes": (
                i32, i32, i32, i32, i32, f64,
                cf64, cf64, cf64, cf64, cf64,
                cvp, i32, cf64, ci32,
                i32, pf64,
            ),
        },
        {
            "name": "sb_laplace_3d",
            "arg_names": (
                "n_balls", "order", "centers", "sources", "charges",
                "normals", "dipoles", "src_offsets", "n_src_shared",
                "targets", "tgt_offsets", "aniso_mat", "prefactor",
                "n_threads", "out",
            ),
            "arg_dtypes": (
                i32, i32, cf64, cf64, cvp,
                cvp, cvp, cvp, i32,
                cf64, ci32, cvp, f64,
                i32, pf64,
            ),
        },
        {
            "name": "sb_yukawa_3d",
            "arg_names": (
                "n_balls", "order", "kappa", "centers", "sources", "charges",
                "normals", "dipoles", "src_offsets", "n_src_shared",
                "targets", "tgt_offsets", "drift", "n_threads", "out",
            ),
            "arg_dtypes": (
                i32, i32, f64, cf64, cf64, cvp,
                cvp, cvp, cvp, i32,
                cf64, ci32, cvp, i32, pf64,
            ),
        },
        {
            "name": "sb_helmholtz_3d",
            "arg_names": (
                "n_balls", "order", "wavenumber", "centers", "sources",
                "charges_re", "charges_im", "normals", "dipoles_re",
                "dipoles_im", "src_offsets", "n_src_shared", "targets",
                "tgt_offsets", "n_threads", "out_re", "out_im",
            ),
            "arg_dtypes": (
                i32, i32, f64, cf64, cf64,
                cvp, cvp, cvp, cvp,
                cvp, cvp, i32, cf64,
                ci32, i32, pf64, pf64,
            ),
        },
        {
            "name": "sb_biharmonic_3d",
            "arg_names": (
                "n_balls", "order", "centers", "sources", "charges",
                "normals", "dipoles", "src_offsets", "n_src_shared",
                "targets", "tgt_offsets", "n_threads", "out",
            ),
            "arg_dtypes": (
                i32, i32, cf64, cf64, cvp,
                cvp, cvp, cvp, i32,
                cf64, ci32, i32, pf64,
            ),
        },
        {
            "name": "sb_elasticity_3d",
            "arg_names": (
                "n_balls", "order", "c1", "c2", "centers", "sources", "forces",
                "src_offsets", "n_src_shared", "targets", "tgt_offsets",
                "n_threads", "out",
            ),
            "arg_dtypes": (
                i32, i32, f64, f64, cf64, cf64, cf64,
                cvp, i32, cf64, ci32,
                i32, pf64,
            ),
        },
        {
            "name": "sb_fractional_laplacian_3d",
            "arg_names": (
                "n_balls", "order", "lam", "c_s", "gamma_mat", "centers",
                "sources", "charges", "normals", "dipoles", "src_offsets",
                "n_src_shared", "targets", "tgt_offsets", "n_threads", "out",
            ),
            "arg_dtypes": (
                i32, i32, f64, f64, cf64, cf64,
                cf64, cvp, cvp, cvp, cvp,
                i32, cf64, ci32, i32, pf64,
            ),
        },
        {
            "name": "sb_auto_zonal_scalar_3d",
            "arg_names": (
                "n_balls", "order", "n_panels", "n_r", "n_R", "max_rank",
                "r_max", "panel_edges", "svd_ranks", "svd_u", "svd_v",
                "svd_dv", "centers", "sources", "charges", "normals",
                "dipoles", "src_offsets", "n_src_shared", "targets",
                "tgt_offsets", "n_threads", "out",
            ),
            "arg_dtypes": (
                i32, i32, i32, i32, i32, i32,
                f64, cf64, ci32, cf64, cf64,
                cf64, cf64, cf64, cvp, cvp,
                cvp, cvp, i32, cf64,
                ci32, i32, pf64,
            ),
        },
        {
            "name": "set_omp_threads_uts_c",
            "arg_names": ("num_threads",),
            "arg_dtypes": (i32,),
        },
    )


_EXT_LIB_LOCK = threading.Lock()
_EXT_LIB_STATE: dict[str, Any] = {"initialized": False, "handle": None}
_EXT_EXTRA_CFLAGS: tuple[str, ...] = (
    "-fno-wrapv",
    "-ffp-contract=fast",
    "-fno-math-errno",
    "-fno-trapping-math",
)


def load_universal_ts_aot_helpers() -> Any | None:
    """Compile (once, with SHA-256 disk cache) and load AOT helper library."""
    if _EXT_LIB_STATE["initialized"]:
        return _EXT_LIB_STATE["handle"]
    with _EXT_LIB_LOCK:
        if _EXT_LIB_STATE["initialized"]:
            return _EXT_LIB_STATE["handle"]
        key_bytes = (
            _UNIVERSAL_TS_EXT_C_SOURCE + "|" + " ".join(_EXT_EXTRA_CFLAGS)
        ).encode("utf-8")
        digest = hashlib.sha256(key_bytes).hexdigest()[:16]
        lib_name = f"volumential_uts_ext_{digest}"
        out_dir = default_aot_output_dir(f"uts_ext_{digest}", target="native")
        so_path = out_dir / f"lib{lib_name}{_SHARED_LIB_SUFFIX}"
        manifest_path = out_dir / "manifest.json"
        handle: Any | None = None
        if so_path.is_file() and manifest_path.is_file():
            try:
                handle = load_verified_aot_library(
                    so_path, manifest_path=manifest_path, verify_sha256=True
                )
            except Exception:
                handle = None
        if handle is None:
            for omp, march in ((True, True), (False, True), (False, False)):
                try:
                    art = build_external_c_aot_library(
                        lib_name,
                        _UNIVERSAL_TS_EXT_C_SOURCE,
                        _uts_ext_func_specs(),
                        output_dir=out_dir,
                        target="native",
                        extra_cflags=_EXT_EXTRA_CFLAGS,
                        link_libs=("m",),
                        openmp=omp,
                        opt_level=3,
                        march_native=march,
                        description=(
                            "Universal target-specific non-polyhedral helpers "
                            "(Bessel/Hankel Miller recurrences, binary-search "
                            "Chebyshev tables, solid-harmonic shared-ball)"
                        ),
                    )
                    handle = load_verified_aot_library(
                        Path(art.shared_lib_path),
                        manifest_path=Path(art.manifest_path),
                        verify_sha256=True,
                    )
                    break
                except Exception:
                    continue
        _EXT_LIB_STATE["handle"] = handle
        _EXT_LIB_STATE["initialized"] = True
        return _EXT_LIB_STATE["handle"]


def universal_ts_aot_helpers_available() -> bool:
    """Return ``True`` when the SHA-256 verified AOT helper library loads."""
    return load_universal_ts_aot_helpers() is not None


__all__ = [
    "cached_l_tables",
    "load_universal_ts_aot_helpers",
    "make_uts_rows",
    "native_c_universal_ts_kernel",
    "ts_biharmonic_3d_full_kernel",
    "ts_biharmonic_3d_mono_kernel",
    "ts_elasticity_3d_kernel",
    "ts_fractional_laplacian_3d_full_kernel",
    "ts_fractional_laplacian_3d_mono_kernel",
    "ts_laplace_3d_full_kernel",
    "ts_laplace_3d_mono_kernel",
    "universal_ts_aot_helpers_available",
    "universal_ts_schedule",
]
