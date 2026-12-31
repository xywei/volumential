# SPDX-License-Identifier: MIT
"""Idiomatic polyhedral Loopty kernels for universal O(p) target-specific layers."""

from __future__ import annotations

import math
from functools import lru_cache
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

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


_INV_8PI: float = 1.0 / (8.0 * math.pi)
(_n_balls, _n_src, _n_tgt, _n_rec) = dims("n_balls n_src n_tgt n_rec")
_r_src = Ragged("uts_src")
_r_tgt = Ragged("uts_tgt")
_T_ts = DType("T_ts")


@kernel
def ts_laplace_3d_kernel(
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
    has_dip: Const[bool] = False,  # pyright: ignore
):
    """Evaluate O(p) target-specific 3D Laplace (and anisotropic) local layer."""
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
                inv_rsq = let(1.0 / (vx * vx + vy * vy + vz * vz))
                inv_r = let(sqrt(inv_rsq))
                ab[0] = (ux * vx + uy * vy + uz * vz) * inv_rsq
                ab[1] = r2 * inv_rsq
                s_buf[0] = 1.0
                s_buf[1] = ab[0]
                acc[0] = 1.0 + ab[0] if has_ord1 else 1.0
                if has_dip:
                    d_buf[0] = 1.0
                    d_buf[1] = 3.0 * ab[0]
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
                    s_buf[k + 2] = s_next
                    if has_dip:
                        d_prev = let(d_buf[k + 1])
                        d_next = let(ab[0] * d_prev + (lf + 1.0) * s_next)
                        d_buf[k + 2] = d_next
                        if has_ord1:
                            acc[0] += s_next
                            acc[1] += d_prev
                            acc[2] += d_next
                    elif has_ord1:
                        acc[0] += s_next
                if has_dip:
                    nx = let(normals[j, 0])
                    ny = let(normals[j, 1])
                    nz = let(normals[j, 2])
                    out[it] += charges[j] * inv_r * acc[0] + dipoles[j] * (
                        inv_r * inv_rsq
                    ) * (
                        acc[1] * (nx * ux + ny * uy + nz * uz)
                        - acc[2] * (nx * vx + ny * vy + nz * vz)
                    )
                else:
                    out[it] += charges[j] * inv_r * acc[0] + 0.0 * (
                        normals[j, 0] + dipoles[j]
                    )
            out[it] = prefactor * out[it]


@kernel
def ts_biharmonic_3d_kernel(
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
    has_dip: Const[bool] = False,  # pyright: ignore
):
    """Evaluate O(p) target-specific 3D biharmonic local layer."""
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
                ab[0] = (ux * vx + uy * vy + uz * vz) * inv_rsq
                ab[1] = r2 * inv_rsq
                s_buf[0] = 1.0
                s_buf[1] = ab[0]
                acc[0] = 0.0
                acc[1] = 0.0
                if has_dip:
                    d_buf[0] = 1.0
                    d_buf[1] = 3.0 * ab[0]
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
                    sk = let(s_buf[k + 2])
                    c_hi = let(inv_2lp3[k])
                    c_lo = let(inv_2lm1[k])
                    acc[0] += sk * c_hi
                    acc[1] += sk * c_lo
                    if has_dip:
                        d_buf[k + 2] = ab[0] * d_buf[k + 1] + (lf + 1.0) * sk
                        dk_m1 = let(d_buf[k + 1])
                        dk = let(d_buf[k + 2])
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
                if has_dip:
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
                    out[it] += charges[j] * rad_s * sum_m + dipoles[j] * (
                        1.0 / rad_s
                    ) * (
                        sum_du * (nx * ux + ny * uy + nz * uz)
                        - sum_dv * (nx * vx + ny * vy + nz * vz)
                    )
                else:
                    out[it] += charges[j] * rad_s * sum_m + 0.0 * (
                        normals[j, 0] + dipoles[j]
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
                inv_rsq = let(1.0 / (vx * vx + vy * vy + vz * vz))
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
                    e_buf[k + 2] = ab[0] * e_buf[k + 1] + (lf + 1.0) * d_buf[k + 1]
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
def ts_fractional_laplacian_3d_kernel(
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
    has_dip: Const[bool] = False,  # pyright: ignore
):
    """Evaluate O(p) target-specific 3D fractional Laplacian local layer."""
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
                acc[0] = 1.0 + s_buf[1] if has_ord1 else 1.0
                if has_dip:
                    d_buf[0] = two_lam
                    d_buf[1] = ab[0] * two_lam + (1.0 + two_lam) * s_buf[1]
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
                    s_buf[k + 2] = s_next
                    if has_dip:
                        d_prev = let(d_buf[k + 1])
                        d_next = let(ab[0] * d_prev + (lf + two_lam) * s_next)
                        d_buf[k + 2] = d_next
                        if has_ord1:
                            acc[0] += s_next
                            acc[1] += d_prev
                            acc[2] += d_next
                    elif has_ord1:
                        acc[0] += s_next
                if has_dip:
                    nx = let(normals[j, 0])
                    ny = let(normals[j, 1])
                    nz = let(normals[j, 2])
                    out[it] += charges[j] * r_pow * acc[0] + dipoles[j] * (
                        r_pow * inv_rsq
                    ) * (
                        acc[1] * (nx * ux + ny * uy + nz * uz)
                        - acc[2] * (nx * vx + ny * vy + nz * vz)
                    )
                else:
                    out[it] += charges[j] * r_pow * acc[0] + 0.0 * (
                        normals[j, 0] + dipoles[j]
                    )
            out[it] = c_s * out[it]


_UNIVERSAL_TS_KERNELS: dict[str, Any] = {
    "ts_laplace_3d": ts_laplace_3d_kernel,
    "ts_biharmonic_3d": ts_biharmonic_3d_kernel,
    "ts_elasticity_3d": ts_elasticity_3d_kernel,
    "ts_fractional_laplacian_3d": ts_fractional_laplacian_3d_kernel,
}


def _specialize_uts_kernel(
    kind: str,
    dtype_str: str,
    *,
    has_ord1: bool = True,
    has_dip: bool | None = None,
) -> Any:
    """Specialize one target-specific O(p) ``@kernel`` for dtype and flags."""
    if kind.endswith("_mono"):
        base_kind, dip_flag = kind[:-5], False if has_dip is None else bool(has_dip)
    elif kind.endswith("_full"):
        base_kind, dip_flag = kind[:-5], True if has_dip is None else bool(has_dip)
    else:
        base_kind, dip_flag = kind, False if has_dip is None else bool(has_dip)
    if base_kind not in _UNIVERSAL_TS_KERNELS:
        raise ValueError(f"Unknown universal TS kernel kind: {kind!r}")
    kw: dict[str, Any] = {"T_ts": np.dtype(dtype_str), "has_ord1": bool(has_ord1)}
    if base_kind != "ts_elasticity_3d":
        kw["has_dip"] = bool(dip_flag)
    return _UNIVERSAL_TS_KERNELS[base_kind].specialize(**kw)


def _apply_uts_c_schedule(sched: Schedule, kern: Any, *, parallel: bool) -> Schedule:
    """Apply checked CPU schedule (finite scratch bound + outer parallelism)."""
    sched = sched.assume(kern.n_rec <= 64)
    return (sched.parallel(sched.loop("b")) if parallel else sched).with_host_isa()


@lru_cache(maxsize=128)
def universal_ts_schedule(
    kind: str,
    dtype_str: str = "<f8",
    *,
    target: str = "c",
    parallel: bool = True,
    has_ord1: bool = True,
    has_dip: bool | None = None,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for O(p) TS kernels."""
    kern = _specialize_uts_kernel(
        kind, dtype_str, has_ord1=has_ord1, has_dip=has_dip
    )
    sched = Schedule(kern, target=target)
    if target == "c":
        return _apply_uts_c_schedule(sched, kern, parallel=parallel)
    sched = sched.assume(kern.n_rec <= 64)
    return sched.on_groups(sched.loop("b"), axis=0) if target == "opencl" else sched


@lru_cache(maxsize=128)
def native_c_universal_ts_kernel(
    kind: str,
    dtype_str: str = "<f8",
    *,
    parallel: bool = True,
    has_ord1: bool = True,
    has_dip: bool | None = None,
) -> NativeCKernel:
    """Compile and cache one Native-C universal target-specific Loopty kernel."""
    kern = _specialize_uts_kernel(
        kind, dtype_str, has_ord1=has_ord1, has_dip=has_dip
    )
    return compile_native_c_kernel(
        kern, lambda s: _apply_uts_c_schedule(s, kern, parallel=parallel)
    ).auto_checking_once()


def make_uts_rows(offsets: np.ndarray, values: np.ndarray) -> Rows:
    """Wrap CSR ``(offsets, values)`` into a read-only Loopty :class:`Rows`."""
    offs = np.array(offsets, dtype=np.int64, copy=True, order="C")
    vals = np.array(values, dtype=np.int32, copy=True, order="C")
    offs.setflags(write=False)
    vals.setflags(write=False)
    return Rows(vals, offsets=offs)


@lru_cache(maxsize=64)
def cached_l_tables(
    n_rec: int,
    dtype_str: str = "<f8",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return cached read-only ``(l_vals, inv_l, inv_2lp3, inv_2lm1)``."""
    dt = np.dtype(dtype_str)
    if n_rec <= 0:
        empty = np.empty(0, dtype=dt)
        empty.setflags(write=False)
        return empty, empty, empty, empty
    lv = np.arange(2, n_rec + 2, dtype=np.float64)
    tbls = tuple(
        np.ascontiguousarray(a, dtype=dt)
        for a in (lv, 1.0 / lv, 1.0 / (2.0 * lv + 3.0), 1.0 / (2.0 * lv - 1.0))
    )
    for arr in tbls:
        arr.setflags(write=False)
    return tbls  # type: ignore[return-value]
