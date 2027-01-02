# SPDX-License-Identifier: MIT
"""Idiomatic polyhedral Loopty kernels for universal O(p) target-specific layers."""

from __future__ import annotations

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
from volumential.fmm._bie_common.dispatch import (
    make_rows as make_uts_rows,  # noqa: F401
)


(_n_balls, _n_src, _n_tgt, _n_rec) = dims("n_balls n_src n_tgt n_rec")
_r_src, _r_tgt = Ragged("uts_src"), Ragged("uts_tgt")
_T_ts = DType("T_ts")


@kernel
def ts_scalar_3d_kernel(
    centers: Arr[Fin[_n_balls], Fin[3], _T_ts],  # pyright: ignore
    sources: Arr[Fin[_n_src], Fin[3], _T_ts],  # pyright: ignore
    charges: Arr[Fin[_n_src], _T_ts],  # pyright: ignore
    src_idx: Arr[Fin[_n_balls], _r_src, Fin[_n_src]],  # pyright: ignore
    targets: Arr[Fin[_n_tgt], Fin[3], _T_ts],  # pyright: ignore
    tgt_idx: Arr[Fin[_n_balls], _r_tgt, Distinct[Fin[_n_tgt]]],  # pyright: ignore
    l_vals: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    inv_l: Arr[Fin[_n_rec], _T_ts],  # pyright: ignore
    lam: _T_ts, c_s: _T_ts,  # pyright: ignore
    out: Arr[Fin[_n_tgt], _T_ts],  # pyright: ignore
    normals: Arr[Fin[_n_src], Fin[3], _T_ts] | None = None,  # pyright: ignore
    dipoles: Arr[Fin[_n_src], _T_ts] | None = None,  # pyright: ignore
    *,
    has_ord1: Const[bool] = True,  # pyright: ignore
    mode: Const[int] = 0,  # pyright: ignore
):
    """Evaluate O(p) 3D scalar TS layer: mode 0=Laplace, 1=Frac, 2=Biharmonic."""
    has_dip = normals is not None and dipoles is not None
    two_lam = let(2.0 * lam)
    for b in centers.dom:
        cx, cy, cz = let(centers[b, 0]), let(centers[b, 1]), let(centers[b, 2])
        s_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        d_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        ab = scratch((Fin[2],), dtype=_T_ts)
        acc = scratch((Fin[6],), dtype=_T_ts)
        for kt in tgt_idx.dom[b]:
            it = let(tgt_idx[b, kt])
            ux = let(targets[it, 0] - cx)
            uy, uz = let(targets[it, 1] - cy), let(targets[it, 2] - cz)
            r2 = let(ux * ux + uy * uy + uz * uz)
            out[it] = 0.0
            for ks in src_idx.dom[b]:
                j = let(src_idx[b, ks])
                vx = let(sources[j, 0] - cx)
                vy, vz = let(sources[j, 1] - cy), let(sources[j, 2] - cz)
                rsq = let(vx * vx + vy * vy + vz * vz)
                inv_rsq = let(1.0 / rsq)
                r_pow = (
                    let(sqrt(inv_rsq)) if mode == 0
                    else (let(lpow(rsq, -lam)) if mode == 1 else let(sqrt(rsq)))
                )
                ab[0] = (ux * vx + uy * vy + uz * vz) * inv_rsq
                ab[1] = r2 * inv_rsq
                s_buf[0] = 1.0
                s_buf[1] = two_lam * ab[0]
                if mode == 2:
                    acc[0] = 0.0
                    acc[1] = 0.0
                    if has_dip:
                        d_buf[0] = 1.0
                        d_buf[1] = 3.0 * ab[0]
                        for ii in Fin.loop(4):
                            acc[ii + 2] = 0.0
                else:
                    acc[0] = 1.0 + s_buf[1] if has_ord1 else 1.0
                    if has_dip:
                        d_buf[0] = two_lam
                        d_buf[1] = ab[0] * two_lam + (1.0 + two_lam) * s_buf[1]
                        acc[1] = two_lam if has_ord1 else 0.0
                        acc[2] = two_lam + d_buf[1] if has_ord1 else two_lam
                for k in l_vals.dom:
                    lf = let(l_vals[k])
                    s_next = let((
                        2.0 * (lf + lam - 1.0) * ab[0] * s_buf[k + 1]
                        - (lf + two_lam - 2.0) * ab[1] * s_buf[k]
                    ) * inv_l[k])
                    s_buf[k + 2] = s_next
                    if mode == 2:
                        c_hi = let(1.0 / (2.0 * lf + 3.0))
                        c_lo = let(1.0 / (2.0 * lf - 1.0))
                        acc[0] += s_next * c_hi
                        acc[1] += s_next * c_lo
                        if has_dip:
                            d_prev = let(d_buf[k + 1])
                            d_next = let(ab[0] * d_prev + (lf + 1.0) * s_next)
                            d_buf[k + 2] = d_next
                            acc[2] += d_prev * c_hi
                            acc[3] += d_prev * c_lo
                            acc[4] += d_next * c_hi
                            acc[5] += (d_next - 2.0 * s_next) * c_lo
                    elif has_dip:
                        d_prev = let(d_buf[k + 1])
                        d_next = let(ab[0] * d_prev + (lf + two_lam) * s_next)
                        d_buf[k + 2] = d_next
                        if has_ord1:
                            acc[0] += s_next
                            acc[1] += d_prev
                            acc[2] += d_next
                    elif has_ord1:
                        acc[0] += s_next
                if mode == 2:
                    sum_m = (
                        let(
                            (ab[1] / 3.0 + 1.0) + (ab[1] / 5.0 - 1.0) * ab[0]
                            + ab[1] * acc[0] - acc[1]
                        ) if has_ord1 else let(ab[1] / 3.0 + 1.0)
                    )
                    sum_du = (
                        let((ab[1] / 5.0 - 1.0) + ab[1] * acc[2] - acc[3])
                        if (has_dip and has_ord1) else let(0.0)
                    )
                    sum_dv = (
                        let(
                            (ab[1] / 3.0 - 1.0)
                            + ((ab[1] / 5.0) * d_buf[1] - (d_buf[1] - 2.0 * ab[0]))
                            + ab[1] * acc[4] - acc[5]
                        ) if (has_dip and has_ord1)
                        else (let(ab[1] / 3.0 - 1.0) if has_dip else let(0.0))
                    )
                    dip_sc = let(1.0 / r_pow)
                else:
                    sum_m = let(acc[0])
                    sum_du = let(acc[1]) if has_dip else let(0.0)
                    sum_dv = let(acc[2]) if has_dip else let(0.0)
                    dip_sc = let(r_pow * inv_rsq)
                if normals is not None and dipoles is not None:
                    nx, ny, nz = (
                        let(normals[j, 0]), let(normals[j, 1]), let(normals[j, 2])
                    )
                    out[it] += charges[j] * r_pow * sum_m + dipoles[j] * dip_sc * (
                        sum_du * (nx * ux + ny * uy + nz * uz)
                        - sum_dv * (nx * vx + ny * vy + nz * vz)
                    )
                else:
                    out[it] += charges[j] * r_pow * sum_m
            out[it] = c_s * out[it]


ts_laplace_3d_kernel = ts_scalar_3d_kernel.specialize(mode=0)
ts_fractional_laplacian_3d_kernel = ts_scalar_3d_kernel.specialize(mode=1)
ts_biharmonic_3d_kernel = ts_scalar_3d_kernel.specialize(mode=2)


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
    c1: _T_ts, c2: _T_ts, ord_f: _T_ts,  # pyright: ignore
    out: Arr[Fin[_n_tgt], Fin[3], _T_ts],  # pyright: ignore
    *,
    has_ord1: Const[bool] = True,  # pyright: ignore
):
    """Evaluate O(p) target-specific 3D Stokeslet and Navier Kelvinlet."""
    c12 = let(c1 + c2)
    for b in centers.dom:
        cx, cy, cz = let(centers[b, 0]), let(centers[b, 1]), let(centers[b, 2])
        s_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        d_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        e_buf = scratch((Fin[_n_rec + 2],), dtype=_T_ts)
        ab = scratch((Fin[2],), dtype=_T_ts)
        acc = scratch((Fin[8],), dtype=_T_ts)
        for kt in tgt_idx.dom[b]:
            it = let(tgt_idx[b, kt])
            ux = let(targets[it, 0] - cx)
            uy, uz = let(targets[it, 1] - cy), let(targets[it, 2] - cz)
            r2 = let(ux * ux + uy * uy + uz * uz)
            for dd in Fin.loop(3):
                out[it, dd] = 0.0
            for ks in src_idx.dom[b]:
                j = let(src_idx[b, ks])
                vx = let(sources[j, 0] - cx)
                vy, vz = let(sources[j, 1] - cy), let(sources[j, 2] - cz)
                fx, fy, fz = (
                    let(forces[j, 0]), let(forces[j, 1]), let(forces[j, 2])
                )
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
                for ii in Fin.loop(8):
                    acc[ii] = 0.0
                acc[0] = (
                    (c12 - (2.0 / 3.0) * c2) + (c12 - 0.4 * c2) * ab[0]
                    if has_ord1 else (c12 - (2.0 / 3.0) * c2)
                )
                acc[2] = -0.4 * c2 if has_ord1 else 0.0
                for k in l_vals.dom:
                    lf = let(l_vals[k])
                    s_buf[k + 2] = (
                        (2.0 * lf - 1.0) * ab[0] * s_buf[k + 1]
                        - (lf - 1.0) * ab[1] * s_buf[k]
                    ) * inv_l[k]
                    d_buf[k + 2] = ab[0] * d_buf[k + 1] + lf * s_buf[k + 1]
                    e_buf[k + 2] = ab[0] * e_buf[k + 1] + (lf + 1.0) * d_buf[k + 1]
                    c_hi = let(where(lf <= ord_f, c2 / (2.0 * lf + 3.0), 0.0))
                    c_lo, sk = let(c2 / (2.0 * lf - 1.0)), let(s_buf[k + 2])
                    dk_m1, dk = let(d_buf[k + 1]), let(d_buf[k + 2])
                    ek_m2, ek_m1, ek = (
                        let(e_buf[k]), let(e_buf[k + 1]), let(e_buf[k + 2])
                    )
                    acc[0] += (
                        where(lf <= ord_f, c12 * sk, 0.0)
                        - 2.0 * c_hi * sk - c_lo * dk_m1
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
                cu, cv = let(a_uu * uf + a_uv * vf), let(a_uv * uf + a_vv * vf)
                out[it, 0] += a_iso * fx + cu * ux + cv * vx
                out[it, 1] += a_iso * fy + cu * uy + cv * vy
                out[it, 2] += a_iso * fz + cu * uz + cv * vz


_UNIVERSAL_TS_KERNELS: dict[str, Any] = {
    "ts_laplace_3d": ts_laplace_3d_kernel,
    "ts_biharmonic_3d": ts_biharmonic_3d_kernel,
    "ts_elasticity_3d": ts_elasticity_3d_kernel,
    "ts_fractional_laplacian_3d": ts_fractional_laplacian_3d_kernel,
}


def _specialize_uts_kernel(
    kind: str, dtype_str: str, *,
    has_ord1: bool = True, has_dip: bool | None = None,
) -> Any:
    """Specialize one target-specific O(p) ``@kernel`` for dtype and flags."""
    if kind.endswith(("_mono", "_full")):
        base_kind = kind[:-5]
        dip_flag = kind.endswith("_full") if has_dip is None else bool(has_dip)
    else:
        base_kind, dip_flag = kind, False if has_dip is None else bool(has_dip)
    if base_kind not in _UNIVERSAL_TS_KERNELS:
        raise ValueError(f"Unknown universal TS kernel kind: {kind!r}")
    kw: dict[str, Any] = {"T_ts": np.dtype(dtype_str), "has_ord1": bool(has_ord1)}
    if base_kind != "ts_elasticity_3d":
        present = True if dip_flag else None
        kw["normals"] = present
        kw["dipoles"] = present
    return _UNIVERSAL_TS_KERNELS[base_kind].specialize(**kw)


@lru_cache(maxsize=128)
def universal_ts_schedule(
    kind: str, dtype_str: str = "<f8", *, target: str = "c",
    parallel: bool = True, has_ord1: bool = True, has_dip: bool | None = None,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for O(p) TS kernels."""
    kern = _specialize_uts_kernel(
        kind, dtype_str, has_ord1=has_ord1, has_dip=has_dip
    )
    sched = Schedule(kern, target=target).assume(kern.n_rec <= 64)
    if target == "c":
        s_c = sched.parallel(sched.loop("b")) if parallel else sched
        return s_c.with_host_isa()
    return sched.on_groups(sched.loop("b"), axis=0) if target == "opencl" else sched


@lru_cache(maxsize=128)
def native_c_universal_ts_kernel(
    kind: str, dtype_str: str = "<f8", *, parallel: bool = True,
    has_ord1: bool = True, has_dip: bool | None = None,
) -> NativeCKernel:
    """Compile and cache one Native-C universal target-specific Loopty kernel."""
    kern = _specialize_uts_kernel(
        kind, dtype_str, has_ord1=has_ord1, has_dip=has_dip
    )
    return compile_native_c_kernel(
        kern,
        lambda s: (
            (s.assume(kern.n_rec <= 64).parallel(s.loop("b"))
             if parallel else s.assume(kern.n_rec <= 64)).with_host_isa()
        ),
    ).auto_checking_once()


@lru_cache(maxsize=64)
def cached_l_tables(
    n_rec: int, dtype_str: str = "<f8",
) -> tuple[np.ndarray, np.ndarray]:
    """Return cached read-only ``(l_vals, inv_l)``."""
    dt = np.dtype(dtype_str)
    if n_rec <= 0:
        empty = np.empty(0, dtype=dt)
        empty.setflags(write=False)
        return empty, empty
    lv = np.arange(2, n_rec + 2, dtype=np.float64)
    tbls = (
        np.ascontiguousarray(lv, dtype=dt),
        np.ascontiguousarray(1.0 / lv, dtype=dt),
    )
    for arr in tbls:
        arr.setflags(write=False)
    return tbls
