# SPDX-License-Identifier: MIT
"""Loopty Native-C kernels of the folded List 1 apply (:mod:`.list1_fold`).

Both kernels work on *chunks* of rows. One row is one product that several
mirrored boxes share. A chunk is handled by one thread, with its packed data in
thread-private scratch, and it ends in products of a small matrix with register
tiles of ``tile_r`` rows by ``width`` columns.
"""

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

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


_nc_f, _ns_f, _nt_f, _nj_f, _ng_f = dims("nc_f ns_f nt_f nj_f ng_f")
_mem_f = Ragged("mem_f")
_T_f = DType("T_f")


def _walsh(vals: list[Any]) -> list[Any]:
    """Return ``out[d] = sum_e (-1)**popcount(d & e) * vals[e]``."""
    n = len(vals)
    out = [let(val) for val in vals]
    step = 1
    while step < n:
        nxt = list(out)
        for i in range(n):
            if not i & step:
                nxt[i] = let(out[i] + out[i | step])
                nxt[i | step] = let(out[i] - out[i | step])
        out = nxt
        step *= 2
    return out


@kernel
def list1_fold_gather_c(
    src: Arr[Fin[_ns_f], Fin[n_src], _T_f],  # noqa: F821  # pyright: ignore
    slot_box: Arr[Fin[_nc_f], Fin[_ng_f], Fin[tile_r], Fin[n_slot], Fin[_ns_f]],  # noqa: F821  # pyright: ignore
    slot_wt: Arr[Fin[_nc_f], Fin[_ng_f], Fin[tile_r], Fin[n_slot], _T_f],  # noqa: F821  # pyright: ignore
    x_idx: Arr[Fin[8], Fin[_nj_f], Fin[n_slot * n_src]],  # noqa: F821  # pyright: ignore
    pan_cls: Arr[Fin[n_pan], Fin[8]],  # noqa: F821  # pyright: ignore
    t_pan: Arr[Fin[n_pan], Fin[_nj_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    out_row: Arr[Fin[_nc_f], _mem_f, Fin[tiles * tile_r]],  # noqa: F821  # pyright: ignore
    out_box: Arr[Fin[_nc_f], _mem_f, Distinct[Fin[_nt_f]]],  # pyright: ignore
    u: Arr[Fin[_nt_f], Fin[n_pan], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    *,
    n_src: Const[int] = 8,  # pyright: ignore
    n_slot: Const[int] = 8,  # pyright: ignore
    n_pan: Const[int] = 8,  # pyright: ignore
    tiles: Const[int] = 2,  # pyright: ignore
    tile_r: Const[int] = 12,  # pyright: ignore
    width: Const[int] = 8,  # pyright: ignore
):
    """Add mirrored sources of one target first, then multiply per parity class.

    A chunk has ``_ng_f <= tiles`` register tiles.
    """
    for c in slot_box.dom:
        if _ng_f <= tiles:
            x = scratch((tiles * tile_r, n_slot * n_src), dtype=_T_f)
            y = scratch((tiles * tile_r, n_pan, width), dtype=_T_f)
            for gr in slot_box.dom[c]:
                for r in slot_box.dom[c, gr]:
                    boxes = [slot_box[c, gr, r, e] for e in range(n_slot)]
                    wts = [slot_wt[c, gr, r, e] for e in range(n_slot)]
                    for m in src.dom[0]:
                        folded = _walsh(
                            [wts[e] * src[boxes[e], m] for e in range(n_slot)]
                        )
                        for d in range(n_slot):
                            x[gr * tile_r + r, d * n_src + m] = folded[d]
            for p in pan_cls.dom:
                k = pan_cls[p]
                for g in slot_box.dom[c]:
                    acc = scratch((tile_r, width), dtype=_T_f)
                    for b0 in acc.dom:
                        for l0 in acc.dom[b0]:
                            acc[b0, l0] = 0.0
                    for j in x_idx.dom[k]:
                        ij = x_idx[k, j]
                        for b in acc.dom:
                            xv = x[g * tile_r + b, ij]
                            for lane in acc.dom[b]:
                                acc[b, lane] += xv * t_pan[p, j, lane]
                    for b1 in acc.dom:
                        for l1 in acc.dom[b1]:
                            y[g * tile_r + b1, p, l1] = acc[b1, l1]
            for q in out_row.dom[c]:
                ro = out_row[c, q]
                tb = out_box[c, q]
                for p2 in u.dom[tb]:
                    for l2 in u.dom[tb, p2]:
                        u[tb, p2, l2] += y[ro, p2, l2]


@kernel
def list1_fold_scatter_c(
    src: Arr[Fin[_ns_f], Fin[n_src], _T_f],  # noqa: F821  # pyright: ignore
    row_box: Arr[Fin[_nc_f], Fin[_ng_f], Fin[tile_r], Fin[_ns_f]],  # noqa: F821  # pyright: ignore
    x_idx: Arr[Fin[8], Fin[_nj_f], Fin[n_src]],  # noqa: F821  # pyright: ignore
    pan_cls: Arr[Fin[n_slot], Fin[n_pan], Fin[8]],  # noqa: F821  # pyright: ignore
    t_pan: Arr[Fin[n_slot], Fin[n_pan], Fin[_nj_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    slot_sgn: Arr[Fin[n_slot], Fin[n_slot], _T_f],  # noqa: F821  # pyright: ignore
    out_row: Arr[Fin[_nc_f], _mem_f, Fin[tiles * tile_r]],  # noqa: F821  # pyright: ignore
    out_slot: Arr[Fin[_nc_f], _mem_f, Fin[n_slot]],  # noqa: F821  # pyright: ignore
    out_wt: Arr[Fin[_nc_f], _mem_f, _T_f],  # pyright: ignore
    out_box: Arr[Fin[_nc_f], _mem_f, Distinct[Fin[_nt_f]]],  # pyright: ignore
    u: Arr[Fin[_nt_f], Fin[n_pan], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    *,
    n_src: Const[int] = 8,  # pyright: ignore
    n_slot: Const[int] = 8,  # pyright: ignore
    n_pan: Const[int] = 8,  # pyright: ignore
    tiles: Const[int] = 2,  # pyright: ignore
    tile_r: Const[int] = 12,  # pyright: ignore
    width: Const[int] = 8,  # pyright: ignore
):
    """Multiply one source per parity class, then serve all its mirrored targets.

    A chunk has ``_ng_f <= tiles`` register tiles.
    """
    for c in row_box.dom:
        if _ng_f <= tiles:
            y = scratch((tiles * tile_r, n_slot, n_pan, width), dtype=_T_f)
            for d in pan_cls.dom:
                for p in pan_cls.dom[d]:
                    k = pan_cls[d, p]
                    for g in row_box.dom[c]:
                        acc = scratch((tile_r, width), dtype=_T_f)
                        for b0 in acc.dom:
                            for l0 in acc.dom[b0]:
                                acc[b0, l0] = 0.0
                        for j in x_idx.dom[k]:
                            ij = x_idx[k, j]
                            for b in acc.dom:
                                xv = src[row_box[c, g, b], ij]
                                for lane in acc.dom[b]:
                                    acc[b, lane] += xv * t_pan[d, p, j, lane]
                        for b1 in acc.dom:
                            for l1 in acc.dom[b1]:
                                y[g * tile_r + b1, d, p, l1] = acc[b1, l1]
            for q in out_row.dom[c]:
                ro = out_row[c, q]
                sl = out_slot[c, q]
                tb = out_box[c, q]
                cf = [let(out_wt[c, q] * slot_sgn[sl, d1]) for d1 in range(n_slot)]
                for p2 in u.dom[tb]:
                    for l2 in u.dom[tb, p2]:
                        served = cf[0] * y[ro, 0, p2, l2]
                        for d1 in range(1, n_slot):
                            served = served + cf[d1] * y[ro, d1, p2, l2]
                        u[tb, p2, l2] += served


def _schedule(
    sched: Schedule, kern: Any, lanes: tuple[str, ...], *, real: bool
) -> Schedule:
    """Threads over chunks, register tiles unrolled, vector lanes inside."""
    sched = sched.parallel(kern.c)
    if real:
        sched = sched.unroll(kern.b)
        for lane in lanes:
            sched = sched.simd(getattr(kern, lane))
    return sched.with_host_isa()


_KINDS: dict[str, tuple[Any, tuple[str, ...]]] = {
    "gather": (list1_fold_gather_c, ("m", "lane", "l2")),
    "scatter": (list1_fold_scatter_c, ("lane", "l2")),
}


def list1_fold_schedule(kind: str, dtype: Any, **sizes: int) -> Schedule:
    """Return the checked C schedule of the ``"gather"`` or ``"scatter"`` kernel."""
    kern, lanes = _KINDS[kind]
    dt = np.dtype(dtype)
    k = kern.specialize(T_f=dt, **sizes)
    return _schedule(Schedule(k, target="c"), k, lanes, real=dt.kind != "c")


@lru_cache(maxsize=64)
def fold_kernel(
    kind: str, dtype_str: str, sizes: tuple[tuple[str, int], ...]
) -> NativeCKernel:
    """Compile (once per shape) the ``"gather"`` or ``"scatter"`` kernel."""
    kern, lanes = _KINDS[kind]
    dt = np.dtype(dtype_str)
    k = kern.specialize(T_f=dt, **dict(sizes))
    return compile_native_c_kernel(
        k, lambda sched: _schedule(sched, k, lanes, real=dt.kind != "c")
    )
