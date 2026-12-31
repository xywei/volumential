# SPDX-License-Identifier: MIT
"""Loopty kernels of the folded List 1 apply (:mod:`.list1_fold`).

The mathematics is written once, in three kernels that run one after the other:

* :func:`list1_fold_sources` adds the mirrored sources of a row with signs,
* :func:`list1_fold_products` multiplies each row by one matrix,
* :func:`list1_fold_targets` adds a row to all its mirrored targets with signs.

One *row* is one product that several mirrored boxes share. The kernels do not
name tiles, chunks or threads. Those are in :func:`list1_fold_schedule`, which
has a Native-C form and an OpenCL form of each kernel. Two more kernels sort the
source modes by parity class and undo the sorting of the target modes.

For host C execution, block-major panel-parallel variants
(:func:`list1_fold_arrange_blk`, :func:`list1_fold_sources_blk`,
:func:`list1_fold_products_direct`, :func:`list1_fold_products_indexed`,
:func:`list1_fold_targets_p`, :func:`list1_fold_finish_p`) keep every
``t_pan[p]`` L1-resident across all rows, eliminate power-of-two L1 cache
aliasing on ``x``, parallelize over independent target panels ``p`` for strong
multi-thread scaling, and fuse gather target accumulation directly into ``u``.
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
    Nat,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
    scratch,
)

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


# n_row_f: shared products; n_sb_f / n_tb_f: source / target boxes; n_blk_f and
# n_j_f: blocks of source modes and modes per block; n_pan_f: panels of target
# modes; n_mem_f: targets served; n_rhs_f: right-hand sides.
_nr_f, _ns_f, _nt_f, _nb_f, _nj_f, _np_f, _nq_f, _nk_f, _ni_f, _no_f = dims(
    "n_row_f n_sb_f n_tb_f n_blk_f n_j_f n_pan_f n_mem_f n_rhs_f n_in_f n_out_f"
)
_xr_f, _xb_f, _ntp_f, _noct_f, _nqp_f = dims(
    "n_xrow_f n_xblk_f n_tpad_f n_oct_f n_qpad_f"
)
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


# {{{ Core kernels (OpenCL + reference schedules)


@kernel
def list1_fold_arrange(
    src: Arr[Fin[_ns_f], Fin[_nk_f], Fin[_ni_f], _T_f],
    rhs: Fin[_nk_f],
    idx: Arr[Fin[_nb_f], Fin[_nj_f], Fin[_ni_f]],
    out: Arr[Fin[_ns_f], Fin[_nb_f], Fin[_nj_f], _T_f],
):
    """Copy the modes of one right-hand side, sorted into blocks."""
    for s in out.dom:
        for b in out.dom[s]:
            for m in out.dom[s, b]:
                out[s, b, m] = src[s, rhs, idx[b, m]]


@kernel
def list1_fold_finish(
    n_tb_f: Nat,
    u: Arr[Fin[n_tb_f], Fin[_ni_f], _T_f],  # noqa: F821  # pyright: ignore
    idx: Arr[Fin[_no_f], Fin[_ni_f]],
    rhs: Fin[_nk_f],
    out: Arr[Fin[n_tb_f], Fin[_nk_f], Fin[_no_f], _T_f],  # noqa: F821  # pyright: ignore
):
    """Copy the target modes of one right-hand side back to their order."""
    for t in out.dom:
        for m in idx.dom:
            out[t, rhs, m] = u[t, idx[m]]


@kernel
def list1_fold_sources(
    src: Arr[Fin[_ns_f], Fin[_nb_f], Fin[_nj_f], _T_f],
    in_box: Arr[Fin[_nr_f], Fin[n_in], Fin[_ns_f]],  # noqa: F821  # pyright: ignore
    in_wt: Arr[Fin[_nr_f], Fin[n_in], _T_f],  # noqa: F821  # pyright: ignore
    in_sgn: Arr[Fin[n_in], Fin[_nb_f], Fin[_nj_f], _T_f],  # noqa: F821  # pyright: ignore
    x: Arr[Fin[_nr_f], Fin[n_in], Fin[_nb_f], Fin[_nj_f], _T_f],  # noqa: F821  # pyright: ignore
    *,
    n_in: Const[int] = 8,  # pyright: ignore
):
    """``x[r, d] = sum_e (-1)**popcount(d & e) w[r, e] sgn[e] src[box[r, e]]``."""
    for r in in_box.dom:
        for b in src.dom[0]:
            for m in src.dom[0, b]:
                folded = _walsh(
                    [
                        in_wt[r, e] * in_sgn[e, b, m] * src[in_box[r, e], b, m]
                        for e in range(n_in)
                    ]
                )
                for d in range(n_in):
                    x[r, d, b, m] = folded[d]


@kernel
def list1_fold_products(
    x: Arr[Fin[_xr_f], Fin[_xb_f], Fin[_nj_f], _T_f],
    x_row: Arr[Fin[_nr_f], Fin[_xr_f]],
    x_blk: Arr[Fin[_np_f], Fin[_xb_f]],
    t_pan: Arr[Fin[_np_f], Fin[_nj_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    y: Arr[Fin[_nr_f], Fin[_np_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """``y[r, p] = x[row[r], blk[p]] @ T[p]``: one product per parity class."""
    for p in x_blk.dom:
        for r in x_row.dom:
            for lane in y.dom[r, p]:
                y[r, p, lane] = reduce_sum(
                    x[x_row[r], x_blk[p], j] * t_pan[p, j, lane]
                    for j in t_pan.dom[p]
                )


@kernel
def list1_fold_targets(
    n_pan_f: Nat,
    y: Arr[Fin[_nr_f], Fin[n_out], Fin[n_pan_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    out_row: Arr[Fin[_nq_f], Fin[_nr_f]],
    out_slot: Arr[Fin[_nq_f], Fin[n_out]],  # noqa: F821  # pyright: ignore
    out_wt: Arr[Fin[_nq_f], _T_f],
    out_sgn: Arr[Fin[n_out], Fin[n_out], _T_f],  # noqa: F821  # pyright: ignore
    out_box: Arr[Fin[_nq_f], Distinct[Fin[_nt_f]]],
    u: Arr[Fin[_nt_f], Fin[n_pan_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    *,
    n_out: Const[int] = 8,  # pyright: ignore
    width: Const[int] = 8,  # pyright: ignore
):
    """``u[box[q]] += w[q] sum_d sgn[slot[q], d] y[row[q], d]``."""
    for q in out_box.dom:
        cf = [let(out_wt[q] * out_sgn[out_slot[q], d]) for d in range(n_out)]
        for p in u.dom[0]:
            for lane in u.dom[0, p]:
                served = cf[0] * y[out_row[q], 0, p, lane]
                for d in range(1, n_out):
                    served = served + cf[d] * y[out_row[q], d, p, lane]
                u[out_box[q], p, lane] += served


# }}}


# {{{ Block-major panel-parallel C kernels (L1-resident t_pan, zero L1 aliasing)


@kernel
def list1_fold_arrange_blk(
    src: Arr[Fin[_ns_f], Fin[_nk_f], Fin[_ni_f], _T_f],
    rhs: Fin[_nk_f],
    idx: Arr[Fin[_nb_f], Fin[_nj_f], Fin[_ni_f]],
    out: Arr[Fin[_nb_f], Fin[_ns_f], Fin[_nj_f], _T_f],
):
    """Copy source modes into block-major ``(n_blk, n_sbox, n_j)`` layout."""
    for b in out.dom:
        for s in out.dom[b]:
            for m in out.dom[b, s]:
                out[b, s, m] = src[s, rhs, idx[b, m]]


@kernel
def list1_fold_sources_blk(
    src: Arr[Fin[_ns_f], Fin[_nb_f], Fin[_nj_f], _T_f],
    in_box: Arr[Fin[_nr_f], Fin[n_in], Fin[_ns_f]],  # noqa: F821  # pyright: ignore
    in_wt: Arr[Fin[_nr_f], Fin[n_in], _T_f],  # noqa: F821  # pyright: ignore
    in_sgn: Arr[Fin[n_in], Fin[_nb_f], Fin[_nj_f], _T_f],  # noqa: F821  # pyright: ignore
    x: Arr[Fin[n_in], Fin[_nb_f], Fin[_nr_f], Fin[_nj_f], _T_f],  # noqa: F821  # pyright: ignore
    *,
    n_in: Const[int] = 8,  # pyright: ignore
):
    """Walsh-fold arranged sources into block-major ``(n_in, n_blk, r, j)``."""
    for r in in_box.dom:
        for b in src.dom[0]:
            for m in src.dom[0, b]:
                folded = _walsh(
                    [
                        in_wt[r, e]
                        * in_sgn[e, b, m]
                        * src[in_box[r, e], b, m]
                        for e in range(n_in)
                    ]
                )
                for d in range(n_in):
                    x[d, b, r, m] = folded[d]


@kernel
def list1_fold_products_direct(
    x: Arr[Fin[_xb_f], Fin[_nr_f], Fin[_nj_f], _T_f],
    x_blk: Arr[Fin[_np_f], Fin[_xb_f]],
    t_pan: Arr[Fin[_np_f], Fin[_nj_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    out_box: Arr[Fin[_nr_f], Distinct[Fin[_ntp_f]]],
    out_wt: Arr[Fin[_nr_f], _T_f],
    u: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """Fused L1-resident panel product + direct target accumulation into ``u``."""
    tmp = scratch((Fin[_np_f], Fin[_nr_f], Fin[width]), dtype=_T_f)  # pyright: ignore
    for p in x_blk.dom:
        for r in out_box.dom:
            for lane in u.dom[p, 0]:
                tmp[p, r, lane] = reduce_sum(
                    x[x_blk[p], r, j] * t_pan[p, j, lane]
                    for j in t_pan.dom[p]
                )
        for r_s in out_box.dom:
            for lane_s in u.dom[p, 0]:
                u[p, out_box[r_s], lane_s] += out_wt[r_s] * tmp[p, r_s, lane_s]


@kernel
def list1_fold_products_indexed_direct(
    x: Arr[Fin[_xb_f], Fin[_xr_f], Fin[_nj_f], _T_f],
    x_row: Arr[Fin[_nr_f], Fin[_xr_f]],
    x_blk: Arr[Fin[_np_f], Fin[_xb_f]],
    t_pan: Arr[Fin[_np_f], Fin[_nj_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    out_box: Arr[Fin[_nr_f], Distinct[Fin[_ntp_f]]],
    out_wt: Arr[Fin[_nr_f], _T_f],
    u: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """Fused L1-resident panel product with row gather + direct accumulation."""
    tmp = scratch((Fin[_np_f], Fin[_nr_f], Fin[width]), dtype=_T_f)  # pyright: ignore
    for p in x_blk.dom:
        for r in x_row.dom:
            for lane in u.dom[p, 0]:
                tmp[p, r, lane] = reduce_sum(
                    x[x_blk[p], x_row[r], j] * t_pan[p, j, lane]
                    for j in t_pan.dom[p]
                )
        for r_s in x_row.dom:
            for lane_s in u.dom[p, 0]:
                u[p, out_box[r_s], lane_s] += out_wt[r_s] * tmp[p, r_s, lane_s]


@kernel
def list1_fold_products_indexed_scatter(
    x: Arr[Fin[_xb_f], Fin[_xr_f], Fin[_nj_f], _T_f],
    x_row: Arr[Fin[_nr_f], Fin[_xr_f]],
    x_blk: Arr[Fin[_np_f], Fin[_xb_f]],
    t_pan: Arr[Fin[_np_f], Fin[_nj_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    y: Arr[Fin[_np_f], Fin[_nr_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """L1-resident panel product into panel-major ``y[p, r, lane]`` for scatter."""
    for p in x_blk.dom:
        for r in x_row.dom:
            for lane in y.dom[p, r]:
                y[p, r, lane] = reduce_sum(
                    x[x_blk[p], x_row[r], j] * t_pan[p, j, lane]
                    for j in t_pan.dom[p]
                )


@kernel
def list1_fold_targets_p(
    n_pan_f: Nat,
    y: Arr[Fin[n_out], Fin[n_pan_f], Fin[_nr_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    out_row: Arr[Fin[_nq_f], Fin[_nr_f]],
    out_slot: Arr[Fin[_nq_f], Fin[n_out]],  # noqa: F821  # pyright: ignore
    out_wt: Arr[Fin[_nq_f], _T_f],
    out_sgn: Arr[Fin[n_out], Fin[n_out], _T_f],  # noqa: F821  # pyright: ignore
    out_box: Arr[Fin[_nq_f], Distinct[Fin[_ntp_f]]],
    u: Arr[Fin[n_pan_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    *,
    n_out: Const[int] = 8,  # pyright: ignore
    width: Const[int] = 8,  # pyright: ignore
):
    """Panel-parallel scatter-add from ``y`` into panel-major ``u``."""
    for p in u.dom:
        for q in out_box.dom:
            cf = [let(out_wt[q] * out_sgn[out_slot[q], d]) for d in range(n_out)]
            for lane in u.dom[p, 0]:
                served = cf[0] * y[0, p, out_row[q], lane]
                for d in range(1, n_out):
                    served = served + cf[d] * y[d, p, out_row[q], lane]
                u[p, out_box[q], lane] += served


@kernel
def list1_fold_finish_p(
    u: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    pan_idx: Arr[Fin[_no_f], Fin[_np_f]],
    lane_idx: Arr[Fin[_no_f], Fin[width]],  # noqa: F821  # pyright: ignore
    rhs: Fin[_nk_f],
    out: Arr[Fin[_nt_f], Fin[_nk_f], Fin[_no_f], _T_f],  # pyright: ignore
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """Copy target modes from panel-major ``u[p, t, lane]`` to ``out[t, rhs, m]``."""
    for t in out.dom:
        for m in pan_idx.dom:
            out[t, rhs, m] = u[pan_idx[m], t, lane_idx[m]]


@kernel
def list1_octant_butterfly_walsh(
    u: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    oct_pan: Arr[Fin[_noct_f], Fin[8], Fin[_np_f]],
    oct_lane: Arr[Fin[_noct_f], Fin[8], Fin[width]],  # noqa: F821  # pyright: ignore
    oct_keep: Arr[Fin[_noct_f], Fin[8], _T_f],
    oct_dst: Arr[Fin[_noct_f], Fin[8], Distinct[Fin[_nqp_f]]],
    out: Arr[Fin[_nt_f], Fin[_nqp_f], _T_f],
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """8-point Walsh octant butterfly reading ``n_oct`` parity tuples from ``u``."""
    for b in out.dom:
        for o in oct_pan.dom:
            w = _walsh(
                [
                    oct_keep[o, p] * u[oct_pan[o, p], b, oct_lane[o, p]]
                    for p in range(8)
                ]
            )
            for r in range(8):
                out[b, oct_dst[o, r]] = w[r]


@kernel
def list1_octant_butterfly_walsh_add(
    u: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    u_self: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821  # pyright: ignore
    oct_pan: Arr[Fin[_noct_f], Fin[8], Fin[_np_f]],
    oct_lane: Arr[Fin[_noct_f], Fin[8], Fin[width]],  # noqa: F821  # pyright: ignore
    oct_keep: Arr[Fin[_noct_f], Fin[8], _T_f],
    oct_dst: Arr[Fin[_noct_f], Fin[8], Distinct[Fin[_nqp_f]]],
    out: Arr[Fin[_nt_f], Fin[_nqp_f], _T_f],
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """8-point Walsh octant butterfly summing ``u + u_self`` per octant point."""
    for b in out.dom:
        for o in oct_pan.dom:
            w = _walsh(
                [
                    oct_keep[o, p]
                    * (
                        u[oct_pan[o, p], b, oct_lane[o, p]]
                        + u_self[oct_pan[o, p], b, oct_lane[o, p]]
                    )
                    for p in range(8)
                ]
            )
            for r in range(8):
                out[b, oct_dst[o, r]] = w[r]


# }}}


_KERNELS: dict[str, Any] = {
    "arrange": list1_fold_arrange,
    "sources": list1_fold_sources,
    "products": list1_fold_products,
    "targets": list1_fold_targets,
    "finish": list1_fold_finish,
    "arrange_blk": list1_fold_arrange_blk,
    "sources_blk": list1_fold_sources_blk,
    "products_direct": list1_fold_products_direct,
    "products_indexed_direct": list1_fold_products_indexed_direct,
    "products_indexed_scatter": list1_fold_products_indexed_scatter,
    "targets_p": list1_fold_targets_p,
    "finish_p": list1_fold_finish_p,
    "octant_butterfly_walsh": list1_octant_butterfly_walsh,
    "octant_butterfly_walsh_add": list1_octant_butterfly_walsh_add,
}


# {{{ schedules


def _made(sched: Schedule, name: str) -> Any:
    """Return the handle of a loop that ``expand_reduction`` made."""
    return sched.loop(name)


def _tiled_products(
    sched: Schedule, kern: Any, rows: int
) -> tuple[Schedule, Any, Any, Any]:
    """Keep the sums of *rows* rows and one panel in registers.

    The number of rows must be a multiple of *rows*. Also returned are the loops
    over the tiles, and over the rows and the lanes of the additions.
    """
    sched = sched.expand_reduction(kern.y, into="acc", over=(kern.r, kern.lane))
    sched = sched.assume(kern.n_row_f % rows == 0)
    # Three nests now: set the sums to zero, add, store.
    zero, add = _made(sched, "r_zero"), _made(sched, "r_acc")
    lane_zero, lane_add = _made(sched, "lane_zero"), _made(sched, "lane_acc")
    for loop in (zero, add, kern.r):
        sched = sched.split(loop, rows)
    sched = (
        sched.interchange(
            zero.outer,
            add.outer,
            kern.r.outer,
            kern.p,
            kern.j,
            zero.inner,
            add.inner,
            kern.r.inner,
            lane_zero,
            lane_add,
            kern.lane,
        )
        .fuse(zero.outer, add.outer, kern.r.outer)
        .contract(sched.acc, lambda r, p, lane: (r % rows, lane))
    )
    return sched, zero.outer, add.inner, lane_add


def _tiled_panel_products_direct(
    sched: Schedule, kern: Any, rows: int, *, parallel: bool = True
) -> Schedule:
    """Panel-parallel, L1-resident ``t_pan`` schedule with fused ``u +=`` store."""
    sched = sched.expand_reduction(kern.tmp, over=(kern.r, kern.lane))
    sched = sched.assume(kern.n_row_f % rows == 0)
    zero, add = _made(sched, "r_zero"), kern.r
    lane_zero, lane_add = _made(sched, "lane_zero"), kern.lane
    for loop in (zero, add, kern.r_s):
        sched = sched.split(loop, rows)
    sched = (
        sched.interchange(
            kern.p,
            zero.outer,
            add.outer,
            kern.r_s.outer,
            kern.j,
            zero.inner,
            add.inner,
            kern.r_s.inner,
            lane_zero,
            lane_add,
            kern.lane_s,
        )
        .fuse(zero.outer, add.outer, kern.r_s.outer)
        .contract(kern.tmp)
    )
    if parallel:
        sched = sched.parallel(kern.p)
    return sched.unroll(add.inner).simd(lane_add).with_host_isa()


def _tiled_panel_products_scatter(
    sched: Schedule, kern: Any, rows: int, *, parallel: bool = True
) -> Schedule:
    """Panel-parallel, L1-resident ``t_pan`` schedule writing panel-major ``y``."""
    sched = sched.expand_reduction(kern.y, into="acc", over=(kern.r, kern.lane))
    sched = sched.assume(kern.n_row_f % rows == 0)
    zero, add = _made(sched, "r_zero"), _made(sched, "r_acc")
    lane_zero, lane_add = _made(sched, "lane_zero"), _made(sched, "lane_acc")
    for loop in (zero, add, kern.r):
        sched = sched.split(loop, rows)
    sched = (
        sched.interchange(
            kern.p,
            zero.outer,
            add.outer,
            kern.r.outer,
            kern.j,
            zero.inner,
            add.inner,
            kern.r.inner,
            lane_zero,
            lane_add,
            kern.lane,
        )
        .fuse(zero.outer, add.outer, kern.r.outer)
        .contract(sched.acc)
    )
    if parallel:
        sched = sched.parallel(kern.p)
    return sched.unroll(add.inner).simd(lane_add).with_host_isa()


def _native_c(
    kind: str, sched: Schedule, kern: Any, rows: int, *, parallel: bool = True
) -> Schedule:
    """Threads over boxes, panels, or row tiles, with SIMD vector lanes inside."""
    if kind == "products":
        sched, tiles, row, lane = _tiled_products(sched, kern, rows)
        if parallel:
            sched = sched.parallel(tiles)
        return sched.unroll(row).simd(lane).with_host_isa()
    if kind in ("products_direct", "products_indexed_direct"):
        return _tiled_panel_products_direct(sched, kern, rows, parallel=parallel)
    if kind == "products_indexed_scatter":
        return _tiled_panel_products_scatter(sched, kern, rows, parallel=parallel)
    if kind == "sources":
        sched = sched.split(kern.r, rows)
        if parallel:
            sched = sched.parallel(kern.r.outer)
        sched = sched.simd(kern.m)
    elif kind == "sources_blk":
        if parallel:
            sched = sched.parallel(kern.r)
        sched = sched.simd(kern.m)
    elif kind == "targets":
        if parallel:
            sched = sched.parallel(kern.q)
        sched = sched.simd(kern.lane)
    elif kind == "targets_p":
        if parallel:
            sched = sched.parallel(kern.p)
        sched = sched.simd(kern.lane)
    elif kind == "arrange_blk":
        if parallel:
            sched = sched.parallel(kern.b)
        sched = sched.simd(kern.m)
    elif kind == "finish_p":
        sched = sched.assume(kern.n_tb_f <= kern.n_tpad_f)
        if parallel:
            sched = sched.parallel(kern.t)
    elif kind in ("octant_butterfly_walsh", "octant_butterfly_walsh_add"):
        sched = sched.assume(kern.n_tb_f <= kern.n_tpad_f)
        if parallel:
            sched = sched.parallel(kern.b)
    elif parallel:
        sched = sched.parallel(kern.s if kind == "arrange" else kern.t)
    return sched.with_host_isa()


def _opencl(kind: str, sched: Schedule, kern: Any, rows: int, wg: int) -> Schedule:
    """One group per box or tile of rows; with ``wg > 1`` items inside."""
    if kind == "products":
        if wg <= 1:
            sched, tiles, _, _ = _tiled_products(sched, kern, rows)
            return sched.on_groups(tiles)
        return (
            sched.assume(kern.n_row_f % rows == 0)
            .split(kern.r, rows)
            .on_groups(kern.r.outer, axis=0)
            .on_groups(kern.p, axis=1)
            .on_items(kern.lane, axis=0)
            .on_items(kern.r.inner, axis=1)
        )
    if kind == "targets":
        sched = sched.on_groups(kern.q, axis=0)
        if wg > 1:
            sched = sched.on_groups(kern.p, axis=1).on_items(kern.lane, axis=0)
        return sched
    box = {"arrange": "s", "sources": "r", "finish": "t"}[kind]
    sched = sched.on_groups(getattr(kern, box), axis=0)
    if wg > 1:
        if kind != "finish":
            sched = sched.on_groups(kern.b, axis=1)
        sched = sched.split(kern.m, wg).on_items(kern.m.inner, axis=0)
    return sched


@lru_cache(maxsize=128)
def list1_fold_schedule(
    kind: str,
    dtype_str: str,
    *,
    target: str,
    rows: int = 8,
    wg: int = 1,
    sizes: tuple[tuple[str, int], ...] = (),
) -> Schedule:
    """Return the checked schedule of one kernel.

    :arg kind: ``"arrange"``, ``"sources"``, ``"products"``, ``"targets"``,
        ``"finish"``, or one of the host block-major variants.
    :arg dtype_str: a real dtype; the plan passes complex modes as real pairs.
    :arg target: ``"c"`` or ``"opencl"``.
    :arg rows: rows of a register tile (C) or of a work group (OpenCL).
    :arg wg: work items per group for OpenCL; 1 is the form for CPUs.
    :arg sizes: values of ``n_in``, ``n_out`` and ``width`` where they occur.
    """
    kern = _KERNELS[kind].specialize(T_f=np.dtype(dtype_str), **dict(sizes))
    sched = Schedule(kern, target=target)
    if target == "c":
        return _native_c(kind, sched, kern, rows)
    return _opencl(kind, sched, kern, rows, wg)


@lru_cache(maxsize=256)
def native_c_fold_kernel(
    kind: str,
    dtype_str: str,
    rows: int,
    sizes: tuple[tuple[str, int], ...] = (),
    *,
    parallel: bool = True,
) -> NativeCKernel:
    """Compile (once) the Native-C form of one kernel."""
    kern = _KERNELS[kind].specialize(T_f=np.dtype(dtype_str), **dict(sizes))
    return compile_native_c_kernel(
        kern,
        lambda sched: _native_c(kind, sched, kern, rows, parallel=bool(parallel)),
        openmp=bool(parallel),
    )


# }}}
