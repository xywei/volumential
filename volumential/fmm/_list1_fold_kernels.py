# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportUndefinedVariable=false
"""Loopty kernels and checked schedules for the folded List 1 apply."""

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


_nr_f, _ns_f, _nt_f, _nb_f, _nj_f, _np_f, _nq_f, _nk_f, _ni_f, _no_f = dims(
    "n_row_f n_sb_f n_tb_f n_blk_f n_j_f n_pan_f n_mem_f n_rhs_f n_in_f n_out_f"
)
_xr_f, _xb_f, _ntp_f, _noct_f, _nqp_f = dims(
    "n_xrow_f n_xblk_f n_tpad_f n_oct_f n_qpad_f"
)
_T_f = DType("T_f")


def _walsh(vals: list[Any]) -> list[Any]:
    """Return ``out[d] = sum_e (-1)**popcount(d & e) * vals[e]``."""
    out, step = [let(val) for val in vals], 1
    while step < len(out):
        nxt = list(out)
        for i in range(len(out)):
            if not i & step:
                nxt[i] = let(out[i] + out[i | step])
                nxt[i | step] = let(out[i] - out[i | step])
        out, step = nxt, step * 2
    return out


def _sum_terms(vals: list[Any]) -> Any:
    """Return left-folded sum of non-empty Loopty expression list *vals*."""
    acc = vals[0]
    for v in vals[1:]:
        acc = acc + v
    return acc


@kernel
def list1_fold_arrange(
    src: Arr[Fin[_ns_f], Fin[_nk_f], Fin[_ni_f], _T_f], rhs: Fin[_nk_f],
    idx: Arr[Fin[_nb_f], Fin[_nj_f], Fin[_ni_f]],
    out: Arr[Fin[_ns_f], Fin[_nb_f], Fin[_nj_f], _T_f],
):
    """Copy source modes of one right-hand side sorted into parity blocks."""
    for s in out.dom:
        for b in out.dom[s]:
            for m in out.dom[s, b]:
                out[s, b, m] = src[s, rhs, idx[b, m]]


@kernel
def list1_fold_finish(
    n_tb_f: Nat, u: Arr[Fin[n_tb_f], Fin[_ni_f], _T_f],  # noqa: F821
    idx: Arr[Fin[_no_f], Fin[_ni_f]], rhs: Fin[_nk_f],
    out: Arr[Fin[n_tb_f], Fin[_nk_f], Fin[_no_f], _T_f],  # noqa: F821
):
    """Copy target modes of one right-hand side back to caller mode order."""
    for t in out.dom:
        for m in idx.dom:
            out[t, rhs, m] = u[t, idx[m]]


@kernel
def list1_fold_sources(
    src: Arr[Fin[_ns_f], Fin[_nb_f], Fin[_nj_f], _T_f],
    in_box: Arr[Fin[_nr_f], Fin[n_in], Fin[_ns_f]],  # noqa: F821
    in_wt: Arr[Fin[_nr_f], Fin[n_in], _T_f],  # noqa: F821
    in_sgn: Arr[Fin[n_in], Fin[_nb_f], Fin[_nj_f], _T_f],  # noqa: F821
    x: Arr[Fin[_nr_f], Fin[n_in], Fin[_nb_f], Fin[_nj_f], _T_f],  # noqa: F821
    *, n_in: Const[int] = 8,
):
    """Walsh-fold mirrored sources into ``x[r, d, b, m]``."""
    for r in in_box.dom:
        for b in src.dom[0]:
            for m in src.dom[0, b]:
                f = _walsh([
                    in_wt[r, e] * in_sgn[e, b, m] * src[in_box[r, e], b, m]
                    for e in range(n_in)
                ])
                for d in range(n_in):
                    x[r, d, b, m] = f[d]


@kernel
def list1_fold_products(
    x: Arr[Fin[_xr_f], Fin[_xb_f], Fin[_nj_f], _T_f],
    x_row: Arr[Fin[_nr_f], Fin[_xr_f]], x_blk: Arr[Fin[_np_f], Fin[_xb_f]],
    t_pan: Arr[Fin[_np_f], Fin[_nj_f], Fin[width], _T_f],  # noqa: F821
    y: Arr[Fin[_nr_f], Fin[_np_f], Fin[width], _T_f],  # noqa: F821
    *, width: Const[int] = 8,
):
    """Compute ``y[r, p] = x[row[r], blk[p]] @ T[p]`` per parity panel."""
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
    y: Arr[Fin[_nr_f], Fin[n_out], Fin[n_pan_f], Fin[width], _T_f],  # noqa: F821
    out_row: Arr[Fin[_nq_f], Fin[_nr_f]],
    out_slot: Arr[Fin[_nq_f], Fin[n_out]],  # noqa: F821
    out_wt: Arr[Fin[_nq_f], _T_f],
    out_sgn: Arr[Fin[n_out], Fin[n_out], _T_f],  # noqa: F821
    out_box: Arr[Fin[_nq_f], Distinct[Fin[_nt_f]]],
    u: Arr[Fin[_nt_f], Fin[n_pan_f], Fin[width], _T_f],  # noqa: F821
    *, n_out: Const[int] = 8, width: Const[int] = 8,
):
    """Scatter-add Walsh-signed rows from ``y`` into target boxes ``u``."""
    for q in out_box.dom:
        cf = [let(out_wt[q] * out_sgn[out_slot[q], d]) for d in range(n_out)]
        for p in u.dom[0]:
            for lane in u.dom[0, p]:
                u[out_box[q], p, lane] += _sum_terms(
                    [cf[d] * y[out_row[q], d, p, lane] for d in range(n_out)]
                )


@kernel
def list1_fold_arrange_blk(
    src: Arr[Fin[_ns_f], Fin[_nk_f], Fin[_ni_f], _T_f], rhs: Fin[_nk_f],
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
    in_box: Arr[Fin[_nr_f], Fin[n_in], Fin[_ns_f]],  # noqa: F821
    in_wt: Arr[Fin[_nr_f], Fin[n_in], _T_f],  # noqa: F821
    in_sgn: Arr[Fin[n_in], Fin[_nb_f], Fin[_nj_f], _T_f],  # noqa: F821
    x: Arr[Fin[n_in], Fin[_nb_f], Fin[_nr_f], Fin[_nj_f], _T_f],  # noqa: F821
    *, n_in: Const[int] = 8,
):
    """Walsh-fold arranged sources into block-major ``(n_in, n_blk, r, j)``."""
    for r in in_box.dom:
        for b in src.dom[0]:
            for m in src.dom[0, b]:
                f = _walsh([
                    in_wt[r, e] * in_sgn[e, b, m] * src[in_box[r, e], b, m]
                    for e in range(n_in)
                ])
                for d in range(n_in):
                    x[d, b, r, m] = f[d]


@kernel
def list1_fold_products_direct(
    x: Arr[Fin[_xb_f], Fin[_nr_f], Fin[_nj_f], _T_f],
    x_blk: Arr[Fin[_np_f], Fin[_xb_f]],
    t_pan: Arr[Fin[_np_f], Fin[_nj_f], Fin[width], _T_f],  # noqa: F821
    out_box: Arr[Fin[_nr_f], Distinct[Fin[_ntp_f]]], out_wt: Arr[Fin[_nr_f], _T_f],
    u: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821
    *, width: Const[int] = 8,
):
    """Fused L1-resident panel product + direct target accumulation into ``u``."""
    tmp = scratch((Fin[_np_f], Fin[_nr_f], Fin[width]), dtype=_T_f)
    for p in x_blk.dom:
        for r in out_box.dom:
            for lane in u.dom[p, 0]:
                tmp[p, r, lane] = reduce_sum(
                    x[x_blk[p], r, j] * t_pan[p, j, lane] for j in t_pan.dom[p]
                )
        for r_s in out_box.dom:
            for lane_s in u.dom[p, 0]:
                u[p, out_box[r_s], lane_s] += out_wt[r_s] * tmp[p, r_s, lane_s]


@kernel
def list1_fold_products_indexed_direct(
    x: Arr[Fin[_xb_f], Fin[_xr_f], Fin[_nj_f], _T_f],
    x_row: Arr[Fin[_nr_f], Fin[_xr_f]], x_blk: Arr[Fin[_np_f], Fin[_xb_f]],
    t_pan: Arr[Fin[_np_f], Fin[_nj_f], Fin[width], _T_f],  # noqa: F821
    out_box: Arr[Fin[_nr_f], Distinct[Fin[_ntp_f]]], out_wt: Arr[Fin[_nr_f], _T_f],
    u: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821
    *, width: Const[int] = 8,
):
    """Fused L1-resident panel product with row gather + direct accumulation."""
    tmp = scratch((Fin[_np_f], Fin[_nr_f], Fin[width]), dtype=_T_f)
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
    x_row: Arr[Fin[_nr_f], Fin[_xr_f]], x_blk: Arr[Fin[_np_f], Fin[_xb_f]],
    t_pan: Arr[Fin[_np_f], Fin[_nj_f], Fin[width], _T_f],  # noqa: F821
    y: Arr[Fin[_np_f], Fin[_nr_f], Fin[width], _T_f],  # noqa: F821
    *, width: Const[int] = 8,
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
    y: Arr[Fin[n_out], Fin[n_pan_f], Fin[_nr_f], Fin[width], _T_f],  # noqa: F821
    out_row: Arr[Fin[_nq_f], Fin[_nr_f]],
    out_slot: Arr[Fin[_nq_f], Fin[n_out]],  # noqa: F821
    out_wt: Arr[Fin[_nq_f], _T_f],
    out_sgn: Arr[Fin[n_out], Fin[n_out], _T_f],  # noqa: F821
    out_box: Arr[Fin[_nq_f], Distinct[Fin[_ntp_f]]],
    u: Arr[Fin[n_pan_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821
    *, n_out: Const[int] = 8, width: Const[int] = 8,
):
    """Panel-parallel scatter-add from ``y`` into panel-major ``u``."""
    for p in u.dom:
        for q in out_box.dom:
            cf = [let(out_wt[q] * out_sgn[out_slot[q], d]) for d in range(n_out)]
            for lane in u.dom[p, 0]:
                u[p, out_box[q], lane] += _sum_terms(
                    [cf[d] * y[d, p, out_row[q], lane] for d in range(n_out)]
                )


@kernel
def list1_fold_finish_p(
    u: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821
    pan_idx: Arr[Fin[_no_f], Fin[_np_f]],
    lane_idx: Arr[Fin[_no_f], Fin[width]],  # noqa: F821
    rhs: Fin[_nk_f], out: Arr[Fin[_nt_f], Fin[_nk_f], Fin[_no_f], _T_f],
    *, width: Const[int] = 8,
):
    """Copy target modes from panel-major ``u[p, t, lane]`` to ``out[t, rhs, m]``."""
    for t in out.dom:
        for m in pan_idx.dom:
            out[t, rhs, m] = u[pan_idx[m], t, lane_idx[m]]


@kernel
def list1_octant_butterfly_walsh(
    u: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821
    oct_pan: Arr[Fin[_noct_f], Fin[8], Fin[_np_f]],
    oct_lane: Arr[Fin[_noct_f], Fin[8], Fin[width]],  # noqa: F821
    oct_keep: Arr[Fin[_noct_f], Fin[8], _T_f],
    oct_dst: Arr[Fin[_noct_f], Fin[8], Distinct[Fin[_nqp_f]]],
    out: Arr[Fin[_nt_f], Fin[_nqp_f], _T_f], *, width: Const[int] = 8,
):
    """8-point Walsh octant butterfly reading ``n_oct`` parity tuples from ``u``."""
    for b in out.dom:
        for o in oct_pan.dom:
            w = _walsh([
                oct_keep[o, p] * u[oct_pan[o, p], b, oct_lane[o, p]]
                for p in range(8)
            ])
            for r in range(8):
                out[b, oct_dst[o, r]] = w[r]


@kernel
def list1_octant_butterfly_walsh_add(
    u: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821
    u_self: Arr[Fin[_np_f], Fin[_ntp_f], Fin[width], _T_f],  # noqa: F821
    oct_pan: Arr[Fin[_noct_f], Fin[8], Fin[_np_f]],
    oct_lane: Arr[Fin[_noct_f], Fin[8], Fin[width]],  # noqa: F821
    oct_keep: Arr[Fin[_noct_f], Fin[8], _T_f],
    oct_dst: Arr[Fin[_noct_f], Fin[8], Distinct[Fin[_nqp_f]]],
    out: Arr[Fin[_nt_f], Fin[_nqp_f], _T_f], *, width: Const[int] = 8,
):
    """8-point Walsh octant butterfly summing ``u + u_self`` per octant point."""
    for b in out.dom:
        for o in oct_pan.dom:
            w = _walsh([
                oct_keep[o, p] * (
                    u[oct_pan[o, p], b, oct_lane[o, p]]
                    + u_self[oct_pan[o, p], b, oct_lane[o, p]]
                )
                for p in range(8)
            ])
            for r in range(8):
                out[b, oct_dst[o, r]] = w[r]


_KERNELS: dict[str, Any] = {
    "arrange": list1_fold_arrange, "sources": list1_fold_sources,
    "products": list1_fold_products, "targets": list1_fold_targets,
    "finish": list1_fold_finish, "arrange_blk": list1_fold_arrange_blk,
    "sources_blk": list1_fold_sources_blk,
    "products_direct": list1_fold_products_direct,
    "products_indexed_direct": list1_fold_products_indexed_direct,
    "products_indexed_scatter": list1_fold_products_indexed_scatter,
    "targets_p": list1_fold_targets_p, "finish_p": list1_fold_finish_p,
    "octant_butterfly_walsh": list1_octant_butterfly_walsh,
    "octant_butterfly_walsh_add": list1_octant_butterfly_walsh_add,
}
_C_SIMPLE: dict[str, tuple[str, str | None, bool]] = {
    "arrange": ("s", None, False), "finish": ("t", None, False),
    "arrange_blk": ("b", "m", False), "sources_blk": ("r", "m", False),
    "targets": ("q", "lane", False), "targets_p": ("p", "lane", False),
    "finish_p": ("t", None, True), "octant_butterfly_walsh": ("b", None, True),
    "octant_butterfly_walsh_add": ("b", None, True),
}


def _tile_products(
    sched: Schedule, kern: Any, rows: int, *, direct: bool = False,
    panel_outer: bool = False,
) -> tuple[Schedule, Any, Any, Any]:
    """Tile a product kernel into register-resident ``rows x width`` accumulators."""
    if direct:
        sched = sched.expand_reduction(kern.tmp, over=(kern.r, kern.lane))
        z, a, s = sched.loop("r_zero"), kern.r, kern.r_s
        lz, la, ls, buf = sched.loop("lane_zero"), kern.lane, kern.lane_s, kern.tmp
    else:
        sched = sched.expand_reduction(kern.y, into="acc", over=(kern.r, kern.lane))
        z, a, s = sched.loop("r_zero"), sched.loop("r_acc"), kern.r
        lz, la = sched.loop("lane_zero"), sched.loop("lane_acc")
        ls, buf = kern.lane, sched.acc
    sched = sched.assume(kern.n_row_f % rows == 0)
    for lp in (z, a, s):
        sched = sched.split(lp, rows)
    outer = (
        (kern.p, z.outer, a.outer, s.outer)
        if panel_outer
        else (z.outer, a.outer, s.outer, kern.p)
    )
    sched = sched.interchange(
        *outer, kern.j, z.inner, a.inner, s.inner, lz, la, ls
    ).fuse(z.outer, a.outer, s.outer)
    sched = (
        sched.contract(buf) if panel_outer
        else sched.contract(buf, lambda r, p, lane: (r % rows, lane))
    )
    return sched, (kern.p if panel_outer else z.outer), a.inner, la


def _native_c(
    kind: str, sched: Schedule, kern: Any, rows: int, *, parallel: bool = True
) -> Schedule:
    """Schedule one fold kernel for Native C with OpenMP and host SIMD."""
    if kind.startswith("products"):
        sched, par_lp, row, lane = _tile_products(
            sched, kern, rows, direct=kind.endswith("_direct"),
            panel_outer=kind != "products",
        )
        sched = sched.parallel(par_lp) if parallel else sched
        return sched.unroll(row).simd(lane).with_host_isa()
    if kind == "sources":
        sched = sched.split(kern.r, rows)
        sched = sched.parallel(kern.r.outer) if parallel else sched
        return sched.simd(kern.m).with_host_isa()
    par_name, simd_name, need_tpad = _C_SIMPLE[kind]
    if need_tpad:
        sched = sched.assume(kern.n_tb_f <= kern.n_tpad_f)
    if parallel:
        sched = sched.parallel(getattr(kern, par_name))
    if simd_name is not None:
        sched = sched.simd(getattr(kern, simd_name))
    return sched.with_host_isa()


def _opencl(kind: str, sched: Schedule, kern: Any, rows: int, wg: int) -> Schedule:
    """Schedule one fold kernel for OpenCL (CPU ``wg == 1`` or GPU ``wg > 1``)."""
    if kind == "products":
        if wg <= 1:
            sched, tiles, _, _ = _tile_products(sched, kern, rows)
            return sched.on_groups(tiles)
        return (
            sched.assume(kern.n_row_f % rows == 0).split(kern.r, rows)
            .on_groups(kern.r.outer, axis=0).on_groups(kern.p, axis=1)
            .on_items(kern.lane, axis=0).on_items(kern.r.inner, axis=1)
        )
    if kind == "targets":
        sched = sched.on_groups(kern.q, axis=0)
        return (
            sched.on_groups(kern.p, axis=1).on_items(kern.lane, axis=0)
            if wg > 1 else sched
        )
    grp_ax = {"arrange": "s", "sources": "r", "finish": "t"}[kind]
    sched = sched.on_groups(getattr(kern, grp_ax), axis=0)
    if wg > 1:
        if kind != "finish":
            sched = sched.on_groups(kern.b, axis=1)
        sched = sched.split(kern.m, wg).on_items(kern.m.inner, axis=0)
    return sched


@lru_cache(maxsize=128)
def list1_fold_schedule(
    kind: str, dtype_str: str, *, target: str, rows: int = 8, wg: int = 1,
    sizes: tuple[tuple[str, int], ...] = (),
) -> Schedule:
    """Return the checked schedule of one fold kernel."""
    kern = _KERNELS[kind].specialize(T_f=np.dtype(dtype_str), **dict(sizes))
    sched = Schedule(kern, target=target)
    if target == "c":
        return _native_c(kind, sched, kern, rows)
    return _opencl(kind, sched, kern, rows, wg)


@lru_cache(maxsize=256)
def native_c_fold_kernel(
    kind: str, dtype_str: str, rows: int,
    sizes: tuple[tuple[str, int], ...] = (), *, parallel: bool = True,
) -> NativeCKernel:
    """Compile (once) the Native-C form of one fold kernel."""
    kern = _KERNELS[kind].specialize(T_f=np.dtype(dtype_str), **dict(sizes))
    return compile_native_c_kernel(
        kern, lambda s: _native_c(kind, s, kern, rows, parallel=bool(parallel)),
        openmp=bool(parallel),
    )
