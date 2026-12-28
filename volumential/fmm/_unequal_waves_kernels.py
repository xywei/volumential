# SPDX-License-Identifier: MIT
"""Loopty kernels of the plane-wave route for List 3 and List 4.

A *task* is one box and one direction. The numbers of all tasks of a batch lie in
arrays with axes (panel, task, lane): number ``i`` of task ``t`` is at
``[i // width, t, i % width]``. Five kernels do all the work
(:mod:`.unequal_waves` has the matrices):

* :func:`wave_take` copies the boxes into tasks,
* :func:`wave_factor` multiplies all tasks by one sparse factor, stored in panels of
  matrix rows that read the same columns,
* :func:`wave_combine` adds and subtracts blocks of panels (even and odd parts),
* :func:`wave_shift` moves the waves of the source tasks to the target tasks,
* :func:`wave_add` adds the tasks to the boxes.

The mathematics is written without tiles and threads. The Native-C and OpenCL forms
are in :func:`wave_schedule`.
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
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
)

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential.fmm._unequal_lists_kernels import made_loop


# n_task_w, n_src_w: target and source tasks; n_box_w: boxes; n_val_w: numbers per
# box; n_in_w, n_out_w: panels before and after a step; n_col_w: columns of a panel;
# n_bin_w, n_bout_w, n_bp_w: blocks before and after, and panels per block; n_wp_w:
# panels of waves; n_ph_w: transverse shifts; n_pair_w: pairs.
_nt_w, _ns_w, _nb_w, _nv_w, _ni_w, _no_w, _nc_w = dims(
    "n_task_w n_src_w n_box_w n_val_w n_in_w n_out_w n_col_w"
)
_bi_w, _bo_w, _bp_w, _nq_w, _nf_w, _nr_w = dims(
    "n_bin_w n_bout_w n_bp_w n_wp_w n_ph_w n_pair_w"
)
_T_w = DType("T_w")

# ruff: noqa: F821
# pyright: reportUndefinedVariable=false, reportGeneralTypeIssues=false


@kernel
def wave_take(
    x: Arr[Fin[_nb_w], Fin[_nv_w], _T_w],
    box: Arr[Fin[_nt_w], Fin[_nb_w]],
    side: Arr[Fin[_nt_w], Fin[2]],
    idx: Arr[Fin[2], Fin[_no_w], Fin[width], Fin[_nv_w]],
    sgn: Arr[Fin[2], Fin[_no_w], Fin[width], _T_w],
    y: Arr[Fin[_no_w], Fin[_nt_w], Fin[width], _T_w],
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """``y[i, t] = sgn[s, i] x[box[t], idx[s, i]]`` with ``s = side[t]``."""
    for t in box.dom:
        for p in y.dom:
            for lane in y.dom[p, t]:
                y[p, t, lane] = (
                    sgn[side[t], p, lane] * x[box[t], idx[side[t], p, lane]]
                )


@kernel
def wave_factor(
    x: Arr[Fin[_ni_w], Fin[_nt_w], Fin[width], _T_w],
    pan: Arr[Fin[_no_w], Fin[_nc_w], Fin[_ni_w]],
    pos: Arr[Fin[_no_w], Fin[_nc_w], Fin[width]],
    val: Arr[Fin[_no_w], Fin[_nc_w], Fin[width], _T_w],
    y: Arr[Fin[_no_w], Fin[_nt_w], Fin[width], _T_w],
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """``y[p, t] = sum_j x[pan[p, j], t, pos[p, j]] val[p, j]``."""
    for p in y.dom:
        for t in y.dom[p]:
            for lane in y.dom[p, t]:
                y[p, t, lane] = reduce_sum(
                    x[pan[p, j], t, pos[p, j]] * val[p, j, lane] for j in pan.dom[p]
                )


@kernel
def wave_combine(
    x: Arr[Fin[_bi_w], Fin[_bp_w], Fin[_nt_w], Fin[width], _T_w],
    blk: Arr[Fin[_bo_w], Fin[terms], Fin[_bi_w]],
    sgn: Arr[Fin[_bo_w], Fin[terms], _T_w],
    y: Arr[Fin[_bo_w], Fin[_bp_w], Fin[_nt_w], Fin[width], _T_w],
    *,
    terms: Const[int] = 2,  # pyright: ignore
    width: Const[int] = 8,  # pyright: ignore
):
    """``y[b] = sum_j sgn[b, j] x[blk[b, j]]`` for blocks of panels."""
    for t in y.dom[0, 0]:
        for b in y.dom:
            for p in y.dom[b]:
                for lane in y.dom[b, p, t]:
                    y[b, p, t, lane] = reduce_sum(
                        sgn[b, j] * x[blk[b, j], p, t, lane] for j in blk.dom[b]
                    )


@kernel
def wave_shift(
    w: Arr[Fin[2], Fin[_nq_w], Fin[_ns_w], Fin[width], _T_w],
    row: Arr[Fin[_nq_w], Fin[_nq_w]],
    phase: Arr[Fin[_nq_w], Fin[_nf_w], Fin[2], Fin[width], _T_w],
    src: Arr[Fin[_nr_w], Fin[_ns_w]],
    ph: Arr[Fin[_nr_w], Fin[_nf_w]],
    tgt: Arr[Fin[_nr_w], Fin[_nt_w]],
    v: Arr[Fin[2], Fin[_nq_w], Fin[_nt_w], Fin[width], _T_w],
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """Add ``phase[ph[k]] w[src[k]]`` to ``v[tgt[k]]`` for each pair ``k``.

    The first axis of the waves is the real and the imaginary part. Panel ``p`` of
    the waves takes the phases ``row[p]``. OpenCL also reads the number of panels
    from ``row``, since it cannot from the arrays that are read through an index.
    """
    for p in row.dom:
        q = let(row[p])
        for k in src.dom:
            s = let(src[k])
            f = let(ph[k])
            t = let(tgt[k])
            for lane in v.dom[0, p, 0]:
                v[0, p, t, lane] += (
                    phase[q, f, 0, lane] * w[0, p, s, lane]
                    - phase[q, f, 1, lane] * w[1, p, s, lane]
                )
                v[1, p, t, lane] += (
                    phase[q, f, 0, lane] * w[1, p, s, lane]
                    + phase[q, f, 1, lane] * w[0, p, s, lane]
                )


@kernel
def wave_add(
    y: Arr[Fin[_ni_w], Fin[_nt_w], Fin[width], _T_w],
    task: Arr[Fin[_nr_w], Fin[_nt_w]],
    box: Arr[Fin[_nr_w], Distinct[Fin[_nb_w]]],
    pan: Arr[Fin[_nv_w], Fin[_ni_w]],
    pos: Arr[Fin[_nv_w], Fin[width]],
    sgn: Arr[Fin[_nv_w], _T_w],
    out: Arr[Fin[_nb_w], Fin[_nv_w], _T_w],
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """``out[box[k], m] += sgn[m] y[pan[m], task[k], pos[m]]``."""
    for k in box.dom:
        for m in out.dom[0]:
            out[box[k], m] += sgn[m] * y[pan[m], task[k], pos[m]]


_KERNELS: dict[str, Any] = {
    "take": wave_take,
    "factor": wave_factor,
    "combine": wave_combine,
    "shift": wave_shift,
    "add": wave_add,
}


# {{{ schedules


def _tiled_factor(
    sched: Schedule, kern: Any, rows: int
) -> tuple[Schedule, Any, Any, Any]:
    """Keep the sums of *rows* tasks and one panel in registers.

    The number of tasks must be a multiple of *rows*. Also returned are the loops
    over the tiles, and over the tasks and the lanes of the additions.
    """
    sched = sched.expand_reduction(kern.y, into="acc", over=(kern.t, kern.lane))
    sched = sched.assume(kern.n_task_w % rows == 0)
    zero, add = made_loop(sched, "t_zero"), made_loop(sched, "t_acc")
    lane_zero, lane_add = made_loop(sched, "lane_zero"), made_loop(sched, "lane_acc")
    for loop in (zero, add, kern.t):
        sched = sched.split(loop, rows)
    sched = (
        sched.interchange(
            zero.outer,
            add.outer,
            kern.t.outer,
            kern.p,
            kern.j,
            zero.inner,
            add.inner,
            kern.t.inner,
            lane_zero,
            lane_add,
            kern.lane,
        )
        .fuse(zero.outer, add.outer, kern.t.outer)
        .contract(sched.acc, lambda p, t, lane: (t % rows, lane))
    )
    return sched, zero.outer, add.inner, lane_add


def _native_c(kind: str, sched: Schedule, kern: Any, rows: int) -> Schedule:
    """Threads over tiles of tasks, or over panels in the shift; lanes inside."""
    if kind == "factor":
        sched, tiles, task, lane = _tiled_factor(sched, kern, rows)
        return sched.parallel(tiles).unroll(task).simd(lane).with_host_isa()
    if kind == "combine":
        sched = sched.split(kern.t, rows).interchange(
            kern.t.outer, kern.b, kern.p, kern.t.inner, kern.lane
        )
        sched = sched.parallel(kern.t.outer).unroll(kern.j).simd(kern.lane)
    elif kind == "shift":
        sched = sched.parallel(kern.p).simd(kern.lane)
    elif kind == "take":
        sched = sched.parallel(kern.t)
    else:
        sched = sched.parallel(kern.k)
    return sched.with_host_isa()


def _opencl(kind: str, sched: Schedule, kern: Any, rows: int, wg: int) -> Schedule:
    """One group per tile, task or panel; with ``wg > 1`` lanes are work items."""
    if kind == "factor":
        if wg <= 1:
            sched, tiles, _, _ = _tiled_factor(sched, kern, rows)
            return sched.on_groups(tiles)
        return (
            sched.assume(kern.n_task_w % rows == 0)
            .split(kern.t, rows)
            .on_groups(kern.t.outer, axis=0)
            .on_groups(kern.p, axis=1)
            .on_items(kern.lane, axis=0)
            .on_items(kern.t.inner, axis=1)
        )
    if kind == "add":
        sched = sched.on_groups(kern.k, axis=0)
        if wg > 1:
            sched = sched.split(kern.m, wg).on_items(kern.m.inner, axis=0)
        return sched
    sched = sched.on_groups(kern.p if kind == "shift" else kern.t, axis=0)
    return sched.on_items(kern.lane, axis=0) if wg > 1 else sched


def _specialized(kind: str, dtype_str: str, width: int, terms: int) -> Any:
    consts = {"width": int(width)}
    if kind == "combine":
        consts["terms"] = int(terms)
    return _KERNELS[kind].specialize(T_w=np.dtype(dtype_str), **consts)


@lru_cache(maxsize=64)
def wave_schedule(
    kind: str,
    dtype_str: str,
    *,
    target: str,
    rows: int = 6,
    wg: int = 1,
    width: int = 8,
    terms: int = 2,
) -> Schedule:
    """Return the checked schedule of one kernel.

    :arg kind: ``"take"``, ``"factor"``, ``"combine"``, ``"shift"`` or ``"add"``.
    :arg target: ``"c"`` or ``"opencl"``.
    :arg rows: tasks of a register tile (C) or of a work group (OpenCL).
    :arg wg: work items per group for OpenCL; 1 is the form for CPUs.
    :arg width: numbers of a task per panel.
    :arg terms: blocks per sum of ``"combine"``.
    """
    kern = _specialized(kind, dtype_str, width, terms)
    sched = Schedule(kern, target=target)
    if target == "c":
        return _native_c(kind, sched, kern, rows)
    return _opencl(kind, sched, kern, rows, wg)


@lru_cache(maxsize=64)
def native_c_wave_kernel(
    kind: str, dtype_str: str, rows: int = 6, width: int = 8, terms: int = 2
) -> NativeCKernel:
    """Compile (once) the Native-C form of one kernel."""
    kern = _specialized(kind, dtype_str, width, terms)
    return compile_native_c_kernel(
        kern, lambda sched: _native_c(kind, sched, kern, rows)
    )


# }}}
