# SPDX-License-Identifier: MIT
"""Loopty kernels of the symmetric route for List 3 and List 4.

The mathematics is written once, without tiles, chunks or threads. For the pairs
of one symmetry class (:mod:`.unequal_lists`):

* :func:`unequal_pair_sources` copies the source data of each pair, permuted and
  signed by the symmetry that maps the pair to its class representative,
* :func:`unequal_products` multiplies all rows by the one matrix of the class,
* :func:`unequal_pair_targets` undoes the symmetry and adds to the target boxes.

Four small kernels copy between these arrays and the arrays of a solver. The
Native-C and OpenCL forms of all kernels are in :func:`unequal_schedule`.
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
    reduce_sum,
)

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)


# n_box_u: boxes of a solver array; n_act_u: boxes that take part; n_mode_u,
# n_node_u: values per box; n_rhs_u: right-hand sides; n_pair_u: box pairs of a
# batch; n_sym_u: symmetries; n_in_u, n_out_u: columns and rows of a matrix;
# n_pan_u: panels of matrix rows; n_pad_u: matrix rows, filled up to full panels.
_nb_u, _na_u, _nm_u, _nq_u, _np_u, _nk_u = dims(
    "n_box_u n_act_u n_mode_u n_node_u n_pts_u n_rhs_u"
)
_nr_u, _ns_u, _ng_u, _ni_u, _no_u, _nl_u, _nf_u, _nt_u, _nx_u = dims(
    "n_pair_u n_src_u n_sym_u n_in_u n_out_u n_pan_u n_pad_u n_run_u n_tgt_u"
)
_runs_u = Ragged("unequal_runs")
_T_u = DType("T_u")


@kernel
def unequal_take_modes(
    src: Arr[Fin[_nb_u], Fin[_nm_u], Fin[_nk_u], _T_u],
    rhs: Fin[_nk_u],
    row: Arr[Fin[_na_u], Fin[_nb_u]],
    wt: Arr[Fin[_na_u], _T_u],
    out: Arr[Fin[_na_u], Fin[_nm_u], _T_u],
):
    """Copy the scaled expansions of the boxes that take part."""
    for a in out.dom:
        for m in out.dom[a]:
            out[a, m] = wt[a] * src[row[a], m, rhs]


@kernel
def unequal_add_modes(
    y: Arr[Fin[_na_u], Fin[_nm_u], _T_u],
    rhs: Fin[_nk_u],
    row: Arr[Fin[_na_u], Distinct[Fin[_nb_u]]],
    wt: Arr[Fin[_na_u], _T_u],
    dst: Arr[Fin[_nb_u], Fin[_nm_u], Fin[_nk_u], _T_u],
):
    """Add scaled expansions to the expansions of a level."""
    for a in y.dom:
        for m in y.dom[a]:
            dst[row[a], m, rhs] += wt[a] * y[a, m]


@kernel
def unequal_take_nodes(
    src: Arr[Fin[_np_u], Fin[_nk_u], _T_u],
    rhs: Fin[_nk_u],
    idx: Arr[Fin[_na_u], Fin[_nq_u], Fin[_np_u]],
    out: Arr[Fin[_na_u], Fin[_nq_u], _T_u],
):
    """Copy the node values of the leaves that take part."""
    for a in out.dom:
        for q in out.dom[a]:
            out[a, q] = src[idx[a, q], rhs]


@kernel
def unequal_add_nodes(
    y: Arr[Fin[_na_u], Fin[_nq_u], _T_u],
    rhs: Fin[_nk_u],
    idx: Arr[Fin[_na_u], Fin[_nq_u], Distinct[Fin[_np_u]]],
    pot: Arr[Fin[_np_u], Fin[_nk_u], _T_u],
):
    """Add node values to the potential in tree order."""
    for a in y.dom:
        for q in y.dom[a]:
            pot[idx[a, q], rhs] += y[a, q]


@kernel
def unequal_pair_sources(
    x: Arr[Fin[_ns_u], Fin[_ni_u], _T_u],
    box: Arr[Fin[_nr_u], Fin[_ns_u]],
    sym: Arr[Fin[_nr_u], Fin[_ng_u]],
    idx: Arr[Fin[_ng_u], Fin[_ni_u], Fin[_ni_u]],
    sgn: Arr[Fin[_ng_u], Fin[_ni_u], _T_u],
    out: Arr[Fin[_nr_u], Fin[_ni_u], _T_u],
):
    """``out[r, c] = sgn[g, c] x[box[r], idx[g, c]]`` with ``g = sym[r]``."""
    for r in out.dom:
        for c in out.dom[r]:
            out[r, c] = sgn[sym[r], c] * x[box[r], idx[sym[r], c]]


@kernel
def unequal_products(
    x: Arr[Fin[_nr_u], Fin[_ni_u], _T_u],
    mat: Arr[Fin[_nl_u], Fin[_ni_u], Fin[width], _T_u],  # noqa: F821  # pyright: ignore
    y: Arr[Fin[_nr_u], Fin[_nl_u], Fin[width], _T_u],  # noqa: F821  # pyright: ignore
    *,
    width: Const[int] = 8,  # pyright: ignore
):
    """``y[r, p] = x[r] @ mat[p]``: every row times the same matrix."""
    for p in mat.dom:
        for r in x.dom:
            for lane in y.dom[r, p]:
                y[r, p, lane] = reduce_sum(
                    x[r, j] * mat[p, j, lane] for j in mat.dom[p]
                )


@kernel
def unequal_pair_targets(
    y: Arr[Fin[_nr_u], Fin[_nf_u], _T_u],
    pair: Arr[Fin[_nt_u], _runs_u, Fin[_nr_u]],
    sym: Arr[Fin[_nt_u], _runs_u, Fin[_ng_u]],
    box: Arr[Fin[_nt_u], Distinct[Fin[_nx_u]]],
    idx: Arr[Fin[_ng_u], Fin[_no_u], Fin[_nf_u]],
    sgn: Arr[Fin[_ng_u], Fin[_no_u], _T_u],
    out: Arr[Fin[_nx_u], Fin[_no_u], _T_u],
):
    """``out[box[t], m] += sum_j sgn[g, m] y[pair[t, j], idx[g, m]]``."""
    for t in pair.dom:
        for j in pair.dom[t]:
            r = let(pair[t, j])
            g = let(sym[t, j])
            for m in out.dom[0]:
                out[box[t], m] += sgn[g, m] * y[r, idx[g, m]]


@kernel
def unequal_pair_targets_by_value(
    y: Arr[Fin[_nr_u], Fin[_nf_u], _T_u],
    pair: Arr[Fin[_nt_u], _runs_u, Fin[_nr_u]],
    sym: Arr[Fin[_nt_u], _runs_u, Fin[_ng_u]],
    box: Arr[Fin[_nt_u], Distinct[Fin[_nx_u]]],
    idx: Arr[Fin[_ng_u], Fin[_no_u], Fin[_nf_u]],
    sgn: Arr[Fin[_ng_u], Fin[_no_u], _T_u],
    out: Arr[Fin[_nx_u], Fin[_no_u], _T_u],
):
    """Do what :func:`unequal_pair_targets` does, with the pairs innermost.

    Loopy runs no parallel loop inside a loop over a ragged row, so work items need
    this order. It is the slower one on a CPU.
    """
    for t in pair.dom:
        for m in out.dom[0]:
            for j in pair.dom[t]:
                g = let(sym[t, j])
                out[box[t], m] += sgn[g, m] * y[pair[t, j], idx[g, m]]


_KERNELS: dict[str, Any] = {
    "take_modes": unequal_take_modes,
    "add_modes": unequal_add_modes,
    "take_nodes": unequal_take_nodes,
    "add_nodes": unequal_add_nodes,
    "sources": unequal_pair_sources,
    "products": unequal_products,
    "targets": unequal_pair_targets,
    "targets_by_value": unequal_pair_targets_by_value,
}

#: For each kernel but the products: the loop over boxes or pairs, and the loop
#: over the values of one box.
_LOOPS: dict[str, tuple[str, str]] = {
    "take_modes": ("a", "m"),
    "add_modes": ("a", "m"),
    "take_nodes": ("a", "q"),
    "add_nodes": ("a", "q"),
    "sources": ("r", "c"),
    "targets": ("t", "m"),
    "targets_by_value": ("t", "m"),
}


# {{{ schedules


def made_loop(sched: Schedule, name: str) -> Any:
    """Return the handle of a loop that a step of *sched* made.

    Loopty 0.16 names such loops but has no public way to reach them.
    """
    return sched._handle_of(name)


def _tiled_products(
    sched: Schedule, kern: Any, rows: int
) -> tuple[Schedule, Any, Any, Any]:
    """Keep the sums of *rows* rows and one panel in registers.

    The number of rows must be a multiple of *rows*. Also returned are the loops
    over the tiles, and over the rows and the lanes of the additions.
    """
    sched = sched.expand_reduction(kern.y, into="acc", over=(kern.r, kern.lane))
    sched = sched.assume(kern.n_pair_u % rows == 0)

    # Three nests now: set the sums to zero, add, store.
    zero, add = made_loop(sched, "r_zero"), made_loop(sched, "r_acc")
    lane_zero, lane_add = made_loop(sched, "lane_zero"), made_loop(sched, "lane_acc")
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


def _native_c(kind: str, sched: Schedule, kern: Any, rows: int) -> Schedule:
    """Threads over boxes or over tiles of *rows* rows, vector lanes inside."""
    if kind == "products":
        sched, tiles, row, lane = _tiled_products(sched, kern, rows)
        return sched.parallel(tiles).unroll(row).simd(lane).with_host_isa()
    box, value = _LOOPS[kind]
    sched = sched.parallel(getattr(kern, box))
    if kind in ("sources", "targets"):
        sched = sched.simd(getattr(kern, value))
    return sched.with_host_isa()


def _opencl(kind: str, sched: Schedule, kern: Any, rows: int, wg: int) -> Schedule:
    """One group per box or tile of rows; with ``wg > 1`` items inside."""
    if kind == "products":
        if wg <= 1:
            sched, tiles, _, _ = _tiled_products(sched, kern, rows)
            return sched.on_groups(tiles)
        return (
            sched.assume(kern.n_pair_u % rows == 0)
            .split(kern.r, rows)
            .on_groups(kern.r.outer, axis=0)
            .on_groups(kern.p, axis=1)
            .on_items(kern.lane, axis=0)
            .on_items(kern.r.inner, axis=1)
        )
    box, value = _LOOPS[kind]
    sched = sched.on_groups(getattr(kern, box), axis=0)
    if wg > 1:
        loop = getattr(kern, value)
        sched = sched.split(loop, wg)
        sched = sched.on_items(loop.inner, axis=0)
    return sched


@lru_cache(maxsize=64)
def unequal_schedule(
    kind: str,
    dtype_str: str,
    *,
    target: str,
    rows: int = 8,
    wg: int = 1,
    width: int = 8,
) -> Schedule:
    """Return the checked schedule of one kernel.

    :arg kind: a key of the kernel table: ``"take_modes"``, ``"add_modes"``,
        ``"take_nodes"``, ``"add_nodes"``, ``"sources"``, ``"products"`` or
        ``"targets"``.
    :arg dtype_str: a real dtype; the plan passes complex data as real boxes.
    :arg target: ``"c"`` or ``"opencl"``.
    :arg rows: rows of a register tile (C) or of a work group (OpenCL).
    :arg wg: work items per group for OpenCL; 1 is the form for CPUs.
    :arg width: rows of the matrix per panel.
    """
    if kind == "targets" and wg > 1:
        kind = "targets_by_value"
    kern = _specialized(kind, dtype_str, width)
    sched = Schedule(kern, target=target)
    if target == "c":
        return _native_c(kind, sched, kern, rows)
    return _opencl(kind, sched, kern, rows, wg)


def _specialized(kind: str, dtype_str: str, width: int) -> Any:
    consts = {"width": int(width)} if kind == "products" else {}
    return _KERNELS[kind].specialize(T_u=np.dtype(dtype_str), **consts)


@lru_cache(maxsize=64)
def native_c_unequal_kernel(
    kind: str, dtype_str: str, rows: int = 8, width: int = 8
) -> NativeCKernel:
    """Compile (once) the Native-C form of one kernel."""
    kern = _specialized(kind, dtype_str, width)
    return compile_native_c_kernel(
        kern, lambda sched: _native_c(kind, sched, kern, rows)
    )


# }}}
