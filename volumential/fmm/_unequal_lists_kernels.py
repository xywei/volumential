# SPDX-License-Identifier: MIT
"""Unified Loopty kernels and schedules for symmetric & wave List 3 / List 4."""

from __future__ import annotations

from collections.abc import Callable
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


# ruff: noqa: F821
# pyright: reportUndefinedVariable=false, reportGeneralTypeIssues=false
# pyright: reportInvalidTypeForm=false, reportInvalidTypeArguments=false

_nb_u, _na_u, _nm_u, _nq_u, _np_u, _nk_u = dims(
    "n_box_u n_act_u n_mode_u n_node_u n_pts_u n_rhs_u"
)
_nr_u, _ns_u, _ng_u, _ni_u, _no_u, _nl_u, _nf_u, _nt_u, _nx_u = dims(
    "n_pair_u n_src_u n_sym_u n_in_u n_out_u n_pan_u n_pad_u n_run_u n_tgt_u"
)
_nt_w, _ns_w, _nb_w, _nv_w, _ni_w, _no_w, _nc_w = dims(
    "n_task_w n_src_w n_box_w n_val_w n_in_w n_out_w n_col_w"
)
_bi_w, _bo_w, _bp_w, _nq_w, _nf_w, _nr_w = dims(
    "n_bin_w n_bout_w n_bp_w n_wp_w n_ph_w n_pair_w"
)
_runs_u, _T_u, _T_w = Ragged("unequal_runs"), DType("T_u"), DType("T_w")


@kernel
def unequal_take_modes(
    src: Arr[Fin[_nb_u], Fin[_nm_u], Fin[_nk_u], _T_u], rhs: Fin[_nk_u],
    row: Arr[Fin[_na_u], Fin[_nb_u]], wt: Arr[Fin[_na_u], _T_u],
    out: Arr[Fin[_na_u], Fin[_nm_u], _T_u],
):
    """Copy the scaled expansions of the boxes that take part."""
    for a in out.dom:
        for m in out.dom[a]:
            out[a, m] = wt[a] * src[row[a], m, rhs]


@kernel
def unequal_add_modes(
    y: Arr[Fin[_na_u], Fin[_nm_u], _T_u], rhs: Fin[_nk_u],
    row: Arr[Fin[_na_u], Distinct[Fin[_nb_u]]], wt: Arr[Fin[_na_u], _T_u],
    dst: Arr[Fin[_nb_u], Fin[_nm_u], Fin[_nk_u], _T_u],
):
    """Add scaled expansions to the expansions of a level."""
    for a in y.dom:
        for m in y.dom[a]:
            dst[row[a], m, rhs] += wt[a] * y[a, m]


@kernel
def unequal_take_nodes(
    src: Arr[Fin[_np_u], Fin[_nk_u], _T_u], rhs: Fin[_nk_u],
    idx: Arr[Fin[_na_u], Fin[_nq_u], Fin[_np_u]],
    out: Arr[Fin[_na_u], Fin[_nq_u], _T_u],
):
    """Copy the node values of the leaves that take part."""
    for a in out.dom:
        for q in out.dom[a]:
            out[a, q] = src[idx[a, q], rhs]


@kernel
def unequal_add_nodes(
    y: Arr[Fin[_na_u], Fin[_nq_u], _T_u], rhs: Fin[_nk_u],
    idx: Arr[Fin[_na_u], Fin[_nq_u], Distinct[Fin[_np_u]]],
    pot: Arr[Fin[_np_u], Fin[_nk_u], _T_u],
):
    """Add node values to the potential in tree order."""
    for a in y.dom:
        for q in y.dom[a]:
            pot[idx[a, q], rhs] += y[a, q]


@kernel
def unequal_pair_sources(
    x: Arr[Fin[_ns_u], Fin[_ni_u], _T_u], box: Arr[Fin[_nr_u], Fin[_ns_u]],
    sym: Arr[Fin[_nr_u], Fin[_ng_u]],
    idx: Arr[Fin[_ng_u], Fin[_ni_u], Fin[_ni_u]],
    sgn: Arr[Fin[_ng_u], Fin[_ni_u], _T_u], out: Arr[Fin[_nr_u], Fin[_ni_u], _T_u],
):
    """``out[r, c] = sgn[g, c] x[box[r], idx[g, c]]`` with ``g = sym[r]``."""
    for r in out.dom:
        for c in out.dom[r]:
            out[r, c] = sgn[sym[r], c] * x[box[r], idx[sym[r], c]]


@kernel
def unequal_products(
    x: Arr[Fin[_nr_u], Fin[_ni_u], _T_u],
    mat: Arr[Fin[_nl_u], Fin[_ni_u], Fin[width], _T_u],
    y: Arr[Fin[_nr_u], Fin[_nl_u], Fin[width], _T_u],
    *, width: Const[int] = 8,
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
    sgn: Arr[Fin[_ng_u], Fin[_no_u], _T_u], out: Arr[Fin[_nx_u], Fin[_no_u], _T_u],
):
    """``out[box[t], m] += sum_j sgn[g, m] y[pair[t, j], idx[g, m]]``."""
    for t in pair.dom:
        for j in pair.dom[t]:
            r, g = let(pair[t, j]), let(sym[t, j])
            for m in out.dom[0]:
                out[box[t], m] += sgn[g, m] * y[r, idx[g, m]]


@kernel
def unequal_pair_targets_by_value(
    y: Arr[Fin[_nr_u], Fin[_nf_u], _T_u],
    pair: Arr[Fin[_nt_u], _runs_u, Fin[_nr_u]],
    sym: Arr[Fin[_nt_u], _runs_u, Fin[_ng_u]],
    box: Arr[Fin[_nt_u], Distinct[Fin[_nx_u]]],
    idx: Arr[Fin[_ng_u], Fin[_no_u], Fin[_nf_u]],
    sgn: Arr[Fin[_ng_u], Fin[_no_u], _T_u], out: Arr[Fin[_nx_u], Fin[_no_u], _T_u],
):
    """Like :func:`unequal_pair_targets`, with pairs innermost for GPU items."""
    for t in pair.dom:
        for m in out.dom[0]:
            for j in pair.dom[t]:
                g = let(sym[t, j])
                out[box[t], m] += sgn[g, m] * y[pair[t, j], idx[g, m]]


@kernel
def wave_take(
    x: Arr[Fin[_nb_w], Fin[_nv_w], _T_w], box: Arr[Fin[_nt_w], Fin[_nb_w]],
    side: Arr[Fin[_nt_w], Fin[2]],
    idx: Arr[Fin[2], Fin[_no_w], Fin[width], Fin[_nv_w]],
    sgn: Arr[Fin[2], Fin[_no_w], Fin[width], _T_w],
    y: Arr[Fin[_no_w], Fin[_nt_w], Fin[width], _T_w],
    *, width: Const[int] = 8,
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
    *, width: Const[int] = 8,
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
    *, terms: Const[int] = 2, width: Const[int] = 8,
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
    src: Arr[Fin[_nr_w], Fin[_ns_w]], ph: Arr[Fin[_nr_w], Fin[_nf_w]],
    tgt: Arr[Fin[_nr_w], Fin[_nt_w]],
    v: Arr[Fin[2], Fin[_nq_w], Fin[_nt_w], Fin[width], _T_w],
    *, width: Const[int] = 8,
):
    """Add ``phase[ph[k]] w[src[k]]`` to ``v[tgt[k]]`` for each pair ``k``."""
    for p in row.dom:
        q = let(row[p])
        for k in src.dom:
            s, f, t = let(src[k]), let(ph[k]), let(tgt[k])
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
    task: Arr[Fin[_nr_w], Fin[_nt_w]], box: Arr[Fin[_nr_w], Distinct[Fin[_nb_w]]],
    pan: Arr[Fin[_nv_w], Fin[_ni_w]], pos: Arr[Fin[_nv_w], Fin[width]],
    sgn: Arr[Fin[_nv_w], _T_w], out: Arr[Fin[_nb_w], Fin[_nv_w], _T_w],
    *, width: Const[int] = 8,
):
    """``out[box[k], m] += sgn[m] y[pan[m], task[k], pos[m]]``."""
    for k in box.dom:
        for m in out.dom[0]:
            out[box[k], m] += sgn[m] * y[pan[m], task[k], pos[m]]


_KERNELS: dict[str, Any] = {
    "take_modes": unequal_take_modes, "add_modes": unequal_add_modes,
    "take_nodes": unequal_take_nodes, "add_nodes": unequal_add_nodes,
    "sources": unequal_pair_sources, "products": unequal_products,
    "targets": unequal_pair_targets,
    "targets_by_value": unequal_pair_targets_by_value,
}
_WAVE_KERNELS: dict[str, Any] = {
    "take": wave_take, "factor": wave_factor, "combine": wave_combine,
    "shift": wave_shift, "add": wave_add,
}
_LOOPS: dict[str, tuple[str, str]] = {
    "take_modes": ("a", "m"), "add_modes": ("a", "m"),
    "take_nodes": ("a", "q"), "add_nodes": ("a", "q"),
    "sources": ("r", "c"), "targets": ("t", "m"), "targets_by_value": ("t", "m"),
}


def made_loop(sched: Schedule, name: str) -> Any:
    """Return the handle of a loop created by a schedule step via ``sched.loop``."""
    return sched.loop(name)


def _schedule_panel_reduce(
    sched: Schedule, kern: Any, rows: int, target: str, wg: int,
    row_loop: str, row_dim: str, contract: Callable[..., tuple[Any, Any]],
) -> Schedule:
    r_lp = getattr(kern, row_loop)
    if target != "c" and wg > 1:
        return (
            sched.assume(getattr(kern, row_dim) % rows == 0).split(r_lp, rows)
            .on_groups(r_lp.outer, axis=0).on_groups(kern.p, axis=1)
            .on_items(kern.lane, axis=0).on_items(r_lp.inner, axis=1)
        )
    sched = sched.expand_reduction(kern.y, into="acc", over=(r_lp, kern.lane))
    sched = sched.assume(getattr(kern, row_dim) % rows == 0)
    zero, add = sched.loop(f"{row_loop}_zero"), sched.loop(f"{row_loop}_acc")
    lz, la = sched.loop("lane_zero"), sched.loop("lane_acc")
    for lp in (zero, add, r_lp):
        sched = sched.split(lp, rows)
    sched = (
        sched.interchange(
            zero.outer, add.outer, r_lp.outer, kern.p, kern.j,
            zero.inner, add.inner, r_lp.inner, lz, la, kern.lane,
        )
        .fuse(zero.outer, add.outer, r_lp.outer)
        .contract(sched.acc, contract)
    )
    if target == "c":
        return sched.parallel(zero.outer).unroll(add.inner).simd(la).with_host_isa()
    return sched.on_groups(zero.outer)


def _opencl_split(sched: Schedule, grp: Any, item: Any, wg: int, split: bool) -> Any:
    sched = sched.on_groups(grp, axis=0)
    if wg <= 1:
        return sched
    if split:
        return sched.split(item, wg).on_items(item.inner, axis=0)
    return sched.on_items(item, axis=0)


def _apply_unequal(
    kind: str, sched: Schedule, kern: Any, rows: int, target: str, wg: int
) -> Schedule:
    if kind == "products":
        return _schedule_panel_reduce(
            sched, kern, rows, target, wg, "r", "n_pair_u",
            lambda r, p, lane: (r % rows, lane),
        )
    box, val = _LOOPS[kind]
    b_lp, v_lp = getattr(kern, box), getattr(kern, val)
    if target == "c":
        sched = sched.parallel(b_lp)
        if kind in ("sources", "targets"):
            sched = sched.simd(v_lp)
        return sched.with_host_isa()
    return _opencl_split(sched, b_lp, v_lp, wg, True)


def _apply_wave(
    kind: str, sched: Schedule, kern: Any, rows: int, target: str, wg: int
) -> Schedule:
    if kind == "factor":
        return _schedule_panel_reduce(
            sched, kern, rows, target, wg, "t", "n_task_w",
            lambda p, t, lane: (t % rows, lane),
        )
    if target == "c":
        if kind == "combine":
            sched = (
                sched.split(kern.t, rows)
                .interchange(kern.t.outer, kern.b, kern.p, kern.t.inner, kern.lane)
                .parallel(kern.t.outer).unroll(kern.j).simd(kern.lane)
            )
        elif kind == "shift":
            sched = sched.parallel(kern.p).simd(kern.lane)
        else:
            sched = sched.parallel(kern.t if kind == "take" else kern.k)
        return sched.with_host_isa()
    if kind == "add":
        return _opencl_split(sched, kern.k, kern.m, wg, True)
    return _opencl_split(
        sched, kern.p if kind == "shift" else kern.t, kern.lane, wg, False
    )


def _spec_unequal(kind: str, dtype_str: str, width: int) -> Any:
    kw = {"width": int(width)} if kind == "products" else {}
    return _KERNELS[kind].specialize(T_u=np.dtype(dtype_str), **kw)


def _spec_wave(kind: str, dtype_str: str, width: int, terms: int) -> Any:
    return _WAVE_KERNELS[kind].specialize(
        T_w=np.dtype(dtype_str), width=int(width),
        **({"terms": int(terms)} if kind == "combine" else {}),
    )


@lru_cache(maxsize=64)
def unequal_schedule(
    kind: str, dtype_str: str, *, target: str,
    rows: int = 8, wg: int = 1, width: int = 8,
) -> Schedule:
    """Return the checked schedule of one symmetric List 3 / List 4 kernel."""
    k = "targets_by_value" if kind == "targets" and wg > 1 else kind
    kern = _spec_unequal(k, dtype_str, width)
    return _apply_unequal(k, Schedule(kern, target=target), kern, rows, target, wg)


@lru_cache(maxsize=64)
def native_c_unequal_kernel(
    kind: str, dtype_str: str, rows: int = 8, width: int = 8
) -> NativeCKernel:
    """Compile (once) the Native-C form of one symmetric List 3 / List 4 kernel."""
    kern = _spec_unequal(kind, dtype_str, width)
    return compile_native_c_kernel(
        kern, lambda s: _apply_unequal(kind, s, kern, rows, "c", 1)
    )


@lru_cache(maxsize=64)
def wave_schedule(
    kind: str, dtype_str: str, *, target: str,
    rows: int = 6, wg: int = 1, width: int = 8, terms: int = 2,
) -> Schedule:
    """Return the checked schedule of one plane-wave kernel."""
    kern = _spec_wave(kind, dtype_str, width, terms)
    return _apply_wave(kind, Schedule(kern, target=target), kern, rows, target, wg)


@lru_cache(maxsize=64)
def native_c_wave_kernel(
    kind: str, dtype_str: str, rows: int = 6, width: int = 8, terms: int = 2
) -> NativeCKernel:
    """Compile (once) the Native-C form of one plane-wave kernel."""
    kern = _spec_wave(kind, dtype_str, width, terms)
    return compile_native_c_kernel(
        kern, lambda s: _apply_wave(kind, s, kern, rows, "c", 1)
    )
