# SPDX-License-Identifier: MIT
"""Unified Loopty kernels, schedules, and StageBundles for List 3 / List 4."""

from __future__ import annotations

from collections.abc import Callable, Mapping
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
    StageBundle,
    dims,
    kernel,
    let,
    reduce_sum,
)

from volumential._runtime import native_c_backend as _ncb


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
    """Copy scaled expansions of participating boxes."""
    for a in out.dom:
        for m in out.dom[a]:
            out[a, m] = wt[a] * src[row[a], m, rhs]


@kernel
def unequal_add_modes(
    y: Arr[Fin[_na_u], Fin[_nm_u], _T_u], rhs: Fin[_nk_u],
    row: Arr[Fin[_na_u], Distinct[Fin[_nb_u]]], wt: Arr[Fin[_na_u], _T_u],
    dst: Arr[Fin[_nb_u], Fin[_nm_u], Fin[_nk_u], _T_u],
):
    """Add scaled expansions to a level."""
    for a in y.dom:
        for m in y.dom[a]:
            dst[row[a], m, rhs] += wt[a] * y[a, m]


@kernel
def unequal_take_nodes(
    src: Arr[Fin[_np_u], Fin[_nk_u], _T_u], rhs: Fin[_nk_u],
    idx: Arr[Fin[_na_u], Fin[_nq_u], Fin[_np_u]],
    out: Arr[Fin[_na_u], Fin[_nq_u], _T_u],
):
    """Copy node values of participating leaves."""
    for a in out.dom:
        for q in out.dom[a]:
            out[a, q] = src[idx[a, q], rhs]


@kernel
def unequal_add_nodes(
    y: Arr[Fin[_na_u], Fin[_nq_u], _T_u], rhs: Fin[_nk_u],
    idx: Arr[Fin[_na_u], Fin[_nq_u], Distinct[Fin[_np_u]]],
    pot: Arr[Fin[_np_u], Fin[_nk_u], _T_u],
):
    """Add node values to the tree-order potential."""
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
    """Gather and sign-permute source rows for each pair."""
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
    """Multiply each source row by the symmetry-class matrix panels."""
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
    *, by_value: Const[bool] = False,
):
    """Accumulate symmetry-permuted pair products into target boxes."""
    if by_value:
        for t in pair.dom:
            for m in out.dom[0]:
                for j in pair.dom[t]:
                    g = let(sym[t, j])
                    out[box[t], m] += sgn[g, m] * y[pair[t, j], idx[g, m]]
    else:
        for t in pair.dom:
            for j in pair.dom[t]:
                r, g = let(pair[t, j]), let(sym[t, j])
                for m in out.dom[0]:
                    out[box[t], m] += sgn[g, m] * y[r, idx[g, m]]


@kernel
def wave_take(
    x: Arr[Fin[_nb_w], Fin[_nv_w], _T_w], box: Arr[Fin[_nt_w], Fin[_nb_w]],
    side: Arr[Fin[_nt_w], Fin[2]],
    idx: Arr[Fin[2], Fin[_no_w], Fin[width], Fin[_nv_w]],
    sgn: Arr[Fin[2], Fin[_no_w], Fin[width], _T_w],
    y: Arr[Fin[_no_w], Fin[_nt_w], Fin[width], _T_w],
    *, width: Const[int] = 8,
):
    """Gather and sign-weight source values into wave panels."""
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
    """Apply one sparse panel factor to wave tasks."""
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
    """Combine blocks of wave panels with fixed signed combinations."""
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
    """Accumulate phase-shifted source waves into target waves."""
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
    """Scatter-add unpacked wave values into target boxes."""
    for k in box.dom:
        for m in out.dom[0]:
            out[box[k], m] += sgn[m] * y[pan[m], task[k], pos[m]]


_KERNELS: dict[str, Any] = {
    "take_modes": unequal_take_modes, "add_modes": unequal_add_modes,
    "take_nodes": unequal_take_nodes, "add_nodes": unequal_add_nodes,
    "sources": unequal_pair_sources, "products": unequal_products,
    "targets": unequal_pair_targets,
}
_WAVE_KERNELS: dict[str, Any] = {
    "take": wave_take, "factor": wave_factor, "combine": wave_combine,
    "shift": wave_shift, "add": wave_add,
}
_COPY_KINDS: tuple[str, ...] = (
    "take_modes", "add_modes", "take_nodes", "add_nodes",
)
_LOOPS: dict[str, tuple[str, str]] = {
    "take_modes": ("a", "m"), "add_modes": ("a", "m"),
    "take_nodes": ("a", "q"), "add_nodes": ("a", "q"),
    "sources": ("r", "c"), "targets": ("t", "m"),
}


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
    return (
        sched.split(item, wg).on_items(item.inner, axis=0)
        if split else sched.on_items(item, axis=0)
    )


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


def _compile_bundle(name: str, stages: Mapping[str, Schedule]) -> dict[str, Any]:
    caps = _ncb.probe_c_compiler()
    if caps is None:
        raise _ncb.NativeCUnavailableError(_ncb._NO_CC_MSG)
    with _ncb._with_volumential_cache_dir():
        compiled = StageBundle(
            stages, name=name, openmp=True, opt_level=3, native=True,
            explicit_cc=caps.compiler, cache=True,
        ).compile()
    return {k: compiled[k] for k in compiled.names}


@lru_cache(maxsize=64)
def unequal_schedule(
    kind: str, dtype_str: str, *, target: str,
    rows: int = 8, wg: int = 1, width: int = 8,
) -> Schedule:
    """Return the checked schedule of one symmetric List 3 / List 4 kernel."""
    kw: dict[str, Any] = {}
    if kind == "products":
        kw["width"] = int(width)
    elif kind == "targets":
        kw["by_value"] = wg > 1
    kern = _KERNELS[kind].specialize(T_u=np.dtype(dtype_str), **kw)
    sched = Schedule(kern, target=target)
    return _apply_unequal(kind, sched, kern, rows, target, wg)


@lru_cache(maxsize=64)
def wave_schedule(
    kind: str, dtype_str: str, *, target: str,
    rows: int = 6, wg: int = 1, width: int = 8, terms: int = 2,
) -> Schedule:
    """Return the checked schedule of one plane-wave kernel."""
    kw: dict[str, Any] = {"width": int(width)}
    if kind == "combine":
        kw["terms"] = int(terms)
    kern = _WAVE_KERNELS[kind].specialize(T_w=np.dtype(dtype_str), **kw)
    return _apply_wave(kind, Schedule(kern, target=target), kern, rows, target, wg)


@lru_cache(maxsize=8)
def _copy_c_bundle(dtype_str: str) -> dict[str, Any]:
    dt = np.dtype(dtype_str)
    return _compile_bundle(
        f"unequal_copy_{dt.name}",
        {k: unequal_schedule(k, dtype_str, target="c") for k in _COPY_KINDS},
    )


@lru_cache(maxsize=16)
def _sym_pair_c_bundle(dtype_str: str, rows: int, width: int) -> dict[str, Any]:
    dt = np.dtype(dtype_str)
    return _compile_bundle(
        f"unequal_sym_{dt.name}_r{rows}_w{width}",
        {
            k: unequal_schedule(k, dtype_str, target="c", rows=rows, width=width)
            for k in ("sources", "products", "targets")
        },
    )


@lru_cache(maxsize=16)
def _wave_c_bundle(dtype_str: str, rows: int, width: int) -> dict[str, Any]:
    dt = np.dtype(dtype_str)
    stages = {
        k: wave_schedule(k, dtype_str, target="c", rows=rows, width=width)
        for k in ("take", "factor", "shift", "add")
    }
    for terms in (2, 4):
        stages[f"combine_{terms}"] = wave_schedule(
            "combine", dtype_str, target="c", rows=rows, width=width, terms=terms
        )
    return _compile_bundle(f"unequal_wave_{dt.name}_r{rows}_w{width}", stages)


@lru_cache(maxsize=32)
def _wave_combine_extra(dtype_str: str, rows: int, width: int, terms: int) -> Any:
    dt = np.dtype(dtype_str)
    s = wave_schedule(
        "combine", dtype_str, target="c", rows=rows, width=width, terms=terms
    )
    return _compile_bundle(
        f"unequal_wave_c{terms}_{dt.name}_r{rows}_w{width}", {"combine": s}
    )["combine"]


def native_c_unequal_kernel(
    kind: str, dtype_str: str, rows: int = 8, width: int = 8
) -> Any:
    """Return compiled Native-C stage for one symmetric List 3 / List 4 kernel."""
    if kind in _COPY_KINDS:
        return _copy_c_bundle(dtype_str)[kind]
    return _sym_pair_c_bundle(dtype_str, int(rows), int(width))[kind]


def native_c_wave_kernel(
    kind: str, dtype_str: str, rows: int = 6, width: int = 8, terms: int = 2
) -> Any:
    """Return the compiled Native-C stage for one plane-wave kernel."""
    if kind == "combine":
        t = int(terms)
        if t in (2, 4):
            return _wave_c_bundle(dtype_str, int(rows), int(width))[f"combine_{t}"]
        return _wave_combine_extra(dtype_str, int(rows), int(width), t)
    return _wave_c_bundle(dtype_str, int(rows), int(width))[kind]
