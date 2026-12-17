# SPDX-License-Identifier: MIT
"""Polymorphic ``loopty 0.8`` kernels and checked OpenCL schedules for PDE-conforming FMM.

All leaf-stage operators are concise, top-level polymorphic ``@kernel`` definitions
with statically checked CPU and GPU OpenCL schedules and context-cached execution:

- ``pde_extract_modes``: gather selected Chebyshev modes from ``q^d`` tensors.
- ``pde_box_disp_mass``: 2D Laplace rank-1 displacement mass per active box.
- ``pde_parity_matvec``, ``pde_parity_matvec_box_scale``, and
  ``pde_parity_matvec_out_scale``: :math:`2^d`-way parity-blocked CSR matvecs.
- ``pde_octant_butterfly_scatter``: reconstruct :math:`q^d` GL nodes from
  positive-octant parity sectors and scatter into tree-order potentials.
- ``pde_compressed_list1_csr`` and ``pde_compressed_list1_add_disp``:
  count-free ragged CSR List 1 accumulation directly into :math:`\\mathcal{H}_p`.
- ``pde_direct_add_l2p`` and ``pde_gather_scale_slice``: zero-copy strided
  local-expansion prefix accumulation and tail gathering.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import lru_cache
from typing import Any

import pyopencl as cl
import pyopencl.array as cla
from lanky.prelude import Real
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Rows,
    Schedule,
    kernel,
    reduce_sum,
)

from volumential._runtime.device import (
    attach_event,
    choose_gpu_2d_wg,
    collect_events,
    resolve_transform_kind,
)
from volumential.fmm.pde_conforming.basis import (
    _OctantButterflyMeta,
    _ParitySparseMatrixDev,
)


T_val = DType("T_val", default=Real, kind="inexact")


def _get_compiled(
    owner: Any | None,
    ctx: cl.Context,
    key: tuple[Any, ...],
    sched: Schedule,
    *,
    check_once: tuple[str, ...] = (),
):
    """Compile *sched* on *ctx*, caching the callable wrapper on *owner*."""
    if owner is not None:
        local = getattr(owner, "_pde_loopty_compiled", None)
        if local is None:
            local = {}
            owner._pde_loopty_compiled = local
        compiled = local.get(key)
        if compiled is not None and compiled.context == ctx:
            return compiled
        compiled = sched.compiled(ctx)
        if check_once:
            compiled = compiled.checking_once(*check_once)
        local[key] = compiled
        return compiled
    compiled = sched.compiled(ctx)
    if check_once:
        compiled = compiled.checking_once(*check_once)
    return compiled


# {{{ Top-level loopty 0.8 @kernel definitions


@kernel
def pde_extract_modes(
    x: Arr[Fin[n_boxes], Fin[n_q], T_val],  # noqa: F821
    mode_idx: Arr[Fin[n_modes], Fin[n_q]],  # noqa: F821
    out: Arr[Fin[n_boxes], Fin[n_modes], T_val],  # noqa: F821
):
    """Gather selected Chebyshev modal indices from full ``q^d`` box tensors."""
    for b in out.dom:
        for m in out.dom[b]:
            out[b, m] = x[b, mode_idx[m]]


@kernel
def pde_box_disp_mass(
    src_act: Arr[Fin[n_boxes], Fin[n_src], T_val],  # noqa: F821
    disp_w_src: Arr[Fin[n_src], T_val],  # noqa: F821
    box_scale: Arr[Fin[n_boxes], T_val],  # noqa: F821
    out: Arr[Fin[n_boxes], T_val],  # noqa: F821
):
    """Compute per-box 2D Laplace rank-1 displacement mass from active modes."""
    for b in out.dom:
        out[b] = box_scale[b] * reduce_sum(
            disp_w_src[m] * src_act[b, m] for m in disp_w_src.dom
        )


@kernel
def pde_parity_matvec(
    x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],  # noqa: F821
    mat_vals: Arr[Fin[n_out], Ragged["nnz"], T_val],  # noqa: F821, UP037
    col_idx: Arr[Fin[n_out], Ragged["nnz"], Fin[n_in]],  # noqa: F821, UP037
    src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],  # noqa: F821
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],  # noqa: F821
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_val],  # noqa: F821
    *,
    accumulate: Const[bool] = False,
):
    """Apply a :math:`2^d`-way parity-blocked CSR matrix across indexed boxes."""
    for b in src_idx.dom:
        for r in mat_vals.dom:
            if accumulate:
                out[dst_idx[b], r] += reduce_sum(
                    mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                    for k in mat_vals.dom[r]
                )
            else:
                out[dst_idx[b], r] = reduce_sum(
                    mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                    for k in mat_vals.dom[r]
                )


@kernel
def pde_parity_matvec_box_scale(
    x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],  # noqa: F821
    mat_vals: Arr[Fin[n_out], Ragged["nnz"], T_val],  # noqa: F821, UP037
    col_idx: Arr[Fin[n_out], Ragged["nnz"], Fin[n_in]],  # noqa: F821, UP037
    src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],  # noqa: F821
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],  # noqa: F821
    box_scale: Arr[Fin[n_boxes], T_val],  # noqa: F821
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_val],  # noqa: F821
):
    """Apply a parity-blocked CSR matrix with per-box scaling."""
    for b in src_idx.dom:
        for r in mat_vals.dom:
            out[dst_idx[b], r] = box_scale[b] * reduce_sum(
                mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                for k in mat_vals.dom[r]
            )


@kernel
def pde_parity_matvec_out_scale(
    x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],  # noqa: F821
    mat_vals: Arr[Fin[n_out], Ragged["nnz"], T_val],  # noqa: F821, UP037
    col_idx: Arr[Fin[n_out], Ragged["nnz"], Fin[n_in]],  # noqa: F821, UP037
    src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],  # noqa: F821
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],  # noqa: F821
    out_scale: Arr[Fin[n_out], T_val],  # noqa: F821
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_val],  # noqa: F821
    *,
    accumulate: Const[bool] = False,
):
    """Apply a parity-blocked CSR matrix with per-output-row scaling."""
    for b in src_idx.dom:
        for r in mat_vals.dom:
            if accumulate:
                out[dst_idx[b], r] += out_scale[r] * reduce_sum(
                    mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                    for k in mat_vals.dom[r]
                )
            else:
                out[dst_idx[b], r] = out_scale[r] * reduce_sum(
                    mat_vals[r, k] * x[src_idx[b], col_idx[r, k]]
                    for k in mat_vals.dom[r]
                )


@kernel
def pde_octant_butterfly_scatter(
    y_oct: Arr[Fin[n_boxes], Fin[n_par], Fin[n_oct], T_val],  # noqa: F821
    node_oct_idx: Arr[Fin[n_q], Fin[n_oct]],  # noqa: F821
    node_par_signs: Arr[Fin[n_q], Fin[n_par], T_val],  # noqa: F821
    tgt_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],  # noqa: F821
    pot: Arr[Fin[n_pts], T_val],  # noqa: F821
    *,
    accumulate: Const[bool] = False,
):
    """Reconstruct ``q^d`` GL nodes from positive-octant parity sectors and scatter."""
    for b in y_oct.dom:
        for t in node_oct_idx.dom:
            if accumulate:
                pot[tgt_gidx[b, t]] += reduce_sum(
                    node_par_signs[t, p] * y_oct[b, p, node_oct_idx[t]]
                    for p in node_par_signs.dom[t]
                )
            else:
                pot[tgt_gidx[b, t]] = reduce_sum(
                    node_par_signs[t, p] * y_oct[b, p, node_oct_idx[t]]
                    for p in node_par_signs.dom[t]
                )


@kernel
def pde_compressed_list1_csr(
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],  # noqa: F821
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],  # noqa: F821
    pair_sbox: Arr[Fin[n_tboxes], Ragged["pairs"], Fin[n_active_boxes]],  # noqa: F821, UP037
    pair_case_idx: Arr[Fin[n_tboxes], Ragged["pairs"], Fin[n_cases]],  # noqa: F821, UP037
    pair_scale: Arr[Fin[n_tboxes], Ragged["pairs"], T_val],  # noqa: F821, UP037
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],  # noqa: F821
):
    """Accumulate compressed List 1 CSR pairs directly into ``u_H (n_tboxes, n_tgt)``."""
    for ti in u_H.dom:
        for h in u_H.dom[ti]:
            u_H[ti, h] = reduce_sum(
                pair_scale[ti, p]
                * src_l2[pair_sbox[ti, p], m]
                * T_cases_T[pair_case_idx[ti, p], m, h]
                for p in pair_sbox.dom[ti]
                for m in src_l2.dom[0]
            )


@kernel
def pde_compressed_list1_csr_cpu(
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],  # noqa: F821
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],  # noqa: F821
    pair_sbox: Arr[Fin[n_tboxes], Ragged["pairs"], Fin[n_active_boxes]],  # noqa: F821, UP037
    pair_case_idx: Arr[Fin[n_tboxes], Ragged["pairs"], Fin[n_cases]],  # noqa: F821, UP037
    pair_scale: Arr[Fin[n_tboxes], Ragged["pairs"], T_val],  # noqa: F821, UP037
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],  # noqa: F821
):
    """CPU SIMD-ordered compressed List 1 CSR with unit-stride inner loop ``h``."""
    for ti in u_H.dom:
        for h0 in u_H.dom[ti]:
            u_H[ti, h0] = 0.0
        for p in pair_sbox.dom[ti]:
            for m in src_l2.dom[0]:
                for h in u_H.dom[ti]:
                    u_H[ti, h] += (
                        pair_scale[ti, p]
                        * src_l2[pair_sbox[ti, p], m]
                        * T_cases_T[pair_case_idx[ti, p], m, h]
                    )


@kernel
def pde_compressed_list1_add_disp(
    pair_sbox: Arr[Fin[n_tboxes], Ragged["pairs"], Fin[n_active_boxes]],  # noqa: F821, UP037
    box_disp_mass: Arr[Fin[n_active_boxes], T_val],  # noqa: F821
    u_H_col0: Arr[Fin[n_tboxes], T_val],  # noqa: F821
):
    """Add per-pair 2D Laplace rank-1 displacement masses into constant mode ``u_H[:, 0]``."""
    for ti in u_H_col0.dom:
        u_H_col0[ti] += reduce_sum(
            box_disp_mass[pair_sbox[ti, p]] for p in pair_sbox.dom[ti]
        )


@kernel
def pde_direct_add_l2p(
    local_exps: Arr[Fin[n_loc_boxes], Fin[n_copy], T_val],  # noqa: F821
    tgt_pos: Arr[Fin[n_lev_boxes], Distinct[Fin[n_tboxes]]],  # noqa: F821
    loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],  # noqa: F821
    h_scale: Arr[Fin[n_copy], T_val],  # noqa: F821
    u_H: Arr[Fin[n_tboxes], Fin[n_copy], T_val],  # noqa: F821
):
    """Add ``rscale``-scaled local-expansion prefix directly into ``u_H``."""
    for b in tgt_pos.dom:
        for h in h_scale.dom:
            u_H[tgt_pos[b], h] += h_scale[h] * local_exps[loc_idx[b], h]


@kernel
def pde_gather_scale_slice(
    local_exps: Arr[Fin[n_loc_boxes], Fin[n_slice], T_val],  # noqa: F821
    loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],  # noqa: F821
    slice_scale: Arr[Fin[n_slice], T_val],  # noqa: F821
    slice_out: Arr[Fin[n_lev_boxes], Fin[n_slice], T_val],  # noqa: F821
):
    """Gather and scale a column slice of local-expansion coefficients on device."""
    for b in loc_idx.dom:
        for k in slice_scale.dom:
            slice_out[b, k] = slice_scale[k] * local_exps[loc_idx[b], k]


# }}}


# {{{ Checked CPU / GPU OpenCL schedules


def _validate_transform_args(
    transform_kind: str, wg_size: int, outer_wg_size: int = 1
) -> None:
    if transform_kind not in ("cpu", "gpu"):
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
        )
    if transform_kind == "gpu" and (int(wg_size) < 1 or int(outer_wg_size) < 1):
        raise ValueError(
            f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, {outer_wg_size!r}"
        )


def _schedule_2d_box_inner(
    kern: Any,
    outer_loop: Any,
    inner_loop: Any,
    transform_kind: str,
    wg_size: int,
    outer_wg_size: int = 1,
) -> Schedule:
    _validate_transform_args(transform_kind, wg_size, outer_wg_size)
    if transform_kind == "gpu":
        in_wg = int(wg_size)
        out_wg = int(outer_wg_size)
        if in_wg == 1 and out_wg > 1:
            return (
                Schedule(kern, target="opencl")
                .split(outer_loop, out_wg)
                .on_groups(outer_loop.outer, axis=0)
                .on_items(outer_loop.inner, axis=0)
            )
        if out_wg > 1:
            return (
                Schedule(kern, target="opencl")
                .split(outer_loop, out_wg)
                .on_groups(outer_loop.outer, axis=1)
                .on_items(outer_loop.inner, axis=1)
                .split(inner_loop, in_wg)
                .on_groups(inner_loop.outer, axis=0)
                .on_items(inner_loop.inner, axis=0)
            )
        return (
            Schedule(kern, target="opencl")
            .on_groups(outer_loop, axis=1)
            .split(inner_loop, in_wg)
            .on_groups(inner_loop.outer, axis=0)
            .on_items(inner_loop.inner)
        )
    return Schedule(kern, target="opencl").on_groups(outer_loop)


@lru_cache(maxsize=64)
def pde_extract_modes_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_extract_modes``."""
    return _schedule_2d_box_inner(
        pde_extract_modes,
        pde_extract_modes.b,
        pde_extract_modes.m,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=32)
def pde_box_disp_mass_schedule(transform_kind: str, wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_box_disp_mass``."""
    _validate_transform_args(transform_kind, wg_size)
    k = pde_box_disp_mass
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.b, int(wg_size))
            .on_groups(k.b.outer, axis=0)
            .on_items(k.b.inner)
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def pde_parity_matvec_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec``."""
    return _schedule_2d_box_inner(
        pde_parity_matvec,
        pde_parity_matvec.b,
        pde_parity_matvec.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_parity_matvec_box_scale_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec_box_scale``."""
    return _schedule_2d_box_inner(
        pde_parity_matvec_box_scale,
        pde_parity_matvec_box_scale.b,
        pde_parity_matvec_box_scale.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_parity_matvec_out_scale_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec_out_scale``."""
    return _schedule_2d_box_inner(
        pde_parity_matvec_out_scale,
        pde_parity_matvec_out_scale.b,
        pde_parity_matvec_out_scale.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_octant_butterfly_scatter_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_octant_butterfly_scatter``."""
    return _schedule_2d_box_inner(
        pde_octant_butterfly_scatter,
        pde_octant_butterfly_scatter.b,
        pde_octant_butterfly_scatter.t,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_compressed_list1_csr_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_compressed_list1_csr``."""
    return _schedule_2d_box_inner(
        pde_compressed_list1_csr,
        pde_compressed_list1_csr.ti,
        pde_compressed_list1_csr.h,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=4)
def pde_compressed_list1_csr_cpu_schedule() -> Schedule:
    """Build a checked OpenCL CPU schedule for ``pde_compressed_list1_csr_cpu``."""
    return Schedule(pde_compressed_list1_csr_cpu, target="opencl").on_groups(
        pde_compressed_list1_csr_cpu.ti
    )


@lru_cache(maxsize=32)
def pde_compressed_list1_add_disp_schedule(
    transform_kind: str, wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_compressed_list1_add_disp``."""
    _validate_transform_args(transform_kind, wg_size)
    k = pde_compressed_list1_add_disp
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.ti, int(wg_size))
            .on_groups(k.ti.outer, axis=0)
            .on_items(k.ti.inner)
        )
    return Schedule(k, target="opencl").on_groups(k.ti)


@lru_cache(maxsize=64)
def pde_direct_add_l2p_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_direct_add_l2p``."""
    return _schedule_2d_box_inner(
        pde_direct_add_l2p,
        pde_direct_add_l2p.b,
        pde_direct_add_l2p.h,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_gather_scale_slice_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_gather_scale_slice``."""
    return _schedule_2d_box_inner(
        pde_gather_scale_slice,
        pde_gather_scale_slice.b,
        pde_gather_scale_slice.k,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


# }}}


# {{{ Runtime launch wrappers


def run_extract_modes(
    owner: Any | None,
    queue: cl.CommandQueue,
    x_dev: cla.Array,
    mode_idx_dev: cla.Array,
    out_dev: cla.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_extract_modes`` on *queue*."""
    events = collect_events(wait_for, x_dev, mode_idx_dev, out_dev)
    if out_dev.size == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_dev, evt)
        return evt
    kind, wg = resolve_transform_kind(queue, transform)
    in_wg, out_wg = (
        choose_gpu_2d_wg(queue, wg, int(out_dev.shape[1]), int(out_dev.shape[0]))
        if kind == "gpu"
        else (1, 1)
    )
    compiled = _get_compiled(
        owner,
        queue.context,
        ("pde_extract_modes", kind, in_wg, out_wg),
        pde_extract_modes_schedule(kind, in_wg, out_wg),
        check_once=("mode_idx",),
    )
    compiled(
        queue=queue,
        wait_for=events or None,
        x=x_dev,
        mode_idx=mode_idx_dev,
        out=out_dev,
    )
    evt = compiled.last_event or cl.enqueue_marker(queue, wait_for=events or None)
    attach_event(out_dev, evt)
    return evt


def run_box_disp_mass(
    owner: Any | None,
    queue: cl.CommandQueue,
    src_act_dev: cla.Array,
    disp_w_src_dev: cla.Array,
    box_scale_dev: cla.Array,
    out_dev: cla.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_box_disp_mass`` on *queue*."""
    events = collect_events(wait_for, src_act_dev, disp_w_src_dev, box_scale_dev, out_dev)
    if out_dev.size == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_dev, evt)
        return evt
    kind, wg = resolve_transform_kind(queue, transform)
    compiled = _get_compiled(
        owner,
        queue.context,
        ("pde_box_disp_mass", kind, wg),
        pde_box_disp_mass_schedule(kind, wg),
    )
    compiled(
        queue=queue,
        wait_for=events or None,
        src_act=src_act_dev,
        disp_w_src=disp_w_src_dev,
        box_scale=box_scale_dev,
        out=out_dev,
    )
    evt = compiled.last_event or cl.enqueue_marker(queue, wait_for=events or None)
    attach_event(out_dev, evt)
    return evt


def run_parity_matvec(
    owner: Any | None,
    queue: cl.CommandQueue,
    x_dev: cla.Array,
    pmat: _ParitySparseMatrixDev,
    out_dev: cla.Array,
    *,
    src_idx_dev: cla.Array,
    dst_idx_dev: cla.Array,
    box_scale_dev: cla.Array | None = None,
    out_scale_dev: cla.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch the appropriate parity-blocked CSR matvec kernel on *queue*."""
    if box_scale_dev is not None and out_scale_dev is not None:
        raise ValueError("box_scale_dev and out_scale_dev cannot both be set")
    if box_scale_dev is not None and accumulate:
        raise ValueError("box_scale_dev with accumulate=True is not supported")

    events = collect_events(
        wait_for,
        x_dev,
        pmat.mat_vals_dev,
        pmat.row_starts_dev,
        pmat.col_idx_dev,
        src_idx_dev,
        dst_idx_dev,
        box_scale_dev,
        out_scale_dev,
        out_dev,
    )
    if int(src_idx_dev.size) == 0 or pmat.n_out == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_dev, evt)
        return evt

    kind, wg = resolve_transform_kind(queue, transform)
    in_wg, out_wg = (
        choose_gpu_2d_wg(queue, wg, int(pmat.n_out), int(src_idx_dev.size))
        if kind == "gpu"
        else (1, 1)
    )
    mat_vals = Rows(pmat.mat_vals_dev, offsets=pmat.row_starts_dev)
    col_idx = Rows(pmat.col_idx_dev, offsets=pmat.row_starts_dev)
    check_args = ("mat_vals", "col_idx", "src_idx", "dst_idx")

    if box_scale_dev is not None:
        compiled = _get_compiled(
            owner,
            queue.context,
            ("pde_parity_matvec_box_scale", kind, in_wg, out_wg),
            pde_parity_matvec_box_scale_schedule(kind, in_wg, out_wg),
            check_once=check_args,
        )
        compiled(
            queue=queue,
            wait_for=events or None,
            x=x_dev,
            mat_vals=mat_vals,
            col_idx=col_idx,
            src_idx=src_idx_dev,
            dst_idx=dst_idx_dev,
            box_scale=box_scale_dev,
            out=out_dev,
        )
    elif out_scale_dev is not None:
        compiled = _get_compiled(
            owner,
            queue.context,
            ("pde_parity_matvec_out_scale", kind, in_wg, out_wg),
            pde_parity_matvec_out_scale_schedule(kind, in_wg, out_wg),
            check_once=check_args,
        )
        compiled(
            queue=queue,
            wait_for=events or None,
            x=x_dev,
            mat_vals=mat_vals,
            col_idx=col_idx,
            src_idx=src_idx_dev,
            dst_idx=dst_idx_dev,
            out_scale=out_scale_dev,
            out=out_dev,
            accumulate=bool(accumulate),
        )
    else:
        compiled = _get_compiled(
            owner,
            queue.context,
            ("pde_parity_matvec", kind, in_wg, out_wg),
            pde_parity_matvec_schedule(kind, in_wg, out_wg),
            check_once=check_args,
        )
        compiled(
            queue=queue,
            wait_for=events or None,
            x=x_dev,
            mat_vals=mat_vals,
            col_idx=col_idx,
            src_idx=src_idx_dev,
            dst_idx=dst_idx_dev,
            out=out_dev,
            accumulate=bool(accumulate),
        )
    evt = compiled.last_event or cl.enqueue_marker(queue, wait_for=events or None)
    attach_event(out_dev, evt)
    return evt


def run_octant_butterfly_scatter(
    owner: Any | None,
    queue: cl.CommandQueue,
    y_oct_dev: cla.Array,
    oct_meta: _OctantButterflyMeta,
    tgt_gidx_dev: cla.Array,
    pot_dev: cla.Array,
    *,
    accumulate: bool,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_octant_butterfly_scatter`` on *queue*."""
    events = collect_events(
        wait_for,
        y_oct_dev,
        oct_meta.node_oct_idx_dev,
        oct_meta.node_par_signs_dev,
        tgt_gidx_dev,
        pot_dev,
    )
    n_boxes = int(y_oct_dev.shape[0])
    if n_boxes == 0 or oct_meta.n_q == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(pot_dev, evt)
        return evt

    kind, wg = resolve_transform_kind(queue, transform)
    in_wg, out_wg = (
        choose_gpu_2d_wg(queue, wg, int(oct_meta.n_q), n_boxes)
        if kind == "gpu"
        else (1, 1)
    )
    compiled = _get_compiled(
        owner,
        queue.context,
        ("pde_octant_butterfly_scatter", kind, in_wg, out_wg),
        pde_octant_butterfly_scatter_schedule(kind, in_wg, out_wg),
        check_once=("node_oct_idx", "tgt_gidx"),
    )
    compiled(
        queue=queue,
        wait_for=events or None,
        y_oct=y_oct_dev.reshape(n_boxes, oct_meta.n_par, oct_meta.n_oct),
        node_oct_idx=oct_meta.node_oct_idx_dev,
        node_par_signs=oct_meta.node_par_signs_dev,
        tgt_gidx=tgt_gidx_dev,
        pot=pot_dev,
        accumulate=bool(accumulate),
    )
    evt = compiled.last_event or cl.enqueue_marker(queue, wait_for=events or None)
    attach_event(pot_dev, evt)
    return evt


def run_compressed_list1_csr(
    owner: Any | None,
    queue: cl.CommandQueue,
    src_l2_dev: cla.Array,
    T_cases_T_dev: cla.Array,
    csr_starts_dev: cla.Array,
    pair_sbox_dev: cla.Array,
    pair_case_idx_dev: cla.Array,
    pair_scale_dev: cla.Array,
    u_H_dev: cla.Array,
    *,
    n_pairs: int,
    box_disp_mass_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_compressed_list1_csr`` (and optional displacement add) on *queue*."""
    sbox_vals = pair_sbox_dev[:n_pairs]
    cid_vals = pair_case_idx_dev[:n_pairs]
    scale_vals = pair_scale_dev[:n_pairs]
    events = collect_events(
        wait_for,
        src_l2_dev,
        T_cases_T_dev,
        csr_starts_dev,
        sbox_vals,
        cid_vals,
        scale_vals,
        box_disp_mass_dev,
        u_H_dev,
    )
    if u_H_dev.size == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(u_H_dev, evt)
        return evt

    kind, wg = resolve_transform_kind(queue, transform)
    pair_sbox = Rows(sbox_vals, offsets=csr_starts_dev)
    pair_case_idx = Rows(cid_vals, offsets=csr_starts_dev)
    pair_scale = Rows(scale_vals, offsets=csr_starts_dev)

    if kind == "cpu":
        compiled = _get_compiled(
            owner,
            queue.context,
            ("pde_compressed_list1_csr_cpu",),
            pde_compressed_list1_csr_cpu_schedule(),
            check_once=("pair_sbox", "pair_case_idx", "pair_scale"),
        )
    else:
        in_wg, out_wg = choose_gpu_2d_wg(
            queue, wg, int(u_H_dev.shape[1]), int(u_H_dev.shape[0])
        )
        compiled = _get_compiled(
            owner,
            queue.context,
            ("pde_compressed_list1_csr", kind, in_wg, out_wg),
            pde_compressed_list1_csr_schedule(kind, in_wg, out_wg),
            check_once=("pair_sbox", "pair_case_idx", "pair_scale"),
        )
    compiled(
        queue=queue,
        wait_for=events or None,
        src_l2=src_l2_dev,
        T_cases_T=T_cases_T_dev,
        pair_sbox=pair_sbox,
        pair_case_idx=pair_case_idx,
        pair_scale=pair_scale,
        u_H=u_H_dev,
    )
    evt = compiled.last_event or cl.enqueue_marker(queue, wait_for=events or None)

    if box_disp_mass_dev is not None and n_pairs > 0:
        disp_compiled = _get_compiled(
            owner,
            queue.context,
            ("pde_compressed_list1_add_disp", kind, wg),
            pde_compressed_list1_add_disp_schedule(kind, wg),
            check_once=("pair_sbox",),
        )
        disp_compiled(
            queue=queue,
            wait_for=[evt],
            pair_sbox=pair_sbox,
            box_disp_mass=box_disp_mass_dev,
            u_H_col0=u_H_dev[:, 0],
        )
        evt = disp_compiled.last_event or evt

    attach_event(u_H_dev, evt)
    return evt


def run_direct_add_l2p(
    owner: Any | None,
    queue: cl.CommandQueue,
    local_exps_dev: cla.Array,
    tgt_pos_dev: cla.Array,
    loc_idx_dev: cla.Array,
    h_scale_dev: cla.Array,
    u_H_dev: cla.Array,
    *,
    n_copy: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_direct_add_l2p`` on *queue* using zero-copy strided views."""
    events = collect_events(
        wait_for, local_exps_dev, tgt_pos_dev, loc_idx_dev, h_scale_dev, u_H_dev
    )
    if int(tgt_pos_dev.size) == 0 or n_copy == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(u_H_dev, evt)
        return evt

    kind, wg = resolve_transform_kind(queue, transform)
    in_wg, out_wg = (
        choose_gpu_2d_wg(queue, wg, int(n_copy), int(tgt_pos_dev.size))
        if kind == "gpu"
        else (1, 1)
    )
    compiled = _get_compiled(
        owner,
        queue.context,
        ("pde_direct_add_l2p", kind, in_wg, out_wg),
        pde_direct_add_l2p_schedule(kind, in_wg, out_wg),
        check_once=("tgt_pos", "loc_idx"),
    )
    compiled(
        queue=queue,
        wait_for=events or None,
        local_exps=local_exps_dev[:, :n_copy],
        tgt_pos=tgt_pos_dev,
        loc_idx=loc_idx_dev,
        h_scale=h_scale_dev,
        u_H=u_H_dev[:, :n_copy],
    )
    evt = compiled.last_event or cl.enqueue_marker(queue, wait_for=events or None)
    attach_event(u_H_dev, evt)
    return evt


def run_gather_scale_slice(
    owner: Any | None,
    queue: cl.CommandQueue,
    local_exps_dev: cla.Array,
    loc_idx_dev: cla.Array,
    slice_scale_dev: cla.Array,
    slice_out_dev: cla.Array,
    *,
    slice_offset: int,
    n_slice: int,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch ``pde_gather_scale_slice`` on *queue* using a zero-copy strided view."""
    events = collect_events(
        wait_for, local_exps_dev, loc_idx_dev, slice_scale_dev, slice_out_dev
    )
    if int(loc_idx_dev.size) == 0 or n_slice == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(slice_out_dev, evt)
        return evt

    kind, wg = resolve_transform_kind(queue, transform)
    in_wg, out_wg = (
        choose_gpu_2d_wg(queue, wg, int(n_slice), int(loc_idx_dev.size))
        if kind == "gpu"
        else (1, 1)
    )
    compiled = _get_compiled(
        owner,
        queue.context,
        ("pde_gather_scale_slice", kind, in_wg, out_wg),
        pde_gather_scale_slice_schedule(kind, in_wg, out_wg),
        check_once=("loc_idx",),
    )
    compiled(
        queue=queue,
        wait_for=events or None,
        local_exps=local_exps_dev[:, slice_offset : slice_offset + n_slice],
        loc_idx=loc_idx_dev,
        slice_scale=slice_scale_dev,
        slice_out=slice_out_dev,
    )
    evt = compiled.last_event or cl.enqueue_marker(queue, wait_for=events or None)
    attach_event(slice_out_dev, evt)
    return evt


# }}}


__all__ = [
    "pde_box_disp_mass",
    "pde_box_disp_mass_schedule",
    "pde_compressed_list1_add_disp",
    "pde_compressed_list1_add_disp_schedule",
    "pde_compressed_list1_csr",
    "pde_compressed_list1_csr_cpu",
    "pde_compressed_list1_csr_cpu_schedule",
    "pde_compressed_list1_csr_schedule",
    "pde_direct_add_l2p",
    "pde_direct_add_l2p_schedule",
    "pde_extract_modes",
    "pde_extract_modes_schedule",
    "pde_gather_scale_slice",
    "pde_gather_scale_slice_schedule",
    "pde_octant_butterfly_scatter",
    "pde_octant_butterfly_scatter_schedule",
    "pde_parity_matvec",
    "pde_parity_matvec_box_scale",
    "pde_parity_matvec_box_scale_schedule",
    "pde_parity_matvec_out_scale",
    "pde_parity_matvec_out_scale_schedule",
    "pde_parity_matvec_schedule",
    "run_box_disp_mass",
    "run_compressed_list1_csr",
    "run_direct_add_l2p",
    "run_extract_modes",
    "run_gather_scale_slice",
    "run_octant_butterfly_scatter",
    "run_parity_matvec",
]
