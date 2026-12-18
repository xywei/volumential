# SPDX-License-Identifier: MIT
"""Polymorphic ``loopty 0.9/0.10`` kernels and portable OpenCL schedules for PDE-conforming FMM.

All leaf-stage operators are concise, top-level polymorphic ``@kernel`` definitions
with statically checked CPU and GPU OpenCL schedules:

- ``pde_extract_modes``: gather selected Chebyshev modes from ``q^d`` tensors.
- ``pde_box_disp_mass``: 2D Laplace rank-1 displacement mass per active box.
- ``pde_parity_matvec``, ``pde_parity_matvec_box_scale``, and
  ``pde_parity_matvec_out_scale``: :math:`2^d`-way parity-blocked CSR matvecs.
- ``pde_octant_butterfly_scatter``: reconstruct :math:`q^d` GL nodes from
  positive-octant parity sectors and scatter into tree-order potentials.
- ``pde_compressed_list1_csr``: unified count-free ragged CSR List 1 kernel
  using ``Schedule.expand_reduction`` for SIMD-ordered CPU execution and
  adaptive ``Schedule.parallel_for`` fallback on GPU.
- ``pde_compressed_list1_local_gpu``: cooperative ``__local``-staged GPU List 1
  kernel that loads each neighbor's source modes once per work-group and
  streams coalesced ``T_cases_T[case, m, h]`` tiles across warps.
- ``pde_compressed_list1_add_disp``: rank-1 2D Laplace displacement sum.
- ``pde_direct_add_l2p`` and ``pde_gather_scale_slice``: zero-copy strided
  local-expansion prefix accumulation and tail gathering.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import numpy as np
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
    Scratch,
    dims,
    kernel,
    reduce_sum,
    scratch,
)

from volumential._runtime.device import (
    choose_gpu_2d_wg,
    collect_events,
    resolve_transform_kind,
)
from volumential.fmm.pde_conforming.basis import (
    _OctantButterflyMeta,
    _ParitySparseMatrixDev,
)


T_val = DType("T_val", default=Real, kind="inexact")

(
    n_boxes,
    n_q,
    n_modes,
    n_src,
    n_x_boxes,
    n_in,
    n_out,
    n_out_boxes,
    n_par,
    n_oct,
    n_pts,
    n_active_boxes,
    n_cases,
    n_tgt,
    n_tboxes,
    n_b,
    max_pairs,
    n_loc_boxes,
    n_copy,
    n_lev_boxes,
    n_slice,
) = dims(
    "n_boxes n_q n_modes n_src n_x_boxes n_in n_out n_out_boxes "
    "n_par n_oct n_pts n_active_boxes n_cases n_tgt n_tboxes n_b "
    "max_pairs n_loc_boxes n_copy n_lev_boxes n_slice"
)


# {{{ Top-level loopty @kernel definitions


@kernel
def pde_extract_modes(
    x: Arr[Fin[n_boxes], Fin[n_q], T_val],
    mode_idx: Arr[Fin[n_modes], Fin[n_q]],
    out: Arr[Fin[n_boxes], Fin[n_modes], T_val],
):
    """Gather selected Chebyshev modal indices from full ``q^d`` box tensors."""
    for b in out.dom:
        for m in out.dom[b]:
            out[b, m] = x[b, mode_idx[m]]


@kernel
def pde_box_disp_mass(
    src_act: Arr[Fin[n_boxes], Fin[n_src], T_val],
    disp_w_src: Arr[Fin[n_src], T_val],
    box_scale: Arr[Fin[n_boxes], T_val],
    out: Arr[Fin[n_boxes], T_val],
):
    """Compute per-box 2D Laplace rank-1 displacement mass from active modes."""
    for b in out.dom:
        out[b] = box_scale[b] * reduce_sum(
            disp_w_src[m] * src_act[b, m] for m in disp_w_src.dom
        )


@kernel
def pde_parity_matvec(
    x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
    mat_vals: Arr[Fin[n_out], Ragged("nnz"), T_val],
    col_idx: Arr[Fin[n_out], Ragged("nnz"), Fin[n_in]],
    src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_val],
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
    x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
    mat_vals: Arr[Fin[n_out], Ragged("nnz"), T_val],
    col_idx: Arr[Fin[n_out], Ragged("nnz"), Fin[n_in]],
    src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
    box_scale: Arr[Fin[n_boxes], T_val],
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_val],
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
    x: Arr[Fin[n_x_boxes], Fin[n_in], T_val],
    mat_vals: Arr[Fin[n_out], Ragged("nnz"), T_val],
    col_idx: Arr[Fin[n_out], Ragged("nnz"), Fin[n_in]],
    src_idx: Arr[Fin[n_boxes], Fin[n_x_boxes]],
    dst_idx: Arr[Fin[n_boxes], Distinct[Fin[n_out_boxes]]],
    out_scale: Arr[Fin[n_out], T_val],
    out: Arr[Fin[n_out_boxes], Fin[n_out], T_val],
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
    y_oct: Arr[Fin[n_boxes], Fin[n_par], Fin[n_oct], T_val],
    node_oct_idx: Arr[Fin[n_q], Fin[n_oct]],
    node_par_signs: Arr[Fin[n_q], Fin[n_par], T_val],
    tgt_gidx: Arr[Fin[n_boxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pot: Arr[Fin[n_pts], T_val],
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
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_cases]],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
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
def pde_compressed_list1_local_gpu(
    src_l2: Arr[Fin[n_active_boxes], Fin[n_src], T_val],
    T_cases_T: Arr[Fin[n_cases], Fin[n_src], Fin[n_tgt], T_val],
    tbox_idx: Arr[Fin[n_b], Distinct[Fin[n_tboxes]]],
    pair_sbox: Arr[Fin[n_b], Fin[max_pairs], Fin[n_active_boxes]],
    pair_case_idx: Arr[Fin[n_b], Fin[max_pairs], Fin[n_cases]],
    pair_scale: Arr[Fin[n_b], Fin[max_pairs], T_val],
    x_loc: Scratch[Fin[n_b], Fin[max_pairs], Fin[n_src], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_tgt], T_val],
):
    """Cooperative ``__local``-staged GPU List 1 kernel with coalesced ``T_cases_T``."""
    for bi in tbox_idx.dom:
        y_loc = scratch(u_H.dom[0], dtype=T_val)
        for h0 in u_H.dom[0]:
            y_loc[h0] = 0.0
        for p in pair_sbox.dom[bi]:
            for ms in src_l2.dom[0]:
                x_loc[bi, p, ms] = pair_scale[bi, p] * src_l2[pair_sbox[bi, p], ms]
            for h in u_H.dom[0]:
                y_loc[h] += reduce_sum(
                    x_loc[bi, p, m] * T_cases_T[pair_case_idx[bi, p], m, h]
                    for m in src_l2.dom[0]
                )
        for h_out in u_H.dom[0]:
            u_H[tbox_idx[bi], h_out] = y_loc[h_out]


@kernel
def pde_compressed_list1_add_disp(
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    box_disp_mass: Arr[Fin[n_active_boxes], T_val],
    u_H_col0: Arr[Fin[n_tboxes], T_val],
):
    """Add per-pair 2D Laplace rank-1 displacement masses into constant mode ``u_H[:, 0]``."""
    for ti in u_H_col0.dom:
        u_H_col0[ti] += reduce_sum(
            box_disp_mass[pair_sbox[ti, p]] for p in pair_sbox.dom[ti]
        )


@kernel
def pde_direct_add_l2p(
    local_exps: Arr[Fin[n_loc_boxes], Fin[n_copy], T_val],
    tgt_pos: Arr[Fin[n_lev_boxes], Distinct[Fin[n_tboxes]]],
    loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],
    h_scale: Arr[Fin[n_copy], T_val],
    u_H: Arr[Fin[n_tboxes], Fin[n_copy], T_val],
):
    """Add ``rscale``-scaled local-expansion prefix directly into ``u_H``."""
    for b in tgt_pos.dom:
        for h in h_scale.dom:
            u_H[tgt_pos[b], h] += h_scale[h] * local_exps[loc_idx[b], h]


@kernel
def pde_gather_scale_slice(
    local_exps: Arr[Fin[n_loc_boxes], Fin[n_slice], T_val],
    loc_idx: Arr[Fin[n_lev_boxes], Fin[n_loc_boxes]],
    slice_scale: Arr[Fin[n_slice], T_val],
    slice_out: Arr[Fin[n_lev_boxes], Fin[n_slice], T_val],
):
    """Gather and scale a column slice of local-expansion coefficients on device."""
    for b in loc_idx.dom:
        for k in slice_scale.dom:
            slice_out[b, k] = slice_scale[k] * local_exps[loc_idx[b], k]


# }}}


# {{{ Checked CPU / GPU OpenCL schedules


def _parallel_2d(
    kern: Any,
    outer_loop: Any,
    inner_loop: Any,
    transform_kind: str,
    wg_size: int = 1,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked 2D OpenCL schedule via ``Schedule.parallel_for``."""
    if transform_kind == "auto":
        return Schedule(kern, target="opencl").parallel_for(
            (outer_loop, inner_loop), device="auto"
        )
    if transform_kind == "cpu":
        return Schedule(kern, target="opencl").parallel_for(
            (outer_loop, inner_loop), device="cpu"
        )
    if transform_kind != "gpu":
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'auto', 'cpu', or 'gpu'"
        )
    in_wg = int(wg_size)
    out_wg = int(outer_wg_size)
    if in_wg < 1 or out_wg < 1:
        raise ValueError(
            f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, {outer_wg_size!r}"
        )
    return Schedule(kern, target="opencl").parallel_for(
        (outer_loop, inner_loop), local_size=(out_wg, in_wg)
    )


def _parallel_1d(
    kern: Any,
    loop: Any,
    transform_kind: str,
    wg_size: int = 1,
) -> Schedule:
    """Build a checked 1D OpenCL schedule via ``Schedule.parallel_for``."""
    if transform_kind == "auto":
        return Schedule(kern, target="opencl").parallel_for(loop, device="auto")
    if transform_kind == "cpu":
        return Schedule(kern, target="opencl").parallel_for(loop, device="cpu")
    if transform_kind != "gpu":
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'auto', 'cpu', or 'gpu'"
        )
    wg = int(wg_size)
    if wg < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    return Schedule(kern, target="opencl").parallel_for(loop, local_size=wg)


@lru_cache(maxsize=64)
def pde_extract_modes_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_extract_modes``."""
    return _parallel_2d(
        pde_extract_modes,
        pde_extract_modes.b,
        pde_extract_modes.m,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=32)
def pde_box_disp_mass_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_box_disp_mass``."""
    return _parallel_1d(
        pde_box_disp_mass, pde_box_disp_mass.b, transform_kind, wg_size
    )


@lru_cache(maxsize=64)
def pde_parity_matvec_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec``."""
    return _parallel_2d(
        pde_parity_matvec,
        pde_parity_matvec.b,
        pde_parity_matvec.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_parity_matvec_box_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec_box_scale``."""
    return _parallel_2d(
        pde_parity_matvec_box_scale,
        pde_parity_matvec_box_scale.b,
        pde_parity_matvec_box_scale.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_parity_matvec_out_scale_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_parity_matvec_out_scale``."""
    return _parallel_2d(
        pde_parity_matvec_out_scale,
        pde_parity_matvec_out_scale.b,
        pde_parity_matvec_out_scale.r,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_octant_butterfly_scatter_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_octant_butterfly_scatter``."""
    return _parallel_2d(
        pde_octant_butterfly_scatter,
        pde_octant_butterfly_scatter.b,
        pde_octant_butterfly_scatter.t,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_compressed_list1_csr_schedule(
    transform_kind: str = "cpu", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_compressed_list1_csr``.

    On CPU, uses ``Schedule.expand_reduction`` so ``h`` is the unit-stride
    innermost SIMD loop over ``T_cases_T[case, m, h]`` and ``u_H[ti, h]``.
    """
    k = pde_compressed_list1_csr
    if transform_kind == "cpu":
        return Schedule(k, target="opencl").expand_reduction(k.u_H).on_groups(k.ti)
    return _parallel_2d(k, k.ti, k.h, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def pde_compressed_list1_local_gpu_schedule(
    n_src_cap: int,
    n_tgt_cap: int,
    wg_size: int = 64,
) -> Schedule:
    """Build a checked cooperative ``__local`` OpenCL GPU schedule for List 1."""
    src_cap = int(n_src_cap)
    tgt_cap = int(n_tgt_cap)
    wg = int(wg_size)
    if src_cap < 1 or tgt_cap < 1 or wg < 1:
        raise ValueError(
            f"n_src_cap, n_tgt_cap, and wg_size must be >= 1, "
            f"got {n_src_cap!r}, {n_tgt_cap!r}, {wg_size!r}"
        )
    if src_cap <= wg or tgt_cap <= wg:
        raise ValueError(
            f"n_src_cap and n_tgt_cap must exceed wg_size so all l.0 loops "
            f"share static extent wg_size; got ({src_cap}, {tgt_cap}, wg={wg})"
        )
    k = pde_compressed_list1_local_gpu
    return (
        Schedule(k, target="opencl")
        .assume(k.n_src <= src_cap)
        .assume(k.n_tgt <= tgt_cap)
        .set_memory(k.y_loc, "local")
        .contract(k.x_loc, lambda bi, p, s: s, memory="local")
        .on_groups(k.bi)
        .split(k.h0, wg)
        .split(k.ms, wg)
        .split(k.h, wg)
        .split(k.h_out, wg)
        .on_items(k.h0.inner, k.ms.inner, k.h.inner, k.h_out.inner, axis=0)
    )


@lru_cache(maxsize=32)
def pde_compressed_list1_add_disp_schedule(
    transform_kind: str = "auto", wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_compressed_list1_add_disp``."""
    return _parallel_1d(
        pde_compressed_list1_add_disp,
        pde_compressed_list1_add_disp.ti,
        transform_kind,
        wg_size,
    )


@lru_cache(maxsize=64)
def pde_direct_add_l2p_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_direct_add_l2p``."""
    return _parallel_2d(
        pde_direct_add_l2p,
        pde_direct_add_l2p.b,
        pde_direct_add_l2p.h,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


@lru_cache(maxsize=64)
def pde_gather_scale_slice_schedule(
    transform_kind: str = "auto", wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pde_gather_scale_slice``."""
    return _parallel_2d(
        pde_gather_scale_slice,
        pde_gather_scale_slice.b,
        pde_gather_scale_slice.k,
        transform_kind,
        wg_size,
        outer_wg_size,
    )


# }}}


# {{{ Portable GPU degree-bucketed packing & local-memory selection


@dataclass(frozen=True)
class PDEList1GPUBucket:
    """One dense degree bucket of target boxes for cooperative ``__local`` GPU List 1."""

    tbox_idx_dev: cla.Array  # (n_b,) int32
    pair_sbox_dev: cla.Array  # (n_b, max_pairs) int32
    pair_case_idx_dev: cla.Array  # (n_b, max_pairs) int32
    pair_scale_dev: cla.Array  # (n_b, max_pairs) T_val


@dataclass(frozen=True)
class PDEList1GPUPlan:
    """Cached degree-bucketed GPU List 1 plan for ``pde_compressed_list1_local_gpu``."""

    buckets: tuple[PDEList1GPUBucket, ...]
    has_empty_boxes: bool


def _next_pow2_at_least(n: int, floor: int = 32) -> int:
    """Return the smallest power of two at least ``max(n, floor)``."""
    v = max(int(n), int(floor))
    return 1 << (v - 1).bit_length()


def _choose_local_list1_params(
    queue: cl.CommandQueue,
    n_src: int,
    n_tgt: int,
    itemsize: int,
) -> tuple[int, int, int] | None:
    """Choose portable ``(n_src_cap, n_tgt_cap, wg_size)`` respecting device limits.

    Cooperative 1-WG-per-box ``__local`` staging is selected only when
    ``n_src <= 144`` and ``n_tgt <= 64`` (covering 2D ``q <= 12`` and 3D
    ``q <= 4`` where it delivers 1.15x-1.62x speedups).  Larger 3D stencils
    route to the flat per-(box, target) ``pde_compressed_list1_csr`` kernel to
    preserve GPU SM occupancy.
    """
    if int(n_src) > 144 or int(n_tgt) > 64:
        return None
    dev = queue.device
    max_wg = int(dev.max_work_group_size)
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    if wi_sizes:
        max_wg = min(max_wg, int(wi_sizes[0]))
    local_mem = int(dev.local_mem_size)
    if max_wg < 1 or local_mem < 1:
        return None

    max_wg_pow2 = 1 << (max_wg.bit_length() - 1)
    target_wg = 32
    wg = max(min(target_wg, max_wg_pow2), 1)

    # Ensure src_cap > wg and tgt_cap > wg so ms.inner and h.inner share static l.0 extent wg.
    min_cap = max(32, 2 * wg)
    src_cap = _next_pow2_at_least(n_src, min_cap)
    tgt_cap = _next_pow2_at_least(n_tgt, min_cap)
    if (src_cap + tgt_cap) * int(itemsize) > local_mem // 2:
        return None
    return src_cap, tgt_cap, wg


def _compute_degree_bucket_edges(counts: np.ndarray) -> list[tuple[int, int]]:
    """Group positive per-box neighbor counts into ``(lo, hi)`` dense buckets.

    Exact buckets are emitted for uniform trees (at most 4 unique degrees with
    ``>= 256`` boxes, yielding 0% padding); adaptive trees use geometric
    grouping (ratio <= 1.35) to cap launch count while bounding padding.
    """
    pos = counts[counts > 0]
    if pos.size == 0:
        return []
    u_cnts = np.unique(pos)
    if u_cnts.size == 1:
        c = int(u_cnts[0])
        return [(c, c)]
    if u_cnts.size <= 4 and pos.size >= 256:
        return [(int(c), int(c)) for c in u_cnts.tolist()]

    edges: list[tuple[int, int]] = []
    lo = int(u_cnts[0])
    hi = lo
    for c_raw in u_cnts[1:].tolist():
        c = int(c_raw)
        if c <= max(lo + 2, int(lo * 1.35)):
            hi = c
        else:
            edges.append((lo, hi))
            lo = c
            hi = c
    edges.append((lo, hi))
    return edges


def build_pde_list1_gpu_plan(
    queue: cl.CommandQueue,
    csr_starts_host: np.ndarray,
    pair_sbox_host: np.ndarray,
    pair_case_idx_host: np.ndarray,
    pair_scale_host: np.ndarray,
) -> PDEList1GPUPlan:
    """Pack CSR List 1 pairs into vectorized degree buckets on *queue*."""
    starts = np.asarray(csr_starts_host, dtype=np.int64)
    counts = np.diff(starts)
    has_empty = bool(np.any(counts == 0))
    edges = _compute_degree_bucket_edges(counts)
    if not edges:
        return PDEList1GPUPlan(buckets=(), has_empty_boxes=has_empty)

    sbox_h = np.asarray(pair_sbox_host, dtype=np.int32)
    cid_h = np.asarray(pair_case_idx_host, dtype=np.int32)
    scale_h = np.asarray(pair_scale_host)
    buckets: list[PDEList1GPUBucket] = []

    for lo, hi in edges:
        rows = np.flatnonzero((counts >= lo) & (counts <= hi)).astype(np.int32)
        if rows.size == 0:
            continue
        b_counts = counts[rows]
        b_max = int(b_counts.max())
        b_starts = starts[rows]
        if lo == hi or bool(np.all(b_counts == b_max)):
            gather = b_starts[:, None] + np.arange(b_max, dtype=np.int64)[None, :]
            sbox_2d = np.ascontiguousarray(sbox_h[gather], dtype=np.int32)
            cid_2d = np.ascontiguousarray(cid_h[gather], dtype=np.int32)
            scale_2d = np.ascontiguousarray(scale_h[gather])
        else:
            n_b_val = int(rows.size)
            sbox_2d = np.zeros((n_b_val, b_max), dtype=np.int32)
            cid_2d = np.zeros((n_b_val, b_max), dtype=np.int32)
            scale_2d = np.zeros((n_b_val, b_max), dtype=scale_h.dtype)
            col_grid = np.broadcast_to(
                np.arange(b_max, dtype=np.int64)[None, :], (n_b_val, b_max)
            )
            valid = col_grid < b_counts[:, None]
            flat_src = np.repeat(b_starts, b_counts) + col_grid[valid]
            sbox_2d[valid] = sbox_h[flat_src]
            cid_2d[valid] = cid_h[flat_src]
            scale_2d[valid] = scale_h[flat_src]

        buckets.append(
            PDEList1GPUBucket(
                tbox_idx_dev=cla.to_device(queue, np.ascontiguousarray(rows)),
                pair_sbox_dev=cla.to_device(queue, sbox_2d),
                pair_case_idx_dev=cla.to_device(queue, cid_2d),
                pair_scale_dev=cla.to_device(queue, scale_2d),
            )
        )

    return PDEList1GPUPlan(buckets=tuple(buckets), has_empty_boxes=has_empty)


def _build_gpu_plan_from_dev(
    queue: cl.CommandQueue,
    csr_starts_dev: cla.Array,
    sbox_vals: cla.Array,
    cid_vals: cla.Array,
    scale_vals: cla.Array,
    n_pairs: int,
    wait_for: Sequence[cl.Event] | None = None,
) -> PDEList1GPUPlan:
    """Build a fresh :class:`PDEList1GPUPlan` from device CSR buffers.

    Waits for *wait_for* and pending CSR array events before reading back to
    host, and handles zero-size pair buffers without dereferencing ``.data``.
    """
    deps = collect_events(wait_for, csr_starts_dev, sbox_vals, cid_vals, scale_vals)
    if deps:
        cl.wait_for_events(deps)
    starts_h = (
        np.empty(0, dtype=np.int32)
        if int(csr_starts_dev.size) == 0
        else csr_starts_dev.get(queue=queue)
    )
    if int(n_pairs) == 0 or int(sbox_vals.size) == 0:
        sbox_h = np.empty(0, dtype=np.int32)
        cid_h = np.empty(0, dtype=np.int32)
        scale_h = np.empty(0, dtype=scale_vals.dtype)
    else:
        sbox_h = sbox_vals.get(queue=queue)
        cid_h = cid_vals.get(queue=queue)
        scale_h = scale_vals.get(queue=queue)
    return build_pde_list1_gpu_plan(queue, starts_h, sbox_h, cid_h, scale_h)


# }}}


# {{{ Runtime launch wrappers


def _select_2d_schedule(
    sched_fn: Any,
    queue: cl.CommandQueue,
    transform: str,
    inner_extent: int,
    outer_extent: int,
) -> Schedule:
    """Select an adaptive or explicit CPU/GPU 2D ``Schedule`` for *queue*."""
    if transform == "auto":
        return sched_fn("auto")
    kind, wg = resolve_transform_kind(queue, transform)
    if kind == "cpu":
        return sched_fn("cpu")
    in_wg, out_wg = choose_gpu_2d_wg(queue, wg, int(inner_extent), int(outer_extent))
    return sched_fn("gpu", in_wg, out_wg)


def _select_1d_schedule(
    sched_fn: Any,
    queue: cl.CommandQueue,
    transform: str,
) -> Schedule:
    """Select an adaptive or explicit CPU/GPU 1D ``Schedule`` for *queue*."""
    if transform == "auto":
        return sched_fn("auto")
    kind, wg = resolve_transform_kind(queue, transform)
    return sched_fn(kind, wg) if kind == "gpu" else sched_fn("cpu")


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
    _ = owner
    if out_dev.size == 0:
        deps = collect_events(wait_for, x_dev, mode_idx_dev, out_dev)
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        out_dev.add_event(evt)
        return evt
    sched = _select_2d_schedule(
        pde_extract_modes_schedule,
        queue,
        transform,
        int(out_dev.shape[1]),
        int(out_dev.shape[0]),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("mode_idx",),
        auto_events=True,
        x=x_dev,
        mode_idx=mode_idx_dev,
        out=out_dev,
    )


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
    _ = owner
    if out_dev.size == 0:
        deps = collect_events(
            wait_for, src_act_dev, disp_w_src_dev, box_scale_dev, out_dev
        )
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        out_dev.add_event(evt)
        return evt
    sched = _select_1d_schedule(pde_box_disp_mass_schedule, queue, transform)
    return sched.launch(
        queue,
        wait_for=wait_for,
        auto_events=True,
        src_act=src_act_dev,
        disp_w_src=disp_w_src_dev,
        box_scale=box_scale_dev,
        out=out_dev,
    )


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
    _ = owner
    if box_scale_dev is not None and out_scale_dev is not None:
        raise ValueError("box_scale_dev and out_scale_dev cannot both be set")
    if box_scale_dev is not None and accumulate:
        raise ValueError("box_scale_dev with accumulate=True is not supported")

    if int(src_idx_dev.size) == 0 or pmat.n_out == 0:
        deps = collect_events(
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
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        out_dev.add_event(evt)
        return evt

    mat_vals = Rows(pmat.mat_vals_dev, offsets=pmat.row_starts_dev)
    col_idx = Rows(pmat.col_idx_dev, offsets=pmat.row_starts_dev)
    check_args = ("mat_vals", "col_idx", "src_idx", "dst_idx")
    n_out_val = int(pmat.n_out)
    n_boxes_val = int(src_idx_dev.size)

    if box_scale_dev is not None:
        sched = _select_2d_schedule(
            pde_parity_matvec_box_scale_schedule, queue, transform, n_out_val, n_boxes_val
        )
        return sched.launch(
            queue,
            wait_for=wait_for,
            checking_once=check_args,
            auto_events=True,
            x=x_dev,
            mat_vals=mat_vals,
            col_idx=col_idx,
            src_idx=src_idx_dev,
            dst_idx=dst_idx_dev,
            box_scale=box_scale_dev,
            out=out_dev,
        )
    if out_scale_dev is not None:
        sched = _select_2d_schedule(
            pde_parity_matvec_out_scale_schedule, queue, transform, n_out_val, n_boxes_val
        )
        return sched.launch(
            queue,
            wait_for=wait_for,
            checking_once=check_args,
            auto_events=True,
            x=x_dev,
            mat_vals=mat_vals,
            col_idx=col_idx,
            src_idx=src_idx_dev,
            dst_idx=dst_idx_dev,
            out_scale=out_scale_dev,
            out=out_dev,
            accumulate=bool(accumulate),
        )
    sched = _select_2d_schedule(
        pde_parity_matvec_schedule, queue, transform, n_out_val, n_boxes_val
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=check_args,
        auto_events=True,
        x=x_dev,
        mat_vals=mat_vals,
        col_idx=col_idx,
        src_idx=src_idx_dev,
        dst_idx=dst_idx_dev,
        out=out_dev,
        accumulate=bool(accumulate),
    )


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
    _ = owner
    n_boxes_val = int(y_oct_dev.shape[0])
    if n_boxes_val == 0 or oct_meta.n_q == 0:
        deps = collect_events(
            wait_for,
            y_oct_dev,
            oct_meta.node_oct_idx_dev,
            oct_meta.node_par_signs_dev,
            tgt_gidx_dev,
            pot_dev,
        )
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        pot_dev.add_event(evt)
        return evt

    sched = _select_2d_schedule(
        pde_octant_butterfly_scatter_schedule,
        queue,
        transform,
        int(oct_meta.n_q),
        n_boxes_val,
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("node_oct_idx", "tgt_gidx"),
        auto_events=True,
        y_oct=y_oct_dev.reshape(n_boxes_val, oct_meta.n_par, oct_meta.n_oct),
        node_oct_idx=oct_meta.node_oct_idx_dev,
        node_par_signs=oct_meta.node_par_signs_dev,
        tgt_gidx=tgt_gidx_dev,
        pot=pot_dev,
        accumulate=bool(accumulate),
    )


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
    gpu_plan: PDEList1GPUPlan | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> cl.Event:
    """Launch compressed List 1 (and optional displacement add) on *queue*.

    Uses the unified ``expand_reduction`` CPU schedule on CPU devices and the
    cooperative ``__local``-staged GPU kernel on GPUs (falling back to ragged
    CSR only if ``n_src + n_tgt`` exceeds half of ``device.local_mem_size``).
    """
    _ = owner
    if u_H_dev.size == 0:
        deps = collect_events(
            wait_for,
            src_l2_dev,
            T_cases_T_dev,
            csr_starts_dev,
            pair_sbox_dev,
            pair_case_idx_dev,
            pair_scale_dev,
            box_disp_mass_dev,
            u_H_dev,
        )
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        u_H_dev.add_event(evt)
        return evt

    sbox_vals = pair_sbox_dev[:n_pairs]
    cid_vals = pair_case_idx_dev[:n_pairs]
    scale_vals = pair_scale_dev[:n_pairs]
    kind, wg = resolve_transform_kind(queue, transform)
    pair_sbox = Rows(sbox_vals, offsets=csr_starts_dev)

    if kind == "cpu":
        evt = pde_compressed_list1_csr_schedule("cpu").launch(
            queue,
            wait_for=wait_for,
            checking_once=("pair_sbox", "pair_case_idx", "pair_scale"),
            auto_events=True,
            src_l2=src_l2_dev,
            T_cases_T=T_cases_T_dev,
            pair_sbox=pair_sbox,
            pair_case_idx=Rows(cid_vals, offsets=csr_starts_dev),
            pair_scale=Rows(scale_vals, offsets=csr_starts_dev),
            u_H=u_H_dev,
        )
    else:
        local_params = _choose_local_list1_params(
            queue,
            int(src_l2_dev.shape[1]),
            int(u_H_dev.shape[1]),
            int(u_H_dev.dtype.itemsize),
        )
        used_local = False
        evt = None
        if local_params is not None:
            src_cap, tgt_cap, local_wg = local_params
            plan = (
                gpu_plan
                if gpu_plan is not None
                else _build_gpu_plan_from_dev(
                    queue,
                    csr_starts_dev,
                    sbox_vals,
                    cid_vals,
                    scale_vals,
                    n_pairs,
                    wait_for=wait_for,
                )
            )
            needs_zero = plan.has_empty_boxes or not plan.buckets
            if not needs_zero or u_H_dev.flags.c_contiguous:
                try:
                    cur_wait: Sequence[cl.Event] | None = wait_for
                    if needs_zero:
                        fill_wait = collect_events(cur_wait, u_H_dev)
                        evt = cl.enqueue_fill_buffer(
                            queue,
                            u_H_dev.base_data,
                            np.uint8(0),
                            int(getattr(u_H_dev, "offset", 0)),
                            int(u_H_dev.nbytes),
                            wait_for=fill_wait or None,
                        )
                        u_H_dev.add_event(evt)
                        cur_wait = [evt]
                    sched = pde_compressed_list1_local_gpu_schedule(
                        src_cap, tgt_cap, local_wg
                    )
                    for bucket in plan.buckets:
                        evt = sched.launch(
                            queue,
                            wait_for=cur_wait,
                            checking_once=("tbox_idx", "pair_sbox", "pair_case_idx"),
                            auto_events=True,
                            src_l2=src_l2_dev,
                            T_cases_T=T_cases_T_dev,
                            tbox_idx=bucket.tbox_idx_dev,
                            pair_sbox=bucket.pair_sbox_dev,
                            pair_case_idx=bucket.pair_case_idx_dev,
                            pair_scale=bucket.pair_scale_dev,
                            u_H=u_H_dev,
                        )
                        cur_wait = [evt]
                    if evt is None:
                        deps = collect_events(cur_wait, u_H_dev)
                        evt = cl.enqueue_marker(queue, wait_for=deps or None)
                        u_H_dev.add_event(evt)
                    used_local = True
                except cl.LogicError as exc:
                    if exc.code in (
                        cl.status_code.INVALID_WORK_GROUP_SIZE,
                        cl.status_code.INVALID_WORK_ITEM_SIZE,
                    ):
                        used_local = False
                    else:
                        raise
        if not used_local:
            in_wg, out_wg = choose_gpu_2d_wg(
                queue, wg, int(u_H_dev.shape[1]), int(u_H_dev.shape[0])
            )
            evt = pde_compressed_list1_csr_schedule("gpu", in_wg, out_wg).launch(
                queue,
                wait_for=wait_for,
                checking_once=("pair_sbox", "pair_case_idx", "pair_scale"),
                auto_events=True,
                src_l2=src_l2_dev,
                T_cases_T=T_cases_T_dev,
                pair_sbox=pair_sbox,
                pair_case_idx=Rows(cid_vals, offsets=csr_starts_dev),
                pair_scale=Rows(scale_vals, offsets=csr_starts_dev),
                u_H=u_H_dev,
            )

    if box_disp_mass_dev is not None and n_pairs > 0:
        disp_sched = _select_1d_schedule(
            pde_compressed_list1_add_disp_schedule, queue, transform
        )
        evt = disp_sched.launch(
            queue,
            wait_for=[evt],
            checking_once=("pair_sbox",),
            auto_events=True,
            pair_sbox=pair_sbox,
            box_disp_mass=box_disp_mass_dev,
            u_H_col0=u_H_dev[:, 0],
        )
        u_H_dev.add_event(evt)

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
    _ = owner
    if int(tgt_pos_dev.size) == 0 or n_copy == 0:
        deps = collect_events(
            wait_for, local_exps_dev, tgt_pos_dev, loc_idx_dev, h_scale_dev, u_H_dev
        )
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        u_H_dev.add_event(evt)
        return evt

    sched = _select_2d_schedule(
        pde_direct_add_l2p_schedule,
        queue,
        transform,
        int(n_copy),
        int(tgt_pos_dev.size),
    )
    evt = sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("tgt_pos", "loc_idx"),
        auto_events=True,
        local_exps=local_exps_dev[:, :n_copy],
        tgt_pos=tgt_pos_dev,
        loc_idx=loc_idx_dev,
        h_scale=h_scale_dev,
        u_H=u_H_dev[:, :n_copy],
    )
    u_H_dev.add_event(evt)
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
    _ = owner
    if int(loc_idx_dev.size) == 0 or n_slice == 0:
        deps = collect_events(
            wait_for, local_exps_dev, loc_idx_dev, slice_scale_dev, slice_out_dev
        )
        evt = cl.enqueue_marker(queue, wait_for=deps or None)
        slice_out_dev.add_event(evt)
        return evt

    sched = _select_2d_schedule(
        pde_gather_scale_slice_schedule,
        queue,
        transform,
        int(n_slice),
        int(loc_idx_dev.size),
    )
    return sched.launch(
        queue,
        wait_for=wait_for,
        checking_once=("loc_idx",),
        auto_events=True,
        local_exps=local_exps_dev[:, slice_offset : slice_offset + n_slice],
        loc_idx=loc_idx_dev,
        slice_scale=slice_scale_dev,
        slice_out=slice_out_dev,
    )


# }}}


__all__ = [
    "PDEList1GPUBucket",
    "PDEList1GPUPlan",
    "build_pde_list1_gpu_plan",
    "pde_box_disp_mass",
    "pde_box_disp_mass_schedule",
    "pde_compressed_list1_add_disp",
    "pde_compressed_list1_add_disp_schedule",
    "pde_compressed_list1_csr",
    "pde_compressed_list1_csr_schedule",
    "pde_compressed_list1_local_gpu",
    "pde_compressed_list1_local_gpu_schedule",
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
