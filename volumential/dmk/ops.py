# SPDX-License-Identifier: MIT
"""Device-resident ``loopty 0.8`` kernels and OpenCL wrappers for multilevel DMK.

Implements all DMK-specific OpenCL execution primitives as top-level
polymorphic ``loopty.kernel`` definitions with checked CPU and GPU schedules
and context-cached ``Schedule.compiled(ctx)`` launchers:

- :func:`pw_colleague_translate`: general count-free ``Ragged`` CSR colleague
  plane-wave translation supporting scalar (``1x1``) and matrix/dyadic
  (``n_out x n_in``) Fourier symbols in 2D and 3D.
- :func:`pw_directional_colleague_translate`: factored 1D directional
  plane-wave colleague translation on complete Cartesian non-leaf lattices
  with Hermitian half-space symmetry and pre-split neighbor sentinel masks.
- :func:`box_dmk_directional_sog` and :func:`box_dmk_csr_sog`: uniform and
  2:1 adaptive Box-DMK Sum-of-Gaussians (SOG) local sweeps.
- :func:`box_dmk_apply_laplacian_tail`: fused leaf-box Laplacian asymptotic
  tail correction.

Generic tensor and leaf-particle primitives (``contract_axis``,
``tensor_contract_nd``, ``gather_boxes``, ``scatter_boxes``,
``gather_leaf_particles``, ``scatter_add_leaf_particles``) are
re-exported from ``volumential._runtime.tensor_ops``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import Any

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from lanky.prelude import Int, Nat, Real
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Ragged,
    Rows,
    Schedule,
    kernel,
    reduce_sum,
)
from loopty.math import where

from volumential._runtime.device import (
    arrays_overlap,
    attach_event,
    choose_gpu_2d_wg,
    collect_events,
    ensure_contiguous_device,
    resolve_transform_kind,
)
from volumential._runtime.tensor_ops import (
    _as_i32_indices,
    _launch_compiled,
    contract_axis,
    gather_boxes,
    gather_leaf_particles,
    scatter_add_leaf_particles,
    scatter_boxes,
    tensor_contract_nd,
)


T_val = DType("T_val", default=Real, kind="inexact")
T_src = DType("T_src", default=Real, kind="inexact")
T_sym = DType("T_sym", default=Real, kind="inexact")
T_shift = DType("T_shift", default=Real, kind="inexact")
T_out = DType("T_out", default=Real, kind="inexact")
T_idx = DType("T_idx", default=Int, kind="integer")


class DMKExecutorCache:
    """Owner handle retaining compiled DMK ``loopty`` call handles per context.

    Pass an instance as ``cache_owner`` (or let
    :class:`~volumential.dmk.solver.DMKBoxTreeSolver` own its own cache) so
    compiled call handles stay alive for the lifetime of the owner while
    compiled OpenCL binaries are shared weakly per :class:`pyopencl.Context`
    inside ``loopty``'s context cache.
    """

    def __init__(self) -> None:
        """Initialize an empty DMK compiled-handle cache."""
        self._dmk_loopty_compiled: dict[tuple[Any, ...], Any] = {}
        self._runtime_loopty_compiled: dict[tuple[Any, ...], Any] = {}


def _check_transform(transform_kind: str, wg_size: int) -> int:
    """Validate *transform_kind* and *wg_size* for schedule builders."""
    if transform_kind not in ("cpu", "gpu"):
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
        )
    wg = int(wg_size)
    if wg < 1:
        raise ValueError(f"wg_size must be >= 1, got {wg_size!r}")
    return wg


def _check_transform_2d(
    transform_kind: str, wg_size: int, outer_wg_size: int
) -> tuple[int, int]:
    """Validate *transform_kind*, *wg_size*, and *outer_wg_size*."""
    in_wg = _check_transform(transform_kind, wg_size)
    out_wg = int(outer_wg_size)
    if out_wg < 1:
        raise ValueError(f"outer_wg_size must be >= 1, got {outer_wg_size!r}")
    return in_wg, out_wg


def _get_dmk_compiled(
    cache_owner: Any | None,
    ctx: cl.Context,
    key: tuple[Any, ...],
    sched: Schedule,
    *,
    check_once: tuple[str, ...] = (),
):
    """Compile *sched* on *ctx* using ``loopty``'s context cache and optional owner."""
    if cache_owner is not None:
        local = getattr(cache_owner, "_dmk_loopty_compiled", None)
        if local is None:
            local = {}
            cache_owner._dmk_loopty_compiled = local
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


def _run_with_gpu_fallback(
    transform_kind: str,
    wg_size: int,
    launcher: Callable[[str, int], cl.Event],
) -> cl.Event:
    """Launch with *(transform_kind, wg_size)*, falling back to CPU on invalid WG size."""
    try:
        return launcher(transform_kind, wg_size)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            return launcher("cpu", 1)
        raise


def _run_with_gpu_fallback_2d(
    queue: cl.CommandQueue,
    transform_kind: str,
    wg_size: int,
    inner_extent: int,
    outer_extent: int,
    launcher: Callable[[str, int, int], cl.Event],
) -> cl.Event:
    """Launch with portable 2D GPU work-group packing, falling back to CPU on invalid WG."""
    in_wg, out_wg = (
        choose_gpu_2d_wg(queue, wg_size, inner_extent, outer_extent)
        if transform_kind == "gpu"
        else (1, 1)
    )
    try:
        return launcher(transform_kind, in_wg, out_wg)
    except cl.LogicError as exc:
        if (
            transform_kind == "gpu"
            and exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE
        ):
            return launcher("cpu", 1, 1)
        raise


def split_neighbor_sentinels(nbr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a host sentinel-``-1`` neighbor array into ``(safe_idx, has_nbr)`` ``int32`` arrays."""
    raw = np.asarray(nbr, dtype=np.int32)
    has_nbr = np.ascontiguousarray(raw >= 0, dtype=np.int32)
    safe_idx = np.ascontiguousarray(np.where(raw >= 0, raw, 0), dtype=np.int32)
    return safe_idx, has_nbr


# {{{ Top-level loopty 0.8 @kernel definitions


@kernel
def split_optional_index_kernel(
    raw_idx: Arr[Fin[n_boxes], T_idx],  # noqa: F821
    safe_idx: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    has_nbr: Arr[Fin[n_boxes], np.int32],  # noqa: F821
):
    """Split sentinel ``-1`` neighbor indices into clamped ``int32`` indices and a 0/1 mask."""
    for b in raw_idx.dom:
        safe_idx[b] = where(raw_idx[b] >= 0, raw_idx[b], np.int32(0))
        has_nbr[b] = where(raw_idx[b] >= 0, np.int32(1), np.int32(0))


@kernel
def pw_colleague_translate_2d_kernel(
    src_pw: Arr[Fin[n_src], Fin[n_in], Fin[nk0], Fin[nk1], T_src],  # noqa: F821
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], T_sym],  # noqa: F821
    shift0: Arr[Fin[n_sc0], Fin[nk0], T_shift],  # noqa: F821
    shift1: Arr[Fin[n_sc1], Fin[nk1], T_shift],  # noqa: F821
    pair_sbox: Arr[Fin[n_tgt], Ragged["pairs"], Fin[n_src]],  # noqa: F821, UP037
    pair_sid0: Arr[Fin[n_tgt], Ragged["pairs"], Fin[n_sc0]],  # noqa: F821, UP037
    pair_sid1: Arr[Fin[n_tgt], Ragged["pairs"], Fin[n_sc1]],  # noqa: F821, UP037
    out_pw: Arr[Fin[n_tgt], Fin[n_out], Fin[nk0], Fin[nk1], T_out],  # noqa: F821
    *,
    accumulate: Const[bool] = False,
):
    """2D count-free CSR colleague plane-wave translation (scalar & matrix/dyadic)."""
    for bt in out_pw.dom:
        for co in out_pw.dom[bt]:
            for k0 in out_pw.dom[bt, co]:
                for k1 in out_pw.dom[bt, co, k0]:
                    if accumulate:
                        out_pw[bt, co, k0, k1] += reduce_sum(
                            symbol[co, ci, k0, k1]
                            * shift0[pair_sid0[bt, p], k0]
                            * shift1[pair_sid1[bt, p], k1]
                            * src_pw[pair_sbox[bt, p], ci, k0, k1]
                            for ci in symbol.dom[co]
                            for p in pair_sbox.dom[bt]
                        )
                    else:
                        out_pw[bt, co, k0, k1] = reduce_sum(
                            symbol[co, ci, k0, k1]
                            * shift0[pair_sid0[bt, p], k0]
                            * shift1[pair_sid1[bt, p], k1]
                            * src_pw[pair_sbox[bt, p], ci, k0, k1]
                            for ci in symbol.dom[co]
                            for p in pair_sbox.dom[bt]
                        )


@kernel
def pw_colleague_translate_3d_kernel(
    src_pw: Arr[Fin[n_src], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], T_src],  # noqa: F821
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], T_sym],  # noqa: F821
    shift0: Arr[Fin[n_sc0], Fin[nk0], T_shift],  # noqa: F821
    shift1: Arr[Fin[n_sc1], Fin[nk1], T_shift],  # noqa: F821
    shift2: Arr[Fin[n_sc2], Fin[nk2], T_shift],  # noqa: F821
    pair_sbox: Arr[Fin[n_tgt], Ragged["pairs"], Fin[n_src]],  # noqa: F821, UP037
    pair_sid0: Arr[Fin[n_tgt], Ragged["pairs"], Fin[n_sc0]],  # noqa: F821, UP037
    pair_sid1: Arr[Fin[n_tgt], Ragged["pairs"], Fin[n_sc1]],  # noqa: F821, UP037
    pair_sid2: Arr[Fin[n_tgt], Ragged["pairs"], Fin[n_sc2]],  # noqa: F821, UP037
    out_pw: Arr[Fin[n_tgt], Fin[n_out], Fin[nk0], Fin[nk1], Fin[nk2], T_out],  # noqa: F821
    *,
    accumulate: Const[bool] = False,
):
    """3D count-free CSR colleague plane-wave translation (scalar & matrix/dyadic)."""
    for bt in out_pw.dom:
        for co in out_pw.dom[bt]:
            for k0 in out_pw.dom[bt, co]:
                for k1 in out_pw.dom[bt, co, k0]:
                    for k2 in out_pw.dom[bt, co, k0, k1]:
                        if accumulate:
                            out_pw[bt, co, k0, k1, k2] += reduce_sum(
                                symbol[co, ci, k0, k1, k2]
                                * shift0[pair_sid0[bt, p], k0]
                                * shift1[pair_sid1[bt, p], k1]
                                * shift2[pair_sid2[bt, p], k2]
                                * src_pw[pair_sbox[bt, p], ci, k0, k1, k2]
                                for ci in symbol.dom[co]
                                for p in pair_sbox.dom[bt]
                            )
                        else:
                            out_pw[bt, co, k0, k1, k2] = reduce_sum(
                                symbol[co, ci, k0, k1, k2]
                                * shift0[pair_sid0[bt, p], k0]
                                * shift1[pair_sid1[bt, p], k1]
                                * shift2[pair_sid2[bt, p], k2]
                                * src_pw[pair_sbox[bt, p], ci, k0, k1, k2]
                                for ci in symbol.dom[co]
                                for p in pair_sbox.dom[bt]
                            )


@kernel
def pw_axis_shift_kernel(
    pw_in: Arr[Fin[n_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_src],  # noqa: F821
    pw_out: Arr[Fin[n_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_out],  # noqa: F821
    shift_minus: Arr[Fin[n_ax], T_shift],  # noqa: F821
    shift_plus: Arr[Fin[n_ax], T_shift],  # noqa: F821
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],  # noqa: F821
    has_minus: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],  # noqa: F821
    has_plus: Arr[Fin[n_boxes], np.int32],  # noqa: F821
):
    """Apply 3-point directional plane-wave phase shift along axis ``n_ax``."""
    for b in pw_out.dom:
        for bo in pw_out.dom[b]:
            for k_ax in pw_out.dom[b, bo]:
                for r in pw_out.dom[b, bo, k_ax]:
                    pw_out[b, bo, k_ax, r] = (
                        pw_in[b, bo, k_ax, r]
                        + where(
                            has_minus[b] != 0,
                            shift_minus[k_ax] * pw_in[nbr_minus[b], bo, k_ax, r],
                            0.0,
                        )
                        + where(
                            has_plus[b] != 0,
                            shift_plus[k_ax] * pw_in[nbr_plus[b], bo, k_ax, r],
                            0.0,
                        )
                    )


@kernel
def pw_axis_shift_slice_kernel(
    pw_in: Arr[Fin[n_in_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_src],  # noqa: F821
    pw_out: Arr[Fin[n_out_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_out],  # noqa: F821
    shift_minus: Arr[Fin[n_ax], T_shift],  # noqa: F821
    shift_plus: Arr[Fin[n_ax], T_shift],  # noqa: F821
    nbr_self: Arr[Fin[n_out_boxes], Fin[n_in_boxes]],  # noqa: F821
    nbr_minus: Arr[Fin[n_out_boxes], Fin[n_in_boxes]],  # noqa: F821
    has_minus: Arr[Fin[n_out_boxes], np.int32],  # noqa: F821
    nbr_plus: Arr[Fin[n_out_boxes], Fin[n_in_boxes]],  # noqa: F821
    has_plus: Arr[Fin[n_out_boxes], np.int32],  # noqa: F821
):
    """Apply 3-point directional shift writing only interior slab boxes."""
    for b in pw_out.dom:
        for bo in pw_out.dom[b]:
            for k_ax in pw_out.dom[b, bo]:
                for r in pw_out.dom[b, bo, k_ax]:
                    pw_out[b, bo, k_ax, r] = (
                        pw_in[nbr_self[b], bo, k_ax, r]
                        + where(
                            has_minus[b] != 0,
                            shift_minus[k_ax] * pw_in[nbr_minus[b], bo, k_ax, r],
                            0.0,
                        )
                        + where(
                            has_plus[b] != 0,
                            shift_plus[k_ax] * pw_in[nbr_plus[b], bo, k_ax, r],
                            0.0,
                        )
                    )


@kernel
def pw_axis_shift_symbol_kernel(
    pw_in: Arr[Fin[n_boxes], Fin[n_in], Fin[n_outer], Fin[n_ax], T_src],  # noqa: F821
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[n_outer], Fin[n_ax], T_sym],  # noqa: F821
    pw_out: Arr[Fin[n_boxes], Fin[n_out], Fin[n_outer], Fin[n_ax], T_out],  # noqa: F821
    shift_minus: Arr[Fin[n_ax], T_shift],  # noqa: F821
    shift_plus: Arr[Fin[n_ax], T_shift],  # noqa: F821
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],  # noqa: F821
    has_minus: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],  # noqa: F821
    has_plus: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    *,
    accumulate: Const[bool] = False,
):
    """Fuse final-axis 3-point directional shift with scalar or matrix Fourier symbol."""
    for b in pw_out.dom:
        for co in pw_out.dom[b]:
            for o in pw_out.dom[b, co]:
                for k_ax in pw_out.dom[b, co, o]:
                    val = (
                        reduce_sum(
                            symbol[co, ci, o, k_ax] * pw_in[b, ci, o, k_ax]
                            for ci in symbol.dom[co]
                        )
                        + where(
                            has_minus[b] != 0,
                            shift_minus[k_ax]
                            * reduce_sum(
                                symbol[co, ci, o, k_ax]
                                * pw_in[nbr_minus[b], ci, o, k_ax]
                                for ci in symbol.dom[co]
                            ),
                            0.0,
                        )
                        + where(
                            has_plus[b] != 0,
                            shift_plus[k_ax]
                            * reduce_sum(
                                symbol[co, ci, o, k_ax]
                                * pw_in[nbr_plus[b], ci, o, k_ax]
                                for ci in symbol.dom[co]
                            ),
                            0.0,
                        )
                    )
                    if accumulate:
                        pw_out[b, co, o, k_ax] += val
                    else:
                        pw_out[b, co, o, k_ax] = val


@kernel
def box_dmk_sog_sweep_first_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    am: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    ap: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],  # noqa: F821
    has_minus: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],  # noqa: F821
    has_plus: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    x_out: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
):
    """First-axis batched 3-neighbor Box-DMK SOG sweep broadcasting over ``m``."""
    for m in x_out.dom:
        for bt in x_out.dom[m]:
            for o in x_out.dom[m, bt]:
                for i in x_out.dom[m, bt, o]:
                    for r in x_out.dom[m, bt, o, i]:
                        acc = reduce_sum(
                            a0[m, i, p] * x_in[bt, o, p, r] for p in a0.dom[m, i]
                        )
                        if has_minus[bt] != 0:
                            acc = acc + reduce_sum(
                                am[m, i, p] * x_in[nbr_minus[bt], o, p, r]
                                for p in am.dom[m, i]
                            )
                        if has_plus[bt] != 0:
                            acc = acc + reduce_sum(
                                ap[m, i, p] * x_in[nbr_plus[bt], o, p, r]
                                for p in ap.dom[m, i]
                            )
                        x_out[m, bt, o, i, r] = acc


@kernel
def box_dmk_sog_sweep_mid_kernel(
    x_in: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    am: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    ap: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],  # noqa: F821
    has_minus: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],  # noqa: F821
    has_plus: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    x_out: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
):
    """Intermediate-axis batched 3-neighbor Box-DMK SOG sweep."""
    for m in x_out.dom:
        for bt in x_out.dom[m]:
            for o in x_out.dom[m, bt]:
                for i in x_out.dom[m, bt, o]:
                    for r in x_out.dom[m, bt, o, i]:
                        acc = reduce_sum(
                            a0[m, i, p] * x_in[m, bt, o, p, r] for p in a0.dom[m, i]
                        )
                        if has_minus[bt] != 0:
                            acc = acc + reduce_sum(
                                am[m, i, p] * x_in[m, nbr_minus[bt], o, p, r]
                                for p in am.dom[m, i]
                            )
                        if has_plus[bt] != 0:
                            acc = acc + reduce_sum(
                                ap[m, i, p] * x_in[m, nbr_plus[bt], o, p, r]
                                for p in ap.dom[m, i]
                            )
                        x_out[m, bt, o, i, r] = acc


@kernel
def box_dmk_sog_reduce_kernel(
    x_in: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], T_val],  # noqa: F821
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    am: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    ap: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    c_weights: Arr[Fin[n_m], T_val],  # noqa: F821
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],  # noqa: F821
    has_minus: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],  # noqa: F821
    has_plus: Arr[Fin[n_boxes], np.int32],  # noqa: F821
    x_out: Arr[Fin[n_boxes], Fin[n_outer], Fin[q_ord], T_val],  # noqa: F821
    *,
    accumulate: Const[bool] = False,
):
    """Final-axis 3-neighbor Box-DMK SOG contraction fused with reduction over ``m``."""
    for bt in x_out.dom:
        for o in x_out.dom[bt]:
            for i in x_out.dom[bt, o]:
                total = reduce_sum(
                    c_weights[m] * a0[m, i, p] * x_in[m, bt, o, p]
                    for m in c_weights.dom
                    for p in a0.dom[m, i]
                )
                if has_minus[bt] != 0:
                    total = total + reduce_sum(
                        c_weights[m] * am[m, i, p] * x_in[m, nbr_minus[bt], o, p]
                        for m in c_weights.dom
                        for p in am.dom[m, i]
                    )
                if has_plus[bt] != 0:
                    total = total + reduce_sum(
                        c_weights[m] * ap[m, i, p] * x_in[m, nbr_plus[bt], o, p]
                        for m in c_weights.dom
                        for p in ap.dom[m, i]
                    )
                if accumulate:
                    x_out[bt, o, i] += total
                else:
                    x_out[bt, o, i] = total


@kernel
def box_dmk_sog_self_sweep_first_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    x_out: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
):
    """First-axis self-only batched Box-DMK SOG sweep (zero neighbor reads)."""
    for m in x_out.dom:
        for bt in x_out.dom[m]:
            for o in x_out.dom[m, bt]:
                for i in x_out.dom[m, bt, o]:
                    for r in x_out.dom[m, bt, o, i]:
                        x_out[m, bt, o, i, r] = reduce_sum(
                            a0[m, i, p] * x_in[bt, o, p, r] for p in a0.dom[m, i]
                        )


@kernel
def box_dmk_sog_self_sweep_mid_kernel(
    x_in: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    x_out: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
):
    """Intermediate-axis self-only batched Box-DMK SOG sweep (zero neighbor reads)."""
    for m in x_out.dom:
        for bt in x_out.dom[m]:
            for o in x_out.dom[m, bt]:
                for i in x_out.dom[m, bt, o]:
                    for r in x_out.dom[m, bt, o, i]:
                        x_out[m, bt, o, i, r] = reduce_sum(
                            a0[m, i, p] * x_in[m, bt, o, p, r] for p in a0.dom[m, i]
                        )


@kernel
def box_dmk_sog_self_reduce_kernel(
    x_in: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], T_val],  # noqa: F821
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    c_weights: Arr[Fin[n_m], T_val],  # noqa: F821
    x_out: Arr[Fin[n_boxes], Fin[n_outer], Fin[q_ord], T_val],  # noqa: F821
    *,
    accumulate: Const[bool] = False,
):
    """Final-axis self-only Box-DMK SOG contraction fused with reduction over ``m``."""
    for bt in x_out.dom:
        for o in x_out.dom[bt]:
            for i in x_out.dom[bt, o]:
                total = reduce_sum(
                    c_weights[m] * a0[m, i, p] * x_in[m, bt, o, p]
                    for m in c_weights.dom
                    for p in a0.dom[m, i]
                )
                if accumulate:
                    x_out[bt, o, i] += total
                else:
                    x_out[bt, o, i] = total


@kernel
def box_dmk_csr_sog_axis_first_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
    mats_1d: Arr[Fin[n_m], Fin[n_cases], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    pair_mat_id: Arr[Fin[n_pairs], Fin[n_cases]],  # noqa: F821
    pair_sbox: Arr[Fin[n_pairs], Fin[n_boxes]],  # noqa: F821
    x_out: Arr[Fin[n_m], Fin[n_pairs], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
):
    """First-axis adaptive CSR Box-DMK SOG contraction gathering source leaves."""
    for m in x_out.dom:
        for p_idx in x_out.dom[m]:
            for o in x_out.dom[m, p_idx]:
                for i in x_out.dom[m, p_idx, o]:
                    for r in x_out.dom[m, p_idx, o, i]:
                        x_out[m, p_idx, o, i, r] = reduce_sum(
                            mats_1d[m, pair_mat_id[p_idx], i, p]
                            * x_in[pair_sbox[p_idx], o, p, r]
                            for p in x_out.dom[m, p_idx, o]
                        )


@kernel
def box_dmk_csr_sog_axis_mid_kernel(
    x_in: Arr[Fin[n_m], Fin[n_pairs], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
    mats_1d: Arr[Fin[n_m], Fin[n_cases], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    pair_mat_id: Arr[Fin[n_pairs], Fin[n_cases]],  # noqa: F821
    x_out: Arr[Fin[n_m], Fin[n_pairs], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],  # noqa: F821
):
    """Subsequent-axis adaptive CSR Box-DMK SOG contraction."""
    for m in x_out.dom:
        for p_idx in x_out.dom[m]:
            for o in x_out.dom[m, p_idx]:
                for i in x_out.dom[m, p_idx, o]:
                    for r in x_out.dom[m, p_idx, o, i]:
                        x_out[m, p_idx, o, i, r] = reduce_sum(
                            mats_1d[m, pair_mat_id[p_idx], i, p]
                            * x_in[m, p_idx, o, p, r]
                            for p in x_out.dom[m, p_idx, o]
                        )


@kernel
def box_dmk_csr_sog_reduce_kernel(
    n_m: Nat,
    pair_vals: Arr[Fin[n_m], Fin[n_pairs], Fin[n_q], T_val],  # noqa: F821
    lev_weights: Arr[Fin[n_m], Fin[n_levs], T_val],  # noqa: F821
    pair_ids: Arr[Fin[n_boxes], Ragged["pairs"], Fin[n_pairs]],  # noqa: F821, UP037
    pair_lev: Arr[Fin[n_boxes], Ragged["pairs"], Fin[n_levs]],  # noqa: F821, UP037
    x_out: Arr[Fin[n_boxes], Fin[n_q], T_val],  # noqa: F821
    *,
    accumulate: Const[bool] = False,
):
    """Count-free CSR reduction over List 1 pairs and Gaussian modes into target leaves."""
    for bt in x_out.dom:
        for ni in x_out.dom[bt]:
            if accumulate:
                x_out[bt, ni] += reduce_sum(
                    lev_weights[m, pair_lev[bt, p]]
                    * pair_vals[m, pair_ids[bt, p], ni]
                    for p in pair_ids.dom[bt]
                    for m in lev_weights.dom
                )
            else:
                x_out[bt, ni] = reduce_sum(
                    lev_weights[m, pair_lev[bt, p]]
                    * pair_vals[m, pair_ids[bt, p], ni]
                    for p in pair_ids.dom[bt]
                    for m in lev_weights.dom
                )


@kernel
def box_dmk_laplacian_2d_self_kernel(
    x_in: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    inv_h2: Arr[Fin[n_boxes], T_val],  # noqa: F821
    gamma_lap: Arr[Fin[n_boxes], T_val],  # noqa: F821
    gamma_self: Arr[Fin[n_boxes], T_val],  # noqa: F821
    lap_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    u_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
):
    """2D leaf Laplacian step with fused zeroth-order self term."""
    for bt in lap_out.dom:
        for i0 in lap_out.dom[bt]:
            for i1 in lap_out.dom[bt, i0]:
                lap = inv_h2[bt] * (
                    reduce_sum(d2[i0, p0] * x_in[bt, p0, i1] for p0 in d2.dom[i0])
                    + reduce_sum(d2[i1, p1] * x_in[bt, i0, p1] for p1 in d2.dom[i1])
                )
                lap_out[bt, i0, i1] = lap
                u_out[bt, i0, i1] += (
                    gamma_self[bt] * x_in[bt, i0, i1] + gamma_lap[bt] * lap
                )


@kernel
def box_dmk_laplacian_2d_step_kernel(
    x_in: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    inv_h2: Arr[Fin[n_boxes], T_val],  # noqa: F821
    gamma_lap: Arr[Fin[n_boxes], T_val],  # noqa: F821
    lap_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    u_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
):
    """2D leaf Laplacian step accumulating ``gamma_lap * Delta x``."""
    for bt in lap_out.dom:
        for i0 in lap_out.dom[bt]:
            for i1 in lap_out.dom[bt, i0]:
                lap = inv_h2[bt] * (
                    reduce_sum(d2[i0, p0] * x_in[bt, p0, i1] for p0 in d2.dom[i0])
                    + reduce_sum(d2[i1, p1] * x_in[bt, i0, p1] for p1 in d2.dom[i1])
                )
                lap_out[bt, i0, i1] = lap
                u_out[bt, i0, i1] += gamma_lap[bt] * lap


@kernel
def box_dmk_laplacian_3d_self_kernel(
    x_in: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    inv_h2: Arr[Fin[n_boxes], T_val],  # noqa: F821
    gamma_lap: Arr[Fin[n_boxes], T_val],  # noqa: F821
    gamma_self: Arr[Fin[n_boxes], T_val],  # noqa: F821
    lap_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    u_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
):
    """3D leaf Laplacian step with fused zeroth-order self term."""
    for bt in lap_out.dom:
        for i0 in lap_out.dom[bt]:
            for i1 in lap_out.dom[bt, i0]:
                for i2 in lap_out.dom[bt, i0, i1]:
                    lap = inv_h2[bt] * (
                        reduce_sum(
                            d2[i0, p0] * x_in[bt, p0, i1, i2] for p0 in d2.dom[i0]
                        )
                        + reduce_sum(
                            d2[i1, p1] * x_in[bt, i0, p1, i2] for p1 in d2.dom[i1]
                        )
                        + reduce_sum(
                            d2[i2, p2] * x_in[bt, i0, i1, p2] for p2 in d2.dom[i2]
                        )
                    )
                    lap_out[bt, i0, i1, i2] = lap
                    u_out[bt, i0, i1, i2] += (
                        gamma_self[bt] * x_in[bt, i0, i1, i2] + gamma_lap[bt] * lap
                    )


@kernel
def box_dmk_laplacian_3d_step_kernel(
    x_in: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    inv_h2: Arr[Fin[n_boxes], T_val],  # noqa: F821
    gamma_lap: Arr[Fin[n_boxes], T_val],  # noqa: F821
    lap_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
    u_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],  # noqa: F821
):
    """3D leaf Laplacian step accumulating ``gamma_lap * Delta x``."""
    for bt in lap_out.dom:
        for i0 in lap_out.dom[bt]:
            for i1 in lap_out.dom[bt, i0]:
                for i2 in lap_out.dom[bt, i0, i1]:
                    lap = inv_h2[bt] * (
                        reduce_sum(
                            d2[i0, p0] * x_in[bt, p0, i1, i2] for p0 in d2.dom[i0]
                        )
                        + reduce_sum(
                            d2[i1, p1] * x_in[bt, i0, p1, i2] for p1 in d2.dom[i1]
                        )
                        + reduce_sum(
                            d2[i2, p2] * x_in[bt, i0, i1, p2] for p2 in d2.dom[i2]
                        )
                    )
                    lap_out[bt, i0, i1, i2] = lap
                    u_out[bt, i0, i1, i2] += gamma_lap[bt] * lap


@kernel
def box_dmk_scaled_add_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_q], T_val],  # noqa: F821
    gamma0: Arr[Fin[n_boxes], T_val],  # noqa: F821
    u_out: Arr[Fin[n_boxes], Fin[n_q], T_val],  # noqa: F821
):
    """Accumulate leaf-wise scaled density ``u_out[bt, ni] += gamma0[bt] * x_in[bt, ni]``."""
    for bt in u_out.dom:
        for ni in u_out.dom[bt]:
            u_out[bt, ni] += gamma0[bt] * x_in[bt, ni]


# }}}


# {{{ Checked OpenCL schedules


@lru_cache(maxsize=32)
def split_optional_index_schedule(transform_kind: str, wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for ``split_optional_index_kernel``."""
    wg = _check_transform(transform_kind, wg_size)
    k = split_optional_index_kernel
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.b, wg)
            .on_groups(k.b.outer)
            .on_items(k.b.inner)
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def pw_colleague_translate_schedule(
    dim: int, transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for 2D/3D ``pw_colleague_translate_*_kernel``."""
    wg, out_wg = _check_transform_2d(transform_kind, wg_size, outer_wg_size)
    if dim == 2:
        k = pw_colleague_translate_2d_kernel
        if transform_kind == "gpu":
            if wg == 1 and out_wg > 1:
                return (
                    Schedule(k, target="opencl")
                    .split(k.bt, out_wg)
                    .on_groups(k.bt.outer, axis=1)
                    .on_items(k.bt.inner, axis=0)
                    .on_groups(k.k0, axis=0)
                )
            if out_wg > 1:
                return (
                    Schedule(k, target="opencl")
                    .split(k.bt, out_wg)
                    .on_groups(k.bt.outer, axis=1)
                    .on_items(k.bt.inner, axis=1)
                    .on_groups(k.k0, axis=0)
                    .split(k.k1, wg)
                    .on_groups(k.k1.outer, axis=2)
                    .on_items(k.k1.inner, axis=0)
                )
            return (
                Schedule(k, target="opencl")
                .on_groups(k.bt, axis=1)
                .on_groups(k.k0, axis=0)
                .split(k.k1, wg)
                .on_groups(k.k1.outer, axis=2)
                .on_items(k.k1.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .on_groups(k.k0, axis=0)
        )
    if dim == 3:
        k = pw_colleague_translate_3d_kernel
        if transform_kind == "gpu":
            if wg == 1 and out_wg > 1:
                return (
                    Schedule(k, target="opencl")
                    .split(k.bt, out_wg)
                    .on_groups(k.bt.outer, axis=2)
                    .on_items(k.bt.inner, axis=0)
                    .on_groups(k.k0, axis=1)
                    .on_groups(k.k1, axis=0)
                )
            if out_wg > 1:
                return (
                    Schedule(k, target="opencl")
                    .split(k.bt, out_wg)
                    .on_groups(k.bt.outer, axis=2)
                    .on_items(k.bt.inner, axis=1)
                    .on_groups(k.k0, axis=1)
                    .on_groups(k.k1, axis=0)
                    .split(k.k2, wg)
                    .on_items(k.k2.inner, axis=0)
                )
            return (
                Schedule(k, target="opencl")
                .on_groups(k.bt, axis=2)
                .on_groups(k.k0, axis=1)
                .on_groups(k.k1, axis=0)
                .split(k.k2, wg)
                .on_items(k.k2.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=2)
            .on_groups(k.k0, axis=1)
            .on_groups(k.k1, axis=0)
        )
    raise ValueError(f"pw_colleague_translate supports dim=2 or 3, got {dim}")


def _pw_axis_shift_schedule_impl(
    k: Any, transform_kind: str, wg_size: int, outer_wg_size: int
) -> Schedule:
    """Shared checked schedule builder for directional PW shift kernels."""
    wg, out_wg = _check_transform_2d(transform_kind, wg_size, outer_wg_size)
    if transform_kind == "gpu":
        if wg == 1 and out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.b, out_wg)
                .on_groups(k.b.outer, axis=2)
                .on_items(k.b.inner, axis=0)
                .on_groups(k.bo, axis=1)
                .on_groups(k.k_ax, axis=0)
            )
        if out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.b, out_wg)
                .on_groups(k.b.outer, axis=2)
                .on_items(k.b.inner, axis=1)
                .on_groups(k.bo, axis=1)
                .on_groups(k.k_ax, axis=0)
                .split(k.r, wg)
                .on_items(k.r.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.b, axis=2)
            .on_groups(k.bo, axis=1)
            .on_groups(k.k_ax, axis=0)
            .split(k.r, wg)
            .on_items(k.r.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def pw_axis_shift_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pw_axis_shift_kernel``."""
    return _pw_axis_shift_schedule_impl(
        pw_axis_shift_kernel, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def pw_axis_shift_slice_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pw_axis_shift_slice_kernel``."""
    return _pw_axis_shift_schedule_impl(
        pw_axis_shift_slice_kernel, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def pw_axis_shift_symbol_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pw_axis_shift_symbol_kernel``."""
    wg, out_wg = _check_transform_2d(transform_kind, wg_size, outer_wg_size)
    k = pw_axis_shift_symbol_kernel
    if transform_kind == "gpu":
        if wg == 1 and out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.b, out_wg)
                .on_groups(k.b.outer, axis=1)
                .on_items(k.b.inner, axis=0)
                .on_groups(k.o, axis=0)
            )
        if out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.b, out_wg)
                .on_groups(k.b.outer, axis=1)
                .on_items(k.b.inner, axis=1)
                .on_groups(k.o, axis=0)
                .split(k.k_ax, wg)
                .on_groups(k.k_ax.outer, axis=2)
                .on_items(k.k_ax.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.b, axis=1)
            .on_groups(k.o, axis=0)
            .split(k.k_ax, wg)
            .on_groups(k.k_ax.outer, axis=2)
            .on_items(k.k_ax.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.b)


def _sog_sweep_schedule_impl(
    k: Any, transform_kind: str, wg_size: int, outer_wg_size: int
) -> Schedule:
    """Shared checked schedule builder for Box-DMK SOG sweep kernels."""
    wg, out_wg = _check_transform_2d(transform_kind, wg_size, outer_wg_size)
    if transform_kind == "gpu":
        if wg == 1 and out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .on_groups(k.m, axis=2)
                .split(k.bt, out_wg)
                .on_groups(k.bt.outer, axis=1)
                .on_items(k.bt.inner, axis=0)
                .on_groups(k.o, axis=0)
            )
        if out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .on_groups(k.m, axis=2)
                .split(k.bt, out_wg)
                .on_groups(k.bt.outer, axis=1)
                .on_items(k.bt.inner, axis=1)
                .on_groups(k.o, axis=0)
                .split(k.r, wg)
                .on_items(k.r.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.m, axis=2)
            .on_groups(k.bt, axis=1)
            .on_groups(k.o, axis=0)
            .split(k.r, wg)
            .on_items(k.r.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.m, axis=1).on_groups(k.bt, axis=0)


@lru_cache(maxsize=64)
def box_dmk_sog_sweep_schedule(
    transform_kind: str,
    wg_size: int = 1,
    *,
    is_first: bool = False,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_sweep_*_kernel``."""
    k = box_dmk_sog_sweep_first_kernel if is_first else box_dmk_sog_sweep_mid_kernel
    return _sog_sweep_schedule_impl(k, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def box_dmk_sog_self_sweep_schedule(
    transform_kind: str,
    wg_size: int = 1,
    *,
    is_first: bool = False,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_self_sweep_*_kernel``."""
    k = (
        box_dmk_sog_self_sweep_first_kernel
        if is_first
        else box_dmk_sog_self_sweep_mid_kernel
    )
    return _sog_sweep_schedule_impl(k, transform_kind, wg_size, outer_wg_size)


def _sog_reduce_schedule_impl(
    k: Any, transform_kind: str, wg_size: int, outer_wg_size: int
) -> Schedule:
    """Shared checked schedule builder for Box-DMK SOG reduce kernels."""
    wg, out_wg = _check_transform_2d(transform_kind, wg_size, outer_wg_size)
    if transform_kind == "gpu":
        if wg == 1 and out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.bt, out_wg)
                .on_groups(k.bt.outer, axis=1)
                .on_items(k.bt.inner, axis=0)
                .on_groups(k.o, axis=0)
            )
        if out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.bt, out_wg)
                .on_groups(k.bt.outer, axis=1)
                .on_items(k.bt.inner, axis=1)
                .on_groups(k.o, axis=0)
                .split(k.i, wg)
                .on_groups(k.i.outer, axis=2)
                .on_items(k.i.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .on_groups(k.o, axis=0)
            .split(k.i, wg)
            .on_groups(k.i.outer, axis=2)
            .on_items(k.i.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.bt)


@lru_cache(maxsize=64)
def box_dmk_sog_reduce_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_reduce_kernel``."""
    return _sog_reduce_schedule_impl(
        box_dmk_sog_reduce_kernel, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def box_dmk_sog_self_reduce_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_self_reduce_kernel``."""
    return _sog_reduce_schedule_impl(
        box_dmk_sog_self_reduce_kernel, transform_kind, wg_size, outer_wg_size
    )


@lru_cache(maxsize=64)
def box_dmk_csr_sog_axis_schedule(
    transform_kind: str,
    wg_size: int = 1,
    *,
    is_first: bool = False,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_csr_sog_axis_*_kernel``."""
    wg, out_wg = _check_transform_2d(transform_kind, wg_size, outer_wg_size)
    k = (
        box_dmk_csr_sog_axis_first_kernel
        if is_first
        else box_dmk_csr_sog_axis_mid_kernel
    )
    if transform_kind == "gpu":
        if wg == 1 and out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .on_groups(k.m, axis=2)
                .split(k.p_idx, out_wg)
                .on_groups(k.p_idx.outer, axis=1)
                .on_items(k.p_idx.inner, axis=0)
                .on_groups(k.o, axis=0)
            )
        if out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .on_groups(k.m, axis=2)
                .split(k.p_idx, out_wg)
                .on_groups(k.p_idx.outer, axis=1)
                .on_items(k.p_idx.inner, axis=1)
                .on_groups(k.o, axis=0)
                .split(k.r, wg)
                .on_items(k.r.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.m, axis=2)
            .on_groups(k.p_idx, axis=1)
            .on_groups(k.o, axis=0)
            .split(k.r, wg)
            .on_items(k.r.inner, axis=0)
        )
    return (
        Schedule(k, target="opencl")
        .on_groups(k.m, axis=1)
        .on_groups(k.p_idx, axis=0)
    )


@lru_cache(maxsize=64)
def box_dmk_csr_sog_reduce_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_csr_sog_reduce_kernel``."""
    wg, out_wg = _check_transform_2d(transform_kind, wg_size, outer_wg_size)
    k = box_dmk_csr_sog_reduce_kernel
    if transform_kind == "gpu":
        if wg == 1 and out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.bt, out_wg)
                .on_groups(k.bt.outer, axis=0)
                .on_items(k.bt.inner, axis=0)
            )
        if out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.bt, out_wg)
                .on_groups(k.bt.outer, axis=1)
                .on_items(k.bt.inner, axis=1)
                .split(k.ni, wg)
                .on_groups(k.ni.outer, axis=0)
                .on_items(k.ni.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .split(k.ni, wg)
            .on_groups(k.ni.outer, axis=0)
            .on_items(k.ni.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.bt)


@lru_cache(maxsize=64)
def box_dmk_laplacian_schedule(
    dim: int,
    transform_kind: str,
    wg_size: int = 1,
    *,
    add_self: bool = False,
    outer_wg_size: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_laplacian_{2d,3d}_*_kernel``."""
    wg, out_wg = _check_transform_2d(transform_kind, wg_size, outer_wg_size)
    if dim == 2:
        k = (
            box_dmk_laplacian_2d_self_kernel
            if add_self
            else box_dmk_laplacian_2d_step_kernel
        )
        if transform_kind == "gpu":
            if wg == 1 and out_wg > 1:
                return (
                    Schedule(k, target="opencl")
                    .split(k.bt, out_wg)
                    .on_groups(k.bt.outer, axis=1)
                    .on_items(k.bt.inner, axis=0)
                    .on_groups(k.i0, axis=0)
                )
            if out_wg > 1:
                return (
                    Schedule(k, target="opencl")
                    .split(k.bt, out_wg)
                    .on_groups(k.bt.outer, axis=1)
                    .on_items(k.bt.inner, axis=1)
                    .on_groups(k.i0, axis=0)
                    .split(k.i1, wg)
                    .on_groups(k.i1.outer, axis=2)
                    .on_items(k.i1.inner, axis=0)
                )
            return (
                Schedule(k, target="opencl")
                .on_groups(k.bt, axis=1)
                .on_groups(k.i0, axis=0)
                .split(k.i1, wg)
                .on_groups(k.i1.outer, axis=2)
                .on_items(k.i1.inner, axis=0)
            )
        return Schedule(k, target="opencl").on_groups(k.bt)
    if dim == 3:
        k = (
            box_dmk_laplacian_3d_self_kernel
            if add_self
            else box_dmk_laplacian_3d_step_kernel
        )
        if transform_kind == "gpu":
            if wg == 1 and out_wg > 1:
                return (
                    Schedule(k, target="opencl")
                    .split(k.bt, out_wg)
                    .on_groups(k.bt.outer, axis=2)
                    .on_items(k.bt.inner, axis=0)
                    .on_groups(k.i0, axis=1)
                    .on_groups(k.i1, axis=0)
                )
            if out_wg > 1:
                return (
                    Schedule(k, target="opencl")
                    .split(k.bt, out_wg)
                    .on_groups(k.bt.outer, axis=2)
                    .on_items(k.bt.inner, axis=1)
                    .on_groups(k.i0, axis=1)
                    .on_groups(k.i1, axis=0)
                    .split(k.i2, wg)
                    .on_items(k.i2.inner, axis=0)
                )
            return (
                Schedule(k, target="opencl")
                .on_groups(k.bt, axis=2)
                .on_groups(k.i0, axis=1)
                .on_groups(k.i1, axis=0)
                .split(k.i2, wg)
                .on_items(k.i2.inner, axis=0)
            )
        return Schedule(k, target="opencl").on_groups(k.bt)
    raise ValueError(f"box_dmk_apply_laplacian_tail supports dim=2 or 3, got {dim}")


@lru_cache(maxsize=64)
def box_dmk_scaled_add_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_scaled_add_kernel``."""
    wg, out_wg = _check_transform_2d(transform_kind, wg_size, outer_wg_size)
    k = box_dmk_scaled_add_kernel
    if transform_kind == "gpu":
        if wg == 1 and out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.bt, out_wg)
                .on_groups(k.bt.outer, axis=0)
                .on_items(k.bt.inner, axis=0)
            )
        if out_wg > 1:
            return (
                Schedule(k, target="opencl")
                .split(k.bt, out_wg)
                .on_groups(k.bt.outer, axis=1)
                .on_items(k.bt.inner, axis=1)
                .split(k.ni, wg)
                .on_groups(k.ni.outer, axis=0)
                .on_items(k.ni.inner, axis=0)
            )
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .split(k.ni, wg)
            .on_groups(k.ni.outer, axis=0)
            .on_items(k.ni.inner, axis=0)
        )
    return Schedule(k, target="opencl").on_groups(k.bt)


# }}}


# {{{ Internal neighbor / shift-id preparation helpers


def _prepare_directional_neighbors(
    queue: cl.CommandQueue,
    nbr_seq: Sequence[cla.Array | np.ndarray],
    has_seq: Sequence[cla.Array | np.ndarray] | None,
    *,
    dim: int,
    n_boxes: int,
    transform_kind: str,
    wg_size: int,
    cache_owner: Any | None,
    wait_for: Sequence[cl.Event] | None,
    allocator: Any | None,
) -> tuple[list[cla.Array], list[cla.Array], list[cl.Event]]:
    """Return ``(safe_indices, has_masks, events)`` for directional neighbor passes.

    When *has_seq* is supplied (pre-split static masks from a solver or
    Box-DMK level plan), zero splitting work is performed at solve time.
    Otherwise sentinel ``-1`` entries are split on host (for NumPy inputs)
    or via ``split_optional_index_kernel`` (for device inputs).
    """
    if len(nbr_seq) != dim:
        raise ValueError(f"expected {dim} neighbor arrays, got {len(nbr_seq)}")
    if has_seq is not None:
        if len(has_seq) != dim:
            raise ValueError(f"expected {dim} neighbor mask arrays, got {len(has_seq)}")
        safe_list: list[cla.Array] = []
        has_list: list[cla.Array] = []
        for ax in range(dim):
            s_arr = _as_i32_indices(
                queue, ensure_contiguous_device(queue, nbr_seq[ax], wait_for=wait_for), wait_for=wait_for
            )
            h_arr = _as_i32_indices(
                queue, ensure_contiguous_device(queue, has_seq[ax], wait_for=wait_for), wait_for=wait_for
            )
            if s_arr.shape != (n_boxes,) or h_arr.shape != (n_boxes,):
                raise ValueError(
                    f"axis {ax} neighbor/mask arrays must have shape ({n_boxes},)"
                )
            safe_list.append(s_arr)
            has_list.append(h_arr)
        return safe_list, has_list, collect_events(wait_for, *safe_list, *has_list)

    safe_list = []
    has_list = []
    evts: list[cl.Event] = []
    for ax in range(dim):
        raw = nbr_seq[ax]
        if not isinstance(raw, cla.Array):
            raw_np = np.asarray(raw)
            if raw_np.shape != (n_boxes,):
                raise ValueError(
                    f"axis {ax} neighbor array must have shape ({n_boxes},), got {raw_np.shape}"
                )
            safe_np, has_np = split_neighbor_sentinels(raw_np)
            safe_list.append(cla.to_device(queue, safe_np, allocator=allocator))
            has_list.append(cla.to_device(queue, has_np, allocator=allocator))
            continue

        raw_dev = ensure_contiguous_device(queue, raw, wait_for=wait_for)
        if raw_dev.shape != (n_boxes,):
            raise ValueError(
                f"axis {ax} neighbor array must have shape ({n_boxes},), got {raw_dev.shape}"
            )
        safe_dev = cla.empty(queue, (n_boxes,), dtype=np.int32, allocator=allocator)
        has_dev = cla.empty(queue, (n_boxes,), dtype=np.int32, allocator=allocator)
        if n_boxes > 0:
            deps = collect_events(wait_for, raw_dev)

            def _launch_split(
                kind: str,
                wg: int,
                *,
                _raw=raw_dev,
                _safe=safe_dev,
                _has=has_dev,
                _deps=deps,
            ) -> cl.Event:
                sched = split_optional_index_schedule(kind, wg)
                compiled = _get_dmk_compiled(
                    cache_owner,
                    queue.context,
                    ("dmk_split_optional_index", kind, wg),
                    sched,
                )
                return _launch_compiled(
                    compiled,
                    queue=queue,
                    wait_for=_deps,
                    raw_idx=_raw,
                    safe_idx=_safe,
                    has_nbr=_has,
                )

            evt = _run_with_gpu_fallback(transform_kind, wg_size, _launch_split)
            attach_event(safe_dev, evt)
            attach_event(has_dev, evt)
            evts.append(evt)
        safe_list.append(safe_dev)
        has_list.append(has_dev)

    return safe_list, has_list, collect_events(evts, *safe_list, *has_list)


def _prepare_pair_shift_ids(
    queue: cl.CommandQueue,
    pair_shift_ids_dev: cla.Array | np.ndarray | Sequence[cla.Array | np.ndarray],
    *,
    dim: int,
    n_pairs: int,
    wait_for: Sequence[cl.Event] | None,
) -> tuple[list[cla.Array], list[cl.Event]]:
    """Return ``dim`` contiguous 1D ``int32`` shift-ID arrays of shape ``(n_pairs,)``."""
    if isinstance(pair_shift_ids_dev, (cla.Array, np.ndarray)):
        if isinstance(pair_shift_ids_dev, cla.Array):
            if pair_shift_ids_dev.ndim != 2 or int(pair_shift_ids_dev.shape[1]) != dim:
                raise ValueError(
                    f"pair_shift_ids_dev must have shape (n_pairs, {dim}), "
                    f"got {pair_shift_ids_dev.shape}"
                )
            if int(pair_shift_ids_dev.shape[0]) != n_pairs:
                raise ValueError(
                    "pair_sbox_dev and pair_shift_ids_dev must have the same length"
                )
            if n_pairs == 0:
                empties = [cla.empty(queue, (0,), dtype=np.int32) for _ in range(dim)]
                return empties, collect_events(wait_for, pair_shift_ids_dev)
            deps = collect_events(wait_for, pair_shift_ids_dev)
            if deps:
                cl.wait_for_events(deps)
            sids_host = np.asarray(pair_shift_ids_dev.get(queue=queue), dtype=np.int32)
        else:
            sids_host = np.asarray(pair_shift_ids_dev, dtype=np.int32)
            if sids_host.ndim != 2 or int(sids_host.shape[1]) != dim:
                raise ValueError(
                    f"pair_shift_ids_dev must have shape (n_pairs, {dim}), "
                    f"got {sids_host.shape}"
                )
            if int(sids_host.shape[0]) != n_pairs:
                raise ValueError(
                    "pair_sbox_dev and pair_shift_ids_dev must have the same length"
                )
        sids_1d = [
            cla.to_device(queue, np.ascontiguousarray(sids_host[:, ax], dtype=np.int32))
            for ax in range(dim)
        ]
        return sids_1d, collect_events(wait_for, *sids_1d)

    if len(pair_shift_ids_dev) != dim:
        raise ValueError(
            f"expected {dim} per-axis shift-ID arrays, got {len(pair_shift_ids_dev)}"
        )
    sids_1d = []
    for ax, arr in enumerate(pair_shift_ids_dev):
        a_dev = _as_i32_indices(
            queue, ensure_contiguous_device(queue, arr, wait_for=wait_for), wait_for=wait_for
        )
        if a_dev.ndim != 1 or int(a_dev.shape[0]) != n_pairs:
            raise ValueError(
                f"axis {ax} shift-ID array must have shape ({n_pairs},), got {a_dev.shape}"
            )
        sids_1d.append(a_dev)
    return sids_1d, collect_events(wait_for, *sids_1d)


# }}}


# {{{ Public OpenCL device wrappers


def pw_colleague_translate(
    queue: cl.CommandQueue,
    src_pw_dev: cla.Array | np.ndarray,
    symbol_dev: cla.Array | np.ndarray,
    shifts_1d_dev: cla.Array | Sequence[cla.Array | np.ndarray],
    csr_starts_dev: cla.Array | np.ndarray,
    pair_sbox_dev: cla.Array | np.ndarray,
    pair_shift_ids_dev: cla.Array | np.ndarray | Sequence[cla.Array | np.ndarray],
    out_pw_dev: cla.Array | None = None,
    *,
    accumulate: bool = False,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate diagonal colleague plane-wave translation on device.

    Computes for each target box ``b_t``, output component ``c_out``, and
    Fourier mode ``k = (k_0, ..., k_{d-1})``:

    .. math::

        u_{\\text{loc}}[b_t, c_{\\text{out}}, \\mathbf{k}]
        = \\sum_{p=\\text{starts}[b_t]}^{\\text{starts}[b_t+1]-1}
          \\left(\\prod_{a=0}^{d-1} \\text{shift}_a[\\text{sid}_{p,a}, k_a]\\right)
          \\sum_{c_{\\text{in}}} \\hat{D}[c_{\\text{out}}, c_{\\text{in}}, \\mathbf{k}]
          \\hat{q}[\\text{sbox}_p, c_{\\text{in}}, \\mathbf{k}]

    :arg queue: OpenCL command queue.
    :arg src_pw_dev: source plane-wave expansions, shape
        ``(n_src_boxes, n_in, *pw_shape)``.
    :arg symbol_dev: diagonal Fourier symbol, shape
        ``(n_out, n_in, *pw_shape)`` (real or complex).
    :arg shifts_1d_dev: either a stacked array ``(dim, n_shift_codes, n_pw)``
        or a sequence of ``dim`` arrays ``(n_shift_codes_a, pw_shape[a])``.
    :arg csr_starts_dev: CSR row pointers, shape ``(n_tgt_boxes + 1,)``, ``int32``.
    :arg pair_sbox_dev: CSR source box IDs, shape ``(n_pairs,)``, ``int32``.
    :arg pair_shift_ids_dev: either a 2D array ``(n_pairs, dim)`` or a sequence
        of ``dim`` contiguous 1D ``int32`` arrays of shape ``(n_pairs,)``.
    :arg out_pw_dev: optional preallocated output array of shape
        ``(n_tgt_boxes, n_out, *pw_shape)``.
    :arg accumulate: if True, add into *out_pw_dev* instead of overwriting.
    :arg transform: schedule selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional compiled-handle cache owner.
    :arg wait_for: optional OpenCL events to wait for.
    :arg allocator: optional PyOpenCL buffer allocator.
    :returns: ``(out_pw_dev, event)``.
    """
    src_arr = ensure_contiguous_device(queue, src_pw_dev, wait_for=wait_for)
    sym_arr = ensure_contiguous_device(queue, symbol_dev, wait_for=wait_for)
    starts_arr = _as_i32_indices(
        queue, ensure_contiguous_device(queue, csr_starts_dev, wait_for=wait_for), wait_for=wait_for
    )
    sbox_arr = _as_i32_indices(
        queue, ensure_contiguous_device(queue, pair_sbox_dev, wait_for=wait_for), wait_for=wait_for
    )

    if src_arr.ndim not in (4, 5):
        raise ValueError(
            f"src_pw_dev must have shape (n_src, n_in, *pw_shape) in 2D or 3D, "
            f"got {src_arr.shape}"
        )
    dim = src_arr.ndim - 2
    n_in = int(src_arr.shape[1])
    pw_shape = tuple(int(s) for s in src_arr.shape[2:])
    n_k = int(math.prod(pw_shape))

    if (
        sym_arr.ndim != dim + 2
        or int(sym_arr.shape[1]) != n_in
        or tuple(int(s) for s in sym_arr.shape[2:]) != pw_shape
    ):
        raise ValueError(
            f"symbol_dev shape {sym_arr.shape} incompatible with "
            f"(n_out, n_in={n_in}, *pw_shape={pw_shape})"
        )
    n_out = int(sym_arr.shape[0])

    if starts_arr.ndim != 1 or starts_arr.size < 1:
        raise ValueError(
            f"csr_starts_dev must be 1D with length >= 1, got {starts_arr.shape}"
        )
    n_tgt_boxes = int(starts_arr.size) - 1

    if isinstance(shifts_1d_dev, (cla.Array, np.ndarray)):
        shifts_stacked = ensure_contiguous_device(queue, shifts_1d_dev, wait_for=wait_for)
        if shifts_stacked.ndim != 3 or int(shifts_stacked.shape[0]) != dim:
            raise ValueError(
                f"stacked shifts_1d_dev must have shape (dim={dim}, n_codes, n_pw), "
                f"got {shifts_stacked.shape}"
            )
        shift_list = [shifts_stacked[a] for a in range(dim)]
    else:
        shift_list = [
            ensure_contiguous_device(queue, s, wait_for=wait_for) for s in shifts_1d_dev
        ]
        if len(shift_list) != dim:
            raise ValueError(f"expected {dim} shift tables, got {len(shift_list)}")

    shift_dtype = np.dtype(shift_list[0].dtype)
    for ax, sh in enumerate(shift_list):
        if sh.ndim != 2 or int(sh.shape[1]) != pw_shape[ax]:
            raise ValueError(
                f"shift table for axis {ax} has shape {sh.shape}, "
                f"expected (*, {pw_shape[ax]})"
            )
        if np.dtype(sh.dtype) != shift_dtype:
            raise ValueError("all per-axis shift tables must have identical dtype")

    n_pairs = int(sbox_arr.size)
    sids_1d, sid_events = _prepare_pair_shift_ids(
        queue, pair_shift_ids_dev, dim=dim, n_pairs=n_pairs, wait_for=wait_for
    )

    src_dtype = np.dtype(src_arr.dtype)
    sym_dtype = np.dtype(sym_arr.dtype)
    expected_out_shape = (n_tgt_boxes, n_out, *pw_shape)

    if out_pw_dev is not None:
        if not isinstance(out_pw_dev, cla.Array):
            raise TypeError("out_pw_dev must be a pyopencl.array.Array")
        if not out_pw_dev.flags.c_contiguous:
            raise ValueError("out_pw_dev must be C-contiguous")
        if out_pw_dev.shape != expected_out_shape:
            raise ValueError(
                f"out_pw_dev shape {out_pw_dev.shape} does not match expected "
                f"{expected_out_shape}"
            )
        out_arr = out_pw_dev
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_pw_dev to be provided")
        out_dtype = np.result_type(src_dtype, sym_dtype, shift_dtype)
        out_arr = cla.empty(
            queue, expected_out_shape, dtype=out_dtype, allocator=allocator
        )

    events = collect_events(
        sid_events, src_arr, sym_arr, starts_arr, sbox_arr, out_arr, *shift_list, *sids_1d
    )
    if n_tgt_boxes == 0 or n_k == 0 or n_out == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt
    if n_pairs == 0:
        if not accumulate:
            out_arr.fill(0, queue=queue, wait_for=events or None)
            events = collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context

    def _launch(kind: str, in_wg: int, out_wg: int) -> cl.Event:
        sched = pw_colleague_translate_schedule(dim, kind, in_wg, out_wg)
        check_args = (
            ("pair_sbox", "pair_sid0", "pair_sid1")
            if dim == 2
            else ("pair_sbox", "pair_sid0", "pair_sid1", "pair_sid2")
        )
        compiled = _get_dmk_compiled(
            cache_owner,
            ctx,
            ("dmk_pw_translate", dim, kind, (in_wg, out_wg)),
            sched,
            check_once=check_args,
        )
        kwargs: dict[str, Any] = {
            "src_pw": src_arr,
            "symbol": sym_arr,
            "shift0": shift_list[0],
            "shift1": shift_list[1],
            "pair_sbox": Rows(sbox_arr, offsets=starts_arr),
            "pair_sid0": Rows(sids_1d[0], offsets=starts_arr),
            "pair_sid1": Rows(sids_1d[1], offsets=starts_arr),
            "out_pw": out_arr,
            "accumulate": bool(accumulate),
        }
        if dim == 3:
            kwargs["shift2"] = shift_list[2]
            kwargs["pair_sid2"] = Rows(sids_1d[2], offsets=starts_arr)
        return _launch_compiled(compiled, queue=queue, wait_for=events, **kwargs)

    evt = _run_with_gpu_fallback_2d(
        queue, transform_kind, wg_size, pw_shape[-1], n_tgt_boxes, _launch
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def pw_directional_colleague_translate(
    queue: cl.CommandQueue,
    src_pw_dev: cla.Array | np.ndarray,
    symbol_dev: cla.Array | np.ndarray,
    shifts_minus_dev: Sequence[cla.Array | np.ndarray],
    shifts_plus_dev: Sequence[cla.Array | np.ndarray],
    nbr_minus_dev: Sequence[cla.Array | np.ndarray],
    nbr_plus_dev: Sequence[cla.Array | np.ndarray],
    *,
    has_minus_dev: Sequence[cla.Array | np.ndarray] | None = None,
    has_plus_dev: Sequence[cla.Array | np.ndarray] | None = None,
    inner_slice: tuple[int, int] | None = None,
    nbr_self_0_dev: cla.Array | np.ndarray | None = None,
    out_pw_dev: cla.Array | None = None,
    accumulate: bool = False,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Factored 1D directional plane-wave colleague translation on a complete grid.

    Replaces the :math:`3^d`-colleague sum with :math:`d` sequential 3-point 1D
    shift passes (reducing 3D neighbor reads from 27 to 9), fusing the final
    axis shift with the Fourier symbol multiplication.

    :arg queue: OpenCL command queue.
    :arg src_pw_dev: contiguous source plane waves of shape
        ``(n_boxes, n_in, *pw_shape)`` with ``n_in >= 1``.
    :arg symbol_dev: contiguous Fourier symbol of shape
        ``(n_out, n_in, *pw_shape)`` with ``n_out >= 1``.
    :arg shifts_minus_dev: ``dim`` 1D arrays of shape ``(pw_shape[a],)`` holding
        phase shifts applied to ``nbr_minus[a]``.
    :arg shifts_plus_dev: ``dim`` 1D arrays of shape ``(pw_shape[a],)`` holding
        phase shifts applied to ``nbr_plus[a]``.
    :arg nbr_minus_dev: ``dim`` ``int32`` arrays giving the ``-1`` neighbor
        index along each axis (length ``n_boxes``, or length ``inner_count``
        when *inner_slice* is supplied).
    :arg nbr_plus_dev: ``dim`` ``int32`` arrays giving the ``+1`` neighbor
        index along each axis.
    :arg has_minus_dev: optional ``dim`` pre-split ``0/1`` ``int32`` presence
        masks matching *nbr_minus_dev*.
    :arg has_plus_dev: optional ``dim`` pre-split ``0/1`` ``int32`` presence
        masks matching *nbr_plus_dev*.
    :arg inner_slice: optional ``(inner_offset, inner_count)`` pair trimming
        axis-0 halo planes immediately during the axis-0 shift so subsequent
        axes and the output operate only on ``inner_count`` interior boxes.
    :arg nbr_self_0_dev: optional precomputed ``int32`` array
        ``arange(inner_offset, inner_offset + inner_count)`` for *inner_slice*.
    :arg out_pw_dev: optional preallocated C-contiguous output array of shape
        ``(n_out_boxes, n_out, *pw_shape)`` that must not alias *symbol_dev*,
        shift tables, or neighbor tables.
    :arg accumulate: if True, add into *out_pw_dev* instead of overwriting.
    :arg transform: schedule selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional compiled-handle cache owner.
    :arg wait_for: optional OpenCL events to wait for.
    :arg allocator: optional PyOpenCL buffer allocator.
    :returns: ``(out_pw_dev, event)``.
    """
    src_arr = ensure_contiguous_device(queue, src_pw_dev, wait_for=wait_for)
    sym_arr = ensure_contiguous_device(queue, symbol_dev, wait_for=wait_for)
    if src_arr.ndim not in (4, 5):
        raise ValueError(
            f"src_pw_dev must have shape (n_boxes, n_in, *pw_shape) in 2D or 3D, "
            f"got {src_arr.shape}"
        )
    dim = src_arr.ndim - 2
    n_in_boxes, n_in = int(src_arr.shape[0]), int(src_arr.shape[1])
    pw_shape = tuple(int(s) for s in src_arr.shape[2:])
    n_k = int(math.prod(pw_shape))

    if inner_slice is not None:
        inner_offset, inner_count = int(inner_slice[0]), int(inner_slice[1])
        if (
            inner_offset < 0
            or inner_count < 0
            or inner_offset + inner_count > n_in_boxes
        ):
            raise ValueError(
                f"inner_slice={inner_slice!r} out of range for n_in_boxes={n_in_boxes}"
            )
        n_out_boxes = inner_count
    else:
        inner_offset = 0
        n_out_boxes = n_in_boxes

    if (
        sym_arr.ndim != dim + 2
        or int(sym_arr.shape[1]) != n_in
        or tuple(int(s) for s in sym_arr.shape[2:]) != pw_shape
    ):
        raise ValueError(
            f"symbol_dev shape {sym_arr.shape} incompatible with "
            f"(n_out, n_in={n_in}, *pw_shape={pw_shape})"
        )
    n_out = int(sym_arr.shape[0])
    if n_in < 1 or n_out < 1:
        raise ValueError(
            f"pw_directional_colleague_translate requires positive channel counts; "
            f"got n_in={n_in}, n_out={n_out}"
        )

    sh_m = [ensure_contiguous_device(queue, s, wait_for=wait_for) for s in shifts_minus_dev]
    sh_p = [ensure_contiguous_device(queue, s, wait_for=wait_for) for s in shifts_plus_dev]
    if len(sh_m) != dim or len(sh_p) != dim:
        raise ValueError(f"expected {dim} shift arrays")

    shift_dtype = np.dtype(sh_m[0].dtype)
    for ax in range(dim):
        if sh_m[ax].shape != (pw_shape[ax],) or sh_p[ax].shape != (pw_shape[ax],):
            raise ValueError(f"axis {ax} shift arrays must have shape ({pw_shape[ax]},)")
        if np.dtype(sh_m[ax].dtype) != shift_dtype or np.dtype(sh_p[ax].dtype) != shift_dtype:
            raise ValueError("all shift arrays must share the same dtype")

    src_dtype = np.dtype(src_arr.dtype)
    sym_dtype = np.dtype(sym_arr.dtype)
    expected_out_shape = (n_out_boxes, n_out, *pw_shape)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    nb_m_safe, has_m, ev_m = _prepare_directional_neighbors(
        queue,
        nbr_minus_dev,
        has_minus_dev,
        dim=dim,
        n_boxes=n_out_boxes,
        transform_kind=transform_kind,
        wg_size=wg_size,
        cache_owner=cache_owner,
        wait_for=wait_for,
        allocator=allocator,
    )
    nb_p_safe, has_p, ev_p = _prepare_directional_neighbors(
        queue,
        nbr_plus_dev,
        has_plus_dev,
        dim=dim,
        n_boxes=n_out_boxes,
        transform_kind=transform_kind,
        wg_size=wg_size,
        cache_owner=cache_owner,
        wait_for=wait_for,
        allocator=allocator,
    )

    nbr_self_0: cla.Array | None = None
    if inner_slice is not None:
        if nbr_self_0_dev is not None:
            nbr_self_0 = _as_i32_indices(
                queue,
                ensure_contiguous_device(queue, nbr_self_0_dev, wait_for=wait_for),
                wait_for=wait_for,
            )
            if nbr_self_0.shape != (n_out_boxes,):
                raise ValueError(
                    f"nbr_self_0_dev shape {nbr_self_0.shape} != ({n_out_boxes},)"
                )
        else:
            nbr_self_0 = cla.to_device(
                queue,
                np.arange(inner_offset, inner_offset + n_out_boxes, dtype=np.int32),
                allocator=allocator,
            )

    if out_pw_dev is not None:
        if not isinstance(out_pw_dev, cla.Array):
            raise TypeError("out_pw_dev must be a pyopencl.array.Array")
        if not out_pw_dev.flags.c_contiguous:
            raise ValueError("out_pw_dev must be C-contiguous")
        if out_pw_dev.shape != expected_out_shape:
            raise ValueError(
                f"out_pw_dev shape {out_pw_dev.shape} != expected {expected_out_shape}"
            )
        check_alias = (
            sym_arr,
            *sh_m,
            *sh_p,
            *nb_m_safe,
            *nb_p_safe,
            *has_m,
            *has_p,
            *(arr for arr in (*nbr_minus_dev, *nbr_plus_dev) if isinstance(arr, cla.Array)),
        )
        if any(arrays_overlap(out_pw_dev, arr) for arr in check_alias):
            raise ValueError(
                "out_pw_dev must not overlap symbol_dev, shift, or neighbor buffers"
            )
        out_arr: cla.Array | None = out_pw_dev
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_pw_dev to be provided")
        out_arr = None

    events = collect_events(
        [*ev_m, *ev_p],
        src_arr,
        sym_arr,
        out_arr,
        nbr_self_0,
        *sh_m,
        *sh_p,
        *nb_m_safe,
        *nb_p_safe,
        *has_m,
        *has_p,
    )
    if n_out_boxes == 0 or n_k == 0:
        if out_arr is None:
            out_dtype = np.result_type(src_dtype, sym_dtype, shift_dtype)
            out_arr = cla.empty(
                queue, expected_out_shape, dtype=out_dtype, allocator=allocator
            )
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    ctx = queue.context
    cur = src_arr
    mid_dtype = np.result_type(src_dtype, shift_dtype)

    # First dim - 1 axes: 1D 3-point shift passes (trimming axis-0 halo on ax == 0)
    for ax in range(dim - 1):
        n_outer = int(math.prod(pw_shape[:ax])) if ax > 0 else 1
        n_ax = pw_shape[ax]
        n_inner = int(math.prod(pw_shape[ax + 1 :]))
        n_ch_outer = n_in * n_outer
        use_slice = ax == 0 and inner_slice is not None
        nxt = cla.empty(
            queue, (n_out_boxes, n_in, *pw_shape), dtype=mid_dtype, allocator=allocator
        )

        def _launch_shift(
            kind: str,
            in_wg: int,
            out_wg: int,
            *,
            _cur=cur,
            _nxt=nxt,
            _ax=ax,
            _use_slice=use_slice,
            _n_ch_outer=n_ch_outer,
            _n_ax=n_ax,
            _n_inner=n_inner,
            _events=events,
        ) -> cl.Event:
            if _use_slice:
                assert nbr_self_0 is not None
                sched = pw_axis_shift_slice_schedule(kind, in_wg, out_wg)
                compiled = _get_dmk_compiled(
                    cache_owner,
                    ctx,
                    ("dmk_pw_axis_shift_slice", kind, (in_wg, out_wg)),
                    sched,
                    check_once=("nbr_self", "nbr_minus", "nbr_plus"),
                )
                return _launch_compiled(
                    compiled,
                    queue=queue,
                    wait_for=_events,
                    pw_in=_cur.reshape(n_in_boxes, _n_ch_outer, _n_ax, _n_inner),
                    pw_out=_nxt.reshape(n_out_boxes, _n_ch_outer, _n_ax, _n_inner),
                    shift_minus=sh_m[_ax],
                    shift_plus=sh_p[_ax],
                    nbr_self=nbr_self_0,
                    nbr_minus=nb_m_safe[_ax],
                    has_minus=has_m[_ax],
                    nbr_plus=nb_p_safe[_ax],
                    has_plus=has_p[_ax],
                )
            sched = pw_axis_shift_schedule(kind, in_wg, out_wg)
            compiled = _get_dmk_compiled(
                cache_owner,
                ctx,
                ("dmk_pw_axis_shift", kind, (in_wg, out_wg)),
                sched,
                check_once=("nbr_minus", "nbr_plus"),
            )
            return _launch_compiled(
                compiled,
                queue=queue,
                wait_for=_events,
                pw_in=_cur.reshape(n_out_boxes, _n_ch_outer, _n_ax, _n_inner),
                pw_out=_nxt.reshape(n_out_boxes, _n_ch_outer, _n_ax, _n_inner),
                shift_minus=sh_m[_ax],
                shift_plus=sh_p[_ax],
                nbr_minus=nb_m_safe[_ax],
                has_minus=has_m[_ax],
                nbr_plus=nb_p_safe[_ax],
                has_plus=has_p[_ax],
            )

        evt = _run_with_gpu_fallback_2d(
            queue, transform_kind, wg_size, n_inner, n_out_boxes, _launch_shift
        )
        cur = nxt
        del _launch_shift
        events = [evt]

    # Allocate output lazily on the final axis so at most 2 intermediate buffers live at once
    if out_arr is None:
        out_dtype = np.result_type(src_dtype, sym_dtype, shift_dtype)
        out_arr = cla.empty(
            queue, expected_out_shape, dtype=out_dtype, allocator=allocator
        )

    # Final axis (ax == dim - 1): fused 3-point shift + Fourier symbol multiply
    last_ax = dim - 1
    n_outer_last = int(math.prod(pw_shape[:-1]))
    n_ax_last = pw_shape[last_ax]

    def _launch_final(kind: str, in_wg: int, out_wg: int) -> cl.Event:
        assert out_arr is not None
        sched = pw_axis_shift_symbol_schedule(kind, in_wg, out_wg)
        compiled = _get_dmk_compiled(
            cache_owner,
            ctx,
            ("dmk_pw_axis_shift_sym", kind, (in_wg, out_wg)),
            sched,
            check_once=("nbr_minus", "nbr_plus"),
        )
        return _launch_compiled(
            compiled,
            queue=queue,
            wait_for=events,
            pw_in=cur.reshape(n_out_boxes, n_in, n_outer_last, n_ax_last),
            symbol=sym_arr.reshape(n_out, n_in, n_outer_last, n_ax_last),
            pw_out=out_arr.reshape(n_out_boxes, n_out, n_outer_last, n_ax_last),
            shift_minus=sh_m[last_ax],
            shift_plus=sh_p[last_ax],
            nbr_minus=nb_m_safe[last_ax],
            has_minus=has_m[last_ax],
            nbr_plus=nb_p_safe[last_ax],
            has_plus=has_p[last_ax],
            accumulate=bool(accumulate),
        )

    evt = _run_with_gpu_fallback_2d(
        queue, transform_kind, wg_size, n_ax_last, n_out_boxes, _launch_final
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def box_dmk_directional_sog(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    a0_dev: cla.Array | np.ndarray,
    am_dev: cla.Array | np.ndarray,
    ap_dev: cla.Array | np.ndarray,
    c_weights_dev: cla.Array | np.ndarray,
    nbr_minus_dev: Sequence[cla.Array | np.ndarray],
    nbr_plus_dev: Sequence[cla.Array | np.ndarray],
    *,
    has_minus_dev: Sequence[cla.Array | np.ndarray] | None = None,
    has_plus_dev: Sequence[cla.Array | np.ndarray] | None = None,
    out_leaf_dev: cla.Array | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate uniform-grid Box-DMK Sum-of-Gaussians via ``dim`` directional sweeps.

    Batches all ``M`` Gaussians across ``dim`` sequential 1D 3-neighbor sweeps
    (fusing the weighted sum over ``m`` into the final axis pass), executing in
    ``O(M * dim * 3 * q^{dim + 1})`` flops per box completely on device.

    :arg queue: OpenCL command queue.
    :arg f_leaf_dev: leaf density tensor of shape ``(n_leaves, *q_shape)`` in 2D or 3D.
    :arg a0_dev: self-box 1D Gaussian matrices of shape ``(M, q, q)``.
    :arg am_dev: ``-1`` neighbor (``c_t - c_s = +b``) 1D matrices of shape ``(M, q, q)``.
    :arg ap_dev: ``+1`` neighbor (``c_t - c_s = -b``) 1D matrices of shape ``(M, q, q)``.
    :arg c_weights_dev: scalar SOG weights of shape ``(M,)``.
    :arg nbr_minus_dev: ``dim`` ``int32`` neighbor index arrays of shape ``(n_leaves,)``.
    :arg nbr_plus_dev: ``dim`` ``int32`` neighbor index arrays of shape ``(n_leaves,)``.
    :arg has_minus_dev: optional ``dim`` pre-split ``0/1`` ``int32`` presence masks.
    :arg has_plus_dev: optional ``dim`` pre-split ``0/1`` ``int32`` presence masks.
    :arg out_leaf_dev: optional preallocated C-contiguous output of shape
        ``(n_leaves, *q_shape)`` that must not alias *f_leaf_dev* or any
        input matrix, weight, or neighbor buffer.
    :arg accumulate: if True, add into *out_leaf_dev* instead of overwriting.
    :arg max_batch_bytes: workspace cap per Gaussian chunk (bytes).
    :arg transform: schedule selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional compiled-handle cache owner.
    :arg wait_for: optional OpenCL events to wait for.
    :arg allocator: optional PyOpenCL buffer allocator.
    :returns: ``(out_leaf_dev, event)``.
    """
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    a0_arr = ensure_contiguous_device(queue, a0_dev, wait_for=wait_for)
    am_arr = ensure_contiguous_device(queue, am_dev, wait_for=wait_for)
    ap_arr = ensure_contiguous_device(queue, ap_dev, wait_for=wait_for)
    cw_arr = ensure_contiguous_device(queue, c_weights_dev, wait_for=wait_for)

    if f_arr.ndim not in (3, 4):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, "
            f"got {f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(
            f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}"
        )
    q = q_shape[0]
    n_q = q**dim

    if a0_arr.ndim != 3 or a0_arr.shape[1:] != (q, q):
        raise ValueError(
            f"a0_dev must have shape (M, {q}, {q}), got {a0_arr.shape}"
        )
    n_m = int(a0_arr.shape[0])
    if am_arr.shape != (n_m, q, q) or ap_arr.shape != (n_m, q, q):
        raise ValueError("a0_dev, am_dev, and ap_dev must share shape (M, q, q)")
    if cw_arr.shape != (n_m,):
        raise ValueError(
            f"c_weights_dev must have shape ({n_m},), got {cw_arr.shape}"
        )

    val_dtype = np.dtype(f_arr.dtype)
    if (
        np.dtype(a0_arr.dtype) != val_dtype
        or np.dtype(am_arr.dtype) != val_dtype
        or np.dtype(ap_arr.dtype) != val_dtype
        or np.dtype(cw_arr.dtype) != val_dtype
    ):
        raise ValueError(
            "all floating-point inputs to box_dmk_directional_sog must share dtype"
        )

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    nb_m_safe, has_m, ev_m = _prepare_directional_neighbors(
        queue,
        nbr_minus_dev,
        has_minus_dev,
        dim=dim,
        n_boxes=n_leaves,
        transform_kind=transform_kind,
        wg_size=wg_size,
        cache_owner=cache_owner,
        wait_for=wait_for,
        allocator=allocator,
    )
    nb_p_safe, has_p, ev_p = _prepare_directional_neighbors(
        queue,
        nbr_plus_dev,
        has_plus_dev,
        dim=dim,
        n_boxes=n_leaves,
        transform_kind=transform_kind,
        wg_size=wg_size,
        cache_owner=cache_owner,
        wait_for=wait_for,
        allocator=allocator,
    )

    if out_leaf_dev is not None:
        if not isinstance(out_leaf_dev, cla.Array):
            raise TypeError("out_leaf_dev must be a pyopencl.array.Array")
        if not out_leaf_dev.flags.c_contiguous:
            raise ValueError("out_leaf_dev must be C-contiguous")
        if out_leaf_dev.shape != f_arr.shape or np.dtype(out_leaf_dev.dtype) != val_dtype:
            raise ValueError(
                f"out_leaf_dev shape/dtype ({out_leaf_dev.shape}, {out_leaf_dev.dtype}) "
                f"does not match ({f_arr.shape}, {val_dtype})"
            )
        check_alias = (
            f_arr,
            a0_arr,
            am_arr,
            ap_arr,
            cw_arr,
            *nb_m_safe,
            *nb_p_safe,
            *has_m,
            *has_p,
            *(arr for arr in (*nbr_minus_dev, *nbr_plus_dev) if isinstance(arr, cla.Array)),
        )
        if any(arrays_overlap(out_leaf_dev, arr) for arr in check_alias):
            raise ValueError(
                "out_leaf_dev must not overlap f_leaf_dev, matrices, weights, or neighbor buffers"
            )
        out_arr = out_leaf_dev
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_leaf_dev to be provided")
        out_arr = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)

    events = collect_events(
        [*ev_m, *ev_p],
        f_arr,
        a0_arr,
        am_arr,
        ap_arr,
        cw_arr,
        out_arr,
        *nb_m_safe,
        *nb_p_safe,
        *has_m,
        *has_p,
    )
    if n_leaves == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            out_arr.fill(0, queue=queue, wait_for=events or None)
            events = collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    ctx = queue.context
    bytes_per_m = max(1, n_leaves * n_q * val_dtype.itemsize)
    m_chunk = max(1, min(n_m, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))

    buf_a = cla.empty(
        queue, (m_chunk, n_leaves, *q_shape), dtype=val_dtype, allocator=allocator
    )
    buf_b = (
        cla.empty(
            queue, (m_chunk, n_leaves, *q_shape), dtype=val_dtype, allocator=allocator
        )
        if dim > 2
        else None
    )

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m, m_chunk):
        m_end = min(n_m, m_start + m_chunk)
        mc = m_end - m_start
        a0_sub = a0_arr[m_start:m_end]
        am_sub = am_arr[m_start:m_end]
        ap_sub = ap_arr[m_start:m_end]
        cw_sub = cw_arr[m_start:m_end]
        cur: cla.Array = f_arr

        for ax in range(dim - 1):
            is_first = ax == 0
            n_outer = q**ax
            n_inner = q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]
            assert dst is not None

            def _launch_sweep(
                kind: str,
                in_wg: int,
                out_wg: int,
                *,
                _is_first=is_first,
                _cur=cur,
                _dst=dst,
                _ax=ax,
                _mc=mc,
                _n_outer=n_outer,
                _n_inner=n_inner,
                _a0=a0_sub,
                _am=am_sub,
                _ap=ap_sub,
                _evts=events,
            ) -> cl.Event:
                sched = box_dmk_sog_sweep_schedule(
                    kind, in_wg, is_first=_is_first, outer_wg_size=out_wg
                )
                compiled = _get_dmk_compiled(
                    cache_owner,
                    ctx,
                    ("box_dmk_sog_sweep", bool(_is_first), kind, (in_wg, out_wg)),
                    sched,
                    check_once=("nbr_minus", "nbr_plus"),
                )
                x_in_view = (
                    _cur.reshape(n_leaves, _n_outer, q, _n_inner)
                    if _is_first
                    else _cur.reshape(_mc, n_leaves, _n_outer, q, _n_inner)
                )
                return _launch_compiled(
                    compiled,
                    queue=queue,
                    wait_for=_evts,
                    x_in=x_in_view,
                    a0=_a0,
                    am=_am,
                    ap=_ap,
                    nbr_minus=nb_m_safe[_ax],
                    has_minus=has_m[_ax],
                    nbr_plus=nb_p_safe[_ax],
                    has_plus=has_p[_ax],
                    x_out=_dst.reshape(_mc, n_leaves, _n_outer, q, _n_inner),
                )

            last_evt = _run_with_gpu_fallback_2d(
                queue, transform_kind, wg_size, n_inner, n_leaves, _launch_sweep
            )
            cur = dst
            events = [last_evt]

        last_ax = dim - 1
        n_outer_last = q ** (dim - 1)
        use_accum = bool(accumulate) or (m_start > 0)

        def _launch_reduce(
            kind: str,
            in_wg: int,
            out_wg: int,
            *,
            _cur=cur,
            _mc=mc,
            _use_accum=use_accum,
            _a0=a0_sub,
            _am=am_sub,
            _ap=ap_sub,
            _cw=cw_sub,
            _evts=events,
        ) -> cl.Event:
            sched = box_dmk_sog_reduce_schedule(kind, in_wg, out_wg)
            compiled = _get_dmk_compiled(
                cache_owner,
                ctx,
                ("box_dmk_sog_reduce", kind, (in_wg, out_wg)),
                sched,
                check_once=("nbr_minus", "nbr_plus"),
            )
            return _launch_compiled(
                compiled,
                queue=queue,
                wait_for=_evts,
                x_in=_cur.reshape(_mc, n_leaves, n_outer_last, q),
                a0=_a0,
                am=_am,
                ap=_ap,
                c_weights=_cw,
                nbr_minus=nb_m_safe[last_ax],
                has_minus=has_m[last_ax],
                nbr_plus=nb_p_safe[last_ax],
                has_plus=has_p[last_ax],
                x_out=out_arr.reshape(n_leaves, n_outer_last, q),
                accumulate=bool(_use_accum),
            )

        last_evt = _run_with_gpu_fallback_2d(
            queue, transform_kind, wg_size, q, n_leaves, _launch_reduce
        )
        events = [last_evt]

    assert last_evt is not None
    attach_event(out_arr, last_evt)
    return out_arr, last_evt


def box_dmk_sog_self(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    a0_dev: cla.Array | np.ndarray,
    c_weights_dev: cla.Array | np.ndarray,
    *,
    out_leaf_dev: cla.Array | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate self-only Box-DMK Sum-of-Gaussians modes with zero neighbor reads.

    Applies :math:`\\sum_{m=0}^{M-1} c_m (A_0^{(m)})^{\\otimes d} f_b` independently
    on each leaf box for short-range Gaussian modes whose neighbor integral
    matrices vanish to machine precision.
    """
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    a0_arr = ensure_contiguous_device(queue, a0_dev, wait_for=wait_for)
    cw_arr = ensure_contiguous_device(queue, c_weights_dev, wait_for=wait_for)

    if f_arr.ndim not in (3, 4):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, "
            f"got {f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(
            f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}"
        )
    q = q_shape[0]
    n_q = q**dim

    if a0_arr.ndim != 3 or a0_arr.shape[1:] != (q, q):
        raise ValueError(
            f"a0_dev must have shape (M, {q}, {q}), got {a0_arr.shape}"
        )
    n_m = int(a0_arr.shape[0])
    if cw_arr.shape != (n_m,):
        raise ValueError(
            f"c_weights_dev must have shape ({n_m},), got {cw_arr.shape}"
        )
    val_dtype = np.dtype(f_arr.dtype)
    if np.dtype(a0_arr.dtype) != val_dtype or np.dtype(cw_arr.dtype) != val_dtype:
        raise ValueError("all inputs to box_dmk_sog_self must share dtype")

    if out_leaf_dev is not None:
        if not isinstance(out_leaf_dev, cla.Array):
            raise TypeError("out_leaf_dev must be a pyopencl.array.Array")
        if not out_leaf_dev.flags.c_contiguous:
            raise ValueError("out_leaf_dev must be C-contiguous")
        if out_leaf_dev.shape != f_arr.shape or np.dtype(out_leaf_dev.dtype) != val_dtype:
            raise ValueError("out_leaf_dev shape/dtype must match f_leaf_dev")
        if (
            arrays_overlap(out_leaf_dev, f_arr)
            or arrays_overlap(out_leaf_dev, a0_arr)
            or arrays_overlap(out_leaf_dev, cw_arr)
        ):
            raise ValueError(
                "out_leaf_dev must not overlap f_leaf_dev, a0_dev, or c_weights_dev"
            )
        out_arr = out_leaf_dev
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_leaf_dev to be provided")
        out_arr = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)

    events = collect_events(wait_for, f_arr, a0_arr, cw_arr, out_arr)
    if n_leaves == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            out_arr.fill(0, queue=queue, wait_for=events or None)
            events = collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context
    bytes_per_m = max(1, n_leaves * n_q * val_dtype.itemsize)
    m_chunk = max(1, min(n_m, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))

    buf_a = cla.empty(
        queue, (m_chunk, n_leaves, *q_shape), dtype=val_dtype, allocator=allocator
    )
    buf_b = (
        cla.empty(
            queue, (m_chunk, n_leaves, *q_shape), dtype=val_dtype, allocator=allocator
        )
        if dim > 2
        else None
    )

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m, m_chunk):
        m_end = min(n_m, m_start + m_chunk)
        mc = m_end - m_start
        a0_sub = a0_arr[m_start:m_end]
        cw_sub = cw_arr[m_start:m_end]
        cur: cla.Array = f_arr

        for ax in range(dim - 1):
            is_first = ax == 0
            n_outer = q**ax
            n_inner = q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]
            assert dst is not None

            def _launch_self_sweep(
                kind: str,
                in_wg: int,
                out_wg: int,
                *,
                _is_first=is_first,
                _cur=cur,
                _dst=dst,
                _mc=mc,
                _n_outer=n_outer,
                _n_inner=n_inner,
                _a0=a0_sub,
                _evts=events,
            ) -> cl.Event:
                sched = box_dmk_sog_self_sweep_schedule(
                    kind, in_wg, is_first=_is_first, outer_wg_size=out_wg
                )
                compiled = _get_dmk_compiled(
                    cache_owner,
                    ctx,
                    ("box_dmk_sog_self_sweep", bool(_is_first), kind, (in_wg, out_wg)),
                    sched,
                )
                x_in_view = (
                    _cur.reshape(n_leaves, _n_outer, q, _n_inner)
                    if _is_first
                    else _cur.reshape(_mc, n_leaves, _n_outer, q, _n_inner)
                )
                return _launch_compiled(
                    compiled,
                    queue=queue,
                    wait_for=_evts,
                    x_in=x_in_view,
                    a0=_a0,
                    x_out=_dst.reshape(_mc, n_leaves, _n_outer, q, _n_inner),
                )

            last_evt = _run_with_gpu_fallback_2d(
                queue, transform_kind, wg_size, n_inner, n_leaves, _launch_self_sweep
            )
            cur = dst
            events = [last_evt]

        n_outer_last = q ** (dim - 1)
        use_accum = bool(accumulate) or (m_start > 0)

        def _launch_self_reduce(
            kind: str,
            in_wg: int,
            out_wg: int,
            *,
            _cur=cur,
            _mc=mc,
            _use_accum=use_accum,
            _a0=a0_sub,
            _cw=cw_sub,
            _evts=events,
        ) -> cl.Event:
            sched = box_dmk_sog_self_reduce_schedule(kind, in_wg, out_wg)
            compiled = _get_dmk_compiled(
                cache_owner,
                ctx,
                ("box_dmk_sog_self_reduce", kind, (in_wg, out_wg)),
                sched,
            )
            return _launch_compiled(
                compiled,
                queue=queue,
                wait_for=_evts,
                x_in=_cur.reshape(_mc, n_leaves, n_outer_last, q),
                a0=_a0,
                c_weights=_cw,
                x_out=out_arr.reshape(n_leaves, n_outer_last, q),
                accumulate=bool(_use_accum),
            )

        last_evt = _run_with_gpu_fallback_2d(
            queue, transform_kind, wg_size, q, n_leaves, _launch_self_reduce
        )
        events = [last_evt]

    assert last_evt is not None
    attach_event(out_arr, last_evt)
    return out_arr, last_evt


def box_dmk_csr_sog(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    mats_1d_dev: cla.Array | np.ndarray,
    lev_weights_dev: cla.Array | np.ndarray,
    csr_starts_dev: cla.Array | np.ndarray,
    pair_sbox_dev: cla.Array | np.ndarray,
    pair_lev_dev: cla.Array | np.ndarray,
    pair_mat_ids_dev: cla.Array | np.ndarray,
    *,
    pair_ids_dev: cla.Array | None = None,
    out_leaf_dev: cla.Array | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate adaptive 2:1 CSR Box-DMK Sum-of-Gaussians completely on device.

    :arg queue: OpenCL command queue.
    :arg f_leaf_dev: leaf density tensor of shape ``(n_leaves, *q_shape)`` in 2D or 3D.
    :arg mats_1d_dev: 1D Gaussian box-integral matrices of shape ``(M, n_cases, q, q)``.
    :arg lev_weights_dev: per-level scalar weights of shape ``(M, n_levs)``.
    :arg csr_starts_dev: ``int32`` CSR offsets of shape ``(n_leaves + 1,)``.
    :arg pair_sbox_dev: ``int32`` source leaf indices of shape ``(n_pairs,)``.
    :arg pair_lev_dev: ``int32`` level-weight indices of shape ``(n_pairs,)``.
    :arg pair_mat_ids_dev: ``int32`` per-axis 1D matrix case indices of shape
        ``(dim, n_pairs)``.
    :arg pair_ids_dev: optional precomputed ``arange(n_pairs, dtype=int32)``
        device array for zero-allocation CSR pair indexing.
    :arg out_leaf_dev: optional preallocated C-contiguous output of shape
        ``(n_leaves, *q_shape)`` that must not alias *f_leaf_dev* or any
        input matrix, weight, or CSR buffer.
    :arg accumulate: if True, add into *out_leaf_dev* instead of overwriting.
    :arg max_batch_bytes: workspace cap per Gaussian chunk (bytes).
    :arg transform: schedule selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional compiled-handle cache owner.
    :arg wait_for: optional OpenCL events to wait for.
    :arg allocator: optional PyOpenCL buffer allocator.
    :returns: ``(out_leaf_dev, event)``.
    """
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    mats_arr = ensure_contiguous_device(queue, mats_1d_dev, wait_for=wait_for)
    lw_arr = ensure_contiguous_device(queue, lev_weights_dev, wait_for=wait_for)
    starts_arr = _as_i32_indices(
        queue, ensure_contiguous_device(queue, csr_starts_dev, wait_for=wait_for), wait_for=wait_for
    )
    sbox_arr = _as_i32_indices(
        queue, ensure_contiguous_device(queue, pair_sbox_dev, wait_for=wait_for), wait_for=wait_for
    )
    plev_arr = _as_i32_indices(
        queue, ensure_contiguous_device(queue, pair_lev_dev, wait_for=wait_for), wait_for=wait_for
    )
    pmids_arr = _as_i32_indices(
        queue, ensure_contiguous_device(queue, pair_mat_ids_dev, wait_for=wait_for), wait_for=wait_for
    )

    if f_arr.ndim not in (3, 4):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, "
            f"got {f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(
            f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}"
        )
    q = q_shape[0]
    n_q = q**dim

    if mats_arr.ndim != 4 or mats_arr.shape[2:] != (q, q):
        raise ValueError(
            f"mats_1d_dev must have shape (M, n_cases, {q}, {q}), got {mats_arr.shape}"
        )
    n_m = int(mats_arr.shape[0])
    if lw_arr.ndim != 2 or int(lw_arr.shape[0]) != n_m:
        raise ValueError(
            f"lev_weights_dev must have shape ({n_m}, n_levs), got {lw_arr.shape}"
        )
    if starts_arr.shape != (n_leaves + 1,):
        raise ValueError(
            f"csr_starts_dev must have shape ({n_leaves + 1},), got {starts_arr.shape}"
        )
    n_pairs = int(sbox_arr.shape[0])
    if plev_arr.shape != (n_pairs,) or pmids_arr.shape != (dim, n_pairs):
        raise ValueError(
            f"pair_lev_dev ({plev_arr.shape}) or pair_mat_ids_dev ({pmids_arr.shape}) "
            f"incompatible with dim={dim}, n_pairs={n_pairs}"
        )

    val_dtype = np.dtype(f_arr.dtype)
    if np.dtype(mats_arr.dtype) != val_dtype or np.dtype(lw_arr.dtype) != val_dtype:
        raise ValueError("floating-point inputs to box_dmk_csr_sog must share dtype")

    if out_leaf_dev is not None:
        if not isinstance(out_leaf_dev, cla.Array):
            raise TypeError("out_leaf_dev must be a pyopencl.array.Array")
        if not out_leaf_dev.flags.c_contiguous:
            raise ValueError("out_leaf_dev must be C-contiguous")
        if out_leaf_dev.shape != f_arr.shape or np.dtype(out_leaf_dev.dtype) != val_dtype:
            raise ValueError(
                f"out_leaf_dev shape/dtype ({out_leaf_dev.shape}, {out_leaf_dev.dtype}) "
                f"does not match ({f_arr.shape}, {val_dtype})"
            )
        if any(
            arrays_overlap(out_leaf_dev, arr)
            for arr in (
                f_arr,
                mats_arr,
                lw_arr,
                starts_arr,
                sbox_arr,
                plev_arr,
                pmids_arr,
            )
        ):
            raise ValueError(
                "out_leaf_dev must not overlap f_leaf_dev, matrices, weights, or CSR buffers"
            )
        out_arr = out_leaf_dev
    else:
        if accumulate:
            raise ValueError("accumulate=True requires out_leaf_dev to be provided")
        out_arr = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)

    events = collect_events(
        wait_for, f_arr, mats_arr, lw_arr, starts_arr, sbox_arr, plev_arr, pmids_arr, out_arr
    )
    if n_leaves == 0 or n_pairs == 0 or n_m == 0:
        if not accumulate and n_leaves > 0:
            out_arr.fill(0, queue=queue, wait_for=events or None)
            events = collect_events(None, out_arr)
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(out_arr, evt)
        return out_arr, evt

    if pair_ids_dev is not None:
        pids_arr = _as_i32_indices(
            queue, ensure_contiguous_device(queue, pair_ids_dev, wait_for=wait_for), wait_for=wait_for
        )
        if pids_arr.shape != (n_pairs,):
            raise ValueError(
                f"pair_ids_dev must have shape ({n_pairs},), got {pids_arr.shape}"
            )
    else:
        pids_arr = cla.arange(queue, n_pairs, dtype=np.int32)
    events = collect_events(events, pids_arr)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context

    bytes_per_m = max(1, n_pairs * n_q * val_dtype.itemsize)
    m_chunk = max(1, min(n_m, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))

    buf_a = cla.empty(
        queue, (m_chunk, n_pairs, *q_shape), dtype=val_dtype, allocator=allocator
    )
    buf_b = cla.empty(
        queue, (m_chunk, n_pairs, *q_shape), dtype=val_dtype, allocator=allocator
    )
    pmids_ax = [pmids_arr[ax] for ax in range(dim)]

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m, m_chunk):
        m_end = min(n_m, m_start + m_chunk)
        mc = m_end - m_start
        mats_sub = mats_arr[m_start:m_end]
        lw_sub = lw_arr[m_start:m_end]

        cur: cla.Array = f_arr
        for ax in range(dim):
            is_first = ax == 0
            n_outer = q**ax
            n_inner = q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]

            def _launch_ax(
                kind: str,
                in_wg: int,
                out_wg: int,
                *,
                _is_first=is_first,
                _cur=cur,
                _dst=dst,
                _ax=ax,
                _mc=mc,
                _n_outer=n_outer,
                _n_inner=n_inner,
                _mats=mats_sub,
                _evts=events,
            ) -> cl.Event:
                sched = box_dmk_csr_sog_axis_schedule(
                    kind, in_wg, is_first=_is_first, outer_wg_size=out_wg
                )
                check_args = ("pair_mat_id", "pair_sbox") if _is_first else ("pair_mat_id",)
                compiled = _get_dmk_compiled(
                    cache_owner,
                    ctx,
                    ("box_dmk_csr_sog_axis", bool(_is_first), kind, (in_wg, out_wg)),
                    sched,
                    check_once=check_args,
                )
                kwargs: dict[str, Any] = {
                    "mats_1d": _mats,
                    "pair_mat_id": pmids_ax[_ax],
                    "x_out": _dst.reshape(_mc, n_pairs, _n_outer, q, _n_inner),
                }
                if _is_first:
                    kwargs["x_in"] = _cur.reshape(n_leaves, _n_outer, q, _n_inner)
                    kwargs["pair_sbox"] = sbox_arr
                else:
                    kwargs["x_in"] = _cur.reshape(_mc, n_pairs, _n_outer, q, _n_inner)
                return _launch_compiled(compiled, queue=queue, wait_for=_evts, **kwargs)

            last_evt = _run_with_gpu_fallback_2d(
                queue, transform_kind, wg_size, n_inner, n_pairs, _launch_ax
            )
            cur = dst
            events = [last_evt]

        use_accum = bool(accumulate) or (m_start > 0)

        def _launch_red(
            kind: str,
            in_wg: int,
            out_wg: int,
            *,
            _cur=cur,
            _mc=mc,
            _lw=lw_sub,
            _use_accum=use_accum,
            _evts=events,
        ) -> cl.Event:
            sched = box_dmk_csr_sog_reduce_schedule(kind, in_wg, out_wg)
            compiled = _get_dmk_compiled(
                cache_owner,
                ctx,
                ("box_dmk_csr_sog_reduce", kind, (in_wg, out_wg)),
                sched,
                check_once=("pair_ids", "pair_lev"),
            )
            return _launch_compiled(
                compiled,
                queue=queue,
                wait_for=_evts,
                n_m=_mc,
                pair_vals=_cur.reshape(_mc, n_pairs, n_q),
                lev_weights=_lw,
                pair_ids=Rows(pids_arr, offsets=starts_arr),
                pair_lev=Rows(plev_arr, offsets=starts_arr),
                x_out=out_arr.reshape(n_leaves, n_q),
                accumulate=bool(_use_accum),
            )

        last_evt = _run_with_gpu_fallback_2d(
            queue, transform_kind, wg_size, n_q, n_leaves, _launch_red
        )
        events = [last_evt]

    assert last_evt is not None
    attach_event(out_arr, last_evt)
    return out_arr, last_evt


def box_dmk_apply_laplacian_tail(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    d2_dev: cla.Array | np.ndarray,
    inv_h2_dev: cla.Array | np.ndarray,
    tail_gammas_dev: Sequence[cla.Array | np.ndarray],
    u_leaf_dev: cla.Array,
    *,
    transform: str = "auto",
    cache_owner: Any | None = None,
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Accumulate heat-semigroup tail ``sum_{n=0}^{N} gamma_n * (Delta^n f)`` on device.

    :arg queue: OpenCL command queue.
    :arg f_leaf_dev: leaf density tensor of shape ``(n_leaves, *q_shape)`` in 2D or 3D.
    :arg d2_dev: 1D unit-box second-derivative matrix of shape ``(q, q)`` on ``[-0.5, 0.5]``.
    :arg inv_h2_dev: per-leaf inverse squared box extent ``1 / b_s^2`` of shape ``(n_leaves,)``.
    :arg tail_gammas_dev: sequence ``[gamma_0, gamma_1, ..., gamma_N]`` of per-leaf
        device arrays each of shape ``(n_leaves,)``.
    :arg u_leaf_dev: C-contiguous output leaf tensor of shape ``(n_leaves, *q_shape)``
        updated in place.
    :arg transform: schedule selection (``'auto'``, ``'cpu'``, or ``'gpu'``).
    :arg cache_owner: optional compiled-handle cache owner.
    :arg wait_for: optional OpenCL events to wait for.
    :arg allocator: optional PyOpenCL buffer allocator.
    :returns: ``(u_leaf_dev, event)``.
    """
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    d2_arr = ensure_contiguous_device(queue, d2_dev, wait_for=wait_for)
    ih2_arr = ensure_contiguous_device(queue, inv_h2_dev, wait_for=wait_for)
    gammas = [ensure_contiguous_device(queue, g, wait_for=wait_for) for g in tail_gammas_dev]

    if f_arr.ndim not in (3, 4):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, "
            f"got {f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(
            f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}"
        )
    q = q_shape[0]
    n_q = q**dim
    val_dtype = np.dtype(f_arr.dtype)

    if d2_arr.shape != (q, q) or ih2_arr.shape != (n_leaves,):
        raise ValueError("d2_dev or inv_h2_dev shape mismatch")
    if not isinstance(u_leaf_dev, cla.Array) or not u_leaf_dev.flags.c_contiguous:
        raise ValueError("u_leaf_dev must be a C-contiguous pyopencl.array.Array")
    if u_leaf_dev.shape != f_arr.shape or np.dtype(u_leaf_dev.dtype) != val_dtype:
        raise ValueError("u_leaf_dev shape/dtype must match f_leaf_dev")

    events = collect_events(wait_for, f_arr, d2_arr, ih2_arr, u_leaf_dev, *gammas)
    if n_leaves == 0 or len(gammas) == 0:
        evt = cl.enqueue_marker(queue, wait_for=events or None)
        attach_event(u_leaf_dev, evt)
        return u_leaf_dev, evt

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    ctx = queue.context

    # When only gamma_0 is provided, avoid evaluating the Laplacian altogether
    # (prevents unnecessary overflow / 0 * inf -> NaN).
    if len(gammas) == 1:

        def _launch_scale(kind: str, in_wg: int, out_wg: int) -> cl.Event:
            sched = box_dmk_scaled_add_schedule(kind, in_wg, out_wg)
            compiled = _get_dmk_compiled(
                cache_owner,
                ctx,
                ("box_dmk_scaled_add", kind, (in_wg, out_wg)),
                sched,
            )
            return _launch_compiled(
                compiled,
                queue=queue,
                wait_for=events,
                x_in=f_arr.reshape(n_leaves, n_q),
                gamma0=gammas[0],
                u_out=u_leaf_dev.reshape(n_leaves, n_q),
            )

        evt = _run_with_gpu_fallback_2d(
            queue, transform_kind, wg_size, n_q, n_leaves, _launch_scale
        )
        attach_event(u_leaf_dev, evt)
        return u_leaf_dev, evt

    buf_a = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)
    buf_b = (
        cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)
        if len(gammas) > 2
        else None
    )
    cur = f_arr
    last_evt: cl.Event | None = None

    for step in range(1, len(gammas)):
        add_self = step == 1
        dst = buf_a if (step % 2 == 1) else buf_b
        assert dst is not None

        def _launch_lap(
            kind: str,
            in_wg: int,
            out_wg: int,
            *,
            _cur=cur,
            _dst=dst,
            _step=step,
            _add_self=add_self,
            _evts=events,
        ) -> cl.Event:
            sched = box_dmk_laplacian_schedule(
                dim, kind, in_wg, add_self=_add_self, outer_wg_size=out_wg
            )
            compiled = _get_dmk_compiled(
                cache_owner,
                ctx,
                ("box_dmk_laplacian", dim, bool(_add_self), kind, (in_wg, out_wg)),
                sched,
            )
            kwargs: dict[str, Any] = {
                "x_in": _cur,
                "d2": d2_arr,
                "inv_h2": ih2_arr,
                "gamma_lap": gammas[_step],
                "lap_out": _dst,
                "u_out": u_leaf_dev,
            }
            if _add_self:
                kwargs["gamma_self"] = gammas[0]
            return _launch_compiled(compiled, queue=queue, wait_for=_evts, **kwargs)

        last_evt = _run_with_gpu_fallback_2d(
            queue, transform_kind, wg_size, q, n_leaves, _launch_lap
        )
        cur = dst
        events = [last_evt]

    assert last_evt is not None
    attach_event(u_leaf_dev, last_evt)
    return u_leaf_dev, last_evt


# }}}


__all__ = [
    "DMKExecutorCache",
    "box_dmk_apply_laplacian_tail",
    "box_dmk_csr_sog",
    "box_dmk_csr_sog_axis_first_kernel",
    "box_dmk_csr_sog_axis_mid_kernel",
    "box_dmk_csr_sog_axis_schedule",
    "box_dmk_csr_sog_reduce_kernel",
    "box_dmk_csr_sog_reduce_schedule",
    "box_dmk_directional_sog",
    "box_dmk_laplacian_2d_self_kernel",
    "box_dmk_laplacian_2d_step_kernel",
    "box_dmk_laplacian_3d_self_kernel",
    "box_dmk_laplacian_3d_step_kernel",
    "box_dmk_laplacian_schedule",
    "box_dmk_scaled_add_kernel",
    "box_dmk_scaled_add_schedule",
    "box_dmk_sog_reduce_kernel",
    "box_dmk_sog_reduce_schedule",
    "box_dmk_sog_self",
    "box_dmk_sog_self_reduce_kernel",
    "box_dmk_sog_self_reduce_schedule",
    "box_dmk_sog_self_sweep_first_kernel",
    "box_dmk_sog_self_sweep_mid_kernel",
    "box_dmk_sog_self_sweep_schedule",
    "box_dmk_sog_sweep_first_kernel",
    "box_dmk_sog_sweep_mid_kernel",
    "box_dmk_sog_sweep_schedule",
    "contract_axis",
    "gather_boxes",
    "gather_leaf_particles",
    "pw_axis_shift_kernel",
    "pw_axis_shift_schedule",
    "pw_axis_shift_slice_kernel",
    "pw_axis_shift_slice_schedule",
    "pw_axis_shift_symbol_kernel",
    "pw_axis_shift_symbol_schedule",
    "pw_colleague_translate",
    "pw_colleague_translate_2d_kernel",
    "pw_colleague_translate_3d_kernel",
    "pw_colleague_translate_schedule",
    "pw_directional_colleague_translate",
    "resolve_transform_kind",
    "scatter_add_leaf_particles",
    "scatter_boxes",
    "split_neighbor_sentinels",
    "split_optional_index_kernel",
    "split_optional_index_schedule",
    "tensor_contract_nd",
]
