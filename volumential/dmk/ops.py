# SPDX-License-Identifier: MIT
"""Device-resident ``loopty 0.11`` kernels and OpenCL wrappers for multilevel DMK.

Implements all DMK-specific OpenCL execution primitives as top-level
polymorphic ``loopty.kernel`` definitions with checked CPU and GPU schedules
launched directly via ``Schedule.launch(..., auto_events=True)``:

- :func:`pw_colleague_translate`: general count-free ``Ragged`` CSR colleague
  plane-wave translation supporting scalar (``1x1``) and matrix/dyadic
  (``n_out x n_in``) Fourier symbols in 2D and 3D.
- :func:`pw_directional_colleague_translate`: factored 1D directional
  plane-wave colleague translation on complete Cartesian non-leaf lattices
  with Hermitian half-space symmetry and pre-split neighbor sentinel masks.
- :func:`box_dmk_directional_sog`, :func:`box_dmk_sog_self`, and
  :func:`box_dmk_csr_sog`: uniform, fused self-only, and 2:1 adaptive Box-DMK
  Sum-of-Gaussians (SOG) local sweeps with branch-free vectorized CPU schedules
  and coalesced/``__local`` GPU schedules.
- :func:`box_dmk_apply_laplacian_tail`: fused leaf-box Laplacian asymptotic
  tail correction.

Generic tensor and leaf-particle primitives (``contract_axis``,
``tensor_contract_nd``, ``gather_boxes``, ``scatter_boxes``,
``gather_leaf_particles``, ``scatter_add_leaf_particles``) are
re-exported from ``volumential._runtime.tensor_ops``.
"""

from __future__ import annotations

import math
import weakref
from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TYPE_CHECKING, Any

import numpy as np
from loopty import (
    Arr,
    Const,
    DType,
    Fin,
    Int,
    Nat,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    reduce_sum,
    scratch,
)
from loopty.backends.known_faults import FaultyCompilerError
from loopty.math import where

from volumential._runtime.device import (
    arrays_overlap,
    attach_event,
    choose_gpu_2d_wg,
    collect_events,
    ensure_contiguous_device,
    resolve_transform_kind,
)
from volumential._runtime.schedule import parallel_1d, parallel_2d
from volumential.dmk.fast_ops import transpose_3d_batch
from volumential._runtime.tensor_ops import (
    _device_3d_box_wg_limits,
    _launch_with_wg_fallback,
    _local_mem_budget_bytes,
    contract_axis,
    gather_boxes,
    gather_leaf_particles,
    permute_leaf_local_schedule,
    scatter_add_leaf_particles,
    scatter_boxes,
    tensor_contract_nd,
)


if TYPE_CHECKING:
    import pyopencl as cl
    import pyopencl.array as cla


def _require_pyopencl() -> tuple[Any, Any]:
    """Lazily import ``pyopencl`` and ``pyopencl.array`` for OpenCL DMK ops."""
    try:
        import pyopencl as cl_mod
        import pyopencl.array as cla_mod
    except ImportError as exc:
        raise ImportError(
            "Install volumential[gpu] for OpenCL support "
            "(optional dependency 'pyopencl' is not installed)."
        ) from exc
    return cl_mod, cla_mod


T_val = DType("T_val", default=Real, kind="inexact")
T_src = DType("T_src", default=Real, kind="inexact")
T_sym = DType("T_sym", default=Real, kind="inexact")
T_shift = DType("T_shift", default=Real, kind="inexact")
T_out = DType("T_out", default=Real, kind="inexact")
T_idx = DType("T_idx", default=Int, kind="integer")

# Typed symbolic dimensions and ragged families.
n_boxes, n_in_boxes, n_out_boxes = dims("n_boxes n_in_boxes n_out_boxes")
n_src, n_tgt, n_in, n_out = dims("n_src n_tgt n_in n_out")
nk0, nk1, nk2, n_sc0, n_sc1, n_sc2 = dims("nk0 nk1 nk2 n_sc0 n_sc1 n_sc2")
n_ch_outer, n_ax, n_inner, n_outer = dims("n_ch_outer n_ax n_inner n_outer")
n_m, q_ord, n_q, n_cases, n_pairs, n_levs = dims(
    "n_m q_ord n_q n_cases n_pairs n_levs"
)
n_rhs, n_ch, n_pts = dims("n_rhs n_ch n_pts")
pairs = Ragged("pairs")

#: Maximum per-box L1/L2 private scratchpad budget (bytes) for fused CPU SOG self.
_CPU_FUSED_SOG_SELF_CAP = 64 * 1024

_SOG_TRANSPOSE_PERM_CACHE: dict[int, dict[int, cla.Array]] = {}


def _get_sog_transpose_perm_dev(queue: cl.CommandQueue, q: int) -> cla.Array:
    """Return cached device int32 transpose permutation for ``(q, q)`` matrices."""
    _, cla = _require_pyopencl()
    ctx = queue.context
    cid = id(ctx)
    ctx_cache = _SOG_TRANSPOSE_PERM_CACHE.get(cid)
    if ctx_cache is None:
        ctx_cache = {}
        _SOG_TRANSPOSE_PERM_CACHE[cid] = ctx_cache
        weakref.finalize(ctx, _SOG_TRANSPOSE_PERM_CACHE.pop, cid, None)
    perm_dev = ctx_cache.get(q)
    if perm_dev is None:
        perm_h = np.ascontiguousarray(
            np.arange(q * q, dtype=np.int32).reshape(q, q).T.ravel()
        )
        perm_dev = cla.to_device(queue, perm_h)
        ctx_cache[q] = perm_dev
    return perm_dev


def split_neighbor_sentinels(nbr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split a host sentinel-``-1`` neighbor array into ``(safe_idx, has_nbr)`` ``int32`` arrays."""
    raw = np.asarray(nbr, dtype=np.int32)
    return (
        np.ascontiguousarray(np.where(raw >= 0, raw, 0), dtype=np.int32),
        np.ascontiguousarray(raw >= 0, dtype=np.int32),
    )


# {{{ Top-level loopty @kernel definitions


@kernel
def split_optional_index_kernel(
    raw_idx: Arr[Fin[n_boxes], T_idx],
    safe_idx: Arr[Fin[n_boxes], np.int32],
    has_nbr: Arr[Fin[n_boxes], np.int32],
):
    """Split sentinel ``-1`` neighbor indices into clamped ``int32`` indices and a 0/1 mask."""
    for b in raw_idx.dom:
        safe_idx[b] = where(raw_idx[b] >= 0, raw_idx[b], np.int32(0))
        has_nbr[b] = where(raw_idx[b] >= 0, np.int32(1), np.int32(0))


@kernel
def scale_sog_mats_kernel(
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    c_weights: Arr[Fin[n_m], T_val],
    out: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
):
    """Scale per-mode 1D SOG matrices ``out[m, i, j] = c_weights[m] * a0[m, i, j]``."""
    for m in out.dom:
        for i in out.dom[m]:
            for j in out.dom[m, i]:
                out[m, i, j] = c_weights[m] * a0[m, i, j]


@kernel
def pw_colleague_translate_2d_kernel(
    src_pw: Arr[Fin[n_src], Fin[n_in], Fin[nk0], Fin[nk1], T_src],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], T_sym],
    shift0: Arr[Fin[n_sc0], Fin[nk0], T_shift],
    shift1: Arr[Fin[n_sc1], Fin[nk1], T_shift],
    pair_sbox: Arr[Fin[n_tgt], pairs, Fin[n_src]],
    pair_sid0: Arr[Fin[n_tgt], pairs, Fin[n_sc0]],
    pair_sid1: Arr[Fin[n_tgt], pairs, Fin[n_sc1]],
    out_pw: Arr[Fin[n_tgt], Fin[n_out], Fin[nk0], Fin[nk1], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """2D count-free CSR colleague plane-wave translation (scalar & matrix/dyadic)."""
    for bt in out_pw.dom:
        for co in out_pw.dom[bt]:
            for k0 in out_pw.dom[bt, co]:
                for k1 in out_pw.dom[bt, co, k0]:
                    val = reduce_sum(
                        symbol[co, ci, k0, k1]
                        * reduce_sum(
                            shift0[pair_sid0[bt, p], k0]
                            * shift1[pair_sid1[bt, p], k1]
                            * src_pw[pair_sbox[bt, p], ci, k0, k1]
                            for p in pair_sbox.dom[bt]
                        )
                        for ci in symbol.dom[co]
                    )
                    if accumulate:
                        out_pw[bt, co, k0, k1] += val
                    else:
                        out_pw[bt, co, k0, k1] = val


@kernel
def pw_colleague_translate_3d_kernel(
    src_pw: Arr[Fin[n_src], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], T_src],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], T_sym],
    shift0: Arr[Fin[n_sc0], Fin[nk0], T_shift],
    shift1: Arr[Fin[n_sc1], Fin[nk1], T_shift],
    shift2: Arr[Fin[n_sc2], Fin[nk2], T_shift],
    pair_sbox: Arr[Fin[n_tgt], pairs, Fin[n_src]],
    pair_sid0: Arr[Fin[n_tgt], pairs, Fin[n_sc0]],
    pair_sid1: Arr[Fin[n_tgt], pairs, Fin[n_sc1]],
    pair_sid2: Arr[Fin[n_tgt], pairs, Fin[n_sc2]],
    out_pw: Arr[Fin[n_tgt], Fin[n_out], Fin[nk0], Fin[nk1], Fin[nk2], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """3D count-free CSR colleague plane-wave translation (scalar & matrix/dyadic)."""
    for bt in out_pw.dom:
        for co in out_pw.dom[bt]:
            for k0 in out_pw.dom[bt, co]:
                for k1 in out_pw.dom[bt, co, k0]:
                    for k2 in out_pw.dom[bt, co, k0, k1]:
                        val = reduce_sum(
                            symbol[co, ci, k0, k1, k2]
                            * reduce_sum(
                                shift0[pair_sid0[bt, p], k0]
                                * shift1[pair_sid1[bt, p], k1]
                                * shift2[pair_sid2[bt, p], k2]
                                * src_pw[pair_sbox[bt, p], ci, k0, k1, k2]
                                for p in pair_sbox.dom[bt]
                            )
                            for ci in symbol.dom[co]
                        )
                        if accumulate:
                            out_pw[bt, co, k0, k1, k2] += val
                        else:
                            out_pw[bt, co, k0, k1, k2] = val


@kernel
def pw_axis_shift_kernel(
    pw_in: Arr[Fin[n_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_src],
    pw_out: Arr[Fin[n_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_out],
    shift_minus: Arr[Fin[n_ax], T_shift],
    shift_plus: Arr[Fin[n_ax], T_shift],
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_minus: Arr[Fin[n_boxes], np.int32],
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_plus: Arr[Fin[n_boxes], np.int32],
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
                            np.float32(0.0),
                        )
                        + where(
                            has_plus[b] != 0,
                            shift_plus[k_ax] * pw_in[nbr_plus[b], bo, k_ax, r],
                            np.float32(0.0),
                        )
                    )


@kernel
def pw_axis_shift_slice_kernel(
    pw_in: Arr[Fin[n_in_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_src],
    pw_out: Arr[Fin[n_out_boxes], Fin[n_ch_outer], Fin[n_ax], Fin[n_inner], T_out],
    shift_minus: Arr[Fin[n_ax], T_shift],
    shift_plus: Arr[Fin[n_ax], T_shift],
    nbr_self: Arr[Fin[n_out_boxes], Fin[n_in_boxes]],
    nbr_minus: Arr[Fin[n_out_boxes], Fin[n_in_boxes]],
    has_minus: Arr[Fin[n_out_boxes], np.int32],
    nbr_plus: Arr[Fin[n_out_boxes], Fin[n_in_boxes]],
    has_plus: Arr[Fin[n_out_boxes], np.int32],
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
                            np.float32(0.0),
                        )
                        + where(
                            has_plus[b] != 0,
                            shift_plus[k_ax] * pw_in[nbr_plus[b], bo, k_ax, r],
                            np.float32(0.0),
                        )
                    )


@kernel
def pw_axis_shift_symbol_kernel(
    pw_in: Arr[Fin[n_boxes], Fin[n_in], Fin[n_outer], Fin[n_ax], T_src],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[n_outer], Fin[n_ax], T_sym],
    pw_out: Arr[Fin[n_boxes], Fin[n_out], Fin[n_outer], Fin[n_ax], T_out],
    shift_minus: Arr[Fin[n_ax], T_shift],
    shift_plus: Arr[Fin[n_ax], T_shift],
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_minus: Arr[Fin[n_boxes], np.int32],
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_plus: Arr[Fin[n_boxes], np.int32],
    *,
    accumulate: Const[bool] = False,
):
    """Fuse final-axis 3-point directional shift with scalar or matrix Fourier symbol."""
    for b in pw_out.dom:
        for co in pw_out.dom[b]:
            for o in pw_out.dom[b, co]:
                for k_ax in pw_out.dom[b, co, o]:
                    val = reduce_sum(
                        symbol[co, ci, o, k_ax]
                        * (
                            pw_in[b, ci, o, k_ax]
                            + where(
                                has_minus[b] != 0,
                                shift_minus[k_ax] * pw_in[nbr_minus[b], ci, o, k_ax],
                                np.float32(0.0),
                            )
                            + where(
                                has_plus[b] != 0,
                                shift_plus[k_ax] * pw_in[nbr_plus[b], ci, o, k_ax],
                                np.float32(0.0),
                            )
                        )
                        for ci in symbol.dom[co]
                    )
                    if accumulate:
                        pw_out[b, co, o, k_ax] += val
                    else:
                        pw_out[b, co, o, k_ax] = val


@kernel
def box_dmk_sog_sweep_first_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    am: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    ap: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_minus: Arr[Fin[n_boxes], np.int32],
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_plus: Arr[Fin[n_boxes], np.int32],
    x_out: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
):
    """First-axis branch-free batched 3-neighbor Box-DMK SOG sweep."""
    for m in x_out.dom:
        for bt in x_out.dom[m]:
            for o in x_out.dom[m, bt]:
                for i in x_out.dom[m, bt, o]:
                    for r in x_out.dom[m, bt, o, i]:
                        x_out[m, bt, o, i, r] = reduce_sum(
                            a0[m, i, p] * x_in[bt, o, p, r]
                            + where(
                                has_minus[bt] != 0,
                                am[m, i, p] * x_in[nbr_minus[bt], o, p, r],
                                np.float32(0.0),
                            )
                            + where(
                                has_plus[bt] != 0,
                                ap[m, i, p] * x_in[nbr_plus[bt], o, p, r],
                                np.float32(0.0),
                            )
                            for p in a0.dom[m, i]
                        )


@kernel
def box_dmk_sog_sweep_mid_kernel(
    x_in: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    am: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    ap: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_minus: Arr[Fin[n_boxes], np.int32],
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_plus: Arr[Fin[n_boxes], np.int32],
    x_out: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
):
    """Intermediate-axis branch-free batched 3-neighbor Box-DMK SOG sweep."""
    for m in x_out.dom:
        for bt in x_out.dom[m]:
            for o in x_out.dom[m, bt]:
                for i in x_out.dom[m, bt, o]:
                    for r in x_out.dom[m, bt, o, i]:
                        x_out[m, bt, o, i, r] = reduce_sum(
                            a0[m, i, p] * x_in[m, bt, o, p, r]
                            + where(
                                has_minus[bt] != 0,
                                am[m, i, p] * x_in[m, nbr_minus[bt], o, p, r],
                                np.float32(0.0),
                            )
                            + where(
                                has_plus[bt] != 0,
                                ap[m, i, p] * x_in[m, nbr_plus[bt], o, p, r],
                                np.float32(0.0),
                            )
                            for p in a0.dom[m, i]
                        )


@kernel
def box_dmk_sog_reduce_kernel(
    x_in: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], T_val],
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    am: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    ap: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    c_weights: Arr[Fin[n_m], T_val],
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_minus: Arr[Fin[n_boxes], np.int32],
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_plus: Arr[Fin[n_boxes], np.int32],
    x_out: Arr[Fin[n_boxes], Fin[n_outer], Fin[q_ord], T_val],
    *,
    accumulate: Const[bool] = False,
):
    """Final-axis 3-neighbor Box-DMK SOG contraction fused with ``m`` reduction.

    ``a0``, ``am``, and ``ap`` are transposed ``(n_m, p, i)`` for coalesced GPU reads.
    """
    for bt in x_out.dom:
        for o in x_out.dom[bt]:
            for i in x_out.dom[bt, o]:
                total = reduce_sum(
                    c_weights[m]
                    * (
                        a0[m, p, i] * x_in[m, bt, o, p]
                        + where(
                            has_minus[bt] != 0,
                            am[m, p, i] * x_in[m, nbr_minus[bt], o, p],
                            np.float32(0.0),
                        )
                        + where(
                            has_plus[bt] != 0,
                            ap[m, p, i] * x_in[m, nbr_plus[bt], o, p],
                            np.float32(0.0),
                        )
                    )
                    for m in c_weights.dom
                    for p in a0.dom[m]
                )
                if accumulate:
                    x_out[bt, o, i] += total
                else:
                    x_out[bt, o, i] = total


@kernel
def box_dmk_sog_self_2d_fused_kernel(
    x_in: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    c_weights: Arr[Fin[n_m], T_val],
    x_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],
    *,
    q_ord: Const[int] = 8,
    accumulate: Const[bool] = False,
):
    """Fused single-kernel 2D self-only Box-DMK SOG across all modes using L1 scratch."""
    for bt in x_out.dom:
        if not accumulate:
            for z0, z1 in x_out.dom[bt]:
                x_out[bt, z0, z1] = 0.0
        for m in c_weights.dom:
            t0 = scratch((q_ord, q_ord), like=x_in)
            for j0, i1 in t0.dom:
                t0[j0, i1] = reduce_sum(
                    x_in[bt, j0, j1] * a0[m, i1, j1] for j1 in a0.dom[m, i1]
                )
            for i0 in x_out.dom[bt]:
                for j0_r in a0.dom[m, i0]:
                    for i1_r in x_out.dom[bt, i0]:
                        x_out[bt, i0, i1_r] += (
                            c_weights[m] * a0[m, i0, j0_r] * t0[j0_r, i1_r]
                        )


@kernel
def box_dmk_sog_self_3d_fused_kernel(
    x_in: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    c_weights: Arr[Fin[n_m], T_val],
    x_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    *,
    q_ord: Const[int] = 8,
    accumulate: Const[bool] = False,
    transposed_a0: Const[bool] = False,
):
    """Fused single-kernel 3D self-only Box-DMK SOG across all modes."""
    if transposed_a0:
        for bt in x_out.dom:
            acc = scratch((q_ord, q_ord, q_ord), like=x_out)
            for i1_z in acc.dom:
                for i2_z in acc.dom[i1_z]:
                    for i0_z in acc.dom[i1_z, i2_z]:
                        acc[i1_z, i2_z, i0_z] = 0.0
            for m in c_weights.dom:
                for j0 in a0.dom[m]:
                    t0 = scratch((q_ord, q_ord + 1), like=x_in)
                    v_buf = scratch((q_ord, q_ord + 1), like=x_in)
                    for j1_a in a0.dom[m]:
                        for i2_a in a0.dom[m, j0]:
                            t0[j1_a, i2_a] = reduce_sum(
                                x_in[bt, j0, j1_a, j2] * a0[m, j2, i2_a]
                                for j2 in a0.dom[m]
                            )
                    for i1_v in a0.dom[m]:
                        for i2_v in a0.dom[m, j0]:
                            v_buf[i1_v, i2_v] = reduce_sum(
                                t0[j1_b, i2_v] * a0[m, j1_b, i1_v] for j1_b in a0.dom[m]
                            )
                    for i1_c in acc.dom:
                        for i2_c in acc.dom[i1_c]:
                            for i0_c in acc.dom[i1_c, i2_c]:
                                acc[i1_c, i2_c, i0_c] += (
                                    c_weights[m] * a0[m, j0, i0_c] * v_buf[i1_c, i2_c]
                                )
            for i1_w in acc.dom:
                for i2_w in acc.dom[i1_w]:
                    for i0_w in acc.dom[i1_w, i2_w]:
                        if accumulate:
                            x_out[bt, i0_w, i1_w, i2_w] += acc[i1_w, i2_w, i0_w]
                        else:
                            x_out[bt, i0_w, i1_w, i2_w] = acc[i1_w, i2_w, i0_w]
    else:
        for bt in x_out.dom:
            if not accumulate:
                for z0, z1, z2 in x_out.dom[bt]:
                    x_out[bt, z0, z1, z2] = 0.0
            for m in c_weights.dom:
                t0 = scratch((q_ord, q_ord, q_ord), like=x_in)
                t1 = scratch((q_ord, q_ord, q_ord), like=x_in)
                for j0, j1, k2 in t0.dom:
                    t0[j0, j1, k2] = reduce_sum(
                        x_in[bt, j0, j1, j2] * a0[m, k2, j2] for j2 in a0.dom[m, k2]
                    )
                for j0_z, i1_z, i2_z in t1.dom:
                    t1[j0_z, i1_z, i2_z] = 0.0
                for j0_m in t1.dom:
                    for i1_m in t1.dom[j0_m]:
                        for j1_r in a0.dom[m, i1_m]:
                            for i2_m in t1.dom[j0_m, i1_m]:
                                t1[j0_m, i1_m, i2_m] += (
                                    a0[m, i1_m, j1_r] * t0[j0_m, j1_r, i2_m]
                                )
                for i0 in x_out.dom[bt]:
                    for j0_r in a0.dom[m, i0]:
                        for i1 in x_out.dom[bt, i0]:
                            for i2 in x_out.dom[bt, i0, i1]:
                                x_out[bt, i0, i1, i2] += (
                                    c_weights[m] * a0[m, i0, j0_r] * t1[j0_r, i1, i2]
                                )


@kernel
def box_dmk_sog_self_sweep_first_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    x_out: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
):
    """First-axis self-only batched Box-DMK SOG sweep (large-q fallback)."""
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
    x_in: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    x_out: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
):
    """Intermediate-axis self-only batched Box-DMK SOG sweep (large-q fallback)."""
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
    x_in: Arr[Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], T_val],
    a0: Arr[Fin[n_m], Fin[q_ord], Fin[q_ord], T_val],
    c_weights: Arr[Fin[n_m], T_val],
    x_out: Arr[Fin[n_boxes], Fin[n_outer], Fin[q_ord], T_val],
    *,
    accumulate: Const[bool] = False,
):
    """Final-axis self-only Box-DMK SOG contraction fused with ``m`` reduction."""
    for bt in x_out.dom:
        for o in x_out.dom[bt]:
            for i in x_out.dom[bt, o]:
                total = reduce_sum(
                    c_weights[m] * a0[m, p, i] * x_in[m, bt, o, p]
                    for m in c_weights.dom
                    for p in a0.dom[m]
                )
                if accumulate:
                    x_out[bt, o, i] += total
                else:
                    x_out[bt, o, i] = total


@kernel
def box_dmk_csr_sog_axis_first_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
    mats_1d: Arr[Fin[n_m], Fin[n_cases], Fin[q_ord], Fin[q_ord], T_val],
    pair_mat_id: Arr[Fin[n_pairs], Fin[n_cases]],
    pair_sbox: Arr[Fin[n_pairs], Fin[n_boxes]],
    x_out: Arr[Fin[n_m], Fin[n_pairs], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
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
    x_in: Arr[Fin[n_m], Fin[n_pairs], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
    mats_1d: Arr[Fin[n_m], Fin[n_cases], Fin[q_ord], Fin[q_ord], T_val],
    pair_mat_id: Arr[Fin[n_pairs], Fin[n_cases]],
    x_out: Arr[Fin[n_m], Fin[n_pairs], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val],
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
    pair_vals: Arr[Fin[n_m], Fin[n_pairs], Fin[n_q], T_val],
    lev_weights: Arr[Fin[n_m], Fin[n_levs], T_val],
    pair_ids: Arr[Fin[n_boxes], pairs, Fin[n_pairs]],
    pair_lev: Arr[Fin[n_boxes], pairs, Fin[n_levs]],
    x_out: Arr[Fin[n_boxes], Fin[n_q], T_val],
    *,
    accumulate: Const[bool] = False,
):
    """Count-free CSR reduction over List 1 pairs and Gaussian modes into target leaves."""
    for bt in x_out.dom:
        for ni in x_out.dom[bt]:
            val = reduce_sum(
                lev_weights[m, pair_lev[bt, p]] * pair_vals[m, pair_ids[bt, p], ni]
                for p in pair_ids.dom[bt]
                for m in lev_weights.dom
            )
            if accumulate:
                x_out[bt, ni] += val
            else:
                x_out[bt, ni] = val


@kernel
def box_dmk_laplacian_2d_self_kernel(
    x_in: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],
    inv_h2: Arr[Fin[n_boxes], T_val],
    gamma_lap: Arr[Fin[n_boxes], T_val],
    gamma_self: Arr[Fin[n_boxes], T_val],
    lap_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],
    u_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],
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
    x_in: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],
    inv_h2: Arr[Fin[n_boxes], T_val],
    gamma_lap: Arr[Fin[n_boxes], T_val],
    lap_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],
    u_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], T_val],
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
    x_in: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],
    inv_h2: Arr[Fin[n_boxes], T_val],
    gamma_lap: Arr[Fin[n_boxes], T_val],
    gamma_self: Arr[Fin[n_boxes], T_val],
    lap_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    u_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
):
    """3D leaf Laplacian step with fused zeroth-order self term."""
    for bt in lap_out.dom:
        for i0 in lap_out.dom[bt]:
            for i1 in lap_out.dom[bt, i0]:
                for i2 in lap_out.dom[bt, i0, i1]:
                    lap = inv_h2[bt] * (
                        reduce_sum(d2[i0, p0] * x_in[bt, p0, i1, i2] for p0 in d2.dom[i0])
                        + reduce_sum(d2[i1, p1] * x_in[bt, i0, p1, i2] for p1 in d2.dom[i1])
                        + reduce_sum(d2[i2, p2] * x_in[bt, i0, i1, p2] for p2 in d2.dom[i2])
                    )
                    lap_out[bt, i0, i1, i2] = lap
                    u_out[bt, i0, i1, i2] += (
                        gamma_self[bt] * x_in[bt, i0, i1, i2] + gamma_lap[bt] * lap
                    )


@kernel
def box_dmk_laplacian_3d_step_kernel(
    x_in: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],
    inv_h2: Arr[Fin[n_boxes], T_val],
    gamma_lap: Arr[Fin[n_boxes], T_val],
    lap_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    u_out: Arr[Fin[n_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
):
    """3D leaf Laplacian step accumulating ``gamma_lap * Delta x``."""
    for bt in lap_out.dom:
        for i0 in lap_out.dom[bt]:
            for i1 in lap_out.dom[bt, i0]:
                for i2 in lap_out.dom[bt, i0, i1]:
                    lap = inv_h2[bt] * (
                        reduce_sum(d2[i0, p0] * x_in[bt, p0, i1, i2] for p0 in d2.dom[i0])
                        + reduce_sum(d2[i1, p1] * x_in[bt, i0, p1, i2] for p1 in d2.dom[i1])
                        + reduce_sum(d2[i2, p2] * x_in[bt, i0, i1, p2] for p2 in d2.dom[i2])
                    )
                    lap_out[bt, i0, i1, i2] = lap
                    u_out[bt, i0, i1, i2] += gamma_lap[bt] * lap


@kernel
def box_dmk_scaled_add_kernel(
    n_q: Nat,
    x_in: Arr[Fin[n_boxes], Fin[n_q], T_val],
    gamma0: Arr[Fin[n_boxes], T_val],
    u_out: Arr[Fin[n_boxes], Fin[n_q], T_val],
):
    """Accumulate leaf-wise scaled density ``u_out[bt, ni] += gamma0[bt] * x_in[bt, ni]``."""
    for bt in u_out.dom:
        for ni in u_out.dom[bt]:
            u_out[bt, ni] += gamma0[bt] * x_in[bt, ni]


@kernel
def dmk_verify_uniform_leaf_axis_kernel(
    n_q: Nat,
    src_ax_2d: Arr[Fin[n_boxes], Fin[n_q], T_src],
    leaf_block: Arr[Fin[n_boxes], Fin[n_boxes]],
    perm0: Arr[Fin[n_q], Fin[n_q]],
    leaf_center_ax: Arr[Fin[n_boxes], np.float64],
    leaf_inv_half_ext: Arr[Fin[n_boxes], np.float64],
    ref_nodes_ax: Arr[Fin[n_q], np.float64],
    bad_counts: Arr[Fin[n_boxes], np.int32],
    tol2: np.float64,
):
    """Count per-leaf coordinate mismatches along one axis against *perm0*."""
    for b in bad_counts.dom:
        blk = leaf_block[b]
        c_ax = leaf_center_ax[b]
        inv_h = leaf_inv_half_ext[b]
        bad_counts[b] = reduce_sum(
            where(
                ((src_ax_2d[blk, perm0[k]] - c_ax) * inv_h - ref_nodes_ax[k])
                * ((src_ax_2d[blk, perm0[k]] - c_ax) * inv_h - ref_nodes_ax[k])
                > tol2,
                np.int32(1),
                np.int32(0),
            )
            for k in perm0.dom
        )


@kernel
def dmk_fill_uniform_leaf_gather_kernel(
    n_q: Nat,
    leaf_starts: Arr[Fin[n_boxes], T_idx],
    perm0: Arr[Fin[n_q], T_idx],
    gather_idx: Arr[Fin[n_boxes], Fin[n_q], T_idx],
):
    """Fill ``gather_idx[b, k] = leaf_starts[b] + perm0[k]`` directly on device."""
    for b in gather_idx.dom:
        beg = leaf_starts[b]
        for k in gather_idx.dom[b]:
            gather_idx[b, k] = beg + perm0[k]


@kernel
def dmk_fill_contiguous_leaf_weights_kernel(
    n_q: Nat,
    dfs_leaf_scales: Arr[Fin[n_boxes], T_val],
    w_raw_order: Arr[Fin[n_q], T_val],
    out_weights_2d: Arr[Fin[n_boxes], Fin[n_q], T_val],
):
    """Fill contiguous DFS-ordered tree quadrature weights on device."""
    for b in out_weights_2d.dom:
        sc = dfs_leaf_scales[b]
        for k in out_weights_2d.dom[b]:
            out_weights_2d[b, k] = sc * w_raw_order[k]


@kernel
def pw_colleague_translate_2d_batch_kernel(
    src_pw: Arr[Fin[n_src], Fin[n_rhs], Fin[n_in], Fin[nk0], Fin[nk1], T_src],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], T_sym],
    shift0: Arr[Fin[n_sc0], Fin[nk0], T_shift],
    shift1: Arr[Fin[n_sc1], Fin[nk1], T_shift],
    pair_sbox: Arr[Fin[n_tgt], pairs, Fin[n_src]],
    pair_sid0: Arr[Fin[n_tgt], pairs, Fin[n_sc0]],
    pair_sid1: Arr[Fin[n_tgt], pairs, Fin[n_sc1]],
    out_pw: Arr[Fin[n_tgt], Fin[n_rhs], Fin[n_out], Fin[nk0], Fin[nk1], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Batched multi-RHS 2D CSR colleague plane-wave translation sharing symbol and shifts."""
    for bt in out_pw.dom:
        for r in out_pw.dom[bt]:
            for co in out_pw.dom[bt, r]:
                for k0 in out_pw.dom[bt, r, co]:
                    for k1 in out_pw.dom[bt, r, co, k0]:
                        val = reduce_sum(
                            symbol[co, ci, k0, k1]
                            * reduce_sum(
                                shift0[pair_sid0[bt, p], k0]
                                * shift1[pair_sid1[bt, p], k1]
                                * src_pw[pair_sbox[bt, p], r, ci, k0, k1]
                                for p in pair_sbox.dom[bt]
                            )
                            for ci in symbol.dom[co]
                        )
                        if accumulate:
                            out_pw[bt, r, co, k0, k1] += val
                        else:
                            out_pw[bt, r, co, k0, k1] = val


@kernel
def pw_colleague_translate_3d_batch_kernel(
    src_pw: Arr[Fin[n_src], Fin[n_rhs], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], T_src],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[nk0], Fin[nk1], Fin[nk2], T_sym],
    shift0: Arr[Fin[n_sc0], Fin[nk0], T_shift],
    shift1: Arr[Fin[n_sc1], Fin[nk1], T_shift],
    shift2: Arr[Fin[n_sc2], Fin[nk2], T_shift],
    pair_sbox: Arr[Fin[n_tgt], pairs, Fin[n_src]],
    pair_sid0: Arr[Fin[n_tgt], pairs, Fin[n_sc0]],
    pair_sid1: Arr[Fin[n_tgt], pairs, Fin[n_sc1]],
    pair_sid2: Arr[Fin[n_tgt], pairs, Fin[n_sc2]],
    out_pw: Arr[Fin[n_tgt], Fin[n_rhs], Fin[n_out], Fin[nk0], Fin[nk1], Fin[nk2], T_out],
    *,
    accumulate: Const[bool] = False,
):
    """Batched multi-RHS 3D CSR colleague plane-wave translation sharing symbol and shifts."""
    for bt in out_pw.dom:
        for r in out_pw.dom[bt]:
            for co in out_pw.dom[bt, r]:
                for k0 in out_pw.dom[bt, r, co]:
                    for k1 in out_pw.dom[bt, r, co, k0]:
                        for k2 in out_pw.dom[bt, r, co, k0, k1]:
                            val = reduce_sum(
                                symbol[co, ci, k0, k1, k2]
                                * reduce_sum(
                                    shift0[pair_sid0[bt, p], k0]
                                    * shift1[pair_sid1[bt, p], k1]
                                    * shift2[pair_sid2[bt, p], k2]
                                    * src_pw[pair_sbox[bt, p], r, ci, k0, k1, k2]
                                    for p in pair_sbox.dom[bt]
                                )
                                for ci in symbol.dom[co]
                            )
                            if accumulate:
                                out_pw[bt, r, co, k0, k1, k2] += val
                            else:
                                out_pw[bt, r, co, k0, k1, k2] = val


@kernel
def pw_axis_shift_symbol_batch_kernel(
    pw_in: Arr[Fin[n_boxes], Fin[n_rhs], Fin[n_in], Fin[n_outer], Fin[n_ax], T_src],
    symbol: Arr[Fin[n_out], Fin[n_in], Fin[n_outer], Fin[n_ax], T_sym],
    pw_out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[n_out], Fin[n_outer], Fin[n_ax], T_out],
    shift_minus: Arr[Fin[n_ax], T_shift],
    shift_plus: Arr[Fin[n_ax], T_shift],
    nbr_minus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_minus: Arr[Fin[n_boxes], np.int32],
    nbr_plus: Arr[Fin[n_boxes], Fin[n_boxes]],
    has_plus: Arr[Fin[n_boxes], np.int32],
    *,
    accumulate: Const[bool] = False,
):
    """Batched multi-RHS final-axis directional shift fused with shared Fourier symbol."""
    for b in pw_out.dom:
        for r in pw_out.dom[b]:
            for co in pw_out.dom[b, r]:
                for o in pw_out.dom[b, r, co]:
                    for k_ax in pw_out.dom[b, r, co, o]:
                        val = reduce_sum(
                            symbol[co, ci, o, k_ax]
                            * (
                                pw_in[b, r, ci, o, k_ax]
                                + where(
                                    has_minus[b] != 0,
                                    shift_minus[k_ax]
                                    * pw_in[nbr_minus[b], r, ci, o, k_ax],
                                    np.float32(0.0),
                                )
                                + where(
                                    has_plus[b] != 0,
                                    shift_plus[k_ax]
                                    * pw_in[nbr_plus[b], r, ci, o, k_ax],
                                    np.float32(0.0),
                                )
                            )
                            for ci in symbol.dom[co]
                        )
                        if accumulate:
                            pw_out[b, r, co, o, k_ax] += val
                        else:
                            pw_out[b, r, co, o, k_ax] = val


@kernel
def box_dmk_laplacian_2d_batch_self_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], T_val],
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],
    inv_h2: Arr[Fin[n_boxes], T_val],
    gamma_lap: Arr[Fin[n_boxes], T_val],
    gamma_self: Arr[Fin[n_boxes], T_val],
    lap_out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], T_val],
    u_out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], T_val],
):
    """Batched multi-RHS 2D leaf Laplacian step with fused zeroth-order self term."""
    for bt in lap_out.dom:
        for r in lap_out.dom[bt]:
            for i0 in lap_out.dom[bt, r]:
                for i1 in lap_out.dom[bt, r, i0]:
                    lap = inv_h2[bt] * (
                        reduce_sum(
                            d2[i0, p0] * x_in[bt, r, p0, i1] for p0 in d2.dom[i0]
                        )
                        + reduce_sum(
                            d2[i1, p1] * x_in[bt, r, i0, p1] for p1 in d2.dom[i1]
                        )
                    )
                    lap_out[bt, r, i0, i1] = lap
                    u_out[bt, r, i0, i1] += (
                        gamma_self[bt] * x_in[bt, r, i0, i1]
                        + gamma_lap[bt] * lap
                    )


@kernel
def box_dmk_laplacian_2d_batch_step_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], T_val],
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],
    inv_h2: Arr[Fin[n_boxes], T_val],
    gamma_lap: Arr[Fin[n_boxes], T_val],
    lap_out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], T_val],
    u_out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], T_val],
):
    """Batched multi-RHS 2D leaf Laplacian step accumulating ``gamma_lap * Delta x``."""
    for bt in lap_out.dom:
        for r in lap_out.dom[bt]:
            for i0 in lap_out.dom[bt, r]:
                for i1 in lap_out.dom[bt, r, i0]:
                    lap = inv_h2[bt] * (
                        reduce_sum(
                            d2[i0, p0] * x_in[bt, r, p0, i1] for p0 in d2.dom[i0]
                        )
                        + reduce_sum(
                            d2[i1, p1] * x_in[bt, r, i0, p1] for p1 in d2.dom[i1]
                        )
                    )
                    lap_out[bt, r, i0, i1] = lap
                    u_out[bt, r, i0, i1] += gamma_lap[bt] * lap


@kernel
def box_dmk_laplacian_3d_batch_self_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],
    inv_h2: Arr[Fin[n_boxes], T_val],
    gamma_lap: Arr[Fin[n_boxes], T_val],
    gamma_self: Arr[Fin[n_boxes], T_val],
    lap_out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    u_out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
):
    """Batched multi-RHS 3D leaf Laplacian step with fused zeroth-order self term."""
    for bt in lap_out.dom:
        for r in lap_out.dom[bt]:
            for i0 in lap_out.dom[bt, r]:
                for i1 in lap_out.dom[bt, r, i0]:
                    for i2 in lap_out.dom[bt, r, i0, i1]:
                        lap = inv_h2[bt] * (
                            reduce_sum(
                                d2[i0, p0] * x_in[bt, r, p0, i1, i2]
                                for p0 in d2.dom[i0]
                            )
                            + reduce_sum(
                                d2[i1, p1] * x_in[bt, r, i0, p1, i2]
                                for p1 in d2.dom[i1]
                            )
                            + reduce_sum(
                                d2[i2, p2] * x_in[bt, r, i0, i1, p2]
                                for p2 in d2.dom[i2]
                            )
                        )
                        lap_out[bt, r, i0, i1, i2] = lap
                        u_out[bt, r, i0, i1, i2] += (
                            gamma_self[bt] * x_in[bt, r, i0, i1, i2]
                            + gamma_lap[bt] * lap
                        )


@kernel
def box_dmk_laplacian_3d_batch_step_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    d2: Arr[Fin[q_ord], Fin[q_ord], T_val],
    inv_h2: Arr[Fin[n_boxes], T_val],
    gamma_lap: Arr[Fin[n_boxes], T_val],
    lap_out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
    u_out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
):
    """Batched multi-RHS 3D leaf Laplacian step accumulating ``gamma_lap * Delta x``."""
    for bt in lap_out.dom:
        for r in lap_out.dom[bt]:
            for i0 in lap_out.dom[bt, r]:
                for i1 in lap_out.dom[bt, r, i0]:
                    for i2 in lap_out.dom[bt, r, i0, i1]:
                        lap = inv_h2[bt] * (
                            reduce_sum(
                                d2[i0, p0] * x_in[bt, r, p0, i1, i2]
                                for p0 in d2.dom[i0]
                            )
                            + reduce_sum(
                                d2[i1, p1] * x_in[bt, r, i0, p1, i2]
                                for p1 in d2.dom[i1]
                            )
                            + reduce_sum(
                                d2[i2, p2] * x_in[bt, r, i0, i1, p2]
                                for p2 in d2.dom[i2]
                            )
                        )
                        lap_out[bt, r, i0, i1, i2] = lap
                        u_out[bt, r, i0, i1, i2] += gamma_lap[bt] * lap


@kernel
def box_dmk_scaled_add_batch_kernel(
    x_in: Arr[Fin[n_boxes], Fin[n_rhs], Fin[n_q], T_val],
    gamma0: Arr[Fin[n_boxes], T_val],
    u_out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[n_q], T_val],
):
    """Batched leaf-wise scaled density ``u_out[bt, r, ni] += gamma0[bt] * x_in[bt, r, ni]``."""
    for bt in u_out.dom:
        for r in u_out.dom[bt]:
            for ni in u_out.dom[bt, r]:
                u_out[bt, r, ni] += gamma0[bt] * x_in[bt, r, ni]


@kernel
def dmk_permute_channels_kernel(
    src: Arr[Fin[n_ch], Fin[n_pts], T_val],
    perm: Arr[Fin[n_pts], Fin[n_pts]],
    out: Arr[Fin[n_ch], Fin[n_pts], T_val],
):
    """Permute ``(n_ch, n_pts)`` along axis 1: ``out[c, i] = src[c, perm[i]]``."""
    for c in out.dom:
        for i in out.dom[c]:
            out[c, i] = src[c, perm[i]]


# }}}


# {{{ Checked OpenCL schedules


def _validate_transform(
    transform_kind: str, wg_size: int, outer_wg_size: int = 1
) -> tuple[int, int]:
    """Validate *transform_kind* and work-group sizes."""
    if transform_kind not in ("cpu", "gpu"):
        raise ValueError(
            f"unknown transform_kind={transform_kind!r}; expected 'cpu' or 'gpu'"
        )
    in_wg, out_wg = int(wg_size), int(outer_wg_size)
    if in_wg < 1 or out_wg < 1:
        raise ValueError(
            f"wg_size and outer_wg_size must be >= 1, got {wg_size!r}, {outer_wg_size!r}"
        )
    return in_wg, out_wg


def _gpu_3d_group_schedule(
    k: Any, outer: Any, g1: Any, g0: Any, inner: Any, wg: int, out_wg: int
) -> Schedule:
    """Build a 3-group-axis GPU schedule mapping ``(outer, g1, g0, inner)``."""
    sched = Schedule(k, target="opencl")
    if wg == 1 and out_wg > 1:
        return (
            sched.split(outer, out_wg)
            .on_groups(outer.outer, axis=2)
            .on_items(outer.inner, axis=0)
            .on_groups(g1, axis=1)
            .on_groups(g0, axis=0)
        )
    if out_wg > 1:
        return (
            sched.split(outer, out_wg)
            .on_groups(outer.outer, axis=2)
            .on_items(outer.inner, axis=1)
            .on_groups(g1, axis=1)
            .on_groups(g0, axis=0)
            .split(inner, wg)
            .on_items(inner.inner, axis=0)
        )
    return (
        sched.on_groups(outer, axis=2)
        .on_groups(g1, axis=1)
        .on_groups(g0, axis=0)
        .split(inner, wg)
        .on_items(inner.inner, axis=0)
    )


def _sog_sweep_schedule_impl(
    k: Any, outer_loop: Any, transform_kind: str, wg_size: int, outer_wg_size: int
) -> Schedule:
    """Shared checked schedule builder for Box-DMK directional/self/CSR SOG sweeps."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if transform_kind == "gpu":
        return parallel_2d(
            k, outer_loop, k.r, "gpu", wg, out_wg, extra_group_loop=k.m, allow_auto=False
        )
    return (
        Schedule(k, target="opencl")
        .expand_reduction(k.x_out, over=k.r)
        .on_groups(k.m, axis=1)
        .on_groups(outer_loop, axis=0)
    )


def _pw_axis_shift_schedule_impl(
    k: Any, transform_kind: str, wg_size: int, outer_wg_size: int
) -> Schedule:
    """Shared checked schedule builder for directional PW shift kernels."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if transform_kind == "gpu":
        return _gpu_3d_group_schedule(k, k.b, k.bo, k.k_ax, k.r, wg, out_wg)
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=32)
def split_optional_index_schedule(transform_kind: str, wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for ``split_optional_index_kernel``."""
    return parallel_1d(
        split_optional_index_kernel,
        split_optional_index_kernel.b,
        transform_kind,
        wg_size,
        allow_auto=False,
    )


@lru_cache(maxsize=32)
def scale_sog_mats_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``scale_sog_mats_kernel``."""
    k = scale_sog_mats_kernel
    return parallel_2d(
        k, k.i, k.j, transform_kind, wg_size, outer_wg_size, extra_group_loop=k.m, allow_auto=False
    )


@lru_cache(maxsize=64)
def pw_colleague_translate_schedule(
    dim: int, transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for 2D/3D ``pw_colleague_translate_*_kernel``."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if dim == 2:
        k = pw_colleague_translate_2d_kernel
        if transform_kind == "gpu":
            return parallel_2d(
                k, k.bt, k.k1, "gpu", wg, out_wg, extra_group_loop=k.k0, allow_auto=False
            )
        return Schedule(k, target="opencl").on_groups(k.bt, axis=1).on_groups(k.k0, axis=0)
    if dim == 3:
        k = pw_colleague_translate_3d_kernel
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.k0, k.k1, k.k2, wg, out_wg)
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .on_groups(k.k0, axis=0)
        )
    raise ValueError(f"pw_colleague_translate supports dim=2 or 3, got {dim}")


@lru_cache(maxsize=64)
def pw_axis_shift_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pw_axis_shift_kernel``."""
    return _pw_axis_shift_schedule_impl(pw_axis_shift_kernel, transform_kind, wg_size, outer_wg_size)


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
    k = pw_axis_shift_symbol_kernel
    return parallel_2d(
        k, k.b, k.k_ax, transform_kind, wg_size, outer_wg_size, extra_group_loop=k.o, allow_auto=False
    )


@lru_cache(maxsize=64)
def box_dmk_sog_sweep_schedule(
    transform_kind: str, wg_size: int = 1, *, is_first: bool = False, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_sweep_*_kernel``."""
    k = box_dmk_sog_sweep_first_kernel if is_first else box_dmk_sog_sweep_mid_kernel
    return _sog_sweep_schedule_impl(k, k.bt, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def box_dmk_sog_self_sweep_schedule(
    transform_kind: str, wg_size: int = 1, *, is_first: bool = False, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_self_sweep_*_kernel``."""
    k = box_dmk_sog_self_sweep_first_kernel if is_first else box_dmk_sog_self_sweep_mid_kernel
    return _sog_sweep_schedule_impl(k, k.bt, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def box_dmk_sog_self_fused_schedule(
    dim: int,
    q_order: int,
    *,
    accumulate: bool = False,
    transform_kind: str = "cpu",
    wg_size: int = 1,
    transposed_a0: bool = False,
    wg0: int = 1,
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_self_{2d,3d}_fused_kernel``."""
    if dim not in (2, 3):
        raise ValueError(f"box_dmk_sog_self supports dim=2 or 3, got {dim!r}")
    if dim == 3 and transform_kind == "gpu" and transposed_a0:
        wg0_int = int(wg0)
        if wg0_int not in (1, 2):
            raise ValueError(f"wg0 must be 1 or 2, got {wg0!r}")
        k = box_dmk_sog_self_3d_fused_kernel.specialize(
            q_ord=int(q_order), accumulate=bool(accumulate), transposed_a0=True
        )
        sched = Schedule(k, target="opencl").contract(k.t0, memory="local", pad=(0, 1))
        if wg0_int > 1:
            sched = sched.contract(k.v_buf, memory="local", pad=(0, 1))
        sched = sched.on_groups(k.bt, axis=0).on_items(
            k.i2_z, k.i2_a, k.i2_v, k.i2_c, k.i2_w, axis=0
        )
        if wg0_int > 1:
            return (
                sched.split(k.j1_a, wg0_int)
                .split(k.i1_v, wg0_int)
                .on_items(k.i1_z, k.j1_a.outer, k.i1_v.outer, k.i1_c, k.i1_w, axis=1)
                .split(k.i0_z, wg0_int)
                .split(k.i0_c, wg0_int)
                .split(k.i0_w, wg0_int)
                .on_items(
                    k.i0_z.inner, k.j1_a.inner, k.i1_v.inner, k.i0_c.inner, k.i0_w.inner, axis=2
                )
                .unroll(k.i0_z.outer)
                .unroll(k.i0_c.outer)
                .unroll(k.i0_w.outer)
            )
        return (
            sched.on_items(k.i1_z, k.j1_a, k.i1_v, k.i1_c, k.i1_w, axis=1)
            .unroll(k.i0_z)
            .unroll(k.i0_c)
            .unroll(k.i0_w)
        )
    base = box_dmk_sog_self_2d_fused_kernel if dim == 2 else box_dmk_sog_self_3d_fused_kernel
    k = base.specialize(q_ord=int(q_order), accumulate=bool(accumulate))
    return parallel_1d(k, k.bt, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=64)
def box_dmk_sog_reduce_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_reduce_kernel``."""
    k = box_dmk_sog_reduce_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .expand_reduction(k.x_out, over=k.i)
            .on_groups(k.bt)
        )
    return parallel_2d(
        k, k.bt, k.i, transform_kind, wg_size, outer_wg_size, extra_group_loop=k.o, allow_auto=False
    )


@lru_cache(maxsize=64)
def box_dmk_sog_self_reduce_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_sog_self_reduce_kernel``."""
    k = box_dmk_sog_self_reduce_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .expand_reduction(k.x_out, over=k.i)
            .on_groups(k.bt)
        )
    return parallel_2d(
        k, k.bt, k.i, transform_kind, wg_size, outer_wg_size, extra_group_loop=k.o, allow_auto=False
    )


@lru_cache(maxsize=64)
def box_dmk_csr_sog_axis_schedule(
    transform_kind: str, wg_size: int = 1, *, is_first: bool = False, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_csr_sog_axis_*_kernel``."""
    k = box_dmk_csr_sog_axis_first_kernel if is_first else box_dmk_csr_sog_axis_mid_kernel
    return _sog_sweep_schedule_impl(k, k.p_idx, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def box_dmk_csr_sog_reduce_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_csr_sog_reduce_kernel``."""
    k = box_dmk_csr_sog_reduce_kernel
    if transform_kind == "cpu":
        return (
            Schedule(k, target="opencl")
            .expand_reduction(k.x_out, over=k.ni)
            .on_groups(k.bt)
        )
    return parallel_2d(k, k.bt, k.ni, transform_kind, wg_size, outer_wg_size, allow_auto=False)


@lru_cache(maxsize=64)
def box_dmk_laplacian_schedule(
    dim: int, transform_kind: str, wg_size: int = 1, *, add_self: bool = False, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_laplacian_{2d,3d}_*_kernel``."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if dim == 2:
        k = box_dmk_laplacian_2d_self_kernel if add_self else box_dmk_laplacian_2d_step_kernel
        return parallel_2d(
            k, k.bt, k.i1, transform_kind, wg, out_wg, extra_group_loop=k.i0, allow_auto=False
        )
    if dim == 3:
        k = box_dmk_laplacian_3d_self_kernel if add_self else box_dmk_laplacian_3d_step_kernel
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.i0, k.i1, k.i2, wg, out_wg)
        return Schedule(k, target="opencl").on_groups(k.bt)
    raise ValueError(f"box_dmk_apply_laplacian_tail supports dim=2 or 3, got {dim}")


@lru_cache(maxsize=64)
def box_dmk_scaled_add_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_scaled_add_kernel``."""
    k = box_dmk_scaled_add_kernel
    return parallel_2d(k, k.bt, k.ni, transform_kind, wg_size, outer_wg_size, allow_auto=False)


@lru_cache(maxsize=16)
def dmk_verify_uniform_leaf_axis_schedule(
    transform_kind: str, wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``dmk_verify_uniform_leaf_axis_kernel``."""
    k = dmk_verify_uniform_leaf_axis_kernel
    return parallel_1d(k, k.b, transform_kind, wg_size, allow_auto=False)


@lru_cache(maxsize=64)
def dmk_fill_uniform_leaf_gather_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``dmk_fill_uniform_leaf_gather_kernel``."""
    k = dmk_fill_uniform_leaf_gather_kernel
    return parallel_2d(k, k.b, k.k, transform_kind, wg_size, outer_wg_size, allow_auto=False)


@lru_cache(maxsize=64)
def dmk_fill_contiguous_leaf_weights_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``dmk_fill_contiguous_leaf_weights_kernel``."""
    k = dmk_fill_contiguous_leaf_weights_kernel
    return parallel_2d(k, k.b, k.k, transform_kind, wg_size, outer_wg_size, allow_auto=False)


@lru_cache(maxsize=64)
def pw_colleague_translate_batch_schedule(
    dim: int, transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for 2D/3D ``pw_colleague_translate_*_batch_kernel``."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if dim == 2:
        k = pw_colleague_translate_2d_batch_kernel
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.r, k.k0, k.k1, wg, out_wg)
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .on_groups(k.k0, axis=0)
        )
    if dim == 3:
        k = pw_colleague_translate_3d_batch_kernel
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.r, k.k0, k.k2, wg, out_wg)
        return (
            Schedule(k, target="opencl")
            .on_groups(k.bt, axis=1)
            .on_groups(k.k0, axis=0)
        )
    raise ValueError(f"pw_colleague_translate_batch supports dim=2 or 3, got {dim}")


@lru_cache(maxsize=64)
def pw_axis_shift_symbol_batch_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``pw_axis_shift_symbol_batch_kernel``."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    k = pw_axis_shift_symbol_batch_kernel
    if transform_kind == "gpu":
        return _gpu_3d_group_schedule(k, k.b, k.r, k.o, k.k_ax, wg, out_wg)
    return Schedule(k, target="opencl").on_groups(k.b)


@lru_cache(maxsize=64)
def box_dmk_laplacian_batch_schedule(
    dim: int, transform_kind: str, wg_size: int = 1, *, add_self: bool = False, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_laplacian_{2d,3d}_batch_*_kernel``."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    if dim == 2:
        k = box_dmk_laplacian_2d_batch_self_kernel if add_self else box_dmk_laplacian_2d_batch_step_kernel
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.r, k.i0, k.i1, wg, out_wg)
        return Schedule(k, target="opencl").on_groups(k.bt)
    if dim == 3:
        k = box_dmk_laplacian_3d_batch_self_kernel if add_self else box_dmk_laplacian_3d_batch_step_kernel
        if transform_kind == "gpu":
            return _gpu_3d_group_schedule(k, k.bt, k.r, k.i0, k.i2, wg, out_wg)
        return Schedule(k, target="opencl").on_groups(k.bt)
    raise ValueError(f"box_dmk_apply_laplacian_tail_batch supports dim=2 or 3, got {dim}")


@lru_cache(maxsize=64)
def box_dmk_scaled_add_batch_schedule(
    transform_kind: str, wg_size: int = 1, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``box_dmk_scaled_add_batch_kernel``."""
    wg, out_wg = _validate_transform(transform_kind, wg_size, outer_wg_size)
    k = box_dmk_scaled_add_batch_kernel
    if transform_kind == "gpu":
        return parallel_2d(
            k, k.bt, k.ni, "gpu", wg, out_wg, extra_group_loop=k.r, allow_auto=False
        )
    return Schedule(k, target="opencl").on_groups(k.bt)


@lru_cache(maxsize=64)
def dmk_permute_channels_schedule(
    transform_kind: str, wg_size: int = 64
) -> Schedule:
    """Build a checked OpenCL schedule for ``dmk_permute_channels_kernel``."""
    wg, _ = _validate_transform(transform_kind, wg_size)
    k = dmk_permute_channels_kernel
    if transform_kind == "gpu":
        return (
            Schedule(k, target="opencl")
            .split(k.i, wg)
            .on_groups(k.c, axis=1)
            .on_groups(k.i.outer, axis=0)
            .on_items(k.i.inner, axis=0)
        )
    return (
        Schedule(k, target="opencl")
        .split(k.i, 256)
        .on_groups(k.c, axis=1)
        .on_groups(k.i.outer, axis=0)
    )


# }}}


# {{{ Shared validation & launch helpers


def _validate_leaf_cube(
    f_arr: cla.Array,
) -> tuple[int, int, tuple[int, ...], int, int, np.dtype]:
    """Validate ``(n_leaves, *q_shape)`` leaf tensor and return ``(dim, n_leaves, q_shape, q, n_q, dtype)``."""
    if f_arr.ndim not in (3, 4):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, *q_shape) in 2D or 3D, got {f_arr.shape}"
        )
    dim = f_arr.ndim - 1
    n_leaves = int(f_arr.shape[0])
    q_shape = tuple(int(s) for s in f_arr.shape[1:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}")
    q = q_shape[0]
    return dim, n_leaves, q_shape, q, q**dim, np.dtype(f_arr.dtype)


def _validate_leaf_cube_batch(
    f_arr: cla.Array,
) -> tuple[int, int, int, tuple[int, ...], int, int, np.dtype]:
    """Validate ``(n_leaves, n_rhs, *q_shape)`` leaf batch tensor."""
    if f_arr.ndim not in (4, 5):
        raise ValueError(
            f"f_leaf_dev must have shape (n_leaves, n_rhs, *q_shape) in 2D or 3D, got {f_arr.shape}"
        )
    dim = f_arr.ndim - 2
    n_leaves = int(f_arr.shape[0])
    n_rhs_val = int(f_arr.shape[1])
    q_shape = tuple(int(s) for s in f_arr.shape[2:])
    if len(set(q_shape)) != 1 or q_shape[0] < 1:
        raise ValueError(f"f_leaf_dev must have cubic q_shape with q >= 1, got {q_shape}")
    q = q_shape[0]
    return dim, n_leaves, n_rhs_val, q_shape, q, q**dim, np.dtype(f_arr.dtype)


def _validate_pw_src_sym_batch(
    queue: cl.CommandQueue,
    src_pw_dev: cla.Array | np.ndarray,
    symbol_dev: cla.Array | np.ndarray,
    wait_for: Sequence[cl.Event] | None,
) -> tuple[cla.Array, cla.Array, int, int, int, int, tuple[int, ...], int]:
    """Validate and upload batched multi-RHS PW source and symbol arrays."""
    src_arr = ensure_contiguous_device(queue, src_pw_dev, wait_for=wait_for)
    sym_arr = ensure_contiguous_device(queue, symbol_dev, wait_for=wait_for)
    if src_arr.ndim not in (5, 6):
        raise ValueError(
            f"src_pw_dev must have shape (n_src, n_rhs, n_in, *pw_shape) in 2D or 3D, got {src_arr.shape}"
        )
    dim = src_arr.ndim - 3
    n_rhs_val = int(src_arr.shape[1])
    n_in_val = int(src_arr.shape[2])
    pw_shape = tuple(int(s) for s in src_arr.shape[3:])
    if (
        sym_arr.ndim != dim + 2
        or int(sym_arr.shape[1]) != n_in_val
        or tuple(int(s) for s in sym_arr.shape[2:]) != pw_shape
    ):
        raise ValueError(
            f"symbol_dev shape {sym_arr.shape} incompatible with (n_out, n_in={n_in_val}, *pw_shape={pw_shape})"
        )
    return (
        src_arr,
        sym_arr,
        dim,
        n_rhs_val,
        n_in_val,
        int(sym_arr.shape[0]),
        pw_shape,
        int(math.prod(pw_shape)),
    )


def _validate_pw_src_sym(
    queue: cl.CommandQueue,
    src_pw_dev: cla.Array | np.ndarray,
    symbol_dev: cla.Array | np.ndarray,
    wait_for: Sequence[cl.Event] | None,
) -> tuple[cla.Array, cla.Array, int, int, int, tuple[int, ...], int]:
    """Validate and upload PW source and symbol arrays."""
    src_arr = ensure_contiguous_device(queue, src_pw_dev, wait_for=wait_for)
    sym_arr = ensure_contiguous_device(queue, symbol_dev, wait_for=wait_for)
    if src_arr.ndim not in (4, 5):
        raise ValueError(
            f"src_pw_dev must have shape (n_src, n_in, *pw_shape) in 2D or 3D, got {src_arr.shape}"
        )
    dim = src_arr.ndim - 2
    n_in_val = int(src_arr.shape[1])
    pw_shape = tuple(int(s) for s in src_arr.shape[2:])
    if (
        sym_arr.ndim != dim + 2
        or int(sym_arr.shape[1]) != n_in_val
        or tuple(int(s) for s in sym_arr.shape[2:]) != pw_shape
    ):
        raise ValueError(
            f"symbol_dev shape {sym_arr.shape} incompatible with (n_out, n_in={n_in_val}, *pw_shape={pw_shape})"
        )
    return src_arr, sym_arr, dim, n_in_val, int(sym_arr.shape[0]), pw_shape, int(math.prod(pw_shape))


def _resolve_out_buffer(
    queue: cl.CommandQueue,
    out_dev: cla.Array | None,
    expected_shape: tuple[int, ...],
    out_dtype: np.dtype | None,
    *,
    accumulate: bool,
    allocator: Any | None,
    name: str,
    check_dtype: bool = False,
    alias_arrays: Sequence[Any] = (),
    allocate_now: bool = True,
) -> cla.Array | None:
    """Validate a caller-supplied output buffer or allocate a fresh one."""
    _, cla = _require_pyopencl()
    if out_dev is not None:
        if not isinstance(out_dev, cla.Array):
            raise TypeError(f"{name} must be a pyopencl.array.Array")
        if not out_dev.flags.c_contiguous:
            raise ValueError(f"{name} must be C-contiguous")
        if out_dev.shape != expected_shape or (
            check_dtype and out_dtype is not None and np.dtype(out_dev.dtype) != out_dtype
        ):
            raise ValueError(
                f"{name} shape/dtype ({out_dev.shape}, {out_dev.dtype}) does not match expected "
                f"({expected_shape}, {out_dtype})"
            )
        if any(
            isinstance(arr, cla.Array) and arrays_overlap(out_dev, arr)
            for arr in alias_arrays
        ):
            raise ValueError(f"{name} must not overlap input or auxiliary buffers")
        return out_dev
    if accumulate:
        raise ValueError(f"accumulate=True requires {name} to be provided")
    if not allocate_now:
        return None
    assert out_dtype is not None
    return cla.empty(queue, expected_shape, dtype=out_dtype, allocator=allocator)


def _finish_empty_out(
    queue: cl.CommandQueue,
    out_arr: cla.Array,
    events: list[cl.Event],
    *,
    fill_zero: bool,
) -> tuple[cla.Array, cl.Event]:
    """Finalize an empty/zero-work kernel launch with optional zero-fill."""
    cl, _ = _require_pyopencl()
    if fill_zero:
        out_arr.fill(0, queue=queue, wait_for=events or None)
        events = collect_events(None, out_arr)
    evt = cl.enqueue_marker(queue, wait_for=events or None)
    attach_event(out_arr, evt)
    return out_arr, evt


def _launch_2d(
    sched_fn: Callable[..., Schedule],
    queue: cl.CommandQueue,
    transform_kind: str,
    wg_size: int,
    inner_n: int,
    outer_n: int,
    *,
    wait_for: Sequence[cl.Event] | None,
    **kwargs: Any,
) -> cl.Event:
    """Choose 2D GPU work-group dimensions and launch with automatic WG fallback."""
    in_wg, out_wg = (
        choose_gpu_2d_wg(queue, wg_size, inner_n, outer_n)
        if transform_kind == "gpu"
        else (1, 1)
    )
    return _launch_with_wg_fallback(
        sched_fn, queue, transform_kind, (in_wg, out_wg), (1, 1), wait_for=wait_for, **kwargs
    )


def _prepare_directional_neighbors(
    queue: cl.CommandQueue,
    nbr_seq: Sequence[cla.Array | np.ndarray],
    has_seq: Sequence[cla.Array | np.ndarray] | None,
    *,
    dim: int,
    n_boxes_val: int,
    transform_kind: str,
    wg_size: int,
    wait_for: Sequence[cl.Event] | None,
    allocator: Any | None,
) -> tuple[list[cla.Array], list[cla.Array], list[cl.Event]]:
    """Return ``(safe_indices, has_masks, events)`` for directional neighbor passes."""
    cl, cla = _require_pyopencl()
    if len(nbr_seq) != dim:
        raise ValueError(f"expected {dim} neighbor arrays, got {len(nbr_seq)}")
    safe_list: list[cla.Array] = []
    has_list: list[cla.Array] = []
    if has_seq is not None:
        if len(has_seq) != dim:
            raise ValueError(f"expected {dim} neighbor mask arrays, got {len(has_seq)}")
        for ax in range(dim):
            s_arr = ensure_contiguous_device(queue, nbr_seq[ax], wait_for=wait_for)
            h_arr = ensure_contiguous_device(queue, has_seq[ax], wait_for=wait_for)
            if np.dtype(h_arr.dtype) != np.int32:
                deps = collect_events(wait_for, h_arr)
                if deps:
                    cl.enqueue_barrier(queue, wait_for=deps)
                h_arr = h_arr.with_queue(queue).astype(np.int32, queue=queue)
            if s_arr.shape != (n_boxes_val,) or h_arr.shape != (n_boxes_val,):
                raise ValueError(
                    f"axis {ax} neighbor/mask arrays must have shape ({n_boxes_val},)"
                )
            safe_list.append(s_arr)
            has_list.append(h_arr)
        return safe_list, has_list, collect_events(wait_for, *safe_list, *has_list)

    evts: list[cl.Event] = []
    for ax, raw in enumerate(nbr_seq):
        if not isinstance(raw, cla.Array):
            raw_np = np.asarray(raw)
            if raw_np.shape != (n_boxes_val,):
                raise ValueError(
                    f"axis {ax} neighbor array must have shape ({n_boxes_val},), got {raw_np.shape}"
                )
            safe_np, has_np = split_neighbor_sentinels(raw_np)
            safe_list.append(cla.to_device(queue, safe_np, allocator=allocator))
            has_list.append(cla.to_device(queue, has_np, allocator=allocator))
            continue

        raw_dev = ensure_contiguous_device(queue, raw, wait_for=wait_for)
        if raw_dev.shape != (n_boxes_val,):
            raise ValueError(
                f"axis {ax} neighbor array must have shape ({n_boxes_val},), got {raw_dev.shape}"
            )
        safe_dev = cla.empty(queue, (n_boxes_val,), dtype=np.int32, allocator=allocator)
        has_dev = cla.empty(queue, (n_boxes_val,), dtype=np.int32, allocator=allocator)
        if n_boxes_val > 0:
            evt = _launch_with_wg_fallback(
                split_optional_index_schedule,
                queue,
                transform_kind,
                (wg_size,),
                (1,),
                wait_for=collect_events(wait_for, raw_dev),
                raw_idx=raw_dev,
                safe_idx=safe_dev,
                has_nbr=has_dev,
            )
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
    n_pairs_val: int,
    wait_for: Sequence[cl.Event] | None,
) -> tuple[list[cla.Array], list[cl.Event]]:
    """Return ``dim`` contiguous 1D integer shift-ID arrays of shape ``(n_pairs_val,)``."""
    cl, cla = _require_pyopencl()
    if isinstance(pair_shift_ids_dev, (cla.Array, np.ndarray)):
        shape = pair_shift_ids_dev.shape
        if pair_shift_ids_dev.ndim != 2 or int(shape[1]) != dim:
            raise ValueError(f"pair_shift_ids_dev must have shape (n_pairs, {dim}), got {shape}")
        if int(shape[0]) != n_pairs_val:
            raise ValueError("pair_sbox_dev and pair_shift_ids_dev must have the same length")
        if isinstance(pair_shift_ids_dev, cla.Array):
            if n_pairs_val == 0:
                return [cla.empty(queue, (0,), dtype=np.int32) for _ in range(dim)], collect_events(
                    wait_for, pair_shift_ids_dev
                )
            deps = collect_events(wait_for, pair_shift_ids_dev)
            if deps:
                cl.wait_for_events(deps)
            sids_host = np.asarray(pair_shift_ids_dev.get(queue=queue), dtype=np.int32)
        else:
            sids_host = np.asarray(pair_shift_ids_dev, dtype=np.int32)
        sids_1d = [
            cla.to_device(queue, np.ascontiguousarray(sids_host[:, ax], dtype=np.int32))
            for ax in range(dim)
        ]
        return sids_1d, collect_events(wait_for, *sids_1d)

    if len(pair_shift_ids_dev) != dim:
        raise ValueError(f"expected {dim} per-axis shift-ID arrays, got {len(pair_shift_ids_dev)}")
    sids_1d = []
    for ax, arr in enumerate(pair_shift_ids_dev):
        a_dev = ensure_contiguous_device(queue, arr, wait_for=wait_for)
        if a_dev.ndim != 1 or int(a_dev.shape[0]) != n_pairs_val:
            raise ValueError(
                f"axis {ax} shift-ID array must have shape ({n_pairs_val},), got {a_dev.shape}"
            )
        sids_1d.append(a_dev)
    return sids_1d, collect_events(wait_for, *sids_1d)


def _run_chunked_sog_sweeps(
    queue: cl.CommandQueue,
    f_arr: cla.Array,
    a0_arr: cla.Array,
    cw_arr: cla.Array,
    out_arr: cla.Array,
    *,
    dim: int,
    n_leaves_val: int,
    q_shape: tuple[int, ...],
    q: int,
    n_q_val: int,
    n_m_val: int,
    val_dtype: np.dtype,
    accumulate: bool,
    max_batch_bytes: int,
    transform_kind: str,
    wg_size: int,
    events: list[cl.Event],
    allocator: Any | None,
    n_rhs_val: int = 1,
    am_arr: cla.Array | None = None,
    ap_arr: cla.Array | None = None,
    nb_m_safe: list[cla.Array] | None = None,
    has_m: list[cla.Array] | None = None,
    nb_p_safe: list[cla.Array] | None = None,
    has_p: list[cla.Array] | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Run chunked directional or self-only Box-DMK SOG sweeps + final reduction."""
    _, cla = _require_pyopencl()
    is_dir = am_arr is not None
    bytes_per_m = max(1, n_leaves_val * n_rhs_val * n_q_val * val_dtype.itemsize)
    m_chunk = max(1, min(n_m_val, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))
    buf_shape = (
        (m_chunk, n_leaves_val, *q_shape)
        if n_rhs_val == 1
        else (m_chunk, n_leaves_val, n_rhs_val, *q_shape)
    )
    buf_a = cla.empty(queue, buf_shape, dtype=val_dtype, allocator=allocator)
    buf_b = (
        cla.empty(queue, buf_shape, dtype=val_dtype, allocator=allocator)
        if dim > 2
        else None
    )

    def _get_or_transpose_dev(arr: cla.Array) -> tuple[cla.Array, cl.Event | None]:
        cached_t = getattr(arr, "_vol_cached_t3d_dev", None)
        if (
            isinstance(cached_t, cla.Array)
            and cached_t.flags.c_contiguous
            and cached_t.shape == (arr.shape[0], arr.shape[2], arr.shape[1])
            and np.dtype(cached_t.dtype) == np.dtype(arr.dtype)
            and cached_t.context == queue.context
        ):
            return cached_t, None
        return transpose_3d_batch(
            queue, arr, transform=transform_kind, wait_for=events, allocator=allocator
        )

    a0_t_arr, ev_t0 = _get_or_transpose_dev(a0_arr)
    am_t_arr, ev_tm = _get_or_transpose_dev(am_arr) if am_arr is not None else (None, None)
    ap_t_arr, ev_tp = _get_or_transpose_dev(ap_arr) if ap_arr is not None else (None, None)
    tr_evts = [ev for ev in (ev_t0, ev_tm, ev_tp) if ev is not None]
    if tr_evts:
        events = [*events, *tr_evts]
    sweep_sched = box_dmk_sog_sweep_schedule if is_dir else box_dmk_sog_self_sweep_schedule
    reduce_sched = box_dmk_sog_reduce_schedule if is_dir else box_dmk_sog_self_reduce_schedule

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m_val, m_chunk):
        m_end = min(n_m_val, m_start + m_chunk)
        mc = m_end - m_start
        cur: cla.Array = f_arr

        for ax in range(dim - 1):
            is_first = ax == 0
            n_outer_val, n_inner_val = n_rhs_val * (q**ax), q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]
            assert dst is not None
            x_in_view = (
                cur.reshape(n_leaves_val, n_outer_val, q, n_inner_val)
                if is_first
                else cur.reshape(mc, n_leaves_val, n_outer_val, q, n_inner_val)
            )
            kw: dict[str, Any] = {
                "x_in": x_in_view,
                "a0": a0_arr[m_start:m_end],
                "x_out": dst.reshape(mc, n_leaves_val, n_outer_val, q, n_inner_val),
            }
            if is_dir:
                assert am_arr is not None and ap_arr is not None
                assert nb_m_safe is not None and has_m is not None
                assert nb_p_safe is not None and has_p is not None
                kw.update(
                    am=am_arr[m_start:m_end],
                    ap=ap_arr[m_start:m_end],
                    nbr_minus=nb_m_safe[ax],
                    has_minus=has_m[ax],
                    nbr_plus=nb_p_safe[ax],
                    has_plus=has_p[ax],
                    checking_once=("nbr_minus", "nbr_plus"),
                )
            last_evt = _launch_2d(
                lambda kind, iw, ow, _first=is_first: sweep_sched(
                    kind, iw, is_first=_first, outer_wg_size=ow
                ),
                queue,
                transform_kind,
                wg_size,
                n_inner_val,
                n_leaves_val,
                wait_for=events,
                **kw,
            )
            cur = dst
            events = [last_evt]

        n_outer_last = n_rhs_val * (q ** (dim - 1))
        kw_r: dict[str, Any] = {
            "x_in": cur.reshape(mc, n_leaves_val, n_outer_last, q),
            "a0": a0_t_arr[m_start:m_end],
            "c_weights": cw_arr[m_start:m_end],
            "x_out": out_arr.reshape(n_leaves_val, n_outer_last, q),
            "accumulate": bool(accumulate) or (m_start > 0),
        }
        if is_dir:
            assert am_t_arr is not None and ap_t_arr is not None
            assert nb_m_safe is not None and has_m is not None
            assert nb_p_safe is not None and has_p is not None
            last_ax = dim - 1
            kw_r.update(
                am=am_t_arr[m_start:m_end],
                ap=ap_t_arr[m_start:m_end],
                nbr_minus=nb_m_safe[last_ax],
                has_minus=has_m[last_ax],
                nbr_plus=nb_p_safe[last_ax],
                has_plus=has_p[last_ax],
                checking_once=("nbr_minus", "nbr_plus"),
            )
        last_evt = _launch_2d(
            reduce_sched, queue, transform_kind, wg_size, q, n_leaves_val, wait_for=events, **kw_r
        )
        events = [last_evt]

    assert last_evt is not None
    attach_event(out_arr, last_evt)
    return out_arr, last_evt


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
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate diagonal colleague plane-wave translation on device."""
    _, cla = _require_pyopencl()
    src_arr, sym_arr, dim, _, n_out_val, pw_shape, n_k = _validate_pw_src_sym(
        queue, src_pw_dev, symbol_dev, wait_for
    )
    starts_arr = ensure_contiguous_device(queue, csr_starts_dev, wait_for=wait_for)
    sbox_arr = ensure_contiguous_device(queue, pair_sbox_dev, wait_for=wait_for)
    if starts_arr.ndim != 1 or starts_arr.size < 1:
        raise ValueError(f"csr_starts_dev must be 1D with length >= 1, got {starts_arr.shape}")
    n_tgt_boxes = int(starts_arr.size) - 1

    if isinstance(shifts_1d_dev, (cla.Array, np.ndarray)):
        shifts_stacked = ensure_contiguous_device(queue, shifts_1d_dev, wait_for=wait_for)
        if shifts_stacked.ndim != 3 or int(shifts_stacked.shape[0]) != dim:
            raise ValueError(
                f"stacked shifts_1d_dev must have shape (dim={dim}, n_codes, n_pw), got {shifts_stacked.shape}"
            )
        shift_list = [shifts_stacked[a] for a in range(dim)]
    else:
        shift_list = [ensure_contiguous_device(queue, s, wait_for=wait_for) for s in shifts_1d_dev]
        if len(shift_list) != dim:
            raise ValueError(f"expected {dim} shift tables, got {len(shift_list)}")

    shift_dtype = np.dtype(shift_list[0].dtype)
    for ax, sh in enumerate(shift_list):
        if sh.ndim != 2 or int(sh.shape[1]) != pw_shape[ax]:
            raise ValueError(
                f"shift table for axis {ax} has shape {sh.shape}, expected (*, {pw_shape[ax]})"
            )
        if np.dtype(sh.dtype) != shift_dtype:
            raise ValueError("all per-axis shift tables must have identical dtype")

    n_pairs_val = int(sbox_arr.size)
    sids_1d, sid_events = _prepare_pair_shift_ids(
        queue, pair_shift_ids_dev, dim=dim, n_pairs_val=n_pairs_val, wait_for=wait_for
    )
    out_dtype = np.result_type(src_arr.dtype, sym_arr.dtype, shift_dtype)
    out_arr = _resolve_out_buffer(
        queue,
        out_pw_dev,
        (n_tgt_boxes, n_out_val, *pw_shape),
        out_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_pw_dev",
    )
    assert out_arr is not None

    events = collect_events(
        sid_events, src_arr, sym_arr, starts_arr, sbox_arr, out_arr, *shift_list, *sids_1d
    )
    if n_tgt_boxes == 0 or n_k == 0 or n_out_val == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=False)
    if n_pairs_val == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=not accumulate)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    check_args = ("pair_sbox", *(f"pair_sid{a}" for a in range(dim)))
    kwargs: dict[str, Any] = {
        "src_pw": src_arr,
        "symbol": sym_arr,
        "pair_sbox": Rows(sbox_arr, offsets=starts_arr),
        "out_pw": out_arr,
        "accumulate": bool(accumulate),
        **{f"shift{a}": shift_list[a] for a in range(dim)},
        **{f"pair_sid{a}": Rows(sids_1d[a], offsets=starts_arr) for a in range(dim)},
    }
    evt = _launch_2d(
        lambda kind, iw, ow: pw_colleague_translate_schedule(dim, kind, iw, ow),
        queue,
        transform_kind,
        wg_size,
        pw_shape[-1],
        n_tgt_boxes,
        wait_for=events,
        checking_once=check_args,
        **kwargs,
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
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Factored 1D directional plane-wave colleague translation on a complete grid."""
    _, cla = _require_pyopencl()
    src_arr, sym_arr, dim, n_in_val, n_out_val, pw_shape, n_k = _validate_pw_src_sym(
        queue, src_pw_dev, symbol_dev, wait_for
    )
    n_in_b = int(src_arr.shape[0])
    if n_in_val < 1 or n_out_val < 1:
        raise ValueError(
            f"pw_directional_colleague_translate requires positive channel counts; "
            f"got n_in={n_in_val}, n_out={n_out_val}"
        )

    if inner_slice is not None:
        inner_offset, n_out_b = int(inner_slice[0]), int(inner_slice[1])
        if inner_offset < 0 or n_out_b < 0 or inner_offset + n_out_b > n_in_b:
            raise ValueError(f"inner_slice={inner_slice!r} out of range for n_in_boxes={n_in_b}")
    else:
        inner_offset, n_out_b = 0, n_in_b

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

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    nb_m_safe, has_m, ev_m = _prepare_directional_neighbors(
        queue, nbr_minus_dev, has_minus_dev, dim=dim, n_boxes_val=n_out_b,
        transform_kind=transform_kind, wg_size=wg_size, wait_for=wait_for, allocator=allocator,
    )
    nb_p_safe, has_p, ev_p = _prepare_directional_neighbors(
        queue, nbr_plus_dev, has_plus_dev, dim=dim, n_boxes_val=n_out_b,
        transform_kind=transform_kind, wg_size=wg_size, wait_for=wait_for, allocator=allocator,
    )

    nbr_self_0: cla.Array | None = None
    if inner_slice is not None:
        if nbr_self_0_dev is not None:
            nbr_self_0 = ensure_contiguous_device(queue, nbr_self_0_dev, wait_for=wait_for)
            if nbr_self_0.shape != (n_out_b,):
                raise ValueError(f"nbr_self_0_dev shape {nbr_self_0.shape} != ({n_out_b},)")
        else:
            nbr_self_0 = cla.to_device(
                queue, np.arange(inner_offset, inner_offset + n_out_b, dtype=np.int32), allocator=allocator
            )

    expected_out_shape = (n_out_b, n_out_val, *pw_shape)
    out_dtype = np.result_type(src_arr.dtype, sym_arr.dtype, shift_dtype)
    out_arr = _resolve_out_buffer(
        queue,
        out_pw_dev,
        expected_out_shape,
        out_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_pw_dev",
        alias_arrays=(
            sym_arr, *sh_m, *sh_p, *nb_m_safe, *nb_p_safe, *has_m, *has_p,
            *nbr_minus_dev, *nbr_plus_dev,
        ),
        allocate_now=False,
    )

    events = collect_events(
        [*ev_m, *ev_p], src_arr, sym_arr, out_arr, nbr_self_0,
        *sh_m, *sh_p, *nb_m_safe, *nb_p_safe, *has_m, *has_p,
    )
    if n_out_b == 0 or n_k == 0:
        if out_arr is None:
            out_arr = cla.empty(queue, expected_out_shape, dtype=out_dtype, allocator=allocator)
        return _finish_empty_out(queue, out_arr, events, fill_zero=False)

    cur = src_arr
    mid_dtype = np.result_type(src_arr.dtype, shift_dtype)
    for ax in range(dim - 1):
        n_outer_val = int(math.prod(pw_shape[:ax])) if ax > 0 else 1
        n_ax_val = pw_shape[ax]
        n_inner_val = int(math.prod(pw_shape[ax + 1 :]))
        n_ch_outer_val = n_in_val * n_outer_val
        use_slice = ax == 0 and inner_slice is not None
        nxt = cla.empty(queue, (n_out_b, n_in_val, *pw_shape), dtype=mid_dtype, allocator=allocator)
        in_boxes = n_in_b if use_slice else n_out_b
        kw: dict[str, Any] = {
            "pw_in": cur.reshape(in_boxes, n_ch_outer_val, n_ax_val, n_inner_val),
            "pw_out": nxt.reshape(n_out_b, n_ch_outer_val, n_ax_val, n_inner_val),
            "shift_minus": sh_m[ax],
            "shift_plus": sh_p[ax],
            "nbr_minus": nb_m_safe[ax],
            "has_minus": has_m[ax],
            "nbr_plus": nb_p_safe[ax],
            "has_plus": has_p[ax],
        }
        if use_slice:
            assert nbr_self_0 is not None
            kw["nbr_self"] = nbr_self_0
        evt = _launch_2d(
            pw_axis_shift_slice_schedule if use_slice else pw_axis_shift_schedule,
            queue,
            transform_kind,
            wg_size,
            n_inner_val,
            n_out_b,
            wait_for=events,
            checking_once=("nbr_self", "nbr_minus", "nbr_plus") if use_slice else ("nbr_minus", "nbr_plus"),
            **kw,
        )
        cur = nxt
        events = [evt]

    if out_arr is None:
        out_arr = cla.empty(queue, expected_out_shape, dtype=out_dtype, allocator=allocator)
    last_ax = dim - 1
    n_outer_last, n_ax_last = int(math.prod(pw_shape[:-1])), pw_shape[last_ax]
    evt = _launch_2d(
        pw_axis_shift_symbol_schedule,
        queue,
        transform_kind,
        wg_size,
        n_ax_last,
        n_out_b,
        wait_for=events,
        checking_once=("nbr_minus", "nbr_plus"),
        pw_in=cur.reshape(n_out_b, n_in_val, n_outer_last, n_ax_last),
        symbol=sym_arr.reshape(n_out_val, n_in_val, n_outer_last, n_ax_last),
        pw_out=out_arr.reshape(n_out_b, n_out_val, n_outer_last, n_ax_last),
        shift_minus=sh_m[last_ax],
        shift_plus=sh_p[last_ax],
        nbr_minus=nb_m_safe[last_ax],
        has_minus=has_m[last_ax],
        nbr_plus=nb_p_safe[last_ax],
        has_plus=has_p[last_ax],
        accumulate=bool(accumulate),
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
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate uniform-grid Box-DMK Sum-of-Gaussians via ``dim`` directional sweeps."""
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    a0_arr = ensure_contiguous_device(queue, a0_dev, wait_for=wait_for)
    am_arr = ensure_contiguous_device(queue, am_dev, wait_for=wait_for)
    ap_arr = ensure_contiguous_device(queue, ap_dev, wait_for=wait_for)
    cw_arr = ensure_contiguous_device(queue, c_weights_dev, wait_for=wait_for)

    dim, n_leaves_val, q_shape, q, n_q_val, val_dtype = _validate_leaf_cube(f_arr)
    if a0_arr.ndim != 3 or a0_arr.shape[1:] != (q, q):
        raise ValueError(f"a0_dev must have shape (M, {q}, {q}), got {a0_arr.shape}")
    n_m_val = int(a0_arr.shape[0])
    if am_arr.shape != (n_m_val, q, q) or ap_arr.shape != (n_m_val, q, q):
        raise ValueError("a0_dev, am_dev, and ap_dev must share shape (M, q, q)")
    if cw_arr.shape != (n_m_val,):
        raise ValueError(f"c_weights_dev must have shape ({n_m_val},), got {cw_arr.shape}")
    if any(np.dtype(a.dtype) != val_dtype for a in (a0_arr, am_arr, ap_arr, cw_arr)):
        raise ValueError("all floating-point inputs to box_dmk_directional_sog must share dtype")

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    nb_m_safe, has_m, ev_m = _prepare_directional_neighbors(
        queue, nbr_minus_dev, has_minus_dev, dim=dim, n_boxes_val=n_leaves_val,
        transform_kind=transform_kind, wg_size=wg_size, wait_for=wait_for, allocator=allocator,
    )
    nb_p_safe, has_p, ev_p = _prepare_directional_neighbors(
        queue, nbr_plus_dev, has_plus_dev, dim=dim, n_boxes_val=n_leaves_val,
        transform_kind=transform_kind, wg_size=wg_size, wait_for=wait_for, allocator=allocator,
    )
    out_arr = _resolve_out_buffer(
        queue,
        out_leaf_dev,
        f_arr.shape,
        val_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_leaf_dev",
        check_dtype=True,
        alias_arrays=(
            f_arr, a0_arr, am_arr, ap_arr, cw_arr,
            *nb_m_safe, *nb_p_safe, *has_m, *has_p, *nbr_minus_dev, *nbr_plus_dev,
        ),
    )
    assert out_arr is not None

    events = collect_events(
        [*ev_m, *ev_p], f_arr, a0_arr, am_arr, ap_arr, cw_arr, out_arr,
        *nb_m_safe, *nb_p_safe, *has_m, *has_p,
    )
    if n_leaves_val == 0 or n_m_val == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=not accumulate and n_leaves_val > 0)

    return _run_chunked_sog_sweeps(
        queue, f_arr, a0_arr, cw_arr, out_arr,
        dim=dim, n_leaves_val=n_leaves_val, q_shape=q_shape, q=q, n_q_val=n_q_val,
        n_m_val=n_m_val, val_dtype=val_dtype, accumulate=accumulate,
        max_batch_bytes=max_batch_bytes, transform_kind=transform_kind, wg_size=wg_size,
        events=events, allocator=allocator, am_arr=am_arr, ap_arr=ap_arr,
        nb_m_safe=nb_m_safe, has_m=has_m, nb_p_safe=nb_p_safe, has_p=has_p,
    )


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
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate self-only Box-DMK Sum-of-Gaussians modes with zero neighbor reads."""
    cl, cla = _require_pyopencl()
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    a0_arr = ensure_contiguous_device(queue, a0_dev, wait_for=wait_for)
    cw_arr = ensure_contiguous_device(queue, c_weights_dev, wait_for=wait_for)

    dim, n_leaves_val, q_shape, q, n_q_val, val_dtype = _validate_leaf_cube(f_arr)
    if a0_arr.ndim != 3 or a0_arr.shape[1:] != (q, q):
        raise ValueError(f"a0_dev must have shape (M, {q}, {q}), got {a0_arr.shape}")
    n_m_val = int(a0_arr.shape[0])
    if cw_arr.shape != (n_m_val,):
        raise ValueError(f"c_weights_dev must have shape ({n_m_val},), got {cw_arr.shape}")
    if np.dtype(a0_arr.dtype) != val_dtype or np.dtype(cw_arr.dtype) != val_dtype:
        raise ValueError("all inputs to box_dmk_sog_self must share dtype")

    out_arr = _resolve_out_buffer(
        queue,
        out_leaf_dev,
        f_arr.shape,
        val_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_leaf_dev",
        check_dtype=True,
        alias_arrays=(f_arr, a0_arr, cw_arr),
    )
    assert out_arr is not None
    events = collect_events(wait_for, f_arr, a0_arr, cw_arr, out_arr)
    if n_leaves_val == 0 or n_m_val == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=not accumulate and n_leaves_val > 0)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)

    # Fast path 1 (CPU): single fused L1-scratch vectorized kernel across all M modes.
    if transform_kind == "cpu" and (dim - 1) * n_q_val * val_dtype.itemsize <= _CPU_FUSED_SOG_SELF_CAP:
        sched = box_dmk_sog_self_fused_schedule(
            dim, q, accumulate=bool(accumulate), transform_kind="cpu"
        )
        evt = sched.launch(
            queue, wait_for=events or None, auto_events=True,
            x_in=f_arr, a0=a0_arr, c_weights=cw_arr, x_out=out_arr,
        )
        attach_event(out_arr, evt)
        return out_arr, evt

    # Fast path 2a (GPU 3D): single fused multi-mode 1-WG-per-box kernel across all M modes.
    gpu_budget = _local_mem_budget_bytes(queue.device)
    if transform_kind == "gpu" and dim == 3 and q >= 6:
        max_wg, max_l0, max_l1, max_l2 = _device_3d_box_wg_limits(queue.device)
        chosen_wg0: int | None = None
        if q <= max_l0 and q <= max_l1:
            t0_bytes = q * (q + 1) * val_dtype.itemsize
            for cand_wg0 in (1, 2):
                if cand_wg0 > max_l2 or q * q * cand_wg0 > max_wg or (cand_wg0 > 1 and q < 4):
                    continue
                priv_est = ((q + cand_wg0 - 1) // cand_wg0 + 3) * val_dtype.itemsize
                loc_est = t0_bytes * (2 if cand_wg0 > 1 else 1)
                if priv_est <= 96 and loc_est <= min(16 * 1024, gpu_budget):
                    chosen_wg0 = cand_wg0
                    break
        if chosen_wg0 is not None:
            cached_t = getattr(a0_arr, "_vol_cached_t3d_dev", None)
            if (
                isinstance(cached_t, cla.Array)
                and cached_t.flags.c_contiguous
                and cached_t.shape == (n_m_val, q, q)
                and np.dtype(cached_t.dtype) == val_dtype
                and cached_t.context == queue.context
            ):
                a0_t_3d = cached_t
                tr_wait = events or None
            else:
                a0_t_flat = cla.empty(queue, (n_m_val, q * q), dtype=val_dtype, allocator=allocator)
                tr_evt = _launch_2d(
                    permute_leaf_local_schedule, queue, "gpu", wg_size, q * q, n_m_val,
                    wait_for=events, checking_once=("local_perm",),
                    n_q=q * q,
                    src=a0_arr.reshape(n_m_val, q * q),
                    local_perm=_get_sog_transpose_perm_dev(queue, q),
                    out=a0_t_flat,
                )
                a0_t_3d = a0_t_flat.reshape(n_m_val, q, q)
                tr_wait = [tr_evt]
            sched_gpu = box_dmk_sog_self_fused_schedule(
                3, q, accumulate=bool(accumulate), transform_kind="gpu",
                transposed_a0=True, wg0=chosen_wg0,
            )
            try:
                evt = sched_gpu.launch(
                    queue, wait_for=tr_wait, auto_events=True,
                    x_in=f_arr, a0=a0_t_3d, c_weights=cw_arr, x_out=out_arr,
                )
                attach_event(out_arr, evt)
                return out_arr, evt
            except cl.LogicError as exc:
                if exc.code not in (
                    cl.status_code.INVALID_WORK_GROUP_SIZE,
                    cl.status_code.INVALID_WORK_ITEM_SIZE,
                ):
                    raise
            except FaultyCompilerError:
                pass

    # Fast path 2b (GPU 2D or large-q 3D): fused __local tensor_contract_nd per mode.
    if transform_kind == "gpu" and n_q_val * val_dtype.itemsize <= gpu_budget:
        scaled_a0 = cla.empty(queue, (n_m_val, q, q), dtype=val_dtype, allocator=allocator)
        evt = _launch_2d(
            scale_sog_mats_schedule, queue, "gpu", wg_size, q, q,
            wait_for=events, a0=a0_arr, c_weights=cw_arr, out=scaled_a0,
        )
        cur_wait: list[cl.Event] = [evt]
        for m_idx in range(n_m_val):
            m0, m_rest = scaled_a0[m_idx], a0_arr[m_idx]
            _, evt = tensor_contract_nd(
                queue, f_arr, (m0, m_rest) if dim == 2 else (m0, m_rest, m_rest),
                out_dev=out_arr, accumulate=bool(accumulate) or (m_idx > 0),
                transform="gpu", wait_for=cur_wait, allocator=allocator,
            )
            cur_wait = [evt]
        attach_event(out_arr, evt)
        return out_arr, evt

    return _run_chunked_sog_sweeps(
        queue, f_arr, a0_arr, cw_arr, out_arr,
        dim=dim, n_leaves_val=n_leaves_val, q_shape=q_shape, q=q, n_q_val=n_q_val,
        n_m_val=n_m_val, val_dtype=val_dtype, accumulate=accumulate,
        max_batch_bytes=max_batch_bytes, transform_kind=transform_kind, wg_size=wg_size,
        events=events, allocator=allocator,
    )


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
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate adaptive 2:1 CSR Box-DMK Sum-of-Gaussians completely on device."""
    _, cla = _require_pyopencl()
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    mats_arr = ensure_contiguous_device(queue, mats_1d_dev, wait_for=wait_for)
    lw_arr = ensure_contiguous_device(queue, lev_weights_dev, wait_for=wait_for)
    starts_arr = ensure_contiguous_device(queue, csr_starts_dev, wait_for=wait_for)
    sbox_arr = ensure_contiguous_device(queue, pair_sbox_dev, wait_for=wait_for)
    plev_arr = ensure_contiguous_device(queue, pair_lev_dev, wait_for=wait_for)
    pmids_arr = ensure_contiguous_device(queue, pair_mat_ids_dev, wait_for=wait_for)

    dim, n_leaves_val, q_shape, q, n_q_val, val_dtype = _validate_leaf_cube(f_arr)
    if mats_arr.ndim != 4 or mats_arr.shape[2:] != (q, q):
        raise ValueError(f"mats_1d_dev must have shape (M, n_cases, {q}, {q}), got {mats_arr.shape}")
    n_m_val = int(mats_arr.shape[0])
    if lw_arr.ndim != 2 or int(lw_arr.shape[0]) != n_m_val:
        raise ValueError(f"lev_weights_dev must have shape ({n_m_val}, n_levs), got {lw_arr.shape}")
    if starts_arr.shape != (n_leaves_val + 1,):
        raise ValueError(f"csr_starts_dev must have shape ({n_leaves_val + 1},), got {starts_arr.shape}")
    n_pairs_val = int(sbox_arr.shape[0])
    if plev_arr.shape != (n_pairs_val,) or pmids_arr.shape != (dim, n_pairs_val):
        raise ValueError(
            f"pair_lev_dev ({plev_arr.shape}) or pair_mat_ids_dev ({pmids_arr.shape}) "
            f"incompatible with dim={dim}, n_pairs={n_pairs_val}"
        )
    if np.dtype(mats_arr.dtype) != val_dtype or np.dtype(lw_arr.dtype) != val_dtype:
        raise ValueError("floating-point inputs to box_dmk_csr_sog must share dtype")

    out_arr = _resolve_out_buffer(
        queue,
        out_leaf_dev,
        f_arr.shape,
        val_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_leaf_dev",
        check_dtype=True,
        alias_arrays=(f_arr, mats_arr, lw_arr, starts_arr, sbox_arr, plev_arr, pmids_arr),
    )
    assert out_arr is not None
    events = collect_events(
        wait_for, f_arr, mats_arr, lw_arr, starts_arr, sbox_arr, plev_arr, pmids_arr, out_arr
    )
    if n_leaves_val == 0 or n_pairs_val == 0 or n_m_val == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=not accumulate and n_leaves_val > 0)

    if pair_ids_dev is not None:
        pids_arr = ensure_contiguous_device(queue, pair_ids_dev, wait_for=wait_for)
        if pids_arr.shape != (n_pairs_val,):
            raise ValueError(f"pair_ids_dev must have shape ({n_pairs_val},), got {pids_arr.shape}")
    else:
        pids_arr = cla.arange(queue, n_pairs_val, dtype=np.int32)
    events = collect_events(events, pids_arr)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    bytes_per_m = max(1, n_pairs_val * n_q_val * val_dtype.itemsize)
    m_chunk = max(1, min(n_m_val, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))
    buf_a = cla.empty(queue, (m_chunk, n_pairs_val, *q_shape), dtype=val_dtype, allocator=allocator)
    buf_b = cla.empty(queue, (m_chunk, n_pairs_val, *q_shape), dtype=val_dtype, allocator=allocator)
    pmids_ax = [pmids_arr[ax] for ax in range(dim)]

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m_val, m_chunk):
        m_end = min(n_m_val, m_start + m_chunk)
        mc = m_end - m_start
        mats_sub, lw_sub = mats_arr[m_start:m_end], lw_arr[m_start:m_end]
        cur: cla.Array = f_arr

        for ax in range(dim):
            is_first = ax == 0
            n_outer_val, n_inner_val = q**ax, q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]
            kw: dict[str, Any] = {
                "mats_1d": mats_sub,
                "pair_mat_id": pmids_ax[ax],
                "x_out": dst.reshape(mc, n_pairs_val, n_outer_val, q, n_inner_val),
                "x_in": (
                    cur.reshape(n_leaves_val, n_outer_val, q, n_inner_val)
                    if is_first
                    else cur.reshape(mc, n_pairs_val, n_outer_val, q, n_inner_val)
                ),
            }
            if is_first:
                kw["pair_sbox"] = sbox_arr
            last_evt = _launch_2d(
                lambda kind, iw, ow, _first=is_first: box_dmk_csr_sog_axis_schedule(
                    kind, iw, is_first=_first, outer_wg_size=ow
                ),
                queue,
                transform_kind,
                wg_size,
                n_inner_val,
                n_pairs_val,
                wait_for=events,
                checking_once=("pair_mat_id", "pair_sbox") if is_first else ("pair_mat_id",),
                **kw,
            )
            cur = dst
            events = [last_evt]

        last_evt = _launch_2d(
            box_dmk_csr_sog_reduce_schedule,
            queue,
            transform_kind,
            wg_size,
            n_q_val,
            n_leaves_val,
            wait_for=events,
            checking_once=("pair_ids", "pair_lev"),
            n_m=mc,
            pair_vals=cur.reshape(mc, n_pairs_val, n_q_val),
            lev_weights=lw_sub,
            pair_ids=Rows(pids_arr, offsets=starts_arr),
            pair_lev=Rows(plev_arr, offsets=starts_arr),
            x_out=out_arr.reshape(n_leaves_val, n_q_val),
            accumulate=bool(accumulate) or (m_start > 0),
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
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Accumulate heat-semigroup tail ``sum_{n=0}^{N} gamma_n * (Delta^n f)`` on device."""
    _, cla = _require_pyopencl()
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    d2_arr = ensure_contiguous_device(queue, d2_dev, wait_for=wait_for)
    ih2_arr = ensure_contiguous_device(queue, inv_h2_dev, wait_for=wait_for)
    gammas = [ensure_contiguous_device(queue, g, wait_for=wait_for) for g in tail_gammas_dev]

    dim, n_leaves_val, _, q, n_q_val, val_dtype = _validate_leaf_cube(f_arr)
    if d2_arr.shape != (q, q) or ih2_arr.shape != (n_leaves_val,):
        raise ValueError("d2_dev or inv_h2_dev shape mismatch")
    if not isinstance(u_leaf_dev, cla.Array) or not u_leaf_dev.flags.c_contiguous:
        raise ValueError("u_leaf_dev must be a C-contiguous pyopencl.array.Array")
    if u_leaf_dev.shape != f_arr.shape or np.dtype(u_leaf_dev.dtype) != val_dtype:
        raise ValueError("u_leaf_dev shape/dtype must match f_leaf_dev")

    events = collect_events(wait_for, f_arr, d2_arr, ih2_arr, u_leaf_dev, *gammas)
    if n_leaves_val == 0 or len(gammas) == 0:
        return _finish_empty_out(queue, u_leaf_dev, events, fill_zero=False)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    if len(gammas) == 1:
        evt = _launch_2d(
            box_dmk_scaled_add_schedule, queue, transform_kind, wg_size, n_q_val, n_leaves_val,
            wait_for=events, n_q=n_q_val, x_in=f_arr.reshape(n_leaves_val, n_q_val),
            gamma0=gammas[0], u_out=u_leaf_dev.reshape(n_leaves_val, n_q_val),
        )
        attach_event(u_leaf_dev, evt)
        return u_leaf_dev, evt

    buf_a = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)
    buf_b = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator) if len(gammas) > 2 else None
    cur = f_arr
    last_evt: cl.Event | None = None
    for step in range(1, len(gammas)):
        add_self = step == 1
        dst = buf_a if (step % 2 == 1) else buf_b
        assert dst is not None
        kw: dict[str, Any] = {
            "x_in": cur, "d2": d2_arr, "inv_h2": ih2_arr,
            "gamma_lap": gammas[step], "lap_out": dst, "u_out": u_leaf_dev,
        }
        if add_self:
            kw["gamma_self"] = gammas[0]
        last_evt = _launch_2d(
            lambda kind, iw, ow, _self=add_self: box_dmk_laplacian_schedule(
                dim, kind, iw, add_self=_self, outer_wg_size=ow
            ),
            queue, transform_kind, wg_size, q, n_leaves_val, wait_for=events, **kw,
        )
        cur = dst
        events = [last_evt]

    assert last_evt is not None
    attach_event(u_leaf_dev, last_evt)
    return u_leaf_dev, last_evt


def dmk_verify_uniform_leaf_axis(
    queue: cl.CommandQueue,
    src_ax_2d_dev: cla.Array,
    leaf_block_dev: cla.Array,
    perm0_dev: cla.Array,
    leaf_center_ax_dev: cla.Array,
    leaf_inv_half_ext_dev: cla.Array,
    ref_nodes_ax_dev: cla.Array,
    *,
    tol: float = 1e-6,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Verify on device that every leaf's *ax* coordinates match *perm0* within *tol*."""
    _, cla = _require_pyopencl()
    bad_counts_dev = cla.empty(queue, (int(leaf_block_dev.size),), dtype=np.int32)
    events = collect_events(
        wait_for, src_ax_2d_dev, leaf_block_dev, perm0_dev,
        leaf_center_ax_dev, leaf_inv_half_ext_dev, ref_nodes_ax_dev, bad_counts_dev,
    )
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_with_wg_fallback(
        dmk_verify_uniform_leaf_axis_schedule,
        queue, transform_kind, (wg_size,), (1,),
        wait_for=events, checking_once=("leaf_block", "perm0"),
        n_q=int(perm0_dev.size),
        src_ax_2d=src_ax_2d_dev, leaf_block=leaf_block_dev, perm0=perm0_dev,
        leaf_center_ax=leaf_center_ax_dev, leaf_inv_half_ext=leaf_inv_half_ext_dev,
        ref_nodes_ax=ref_nodes_ax_dev, bad_counts=bad_counts_dev, tol2=np.float64(tol * tol),
    )
    attach_event(bad_counts_dev, evt)
    return bad_counts_dev, evt


def dmk_fill_uniform_leaf_gather(
    queue: cl.CommandQueue,
    leaf_starts_dev: cla.Array,
    perm0_dev: cla.Array,
    *,
    idx_dtype: np.dtype | type = np.int32,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Fill ``(n_leaves, n_q)`` gather indices ``leaf_starts[b] + perm0[k]`` on device."""
    _, cla = _require_pyopencl()
    n_leaves_val, n_q_val = int(leaf_starts_dev.size), int(perm0_dev.size)
    out_dev = cla.empty(queue, (n_leaves_val, n_q_val), dtype=np.dtype(idx_dtype), allocator=allocator)
    events = collect_events(wait_for, leaf_starts_dev, perm0_dev, out_dev)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_2d(
        dmk_fill_uniform_leaf_gather_schedule, queue, transform_kind, wg_size,
        n_q_val, n_leaves_val, wait_for=events,
        n_q=n_q_val,
        leaf_starts=leaf_starts_dev, perm0=perm0_dev, gather_idx=out_dev,
    )
    attach_event(out_dev, evt)
    return out_dev, evt


def dmk_fill_contiguous_leaf_weights(
    queue: cl.CommandQueue,
    dfs_leaf_scales_dev: cla.Array,
    w_raw_order_dev: cla.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Fill contiguous 1D tree-order leaf quadrature weights directly on device."""
    _, cla = _require_pyopencl()
    n_leaves_val, n_q_val = int(dfs_leaf_scales_dev.size), int(w_raw_order_dev.size)
    out_flat = cla.empty(
        queue, (n_leaves_val * n_q_val,), dtype=np.dtype(dfs_leaf_scales_dev.dtype), allocator=allocator
    )
    events = collect_events(wait_for, dfs_leaf_scales_dev, w_raw_order_dev, out_flat)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_2d(
        dmk_fill_contiguous_leaf_weights_schedule, queue, transform_kind, wg_size,
        n_q_val, n_leaves_val, wait_for=events,
        n_q=n_q_val,
        dfs_leaf_scales=dfs_leaf_scales_dev, w_raw_order=w_raw_order_dev,
        out_weights_2d=out_flat.reshape(n_leaves_val, n_q_val),
    )
    attach_event(out_flat, evt)
    return out_flat, evt


def pw_colleague_translate_batch(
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
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate batched multi-RHS CSR colleague plane-wave translation on device."""
    _, cla = _require_pyopencl()
    src_arr, sym_arr, dim, n_rhs_val, _, n_out_val, pw_shape, n_k = _validate_pw_src_sym_batch(
        queue, src_pw_dev, symbol_dev, wait_for
    )
    starts_arr = ensure_contiguous_device(queue, csr_starts_dev, wait_for=wait_for)
    sbox_arr = ensure_contiguous_device(queue, pair_sbox_dev, wait_for=wait_for)
    if starts_arr.ndim != 1 or starts_arr.size < 1:
        raise ValueError(f"csr_starts_dev must be 1D with length >= 1, got {starts_arr.shape}")
    n_tgt_boxes = int(starts_arr.size) - 1

    if isinstance(shifts_1d_dev, (cla.Array, np.ndarray)):
        shifts_stacked = ensure_contiguous_device(queue, shifts_1d_dev, wait_for=wait_for)
        if shifts_stacked.ndim != 3 or int(shifts_stacked.shape[0]) != dim:
            raise ValueError(
                f"stacked shifts_1d_dev must have shape (dim={dim}, n_codes, n_pw), got {shifts_stacked.shape}"
            )
        shift_list = [shifts_stacked[a] for a in range(dim)]
    else:
        shift_list = [ensure_contiguous_device(queue, s, wait_for=wait_for) for s in shifts_1d_dev]
        if len(shift_list) != dim:
            raise ValueError(f"expected {dim} shift tables, got {len(shift_list)}")

    shift_dtype = np.dtype(shift_list[0].dtype)
    for ax, sh in enumerate(shift_list):
        if sh.ndim != 2 or int(sh.shape[1]) != pw_shape[ax]:
            raise ValueError(
                f"shift table for axis {ax} has shape {sh.shape}, expected (*, {pw_shape[ax]})"
            )
        if np.dtype(sh.dtype) != shift_dtype:
            raise ValueError("all per-axis shift tables must have identical dtype")

    n_pairs_val = int(sbox_arr.size)
    sids_1d, sid_events = _prepare_pair_shift_ids(
        queue, pair_shift_ids_dev, dim=dim, n_pairs_val=n_pairs_val, wait_for=wait_for
    )
    out_dtype = np.result_type(src_arr.dtype, sym_arr.dtype, shift_dtype)
    out_arr = _resolve_out_buffer(
        queue,
        out_pw_dev,
        (n_tgt_boxes, n_rhs_val, n_out_val, *pw_shape),
        out_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_pw_dev",
    )
    assert out_arr is not None

    events = collect_events(
        sid_events, src_arr, sym_arr, starts_arr, sbox_arr, out_arr, *shift_list, *sids_1d
    )
    if n_tgt_boxes == 0 or n_rhs_val == 0 or n_k == 0 or n_out_val == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=False)
    if n_pairs_val == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=not accumulate)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    check_args = ("pair_sbox", *(f"pair_sid{a}" for a in range(dim)))
    kwargs: dict[str, Any] = {
        "src_pw": src_arr,
        "symbol": sym_arr,
        "pair_sbox": Rows(sbox_arr, offsets=starts_arr),
        "out_pw": out_arr,
        "accumulate": bool(accumulate),
        **{f"shift{a}": shift_list[a] for a in range(dim)},
        **{f"pair_sid{a}": Rows(sids_1d[a], offsets=starts_arr) for a in range(dim)},
    }
    evt = _launch_2d(
        lambda kind, iw, ow: pw_colleague_translate_batch_schedule(dim, kind, iw, ow),
        queue,
        transform_kind,
        wg_size,
        pw_shape[-1],
        n_tgt_boxes,
        wait_for=events,
        checking_once=check_args,
        **kwargs,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def pw_directional_colleague_translate_batch(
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
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Batched multi-RHS factored 1D directional plane-wave colleague translation."""
    _, cla = _require_pyopencl()
    src_arr, sym_arr, dim, n_rhs_val, n_in_val, n_out_val, pw_shape, n_k = (
        _validate_pw_src_sym_batch(queue, src_pw_dev, symbol_dev, wait_for)
    )
    n_in_b = int(src_arr.shape[0])
    if n_in_val < 1 or n_out_val < 1:
        raise ValueError(
            f"pw_directional_colleague_translate_batch requires positive channel counts; "
            f"got n_in={n_in_val}, n_out={n_out_val}"
        )

    if inner_slice is not None:
        inner_offset, n_out_b = int(inner_slice[0]), int(inner_slice[1])
        if inner_offset < 0 or n_out_b < 0 or inner_offset + n_out_b > n_in_b:
            raise ValueError(f"inner_slice={inner_slice!r} out of range for n_in_boxes={n_in_b}")
    else:
        inner_offset, n_out_b = 0, n_in_b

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

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    nb_m_safe, has_m, ev_m = _prepare_directional_neighbors(
        queue, nbr_minus_dev, has_minus_dev, dim=dim, n_boxes_val=n_out_b,
        transform_kind=transform_kind, wg_size=wg_size, wait_for=wait_for, allocator=allocator,
    )
    nb_p_safe, has_p, ev_p = _prepare_directional_neighbors(
        queue, nbr_plus_dev, has_plus_dev, dim=dim, n_boxes_val=n_out_b,
        transform_kind=transform_kind, wg_size=wg_size, wait_for=wait_for, allocator=allocator,
    )

    nbr_self_0: cla.Array | None = None
    if inner_slice is not None:
        if nbr_self_0_dev is not None:
            nbr_self_0 = ensure_contiguous_device(queue, nbr_self_0_dev, wait_for=wait_for)
            if nbr_self_0.shape != (n_out_b,):
                raise ValueError(f"nbr_self_0_dev shape {nbr_self_0.shape} != ({n_out_b},)")
        else:
            nbr_self_0 = cla.to_device(
                queue, np.arange(inner_offset, inner_offset + n_out_b, dtype=np.int32), allocator=allocator
            )

    expected_out_shape = (n_out_b, n_rhs_val, n_out_val, *pw_shape)
    out_dtype = np.result_type(src_arr.dtype, sym_arr.dtype, shift_dtype)
    out_arr = _resolve_out_buffer(
        queue,
        out_pw_dev,
        expected_out_shape,
        out_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_pw_dev",
        alias_arrays=(
            sym_arr, *sh_m, *sh_p, *nb_m_safe, *nb_p_safe, *has_m, *has_p,
            *nbr_minus_dev, *nbr_plus_dev,
        ),
        allocate_now=False,
    )

    events = collect_events(
        [*ev_m, *ev_p], src_arr, sym_arr, out_arr, nbr_self_0,
        *sh_m, *sh_p, *nb_m_safe, *nb_p_safe, *has_m, *has_p,
    )
    if n_out_b == 0 or n_rhs_val == 0 or n_k == 0:
        if out_arr is None:
            out_arr = cla.empty(queue, expected_out_shape, dtype=out_dtype, allocator=allocator)
        return _finish_empty_out(queue, out_arr, events, fill_zero=False)

    cur = src_arr
    mid_dtype = np.result_type(src_arr.dtype, shift_dtype)
    for ax in range(dim - 1):
        n_outer_val = int(math.prod(pw_shape[:ax])) if ax > 0 else 1
        n_ax_val = pw_shape[ax]
        n_inner_val = int(math.prod(pw_shape[ax + 1 :]))
        n_ch_outer_val = n_rhs_val * n_in_val * n_outer_val
        use_slice = ax == 0 and inner_slice is not None
        nxt = cla.empty(queue, (n_out_b, n_rhs_val, n_in_val, *pw_shape), dtype=mid_dtype, allocator=allocator)
        in_boxes = n_in_b if use_slice else n_out_b
        kw: dict[str, Any] = {
            "pw_in": cur.reshape(in_boxes, n_ch_outer_val, n_ax_val, n_inner_val),
            "pw_out": nxt.reshape(n_out_b, n_ch_outer_val, n_ax_val, n_inner_val),
            "shift_minus": sh_m[ax],
            "shift_plus": sh_p[ax],
            "nbr_minus": nb_m_safe[ax],
            "has_minus": has_m[ax],
            "nbr_plus": nb_p_safe[ax],
            "has_plus": has_p[ax],
        }
        if use_slice:
            assert nbr_self_0 is not None
            kw["nbr_self"] = nbr_self_0
        evt = _launch_2d(
            pw_axis_shift_slice_schedule if use_slice else pw_axis_shift_schedule,
            queue,
            transform_kind,
            wg_size,
            n_inner_val,
            n_out_b,
            wait_for=events,
            checking_once=("nbr_self", "nbr_minus", "nbr_plus") if use_slice else ("nbr_minus", "nbr_plus"),
            **kw,
        )
        cur = nxt
        events = [evt]

    if out_arr is None:
        out_arr = cla.empty(queue, expected_out_shape, dtype=out_dtype, allocator=allocator)
    last_ax = dim - 1
    n_outer_last, n_ax_last = int(math.prod(pw_shape[:-1])), pw_shape[last_ax]
    evt = _launch_2d(
        pw_axis_shift_symbol_batch_schedule,
        queue,
        transform_kind,
        wg_size,
        n_ax_last,
        n_out_b,
        wait_for=events,
        checking_once=("nbr_minus", "nbr_plus"),
        pw_in=cur.reshape(n_out_b, n_rhs_val, n_in_val, n_outer_last, n_ax_last),
        symbol=sym_arr.reshape(n_out_val, n_in_val, n_outer_last, n_ax_last),
        pw_out=out_arr.reshape(n_out_b, n_rhs_val, n_out_val, n_outer_last, n_ax_last),
        shift_minus=sh_m[last_ax],
        shift_plus=sh_p[last_ax],
        nbr_minus=nb_m_safe[last_ax],
        has_minus=has_m[last_ax],
        nbr_plus=nb_p_safe[last_ax],
        has_plus=has_p[last_ax],
        accumulate=bool(accumulate),
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def box_dmk_sog_self_batch(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    a0_dev: cla.Array | np.ndarray,
    c_weights_dev: cla.Array | np.ndarray,
    *,
    out_leaf_dev: cla.Array | None = None,
    accumulate: bool = False,
    max_batch_bytes: int = 128 << 20,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate batched multi-RHS self-only Box-DMK SOG on ``(n_leaves, n_rhs, *q_shape)``."""
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    _, n_leaves_val, n_rhs_val, q_shape, _, _, val_dtype = _validate_leaf_cube_batch(f_arr)
    out_arr = _resolve_out_buffer(
        queue,
        out_leaf_dev,
        f_arr.shape,
        val_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_leaf_dev",
        check_dtype=True,
        alias_arrays=(f_arr,),
    )
    assert out_arr is not None
    if n_leaves_val == 0 or n_rhs_val == 0:
        return _finish_empty_out(
            queue, out_arr, collect_events(wait_for, f_arr, out_arr), fill_zero=False
        )
    _, evt = box_dmk_sog_self(
        queue,
        f_arr.reshape(n_leaves_val * n_rhs_val, *q_shape),
        a0_dev,
        c_weights_dev,
        out_leaf_dev=out_arr.reshape(n_leaves_val * n_rhs_val, *q_shape),
        accumulate=accumulate,
        max_batch_bytes=max_batch_bytes,
        transform=transform,
        wait_for=wait_for,
        allocator=allocator,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


def box_dmk_directional_sog_batch(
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
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate batched multi-RHS directional Box-DMK SOG on ``(n_leaves, n_rhs, *q_shape)``."""
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    a0_arr = ensure_contiguous_device(queue, a0_dev, wait_for=wait_for)
    am_arr = ensure_contiguous_device(queue, am_dev, wait_for=wait_for)
    ap_arr = ensure_contiguous_device(queue, ap_dev, wait_for=wait_for)
    cw_arr = ensure_contiguous_device(queue, c_weights_dev, wait_for=wait_for)

    dim, n_leaves_val, n_rhs_val, q_shape, q, n_q_val, val_dtype = _validate_leaf_cube_batch(f_arr)
    if a0_arr.ndim != 3 or a0_arr.shape[1:] != (q, q):
        raise ValueError(f"a0_dev must have shape (M, {q}, {q}), got {a0_arr.shape}")
    n_m_val = int(a0_arr.shape[0])
    if am_arr.shape != (n_m_val, q, q) or ap_arr.shape != (n_m_val, q, q):
        raise ValueError("a0_dev, am_dev, and ap_dev must share shape (M, q, q)")
    if cw_arr.shape != (n_m_val,):
        raise ValueError(f"c_weights_dev must have shape ({n_m_val},), got {cw_arr.shape}")
    if any(np.dtype(a.dtype) != val_dtype for a in (a0_arr, am_arr, ap_arr, cw_arr)):
        raise ValueError("all floating-point inputs to box_dmk_directional_sog_batch must share dtype")

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    nb_m_safe, has_m, ev_m = _prepare_directional_neighbors(
        queue, nbr_minus_dev, has_minus_dev, dim=dim, n_boxes_val=n_leaves_val,
        transform_kind=transform_kind, wg_size=wg_size, wait_for=wait_for, allocator=allocator,
    )
    nb_p_safe, has_p, ev_p = _prepare_directional_neighbors(
        queue, nbr_plus_dev, has_plus_dev, dim=dim, n_boxes_val=n_leaves_val,
        transform_kind=transform_kind, wg_size=wg_size, wait_for=wait_for, allocator=allocator,
    )
    out_arr = _resolve_out_buffer(
        queue,
        out_leaf_dev,
        f_arr.shape,
        val_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_leaf_dev",
        check_dtype=True,
        alias_arrays=(
            f_arr, a0_arr, am_arr, ap_arr, cw_arr,
            *nb_m_safe, *nb_p_safe, *has_m, *has_p, *nbr_minus_dev, *nbr_plus_dev,
        ),
    )
    assert out_arr is not None

    events = collect_events(
        [*ev_m, *ev_p], f_arr, a0_arr, am_arr, ap_arr, cw_arr, out_arr,
        *nb_m_safe, *nb_p_safe, *has_m, *has_p,
    )
    if n_leaves_val == 0 or n_rhs_val == 0 or n_m_val == 0:
        return _finish_empty_out(
            queue, out_arr, events, fill_zero=not accumulate and n_leaves_val > 0 and n_rhs_val > 0
        )

    return _run_chunked_sog_sweeps(
        queue, f_arr, a0_arr, cw_arr, out_arr,
        dim=dim, n_leaves_val=n_leaves_val, q_shape=q_shape, q=q, n_q_val=n_q_val,
        n_m_val=n_m_val, val_dtype=val_dtype, accumulate=accumulate,
        max_batch_bytes=max_batch_bytes, transform_kind=transform_kind, wg_size=wg_size,
        events=events, allocator=allocator, n_rhs_val=n_rhs_val,
        am_arr=am_arr, ap_arr=ap_arr,
        nb_m_safe=nb_m_safe, has_m=has_m, nb_p_safe=nb_p_safe, has_p=has_p,
    )


def box_dmk_csr_sog_batch(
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
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Evaluate batched multi-RHS adaptive 2:1 CSR Box-DMK SOG on ``(n_leaves, n_rhs, *q_shape)``."""
    _, cla = _require_pyopencl()
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    mats_arr = ensure_contiguous_device(queue, mats_1d_dev, wait_for=wait_for)
    lw_arr = ensure_contiguous_device(queue, lev_weights_dev, wait_for=wait_for)
    starts_arr = ensure_contiguous_device(queue, csr_starts_dev, wait_for=wait_for)
    sbox_arr = ensure_contiguous_device(queue, pair_sbox_dev, wait_for=wait_for)
    plev_arr = ensure_contiguous_device(queue, pair_lev_dev, wait_for=wait_for)
    pmids_arr = ensure_contiguous_device(queue, pair_mat_ids_dev, wait_for=wait_for)

    dim, n_leaves_val, n_rhs_val, q_shape, q, n_q_val, val_dtype = _validate_leaf_cube_batch(f_arr)
    if mats_arr.ndim != 4 or mats_arr.shape[2:] != (q, q):
        raise ValueError(f"mats_1d_dev must have shape (M, n_cases, {q}, {q}), got {mats_arr.shape}")
    n_m_val = int(mats_arr.shape[0])
    if lw_arr.ndim != 2 or int(lw_arr.shape[0]) != n_m_val:
        raise ValueError(f"lev_weights_dev must have shape ({n_m_val}, n_levs), got {lw_arr.shape}")
    if starts_arr.shape != (n_leaves_val + 1,):
        raise ValueError(f"csr_starts_dev must have shape ({n_leaves_val + 1},), got {starts_arr.shape}")
    n_pairs_val = int(sbox_arr.shape[0])
    if plev_arr.shape != (n_pairs_val,) or pmids_arr.shape != (dim, n_pairs_val):
        raise ValueError(
            f"pair_lev_dev ({plev_arr.shape}) or pair_mat_ids_dev ({pmids_arr.shape}) "
            f"incompatible with dim={dim}, n_pairs={n_pairs_val}"
        )
    if np.dtype(mats_arr.dtype) != val_dtype or np.dtype(lw_arr.dtype) != val_dtype:
        raise ValueError("floating-point inputs to box_dmk_csr_sog_batch must share dtype")

    out_arr = _resolve_out_buffer(
        queue,
        out_leaf_dev,
        f_arr.shape,
        val_dtype,
        accumulate=accumulate,
        allocator=allocator,
        name="out_leaf_dev",
        check_dtype=True,
        alias_arrays=(f_arr, mats_arr, lw_arr, starts_arr, sbox_arr, plev_arr, pmids_arr),
    )
    assert out_arr is not None
    events = collect_events(
        wait_for, f_arr, mats_arr, lw_arr, starts_arr, sbox_arr, plev_arr, pmids_arr, out_arr
    )
    if n_leaves_val == 0 or n_rhs_val == 0 or n_pairs_val == 0 or n_m_val == 0:
        return _finish_empty_out(
            queue, out_arr, events, fill_zero=not accumulate and n_leaves_val > 0 and n_rhs_val > 0
        )

    if pair_ids_dev is not None:
        pids_arr = ensure_contiguous_device(queue, pair_ids_dev, wait_for=wait_for)
        if pids_arr.shape != (n_pairs_val,):
            raise ValueError(f"pair_ids_dev must have shape ({n_pairs_val},), got {pids_arr.shape}")
    else:
        pids_arr = cla.arange(queue, n_pairs_val, dtype=np.int32)
    events = collect_events(events, pids_arr)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    bytes_per_m = max(1, n_pairs_val * n_rhs_val * n_q_val * val_dtype.itemsize)
    m_chunk = max(1, min(n_m_val, max(1, int(max_batch_bytes) // (2 * bytes_per_m))))
    buf_a = cla.empty(queue, (m_chunk, n_pairs_val, n_rhs_val, *q_shape), dtype=val_dtype, allocator=allocator)
    buf_b = cla.empty(queue, (m_chunk, n_pairs_val, n_rhs_val, *q_shape), dtype=val_dtype, allocator=allocator)
    pmids_ax = [pmids_arr[ax] for ax in range(dim)]

    last_evt: cl.Event | None = None
    for m_start in range(0, n_m_val, m_chunk):
        m_end = min(n_m_val, m_start + m_chunk)
        mc = m_end - m_start
        mats_sub, lw_sub = mats_arr[m_start:m_end], lw_arr[m_start:m_end]
        cur: cla.Array = f_arr

        for ax in range(dim):
            is_first = ax == 0
            n_outer_val, n_inner_val = n_rhs_val * (q**ax), q ** (dim - 1 - ax)
            dst = (buf_a if ax % 2 == 0 else buf_b)[:mc]
            kw: dict[str, Any] = {
                "mats_1d": mats_sub,
                "pair_mat_id": pmids_ax[ax],
                "x_out": dst.reshape(mc, n_pairs_val, n_outer_val, q, n_inner_val),
                "x_in": (
                    cur.reshape(n_leaves_val, n_outer_val, q, n_inner_val)
                    if is_first
                    else cur.reshape(mc, n_pairs_val, n_outer_val, q, n_inner_val)
                ),
            }
            if is_first:
                kw["pair_sbox"] = sbox_arr
            last_evt = _launch_2d(
                lambda kind, iw, ow, _first=is_first: box_dmk_csr_sog_axis_schedule(
                    kind, iw, is_first=_first, outer_wg_size=ow
                ),
                queue,
                transform_kind,
                wg_size,
                n_inner_val,
                n_pairs_val,
                wait_for=events,
                checking_once=("pair_mat_id", "pair_sbox") if is_first else ("pair_mat_id",),
                **kw,
            )
            cur = dst
            events = [last_evt]

        last_evt = _launch_2d(
            box_dmk_csr_sog_reduce_schedule,
            queue,
            transform_kind,
            wg_size,
            n_rhs_val * n_q_val,
            n_leaves_val,
            wait_for=events,
            checking_once=("pair_ids", "pair_lev"),
            n_m=mc,
            pair_vals=cur.reshape(mc, n_pairs_val, n_rhs_val * n_q_val),
            lev_weights=lw_sub,
            pair_ids=Rows(pids_arr, offsets=starts_arr),
            pair_lev=Rows(plev_arr, offsets=starts_arr),
            x_out=out_arr.reshape(n_leaves_val, n_rhs_val * n_q_val),
            accumulate=bool(accumulate) or (m_start > 0),
        )
        events = [last_evt]

    assert last_evt is not None
    attach_event(out_arr, last_evt)
    return out_arr, last_evt


def box_dmk_apply_laplacian_tail_batch(
    queue: cl.CommandQueue,
    f_leaf_dev: cla.Array | np.ndarray,
    d2_dev: cla.Array | np.ndarray,
    inv_h2_dev: cla.Array | np.ndarray,
    tail_gammas_dev: Sequence[cla.Array | np.ndarray],
    u_leaf_dev: cla.Array,
    *,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Accumulate batched multi-RHS heat-semigroup tail on ``(n_leaves, n_rhs, *q_shape)``."""
    _, cla = _require_pyopencl()
    f_arr = ensure_contiguous_device(queue, f_leaf_dev, wait_for=wait_for)
    d2_arr = ensure_contiguous_device(queue, d2_dev, wait_for=wait_for)
    ih2_arr = ensure_contiguous_device(queue, inv_h2_dev, wait_for=wait_for)
    gammas = [ensure_contiguous_device(queue, g, wait_for=wait_for) for g in tail_gammas_dev]

    dim, n_leaves_val, n_rhs_val, _, q, n_q_val, val_dtype = _validate_leaf_cube_batch(f_arr)
    if d2_arr.shape != (q, q) or ih2_arr.shape != (n_leaves_val,):
        raise ValueError("d2_dev or inv_h2_dev shape mismatch")
    if not isinstance(u_leaf_dev, cla.Array) or not u_leaf_dev.flags.c_contiguous:
        raise ValueError("u_leaf_dev must be a C-contiguous pyopencl.array.Array")
    if u_leaf_dev.shape != f_arr.shape or np.dtype(u_leaf_dev.dtype) != val_dtype:
        raise ValueError("u_leaf_dev shape/dtype must match f_leaf_dev")

    events = collect_events(wait_for, f_arr, d2_arr, ih2_arr, u_leaf_dev, *gammas)
    if n_leaves_val == 0 or n_rhs_val == 0 or len(gammas) == 0:
        return _finish_empty_out(queue, u_leaf_dev, events, fill_zero=False)

    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    if len(gammas) == 1:
        evt = _launch_2d(
            box_dmk_scaled_add_batch_schedule,
            queue,
            transform_kind,
            wg_size,
            n_q_val,
            n_leaves_val,
            wait_for=events,
            x_in=f_arr.reshape(n_leaves_val, n_rhs_val, n_q_val),
            gamma0=gammas[0],
            u_out=u_leaf_dev.reshape(n_leaves_val, n_rhs_val, n_q_val),
        )
        attach_event(u_leaf_dev, evt)
        return u_leaf_dev, evt

    buf_a = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator)
    buf_b = cla.empty(queue, f_arr.shape, dtype=val_dtype, allocator=allocator) if len(gammas) > 2 else None
    cur = f_arr
    last_evt: cl.Event | None = None
    for step in range(1, len(gammas)):
        add_self = step == 1
        dst = buf_a if (step % 2 == 1) else buf_b
        assert dst is not None
        kw_lap: dict[str, Any] = {
            "x_in": cur,
            "d2": d2_arr,
            "inv_h2": ih2_arr,
            "gamma_lap": gammas[step],
            "lap_out": dst,
            "u_out": u_leaf_dev,
        }
        if add_self:
            kw_lap["gamma_self"] = gammas[0]
        last_evt = _launch_2d(
            lambda kind, iw, ow, _self=add_self: box_dmk_laplacian_batch_schedule(
                dim, kind, iw, add_self=_self, outer_wg_size=ow
            ),
            queue,
            transform_kind,
            wg_size,
            q,
            n_leaves_val,
            wait_for=events,
            **kw_lap,
        )
        cur = dst
        events = [last_evt]

    assert last_evt is not None
    attach_event(u_leaf_dev, last_evt)
    return u_leaf_dev, last_evt


def dmk_permute_channels(
    queue: cl.CommandQueue,
    src_dev: cla.Array,
    perm_dev: cla.Array,
    *,
    out_dev: cla.Array | None = None,
    transform: str = "auto",
    wait_for: Sequence[cl.Event] | None = None,
    allocator: Any | None = None,
) -> tuple[cla.Array, cl.Event]:
    """Permute ``(n_ch, n_pts)`` along axis 1 on device in one launch."""
    _, cla = _require_pyopencl()
    src_arr = ensure_contiguous_device(queue, src_dev, wait_for=wait_for)
    perm_arr = ensure_contiguous_device(queue, perm_dev, wait_for=wait_for)
    if src_arr.ndim != 2 or perm_arr.ndim != 1 or int(src_arr.shape[1]) != int(perm_arr.shape[0]):
        raise ValueError(
            f"src_dev shape {src_arr.shape} incompatible with perm_dev shape {perm_arr.shape}"
        )
    out_arr = (
        out_dev
        if out_dev is not None
        else cla.empty(queue, src_arr.shape, dtype=src_arr.dtype, allocator=allocator)
    )
    events = collect_events(wait_for, src_arr, perm_arr, out_arr)
    if src_arr.size == 0:
        return _finish_empty_out(queue, out_arr, events, fill_zero=False)
    transform_kind, wg_size = resolve_transform_kind(queue, transform)
    evt = _launch_with_wg_fallback(
        dmk_permute_channels_schedule,
        queue,
        transform_kind,
        (wg_size,),
        (1,),
        wait_for=events,
        checking_once=("perm",),
        src=src_arr,
        perm=perm_arr,
        out=out_arr,
    )
    attach_event(out_arr, evt)
    return out_arr, evt


# }}}


__all__ = [
    "box_dmk_apply_laplacian_tail",
    "box_dmk_apply_laplacian_tail_batch",
    "box_dmk_csr_sog",
    "box_dmk_csr_sog_axis_first_kernel",
    "box_dmk_csr_sog_axis_mid_kernel",
    "box_dmk_csr_sog_axis_schedule",
    "box_dmk_csr_sog_batch",
    "box_dmk_csr_sog_reduce_kernel",
    "box_dmk_csr_sog_reduce_schedule",
    "box_dmk_directional_sog",
    "box_dmk_directional_sog_batch",
    "box_dmk_laplacian_2d_batch_self_kernel",
    "box_dmk_laplacian_2d_batch_step_kernel",
    "box_dmk_laplacian_2d_self_kernel",
    "box_dmk_laplacian_2d_step_kernel",
    "box_dmk_laplacian_3d_batch_self_kernel",
    "box_dmk_laplacian_3d_batch_step_kernel",
    "box_dmk_laplacian_3d_self_kernel",
    "box_dmk_laplacian_3d_step_kernel",
    "box_dmk_laplacian_batch_schedule",
    "box_dmk_laplacian_schedule",
    "box_dmk_scaled_add_batch_kernel",
    "box_dmk_scaled_add_batch_schedule",
    "box_dmk_scaled_add_kernel",
    "box_dmk_scaled_add_schedule",
    "box_dmk_sog_reduce_kernel",
    "box_dmk_sog_reduce_schedule",
    "box_dmk_sog_self",
    "box_dmk_sog_self_2d_fused_kernel",
    "box_dmk_sog_self_3d_fused_kernel",
    "box_dmk_sog_self_batch",
    "box_dmk_sog_self_fused_schedule",
    "box_dmk_sog_self_reduce_kernel",
    "box_dmk_sog_self_reduce_schedule",
    "box_dmk_sog_self_sweep_first_kernel",
    "box_dmk_sog_self_sweep_mid_kernel",
    "box_dmk_sog_self_sweep_schedule",
    "box_dmk_sog_sweep_first_kernel",
    "box_dmk_sog_sweep_mid_kernel",
    "box_dmk_sog_sweep_schedule",
    "contract_axis",
    "dmk_fill_contiguous_leaf_weights",
    "dmk_fill_contiguous_leaf_weights_kernel",
    "dmk_fill_contiguous_leaf_weights_schedule",
    "dmk_fill_uniform_leaf_gather",
    "dmk_fill_uniform_leaf_gather_kernel",
    "dmk_fill_uniform_leaf_gather_schedule",
    "dmk_permute_channels",
    "dmk_permute_channels_kernel",
    "dmk_permute_channels_schedule",
    "dmk_verify_uniform_leaf_axis",
    "dmk_verify_uniform_leaf_axis_kernel",
    "dmk_verify_uniform_leaf_axis_schedule",
    "gather_boxes",
    "gather_leaf_particles",
    "pw_axis_shift_kernel",
    "pw_axis_shift_schedule",
    "pw_axis_shift_slice_kernel",
    "pw_axis_shift_slice_schedule",
    "pw_axis_shift_symbol_batch_kernel",
    "pw_axis_shift_symbol_batch_schedule",
    "pw_axis_shift_symbol_kernel",
    "pw_axis_shift_symbol_schedule",
    "pw_colleague_translate",
    "pw_colleague_translate_2d_batch_kernel",
    "pw_colleague_translate_2d_kernel",
    "pw_colleague_translate_3d_batch_kernel",
    "pw_colleague_translate_3d_kernel",
    "pw_colleague_translate_batch",
    "pw_colleague_translate_batch_schedule",
    "pw_colleague_translate_schedule",
    "pw_directional_colleague_translate",
    "pw_directional_colleague_translate_batch",
    "resolve_transform_kind",
    "scale_sog_mats_kernel",
    "scale_sog_mats_schedule",
    "scatter_add_leaf_particles",
    "scatter_boxes",
    "split_neighbor_sentinels",
    "split_optional_index_kernel",
    "split_optional_index_schedule",
    "tensor_contract_nd",
]
