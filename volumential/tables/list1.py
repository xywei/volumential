# SPDX-License-Identifier: MIT
"""Portable device-resident Loopty canonical-orbit evaluator for List 1 tables.

Instead of decoding symmetry orbits inside a per-element scalar loop or
copying arrays back to host CPU BLAS, this module:

1. Unpacks only the distinct canonical case orbits (typically 4--14 in 3D,
   6--9 in 2D) into compact ``(n_tables * n_orbits, N_q, N_q)`` device matrices
   once per cached table payload.
2. Pre-encodes target-centric CSR neighbor metadata ``(sbox, mat_id, case_id,
   scale)`` sorted by ``(mat_id, case_id)`` per target box once per traversal
   layout and uploads it to the OpenCL device.
3. Executes List 1 entirely on device via top-level polymorphic ``loopty 0.11``
   ``loopty.kernel`` definitions (plus optional rank-1 2D Laplace
   logarithmic displacement and exterior-normalizer passes):

   - **CPU transform** (``ti -> g.0``): stages per-pair gathered source modes
     in a private length-``n_q`` register/L1 window ``x_s_window[n_q]``.
   - **GPU transform** (``bi -> g.0, l.0``): cooperative ``__local``-staged
     kernel (``list1_canon_local_gpu``) reading unit-stride ``canon_mats[mat, s, t]``
     rows across warp lanes, loading each neighbor's source modes once per
     work-group instead of ``n_q`` times, with automatic fallback to count-free
     ``Ragged("pairs")`` CSR when ``n_q`` exceeds the device ``__local`` memory
     budget.
"""

from __future__ import annotations

import math
import weakref
from dataclasses import dataclass, field
from functools import lru_cache
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import pyopencl as cl
import pyopencl.array as cla
from volumential._runtime.device import (
    _array_layout_cache_token,
    choose_gpu_2d_wg,
    collect_events,
    resolve_transform_kind,
    to_host,
)
from volumential._runtime.schedule import (
    iter_csr_degree_buckets,
    next_pow2_at_least,
    parallel_2d,
    specialize_schedule,
)
from volumential.kernels.symmetry import (
    CASE_ENCODING_BIAS_DEFAULT,
    _extract_symmetry_source_direction,
    check_single_table_source_levels,
    get_kernel_scaling_policy,
    scaling_power_and_log_flag,
    warn_case_encoding_drift,
)
from volumential.mesh.meshgen import (
    _compute_box_local_ids,
    _validate_table_box_particle_layout_cached,
)
from volumential.tables.table import (
    NearFieldInteractionTable,
    _normalize_table_list,
    _table_data_fingerprint,
    _unpack_raw_orbit_matrices,
)
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Nat,
    Ragged,
    Real,
    Rows,
    Schedule,
    Scratch,
    dims,
    kernel,
    reduce_sum,
    scratch,
)

from volumential._runtime.tensor_ops import pack_int_to_inexact


T_coef = DType("T_coef", default=Real, kind="inexact")
T_mat = DType("T_mat", default=Real, kind="inexact")
T_res = DType("T_res", default=Real, kind="inexact")
T_work = DType("T_work", default=Real, kind="inexact")

(
    n_pts,
    n_active_boxes,
    n_q,
    n_tboxes,
    n_tables,
    n_mats,
    n_cases,
    n_b,
    max_pairs,
    pairs,
) = dims(
    "n_pts n_active_boxes n_q n_tboxes n_tables n_mats n_cases n_b max_pairs pairs"
)


# {{{ Top-level loopty @kernel definitions & checked OpenCL schedules


@kernel
def list1_box_disp_mass(
    mode_coefs: Arr[Fin[n_pts], T_coef],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    mode_nmlz0: Arr[Fin[n_q], T_mat],
    disp_source_factor: Arr[Fin[n_active_boxes], np.float64],
    box_disp_mass: Arr[Fin[n_active_boxes], T_work],
):
    """Compute per-box 2D Laplace rank-1 displacement masses."""
    for b in box_disp_mass.dom:
        box_disp_mass[b] = disp_source_factor[b] * reduce_sum(
            mode_coefs[box_gather_idx[b, m]] * mode_nmlz0[m]
            for m in mode_nmlz0.dom
        )


@kernel
def list1_zero_targets(
    result: Arr[Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
):
    """Zero target quadrature slots prior to staged List 1 accumulation."""
    for ti in target_gather_idx.dom:
        for t in target_gather_idx.dom[ti]:
            result[target_gather_idx[ti, t]] = 0.0


@kernel
def list1_add_disp(
    result: Arr[Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    box_disp_mass: Arr[Fin[n_active_boxes], T_work],
    *,
    accumulate: Const[bool] = True,
):
    """Accumulate (or write) 2D Laplace rank-1 displacement sums into target slots."""
    for ti in target_gather_idx.dom:
        for t in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, t]] += reduce_sum(
                    box_disp_mass[pair_sbox[ti, p_d]]
                    for p_d in pair_sbox.dom[ti]
                )
            else:
                result[target_gather_idx[ti, t]] = reduce_sum(
                    box_disp_mass[pair_sbox[ti, p_d]]
                    for p_d in pair_sbox.dom[ti]
                )


@kernel
def list1_add_ext(
    mode_coefs: Arr[Fin[n_pts], T_coef],
    result: Arr[Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    ext_nmlz: Arr[Fin[n_tables], Fin[n_q], T_mat],
    target_ext_table_lev: Arr[Fin[n_tboxes], Fin[n_tables]],
    target_ext_scale: Arr[Fin[n_tboxes], np.float64],
    *,
    accumulate: Const[bool] = True,
):
    """Accumulate (or write) exterior normalizer contributions into target slots."""
    for ti in target_gather_idx.dom:
        for t in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, t]] += (
                    mode_coefs[target_gather_idx[ti, t]]
                    * ext_nmlz[target_ext_table_lev[ti], t]
                    * target_ext_scale[ti]
                )
            else:
                result[target_gather_idx[ti, t]] = (
                    mode_coefs[target_gather_idx[ti, t]]
                    * ext_nmlz[target_ext_table_lev[ti], t]
                    * target_ext_scale[ti]
                )


@kernel
def list1_canon_csr_cpu_staged(
    max_pairs: Nat,
    canon_mats_T: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], T_mat],
    mode_coefs: Arr[Fin[n_pts], T_coef],
    result: Arr[Fin[n_pts], T_res],
    case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pairs: Arr[Fin[n_tboxes], Fin[max_pairs]],
    pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_mats]],
    pair_case: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_cases]],
    pair_scale: Arr[Fin[n_tboxes], Fin[pairs], np.float64],
    x_s: Scratch[Fin[n_tboxes], Fin[max_pairs], Fin[n_q], T_work],
    y_t: Arr[Fin[n_tboxes], Fin[n_q], T_work],
    *,
    accumulate: Const[bool] = True,
):
    """Accumulate canonical-orbit List 1 CSR pairs into contiguous ``y_t`` and scatter once."""
    for ti in target_gather_idx.dom:
        for t0 in target_gather_idx.dom[ti]:
            y_t[ti, t0] = 0.0
        for p in pair_sbox.dom[ti]:
            if p < max_pairs:
                for t in case_inv_perm.dom[0]:
                    x_s[ti, p, t] = pair_scale[ti, p] * mode_coefs[
                        box_gather_idx[
                            pair_sbox[ti, p],
                            case_inv_perm[pair_case[ti, p], t],
                        ]
                    ]
                for t1 in target_gather_idx.dom[ti]:
                    y_t[ti, t1] += reduce_sum(
                        x_s[ti, p, s]
                        * canon_mats_T[
                            pair_mat_id[ti, p],
                            case_fwd_perm[pair_case[ti, p], t1],
                            s,
                        ]
                        for s in case_inv_perm.dom[0]
                    )
        for t2 in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, t2]] += y_t[ti, t2]
            else:
                result[target_gather_idx[ti, t2]] = y_t[ti, t2]


@kernel
def list1_canon_csr_gpu(
    canon_mats: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], T_mat],
    mode_coefs: Arr[Fin[n_pts], T_coef],
    result: Arr[Fin[n_pts], T_res],
    case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_case: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_cases]],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64],
    *,
    accumulate: Const[bool] = False,
):
    """Evaluate canonical-orbit List 1 CSR interactions with count-free Ragged CSR."""
    for ti in target_gather_idx.dom:
        for t in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, t]] += reduce_sum(
                    pair_scale[ti, p]
                    * mode_coefs[
                        box_gather_idx[
                            pair_sbox[ti, p],
                            case_inv_perm[pair_case[ti, p], s],
                        ]
                    ]
                    * canon_mats[
                        pair_mat_id[ti, p],
                        s,
                        case_fwd_perm[pair_case[ti, p], t],
                    ]
                    for p in pair_sbox.dom[ti]
                    for s in case_inv_perm.dom[0]
                )
            else:
                result[target_gather_idx[ti, t]] = reduce_sum(
                    pair_scale[ti, p]
                    * mode_coefs[
                        box_gather_idx[
                            pair_sbox[ti, p],
                            case_inv_perm[pair_case[ti, p], s],
                        ]
                    ]
                    * canon_mats[
                        pair_mat_id[ti, p],
                        s,
                        case_fwd_perm[pair_case[ti, p], t],
                    ]
                    for p in pair_sbox.dom[ti]
                    for s in case_inv_perm.dom[0]
                )


@kernel
def list1_canon_local_gpu(
    canon_mats: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], T_mat],
    mode_coefs: Arr[Fin[n_pts], T_coef],
    result: Arr[Fin[n_pts], T_res],
    case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_b], Fin[n_q], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_b], Fin[max_pairs], Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_b], Fin[max_pairs], Fin[n_mats]],
    pair_case: Arr[Fin[n_b], Fin[max_pairs], Fin[n_cases]],
    pair_scale: Arr[Fin[n_b], Fin[max_pairs], np.float64],
    x_loc: Scratch[Fin[n_b], Fin[max_pairs], Fin[n_q], T_work],
    *,
    accumulate: Const[bool] = False,
):
    """Cooperative ``__local``-staged GPU List 1 kernel with coalesced ``canon_mats``."""
    for bi in target_gather_idx.dom:
        y_loc = scratch(target_gather_idx.dom[bi], dtype=T_work)
        for t0 in target_gather_idx.dom[bi]:
            y_loc[t0] = 0.0
        for p in pair_sbox.dom[bi]:
            for ms in case_inv_perm.dom[0]:
                x_loc[bi, p, ms] = pair_scale[bi, p] * mode_coefs[
                    box_gather_idx[
                        pair_sbox[bi, p],
                        case_inv_perm[pair_case[bi, p], ms],
                    ]
                ]
            for t in target_gather_idx.dom[bi]:
                y_loc[t] += reduce_sum(
                    x_loc[bi, p, s]
                    * canon_mats[
                        pair_mat_id[bi, p],
                        s,
                        case_fwd_perm[pair_case[bi, p], t],
                    ]
                    for s in case_inv_perm.dom[0]
                )
        for t_out in target_gather_idx.dom[bi]:
            if accumulate:
                result[target_gather_idx[bi, t_out]] += y_loc[t_out]
            else:
                result[target_gather_idx[bi, t_out]] = y_loc[t_out]


@lru_cache(maxsize=4)
def list1_box_disp_mass_schedule() -> Schedule:
    """Build a checked OpenCL schedule for ``list1_box_disp_mass``."""
    return Schedule(list1_box_disp_mass, target="opencl").parallel_for(
        list1_box_disp_mass.b, device="cpu"
    )


@lru_cache(maxsize=64)
def list1_zero_targets_schedule(
    transform_kind: str = "cpu", wg_size: int = 0, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_zero_targets``."""
    k = list1_zero_targets
    return parallel_2d(
        k, k.ti, k.t, transform_kind, wg_size, outer_wg_size, allow_zero_wg=True
    )


@lru_cache(maxsize=64)
def list1_add_disp_schedule(
    transform_kind: str = "cpu", wg_size: int = 0, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_add_disp``."""
    k = list1_add_disp
    return parallel_2d(
        k, k.ti, k.t, transform_kind, wg_size, outer_wg_size, allow_zero_wg=True
    )


@lru_cache(maxsize=64)
def list1_add_ext_schedule(
    transform_kind: str = "cpu", wg_size: int = 0, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_add_ext``."""
    k = list1_add_ext
    return parallel_2d(
        k, k.ti, k.t, transform_kind, wg_size, outer_wg_size, allow_zero_wg=True
    )


@lru_cache(maxsize=64)
def list1_canon_csr_cpu_staged_schedule(
    n_q: int,
    coef_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    res_dtype: np.dtype | type = np.float64,
    work_dtype: np.dtype | type | None = None,
    *,
    accumulate: bool = True,
) -> Schedule:
    """Build a checked OpenCL schedule with private ``x_s`` window of size *n_q*."""
    nq = int(n_q)
    if nq < 1:
        raise ValueError(f"n_q must be >= 1, got {n_q!r}")
    c_dt = np.dtype(coef_dtype)
    m_dt = np.dtype(mat_dtype)
    r_dt = np.dtype(res_dtype)
    w_dt = np.dtype(work_dtype) if work_dtype is not None else np.result_type(c_dt, m_dt)
    kern = list1_canon_csr_cpu_staged.specialize(
        T_coef=c_dt,
        T_mat=m_dt,
        T_res=r_dt,
        T_work=w_dt,
        accumulate=bool(accumulate),
    )
    return (
        Schedule(kern, target="opencl")
        .assume(kern.n_q == nq)
        .contract(kern.x_s, lambda ti, p, s: s, memory="private")
        .on_groups(kern.ti)
    )


@lru_cache(maxsize=64)
def list1_canon_csr_gpu_schedule(
    transform_kind: str = "gpu", wg_size: int = 0, outer_wg_size: int = 1
) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_canon_csr_gpu``."""
    k = list1_canon_csr_gpu
    return parallel_2d(
        k, k.ti, k.t, transform_kind, wg_size, outer_wg_size, allow_zero_wg=True
    )


@lru_cache(maxsize=64)
def list1_canon_local_gpu_schedule(
    n_q_cap: int,
    wg_size: int = 64,
    work_dtype: np.dtype | type = np.float64,
    *,
    accumulate: bool = False,
) -> Schedule:
    """Build a checked cooperative ``__local`` OpenCL GPU schedule for List 1."""
    nq_cap = int(n_q_cap)
    wg = int(wg_size)
    if nq_cap < 1 or wg < 1:
        raise ValueError(
            f"n_q_cap and wg_size must be >= 1, got {n_q_cap!r}, {wg_size!r}"
        )
    w_dt = np.dtype(work_dtype)
    k = list1_canon_local_gpu.specialize(T_work=w_dt, accumulate=bool(accumulate))
    return (
        Schedule(k, target="opencl")
        .assume(k.n_q <= nq_cap)
        .set_memory(k.y_loc, "local")
        .contract(k.x_loc, lambda bi, p, s: s, memory="local")
        .on_groups(k.bi)
        .split(k.t0, wg)
        .split(k.ms, wg)
        .split(k.t, wg)
        .split(k.t_out, wg)
        .on_items(k.t0.inner, k.ms.inner, k.t.inner, k.t_out.inner, axis=0)
    )


# }}}


# {{{ Data containers & canonical-orbit unpacking


@dataclass(frozen=True)
class GroupedOrbitMetadata:
    """Lightweight canonical-orbit metadata without materialized ``(n_q, n_q)`` matrices."""

    case_to_orbit: np.ndarray  # (n_cases,) int32
    case_fwd_perm: np.ndarray  # (n_cases, n_q) int32
    case_inv_perm: np.ndarray  # (n_cases, n_q) int32
    case_sign: np.ndarray  # (n_cases,) int8
    canon_cases: np.ndarray  # (n_orbits,) int32
    case_indices: np.ndarray  # (n_enc,) int32
    encoding_base: int
    encoding_shift: int
    n_q_points: int
    n_tables: int
    n_orbits: int
    dim: int
    quad_order: int


@dataclass(frozen=True)
class GroupedOrbitMatrices:
    """Canonical-orbit interaction matrices and per-case symmetry permutations."""

    canonical_matrices: np.ndarray  # (n_tables, n_orbits, n_q, n_q)
    case_to_orbit: np.ndarray  # (n_cases,) int32
    case_fwd_perm: np.ndarray  # (n_cases, n_q) int32
    case_inv_perm: np.ndarray  # (n_cases, n_q) int32
    case_sign: np.ndarray  # (n_cases,) int8
    mode_nmlz: np.ndarray  # (n_tables, n_q)
    exterior_mode_nmlz: np.ndarray  # (n_tables, n_q)
    case_indices: np.ndarray  # (n_enc,) int32
    encoding_base: int
    encoding_shift: int
    n_q_points: int
    n_tables: int
    dim: int
    canon_cases: np.ndarray | None = None  # (n_orbits,) int32

    @property
    def n_orbits(self) -> int:
        """Number of canonical case orbits stored in ``canonical_matrices``."""
        return int(self.canonical_matrices.shape[1])


@dataclass(frozen=True)
class GroupedOrbitDeviceData:
    """Device buffers for :class:`GroupedOrbitMatrices` cached per context.

    Stores only the single canonical-matrix layout optimal for the target
    device to avoid duplicating table VRAM: ``canon_mats_dev`` (``[mat, s, t]``,
    unit-stride in target ``t`` across GPU warp lanes) on GPUs, or
    ``canon_mats_T_dev`` (``[mat, t, s]``, unit-stride in source ``s`` for CPU
    SIMD dot products) on CPUs.
    """

    canon_mats_T_dev: cla.Array | None  # (n_mats, n_q, n_q) [mat, t, s] (CPU)
    case_inv_perm_dev: cla.Array  # (n_cases, n_q) int32
    case_fwd_perm_dev: cla.Array  # (n_cases, n_q) int32
    mode_nmlz0_dev: cla.Array  # (n_q,)
    exterior_mode_nmlz_dev: cla.Array  # (n_tables, n_q)
    canon_mats_dev: cla.Array | None = None  # (n_mats, n_q, n_q) [mat, s, t] (GPU)
    _lazy_alt_mats: dict[str, cla.Array] = field(
        default_factory=dict,
        init=False,
        repr=False,
        compare=False,
    )


@dataclass(frozen=True)
class List1CanonicalCSRPlan:
    """Cached device-resident CSR plan for the Loopty canonical-orbit evaluator."""

    n_active_boxes: int
    n_tboxes: int
    n_pairs: int
    box_gather_idx_dev: cla.Array  # (n_active_boxes, n_q) int64
    target_gather_idx_dev: cla.Array  # (n_tboxes, n_q) int64
    csr_starts_dev: cla.Array  # (n_tboxes + 1,) int32
    pair_sbox_dev: cla.Array  # (max(n_pairs, 1),) int32
    pair_mat_id_dev: cla.Array  # (max(n_pairs, 1),) int32
    pair_case_dev: cla.Array  # (max(n_pairs, 1),) int32
    pair_scale_dev: cla.Array  # (max(n_pairs, 1),) float64
    disp_source_factor_dev: cla.Array | None  # (n_active_boxes,) float64
    target_ext_table_lev_dev: cla.Array | None  # (n_tboxes,) int32
    target_ext_scale_dev: cla.Array | None  # (n_tboxes,) float64
    box_gather_idx_i32_dev: cla.Array | None = None  # (n_active_boxes, n_q) int32
    target_gather_idx_i32_dev: cla.Array | None = None  # (n_tboxes, n_q) int32
    csr_counts_i32_dev: cla.Array | None = None  # (n_tboxes,) int32 (CPU staged only)
    max_pairs: int = 0
    pair_sbox_rows_dev: cla.Array | None = None  # (n_pairs,) int32
    pair_mat_id_rows_dev: cla.Array | None = None  # (n_pairs,) int32
    pair_case_rows_dev: cla.Array | None = None  # (n_pairs,) int32
    pair_scale_rows_dev: cla.Array | None = None  # (n_pairs,) float64
    _gpu_plan_cache: Any = field(
        default_factory=weakref.WeakKeyDictionary,
        init=False,
        repr=False,
        compare=False,
    )


def _arithmetic_block_window(
    c0: int,
    s0: int,
    s1: int,
    recon: dict[str, Any],
    q_order: int,
    dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Compact rows and signs of source rows ``s0:s1`` of canonical case *c0*."""
    from volumential.tables.orbits import (
        decode_mode_axes_all,
        evaluate_case_compact_arithmetic_entries,
    )

    axes_raw = decode_mode_axes_all(q_order**dim, q_order, dim)
    return evaluate_case_compact_arithmetic_entries(
        int(c0),
        s_raw=axes_raw[s0:s1, None, :],
        t_raw=axes_raw[None, :, :],
        case_orbit_ranks=recon["case_orbit_ranks"],
        case_value_offsets=recon["case_value_offsets"],
        case_axis_perm=recon["case_axis_perm"],
        case_axis_sign=recon["case_axis_sign"],
        case_axis_group=recon["case_axis_group"],
        axis_sign_power=recon["axis_sign_power"],
        axis_direction_signs=recon["axis_direction_signs"],
        direction_sign_axis=int(recon["direction_sign_axis"]),
        q_order=q_order,
        dim=dim,
    )


def _dense_block_window(
    c0: int,
    s0: int,
    s1: int,
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray],
    n_q: int,
    scale_dtype: np.dtype,
    entry_map: Any,
    *,
    ones_dtype: np.dtype,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Value positions, scales and validity of source rows ``s0:s1`` of case *c0*.

    Each source mode ``s`` is moved by the transform the online symmetry
    maps choose for it, and the entry it lands on is read either from the
    per-entry arrays or, when *entry_map* is given, through the closed-form
    fold (sign cast to *scale_dtype*, as the per-entry scales are); the
    scale is then multiplied by the transform's sign.
    """
    mode_qpoint_map = symmetry_maps["mode_qpoint_map"]
    mode_case_map = symmetry_maps["mode_case_map"]
    mode_case_scale = symmetry_maps.get("mode_case_scale")
    if mode_case_scale is None:
        mode_case_scale = np.ones((n_q, mode_case_map.shape[1]), dtype=ones_dtype)

    s_idx = np.arange(s0, s1, dtype=np.int64)[:, None]
    t_idx = np.arange(n_q, dtype=np.int64)[None, :]
    s_sym = mode_qpoint_map[s_idx, s_idx]
    t_sym = mode_qpoint_map[s_idx, t_idx]
    pair_sym = s_sym * n_q + t_sym
    c_sym = mode_case_map[s_idx, c0]
    m_sign = mode_case_scale[s_idx, c0]
    full_id = c_sym.astype(np.int64) * (n_q * n_q) + pair_sym
    if entry_map is None:
        eid = table_entry_ids[full_id]
        esign = table_entry_scales[full_id] * m_sign
        return eid, esign, eid >= 0
    pos, sign = entry_map.positions_and_signs(full_id)
    esign = sign.astype(scale_dtype) * m_sign
    return pos, esign, np.ones(pos.shape, dtype=bool)


def _unpack_arithmetic_canonical_matrices(
    table_data: np.ndarray,
    canon_cases: np.ndarray,
    recon: dict[str, Any],
    q_order: int,
    dim: int,
    *,
    window: int | None = None,
) -> np.ndarray:
    """Unpack canonical case matrices from arithmetic ORBIT data, a window of rows at a time."""
    from volumential.tables.orbits import ORBIT_BLOCK_WINDOW_ENTRIES, _window_rows

    n_tables = table_data.shape[0]
    n_q = q_order**dim
    n_orbits = len(canon_cases)
    out = np.empty((n_tables, n_orbits, n_q, n_q), dtype=table_data.dtype)
    rows = _window_rows(n_q, ORBIT_BLOCK_WINDOW_ENTRIES if window is None else window)

    for o_idx, c0_raw in enumerate(canon_cases.tolist()):
        for s0 in range(0, n_q, rows):
            s1 = min(n_q, s0 + rows)
            entry_id, entry_sign = _arithmetic_block_window(
                int(c0_raw), s0, s1, recon, q_order, dim
            )
            out[:, o_idx, s0:s1, :] = table_data[:, entry_id] * entry_sign[None, :, :]

    return out


def _unpack_dense_canonical_matrices(
    table_data: np.ndarray,
    canon_cases: np.ndarray,
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray],
    n_q: int,
    *,
    entry_map: Any = None,
    window: int | None = None,
) -> np.ndarray:
    """Unpack canonical case matrices from dense ORBIT maps, a window of rows at a time.

    The per-entry arrays *table_entry_ids* and *table_entry_scales* are
    read, or, when *entry_map* (a
    :class:`~volumential.tables.orbits.ReducedEntryMap`) is given, the
    closed-form fold, with the sign in the dtype of *table_entry_scales*.
    """
    from volumential.tables.orbits import ORBIT_BLOCK_WINDOW_ENTRIES, _window_rows

    n_tables = table_data.shape[0]
    n_orbits = len(canon_cases)
    rows = _window_rows(n_q, ORBIT_BLOCK_WINDOW_ENTRIES if window is None else window)
    scale_dtype = np.asarray(table_entry_scales).dtype

    out = np.empty((n_tables, n_orbits, n_q, n_q), dtype=table_data.dtype)
    for o_idx, c0_raw in enumerate(canon_cases.tolist()):
        for s0 in range(0, n_q, rows):
            s1 = min(n_q, s0 + rows)
            eid, esign, valid = _dense_block_window(
                int(c0_raw), s0, s1, table_entry_ids, table_entry_scales,
                symmetry_maps, n_q, scale_dtype, entry_map,
                ones_dtype=table_data.dtype,
            )
            safe_eid = np.where(valid, eid, 0)
            vals = table_data[:, safe_eid] * esign[None, :, :]
            if not np.all(valid):
                vals = np.where(valid[None, :, :], vals, 0)
            out[:, o_idx, s0:s1, :] = vals

    return out


def build_grouped_orbit_metadata(
    table0,
    n_tables: int,
    base: int,
    shift: int,
) -> GroupedOrbitMetadata:
    """Build lightweight canonical-orbit index metadata without unpacking matrices."""
    n_cases = int(table0.n_cases)
    n_q = int(table0.n_q_points)
    dim = int(table0.dim)
    q_order = int(table0.quad_order)

    recon_maps = table0._get_orbit_reconstruction_maps()
    t_qmap = np.asarray(recon_maps["transform_qpoint_map"], dtype=np.int32)
    t_cmap = np.asarray(recon_maps["transform_case_map"], dtype=np.int32)
    t_signs = np.asarray(recon_maps["transform_signs"], dtype=np.int8)

    # For each case c, choose the group transform g minimizing t_cmap[g, c]
    best_g = np.argmin(t_cmap, axis=0)  # (n_cases,)
    best_c0 = t_cmap[best_g, np.arange(n_cases)]  # (n_cases,)
    canon_cases, case_to_orbit = np.unique(best_c0, return_inverse=True)
    case_to_orbit = case_to_orbit.astype(np.int32)

    case_fwd_perm = np.ascontiguousarray(t_qmap[best_g], dtype=np.int32)
    case_inv_perm = np.ascontiguousarray(
        np.argsort(case_fwd_perm, axis=1), dtype=np.int32
    )
    case_sign = np.ascontiguousarray(t_signs[best_g], dtype=np.int8)

    return GroupedOrbitMetadata(
        case_to_orbit=case_to_orbit,
        case_fwd_perm=case_fwd_perm,
        case_inv_perm=case_inv_perm,
        case_sign=case_sign,
        canon_cases=np.ascontiguousarray(canon_cases, dtype=np.int32),
        case_indices=np.ascontiguousarray(table0.case_indices, dtype=np.int32),
        encoding_base=int(base),
        encoding_shift=int(shift),
        n_q_points=n_q,
        n_tables=int(n_tables),
        n_orbits=int(canon_cases.size),
        dim=dim,
        quad_order=q_order,
    )


def unpack_single_orbit_matrix(
    table_data_combined: np.ndarray,
    orbit_meta: GroupedOrbitMetadata,
    tlev: int,
    oid: int,
    reconstruction_info: dict[str, Any],
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray] | None,
) -> np.ndarray:
    """Unpack one ``(n_q, n_q)`` canonical orbit matrix for ``(tlev, oid)`` on demand.

    Rows are filled a window at a time; a dense reconstruction that carries
    an ``"entry_map"`` reads the reduced values through it instead of
    through *table_entry_ids* and *table_entry_scales*.
    """
    from volumential.tables.orbits import ORBIT_BLOCK_WINDOW_ENTRIES, _window_rows

    n_q = int(orbit_meta.n_q_points)
    q_order = int(orbit_meta.quad_order)
    dim = int(orbit_meta.dim)
    c0 = int(orbit_meta.canon_cases[int(oid)])
    row_data = table_data_combined[int(tlev)]
    kind = reconstruction_info["kind"]
    rows = _window_rows(n_q, ORBIT_BLOCK_WINDOW_ENTRIES)

    if kind in ("scalar-arithmetic-orbit", "signed-arithmetic-orbit"):
        mat = np.empty((n_q, n_q), dtype=row_data.dtype)
        for s0 in range(0, n_q, rows):
            s1 = min(n_q, s0 + rows)
            entry_id, entry_sign = _arithmetic_block_window(
                c0, s0, s1, reconstruction_info, q_order, dim
            )
            part = row_data[entry_id]
            part *= entry_sign
            mat[s0:s1] = part
        return mat

    assert symmetry_maps is not None
    entry_map = reconstruction_info.get("entry_map")
    scale_dtype = np.asarray(table_entry_scales).dtype
    out: np.ndarray | None = None
    for s0 in range(0, n_q, rows):
        s1 = min(n_q, s0 + rows)
        eid, esign, valid = _dense_block_window(
            c0, s0, s1, table_entry_ids, table_entry_scales, symmetry_maps,
            n_q, scale_dtype, entry_map, ones_dtype=row_data.dtype,
        )
        safe_eid = np.where(valid, eid, 0)
        vals = row_data[safe_eid] * esign
        if not np.all(valid):
            vals = np.where(valid, vals, 0)
        if s0 == 0 and s1 == n_q:
            return np.ascontiguousarray(vals)
        if out is None:
            out = np.empty((n_q, n_q), dtype=vals.dtype)
        out[s0:s1] = vals
    assert out is not None
    return out


def build_grouped_orbit_matrices(
    table0,
    table_data_combined: np.ndarray,
    mode_nmlz_combined: np.ndarray,
    exterior_mode_nmlz_combined: np.ndarray,
    reconstruction_info: dict[str, Any],
    table_entry_ids: np.ndarray,
    table_entry_scales: np.ndarray,
    symmetry_maps: dict[str, np.ndarray] | None,
    base: int,
    shift: int,
) -> GroupedOrbitMatrices:
    """Unpack canonical case orbits and per-case symmetry permutations once."""
    meta = build_grouped_orbit_metadata(
        table0, int(table_data_combined.shape[0]), base, shift
    )
    kind = reconstruction_info["kind"]
    if kind in ("scalar-arithmetic-orbit", "signed-arithmetic-orbit"):
        canon_mats = _unpack_arithmetic_canonical_matrices(
            table_data_combined,
            meta.canon_cases,
            reconstruction_info,
            meta.quad_order,
            meta.dim,
        )
    else:
        assert symmetry_maps is not None
        canon_mats = _unpack_dense_canonical_matrices(
            table_data_combined,
            meta.canon_cases,
            table_entry_ids,
            table_entry_scales,
            symmetry_maps,
            meta.n_q_points,
            entry_map=reconstruction_info.get("entry_map"),
        )

    return GroupedOrbitMatrices(
        canonical_matrices=canon_mats,
        case_to_orbit=meta.case_to_orbit,
        case_fwd_perm=meta.case_fwd_perm,
        case_inv_perm=meta.case_inv_perm,
        case_sign=meta.case_sign,
        mode_nmlz=np.ascontiguousarray(mode_nmlz_combined),
        exterior_mode_nmlz=np.ascontiguousarray(exterior_mode_nmlz_combined),
        case_indices=meta.case_indices,
        encoding_base=meta.encoding_base,
        encoding_shift=meta.encoding_shift,
        n_q_points=meta.n_q_points,
        n_tables=meta.n_tables,
        dim=meta.dim,
        canon_cases=meta.canon_cases,
    )


def _to_device_transposed(queue: cl.CommandQueue, cm_flat: np.ndarray) -> cla.Array:
    """Upload ``(n_mats, n, n)`` matrices transposed, a window of matrices at a time.

    The same device array as uploading ``swapaxes(cm_flat, -1, -2)`` made
    contiguous, without that whole-array host copy: each window is
    transposed into a host buffer of at most
    :data:`~volumential.tables.orbits.ORBIT_BLOCK_WINDOW_ENTRIES` entries
    (one matrix at least) and copied to its place.
    """
    from volumential.tables.orbits import ORBIT_BLOCK_WINDOW_ENTRIES

    n_mats = int(cm_flat.shape[0])
    per_mat = int(cm_flat.shape[1]) * int(cm_flat.shape[2])
    out = cla.empty(queue, cm_flat.shape, cm_flat.dtype)
    if n_mats == 0 or per_mat == 0:
        return out
    step = max(1, ORBIT_BLOCK_WINDOW_ENTRIES // per_mat)
    for start in range(0, n_mats, step):
        stop = min(n_mats, start + step)
        part = np.ascontiguousarray(np.swapaxes(cm_flat[start:stop], -1, -2))
        cl.enqueue_copy(
            queue, out.data, part,
            dst_offset=start * per_mat * cm_flat.dtype.itemsize,
        )
    return out


def upload_grouped_orbit_matrices(
    queue: cl.CommandQueue,
    orbit_data: GroupedOrbitMatrices,
    *,
    transform: str = "auto",
) -> GroupedOrbitDeviceData:
    """Upload :class:`GroupedOrbitMatrices` arrays to the OpenCL device once.

    Uploads only the layout optimal for *queue*'s device: ``canon_mats_dev``
    (``[mat, s, t]``) on GPUs for coalesced warp loads in target ``t``, or
    ``canon_mats_T_dev`` (``[mat, t, s]``) on CPUs for contiguous SIMD dot
    products in source ``s``.
    """
    n_q_val = orbit_data.n_q_points
    kind, _ = resolve_transform_kind(queue, transform)
    cm_flat = np.ascontiguousarray(
        orbit_data.canonical_matrices.reshape(-1, n_q_val, n_q_val)
    )
    if kind == "gpu":
        canon_mats_dev: cla.Array | None = cla.to_device(queue, cm_flat)
        canon_mats_T_dev: cla.Array | None = None
    else:
        canon_mats_dev = None
        canon_mats_T_dev = _to_device_transposed(queue, cm_flat)
    return GroupedOrbitDeviceData(
        canon_mats_T_dev=canon_mats_T_dev,
        case_inv_perm_dev=cla.to_device(queue, orbit_data.case_inv_perm),
        case_fwd_perm_dev=cla.to_device(queue, orbit_data.case_fwd_perm),
        mode_nmlz0_dev=cla.to_device(
            queue, np.ascontiguousarray(orbit_data.mode_nmlz[0])
        ),
        exterior_mode_nmlz_dev=cla.to_device(
            queue, np.ascontiguousarray(orbit_data.exterior_mode_nmlz)
        ),
        canon_mats_dev=canon_mats_dev,
    )


def _resolve_orbit_mats_dev(
    queue: cl.CommandQueue,
    orbit_data: GroupedOrbitMatrices,
    orbit_dev: GroupedOrbitDeviceData,
    *,
    transposed: bool,
) -> cla.Array:
    """Return device canonical matrices in ``[mat, t, s]`` or ``[mat, s, t]`` layout.

    Uses the primary device buffer when it matches *transposed*; only uploads
    the alternate layout lazily when a caller forces a cross-device transform
    (e.g. ``transform='gpu'`` on a CPU-uploaded :class:`GroupedOrbitDeviceData`).
    """
    if transposed:
        if orbit_dev.canon_mats_T_dev is not None:
            return orbit_dev.canon_mats_T_dev
        cached = orbit_dev._lazy_alt_mats.get("T")
        if cached is not None:
            return cached
        n_q_val = orbit_data.n_q_points
        cm_flat = np.ascontiguousarray(
            orbit_data.canonical_matrices.reshape(-1, n_q_val, n_q_val)
        )
        buf = _to_device_transposed(queue, cm_flat)
        orbit_dev._lazy_alt_mats["T"] = buf
        return buf

    if orbit_dev.canon_mats_dev is not None:
        return orbit_dev.canon_mats_dev
    cached = orbit_dev._lazy_alt_mats.get("N")
    if cached is not None:
        return cached
    n_q_val = orbit_data.n_q_points
    cm_flat = np.ascontiguousarray(
        orbit_data.canonical_matrices.reshape(-1, n_q_val, n_q_val)
    )
    buf = cla.to_device(queue, cm_flat)
    orbit_dev._lazy_alt_mats["N"] = buf
    return buf


# }}}


# {{{ CSR plan construction & Loopty 0.8 execution


def build_list1_loopy_plan(
    *,
    queue: cl.CommandQueue,
    orbit_data: GroupedOrbitMatrices | GroupedOrbitMetadata,
    box_centers: np.ndarray,
    box_levels: np.ndarray,
    box_target_starts: np.ndarray,
    box_target_counts: np.ndarray,
    particle_local_ids: np.ndarray,
    target_boxes: np.ndarray,
    neighbor_source_boxes_starts: np.ndarray,
    neighbor_source_boxes_lists: np.ndarray,
    root_extent: float,
    table_root_extent: float,
    table_starting_level: int,
    case_encoding_bias: float,
    scaling_power: int,
    has_log_disp: bool,
    per_level_tables: bool,
    potential_kind: int,
) -> List1CanonicalCSRPlan | None:
    """Build a cached device-resident CSR plan for the Loopty canonical-orbit kernel.

    Returns ``None`` if any active box is only partially populated or exceeds
    ``int32`` particle indexing.
    """
    n_q = orbit_data.n_q_points
    dim = orbit_data.dim
    nboxes = len(box_levels)

    target_boxes_i32 = np.asarray(target_boxes, dtype=np.int32)
    starts_i64 = np.asarray(neighbor_source_boxes_starts, dtype=np.int64)
    lists_i32 = np.asarray(neighbor_source_boxes_lists, dtype=np.int32)
    counts_i32 = np.asarray(box_target_counts, dtype=np.int32)
    starts_pt_i64 = np.asarray(box_target_starts, dtype=np.int64)
    lids_i32 = np.asarray(particle_local_ids, dtype=np.int32)

    def _empty_plan() -> List1CanonicalCSRPlan:
        return List1CanonicalCSRPlan(
            n_active_boxes=0,
            n_tboxes=0,
            n_pairs=0,
            box_gather_idx_dev=cla.to_device(queue, np.zeros((1, n_q), dtype=np.int64)),
            target_gather_idx_dev=cla.to_device(
                queue, np.zeros((1, n_q), dtype=np.int64)
            ),
            csr_starts_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_sbox_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_mat_id_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_case_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_scale_dev=cla.to_device(queue, np.zeros(1, dtype=np.float64)),
            disp_source_factor_dev=None,
            target_ext_table_lev_dev=None,
            target_ext_scale_dev=None,
        )

    if len(target_boxes_i32) == 0:
        return _empty_plan()

    tbox_counts = counts_i32[target_boxes_i32]
    if np.any((tbox_counts != 0) & (tbox_counts != n_q)):
        return None
    nonempty_tmask = tbox_counts == n_q
    nonempty_tboxes = target_boxes_i32[nonempty_tmask]
    n_tboxes = len(nonempty_tboxes)
    if n_tboxes == 0:
        return _empty_plan()

    row_lens = np.diff(starts_i64)
    if np.all(nonempty_tmask):
        pair_tgt_pos = np.repeat(np.arange(n_tboxes, dtype=np.int32), row_lens)
        pair_sbox = lists_i32
    else:
        kept_rows = np.flatnonzero(nonempty_tmask)
        t_parts = []
        s_parts = []
        for tgt_pos, idx in enumerate(kept_rows):
            a, b = int(starts_i64[idx]), int(starts_i64[idx + 1])
            if b > a:
                t_parts.append(np.full(b - a, tgt_pos, dtype=np.int32))
                s_parts.append(lists_i32[a:b])
        pair_tgt_pos = (
            np.concatenate(t_parts) if t_parts else np.empty(0, dtype=np.int32)
        )
        pair_sbox = (
            np.concatenate(s_parts) if s_parts else np.empty(0, dtype=np.int32)
        )

    if pair_sbox.size:
        s_cnts = counts_i32[pair_sbox]
        if np.any((s_cnts != 0) & (s_cnts != n_q)):
            return None
        s_nonempty = s_cnts == n_q
        if not np.all(s_nonempty):
            pair_tgt_pos = pair_tgt_pos[s_nonempty]
            pair_sbox = pair_sbox[s_nonempty]

    active_boxes = (
        np.unique(np.concatenate([nonempty_tboxes, pair_sbox]))
        if pair_sbox.size
        else np.unique(nonempty_tboxes)
    )
    n_active = len(active_boxes)
    box_to_active = np.full(nboxes, -1, dtype=np.int32)
    box_to_active[active_boxes] = np.arange(n_active, dtype=np.int32)

    begs = starts_pt_i64[active_boxes]
    raw_idx = begs[:, None] + np.arange(n_q, dtype=np.int64)[None, :]
    box_lids = lids_i32[raw_idx]
    if np.array_equal(box_lids[0], np.arange(n_q, dtype=np.int32)) and np.all(
        box_lids == box_lids[0:1]
    ):
        gather_idx = np.ascontiguousarray(raw_idx, dtype=np.int64)
    else:
        gather_idx = np.empty((n_active, n_q), dtype=np.int64)
        rows = np.arange(n_active, dtype=np.int64)[:, None]
        gather_idx[rows, box_lids] = raw_idx

    target_active_ids = box_to_active[nonempty_tboxes]
    target_gather_idx = np.ascontiguousarray(
        gather_idx[target_active_ids], dtype=np.int64
    )
    if gather_idx.size and int(gather_idx.max()) >= 2**31:
        return None
    box_gather_idx_i32_dev = cla.to_device(
        queue, np.ascontiguousarray(gather_idx, dtype=np.int32)
    )
    target_gather_idx_i32_dev = cla.to_device(
        queue, np.ascontiguousarray(target_gather_idx, dtype=np.int32)
    )

    target_ext_table_lev_dev = None
    target_ext_scale_dev = None
    if potential_kind == 2:
        t_levs = box_levels[nonempty_tboxes].astype(np.int32)
        if per_level_tables:
            t_ext_tlev = np.clip(
                t_levs - table_starting_level, 0, orbit_data.n_tables - 1
            ).astype(np.int32)
        else:
            t_ext_tlev = np.zeros(n_tboxes, dtype=np.int32)
        if scaling_power == 0:
            t_ext_scale = np.ones(n_tboxes, dtype=np.float64)
        else:
            t_ext = float(root_extent) * (0.5 ** t_levs.astype(np.float64))
            t_ext_scale = (t_ext / float(table_root_extent)) ** scaling_power
        target_ext_table_lev_dev = cla.to_device(
            queue, np.ascontiguousarray(t_ext_tlev)
        )
        target_ext_scale_dev = cla.to_device(queue, np.ascontiguousarray(t_ext_scale))

    n_pairs = int(pair_sbox.size)
    if n_pairs == 0:
        return List1CanonicalCSRPlan(
            n_active_boxes=n_active,
            n_tboxes=n_tboxes,
            n_pairs=0,
            box_gather_idx_dev=box_gather_idx_i32_dev,
            target_gather_idx_dev=target_gather_idx_i32_dev,
            csr_starts_dev=cla.to_device(queue, np.zeros(n_tboxes + 1, dtype=np.int32)),
            pair_sbox_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_mat_id_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_case_dev=cla.to_device(queue, np.zeros(1, dtype=np.int32)),
            pair_scale_dev=cla.to_device(queue, np.zeros(1, dtype=np.float64)),
            disp_source_factor_dev=None,
            target_ext_table_lev_dev=target_ext_table_lev_dev,
            target_ext_scale_dev=target_ext_scale_dev,
            box_gather_idx_i32_dev=box_gather_idx_i32_dev,
            target_gather_idx_i32_dev=target_gather_idx_i32_dev,
            csr_counts_i32_dev=cla.to_device(queue, np.zeros(n_tboxes, dtype=np.int32)),
            max_pairs=1,
            pair_sbox_rows_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_mat_id_rows_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_case_rows_dev=cla.empty(queue, (0,), dtype=np.int32),
            pair_scale_rows_dev=cla.empty(queue, (0,), dtype=np.float64),
        )

    # Encode case_id for all pairs vectorized
    pair_tbox = nonempty_tboxes[pair_tgt_pos]
    s_levs = box_levels[pair_sbox].astype(np.int32)
    s_ext = float(root_extent) * (0.5 ** s_levs.astype(np.float64))
    vec_id_f = np.zeros(n_pairs, dtype=np.float64)
    base_f = float(orbit_data.encoding_base)
    shift_f = float(orbit_data.encoding_shift)
    bias_f = float(case_encoding_bias)
    for d in range(dim):
        comp = (
            (box_centers[d, pair_tbox] - box_centers[d, pair_sbox]) / s_ext * 4.0
            + shift_f
            + bias_f
        )
        vec_id_f = vec_id_f * base_f + comp
    vec_id = (vec_id_f + 0.5).astype(np.int64)
    pair_case = orbit_data.case_indices[vec_id].astype(np.int32)
    pair_orbit = orbit_data.case_to_orbit[pair_case].astype(np.int32)

    if per_level_tables:
        pair_tlev = np.clip(
            s_levs - table_starting_level, 0, orbit_data.n_tables - 1
        ).astype(np.int32)
    else:
        pair_tlev = np.zeros(n_pairs, dtype=np.int32)

    n_orbits = int(orbit_data.n_orbits)
    pair_mat_id = (pair_tlev * n_orbits + pair_orbit).astype(np.int32)
    pair_s_act = box_to_active[pair_sbox].astype(np.int32)

    case_sgn = orbit_data.case_sign[pair_case].astype(np.float64)
    if scaling_power == 0:
        pair_scales = case_sgn
    else:
        ratio = s_ext / float(table_root_extent)
        pair_scales = (ratio**scaling_power) * case_sgn

    # Sort pairs by (tgt_pos, mat_id, case_id) for L1/L2 locality.
    order = np.lexsort((pair_case, pair_mat_id, pair_tgt_pos))
    s_tgt_pos = pair_tgt_pos[order]
    s_sbox = np.ascontiguousarray(pair_s_act[order], dtype=np.int32)
    s_mat_id = np.ascontiguousarray(pair_mat_id[order], dtype=np.int32)
    s_case = np.ascontiguousarray(pair_case[order], dtype=np.int32)
    s_scale = np.ascontiguousarray(pair_scales[order], dtype=np.float64)

    counts_per_t = np.bincount(s_tgt_pos, minlength=n_tboxes).astype(np.int32)
    csr_starts = np.empty(n_tboxes + 1, dtype=np.int32)
    csr_starts[0] = 0
    np.cumsum(counts_per_t, out=csr_starts[1:])

    disp_source_factor_dev = None
    if has_log_disp:
        act_levs = box_levels[active_boxes].astype(np.float64)
        act_ratio = (float(root_extent) * (0.5**act_levs)) / float(table_root_extent)
        disp_factor = (-0.5 / math.pi) * (act_ratio**2) * np.log(act_ratio)
        if np.any(disp_factor != 0.0):
            disp_source_factor_dev = cla.to_device(
                queue, np.ascontiguousarray(disp_factor, dtype=np.float64)
            )

    pair_sbox_dev = cla.to_device(queue, s_sbox)
    pair_mat_id_dev = cla.to_device(queue, s_mat_id)
    pair_case_dev = cla.to_device(queue, s_case)
    pair_scale_dev = cla.to_device(queue, s_scale)
    return List1CanonicalCSRPlan(
        n_active_boxes=n_active,
        n_tboxes=n_tboxes,
        n_pairs=n_pairs,
        box_gather_idx_dev=box_gather_idx_i32_dev,
        target_gather_idx_dev=target_gather_idx_i32_dev,
        csr_starts_dev=cla.to_device(queue, csr_starts),
        pair_sbox_dev=pair_sbox_dev,
        pair_mat_id_dev=pair_mat_id_dev,
        pair_case_dev=pair_case_dev,
        pair_scale_dev=pair_scale_dev,
        disp_source_factor_dev=disp_source_factor_dev,
        target_ext_table_lev_dev=target_ext_table_lev_dev,
        target_ext_scale_dev=target_ext_scale_dev,
        box_gather_idx_i32_dev=box_gather_idx_i32_dev,
        target_gather_idx_i32_dev=target_gather_idx_i32_dev,
        csr_counts_i32_dev=cla.to_device(
            queue, np.ascontiguousarray(counts_per_t, dtype=np.int32)
        ),
        max_pairs=(int(counts_per_t.max()) + 1 if n_tboxes > 0 else 1),
        pair_sbox_rows_dev=pair_sbox_dev,
        pair_mat_id_rows_dev=pair_mat_id_dev,
        pair_case_rows_dev=pair_case_dev,
        pair_scale_rows_dev=pair_scale_dev,
    )


@dataclass(frozen=True)
class List1CanonGPUBucket:
    """One dense degree bucket for cooperative ``__local`` standard List 1 on GPU."""

    target_gather_idx_dev: cla.Array  # (n_b, n_q) int32/int64
    pair_sbox_dev: cla.Array  # (n_b, max_pairs) int32
    pair_mat_id_dev: cla.Array  # (n_b, max_pairs) int32
    pair_case_dev: cla.Array  # (n_b, max_pairs) int32
    pair_scale_dev: cla.Array  # (n_b, max_pairs) float64


@dataclass(frozen=True)
class List1CanonGPUPlan:
    """Cached degree-bucketed GPU plan for ``list1_canon_local_gpu``."""

    buckets: tuple[List1CanonGPUBucket, ...]
    empty_target_gather_idx_dev: cla.Array | None


def _choose_list1_local_params(
    queue: cl.CommandQueue,
    n_q_val: int,
    itemsize: int,
) -> tuple[int, int] | None:
    """Choose portable ``(n_q_cap, wg_size)`` respecting device limits."""
    dev = queue.device
    max_wg = int(dev.max_work_group_size)
    wi_sizes = getattr(dev, "max_work_item_sizes", None)
    if wi_sizes:
        max_wg = min(max_wg, int(wi_sizes[0]))
    local_mem = int(dev.local_mem_size)
    if max_wg < 1 or local_mem < 1:
        return None
    nq_cap = next_pow2_at_least(n_q_val, 32)
    if (2 * nq_cap) * int(itemsize) > local_mem // 2:
        return None
    max_wg_pow2 = 1 << (max_wg.bit_length() - 1)
    if n_q_val <= 32:
        target_wg = 32
    elif n_q_val <= 192:
        target_wg = 64
    else:
        target_wg = 128
    return nq_cap, max(min(target_wg, max_wg_pow2), 1)


def build_list1_canon_gpu_plan(
    queue: cl.CommandQueue,
    plan: List1CanonicalCSRPlan,
    target_gather_dev: cla.Array,
    pair_sbox_rows: cla.Array,
    pair_mat_id_rows: cla.Array,
    pair_case_rows: cla.Array,
    pair_scale_rows: cla.Array,
) -> List1CanonGPUPlan:
    """Pack a :class:`List1CanonicalCSRPlan` into degree-bucketed dense GPU arrays."""
    starts = np.asarray(plan.csr_starts_dev.get(queue=queue), dtype=np.int64)
    counts = np.diff(starts)
    tgt_gidx_h = np.asarray(target_gather_dev.get(queue=queue))
    empty_rows = np.flatnonzero(counts == 0)
    empty_tgt_dev = (
        cla.to_device(queue, np.ascontiguousarray(tgt_gidx_h[empty_rows]))
        if empty_rows.size > 0
        else None
    )
    if plan.n_pairs == 0 or not np.any(counts > 0):
        return List1CanonGPUPlan(
            buckets=(), empty_target_gather_idx_dev=empty_tgt_dev
        )

    sbox_h = np.asarray(pair_sbox_rows.get(queue=queue), dtype=np.int32)
    mat_h = np.asarray(pair_mat_id_rows.get(queue=queue), dtype=np.int32)
    case_h = np.asarray(pair_case_rows.get(queue=queue), dtype=np.int32)
    scale_h = np.asarray(pair_scale_rows.get(queue=queue), dtype=np.float64)
    buckets = [
        List1CanonGPUBucket(
            target_gather_idx_dev=cla.to_device(
                queue, np.ascontiguousarray(tgt_gidx_h[rows])
            ),
            pair_sbox_dev=cla.to_device(queue, sbox_2d),
            pair_mat_id_dev=cla.to_device(queue, mat_2d),
            pair_case_dev=cla.to_device(queue, case_2d),
            pair_scale_dev=cla.to_device(queue, scale_2d),
        )
        for rows, (sbox_2d, mat_2d, case_2d, scale_2d) in iter_csr_degree_buckets(
            starts,
            (sbox_h, mat_h, case_h, scale_h),
            max_pad_fraction=0.125,
            min_bucket_boxes=64,
        )
    ]
    return List1CanonGPUPlan(
        buckets=tuple(buckets), empty_target_gather_idx_dev=empty_tgt_dev
    )


def _get_or_build_list1_gpu_plan(
    queue: cl.CommandQueue,
    plan: List1CanonicalCSRPlan,
    target_gather_dev: cla.Array,
    pair_sbox_rows: cla.Array,
    pair_mat_id_rows: cla.Array,
    pair_case_rows: cla.Array,
    pair_scale_rows: cla.Array,
) -> List1CanonGPUPlan:
    """Return a plan-owned :class:`List1CanonGPUPlan`, built lazily per context."""
    ctx = queue.context
    cached = plan._gpu_plan_cache.get(ctx)
    if cached is not None:
        return cached
    gpu_plan = build_list1_canon_gpu_plan(
        queue,
        plan,
        target_gather_dev,
        pair_sbox_rows,
        pair_mat_id_rows,
        pair_case_rows,
        pair_scale_rows,
    )
    plan._gpu_plan_cache[ctx] = gpu_plan
    return gpu_plan


def _record_wrangler_executor(
    wrangler: Any,
    ctx: cl.Context,
    key: tuple[Any, ...],
    sched: Schedule,
) -> None:
    """Record a launched schedule's compiled handle on *wrangler* for inspection."""
    if wrangler is None:
        return
    local_cache = getattr(wrangler, "_list1_canon_executors", None)
    if local_cache is None:
        local_cache = {}
        wrangler._list1_canon_executors = local_cache
    cached = local_cache.get(key)
    if cached is None or cached.context != ctx:
        local_cache[key] = sched.compiled(ctx)


def execute_list1_loopy(
    *,
    wrangler,
    queue: cl.CommandQueue,
    orbit_data: GroupedOrbitMatrices,
    orbit_dev: GroupedOrbitDeviceData,
    plan: List1CanonicalCSRPlan,
    mode_coefs,
    out_pot,
    transform: str = "auto",
    accumulate: bool = False,
) -> tuple[Any, cl.Event]:
    """Execute List 1 near-field evaluation on device via ``loopty 0.9/0.10`` kernels."""
    if plan.n_tboxes == 0:
        marker_wait = collect_events(
            None,
            out_pot if isinstance(out_pot, cla.Array) else None,
            mode_coefs if isinstance(mode_coefs, cla.Array) else None,
        )
        evt = cl.enqueue_marker(queue, wait_for=marker_wait or None)
        if isinstance(out_pot, cla.Array):
            out_pot.add_event(evt)
        return out_pot, evt

    mode_coefs_dev = (
        mode_coefs
        if isinstance(mode_coefs, cla.Array)
        else cla.to_device(queue, np.ascontiguousarray(mode_coefs))
    )
    out_is_dev = isinstance(out_pot, cla.Array)
    out_pot_dev = (
        out_pot
        if out_is_dev
        else cla.to_device(queue, np.ascontiguousarray(out_pot))
    )

    n_q_val = orbit_data.n_q_points
    coef_dtype = np.dtype(mode_coefs_dev.dtype)
    primary_mats = (
        orbit_dev.canon_mats_dev
        if orbit_dev.canon_mats_dev is not None
        else orbit_dev.canon_mats_T_dev
    )
    mat_dtype = (
        np.dtype(primary_mats.dtype)
        if primary_mats is not None
        else np.dtype(orbit_data.canonical_matrices.dtype)
    )
    work_dtype = np.result_type(
        np.float64 if not np.issubdtype(coef_dtype, np.inexact) else coef_dtype,
        mat_dtype,
    )
    has_disp = plan.disp_source_factor_dev is not None
    has_ext = (
        plan.target_ext_table_lev_dev is not None
        and plan.target_ext_scale_dev is not None
    )
    transform_kind, gpu_wg_cap = resolve_transform_kind(queue, transform)
    gpu_in_wg, gpu_out_wg = (
        choose_gpu_2d_wg(queue, gpu_wg_cap, n_q_val, plan.n_tboxes)
        if transform_kind == "gpu"
        else (0, 1)
    )
    ctx = queue.context

    # Loopty 0.10 handles int32 | int64 index polymorphism natively.
    box_gather_idx = (
        plan.box_gather_idx_i32_dev
        if plan.box_gather_idx_i32_dev is not None
        else plan.box_gather_idx_dev
    )
    target_gather_idx = (
        plan.target_gather_idx_i32_dev
        if plan.target_gather_idx_i32_dev is not None
        else plan.target_gather_idx_dev
    )
    pair_sbox_rows = (
        plan.pair_sbox_rows_dev
        if plan.pair_sbox_rows_dev is not None
        else plan.pair_sbox_dev[: plan.n_pairs]
    )
    pair_mat_id_rows = (
        plan.pair_mat_id_rows_dev
        if plan.pair_mat_id_rows_dev is not None
        else plan.pair_mat_id_dev[: plan.n_pairs]
    )
    pair_case_rows = (
        plan.pair_case_rows_dev
        if plan.pair_case_rows_dev is not None
        else plan.pair_case_dev[: plan.n_pairs]
    )
    pair_scale_rows = (
        plan.pair_scale_rows_dev
        if plan.pair_scale_rows_dev is not None
        else plan.pair_scale_dev[: plan.n_pairs]
    )

    last_evt: cl.Event | None = None

    if not np.issubdtype(coef_dtype, np.inexact):
        mode_coefs_dev = pack_int_to_inexact(
            queue,
            mode_coefs_dev,
            work_dtype,
            wait_for=list(getattr(mode_coefs_dev, "events", ())) or None,
        )
        coef_dtype = work_dtype

    def _run_cpu_main() -> None:
        nonlocal last_evt
        if plan.n_pairs == 0:
            if not accumulate:
                sched = list1_zero_targets_schedule("cpu")
                _record_wrangler_executor(
                    wrangler, ctx, ("list1_zero_targets", "cpu"), sched
                )
                last_evt = sched.launch(
                    queue,
                    wait_for=[last_evt] if last_evt is not None else None,
                    checking_once=("target_gather_idx",),
                    auto_events=True,
                    result=out_pot_dev,
                    target_gather_idx=target_gather_idx,
                )
            return

        csr_counts_i32 = (
            plan.csr_counts_i32_dev
            if plan.csr_counts_i32_dev is not None
            else (
                plan.csr_starts_dev.with_queue(queue)[1:]
                - plan.csr_starts_dev.with_queue(queue)[:-1]
            ).astype(np.int32, queue=queue)
        )
        max_pairs_val = (
            plan.max_pairs
            if plan.max_pairs > 0
            else int(csr_counts_i32.get(queue=queue).max()) + 1
        )
        res_dtype = np.dtype(out_pot_dev.dtype)
        y_t_dev = cla.empty(queue, (plan.n_tboxes, n_q_val), dtype=work_dtype)
        sched = list1_canon_csr_cpu_staged_schedule(
            n_q_val,
            coef_dtype,
            mat_dtype,
            res_dtype,
            work_dtype,
            accumulate=bool(accumulate),
        )
        _record_wrangler_executor(
            wrangler,
            ctx,
            (
                "list1_canon_csr",
                n_q_val,
                coef_dtype.str,
                mat_dtype.str,
                res_dtype.str,
                work_dtype.str,
                bool(accumulate),
                "cpu",
            ),
            sched,
        )
        canon_mats_T_dev = _resolve_orbit_mats_dev(
            queue, orbit_data, orbit_dev, transposed=True
        )
        last_evt = sched.launch(
            queue,
            wait_for=[last_evt] if last_evt is not None else None,
            checking_once=(
                "case_inv_perm",
                "case_fwd_perm",
                "box_gather_idx",
                "target_gather_idx",
                "pairs",
                "pair_sbox",
                "pair_mat_id",
                "pair_case",
                "pair_scale",
            ),
            auto_events=True,
            max_pairs=max_pairs_val,
            canon_mats_T=canon_mats_T_dev,
            mode_coefs=mode_coefs_dev,
            result=out_pot_dev,
            case_inv_perm=orbit_dev.case_inv_perm_dev,
            case_fwd_perm=orbit_dev.case_fwd_perm_dev,
            box_gather_idx=box_gather_idx,
            target_gather_idx=target_gather_idx,
            pairs=csr_counts_i32,
            pair_sbox=Rows(pair_sbox_rows, offsets=plan.csr_starts_dev),
            pair_mat_id=Rows(pair_mat_id_rows, offsets=plan.csr_starts_dev),
            pair_case=Rows(pair_case_rows, offsets=plan.csr_starts_dev),
            pair_scale=Rows(pair_scale_rows, offsets=plan.csr_starts_dev),
            y_t=y_t_dev,
        )

    # 1. Main canonical-orbit pass (CPU private-staged or GPU cooperative __local)
    if transform_kind == "cpu":
        _run_cpu_main()
    else:
        canon_mats_dev = _resolve_orbit_mats_dev(
            queue, orbit_data, orbit_dev, transposed=False
        )
        local_params = (
            _choose_list1_local_params(queue, n_q_val, int(work_dtype.itemsize))
            if (mode_coefs_dev.flags.c_contiguous and out_pot_dev.flags.c_contiguous)
            else None
        )
        used_local = False
        if local_params is not None:
            nq_cap, local_wg = local_params
            gpu_plan = _get_or_build_list1_gpu_plan(
                queue,
                plan,
                target_gather_idx,
                pair_sbox_rows,
                pair_mat_id_rows,
                pair_case_rows,
                pair_scale_rows,
            )
            sched = list1_canon_local_gpu_schedule(
                nq_cap,
                local_wg,
                work_dtype,
                accumulate=bool(accumulate),
            )
            sched_spec = specialize_schedule(
                sched,
                ("T_coef", coef_dtype),
                ("T_mat", mat_dtype),
                ("T_res", np.dtype(out_pot_dev.dtype)),
            )
            try:
                if (
                    not accumulate
                    and gpu_plan.empty_target_gather_idx_dev is not None
                ):
                    z_sched = specialize_schedule(
                        list1_zero_targets_schedule("gpu", gpu_in_wg, gpu_out_wg),
                        ("T_res", np.dtype(out_pot_dev.dtype)),
                    )
                    last_evt = z_sched.launch(
                        queue,
                        wait_for=[last_evt] if last_evt is not None else None,
                        checking_once=("target_gather_idx",),
                        auto_events=True,
                        result=out_pot_dev,
                        target_gather_idx=gpu_plan.empty_target_gather_idx_dev,
                    )
                for bucket in gpu_plan.buckets:
                    last_evt = sched_spec.launch(
                        queue,
                        wait_for=[last_evt] if last_evt is not None else None,
                        checking_once=(
                            "case_inv_perm",
                            "case_fwd_perm",
                            "box_gather_idx",
                            "target_gather_idx",
                            "pair_sbox",
                            "pair_mat_id",
                            "pair_case",
                        ),
                        auto_events=True,
                        canon_mats=canon_mats_dev,
                        mode_coefs=mode_coefs_dev,
                        result=out_pot_dev,
                        case_inv_perm=orbit_dev.case_inv_perm_dev,
                        case_fwd_perm=orbit_dev.case_fwd_perm_dev,
                        box_gather_idx=box_gather_idx,
                        target_gather_idx=bucket.target_gather_idx_dev,
                        pair_sbox=bucket.pair_sbox_dev,
                        pair_mat_id=bucket.pair_mat_id_dev,
                        pair_case=bucket.pair_case_dev,
                        pair_scale=bucket.pair_scale_dev,
                    )
                _record_wrangler_executor(
                    wrangler,
                    ctx,
                    (
                        "list1_canon_csr",
                        "local",
                        nq_cap,
                        local_wg,
                        work_dtype.str,
                        bool(accumulate),
                        "gpu",
                    ),
                    sched,
                )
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
            gpu_sched = list1_canon_csr_gpu_schedule("gpu", gpu_in_wg, gpu_out_wg)
            try:
                last_evt = gpu_sched.launch(
                    queue,
                    wait_for=[last_evt] if last_evt is not None else None,
                    checking_once=(
                        "case_inv_perm",
                        "case_fwd_perm",
                        "box_gather_idx",
                        "target_gather_idx",
                        "pair_sbox",
                        "pair_mat_id",
                        "pair_case",
                        "pair_scale",
                    ),
                    auto_events=True,
                    canon_mats=canon_mats_dev,
                    mode_coefs=mode_coefs_dev,
                    result=out_pot_dev,
                    case_inv_perm=orbit_dev.case_inv_perm_dev,
                    case_fwd_perm=orbit_dev.case_fwd_perm_dev,
                    box_gather_idx=box_gather_idx,
                    target_gather_idx=target_gather_idx,
                    pair_sbox=Rows(pair_sbox_rows, offsets=plan.csr_starts_dev),
                    pair_mat_id=Rows(pair_mat_id_rows, offsets=plan.csr_starts_dev),
                    pair_case=Rows(pair_case_rows, offsets=plan.csr_starts_dev),
                    pair_scale=Rows(pair_scale_rows, offsets=plan.csr_starts_dev),
                    accumulate=bool(accumulate),
                )
                _record_wrangler_executor(
                    wrangler,
                    ctx,
                    ("list1_canon_csr", (gpu_in_wg, gpu_out_wg), "gpu"),
                    gpu_sched,
                )
            except cl.LogicError as exc:
                if exc.code == cl.status_code.INVALID_WORK_GROUP_SIZE:
                    transform_kind = "cpu"
                    gpu_in_wg, gpu_out_wg = 0, 1
                    _run_cpu_main()
                else:
                    raise

    # 2. Optional 2D Laplace rank-1 logarithmic displacement term
    if has_disp:
        disp_sched = list1_box_disp_mass_schedule()
        _record_wrangler_executor(wrangler, ctx, ("box_disp_mass",), disp_sched)
        disp_sched_spec = specialize_schedule(
            disp_sched,
            ("T_coef", coef_dtype),
            ("T_mat", mat_dtype),
            ("T_work", work_dtype),
        )
        box_disp_mass_dev = cla.empty(queue, (plan.n_active_boxes,), dtype=work_dtype)
        last_evt = disp_sched_spec.launch(
            queue,
            wait_for=[last_evt] if last_evt is not None else None,
            checking_once=("box_gather_idx",),
            auto_events=True,
            mode_coefs=mode_coefs_dev,
            box_gather_idx=box_gather_idx,
            mode_nmlz0=orbit_dev.mode_nmlz0_dev,
            disp_source_factor=plan.disp_source_factor_dev,
            box_disp_mass=box_disp_mass_dev,
        )

        add_disp_sched = list1_add_disp_schedule(
            transform_kind, gpu_in_wg, gpu_out_wg
        )
        _record_wrangler_executor(
            wrangler,
            ctx,
            ("list1_add_disp", (gpu_in_wg, gpu_out_wg), transform_kind),
            add_disp_sched,
        )
        add_disp_sched_spec = specialize_schedule(
            add_disp_sched,
            ("T_res", np.dtype(out_pot_dev.dtype)),
            ("T_work", work_dtype),
            ("accumulate", True),
        )
        last_evt = add_disp_sched_spec.launch(
            queue,
            wait_for=[last_evt] if last_evt is not None else None,
            checking_once=("target_gather_idx", "pair_sbox"),
            auto_events=True,
            result=out_pot_dev,
            target_gather_idx=target_gather_idx,
            pair_sbox=Rows(pair_sbox_rows, offsets=plan.csr_starts_dev),
            box_disp_mass=box_disp_mass_dev,
        )

    # 3. Optional exterior normalizer contribution (potential_kind == 2)
    if has_ext:
        add_ext_sched = list1_add_ext_schedule(
            transform_kind, gpu_in_wg, gpu_out_wg
        )
        _record_wrangler_executor(
            wrangler,
            ctx,
            ("list1_add_ext", (gpu_in_wg, gpu_out_wg), transform_kind),
            add_ext_sched,
        )
        last_evt = add_ext_sched.launch(
            queue,
            wait_for=[last_evt] if last_evt is not None else None,
            checking_once=("target_gather_idx", "target_ext_table_lev"),
            auto_events=True,
            mode_coefs=mode_coefs_dev,
            result=out_pot_dev,
            target_gather_idx=target_gather_idx,
            ext_nmlz=orbit_dev.exterior_mode_nmlz_dev,
            target_ext_table_lev=plan.target_ext_table_lev_dev,
            target_ext_scale=plan.target_ext_scale_dev,
            accumulate=True,
        )

    if last_evt is not None:
        evt = last_evt
    else:
        marker_wait = collect_events(None, out_pot_dev, mode_coefs_dev)
        evt = cl.enqueue_marker(queue, wait_for=marker_wait or None)
    if out_is_dev:
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return out_pot_dev, evt

    evt.wait()
    out_pot[...] = out_pot_dev.get(queue=queue)
    return out_pot, evt


# }}}


# {{{ Shared table-driven List 1 dispatch


def _list1_eval_dtype(configured_dtype, out_kernel):
    """The dtype List 1 evaluates *out_kernel* in, given the wrangler's dtype."""
    configured_dtype = np.dtype(configured_dtype)
    if out_kernel.is_complex_valued:
        if configured_dtype.kind == "c":
            return configured_dtype
        return np.complex64 if configured_dtype == np.float32 else np.complex128
    if configured_dtype.kind == "f":
        return configured_dtype
    return np.float32 if configured_dtype == np.complex64 else np.float64


def apply_list1_tables(
    wrangler,
    *,
    queue,
    tree,
    out_pot,
    out_kernel,
    near_field_tables,
    list1_extra_kwargs,
    table_root_extent,
    table_starting_level,
    target_boxes,
    neighbor_source_boxes_starts,
    neighbor_source_boxes_lists,
    mode_coefs,
):
    """Evaluate the List 1 contribution of *near_field_tables* into *out_pot*.

    :arg wrangler: the calling wrangler; read for ``dtype``,
        ``source_extra_kwargs``, ``potential_kind``, the layout validation
        cache, and the near-field payload cache.
    :arg tree: the device tree the boxes and particles refer to.
    :arg near_field_tables: the tables of *out_kernel*, coarsest level first.
    :arg table_root_extent: source box extent of the first table, as the
        caller defines it.
    :arg table_starting_level: tree level the first table is built for.
    :returns: ``(result, event)`` from the evaluator.  All inputs must already
        be on the device; *result* is *out_pot* updated in place.
    """
    extra_kwargs = dict(list1_extra_kwargs) if list1_extra_kwargs else {}
    list1_backend = extra_kwargs.get("list1_backend", "auto")
    if list1_backend not in ("auto", "loopy"):
        raise ValueError(
            f"unknown list1_backend={list1_backend!r}; expected 'auto' or 'loopy'"
        )
    list1_transform = extra_kwargs.get("list1_transform", "auto")
    if list1_transform not in ("auto", "cpu", "gpu"):
        raise ValueError(
            f"unknown list1_transform={list1_transform!r}; "
            "expected 'auto', 'cpu', or 'gpu'"
        )

    table0 = near_field_tables[0]
    n_tables = len(near_field_tables)

    if n_tables > 1:
        val_cache = wrangler._table_layout_validation_cache
        min_lev_key = (
            "min_lev",
            _array_layout_cache_token(target_boxes, queue),
            float(table0.source_box_extent),
        )
        if val_cache is None or min_lev_key not in val_cache:
            min_lev = np.min(tree.box_levels.get(queue)[target_boxes.get(queue)])
            largest_cell_extent = tree.root_extent * 0.5**min_lev
            if not table0.source_box_extent >= (largest_cell_extent - 1e-15):
                raise RuntimeError(
                    "Insufficient list of tables: the "
                    "coarsest level mesh cells at level "
                    + str(min_lev)
                    + " are not covered."
                )
            if val_cache is not None:
                val_cache.add(min_lev_key)

    symmetry_source_direction = _extract_symmetry_source_direction(
        out_kernel,
        wrangler.source_extra_kwargs,
        queue,
    )
    for table in near_field_tables:
        table.symmetry_source_direction = symmetry_source_direction

    eval_dtype = _list1_eval_dtype(wrangler.dtype, out_kernel)
    repr_cache = getattr(wrangler, "_kernel_repr_cache", None)
    if repr_cache is not None:
        out_knl_repr = repr_cache.get(out_kernel)
        if out_knl_repr is None:
            out_knl_repr = repr(out_kernel)
            repr_cache[out_kernel] = out_knl_repr
    else:
        out_knl_repr = repr(out_kernel)
    cache_key = (
        out_knl_repr,
        tuple(int(np.asarray(tbl.data).ctypes.data) for tbl in near_field_tables),
        tuple(int(np.asarray(tbl.data).size) for tbl in near_field_tables),
        tuple(_table_data_fingerprint(tbl.data) for tbl in near_field_tables),
        np.dtype(eval_dtype).str,
        None
        if symmetry_source_direction is None
        else tuple(np.asarray(symmetry_source_direction, dtype=float).tolist()),
    )
    payload = wrangler._get_cached_nearfield_payload(
        cache_key,
        queue,
        table0,
        near_field_tables,
        eval_dtype,
    )

    table_data_shapes = payload["table_data_shapes"]
    assert table_data_shapes["n_q_points"] == len(table0.mode_normalizers)

    policy = get_kernel_scaling_policy(
        out_kernel, n_tables, extra_kwargs, box_name="sbox"
    )
    scaling_info = scaling_power_and_log_flag(out_kernel, n_tables, extra_kwargs)
    if scaling_info is None:
        raise ValueError(
            f"unsupported custom List 1 scaling policy for {out_kernel!r}: "
            f"scaling_code={policy.scaling_code!r}, "
            f"displacement_code={policy.displacement_code!r}"
        )
    scaling_power, has_log_disp = scaling_info
    case_encoding_bias = float(
        extra_kwargs.get("case_encoding_bias", CASE_ENCODING_BIAS_DEFAULT)
    )

    check_single_table_source_levels(
        queue,
        policy,
        neighbor_source_boxes_lists,
        tree.box_levels,
        table_starting_level,
        validation_cache=wrangler._table_layout_validation_cache,
    )
    warn_case_encoding_drift(
        queue=queue,
        dim=int(out_kernel.dim),
        box_centers=tree.box_centers,
        box_levels=tree.box_levels,
        root_extent=float(tree.root_extent),
        target_boxes=target_boxes,
        neighbor_source_boxes_starts=neighbor_source_boxes_starts,
        neighbor_source_boxes_lists=neighbor_source_boxes_lists,
        encoding_shift=int(payload["shift"]),
        warn_tol=extra_kwargs.get("case_encoding_warn_tol"),
    )

    list1_buf_cache = getattr(wrangler, "_list1_tree_buf_cache", None)
    if list1_buf_cache is None:
        list1_buf_cache = {}
        wrangler._list1_tree_buf_cache = list1_buf_cache

    local_ids_key = (
        "local_ids",
        _array_layout_cache_token(tree.sorted_target_ids, queue),
        int(table0.n_q_points),
    )
    particle_local_ids = list1_buf_cache.get(local_ids_key)
    if particle_local_ids is None:
        particle_local_ids = _compute_box_local_ids(queue, tree, table0.n_q_points)
        list1_buf_cache[local_ids_key] = particle_local_ids

    _validate_table_box_particle_layout_cached(
        queue,
        tree,
        target_boxes,
        neighbor_source_boxes_lists,
        table0.n_q_points,
        wrangler._table_layout_validation_cache,
    )

    aligned_nboxes = tree.box_centers.shape[1]
    counts_key = (
        "counts_nonchild",
        _array_layout_cache_token(tree.box_target_counts_nonchild, queue),
        int(aligned_nboxes),
    )
    counts_nonchild_dev = list1_buf_cache.get(counts_key)
    if counts_nonchild_dev is None:
        counts_host = np.zeros(aligned_nboxes, dtype=np.int32)
        counts_host[: len(tree.box_target_counts_nonchild)] = (
            tree.box_target_counts_nonchild.get(queue)
        )
        counts_nonchild_dev = cla.to_device(queue, counts_host)
        list1_buf_cache[counts_key] = counts_nonchild_dev

    orbit_data = payload["get_grouped_orbit_matrices"]()
    orbit_dev = payload.get("canon_orbit_dev")
    if orbit_dev is None or payload.get("canon_orbit_owner") is not orbit_data:
        orbit_dev = upload_grouped_orbit_matrices(queue, orbit_data)
        payload["canon_orbit_owner"] = orbit_data
        payload["canon_orbit_dev"] = orbit_dev
        payload["list1_loopy_plans"] = OrderedDict()

    plan_cache: OrderedDict = payload.setdefault("list1_loopy_plans", OrderedDict())
    plan_key = (
        _array_layout_cache_token(target_boxes, queue),
        _array_layout_cache_token(neighbor_source_boxes_starts, queue),
        _array_layout_cache_token(neighbor_source_boxes_lists, queue),
        _array_layout_cache_token(tree.box_target_starts, queue),
        float(table_root_extent),
        int(table_starting_level),
        case_encoding_bias,
        scaling_power,
        has_log_disp,
        policy.mode == "per_level_tables",
        int(wrangler.potential_kind),
    )
    if plan_key in plan_cache:
        plan = plan_cache[plan_key]
        plan_cache.move_to_end(plan_key)
    else:
        plan = build_list1_loopy_plan(
            queue=queue,
            orbit_data=orbit_data,
            box_centers=tree.box_centers.get(queue),
            box_levels=tree.box_levels.get(queue),
            box_target_starts=tree.box_target_starts.get(queue),
            box_target_counts=counts_nonchild_dev.get(queue),
            particle_local_ids=particle_local_ids.get(queue),
            target_boxes=target_boxes.get(queue),
            neighbor_source_boxes_starts=neighbor_source_boxes_starts.get(queue),
            neighbor_source_boxes_lists=neighbor_source_boxes_lists.get(queue),
            root_extent=float(tree.root_extent),
            table_root_extent=float(table_root_extent),
            table_starting_level=int(table_starting_level),
            case_encoding_bias=case_encoding_bias,
            scaling_power=scaling_power,
            has_log_disp=has_log_disp,
            per_level_tables=(policy.mode == "per_level_tables"),
            potential_kind=int(wrangler.potential_kind),
        )
        if plan is None:
            raise RuntimeError(
                "List 1 canonical-orbit evaluation requires full quadrature "
                "boxes (0 or n_q particles per active box)."
            )
        plan_cache[plan_key] = plan
        while len(plan_cache) > 8:
            plan_cache.popitem(last=False)

    return execute_list1_loopy(
        wrangler=wrangler,
        queue=queue,
        orbit_data=orbit_data,
        orbit_dev=orbit_dev,
        plan=plan,
        mode_coefs=mode_coefs,
        out_pot=out_pot,
        transform=list1_transform,
    )


# }}}


# {{{ Fused point-quadrature List 1 correction


def _validate_near_field_tables(
    near_field_table: NearFieldInteractionTable | Sequence[NearFieldInteractionTable],
    *,
    quad_order: int | None,
    potential_kind: int,
    caller: str,
) -> tuple[list[NearFieldInteractionTable], int, int, float]:
    """Validate normalized near-field tables and return ``(tables, dim, q_order, ext0)``."""
    tables = _normalize_table_list(near_field_table)
    table0 = tables[0]
    dim = int(table0.dim)
    q_order = int(table0.quad_order) if quad_order is None else int(quad_order)
    table0_extent = float(table0.source_box_extent)
    for idx, tbl in enumerate(tables):
        if not tbl.is_built:
            raise RuntimeError(
                f"NearFieldInteractionTable must be built before passing to {caller}"
            )
        if int(tbl.dim) != dim or int(tbl.quad_order) != q_order:
            raise ValueError(
                f"near_field_table[{idx}] has dim={tbl.dim}, "
                f"quad_order={tbl.quad_order}; expected dim={dim}, "
                f"quad_order={q_order}"
            )
        expected_ext = table0_extent * (0.5**idx)
        if abs(float(tbl.source_box_extent) - expected_ext) > 1e-12 * max(
            expected_ext, 1.0
        ):
            raise ValueError(
                f"near_field_table[{idx}] extent {tbl.source_box_extent} != "
                f"expected dyadic extent {expected_ext}"
            )
    if potential_kind == 2:
        for idx, tbl in enumerate(tables):
            ext_vals = np.asarray(tbl.kernel_exterior_normalizers)
            if (
                ext_vals.shape != (tbl.n_q_points,)
                or not np.all(np.isfinite(ext_vals))
                or np.any(ext_vals.imag != 0)
                or np.any(ext_vals.real <= 0)
            ):
                raise ValueError(
                    f"near_field_table[{idx}] requires finite, real, positive "
                    "kernel_exterior_normalizers at every target for "
                    "potential_kind=2; call build_kernel_exterior_normalizer_table"
                )
    return tables, dim, q_order, table0_extent


def _extract_list1_tree_host(
    queue: cl.CommandQueue, tree: Any, trav: Any
) -> dict[str, Any]:
    """Extract List 1 tree/traversal host arrays and active source level bounds."""
    box_levels = to_host(queue, tree.box_levels).astype(np.int32)
    box_centers = to_host(queue, tree.box_centers).astype(np.float64)
    box_target_starts = to_host(queue, tree.box_target_starts).astype(np.int64)
    raw_counts = to_host(queue, tree.box_target_counts_nonchild).astype(np.int32)
    counts_nonchild = np.zeros(int(box_centers.shape[1]), dtype=np.int32)
    counts_nonchild[: len(raw_counts)] = raw_counts

    target_boxes = to_host(queue, trav.target_boxes).astype(np.int32)
    starts = to_host(queue, trav.neighbor_source_boxes_starts).astype(np.int64)
    lists = to_host(queue, trav.neighbor_source_boxes_lists).astype(np.int32)

    active_src_boxes = (
        lists[counts_nonchild[lists] > 0]
        if lists.size
        else target_boxes[counts_nonchild[target_boxes] > 0]
    )
    max_tree_lev = int(np.max(box_levels)) if box_levels.size else 0
    if active_src_boxes.size:
        min_src_lev = int(np.min(box_levels[active_src_boxes]))
        max_src_lev = int(np.max(box_levels[active_src_boxes]))
    else:
        min_src_lev = max_tree_lev
        max_src_lev = max_tree_lev
    return {
        "box_levels": box_levels,
        "box_centers": box_centers,
        "box_target_starts": box_target_starts,
        "raw_counts": raw_counts,
        "counts_nonchild": counts_nonchild,
        "target_boxes": target_boxes,
        "starts": starts,
        "lists": lists,
        "max_tree_lev": max_tree_lev,
        "min_src_lev": min_src_lev,
        "max_src_lev": max_src_lev,
    }


def _finalize_fused_list1_orbit_plan(
    queue: cl.CommandQueue,
    tree: Any,
    raw_orbit: GroupedOrbitMatrices,
    th: dict[str, Any],
    *,
    fused_mats: np.ndarray,
    fused_mode_nmlz: np.ndarray,
    fused_ext_nmlz: np.ndarray,
    n_q: int,
    dim: int,
    root_extent: float,
    potential_kind: int,
    case_encoding_bias: float,
    caller: str,
) -> tuple[GroupedOrbitMatrices, GroupedOrbitDeviceData, List1CanonicalCSRPlan]:
    """Pack fused per-level canonical matrices, upload to device, and build the CSR plan."""
    min_src_lev = int(th["min_src_lev"])
    orbit_data = GroupedOrbitMatrices(
        canonical_matrices=np.ascontiguousarray(fused_mats),
        case_to_orbit=raw_orbit.case_to_orbit,
        case_fwd_perm=raw_orbit.case_fwd_perm,
        case_inv_perm=raw_orbit.case_inv_perm,
        case_sign=raw_orbit.case_sign,
        mode_nmlz=np.ascontiguousarray(fused_mode_nmlz),
        exterior_mode_nmlz=np.ascontiguousarray(fused_ext_nmlz),
        case_indices=raw_orbit.case_indices,
        encoding_base=raw_orbit.encoding_base,
        encoding_shift=raw_orbit.encoding_shift,
        n_q_points=n_q,
        n_tables=int(fused_mats.shape[0]),
        dim=dim,
        canon_cases=raw_orbit.canon_cases,
    )
    orbit_dev = upload_grouped_orbit_matrices(queue, orbit_data)
    particle_local_ids = _compute_box_local_ids(queue, tree, n_q)
    list1_plan = build_list1_loopy_plan(
        queue=queue,
        orbit_data=orbit_data,
        box_centers=th["box_centers"],
        box_levels=th["box_levels"],
        box_target_starts=th["box_target_starts"],
        box_target_counts=th["counts_nonchild"],
        particle_local_ids=np.asarray(particle_local_ids.get(queue), dtype=np.int32),
        target_boxes=th["target_boxes"],
        neighbor_source_boxes_starts=th["starts"],
        neighbor_source_boxes_lists=th["lists"],
        root_extent=root_extent,
        table_root_extent=root_extent * (0.5**min_src_lev),
        table_starting_level=min_src_lev,
        case_encoding_bias=float(case_encoding_bias),
        scaling_power=0,
        has_log_disp=False,
        per_level_tables=True,
        potential_kind=potential_kind,
    )
    if list1_plan is None:
        raise ValueError(
            f"{caller} requires every non-empty leaf box to hold "
            f"exactly {n_q} quadrature nodes"
        )
    return orbit_data, orbit_dev, list1_plan


class FusedPointQuadList1Correction:
    """Portable device-resident fused ``(M_vol - M_pt_quad)`` Loopy List 1 corrector.

    Shared by :class:`~volumential.fmm.flatiron.FlatironFMMVolumeSolver` and
    :class:`~volumential.dmk.pydmk_backend.PyDMKVolumeSolver`.  Precomputes, for
    every active source leaf level and every canonical List 1 orbit, the exact
    difference between Volumential's singular volume integral matrix and the
    punctured Gauss--Legendre point-quadrature matrix:

    .. math::

        M^{\\mathrm{corr}}_{\\ell_s, c_0}[s, t]
        = T^{(G)}_{\\ell_s, c_0}[s, t]
          - \\begin{cases}
              0 & \\text{self box and } s = t, \\\\
              G(\\mathbf{x}_t - \\mathbf{y}_s) w_s & \\text{otherwise},
            \\end{cases}

    and applies it on device in a single transformed Loopy pass via
    :func:`execute_list1_loopy`.
    """

    def __init__(
        self,
        queue: cl.CommandQueue,
        tree: Any,
        trav: Any,
        near_field_table: (
            NearFieldInteractionTable | Sequence[NearFieldInteractionTable]
        ),
        eval_kernel_fn: Callable[[np.ndarray], np.ndarray],
        *,
        eval_dtype: np.dtype,
        scale_rule: str = "none",
        scaling_power: float = 2.0,
        log_coeff: float = 0.0,
        quad_order: int | None = None,
        potential_kind: int = 1,
        transform: str = "auto",
        case_encoding_bias: float = 1e-4,
    ) -> None:
        if potential_kind not in (1, 2):
            raise ValueError(f"potential_kind must be 1 or 2, got {potential_kind!r}")
        if transform not in ("auto", "cpu", "gpu"):
            raise ValueError(
                f"unknown transform={transform!r}; expected 'auto', 'cpu', or 'gpu'"
            )
        if scale_rule not in ("none", "homogeneous", "log_const", "biharmonic_2d"):
            raise ValueError(f"unknown scale_rule={scale_rule!r}")

        tables, dim, q_order, table0_extent = _validate_near_field_tables(
            near_field_table,
            quad_order=quad_order,
            potential_kind=potential_kind,
            caller="FusedPointQuadList1Correction",
        )
        table0 = tables[0]

        self.queue = queue
        self.dim = dim
        self.quad_order = q_order
        self.n_q = int(table0.n_q_points)
        self.potential_kind = int(potential_kind)
        self.transform = transform
        self.eval_dtype = np.dtype(eval_dtype)

        raw_orbit = _unpack_raw_orbit_matrices(tables, self.eval_dtype)
        canon_cases = raw_orbit.canon_cases
        assert canon_cases is not None

        root_extent = float(tree.root_extent)
        th = _extract_list1_tree_host(queue, tree, trav)
        box_levels = th["box_levels"]
        raw_counts = th["raw_counts"]
        min_src_lev = th["min_src_lev"]
        max_src_lev = th["max_src_lev"]

        table_starting_level = int(round(math.log2(root_extent / table0_extent)))

        # Canonical source & target coordinates at table0_extent
        y_s_ref = np.asarray(table0.q_points, dtype=np.float64)  # (n_q, dim)
        case_target_pts_ref = np.asarray(
            table0._get_case_target_points(), dtype=np.float64
        )  # (dim, n_cases, n_q)

        # Match tensor-product Gauss-Legendre weights to table0.q_points ordering
        gl_x, gl_w = np.polynomial.legendre.leggauss(q_order)
        xi_1d = 0.5 * gl_x
        w_1d = 0.5 * gl_w
        pts_tbl_unit = y_s_ref / table0_extent - 0.5
        w_tbl_unit = np.ones(self.n_q, dtype=np.float64)
        for ax in range(dim):
            idx_ax = np.argmin(
                np.abs(pts_tbl_unit[:, ax : ax + 1] - xi_1d[None, :]), axis=1
            )
            w_tbl_unit *= w_1d[idx_ax]
        w_table0_ref = (table0_extent**dim) * w_tbl_unit

        n_orbits = int(len(canon_cases))
        self_orbits = {
            o_idx
            for o_idx, c0_raw in enumerate(canon_cases.tolist())
            if all(int(v) == 0 for v in table0.interaction_case_vecs[int(c0_raw)])
        }
        self.self_orbit_indices = frozenset(self_orbits)
        self.min_src_lev = min_src_lev
        self.max_src_lev = max_src_lev

        n_active_levs = max_src_lev - min_src_lev + 1
        vol_mats = np.empty(
            (n_active_levs, n_orbits, self.n_q, self.n_q), dtype=self.eval_dtype
        )
        pt_quad_mats = np.empty(
            (n_active_levs, n_orbits, self.n_q, self.n_q), dtype=self.eval_dtype
        )
        fused_mats = np.empty(
            (n_active_levs, n_orbits, self.n_q, self.n_q), dtype=self.eval_dtype
        )
        fused_mode_nmlz = np.empty((n_active_levs, self.n_q), dtype=self.eval_dtype)
        fused_ext_nmlz = np.zeros((n_active_levs, self.n_q), dtype=self.eval_dtype)

        off_diag = ~np.eye(self.n_q, dtype=bool)

        for lev_idx, ell_s in enumerate(range(min_src_lev, max_src_lev + 1)):
            b_s = root_extent * (0.5**ell_s)
            ratio = b_s / table0_extent
            w_s = (b_s**dim) * w_tbl_unit

            if len(tables) > 1:
                t_idx = ell_s - table_starting_level
                if t_idx < 0 or t_idx >= len(tables):
                    raise ValueError(
                        f"near_field_table covers levels "
                        f"[{table_starting_level}, {table_starting_level + len(tables) - 1}], "
                        f"missing active leaf level {ell_s}"
                    )
                if abs(float(tables[t_idx].source_box_extent) - b_s) > 1e-12 * b_s:
                    raise ValueError(
                        f"near_field_table[{t_idx}] extent "
                        f"{tables[t_idx].source_box_extent} != box extent {b_s}"
                    )
                t_g = raw_orbit.canonical_matrices[t_idx].astype(
                    self.eval_dtype, copy=True
                )
                ext_s = raw_orbit.exterior_mode_nmlz[t_idx].astype(
                    self.eval_dtype, copy=True
                )
            else:
                if scale_rule == "none":
                    if abs(ratio - 1.0) > 1e-12:
                        raise ValueError(
                            f"Single near_field_table was built at "
                            f"source_box_extent={table0_extent}, which does not "
                            f"match active leaf extent {b_s} (level {ell_s}). "
                            "Pass a per-level list of tables covering all leaf levels."
                        )
                    t_g = raw_orbit.canonical_matrices[0].astype(
                        self.eval_dtype, copy=True
                    )
                    ext_s = raw_orbit.exterior_mode_nmlz[0].astype(
                        self.eval_dtype, copy=True
                    )
                elif scale_rule == "homogeneous":
                    scale = ratio**scaling_power
                    t_g = (
                        raw_orbit.canonical_matrices[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )
                    ext_s = (
                        raw_orbit.exterior_mode_nmlz[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )
                elif scale_rule == "log_const":
                    scale = ratio**scaling_power
                    t_g = (
                        raw_orbit.canonical_matrices[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )
                    if ratio != 1.0 and log_coeff != 0.0:
                        disp = log_coeff * scale * math.log(ratio)
                        t_g = t_g + disp * w_table0_ref[None, :, None]
                    ext_s = (
                        raw_orbit.exterior_mode_nmlz[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )
                else:
                    # 2D Biharmonic: G(alpha r) = alpha^2 G(r) + alpha^2 log(alpha) r^2 / (8*pi)
                    # Integrated over alpha B_0 (d(alpha y) = alpha^2 dy): net factor alpha^4.
                    scale = ratio**4
                    t_g = (
                        raw_orbit.canonical_matrices[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )
                    if ratio != 1.0:
                        disp_coeff = (0.125 / math.pi) * scale * math.log(ratio)
                        # Exact integral int_{B_0} ||x_t - y||^2 l_s(y) dy equals
                        # ||x_t - y_s||^2 * w_{0,s} for all q >= 2 (exact GL of degree q+1 <= 2q-1),
                        # and adds dim * b_0^2 / 12 * w_{0,s} for q == 1.
                        q1_extra = (
                            (dim * (table0_extent**2) / 12.0) if q_order == 1 else 0.0
                        )
                        for o_idx, c0_raw in enumerate(canon_cases.tolist()):
                            x_t_ref = case_target_pts_ref[:, int(c0_raw), :].T
                            dx_ref = x_t_ref[None, :, :] - y_s_ref[:, None, :]
                            r2_ref = np.sum(dx_ref * dx_ref, axis=2) + q1_extra
                            t_g[o_idx] = (
                                t_g[o_idx] + disp_coeff * r2_ref * w_table0_ref[:, None]
                            )
                    ext_s = (
                        raw_orbit.exterior_mode_nmlz[0].astype(
                            self.eval_dtype, copy=True
                        )
                        * scale
                    )

            fused_mode_nmlz[lev_idx] = w_s.astype(self.eval_dtype)
            if self.potential_kind == 2:
                fused_ext_nmlz[lev_idx] = ext_s

            for o_idx, c0_raw in enumerate(canon_cases.tolist()):
                c0 = int(c0_raw)
                x_t_ref = case_target_pts_ref[:, c0, :].T  # (n_q, dim)
                dx_st = (
                    ratio * (x_t_ref[None, :, :] - y_s_ref[:, None, :])
                ).transpose(2, 0, 1)  # (dim, n_q, n_q)

                if o_idx in self_orbits:
                    g_vals = np.zeros((self.n_q, self.n_q), dtype=self.eval_dtype)
                    g_vals[off_diag] = np.asarray(
                        eval_kernel_fn(np.ascontiguousarray(dx_st[:, off_diag])),
                        dtype=self.eval_dtype,
                    )
                else:
                    g_vals = np.asarray(
                        eval_kernel_fn(np.ascontiguousarray(dx_st.reshape(dim, -1))),
                        dtype=self.eval_dtype,
                    ).reshape(self.n_q, self.n_q)

                m_pt = g_vals * w_s[:, None]
                vol_mats[lev_idx, o_idx] = t_g[o_idx]
                pt_quad_mats[lev_idx, o_idx] = m_pt
                fused_mats[lev_idx, o_idx] = t_g[o_idx] - m_pt

        self.canonical_vol_matrices = vol_mats
        self.canonical_pt_quad_matrices = pt_quad_mats
        self.canonical_corr_matrices = fused_mats

        self.orbit_data, self.orbit_dev, list1_plan = _finalize_fused_list1_orbit_plan(
            queue,
            tree,
            raw_orbit,
            th,
            fused_mats=fused_mats,
            fused_mode_nmlz=fused_mode_nmlz,
            fused_ext_nmlz=fused_ext_nmlz,
            n_q=self.n_q,
            dim=dim,
            root_extent=root_extent,
            potential_kind=self.potential_kind,
            case_encoding_bias=case_encoding_bias,
            caller="FusedPointQuadList1Correction",
        )
        self.list1_plan = list1_plan

        # Exact tree-order quadrature weights derived from box extents & table0.q_points
        n_pts_val = int(tree.nsources)
        q_w_tree = np.zeros(n_pts_val, dtype=np.float64)
        box_gidx = np.asarray(list1_plan.box_gather_idx_dev.get(queue), dtype=np.int64)
        box_source_starts = to_host(queue, tree.box_source_starts).astype(np.int64)
        full_bids = np.flatnonzero(np.asarray(raw_counts) == self.n_q)
        if full_bids.size > 0 and list1_plan.n_active_boxes > 0:
            act_mins = np.min(box_gidx, axis=1)
            act_order = np.argsort(act_mins)
            act_sorted = act_mins[act_order]
            src_starts_full = box_source_starts[full_bids]
            pos = np.searchsorted(act_sorted, src_starts_full)
            in_b = pos < act_sorted.size
            matched = np.zeros(full_bids.size, dtype=bool)
            matched[in_b] = act_sorted[pos[in_b]] == src_starts_full[in_b]
            m_bids = full_bids[matched]
            if m_bids.size > 0:
                ai_arr = act_order[pos[matched]]
                b_l_arr = root_extent * (
                    0.5 ** box_levels[m_bids].astype(np.float64)
                )
                q_w_tree[box_gidx[ai_arr]] = (b_l_arr**dim)[:, None] * w_tbl_unit[None, :]
        self.q_weights_tree = q_w_tree

    def accumulate(
        self,
        density_tree_dev: cla.Array,
        out_pot_dev: cla.Array,
        *,
        queue: cl.CommandQueue | None = None,
        transform: str | None = None,
    ) -> cl.Event:
        """Accumulate the fused ``(M_vol - M_pt_quad) @ density`` correction into *out_pot_dev*."""
        q = self.queue if queue is None else queue
        tf = self.transform if transform is None else transform
        _, evt = execute_list1_loopy(
            wrangler=self,
            queue=q,
            orbit_data=self.orbit_data,
            orbit_dev=self.orbit_dev,
            plan=self.list1_plan,
            mode_coefs=density_tree_dev.reshape(int(density_tree_dev.size)),
            out_pot=out_pot_dev.reshape(int(out_pot_dev.size)),
            transform=tf,
            accumulate=True,
        )
        if evt not in out_pot_dev.events:
            out_pot_dev.add_event(evt)
        return evt


# }}}
