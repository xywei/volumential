# SPDX-License-Identifier: MIT
"""Single-RHS Loopty ``@kernel`` definitions and OpenCL schedules for List 1.

Declares the shared Loopty symbolic :class:`~loopty.DType` and dimension handles
used across the List 1 subpackage together with the seven single-RHS canonical-orbit,
2D Laplace rank-1 displacement, exterior-normalizer, and cooperative ``__local``
GPU kernels and their checked schedule builders.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Nat,
    Ragged,
    Real,
    Schedule,
    dims,
    kernel,
    reduce_sum,
    scratch,
)

from volumential._runtime.schedule import nat_size_handle, parallel_2d


T_coef = DType("T_coef", default=Real, kind="inexact")
T_mat = DType("T_mat", default=Real, kind="inexact")
T_res = DType("T_res", default=Real, kind="inexact")
T_work = DType("T_work", default=Real, kind="inexact")

(
    n_pts,
    n_active_boxes,
    n_q,
    q_ord,
    n_tboxes,
    n_tables,
    n_mats,
    n_cases,
    n_b,
    max_pairs,
    pairs,
    n_rhs,
    n_kg,
    tile_k,
) = dims(
    "n_pts n_active_boxes n_q q_ord n_tboxes n_tables n_mats n_cases n_b max_pairs pairs n_rhs n_kg tile_k"
)


# {{{ Top-level loopty @kernel definitions & checked OpenCL schedules


@kernel
def list1_box_disp_mass(
    n_q: Nat,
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
    n_q: Nat,
    result: Arr[Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
):
    """Zero target quadrature slots prior to staged List 1 accumulation."""
    for ti in target_gather_idx.dom:
        for t in target_gather_idx.dom[ti]:
            result[target_gather_idx[ti, t]] = 0.0


@kernel
def list1_add_disp(
    n_q: Nat,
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
    n_q: Nat,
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
    n_q: Nat,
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
    y_t: Arr[Fin[n_tboxes], Fin[n_q], T_work],
    *,
    accumulate: Const[bool] = True,
):
    """Accumulate canonical-orbit List 1 CSR pairs into contiguous ``y_t`` and scatter once."""
    for ti in target_gather_idx.dom:
        for t0 in target_gather_idx.dom[ti]:
            y_t[ti, t0] = 0.0
        for p in pair_sbox.dom[ti]:
            x_s = scratch(case_inv_perm.dom[0], dtype=T_work)
            for t in case_inv_perm.dom[0]:
                x_s[t] = pair_scale[ti, p] * mode_coefs[
                    box_gather_idx[
                        pair_sbox[ti, p],
                        case_inv_perm[pair_case[ti, p], t],
                    ]
                ]
            for t1 in target_gather_idx.dom[ti]:
                y_t[ti, t1] += reduce_sum(
                    x_s[s]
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
    n_q: Nat,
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
    n_q: Nat,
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
    *,
    work_dtype: Const[str] = "float64",
    accumulate: Const[bool] = False,
):
    """Cooperative ``__local``-staged GPU List 1 kernel with coalesced ``canon_mats``."""
    x_loc = scratch(
        (pair_sbox.dom, pair_sbox.dom[0], case_inv_perm.dom[0]), dtype=work_dtype
    )
    for bi in target_gather_idx.dom:
        y_loc = scratch(target_gather_idx.dom[bi], dtype=work_dtype)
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
        .assume(nat_size_handle(kern, "n_q") == nq)
        .set_memory(kern.x_s, "private")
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
    k = list1_canon_local_gpu.specialize(
        work_dtype=w_dt.name, accumulate=bool(accumulate)
    )
    sched = Schedule(k, target="opencl")
    if nq_cap > wg:
        sched = sched.expand_reduction(k.y_loc, over=k.t)
    return (
        sched.assume(nat_size_handle(k, "n_q") <= nq_cap)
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
