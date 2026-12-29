# SPDX-License-Identifier: MIT
"""Batched multi-RHS List 1 Loopty GEMM kernels and checked OpenCL schedules.

Defines the seven multi-RHS kernels (zeroing, 2D Laplace rank-1 displacement,
exterior normalizer, canonical-orbit CSR GEMM, and implicit-:math:`B_2`/:math:`B_3`
CSR GEMM) and their corresponding CPU/GPU schedules sharing table loads across
``tile_k`` simultaneous right-hand sides.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    Fin,
    Nat,
    Ragged,
    Schedule,
    kernel,
    reduce_sum,
    scratch,
)

from volumential.tables.list1._kernels import (
    T_coef,
    T_mat,
    T_res,
    T_work,
    n_active_boxes,
    n_cases,
    n_kg,
    n_mats,
    n_pts,
    n_q,
    n_rhs,
    n_tables,
    n_tboxes,
    q_ord,
    tile_k,
)
from volumential.tables.orbit_kernels import (
    _b2_perm_read,
    _b2_reflect_read,
    _b3_perm_read,
    _b3_reflect_read,
)


@kernel
def list1_zero_targets_batch(
    n_rhs: Nat,
    n_pts: Nat,
    n_q: Nat,
    result: Arr[Fin[n_rhs], Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
):
    """Zero target quadrature slots across all ``n_rhs`` right-hand sides."""
    for ti in target_gather_idx.dom:
        for k in result.dom:
            for t in target_gather_idx.dom[ti]:
                result[k, target_gather_idx[ti, t]] = 0.0


@kernel
def list1_box_disp_mass_batch(
    n_pts: Nat,
    n_q: Nat,
    n_active_boxes: Nat,
    mode_coefs: Arr[Fin[n_rhs], Fin[n_pts], T_coef],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    mode_nmlz0: Arr[Fin[n_q], T_mat],
    disp_source_factor: Arr[Fin[n_active_boxes], np.float64],
    box_disp_mass: Arr[Fin[n_rhs], Fin[n_active_boxes], T_work],
):
    """Compute per-box 2D Laplace rank-1 displacement masses for ``n_rhs`` RHSs."""
    for b in box_disp_mass.dom[0]:
        for k in box_disp_mass.dom:
            box_disp_mass[k, b] = disp_source_factor[b] * reduce_sum(
                mode_coefs[k, box_gather_idx[b, m]] * mode_nmlz0[m]
                for m in mode_nmlz0.dom
            )


@kernel
def list1_add_disp_batch(
    n_rhs: Nat,
    n_pts: Nat,
    n_q: Nat,
    n_active_boxes: Nat,
    result: Arr[Fin[n_rhs], Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    box_disp_mass: Arr[Fin[n_rhs], Fin[n_active_boxes], T_work],
    *,
    accumulate: Const[bool] = True,
):
    """Accumulate (or write) 2D Laplace rank-1 displacement sums across ``n_rhs`` RHSs."""
    for ti in target_gather_idx.dom:
        for k in result.dom:
            disp_sum = reduce_sum(
                box_disp_mass[k, pair_sbox[ti, p_d]]
                for p_d in pair_sbox.dom[ti]
            )
            for t in target_gather_idx.dom[ti]:
                if accumulate:
                    result[k, target_gather_idx[ti, t]] += disp_sum
                else:
                    result[k, target_gather_idx[ti, t]] = disp_sum


@kernel
def list1_add_ext_batch(
    n_rhs: Nat,
    n_pts: Nat,
    n_q: Nat,
    mode_coefs: Arr[Fin[n_rhs], Fin[n_pts], T_coef],
    result: Arr[Fin[n_rhs], Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    ext_nmlz: Arr[Fin[n_tables], Fin[n_q], T_mat],
    target_ext_table_lev: Arr[Fin[n_tboxes], Fin[n_tables]],
    target_ext_scale: Arr[Fin[n_tboxes], np.float64],
    *,
    accumulate: Const[bool] = True,
):
    """Accumulate (or write) exterior normalizer terms across ``n_rhs`` RHSs."""
    for ti in target_gather_idx.dom:
        for k in result.dom:
            for t in target_gather_idx.dom[ti]:
                idx = target_gather_idx[ti, t]
                val = (
                    mode_coefs[k, idx]
                    * ext_nmlz[target_ext_table_lev[ti], t]
                    * target_ext_scale[ti]
                )
                if accumulate:
                    result[k, idx] += val
                else:
                    result[k, idx] = val


@kernel
def list1_canon_csr_batch(
    n_q: Nat,
    n_pts: Nat,
    n_kg: Nat,
    canon_mats: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], T_mat],
    mode_coefs: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_coef],
    result: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_res],
    case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_case: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_cases]],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64],
    *,
    tile_k: Const[int] = 4,
    accumulate: Const[bool] = False,
    transposed: Const[bool] = False,
):
    """Batched canonical-orbit List 1 GEMM kernel sharing table loads across ``tile_k`` RHSs.

    Every entry of ``canon_mats`` and CSR pair metadata is loaded once and reused
    across ``tile_k`` simultaneous source densities held in private register
    accumulators, lifting arithmetic intensity by ``tile_k`` over single-RHS List 1.
    """
    for ti in target_gather_idx.dom:
        for kg in mode_coefs.dom:
            for t in target_gather_idx.dom[ti]:
                acc = scratch((tile_k,), dtype=T_res)
                for k0 in acc.dom:
                    acc[k0] = 0.0
                for p in pair_sbox.dom[ti]:
                    cid = pair_case[ti, p]
                    mid = pair_mat_id[ti, p]
                    sbox = pair_sbox[ti, p]
                    sc = pair_scale[ti, p]
                    tf = case_fwd_perm[cid, t]
                    for s in case_inv_perm.dom[0]:
                        m_val = (
                            canon_mats[mid, tf, s]
                            if transposed
                            else canon_mats[mid, s, tf]
                        )
                        p_idx = box_gather_idx[sbox, case_inv_perm[cid, s]]
                        w_val = sc * m_val
                        for ki in acc.dom:
                            acc[ki] += mode_coefs[kg, ki, p_idx] * w_val
                out_idx = target_gather_idx[ti, t]
                for ko in acc.dom:
                    if accumulate:
                        result[kg, ko, out_idx] += acc[ko]
                    else:
                        result[kg, ko, out_idx] = acc[ko]


@kernel
def list1_implicit_b2_csr_batch(
    n_pts: Nat,
    n_kg: Nat,
    canon_mats: Arr[
        Fin[n_mats], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_mat
    ],
    mode_coefs: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_coef],
    result: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_res],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    target_gather_idx: Arr[
        Fin[n_tboxes], Fin[q_ord], Fin[q_ord], Distinct[Fin[n_pts]]
    ],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_b_code: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64],
    *,
    tile_k: Const[int] = 4,
    accumulate: Const[bool] = False,
    transposed: Const[bool] = False,
):
    """Batched 2D implicit-:math:`B_2` List 1 GEMM kernel across ``tile_k`` RHSs."""
    for ti in target_gather_idx.dom:
        for kg in mode_coefs.dom:
            y_acc = scratch((tile_k, q_ord, q_ord), dtype=T_res)
            for kz in y_acc.dom:
                for z0, z1 in target_gather_idx.dom[ti]:
                    y_acc[kz, z0, z1] = 0.0
            for p in pair_sbox.dom[ti]:
                x_can = scratch((tile_k, q_ord, q_ord), dtype=T_res)
                y_can = scratch((tile_k, q_ord, q_ord), dtype=T_res)
                code = pair_b_code[ti, p]
                sw = code % 2
                sm = code // 2
                sbox = pair_sbox[ti, p]
                mid = pair_mat_id[ti, p]
                sc = pair_scale[ti, p]
                for kx in x_can.dom:
                    x_raw = scratch((q_ord, q_ord), dtype=T_res)
                    x_ref = scratch((q_ord, q_ord), dtype=T_res)
                    for s0, s1 in box_gather_idx.dom[0]:
                        x_raw[s0, s1] = (
                            sc * mode_coefs[kg, kx, box_gather_idx[sbox, s0, s1]]
                        )
                    for rf0, rf1 in box_gather_idx.dom[0]:
                        x_ref[rf0, rf1] = _b2_reflect_read(
                            x_raw, sm, q_ord, rf0, rf1
                        )
                    for c0, c1 in box_gather_idx.dom[0]:
                        x_can[kx, c0, c1] = _b2_perm_read(x_ref, sw, c0, c1)
                for ct0, ct1 in target_gather_idx.dom[ti]:
                    for ky0 in y_can.dom:
                        y_can[ky0, ct0, ct1] = 0.0
                    for cs0 in box_gather_idx.dom[0]:
                        for cs1 in box_gather_idx.dom[0, 0]:
                            m_val = (
                                canon_mats[mid, ct0, ct1, cs0, cs1]
                                if transposed
                                else canon_mats[mid, cs0, cs1, ct0, ct1]
                            )
                            for ki in y_can.dom:
                                y_can[ki, ct0, ct1] += x_can[ki, cs0, cs1] * m_val
                for ky in y_can.dom:
                    y_ref = scratch((q_ord, q_ord), dtype=T_res)
                    for r0, r1 in target_gather_idx.dom[ti]:
                        y_ref[r0, r1] = _b2_perm_read(y_can[ky], sw, r0, r1)
                    for a0, a1 in target_gather_idx.dom[ti]:
                        y_acc[ky, a0, a1] += _b2_reflect_read(
                            y_ref, sm, q_ord, a0, a1
                        )
            for ko in y_acc.dom:
                for o0, o1 in target_gather_idx.dom[ti]:
                    if accumulate:
                        result[kg, ko, target_gather_idx[ti, o0, o1]] += y_acc[
                            ko, o0, o1
                        ]
                    else:
                        result[kg, ko, target_gather_idx[ti, o0, o1]] = y_acc[
                            ko, o0, o1
                        ]


@kernel
def list1_implicit_b3_csr_batch(
    n_pts: Nat,
    n_kg: Nat,
    canon_mats: Arr[
        Fin[n_mats],
        Fin[q_ord],
        Fin[q_ord],
        Fin[q_ord],
        Fin[q_ord],
        Fin[q_ord],
        Fin[q_ord],
        T_mat,
    ],
    mode_coefs: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_coef],
    result: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_res],
    box_gather_idx: Arr[
        Fin[n_active_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[n_pts]
    ],
    target_gather_idx: Arr[
        Fin[n_tboxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], Distinct[Fin[n_pts]]
    ],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_b_code: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64],
    *,
    tile_k: Const[int] = 4,
    accumulate: Const[bool] = False,
    transposed: Const[bool] = False,
):
    """Batched 3D implicit-:math:`B_3` List 1 GEMM kernel across ``tile_k`` RHSs."""
    for ti in target_gather_idx.dom:
        for kg in mode_coefs.dom:
            y_acc = scratch((tile_k, q_ord, q_ord, q_ord), dtype=T_res)
            for kz in y_acc.dom:
                for z0, z1, z2 in target_gather_idx.dom[ti]:
                    y_acc[kz, z0, z1, z2] = 0.0
            for p in pair_sbox.dom[ti]:
                x_can = scratch((tile_k, q_ord, q_ord, q_ord), dtype=T_res)
                y_can = scratch((tile_k, q_ord, q_ord, q_ord), dtype=T_res)
                code = pair_b_code[ti, p]
                pidx = code % 8
                sm = code // 8
                sbox = pair_sbox[ti, p]
                mid = pair_mat_id[ti, p]
                sc = pair_scale[ti, p]
                for kx in x_can.dom:
                    x_raw = scratch((q_ord, q_ord, q_ord), dtype=T_res)
                    x_ref = scratch((q_ord, q_ord, q_ord), dtype=T_res)
                    for s0, s1, s2 in box_gather_idx.dom[0]:
                        x_raw[s0, s1, s2] = (
                            sc * mode_coefs[kg, kx, box_gather_idx[sbox, s0, s1, s2]]
                        )
                    for rf0, rf1, rf2 in box_gather_idx.dom[0]:
                        x_ref[rf0, rf1, rf2] = _b3_reflect_read(
                            x_raw, sm, q_ord, rf0, rf1, rf2
                        )
                    for c0, c1, c2 in box_gather_idx.dom[0]:
                        x_can[kx, c0, c1, c2] = _b3_perm_read(
                            x_ref, pidx, c0, c1, c2, inverse=False
                        )
                for ct0, ct1, ct2 in target_gather_idx.dom[ti]:
                    for ky0 in y_can.dom:
                        y_can[ky0, ct0, ct1, ct2] = 0.0
                    for cs0 in box_gather_idx.dom[0]:
                        for cs1 in box_gather_idx.dom[0, 0]:
                            for cs2 in box_gather_idx.dom[0, 0, 0]:
                                m_val = (
                                    canon_mats[mid, ct0, ct1, ct2, cs0, cs1, cs2]
                                    if transposed
                                    else canon_mats[
                                        mid, cs0, cs1, cs2, ct0, ct1, ct2
                                    ]
                                )
                                for ki in y_can.dom:
                                    y_can[ki, ct0, ct1, ct2] += (
                                        x_can[ki, cs0, cs1, cs2] * m_val
                                    )
                for ky in y_can.dom:
                    y_ref = scratch((q_ord, q_ord, q_ord), dtype=T_res)
                    for r0, r1, r2 in target_gather_idx.dom[ti]:
                        y_ref[r0, r1, r2] = _b3_perm_read(
                            y_can[ky], pidx, r0, r1, r2, inverse=True
                        )
                    for a0, a1, a2 in target_gather_idx.dom[ti]:
                        y_acc[ky, a0, a1, a2] += _b3_reflect_read(
                            y_ref, sm, q_ord, a0, a1, a2
                        )
            for ko in y_acc.dom:
                for o0, o1, o2 in target_gather_idx.dom[ti]:
                    if accumulate:
                        result[kg, ko, target_gather_idx[ti, o0, o1, o2]] += y_acc[
                            ko, o0, o1, o2
                        ]
                    else:
                        result[kg, ko, target_gather_idx[ti, o0, o1, o2]] = y_acc[
                            ko, o0, o1, o2
                        ]


@lru_cache(maxsize=64)
def list1_zero_targets_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_zero_targets_batch``."""
    k = list1_zero_targets_batch
    sched = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.t, wg)
            .on_groups(k.ti, axis=0)
            .on_groups(k.k, axis=1)
            .on_groups(k.t.outer, axis=2)
            .on_items(k.t.inner, axis=0)
        )
    return sched.on_groups(k.ti)


@lru_cache(maxsize=16)
def list1_box_disp_mass_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_box_disp_mass_batch``."""
    k = list1_box_disp_mass_batch
    sched = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.b, wg)
            .on_groups(k.b.outer, axis=0)
            .on_groups(k.k, axis=1)
            .on_items(k.b.inner, axis=0)
        )
    return sched.on_groups(k.b)


@lru_cache(maxsize=64)
def list1_add_disp_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_add_disp_batch``."""
    k = list1_add_disp_batch
    sched = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.t, wg)
            .on_groups(k.ti, axis=0)
            .on_groups(k.k, axis=1)
            .on_groups(k.t.outer, axis=2)
            .on_items(k.t.inner, axis=0)
        )
    return sched.on_groups(k.ti)


@lru_cache(maxsize=64)
def list1_add_ext_batch_schedule(
    transform_kind: str = "cpu", wg_size: int = 32
) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_add_ext_batch``."""
    k = list1_add_ext_batch
    sched = Schedule(k, target="opencl")
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.t, wg)
            .on_groups(k.ti, axis=0)
            .on_groups(k.k, axis=1)
            .on_groups(k.t.outer, axis=2)
            .on_items(k.t.inner, axis=0)
        )
    return sched.on_groups(k.ti)


@lru_cache(maxsize=64)
def list1_canon_csr_batch_schedule(
    transform_kind: str = "cpu",
    tile_k: int = 4,
    wg_size: int = 64,
    *,
    coef_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    res_dtype: np.dtype | type = np.float64,
    work_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transposed: bool = False,
) -> Schedule:
    """Build a checked CPU/GPU OpenCL schedule for ``list1_canon_csr_batch``."""
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    c_dt = np.dtype(coef_dtype)
    m_dt = np.dtype(mat_dtype)
    r_dt = np.dtype(res_dtype)
    del work_dtype
    k = list1_canon_csr_batch.specialize(
        T_coef=c_dt,
        T_mat=m_dt,
        T_res=r_dt,
        tile_k=tk,
        accumulate=bool(accumulate),
        transposed=bool(transposed),
    )
    sched = (
        Schedule(k, target="opencl")
        .set_memory(k.acc, "private")
        .unroll(k.k0)
        .unroll(k.ki)
        .unroll(k.ko)
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.t, wg)
            .on_groups(k.ti, axis=0)
            .on_groups(k.kg, axis=1)
            .on_groups(k.t.outer, axis=2)
            .on_items(k.t.inner, axis=0)
        )
    return sched.on_groups(k.ti, axis=0).on_groups(k.kg, axis=1)


@lru_cache(maxsize=64)
def list1_implicit_b2_csr_batch_schedule(
    q_order: int,
    transform_kind: str = "cpu",
    tile_k: int = 4,
    wg_size: int = 32,
    *,
    coef_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    res_dtype: np.dtype | type = np.float64,
    work_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transposed: bool = False,
) -> Schedule:
    """Build a checked CPU/GPU OpenCL schedule for ``list1_implicit_b2_csr_batch``."""
    q_val = int(q_order)
    tk = int(tile_k)
    if q_val < 1 or tk < 1:
        raise ValueError(f"q_order and tile_k must be >= 1, got {(q_order, tile_k)!r}")
    c_dt = np.dtype(coef_dtype)
    m_dt = np.dtype(mat_dtype)
    r_dt = np.dtype(res_dtype)
    del work_dtype
    k = list1_implicit_b2_csr_batch.specialize(
        T_coef=c_dt,
        T_mat=m_dt,
        T_res=r_dt,
        tile_k=tk,
        accumulate=bool(accumulate),
        transposed=bool(transposed),
    )
    sched = (
        Schedule(k, target="opencl")
        .assume(k.q_ord == q_val)
        .set_memory(k.y_acc, "private")
        .set_memory(k.x_raw, "private")
        .set_memory(k.x_ref, "private")
        .set_memory(k.x_can, "private")
        .set_memory(k.y_can, "private")
        .set_memory(k.y_ref, "private")
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.ti, wg)
            .on_groups(k.ti.outer, axis=0)
            .on_groups(k.kg, axis=1)
            .on_items(k.ti.inner, axis=0)
        )
    return sched.on_groups(k.ti, axis=0).on_groups(k.kg, axis=1)


@lru_cache(maxsize=64)
def list1_implicit_b3_csr_batch_schedule(
    q_order: int,
    transform_kind: str = "cpu",
    tile_k: int = 4,
    wg_size: int = 32,
    *,
    coef_dtype: np.dtype | type = np.float64,
    mat_dtype: np.dtype | type = np.float64,
    res_dtype: np.dtype | type = np.float64,
    work_dtype: np.dtype | type | None = None,
    accumulate: bool = False,
    transposed: bool = False,
) -> Schedule:
    """Build a checked CPU/GPU OpenCL schedule for ``list1_implicit_b3_csr_batch``."""
    q_val = int(q_order)
    tk = int(tile_k)
    if q_val < 1 or tk < 1:
        raise ValueError(f"q_order and tile_k must be >= 1, got {(q_order, tile_k)!r}")
    c_dt = np.dtype(coef_dtype)
    m_dt = np.dtype(mat_dtype)
    r_dt = np.dtype(res_dtype)
    del work_dtype
    k = list1_implicit_b3_csr_batch.specialize(
        T_coef=c_dt,
        T_mat=m_dt,
        T_res=r_dt,
        tile_k=tk,
        accumulate=bool(accumulate),
        transposed=bool(transposed),
    )
    sched = (
        Schedule(k, target="opencl")
        .assume(k.q_ord == q_val)
        .set_memory(k.y_acc, "private")
        .set_memory(k.x_raw, "private")
        .set_memory(k.x_ref, "private")
        .set_memory(k.x_can, "private")
        .set_memory(k.y_can, "private")
        .set_memory(k.y_ref, "private")
    )
    if transform_kind == "gpu":
        wg = max(1, int(wg_size))
        return (
            sched.split(k.ti, wg)
            .on_groups(k.ti.outer, axis=0)
            .on_groups(k.kg, axis=1)
            .on_items(k.ti.inner, axis=0)
        )
    return sched.on_groups(k.ti, axis=0).on_groups(k.kg, axis=1)

