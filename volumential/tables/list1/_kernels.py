# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
"""Loopty ``@kernel`` definitions and checked OpenCL schedules for List 1."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import loopty as lp
import numpy as np

from volumential._runtime.schedule import nat_size_handle, parallel_2d
from volumential.tables import orbit_kernels as _ok


Arr, Const, Distinct, DType, Fin, Nat, Ragged, Real, Schedule = (
    lp.Arr, lp.Const, lp.Distinct, lp.DType, lp.Fin, lp.Nat,
    lp.Ragged, lp.Real, lp.Schedule,
)
dims, kernel, reduce_sum, scratch = lp.dims, lp.kernel, lp.reduce_sum, lp.scratch
_b2_perm_read, _b2_reflect_read = _ok._b2_perm_read, _ok._b2_reflect_read
_b3_perm_read, _b3_reflect_read = _ok._b3_perm_read, _ok._b3_reflect_read


T_coef, T_mat, T_res, T_work = (
    DType(n, default=Real, kind="inexact") for n in ("T_coef", "T_mat", "T_res", "T_work")
)
(
    n_pts, n_active_boxes, n_q, q_ord, n_tboxes, n_tables, n_mats,
    n_cases, n_b, max_pairs, pairs, n_rhs, n_kg, tile_k,
) = dims("n_pts n_active_boxes n_q q_ord n_tboxes n_tables n_mats n_cases n_b max_pairs pairs n_rhs n_kg tile_k")


# {{{ Single-RHS canonical-orbit, displacement, exterior & implicit-Bd kernels


@kernel
def list1_box_disp_mass(
    n_q: Nat, mode_coefs: Arr[Fin[n_pts], T_coef], box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    mode_nmlz0: Arr[Fin[n_q], T_mat], disp_source_factor: Arr[Fin[n_active_boxes], np.float64],
    box_disp_mass: Arr[Fin[n_active_boxes], T_work],
):
    """Compute per-box 2D Laplace rank-1 displacement masses."""
    for b in box_disp_mass.dom:
        box_disp_mass[b] = disp_source_factor[b] * reduce_sum(
            mode_coefs[box_gather_idx[b, m]] * mode_nmlz0[m] for m in mode_nmlz0.dom
        )


@kernel
def list1_zero_targets(
    n_q: Nat, result: Arr[Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
):
    """Zero target quadrature slots prior to staged List 1 accumulation."""
    for ti in target_gather_idx.dom:
        for t in target_gather_idx.dom[ti]:
            result[target_gather_idx[ti, t]] = 0.0


@kernel
def list1_add_disp(
    n_q: Nat, result: Arr[Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    box_disp_mass: Arr[Fin[n_active_boxes], T_work], *, accumulate: Const[bool] = True,
):
    """Accumulate (or write) 2D Laplace rank-1 displacement sums into target slots."""
    for ti in target_gather_idx.dom:
        for t in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, t]] += reduce_sum(box_disp_mass[pair_sbox[ti, p_d]] for p_d in pair_sbox.dom[ti])
            else:
                result[target_gather_idx[ti, t]] = reduce_sum(box_disp_mass[pair_sbox[ti, p_d]] for p_d in pair_sbox.dom[ti])


@kernel
def list1_add_ext(
    n_q: Nat, mode_coefs: Arr[Fin[n_pts], T_coef], result: Arr[Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    ext_nmlz: Arr[Fin[n_tables], Fin[n_q], T_mat], target_ext_table_lev: Arr[Fin[n_tboxes], Fin[n_tables]],
    target_ext_scale: Arr[Fin[n_tboxes], np.float64], *, accumulate: Const[bool] = True,
):
    """Accumulate (or write) exterior normalizer contributions into target slots."""
    for ti in target_gather_idx.dom:
        for t in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, t]] += mode_coefs[target_gather_idx[ti, t]] * ext_nmlz[target_ext_table_lev[ti], t] * target_ext_scale[ti]
            else:
                result[target_gather_idx[ti, t]] = mode_coefs[target_gather_idx[ti, t]] * ext_nmlz[target_ext_table_lev[ti], t] * target_ext_scale[ti]


@kernel
def list1_canon_csr_cpu_staged(
    n_q: Nat, max_pairs: Nat, canon_mats_T: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], T_mat],
    mode_coefs: Arr[Fin[n_pts], T_coef], result: Arr[Fin[n_pts], T_res],
    case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]], case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pairs: Arr[Fin[n_tboxes], Fin[max_pairs]], pair_sbox: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_mats]], pair_case: Arr[Fin[n_tboxes], Fin[pairs], Fin[n_cases]],
    pair_scale: Arr[Fin[n_tboxes], Fin[pairs], np.float64], y_t: Arr[Fin[n_tboxes], Fin[n_q], T_work],
    *, accumulate: Const[bool] = True,
):
    """Accumulate canonical-orbit List 1 CSR pairs into contiguous ``y_t`` and scatter once."""
    for ti in target_gather_idx.dom:
        for t0 in target_gather_idx.dom[ti]:
            y_t[ti, t0] = 0.0
        for p in pair_sbox.dom[ti]:
            x_s = scratch(case_inv_perm.dom[0], dtype=T_work)
            for t in case_inv_perm.dom[0]:
                x_s[t] = pair_scale[ti, p] * mode_coefs[box_gather_idx[pair_sbox[ti, p], case_inv_perm[pair_case[ti, p], t]]]
            for t1 in target_gather_idx.dom[ti]:
                y_t[ti, t1] += reduce_sum(
                    x_s[s] * canon_mats_T[pair_mat_id[ti, p], case_fwd_perm[pair_case[ti, p], t1], s]
                    for s in case_inv_perm.dom[0]
                )
        for t2 in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, t2]] += y_t[ti, t2]
            else:
                result[target_gather_idx[ti, t2]] = y_t[ti, t2]


@kernel
def list1_canon_csr_gpu(
    n_q: Nat, canon_mats: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], T_mat],
    mode_coefs: Arr[Fin[n_pts], T_coef], result: Arr[Fin[n_pts], T_res],
    case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]], case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_case: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_cases]],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64], *, accumulate: Const[bool] = False,
):
    """Evaluate canonical-orbit List 1 CSR interactions with count-free Ragged CSR."""
    for ti in target_gather_idx.dom:
        for t in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, t]] += reduce_sum(
                    pair_scale[ti, p] * mode_coefs[box_gather_idx[pair_sbox[ti, p], case_inv_perm[pair_case[ti, p], s]]]
                    * canon_mats[pair_mat_id[ti, p], s, case_fwd_perm[pair_case[ti, p], t]]
                    for p in pair_sbox.dom[ti] for s in case_inv_perm.dom[0]
                )
            else:
                result[target_gather_idx[ti, t]] = reduce_sum(
                    pair_scale[ti, p] * mode_coefs[box_gather_idx[pair_sbox[ti, p], case_inv_perm[pair_case[ti, p], s]]]
                    * canon_mats[pair_mat_id[ti, p], s, case_fwd_perm[pair_case[ti, p], t]]
                    for p in pair_sbox.dom[ti] for s in case_inv_perm.dom[0]
                )


@kernel
def list1_canon_local_gpu(
    n_q: Nat, canon_mats: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], T_mat],
    mode_coefs: Arr[Fin[n_pts], T_coef], result: Arr[Fin[n_pts], T_res],
    case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]], case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_b], Fin[n_q], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_b], Fin[max_pairs], Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_b], Fin[max_pairs], Fin[n_mats]],
    pair_case: Arr[Fin[n_b], Fin[max_pairs], Fin[n_cases]],
    pair_scale: Arr[Fin[n_b], Fin[max_pairs], np.float64],
    *, work_dtype: Const[str] = "float64", accumulate: Const[bool] = False,
):
    """Cooperative ``__local``-staged GPU List 1 kernel with coalesced ``canon_mats``."""
    x_loc = scratch((pair_sbox.dom, pair_sbox.dom[0], case_inv_perm.dom[0]), dtype=work_dtype)
    for bi in target_gather_idx.dom:
        y_loc = scratch(target_gather_idx.dom[bi], dtype=work_dtype)
        for t0 in target_gather_idx.dom[bi]:
            y_loc[t0] = 0.0
        for p in pair_sbox.dom[bi]:
            for ms in case_inv_perm.dom[0]:
                x_loc[bi, p, ms] = pair_scale[bi, p] * mode_coefs[box_gather_idx[pair_sbox[bi, p], case_inv_perm[pair_case[bi, p], ms]]]
            for t in target_gather_idx.dom[bi]:
                y_loc[t] += reduce_sum(
                    x_loc[bi, p, s] * canon_mats[pair_mat_id[bi, p], s, case_fwd_perm[pair_case[bi, p], t]]
                    for s in case_inv_perm.dom[0]
                )
        for t_out in target_gather_idx.dom[bi]:
            if accumulate:
                result[target_gather_idx[bi, t_out]] += y_loc[t_out]
            else:
                result[target_gather_idx[bi, t_out]] = y_loc[t_out]


@kernel
def list1_implicit_b2_csr(
    canon_mats: Arr[Fin[n_mats], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_mat],
    mode_coefs: Arr[Fin[n_pts], T_coef], result: Arr[Fin[n_pts], T_res],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[q_ord], Fin[q_ord], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_b_code: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64],
    *, accumulate: Const[bool] = False, transposed: Const[bool] = False,
):
    """Zero-``case_fwd_perm`` 2D List 1 CSR kernel driven by 3-bit ``b_code``."""
    for ti in target_gather_idx.dom:
        y_acc = scratch((q_ord, q_ord), dtype=T_res)
        for z0, z1 in target_gather_idx.dom[ti]:
            y_acc[z0, z1] = 0.0
        for p in pair_sbox.dom[ti]:
            x_raw = scratch((q_ord, q_ord), dtype=T_res)
            x_ref = scratch((q_ord, q_ord), dtype=T_res)
            x_can = scratch((q_ord, q_ord), dtype=T_res)
            y_can = scratch((q_ord, q_ord), dtype=T_res)
            y_ref = scratch((q_ord, q_ord), dtype=T_res)
            code = pair_b_code[ti, p]
            sw, sm = code % 2, code // 2
            sbox, mid, sc = pair_sbox[ti, p], pair_mat_id[ti, p], pair_scale[ti, p]
            for s0, s1 in box_gather_idx.dom[0]:
                x_raw[s0, s1] = sc * mode_coefs[box_gather_idx[sbox, s0, s1]]
            for rf0, rf1 in box_gather_idx.dom[0]:
                x_ref[rf0, rf1] = _b2_reflect_read(x_raw, sm, q_ord, rf0, rf1)
            for c0, c1 in box_gather_idx.dom[0]:
                x_can[c0, c1] = _b2_perm_read(x_ref, sw, c0, c1)
            for ct0, ct1 in target_gather_idx.dom[ti]:
                if transposed:
                    y_can[ct0, ct1] = reduce_sum(x_can[cs0, cs1] * canon_mats[mid, ct0, ct1, cs0, cs1] for cs0 in box_gather_idx.dom[0] for cs1 in box_gather_idx.dom[0, 0])
                else:
                    y_can[ct0, ct1] = reduce_sum(x_can[cs0, cs1] * canon_mats[mid, cs0, cs1, ct0, ct1] for cs0 in box_gather_idx.dom[0] for cs1 in box_gather_idx.dom[0, 0])
            for r0, r1 in target_gather_idx.dom[ti]:
                y_ref[r0, r1] = _b2_perm_read(y_can, sw, r0, r1)
            for a0, a1 in target_gather_idx.dom[ti]:
                y_acc[a0, a1] += _b2_reflect_read(y_ref, sm, q_ord, a0, a1)
        for o0, o1 in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, o0, o1]] += y_acc[o0, o1]
            else:
                result[target_gather_idx[ti, o0, o1]] = y_acc[o0, o1]


@kernel
def list1_implicit_b3_csr(
    canon_mats: Arr[Fin[n_mats], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_mat],
    mode_coefs: Arr[Fin[n_pts], T_coef], result: Arr[Fin[n_pts], T_res],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_b_code: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64],
    *, accumulate: Const[bool] = False, transposed: Const[bool] = False,
):
    """Zero-``case_fwd_perm`` 3D List 1 CSR kernel driven by 6-bit ``b_code``."""
    for ti in target_gather_idx.dom:
        y_acc = scratch((q_ord, q_ord, q_ord), dtype=T_res)
        for z0, z1, z2 in target_gather_idx.dom[ti]:
            y_acc[z0, z1, z2] = 0.0
        for p in pair_sbox.dom[ti]:
            x_raw = scratch((q_ord, q_ord, q_ord), dtype=T_res)
            x_ref = scratch((q_ord, q_ord, q_ord), dtype=T_res)
            x_can = scratch((q_ord, q_ord, q_ord), dtype=T_res)
            y_can = scratch((q_ord, q_ord, q_ord), dtype=T_res)
            y_ref = scratch((q_ord, q_ord, q_ord), dtype=T_res)
            code = pair_b_code[ti, p]
            pidx, sm = code % 8, code // 8
            sbox, mid, sc = pair_sbox[ti, p], pair_mat_id[ti, p], pair_scale[ti, p]
            for s0, s1, s2 in box_gather_idx.dom[0]:
                x_raw[s0, s1, s2] = sc * mode_coefs[box_gather_idx[sbox, s0, s1, s2]]
            for rf0, rf1, rf2 in box_gather_idx.dom[0]:
                x_ref[rf0, rf1, rf2] = _b3_reflect_read(x_raw, sm, q_ord, rf0, rf1, rf2)
            for c0, c1, c2 in box_gather_idx.dom[0]:
                x_can[c0, c1, c2] = _b3_perm_read(x_ref, pidx, c0, c1, c2, inverse=False)
            for ct0, ct1, ct2 in target_gather_idx.dom[ti]:
                if transposed:
                    y_can[ct0, ct1, ct2] = reduce_sum(
                        x_can[cs0, cs1, cs2] * canon_mats[mid, ct0, ct1, ct2, cs0, cs1, cs2]
                        for cs0 in box_gather_idx.dom[0] for cs1 in box_gather_idx.dom[0, 0] for cs2 in box_gather_idx.dom[0, 0, 0]
                    )
                else:
                    y_can[ct0, ct1, ct2] = reduce_sum(
                        x_can[cs0, cs1, cs2] * canon_mats[mid, cs0, cs1, cs2, ct0, ct1, ct2]
                        for cs0 in box_gather_idx.dom[0] for cs1 in box_gather_idx.dom[0, 0] for cs2 in box_gather_idx.dom[0, 0, 0]
                    )
            for r0, r1, r2 in target_gather_idx.dom[ti]:
                y_ref[r0, r1, r2] = _b3_perm_read(y_can, pidx, r0, r1, r2, inverse=True)
            for a0, a1, a2 in target_gather_idx.dom[ti]:
                y_acc[a0, a1, a2] += _b3_reflect_read(y_ref, sm, q_ord, a0, a1, a2)
        for o0, o1, o2 in target_gather_idx.dom[ti]:
            if accumulate:
                result[target_gather_idx[ti, o0, o1, o2]] += y_acc[o0, o1, o2]
            else:
                result[target_gather_idx[ti, o0, o1, o2]] = y_acc[o0, o1, o2]


# }}}

# {{{ Batched multi-RHS List 1 GEMM kernels


@kernel
def list1_zero_targets_batch(
    n_rhs: Nat, n_pts: Nat, n_q: Nat, result: Arr[Fin[n_rhs], Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
):
    """Zero target quadrature slots across all ``n_rhs`` right-hand sides."""
    for ti in target_gather_idx.dom:
        for k in result.dom:
            for t in target_gather_idx.dom[ti]:
                result[k, target_gather_idx[ti, t]] = 0.0


@kernel
def list1_box_disp_mass_batch(
    n_pts: Nat, n_q: Nat, n_active_boxes: Nat, mode_coefs: Arr[Fin[n_rhs], Fin[n_pts], T_coef],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]], mode_nmlz0: Arr[Fin[n_q], T_mat],
    disp_source_factor: Arr[Fin[n_active_boxes], np.float64],
    box_disp_mass: Arr[Fin[n_rhs], Fin[n_active_boxes], T_work],
):
    """Compute per-box 2D Laplace rank-1 displacement masses for ``n_rhs`` RHSs."""
    for b in box_disp_mass.dom[0]:
        for k in box_disp_mass.dom:
            box_disp_mass[k, b] = disp_source_factor[b] * reduce_sum(
                mode_coefs[k, box_gather_idx[b, m]] * mode_nmlz0[m] for m in mode_nmlz0.dom
            )


@kernel
def list1_add_disp_batch(
    n_rhs: Nat, n_pts: Nat, n_q: Nat, n_active_boxes: Nat, result: Arr[Fin[n_rhs], Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    box_disp_mass: Arr[Fin[n_rhs], Fin[n_active_boxes], T_work], *, accumulate: Const[bool] = True,
):
    """Accumulate (or write) 2D Laplace rank-1 displacement sums across ``n_rhs`` RHSs."""
    for ti in target_gather_idx.dom:
        for k in result.dom:
            disp_sum = reduce_sum(box_disp_mass[k, pair_sbox[ti, p_d]] for p_d in pair_sbox.dom[ti])
            for t in target_gather_idx.dom[ti]:
                if accumulate:
                    result[k, target_gather_idx[ti, t]] += disp_sum
                else:
                    result[k, target_gather_idx[ti, t]] = disp_sum


@kernel
def list1_add_ext_batch(
    n_rhs: Nat, n_pts: Nat, n_q: Nat, mode_coefs: Arr[Fin[n_rhs], Fin[n_pts], T_coef],
    result: Arr[Fin[n_rhs], Fin[n_pts], T_res],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    ext_nmlz: Arr[Fin[n_tables], Fin[n_q], T_mat], target_ext_table_lev: Arr[Fin[n_tboxes], Fin[n_tables]],
    target_ext_scale: Arr[Fin[n_tboxes], np.float64], *, accumulate: Const[bool] = True,
):
    """Accumulate (or write) exterior normalizer terms across ``n_rhs`` RHSs."""
    for ti in target_gather_idx.dom:
        for k in result.dom:
            for t in target_gather_idx.dom[ti]:
                idx = target_gather_idx[ti, t]
                val = mode_coefs[k, idx] * ext_nmlz[target_ext_table_lev[ti], t] * target_ext_scale[ti]
                if accumulate:
                    result[k, idx] += val
                else:
                    result[k, idx] = val


@kernel
def list1_canon_csr_batch(
    n_q: Nat, n_pts: Nat, n_kg: Nat, canon_mats: Arr[Fin[n_mats], Fin[n_q], Fin[n_q], T_mat],
    mode_coefs: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_coef], result: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_res],
    case_inv_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]], case_fwd_perm: Arr[Fin[n_cases], Fin[n_q], Fin[n_q]],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[n_q], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[n_q], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_case: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_cases]],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64],
    *, tile_k: Const[int] = 4, accumulate: Const[bool] = False, transposed: Const[bool] = False,
):
    """Batched canonical-orbit List 1 GEMM kernel sharing table loads across ``tile_k`` RHSs."""
    for ti in target_gather_idx.dom:
        for kg in mode_coefs.dom:
            for t in target_gather_idx.dom[ti]:
                acc = scratch((tile_k,), dtype=T_res)
                for k0 in acc.dom:
                    acc[k0] = 0.0
                for p in pair_sbox.dom[ti]:
                    cid, mid, sbox, sc = pair_case[ti, p], pair_mat_id[ti, p], pair_sbox[ti, p], pair_scale[ti, p]
                    tf = case_fwd_perm[cid, t]
                    for s in case_inv_perm.dom[0]:
                        m_val = canon_mats[mid, tf, s] if transposed else canon_mats[mid, s, tf]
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
    n_pts: Nat, n_kg: Nat,
    canon_mats: Arr[Fin[n_mats], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_mat],
    mode_coefs: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_coef], result: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_res],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[q_ord], Fin[q_ord], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_b_code: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64],
    *, tile_k: Const[int] = 4, accumulate: Const[bool] = False, transposed: Const[bool] = False,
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
                sw, sm = code % 2, code // 2
                sbox, mid, sc = pair_sbox[ti, p], pair_mat_id[ti, p], pair_scale[ti, p]
                for kx in x_can.dom:
                    x_raw = scratch((q_ord, q_ord), dtype=T_res)
                    x_ref = scratch((q_ord, q_ord), dtype=T_res)
                    for s0, s1 in box_gather_idx.dom[0]:
                        x_raw[s0, s1] = sc * mode_coefs[kg, kx, box_gather_idx[sbox, s0, s1]]
                    for rf0, rf1 in box_gather_idx.dom[0]:
                        x_ref[rf0, rf1] = _b2_reflect_read(x_raw, sm, q_ord, rf0, rf1)
                    for c0, c1 in box_gather_idx.dom[0]:
                        x_can[kx, c0, c1] = _b2_perm_read(x_ref, sw, c0, c1)
                for ct0, ct1 in target_gather_idx.dom[ti]:
                    for ky0 in y_can.dom:
                        y_can[ky0, ct0, ct1] = 0.0
                    for cs0 in box_gather_idx.dom[0]:
                        for cs1 in box_gather_idx.dom[0, 0]:
                            m_val = canon_mats[mid, ct0, ct1, cs0, cs1] if transposed else canon_mats[mid, cs0, cs1, ct0, ct1]
                            for ki in y_can.dom:
                                y_can[ki, ct0, ct1] += x_can[ki, cs0, cs1] * m_val
                for ky in y_can.dom:
                    y_ref = scratch((q_ord, q_ord), dtype=T_res)
                    for r0, r1 in target_gather_idx.dom[ti]:
                        y_ref[r0, r1] = _b2_perm_read(y_can[ky], sw, r0, r1)
                    for a0, a1 in target_gather_idx.dom[ti]:
                        y_acc[ky, a0, a1] += _b2_reflect_read(y_ref, sm, q_ord, a0, a1)
            for ko in y_acc.dom:
                for o0, o1 in target_gather_idx.dom[ti]:
                    if accumulate:
                        result[kg, ko, target_gather_idx[ti, o0, o1]] += y_acc[ko, o0, o1]
                    else:
                        result[kg, ko, target_gather_idx[ti, o0, o1]] = y_acc[ko, o0, o1]


@kernel
def list1_implicit_b3_csr_batch(
    n_pts: Nat, n_kg: Nat,
    canon_mats: Arr[Fin[n_mats], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_mat],
    mode_coefs: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_coef], result: Arr[Fin[n_kg], Fin[tile_k], Fin[n_pts], T_res],
    box_gather_idx: Arr[Fin[n_active_boxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], Fin[n_pts]],
    target_gather_idx: Arr[Fin[n_tboxes], Fin[q_ord], Fin[q_ord], Fin[q_ord], Distinct[Fin[n_pts]]],
    pair_sbox: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_active_boxes]],
    pair_mat_id: Arr[Fin[n_tboxes], Ragged("pairs"), Fin[n_mats]],
    pair_b_code: Arr[Fin[n_tboxes], Ragged("pairs"), np.uint8],
    pair_scale: Arr[Fin[n_tboxes], Ragged("pairs"), np.float64],
    *, tile_k: Const[int] = 4, accumulate: Const[bool] = False, transposed: Const[bool] = False,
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
                pidx, sm = code % 8, code // 8
                sbox, mid, sc = pair_sbox[ti, p], pair_mat_id[ti, p], pair_scale[ti, p]
                for kx in x_can.dom:
                    x_raw = scratch((q_ord, q_ord, q_ord), dtype=T_res)
                    x_ref = scratch((q_ord, q_ord, q_ord), dtype=T_res)
                    for s0, s1, s2 in box_gather_idx.dom[0]:
                        x_raw[s0, s1, s2] = sc * mode_coefs[kg, kx, box_gather_idx[sbox, s0, s1, s2]]
                    for rf0, rf1, rf2 in box_gather_idx.dom[0]:
                        x_ref[rf0, rf1, rf2] = _b3_reflect_read(x_raw, sm, q_ord, rf0, rf1, rf2)
                    for c0, c1, c2 in box_gather_idx.dom[0]:
                        x_can[kx, c0, c1, c2] = _b3_perm_read(x_ref, pidx, c0, c1, c2, inverse=False)
                for ct0, ct1, ct2 in target_gather_idx.dom[ti]:
                    for ky0 in y_can.dom:
                        y_can[ky0, ct0, ct1, ct2] = 0.0
                    for cs0 in box_gather_idx.dom[0]:
                        for cs1 in box_gather_idx.dom[0, 0]:
                            for cs2 in box_gather_idx.dom[0, 0, 0]:
                                m_val = canon_mats[mid, ct0, ct1, ct2, cs0, cs1, cs2] if transposed else canon_mats[mid, cs0, cs1, cs2, ct0, ct1, ct2]
                                for ki in y_can.dom:
                                    y_can[ki, ct0, ct1, ct2] += x_can[ki, cs0, cs1, cs2] * m_val
                for ky in y_can.dom:
                    y_ref = scratch((q_ord, q_ord, q_ord), dtype=T_res)
                    for r0, r1, r2 in target_gather_idx.dom[ti]:
                        y_ref[r0, r1, r2] = _b3_perm_read(y_can[ky], pidx, r0, r1, r2, inverse=True)
                    for a0, a1, a2 in target_gather_idx.dom[ti]:
                        y_acc[ky, a0, a1, a2] += _b3_reflect_read(y_ref, sm, q_ord, a0, a1, a2)
            for ko in y_acc.dom:
                for o0, o1, o2 in target_gather_idx.dom[ti]:
                    if accumulate:
                        result[kg, ko, target_gather_idx[ti, o0, o1, o2]] += y_acc[ko, o0, o1, o2]
                    else:
                        result[kg, ko, target_gather_idx[ti, o0, o1, o2]] = y_acc[ko, o0, o1, o2]


# }}}

# {{{ Checked OpenCL schedule builders


def _p2d_schedule(k: Any, transform_kind: str, wg_size: int, outer_wg_size: int) -> Schedule:
    """Shared 2D ``(ti, t)`` OpenCL schedule builder."""
    return parallel_2d(k, k.ti, k.t, transform_kind, wg_size, outer_wg_size, allow_zero_wg=True)


def _ti_k_t_batch_schedule(k: Any, transform_kind: str, wg_size: int) -> Schedule:
    """Shared CPU/GPU OpenCL schedule over ``(ti, k, t)``."""
    sched = Schedule(k, target="opencl")
    return sched.split(k.t, max(1, int(wg_size))).on_groups(k.ti, axis=0).on_groups(k.k, axis=1).on_groups(k.t.outer, axis=2).on_items(k.t.inner, axis=0) if transform_kind == "gpu" else sched.on_groups(k.ti)


def _build_implicit_bd_schedule(
    kern: Any, q_order: int, transform_kind: str, wg_size: int, coef_dtype: np.dtype | type,
    mat_dtype: np.dtype | type, res_dtype: np.dtype | type, accumulate: bool, transposed: bool, *, tile_k: int | None = None,
) -> Schedule:
    """Shared CPU/GPU OpenCL schedule for single-RHS and batched implicit-:math:`B_d` CSR kernels."""
    q_val = int(q_order)
    if q_val < 1 or (tile_k is not None and int(tile_k) < 1):
        raise ValueError(f"q_order and tile_k must be >= 1, got {(q_order, tile_k)!r}")
    spec_kw: dict[str, Any] = {"T_coef": np.dtype(coef_dtype), "T_mat": np.dtype(mat_dtype), "T_res": np.dtype(res_dtype), "accumulate": bool(accumulate), "transposed": bool(transposed)}
    if tile_k is not None:
        spec_kw["tile_k"] = int(tile_k)
    k = kern.specialize(**spec_kw)
    sched = Schedule(k, target="opencl").assume(k.q_ord == q_val)
    for arr in (k.y_acc, k.x_raw, k.x_ref, k.x_can, k.y_can, k.y_ref):
        sched = sched.set_memory(arr, "private")
    if tile_k is None:
        return sched.split(k.ti, max(1, int(wg_size))).on_groups(k.ti.outer).on_items(k.ti.inner) if transform_kind == "gpu" else sched.on_groups(k.ti)
    return sched.split(k.ti, max(1, int(wg_size))).on_groups(k.ti.outer, axis=0).on_groups(k.kg, axis=1).on_items(k.ti.inner, axis=0) if transform_kind == "gpu" else sched.on_groups(k.ti, axis=0).on_groups(k.kg, axis=1)


@lru_cache(maxsize=4)
def list1_box_disp_mass_schedule() -> Schedule:
    """Build a checked OpenCL schedule for ``list1_box_disp_mass``."""
    return Schedule(list1_box_disp_mass, target="opencl").parallel_for(list1_box_disp_mass.b, device="cpu")


@lru_cache(maxsize=64)
def list1_zero_targets_schedule(transform_kind: str = "cpu", wg_size: int = 0, outer_wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_zero_targets``."""
    return _p2d_schedule(list1_zero_targets, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def list1_add_disp_schedule(transform_kind: str = "cpu", wg_size: int = 0, outer_wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_add_disp``."""
    return _p2d_schedule(list1_add_disp, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def list1_add_ext_schedule(transform_kind: str = "cpu", wg_size: int = 0, outer_wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_add_ext``."""
    return _p2d_schedule(list1_add_ext, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def list1_canon_csr_cpu_staged_schedule(
    n_q: int, coef_dtype: np.dtype | type = np.float64, mat_dtype: np.dtype | type = np.float64,
    res_dtype: np.dtype | type = np.float64, work_dtype: np.dtype | type | None = None, *, accumulate: bool = True,
) -> Schedule:
    """Build a checked OpenCL schedule with private ``x_s`` window of size *n_q*."""
    nq = int(n_q)
    if nq < 1:
        raise ValueError(f"n_q must be >= 1, got {n_q!r}")
    c_dt, m_dt, r_dt = np.dtype(coef_dtype), np.dtype(mat_dtype), np.dtype(res_dtype)
    w_dt = np.dtype(work_dtype) if work_dtype is not None else np.result_type(c_dt, m_dt)
    kern = list1_canon_csr_cpu_staged.specialize(T_coef=c_dt, T_mat=m_dt, T_res=r_dt, T_work=w_dt, accumulate=bool(accumulate))
    return Schedule(kern, target="opencl").assume(nat_size_handle(kern, "n_q") == nq).set_memory(kern.x_s, "private").on_groups(kern.ti)


@lru_cache(maxsize=64)
def list1_canon_csr_gpu_schedule(transform_kind: str = "gpu", wg_size: int = 0, outer_wg_size: int = 1) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_canon_csr_gpu``."""
    return _p2d_schedule(list1_canon_csr_gpu, transform_kind, wg_size, outer_wg_size)


@lru_cache(maxsize=64)
def list1_canon_local_gpu_schedule(n_q_cap: int, wg_size: int = 64, work_dtype: np.dtype | type = np.float64, *, accumulate: bool = False) -> Schedule:
    """Build a checked cooperative ``__local`` OpenCL GPU schedule for List 1."""
    nq_cap, wg = int(n_q_cap), int(wg_size)
    if nq_cap < 1 or wg < 1:
        raise ValueError(f"n_q_cap and wg_size must be >= 1, got {n_q_cap!r}, {wg_size!r}")
    k = list1_canon_local_gpu.specialize(work_dtype=np.dtype(work_dtype).name, accumulate=bool(accumulate))
    sched = Schedule(k, target="opencl")
    if nq_cap > wg:
        sched = sched.expand_reduction(k.y_loc, over=k.t)
    return sched.assume(nat_size_handle(k, "n_q") <= nq_cap).set_memory(k.y_loc, "local").contract(k.x_loc, lambda bi, p, s: s, memory="local").on_groups(k.bi).split(k.t0, wg).split(k.ms, wg).split(k.t, wg).split(k.t_out, wg).on_items(k.t0.inner, k.ms.inner, k.t.inner, k.t_out.inner, axis=0)


@lru_cache(maxsize=64)
def list1_implicit_b2_csr_schedule(q_order: int, transform_kind: str = "cpu", wg_size: int = 32, *, coef_dtype: np.dtype | type = np.float64, mat_dtype: np.dtype | type = np.float64, res_dtype: np.dtype | type = np.float64, work_dtype: np.dtype | type | None = None, accumulate: bool = False, transposed: bool = False) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_implicit_b2_csr``."""
    del work_dtype
    return _build_implicit_bd_schedule(list1_implicit_b2_csr, q_order, transform_kind, wg_size, coef_dtype, mat_dtype, res_dtype, accumulate, transposed)


@lru_cache(maxsize=64)
def list1_implicit_b3_csr_schedule(q_order: int, transform_kind: str = "cpu", wg_size: int = 32, *, coef_dtype: np.dtype | type = np.float64, mat_dtype: np.dtype | type = np.float64, res_dtype: np.dtype | type = np.float64, work_dtype: np.dtype | type | None = None, accumulate: bool = False, transposed: bool = False) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_implicit_b3_csr``."""
    del work_dtype
    return _build_implicit_bd_schedule(list1_implicit_b3_csr, q_order, transform_kind, wg_size, coef_dtype, mat_dtype, res_dtype, accumulate, transposed)


@lru_cache(maxsize=64)
def list1_zero_targets_batch_schedule(transform_kind: str = "cpu", wg_size: int = 32) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_zero_targets_batch``."""
    return _ti_k_t_batch_schedule(list1_zero_targets_batch, transform_kind, wg_size)


@lru_cache(maxsize=16)
def list1_box_disp_mass_batch_schedule(transform_kind: str = "cpu", wg_size: int = 32) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_box_disp_mass_batch``."""
    k = list1_box_disp_mass_batch
    sched = Schedule(k, target="opencl")
    return sched.split(k.b, max(1, int(wg_size))).on_groups(k.b.outer, axis=0).on_groups(k.k, axis=1).on_items(k.b.inner, axis=0) if transform_kind == "gpu" else sched.on_groups(k.b)


@lru_cache(maxsize=64)
def list1_add_disp_batch_schedule(transform_kind: str = "cpu", wg_size: int = 32) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_add_disp_batch``."""
    return _ti_k_t_batch_schedule(list1_add_disp_batch, transform_kind, wg_size)


@lru_cache(maxsize=64)
def list1_add_ext_batch_schedule(transform_kind: str = "cpu", wg_size: int = 32) -> Schedule:
    """Build a checked OpenCL schedule for ``list1_add_ext_batch``."""
    return _ti_k_t_batch_schedule(list1_add_ext_batch, transform_kind, wg_size)


@lru_cache(maxsize=64)
def list1_canon_csr_batch_schedule(transform_kind: str = "cpu", tile_k: int = 4, wg_size: int = 64, *, coef_dtype: np.dtype | type = np.float64, mat_dtype: np.dtype | type = np.float64, res_dtype: np.dtype | type = np.float64, work_dtype: np.dtype | type | None = None, accumulate: bool = False, transposed: bool = False) -> Schedule:
    """Build a checked CPU/GPU OpenCL schedule for ``list1_canon_csr_batch``."""
    tk = int(tile_k)
    if tk < 1:
        raise ValueError(f"tile_k must be >= 1, got {tile_k!r}")
    del work_dtype
    k = list1_canon_csr_batch.specialize(T_coef=np.dtype(coef_dtype), T_mat=np.dtype(mat_dtype), T_res=np.dtype(res_dtype), tile_k=tk, accumulate=bool(accumulate), transposed=bool(transposed))
    sched = Schedule(k, target="opencl").set_memory(k.acc, "private").unroll(k.k0).unroll(k.ki).unroll(k.ko)
    return sched.split(k.t, max(1, int(wg_size))).on_groups(k.ti, axis=0).on_groups(k.kg, axis=1).on_groups(k.t.outer, axis=2).on_items(k.t.inner, axis=0) if transform_kind == "gpu" else sched.on_groups(k.ti, axis=0).on_groups(k.kg, axis=1)


@lru_cache(maxsize=64)
def list1_implicit_b2_csr_batch_schedule(q_order: int, transform_kind: str = "cpu", tile_k: int = 4, wg_size: int = 32, *, coef_dtype: np.dtype | type = np.float64, mat_dtype: np.dtype | type = np.float64, res_dtype: np.dtype | type = np.float64, work_dtype: np.dtype | type | None = None, accumulate: bool = False, transposed: bool = False) -> Schedule:
    """Build a checked CPU/GPU OpenCL schedule for ``list1_implicit_b2_csr_batch``."""
    del work_dtype
    return _build_implicit_bd_schedule(list1_implicit_b2_csr_batch, q_order, transform_kind, wg_size, coef_dtype, mat_dtype, res_dtype, accumulate, transposed, tile_k=tile_k)


@lru_cache(maxsize=64)
def list1_implicit_b3_csr_batch_schedule(q_order: int, transform_kind: str = "cpu", tile_k: int = 4, wg_size: int = 32, *, coef_dtype: np.dtype | type = np.float64, mat_dtype: np.dtype | type = np.float64, res_dtype: np.dtype | type = np.float64, work_dtype: np.dtype | type | None = None, accumulate: bool = False, transposed: bool = False) -> Schedule:
    """Build a checked CPU/GPU OpenCL schedule for ``list1_implicit_b3_csr_batch``."""
    del work_dtype
    return _build_implicit_bd_schedule(list1_implicit_b3_csr_batch, q_order, transform_kind, wg_size, coef_dtype, mat_dtype, res_dtype, accumulate, transposed, tile_k=tile_k)


# }}}
