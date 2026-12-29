# SPDX-License-Identifier: MIT
"""Loopty kernel definitions for Box-DMK SOG sweeps and Laplacian tails."""

from __future__ import annotations

import numpy as np
from loopty import Arr, Const, Fin, Nat, kernel, reduce_sum, scratch
from loopty.math import where

from volumential.dmk.ops._common import (
    T_val,
    n_boxes,
    n_cases,
    n_inner,
    n_levs,
    n_m,
    n_outer,
    n_pairs,
    n_q,
    n_rhs,
    pairs,
    q_ord,
)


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
    x_out: Arr[
        Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val
    ],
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
    x_out: Arr[
        Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val
    ],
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

    ``a0``, ``am``, and ``ap`` are transposed ``(n_m, p, i)`` for coalesced
    GPU reads.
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
    """Fused single-kernel 2D self-only Box-DMK SOG using L1 scratch."""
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
                                t0[j1_b, i2_v] * a0[m, j1_b, i1_v]
                                for j1_b in a0.dom[m]
                            )
                    for i1_c in acc.dom:
                        for i2_c in acc.dom[i1_c]:
                            for i0_c in acc.dom[i1_c, i2_c]:
                                acc[i1_c, i2_c, i0_c] += (
                                    c_weights[m]
                                    * a0[m, j0, i0_c]
                                    * v_buf[i1_c, i2_c]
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
    x_out: Arr[
        Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val
    ],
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
    x_out: Arr[
        Fin[n_m], Fin[n_boxes], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val
    ],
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
    x_out: Arr[
        Fin[n_m], Fin[n_pairs], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val
    ],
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
    x_out: Arr[
        Fin[n_m], Fin[n_pairs], Fin[n_outer], Fin[q_ord], Fin[n_inner], T_val
    ],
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
    """Count-free CSR reduction over List 1 pairs and Gaussian modes."""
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
    n_q: Nat,
    x_in: Arr[Fin[n_boxes], Fin[n_q], T_val],
    gamma0: Arr[Fin[n_boxes], T_val],
    u_out: Arr[Fin[n_boxes], Fin[n_q], T_val],
):
    """Accumulate leaf-wise scaled density ``u_out[bt, ni] += gamma0[bt] * x_in[bt,
    ni]``.
    """
    for bt in u_out.dom:
        for ni in u_out.dom[bt]:
            u_out[bt, ni] += gamma0[bt] * x_in[bt, ni]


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
                        gamma_self[bt] * x_in[bt, r, i0, i1] + gamma_lap[bt] * lap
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
    """Batched multi-RHS 2D leaf Laplacian step accumulating ``gamma_lap * Delta x``.
    """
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
    lap_out: Arr[
        Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val
    ],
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
    lap_out: Arr[
        Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val
    ],
    u_out: Arr[Fin[n_boxes], Fin[n_rhs], Fin[q_ord], Fin[q_ord], Fin[q_ord], T_val],
):
    """Batched multi-RHS 3D leaf Laplacian step accumulating ``gamma_lap * Delta x``.
    """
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
    """Batched leaf-wise scaled density ``u_out[bt, r, ni] += gamma0[bt] * x_in[bt,
    r, ni]``.
    """
    for bt in u_out.dom:
        for r in u_out.dom[bt]:
            for ni in u_out.dom[bt, r]:
                u_out[bt, r, ni] += gamma0[bt] * x_in[bt, r, ni]
