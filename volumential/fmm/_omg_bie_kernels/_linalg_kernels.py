# SPDX-License-Identifier: MIT
"""Checked Loopty ``v0.20.0`` batched linear algebra and Strong-RRQR ID kernels.

Replaces raw C99 implementations of:

- ``mg_batch_invert_blocks_f64``
- ``mg_batch_ras_own_rows_f64``
- ``mg_batched_bounded_skel_id_f64``

using :mod:`loopty.linalg` (``small_inv``, ``small_lu_solve``,
``small_cholesky_solve``, ``small_rrqr_id``) for uniform small batches and
checked ``@kernel(non_polyhedral=True)`` LIR kernels with disjoint per-block
workspaces, :func:`loopty.local_scratch`, early-exit ``break``/``continue``,
and ``schedule_dynamic(..., policy="guided")`` for variable-size batches.
"""

from __future__ import annotations

import math
from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Fin,
    Int,
    LIRSchedule,
    Real,
    dims,
    kernel,
    local_scratch,
)
from loopty.linalg import (
    small_cholesky_solve,
    small_inv,
    small_lu_solve,
    small_rrqr_id,
)


(
    _n_blk_d,
    _n_chk_d,
    _n_tot_nn_d,
    _n_ws_nn_d,
    _n_ws_n_d,
    _n_tot_out_d,
    _n_ws_out_d,
    _n_box_d,
    _n_mi_d,
    _n_pts_d,
    _n_pts_xyz_d,
    _s_cap_d,
    _n_interp_d,
    _n_mn_d,
) = dims(
    "n_blk_d n_chk_d n_tot_nn_d n_ws_nn_d n_ws_n_d n_tot_out_d n_ws_out_d "
    "n_box_d n_mi_d n_pts_d n_pts_xyz_d s_cap_d n_interp_d n_mn_d"
)


@lru_cache(maxsize=64)
def compiled_small_inv(k: int) -> Any:
    """Compile and cache ``loopty.linalg.small_inv(k)`` for uniform blocks."""
    knl = small_inv(k, batched=True, parallel=True, with_info=True)
    return LIRSchedule(knl).compile(openmp=True, cache=True)


@lru_cache(maxsize=64)
def compiled_small_cholesky_inv(k: int) -> Any:
    """Compile and cache ``loopty.linalg.small_cholesky_solve(k, n_rhs=k)``."""
    knl = small_cholesky_solve(
        k, n_rhs=k, batched=True, parallel=True, with_info=True
    )
    return LIRSchedule(knl).compile(openmp=True, cache=True)


@lru_cache(maxsize=64)
def compiled_small_lu_solve(k: int, n_rhs: int) -> Any:
    """Compile and cache ``loopty.linalg.small_lu_solve(k, n_rhs=n_rhs)``."""
    knl = small_lu_solve(
        k, n_rhs=n_rhs, batched=True, parallel=True, with_info=True
    )
    return LIRSchedule(knl).compile(openmp=True, cache=True)


@lru_cache(maxsize=64)
def compiled_small_rrqr_id(
    m: int, n: int, max_rank: int, strong_f_bound: float
) -> Any:
    """Compile and cache ``loopty.linalg.small_rrqr_id`` for uniform boxes."""
    knl = small_rrqr_id(
        m,
        n,
        max_rank=max_rank,
        batched=True,
        parallel=True,
        strong_f_bound=strong_f_bound,
    )
    return LIRSchedule(knl).compile(openmp=True, cache=True)


@kernel(non_polyhedral=True)
def mg_batch_invert_blocks_lir_kernel(
    blk_start: Int,  # pyright: ignore
    n_chunk: Int,  # pyright: ignore
    blk_sizes: Arr[Fin[_n_blk_d], np.int64],  # pyright: ignore
    offsets: Arr[Fin[_n_blk_d], np.int64],  # pyright: ignore
    ws_offsets: Arr[Fin[_n_chk_d], np.int64],  # pyright: ignore
    ws_piv_offsets: Arr[Fin[_n_chk_d], np.int64],  # pyright: ignore
    in_blocks: Arr[Fin[_n_tot_nn_d], Real],  # pyright: ignore
    lu_work: Arr[Fin[_n_ws_nn_d], Real],  # pyright: ignore
    piv_work: Arr[Fin[_n_ws_n_d], np.int64],  # pyright: ignore
    out_inv: Arr[Fin[_n_tot_nn_d], Real],  # pyright: ignore
    status_flags: Arr[Fin[_n_blk_d], np.int32],  # pyright: ignore
    symmetrize: Int,  # pyright: ignore
) -> None:
    """Invert variable-size dense blocks via partial-pivoted LU in parallel."""
    for loc_b in range(n_chunk):
        b = blk_start + loc_b
        n = blk_sizes[b]
        if n <= 0:
            status_flags[b] = 0
            continue
        base = offsets[b]
        wbase = ws_offsets[loc_b]
        pbase = ws_piv_offsets[loc_b]
        nn = n * n
        if symmetrize != 0:
            for i in range(n):
                for j in range(n):
                    lu_work[wbase + i * n + j] = 0.5 * (
                        in_blocks[base + i * n + j]
                        + in_blocks[base + j * n + i]
                    )
        else:
            for z in range(nn):
                lu_work[wbase + z] = in_blocks[base + z]
        for i in range(n):
            piv_work[pbase + i] = i

        fail = 0
        for col in range(n):
            p_row = col
            max_a = abs(lu_work[wbase + col * n + col])
            for r in range(col + 1, n):
                v = abs(lu_work[wbase + r * n + col])
                if v > max_a:
                    max_a = v
                    p_row = r
            if not (max_a > 1e-13):
                fail = 1
                break
            if p_row != col:
                r1 = wbase + col * n
                r2 = wbase + p_row * n
                for j in range(n):
                    t = lu_work[r1 + j]
                    lu_work[r1 + j] = lu_work[r2 + j]
                    lu_work[r2 + j] = t
                tp = piv_work[pbase + col]
                piv_work[pbase + col] = piv_work[pbase + p_row]
                piv_work[pbase + p_row] = tp
            rc = wbase + col * n
            inv_p = 1.0 / lu_work[rc + col]
            for r in range(col + 1, n):
                rr = wbase + r * n
                f = lu_work[rr + col] * inv_p
                lu_work[rr + col] = f
                if f != 0.0:
                    for j in range(col + 1, n):
                        lu_work[rr + j] -= f * lu_work[rc + j]

        if fail == 0:
            for z in range(nn):
                out_inv[base + z] = 0.0
            for i in range(n):
                out_inv[base + i * n + piv_work[pbase + i]] = 1.0
            for i in range(1, n):
                lrow = wbase + i * n
                irow = base + i * n
                for k in range(i):
                    lik = lu_work[lrow + k]
                    if lik == 0.0:
                        continue
                    krow = base + k * n
                    for j in range(n):
                        out_inv[irow + j] -= lik * out_inv[krow + j]
            for step in range(n):
                i = n - 1 - step
                urow = wbase + i * n
                irow = base + i * n
                for k in range(i + 1, n):
                    uik = lu_work[urow + k]
                    if uik == 0.0:
                        continue
                    krow = base + k * n
                    for j in range(n):
                        out_inv[irow + j] -= uik * out_inv[krow + j]
                inv_d = 1.0 / lu_work[urow + i]
                for j in range(n):
                    out_inv[irow + j] = out_inv[irow + j] * inv_d
            if symmetrize != 0:
                for i in range(n):
                    for j in range(i + 1, n):
                        avg = 0.5 * (
                            out_inv[base + i * n + j]
                            + out_inv[base + j * n + i]
                        )
                        out_inv[base + i * n + j] = avg
                        out_inv[base + j * n + i] = avg
        status_flags[b] = fail


@kernel(non_polyhedral=True)
def mg_batch_ras_own_rows_lir_kernel(
    blk_start: Int,  # pyright: ignore
    n_chunk: Int,  # pyright: ignore
    blk_sizes: Arr[Fin[_n_blk_d], np.int64],  # pyright: ignore
    own_starts: Arr[Fin[_n_blk_d], np.int64],  # pyright: ignore
    own_ends: Arr[Fin[_n_blk_d], np.int64],  # pyright: ignore
    in_offsets: Arr[Fin[_n_blk_d], np.int64],  # pyright: ignore
    out_offsets: Arr[Fin[_n_blk_d], np.int64],  # pyright: ignore
    ws_in_offsets: Arr[Fin[_n_chk_d], np.int64],  # pyright: ignore
    ws_out_offsets: Arr[Fin[_n_chk_d], np.int64],  # pyright: ignore
    ws_piv_offsets: Arr[Fin[_n_chk_d], np.int64],  # pyright: ignore
    in_mats: Arr[Fin[_n_tot_nn_d], Real],  # pyright: ignore
    lu_work: Arr[Fin[_n_ws_nn_d], Real],  # pyright: ignore
    rhs_work: Arr[Fin[_n_ws_out_d], Real],  # pyright: ignore
    piv_work: Arr[Fin[_n_ws_n_d], np.int64],  # pyright: ignore
    out_rows: Arr[Fin[_n_tot_out_d], Real],  # pyright: ignore
    status_flags: Arr[Fin[_n_blk_d], np.int32],  # pyright: ignore
) -> None:
    """Compute ``inv(A)[o0:o1, :]`` across variable-size RAS patches."""
    for loc_p in range(n_chunk):
        p = blk_start + loc_p
        n = blk_sizes[p]
        o0 = own_starts[p]
        o1 = own_ends[p]
        n_own = o1 - o0
        if n <= 0 or n_own <= 0:
            status_flags[p] = 0
            continue
        in_base = in_offsets[p]
        out_base = out_offsets[p]
        w_in = ws_in_offsets[loc_p]
        w_out = ws_out_offsets[loc_p]
        pbase = ws_piv_offsets[loc_p]
        nr = n * n_own
        for i in range(n):
            for j in range(n):
                lu_work[w_in + i * n + j] = in_mats[in_base + j * n + i]
            piv_work[pbase + i] = i

        fail = 0
        for col in range(n):
            p_row = col
            max_a = abs(lu_work[w_in + col * n + col])
            for r in range(col + 1, n):
                v = abs(lu_work[w_in + r * n + col])
                if v > max_a:
                    max_a = v
                    p_row = r
            if not (max_a > 1e-13):
                fail = 1
                break
            if p_row != col:
                r1 = w_in + col * n
                r2 = w_in + p_row * n
                for j in range(n):
                    t = lu_work[r1 + j]
                    lu_work[r1 + j] = lu_work[r2 + j]
                    lu_work[r2 + j] = t
                tp = piv_work[pbase + col]
                piv_work[pbase + col] = piv_work[pbase + p_row]
                piv_work[pbase + p_row] = tp
            rc = w_in + col * n
            inv_p = 1.0 / lu_work[rc + col]
            for r in range(col + 1, n):
                rr = w_in + r * n
                f = lu_work[rr + col] * inv_p
                lu_work[rr + col] = f
                if f != 0.0:
                    for j in range(col + 1, n):
                        lu_work[rr + j] -= f * lu_work[rc + j]

        if fail == 0:
            for z in range(nr):
                rhs_work[w_out + z] = 0.0
            first_nz = n
            for i in range(n):
                orig_r = piv_work[pbase + i]
                if orig_r >= o0 and orig_r < o1:
                    rhs_work[w_out + i * n_own + (orig_r - o0)] = 1.0
                    if i < first_nz:  # noqa: PLR1730
                        first_nz = i
            for i in range(first_nz + 1, n):
                lrow = w_in + i * n
                rrow = w_out + i * n_own
                for k in range(first_nz, i):
                    lik = lu_work[lrow + k]
                    if lik == 0.0:
                        continue
                    krow = w_out + k * n_own
                    for c in range(n_own):
                        rhs_work[rrow + c] -= lik * rhs_work[krow + c]
            for step in range(n):
                i = n - 1 - step
                urow = w_in + i * n
                rrow = w_out + i * n_own
                for k in range(i + 1, n):
                    uik = lu_work[urow + k]
                    if uik == 0.0:
                        continue
                    krow = w_out + k * n_own
                    for c in range(n_own):
                        rhs_work[rrow + c] -= uik * rhs_work[krow + c]
                inv_d = 1.0 / lu_work[urow + i]
                for c in range(n_own):
                    rhs_work[rrow + c] = rhs_work[rrow + c] * inv_d
            for c in range(n_own):
                drow = out_base + c * n
                for i in range(n):
                    val = rhs_work[w_out + i * n_own + c]
                    if val != val or abs(val) > 1e300:  # noqa: PLR0124
                        fail = 1
                    out_rows[drow + i] = val
        status_flags[p] = fail


@kernel(non_polyhedral=True)
def mg_batched_bounded_skel_id_lir_kernel(
    dim: Int,  # pyright: ignore
    s_deg: Int,  # pyright: ignore
    n_poly: Int,  # pyright: ignore
    tol: Real,  # pyright: ignore
    max_entry: Real,  # pyright: ignore
    max_rank: Int,  # pyright: ignore
    multi_idx: Arr[Fin[_n_mi_d], np.int32],  # pyright: ignore
    pts_starts: Arr[Fin[_n_box_d], np.int64],  # pyright: ignore
    pts_ends: Arr[Fin[_n_box_d], np.int64],  # pyright: ignore
    pts_xyz: Arr[Fin[_n_pts_xyz_d], Real],  # pyright: ignore
    mn_offsets: Arr[Fin[_n_box_d], np.int64],  # pyright: ignore
    a0_ws: Arr[Fin[_n_mn_d], Real],  # pyright: ignore
    work_ws: Arr[Fin[_n_mn_d], Real],  # pyright: ignore
    t_mat_ws: Arr[Fin[_n_mn_d], Real],  # pyright: ignore
    t_cand_ws: Arr[Fin[_n_mn_d], Real],  # pyright: ignore
    cn2_ws: Arr[Fin[_n_pts_d], Real],  # pyright: ignore
    cn2_orig_ws: Arr[Fin[_n_pts_d], Real],  # pyright: ignore
    piv_ws: Arr[Fin[_n_pts_d], np.int64],  # pyright: ignore
    piv_init_ws: Arr[Fin[_n_pts_d], np.int64],  # pyright: ignore
    cand_piv_ws: Arr[Fin[_n_pts_d], np.int64],  # pyright: ignore
    out_ranks: Arr[Fin[_n_box_d], np.int64],  # pyright: ignore
    out_skel_idx: Arr[Fin[_n_box_d], Fin[_s_cap_d], np.int64],  # pyright: ignore
    interp_offsets: Arr[Fin[_n_box_d], np.int64],  # pyright: ignore
    out_interp: Arr[Fin[_n_interp_d], Real],  # pyright: ignore
    out_box_max: Arr[Fin[_n_box_d], Real],  # pyright: ignore
) -> None:
    """Compute bounded-entry Strong-RRQR skeleton ID across variable-size boxes."""
    f_bound = max_entry if max_entry > 1.05 else 1.05
    for b in Fin[_n_box_d]:
        leg_buf = local_scratch((3, 24), float)
        pmin = local_scratch((3,), float)
        pmax = local_scratch((3,), float)
        ctr = local_scratch((3,), float)
        p0 = pts_starts[b]
        p1 = pts_ends[b]
        n_pts = p1 - p0
        ip_off = interp_offsets[b]
        out_box_max[b] = 0.0
        if n_pts <= 0:
            out_ranks[b] = 0
            continue
        if n_pts == 1 or n_poly <= 0:
            out_ranks[b] = 1
            out_skel_idx[b, 0] = 0
            for i in range(n_pts):
                out_interp[ip_off + i] = 1.0
            out_box_max[b] = 1.0
            continue

        m = n_poly
        mn_off = mn_offsets[b]
        mn = m * n_pts
        xb_off = p0 * dim

        # 1. Isotropic tight-bbox scaling
        for a in range(3):
            pmin[a] = 0.0
            pmax[a] = 0.0
            ctr[a] = 0.0
        for a in range(dim):
            v0 = pts_xyz[xb_off + a]
            pmin[a] = v0
            pmax[a] = v0
        for i in range(1, n_pts):
            for a in range(dim):
                v = pts_xyz[xb_off + i * dim + a]
                if v < pmin[a]:  # noqa: PLR1730
                    pmin[a] = v
                if v > pmax[a]:  # noqa: PLR1730
                    pmax[a] = v
        half_iso = 1e-12
        for a in range(dim):
            ctr[a] = 0.5 * (pmin[a] + pmax[a])
            h = 0.5 * (pmax[a] - pmin[a])
            if h > half_iso:  # noqa: PLR1730
                half_iso = h
        inv_h = 1.0 / half_iso

        # 2. Build column-major A0 = V^T (m x n_pts)
        for j in range(n_pts):
            xj_off = xb_off + j * dim
            for a in range(dim):
                xi = (pts_xyz[xj_off + a] - ctr[a]) * inv_h
                leg_buf[a, 0] = 1.0
                if s_deg >= 1:
                    leg_buf[a, 1] = xi
                for k in range(2, s_deg + 1):
                    c1 = float(2 * k - 1) * xi * leg_buf[a, k - 1]
                    c2 = float(k - 1) * leg_buf[a, k - 2]
                    leg_buf[a, k] = (c1 - c2) / float(k)
                for k in range(s_deg + 1):
                    leg_buf[a, k] = leg_buf[a, k] * math.sqrt(
                        0.5 * float(2 * k + 1)
                    )
            col_off = mn_off + j * m
            s2 = 0.0
            if dim == 2:
                for c in range(m):
                    val = (
                        leg_buf[0, multi_idx[2 * c + 0]]
                        * leg_buf[1, multi_idx[2 * c + 1]]
                    )
                    a0_ws[col_off + c] = val
                    s2 += val * val
            else:
                for c in range(m):
                    val = (
                        leg_buf[0, multi_idx[3 * c + 0]]
                        * leg_buf[1, multi_idx[3 * c + 1]]
                        * leg_buf[2, multi_idx[3 * c + 2]]
                    )
                    a0_ws[col_off + c] = val
                    s2 += val * val
            cn2_ws[p0 + j] = s2
            cn2_orig_ws[p0 + j] = s2
            piv_ws[p0 + j] = j

        # 3. Column-pivoted Householder QR on work = copy(a0)
        for z in range(mn):
            work_ws[mn_off + z] = a0_ws[mn_off + z]
        k_max = m if m < n_pts else n_pts
        k_done = 0
        for k in range(k_max):
            best_j = k
            best_n2 = cn2_ws[p0 + k]
            for j in range(k + 1, n_pts):
                if cn2_ws[p0 + j] > best_n2:
                    best_n2 = cn2_ws[p0 + j]
                    best_j = j
            if best_j != k:
                c1_off = mn_off + k * m
                c2_off = mn_off + best_j * m
                for i in range(m):
                    t = work_ws[c1_off + i]
                    work_ws[c1_off + i] = work_ws[c2_off + i]
                    work_ws[c2_off + i] = t
                tp = piv_ws[p0 + k]
                piv_ws[p0 + k] = piv_ws[p0 + best_j]
                piv_ws[p0 + best_j] = tp
                tc = cn2_ws[p0 + k]
                cn2_ws[p0 + k] = cn2_ws[p0 + best_j]
                cn2_ws[p0 + best_j] = tc
                to = cn2_orig_ws[p0 + k]
                cn2_orig_ws[p0 + k] = cn2_orig_ws[p0 + best_j]
                cn2_orig_ws[p0 + best_j] = to
            ck_off = mn_off + k * m
            n2 = 0.0
            for i in range(k, m):
                cv = work_ws[ck_off + i]
                n2 += cv * cv
            nrm = math.sqrt(n2)
            if nrm <= 1e-300:
                break
            alpha = -nrm if work_ws[ck_off + k] >= 0.0 else nrm
            v0 = work_ws[ck_off + k] - alpha
            work_ws[ck_off + k] = alpha
            inv_v0 = 1.0 / v0
            vn2 = 1.0
            for i in range(k + 1, m):
                vi = work_ws[ck_off + i] * inv_v0
                work_ws[ck_off + i] = vi
                vn2 += vi * vi
            beta_h = 2.0 / vn2
            for j in range(k + 1, n_pts):
                cj_off = mn_off + j * m
                dot = work_ws[cj_off + k]
                for i in range(k + 1, m):
                    dot += work_ws[ck_off + i] * work_ws[cj_off + i]
                s_h = beta_h * dot
                work_ws[cj_off + k] -= s_h
                for i in range(k + 1, m):
                    work_ws[cj_off + i] -= s_h * work_ws[ck_off + i]
                cjk = work_ws[cj_off + k]
                rem = cn2_ws[p0 + j] - cjk * cjk
                if rem <= 1e-6 * cn2_orig_ws[p0 + j]:
                    exact = 0.0
                    for i in range(k + 1, m):
                        cji = work_ws[cj_off + i]
                        exact += cji * cji
                    cn2_ws[p0 + j] = exact
                else:
                    cn2_ws[p0 + j] = rem
            k_done = k + 1

        r00 = abs(work_ws[mn_off]) if k_done > 0 else 0.0
        if r00 <= 0.0:
            out_ranks[b] = 1
            out_skel_idx[b, 0] = 0
            for i in range(n_pts):
                out_interp[ip_off + i] = 1.0
            out_box_max[b] = 1.0
            continue

        rank = 0
        for i in range(k_done):
            if abs(work_ws[mn_off + i * m + i]) > tol * r00:
                rank += 1
        if rank < 1:  # noqa: PLR1730
            rank = 1
        if max_rank > 0 and rank > max_rank:
            rank = max_rank
        if rank > _s_cap_d:  # noqa: PLR1730
            rank = _s_cap_d
        if rank > n_pts:  # noqa: PLR1730
            rank = n_pts
        if rank > m:  # noqa: PLR1730
            rank = m

        if rank >= n_pts:
            out_ranks[b] = n_pts
            for z in range(n_pts * n_pts):
                out_interp[ip_off + z] = 0.0
            for i in range(n_pts):
                out_skel_idx[b, i] = i
                out_interp[ip_off + i * n_pts + i] = 1.0
            out_box_max[b] = 1.0
            continue

        for j in range(n_pts):
            piv_init_ws[p0 + j] = piv_ws[p0 + j]

        # Fast path: solve R11 * T = R12 directly from initial QRCP
        n_rem = n_pts - rank
        max_t = 0.0
        need_rrqr = 0
        min_d0 = 1e300
        max_d0 = 0.0
        log_det_cur = 0.0
        for i in range(rank):
            d = abs(work_ws[mn_off + i * m + i])
            if d < min_d0:  # noqa: PLR1730
                min_d0 = d
            if d > max_d0:  # noqa: PLR1730
                max_d0 = d
            d_safe = d if d > 1e-300 else 1e-300
            log_det_cur += math.log(d_safe)
        max_d0_s = max_d0 if max_d0 > 1e-30 else 1e-30
        if min_d0 <= 1e-13 * max_d0_s:
            need_rrqr = 1
        else:
            for j in range(n_rem):
                r12_off = mn_off + (rank + j) * m
                for step in range(rank):
                    i = rank - 1 - step
                    acc = work_ws[r12_off + i]
                    for k in range(i + 1, rank):
                        acc -= (
                            work_ws[mn_off + k * m + i]
                            * t_mat_ws[mn_off + k * n_rem + j]
                        )
                    val = acc / work_ws[mn_off + i * m + i]
                    t_mat_ws[mn_off + i * n_rem + j] = val
                    av = abs(val)
                    if av > max_t:  # noqa: PLR1730
                        max_t = av
            if max_t > f_bound:
                need_rrqr = 1

        # Strong-RRQR swap refinement + fallback rank reduction
        if need_rrqr != 0:
            first_iter = 1
            while rank >= 1:
                if rank >= n_pts:
                    break
                n_rem = n_pts - rank
                if first_iter == 0:
                    for j in range(n_pts):
                        piv_ws[p0 + j] = piv_init_ws[p0 + j]
                    # Factor A0[:, piv] and solve T
                    for j in range(n_pts):
                        src_col = mn_off + piv_ws[p0 + j] * m
                        dst_col = mn_off + j * m
                        for i in range(m):
                            work_ws[dst_col + i] = a0_ws[src_col + i]
                    rc_f = 0
                    for k in range(rank):
                        ck_off = mn_off + k * m
                        n2 = 0.0
                        for i in range(k, m):
                            cv = work_ws[ck_off + i]
                            n2 += cv * cv
                        nrm = math.sqrt(n2)
                        if nrm <= 1e-300:
                            rc_f = 1
                            break
                        alpha = -nrm if work_ws[ck_off + k] >= 0.0 else nrm
                        v0 = work_ws[ck_off + k] - alpha
                        work_ws[ck_off + k] = alpha
                        inv_v0 = 1.0 / v0
                        vn2 = 1.0
                        for i in range(k + 1, m):
                            vi = work_ws[ck_off + i] * inv_v0
                            work_ws[ck_off + i] = vi
                            vn2 += vi * vi
                        beta_h = 2.0 / vn2
                        for j in range(k + 1, n_pts):
                            cj_off = mn_off + j * m
                            dot = work_ws[cj_off + k]
                            for i in range(k + 1, m):
                                dot += work_ws[ck_off + i] * work_ws[cj_off + i]
                            s_h = beta_h * dot
                            work_ws[cj_off + k] -= s_h
                            for i in range(k + 1, m):
                                work_ws[cj_off + i] -= s_h * work_ws[ck_off + i]
                    if rc_f == 0:
                        md = 1e300
                        xd = 0.0
                        ldet = 0.0
                        for k in range(rank):
                            d = abs(work_ws[mn_off + k * m + k])
                            if d < md:  # noqa: PLR1730
                                md = d
                            if d > xd:  # noqa: PLR1730
                                xd = d
                            d_safe = d if d > 1e-300 else 1e-300
                            ldet += math.log(d_safe)
                        log_det_cur = ldet
                        xd_s = xd if xd > 1e-30 else 1e-30
                        if md <= 1e-13 * xd_s:
                            rc_f = 1
                        else:
                            for j in range(n_rem):
                                r12_off = mn_off + (rank + j) * m
                                for step in range(rank):
                                    i = rank - 1 - step
                                    acc = work_ws[r12_off + i]
                                    for k in range(i + 1, rank):
                                        acc -= (
                                            work_ws[mn_off + k * m + i]
                                            * t_mat_ws[mn_off + k * n_rem + j]
                                        )
                                    diag = work_ws[mn_off + i * m + i]
                                    if abs(diag) <= 1e-300:
                                        rc_f = 1
                                        break
                                    t_mat_ws[mn_off + i * n_rem + j] = acc / diag
                                if rc_f != 0:
                                    break
                    if rc_f != 0:
                        rank -= 1
                        continue
                    max_t = 0.0
                    for idx in range(rank * n_rem):
                        av = abs(t_mat_ws[mn_off + idx])
                        if av > max_t:  # noqa: PLR1730
                            max_t = av
                    if max_t <= f_bound:
                        break
                elif min_d0 <= 1e-13 * max_d0_s:
                    first_iter = 0
                    rank -= 1
                    continue
                first_iter = 0

                swapped_ok = 0
                max_swaps = 4 * rank if 4 * rank > 8 else 8
                for _sw in range(max_swaps):
                    best_i = 0
                    best_j = 0
                    cur_max = 0.0
                    for i in range(rank):
                        tr_off = mn_off + i * n_rem
                        for j in range(n_rem):
                            av = abs(t_mat_ws[tr_off + j])
                            if av > cur_max:
                                cur_max = av
                                best_i = i
                                best_j = j
                    if cur_max <= f_bound:
                        swapped_ok = 1
                        max_t = cur_max
                        break
                    for j in range(n_pts):
                        cand_piv_ws[p0 + j] = piv_ws[p0 + j]
                    tmp_p = cand_piv_ws[p0 + best_i]
                    cand_piv_ws[p0 + best_i] = cand_piv_ws[p0 + rank + best_j]
                    cand_piv_ws[p0 + rank + best_j] = tmp_p

                    # Factor candidate pivot ordering
                    for j in range(n_pts):
                        src_col = mn_off + cand_piv_ws[p0 + j] * m
                        dst_col = mn_off + j * m
                        for i in range(m):
                            work_ws[dst_col + i] = a0_ws[src_col + i]
                    rc_c = 0
                    for k in range(rank):
                        ck_off = mn_off + k * m
                        n2 = 0.0
                        for i in range(k, m):
                            cv = work_ws[ck_off + i]
                            n2 += cv * cv
                        nrm = math.sqrt(n2)
                        if nrm <= 1e-300:
                            rc_c = 1
                            break
                        alpha = -nrm if work_ws[ck_off + k] >= 0.0 else nrm
                        v0 = work_ws[ck_off + k] - alpha
                        work_ws[ck_off + k] = alpha
                        inv_v0 = 1.0 / v0
                        vn2 = 1.0
                        for i in range(k + 1, m):
                            vi = work_ws[ck_off + i] * inv_v0
                            work_ws[ck_off + i] = vi
                            vn2 += vi * vi
                        beta_h = 2.0 / vn2
                        for j in range(k + 1, n_pts):
                            cj_off = mn_off + j * m
                            dot = work_ws[cj_off + k]
                            for i in range(k + 1, m):
                                dot += work_ws[ck_off + i] * work_ws[cj_off + i]
                            s_h = beta_h * dot
                            work_ws[cj_off + k] -= s_h
                            for i in range(k + 1, m):
                                work_ws[cj_off + i] -= s_h * work_ws[ck_off + i]
                    ldet_n = -1e300
                    if rc_c == 0:
                        md_n = 1e300
                        xd_n = 0.0
                        ldet_n = 0.0
                        for k in range(rank):
                            d = abs(work_ws[mn_off + k * m + k])
                            if d < md_n:  # noqa: PLR1730
                                md_n = d
                            if d > xd_n:  # noqa: PLR1730
                                xd_n = d
                            d_safe = d if d > 1e-300 else 1e-300
                            ldet_n += math.log(d_safe)
                        xd_ns = xd_n if xd_n > 1e-30 else 1e-30
                        if md_n <= 1e-13 * xd_ns:
                            rc_c = 1
                        else:
                            for j in range(n_rem):
                                r12_off = mn_off + (rank + j) * m
                                for step in range(rank):
                                    i = rank - 1 - step
                                    acc = work_ws[r12_off + i]
                                    for k in range(i + 1, rank):
                                        acc -= (
                                            work_ws[mn_off + k * m + i]
                                            * t_cand_ws[mn_off + k * n_rem + j]
                                        )
                                    diag = work_ws[mn_off + i * m + i]
                                    if abs(diag) <= 1e-300:
                                        rc_c = 1
                                        break
                                    t_cand_ws[mn_off + i * n_rem + j] = (
                                        acc / diag
                                    )
                                if rc_c != 0:
                                    break
                    if rc_c != 0 or ldet_n <= log_det_cur + 1e-10:
                        break
                    for j in range(n_pts):
                        piv_ws[p0 + j] = cand_piv_ws[p0 + j]
                    for idx in range(rank * n_rem):
                        t_mat_ws[mn_off + idx] = t_cand_ws[mn_off + idx]
                    log_det_cur = ldet_n
                    cur_max = 0.0
                    for idx in range(rank * n_rem):
                        av = abs(t_mat_ws[mn_off + idx])
                        if av > cur_max:  # noqa: PLR1730
                            cur_max = av
                    max_t = cur_max
                    if cur_max <= f_bound:
                        swapped_ok = 1
                        break
                if swapped_ok != 0 or max_t <= f_bound:
                    break
                rank -= 1

        if rank < 1:  # noqa: PLR1730
            rank = 1
        out_ranks[b] = rank
        if rank >= n_pts:
            for z in range(n_pts * n_pts):
                out_interp[ip_off + z] = 0.0
            for i in range(n_pts):
                out_skel_idx[b, i] = i
                out_interp[ip_off + i * n_pts + i] = 1.0
            out_box_max[b] = 1.0
        else:
            for z in range(n_pts * rank):
                out_interp[ip_off + z] = 0.0
            for i in range(rank):
                pi_v = piv_ws[p0 + i]
                out_skel_idx[b, i] = pi_v
                out_interp[ip_off + pi_v * rank + i] = 1.0
            n_rem = n_pts - rank
            box_max = 1.0
            for j in range(n_rem):
                dst_r = ip_off + piv_ws[p0 + rank + j] * rank
                for i in range(rank):
                    val = t_mat_ws[mn_off + i * n_rem + j]
                    out_interp[dst_r + i] = val
                    av = abs(val)
                    if av > box_max:  # noqa: PLR1730
                        box_max = av
            out_box_max[b] = box_max
