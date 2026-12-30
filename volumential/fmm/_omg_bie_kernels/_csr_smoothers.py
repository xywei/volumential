# SPDX-License-Identifier: MIT
"""Checked Loopty ``v0.20.0`` CSR sweep, smoother, SpMM, and block-norm kernels.

Replaces raw C99 implementations of:

- ``mg_csr_gs_sweep_f64``
- ``mg_apply_vertex_sheet_block_f64``
- ``mg_apply_leaf_block_jacobi_f64``
- ``mg_apply_leaf_ras_f64``
- ``mg_leaf_curl_spmm_f64``
- ``mg_compute_block_norms_f64``

with checked ``@kernel(non_polyhedral=True)`` LIR kernels using
:func:`loopty.csr_segment_for`, :func:`loopty.local_scratch`, early-exit
``break``/``continue``, and ``LIRSchedule.schedule_dynamic("...", policy="guided")``.
"""

from __future__ import annotations

import math

import numpy as np
from loopty import (
    Arr,
    Fin,
    Int,
    Real,
    csr_segment_for,
    dims,
    kernel,
    local_scratch,
)


(
    _n_d,
    _nnz_d,
    _n_verts_d,
    _n_unsplit_d,
    _n_split_d,
    _n_vids_d,
    _n_inv_d,
    _n_leaves_d,
    _n_dof_d,
    _n_pidx_d,
    _n_pinv_d,
    _n_aq_d,
    _n_qflat_d,
    _n_cp_d,
    _n_blocks_d,
    _n_data_d,
    _n_wv_d,
    _n_ww_d,
) = dims(
    "n_d nnz_d n_verts_d n_unsplit_d n_split_d n_vids_d n_inv_d "
    "n_leaves_d n_dof_d n_pidx_d n_pinv_d n_aq_d n_qflat_d n_cp_d "
    "n_blocks_d n_data_d n_wv_d n_ww_d"
)


@kernel(non_polyhedral=True)
def mg_csr_gs_sweep_lir_kernel(
    indptr: Arr[Fin[_n_d + 1], np.int32],  # pyright: ignore
    indices: Arr[Fin[_nnz_d], np.int32],  # pyright: ignore
    data: Arr[Fin[_nnz_d], Real],  # pyright: ignore
    diag_inv: Arr[Fin[_n_d], Real],  # pyright: ignore
    omega: Real,  # pyright: ignore
    direction: Int,  # pyright: ignore
    rhs: Arr[Fin[_n_d], Real],  # pyright: ignore
    u: Arr[Fin[_n_d], Real],  # pyright: ignore
) -> None:
    """Apply a sequential forward (``>= 0``) or backward (``< 0``) CSR GS sweep."""
    if direction >= 0:
        for i in Fin[_n_d]:
            di = diag_inv[i]
            if di == 0.0:
                u[i] = 0.0
                continue
            acc = rhs[i]
            for p in csr_segment_for(indptr, i):
                j = indices[p]
                if j < i:
                    acc -= data[p] * u[j]
            u[i] = omega * di * acc
    else:
        for step in Fin[_n_d]:
            i = _n_d - 1 - step
            di = diag_inv[i]
            if di == 0.0:
                u[i] = 0.0
                continue
            acc = rhs[i]
            for p in csr_segment_for(indptr, i):
                j = indices[p]
                if j > i:
                    acc -= data[p] * u[j]
            u[i] = omega * di * acc


@kernel(non_polyhedral=True)
def mg_apply_vertex_sheet_block_lir_kernel(
    unsplit_idx: Arr[Fin[_n_unsplit_d], np.int32],  # pyright: ignore
    unsplit_diag_inv: Arr[Fin[_n_unsplit_d], Real],  # pyright: ignore
    split_grp_offsets: Arr[Fin[_n_split_d + 1], np.int32],  # pyright: ignore
    split_grp_vids: Arr[Fin[_n_vids_d], np.int32],  # pyright: ignore
    split_inv_offsets: Arr[Fin[_n_split_d], np.int64],  # pyright: ignore
    split_inv_data: Arr[Fin[_n_inv_d], Real],  # pyright: ignore
    omega: Real,  # pyright: ignore
    rhs: Arr[Fin[_n_verts_d], Real],  # pyright: ignore
    out: Arr[Fin[_n_verts_d], Real],  # pyright: ignore
) -> None:
    """Apply damped unsplit-diagonal + split-sheet block smoother on hat vertices."""
    for v in Fin[_n_verts_d]:
        out[v] = 0.0
    for i in Fin[_n_unsplit_d]:
        v = unsplit_idx[i]
        out[v] = omega * unsplit_diag_inv[i] * rhs[v]
    for g in Fin[_n_split_d]:
        o0 = split_grp_offsets[g]
        o1 = split_grp_offsets[g + 1]
        kv = o1 - o0
        inv_off = split_inv_offsets[g]
        for i in range(kv):
            row_off = inv_off + i * kv
            acc = 0.0
            for j in range(kv):
                acc += split_inv_data[row_off + j] * rhs[split_grp_vids[o0 + j]]
            out[split_grp_vids[o0 + i]] = omega * acc


@kernel(non_polyhedral=True)
def mg_apply_leaf_block_jacobi_lir_kernel(
    starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    inv_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    inv_data: Arr[Fin[_n_inv_d], Real],  # pyright: ignore
    omega: Real,  # pyright: ignore
    rhs: Arr[Fin[_n_dof_d], Real],  # pyright: ignore
    out: Arr[Fin[_n_dof_d], Real],  # pyright: ignore
) -> None:
    """Apply variable-size leaf diagonal block-Jacobi smoother in parallel."""
    for b in Fin[_n_leaves_d]:
        s0 = starts[b]
        s1 = ends[b]
        nb = s1 - s0
        inv_off = inv_offsets[b]
        for i in range(nb):
            row_off = inv_off + i * nb
            acc = 0.0
            for j in range(nb):
                acc += inv_data[row_off + j] * rhs[s0 + j]
            out[s0 + i] = omega * acc


@kernel(non_polyhedral=True)
def mg_apply_leaf_ras_lir_kernel(
    starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    is_coupled: Arr[Fin[_n_leaves_d], np.int32],  # pyright: ignore
    d0_inv_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    d0_inv_data: Arr[Fin[_n_inv_d], Real],  # pyright: ignore
    patch_idx_offsets: Arr[Fin[_n_leaves_d + 1], np.int64],  # pyright: ignore
    patch_idx_data: Arr[Fin[_n_pidx_d], np.int64],  # pyright: ignore
    patch_inv_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    patch_inv_data: Arr[Fin[_n_pinv_d], Real],  # pyright: ignore
    omega: Real,  # pyright: ignore
    rhs: Arr[Fin[_n_dof_d], Real],  # pyright: ignore
    out: Arr[Fin[_n_dof_d], Real],  # pyright: ignore
) -> None:
    """Apply variable-size leaf Restricted Additive Schwarz smoother."""
    for b in Fin[_n_leaves_d]:
        tmp_r = local_scratch((256,), float)
        s0 = starts[b]
        s1 = ends[b]
        nb = s1 - s0
        if is_coupled[b] != 0:
            p0 = patch_idx_offsets[b]
            p1 = patch_idx_offsets[b + 1]
            np_sz = p1 - p0
            inv_off = patch_inv_offsets[b]
            if np_sz <= 256:
                for j in range(np_sz):
                    tmp_r[j] = rhs[patch_idx_data[p0 + j]]
                for i in range(nb):
                    row_off = inv_off + i * np_sz
                    acc = 0.0
                    for j in range(np_sz):
                        acc += patch_inv_data[row_off + j] * tmp_r[j]
                    out[s0 + i] = omega * acc
            else:
                for i in range(nb):
                    row_off = inv_off + i * np_sz
                    acc = 0.0
                    for j in range(np_sz):
                        acc += (
                            patch_inv_data[row_off + j]
                            * rhs[patch_idx_data[p0 + j]]
                        )
                    out[s0 + i] = omega * acc
        else:
            inv_off = d0_inv_offsets[b]
            for i in range(nb):
                row_off = inv_off + i * nb
                acc = 0.0
                for j in range(nb):
                    acc += d0_inv_data[row_off + j] * rhs[s0 + j]
                out[s0 + i] = omega * acc


@kernel(non_polyhedral=True)
def mg_leaf_curl_spmm_batched_lir_kernel(
    aq_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    aq_ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    c_row_ptr: Arr[Fin[_n_aq_d + 1], np.int64],  # pyright: ignore
    c_col_idx: Arr[Fin[_nnz_d], np.int32],  # pyright: ignore
    c_v0: Arr[Fin[_nnz_d], Real],  # pyright: ignore
    c_v1: Arr[Fin[_nnz_d], Real],  # pyright: ignore
    c_v2: Arr[Fin[_nnz_d], Real],  # pyright: ignore
    leaf_ranks: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    q_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    q_flat: Arr[Fin[_n_qflat_d], Real],  # pyright: ignore
    cproj_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    cp0_out: Arr[Fin[_n_cp_d], Real],  # pyright: ignore
    cp1_out: Arr[Fin[_n_cp_d], Real],  # pyright: ignore
    cp2_out: Arr[Fin[_n_cp_d], Real],  # pyright: ignore
) -> None:
    """Compute batched 3-component sparse surface-curl SpMM over leaves."""
    for b in Fin[_n_leaves_d]:
        q0 = aq_starts[b]
        q1 = aq_ends[b]
        rb = leaf_ranks[b]
        if q1 <= q0 or rb <= 0:
            continue
        qb_off = q_offsets[b]
        o_base = cproj_offsets[b]
        for iq in range(q0, q1):
            roff = o_base + (iq - q0) * rb
            for c in range(rb):
                cp0_out[roff + c] = 0.0
                cp1_out[roff + c] = 0.0
                cp2_out[roff + c] = 0.0
            for p in csr_segment_for(c_row_ptr, iq):
                qrow_off = qb_off + c_col_idx[p] * rb
                v0 = c_v0[p]
                v1 = c_v1[p]
                v2 = c_v2[p]
                for c in range(rb):
                    qv = q_flat[qrow_off + c]
                    cp0_out[roff + c] += v0 * qv
                    cp1_out[roff + c] += v1 * qv
                    cp2_out[roff + c] += v2 * qv


@kernel(non_polyhedral=True)
def mg_compute_block_norms_lir_kernel(
    nrows: Arr[Fin[_n_blocks_d], np.int64],  # pyright: ignore
    ncols: Arr[Fin[_n_blocks_d], np.int64],  # pyright: ignore
    offsets: Arr[Fin[_n_blocks_d], np.int64],  # pyright: ignore
    data: Arr[Fin[_n_data_d], Real],  # pyright: ignore
    norm_mode: Int,  # pyright: ignore
    v_offsets: Arr[Fin[_n_blocks_d], np.int64],  # pyright: ignore
    w_offsets: Arr[Fin[_n_blocks_d], np.int64],  # pyright: ignore
    work_v: Arr[Fin[_n_wv_d], Real],  # pyright: ignore
    work_w: Arr[Fin[_n_ww_d], Real],  # pyright: ignore
    out_norms: Arr[Fin[_n_blocks_d], Real],  # pyright: ignore
) -> None:
    """Compute Frobenius (mode 0) or 10-iter power-iteration spectral norms."""
    for b in Fin[_n_blocks_d]:
        m = nrows[b]
        n = ncols[b]
        if m <= 0 or n <= 0:
            out_norms[b] = 0.0
            continue
        base = offsets[b]
        if norm_mode == 0:
            s2 = 0.0
            sz = m * n
            for k in range(sz):
                av = data[base + k]
                s2 += av * av
            out_norms[b] = math.sqrt(s2)
            continue
        v_off = v_offsets[b]
        w_off = w_offsets[b]
        best_j = 0
        best_c2 = -1.0
        for j in range(n):
            c2 = 0.0
            for i in range(m):
                val = data[base + i * n + j]
                c2 += val * val
            if c2 > best_c2:
                best_c2 = c2
                best_j = j
        if best_c2 <= 1e-300:
            out_norms[b] = 0.0
            continue
        for j in range(n):
            if j == best_j:
                work_v[v_off + j] = 1.0
            else:
                work_v[v_off + j] = 0.0
        sigma = 0.0
        for _it in range(10):
            wn2 = 0.0
            for i in range(m):
                row_off = base + i * n
                acc = 0.0
                for j in range(n):
                    acc += data[row_off + j] * work_v[v_off + j]
                work_w[w_off + i] = acc
                wn2 += acc * acc
            if wn2 <= 1e-300:
                sigma = 0.0
                break
            inv_w = 1.0 / math.sqrt(wn2)
            for i in range(m):
                work_w[w_off + i] = work_w[w_off + i] * inv_w
            vn2 = 0.0
            for j in range(n):
                acc = 0.0
                for i in range(m):
                    acc += data[base + i * n + j] * work_w[w_off + i]
                work_v[v_off + j] = acc
                vn2 += acc * acc
            if vn2 <= 1e-300:
                sigma = 0.0
                break
            sigma = math.sqrt(vn2)
            inv_v = 1.0 / sigma
            for j in range(n):
                work_v[v_off + j] = work_v[v_off + j] * inv_v
        out_norms[b] = sigma
