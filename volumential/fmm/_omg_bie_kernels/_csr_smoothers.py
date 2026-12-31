# SPDX-License-Identifier: MIT
"""Checked Loopty LIR CSR smoothers, block norms, and topology/curl builders.

All smoothers, norm scanners, and data-structure builders (including the
retired heapsort-merge leaf curl CSR extractor and batched leaf topology BFS
formerly in raw C99) are expressed purely as checked
``@kernel(non_polyhedral=True)`` LIR kernels compiled in a single
:class:`~loopty.StageBundle`, with full real + complex dtype polymorphism.
"""

from __future__ import annotations

import math

import numpy as np
from loopty import (
    Arr,
    Const,
    Fin,
    Int,
    Real,
    csr_segment_for,
    dims,
    kernel,
    local_scratch,
)

from volumential.fmm._omg_bie_kernels._special_sub import _T_lir


(
    _n_d, _nnz_d, _n_verts_d, _n_unsplit_d, _n_split_d, _n_vids_d, _n_inv_d,
    _n_leaves_d, _n_dof_d, _n_pidx_d, _n_pinv_d, _n_aq_d, _n_qflat_d, _n_cp_d,
    _n_blocks_d, _n_data_d, _n_wv_d, _n_ww_d, _n_nodes_d, _n_ent_d, _n_nbr_d,
    _n_c0_ip_d, _n_c0_nz_d, _n_c1_nz_d, _n_c2_nz_d, _n_raw_d, _n_out_aq_d,
    _n_out_nz_d,
) = dims(
    "n_d nnz_d n_verts_d n_unsplit_d n_split_d n_vids_d n_inv_d "
    "n_leaves_d n_dof_d n_pidx_d n_pinv_d n_aq_d n_qflat_d n_cp_d "
    "n_blocks_d n_data_d n_wv_d n_ww_d n_nodes_d n_ent_d n_nbr_d "
    "n_c0_ip_d n_c0_nz_d n_c1_nz_d n_c2_nz_d n_raw_d n_out_aq_d n_out_nz_d"
)


@kernel(non_polyhedral=True)
def mg_csr_gs_sweep_lir_kernel(
    indptr: Arr[Fin[_n_d + 1], np.int32],  # pyright: ignore
    indices: Arr[Fin[_nnz_d], np.int32],  # pyright: ignore
    data: Arr[Fin[_nnz_d], _T_lir],  # pyright: ignore
    diag_inv: Arr[Fin[_n_d], _T_lir],  # pyright: ignore
    omega: Real,  # pyright: ignore
    direction: Int,  # pyright: ignore
    rhs: Arr[Fin[_n_d], _T_lir],  # pyright: ignore
    u: Arr[Fin[_n_d], _T_lir],  # pyright: ignore
) -> None:
    """Apply a sequential forward (``>= 0``) or backward (``< 0``) CSR GS sweep."""
    if direction >= 0:
        for i in Fin[_n_d]:
            di = diag_inv[i]
            if abs(di) == 0.0:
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
            if abs(di) == 0.0:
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
    inv_data: Arr[Fin[_n_inv_d], _T_lir],  # pyright: ignore
    omega: Real,  # pyright: ignore
    rhs: Arr[Fin[_n_dof_d], _T_lir],  # pyright: ignore
    out: Arr[Fin[_n_dof_d], _T_lir],  # pyright: ignore
) -> None:
    """Apply variable-size leaf diagonal block-Jacobi smoother in parallel."""
    for b in Fin[_n_leaves_d]:
        s0 = starts[b]
        s1 = ends[b]
        nb = s1 - s0
        inv_off = inv_offsets[b]
        for i in range(nb):
            row_off = inv_off + i * nb
            acc = inv_data[row_off] * rhs[s0] if nb > 0 else 0.0
            for j in range(1, nb):
                acc += inv_data[row_off + j] * rhs[s0 + j]
            out[s0 + i] = omega * acc


@kernel(non_polyhedral=True)
def mg_apply_leaf_ras_lir_kernel(
    starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    is_coupled: Arr[Fin[_n_leaves_d], np.int32],  # pyright: ignore
    d0_inv_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    d0_inv_data: Arr[Fin[_n_inv_d], _T_lir],  # pyright: ignore
    patch_idx_offsets: Arr[Fin[_n_leaves_d + 1], np.int64],  # pyright: ignore
    patch_idx_data: Arr[Fin[_n_pidx_d], np.int64],  # pyright: ignore
    patch_inv_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    patch_inv_data: Arr[Fin[_n_pinv_d], _T_lir],  # pyright: ignore
    omega: Real,  # pyright: ignore
    rhs: Arr[Fin[_n_dof_d], _T_lir],  # pyright: ignore
    out: Arr[Fin[_n_dof_d], _T_lir],  # pyright: ignore
) -> None:
    """Apply variable-size leaf Restricted Additive Schwarz smoother."""
    for b in Fin[_n_leaves_d]:
        tmp_r = local_scratch((256,), _T_lir)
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
                    acc = patch_inv_data[row_off] * tmp_r[0] if np_sz > 0 else 0.0
                    for j in range(1, np_sz):
                        acc += patch_inv_data[row_off + j] * tmp_r[j]
                    out[s0 + i] = omega * acc
            else:
                for i in range(nb):
                    row_off = inv_off + i * np_sz
                    acc = (
                        patch_inv_data[row_off] * rhs[patch_idx_data[p0]]
                        if np_sz > 0
                        else 0.0
                    )
                    for j in range(1, np_sz):
                        acc += (
                            patch_inv_data[row_off + j]
                            * rhs[patch_idx_data[p0 + j]]
                        )
                    out[s0 + i] = omega * acc
        else:
            inv_off = d0_inv_offsets[b]
            for i in range(nb):
                row_off = inv_off + i * nb
                acc = d0_inv_data[row_off] * rhs[s0] if nb > 0 else 0.0
                for j in range(1, nb):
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
    data: Arr[Fin[_n_data_d], _T_lir],  # pyright: ignore
    norm_mode: Int,  # pyright: ignore
    v_offsets: Arr[Fin[_n_blocks_d], np.int64],  # pyright: ignore
    w_offsets: Arr[Fin[_n_blocks_d], np.int64],  # pyright: ignore
    work_v: Arr[Fin[_n_wv_d], _T_lir],  # pyright: ignore
    work_w: Arr[Fin[_n_ww_d], _T_lir],  # pyright: ignore
    out_norms: Arr[Fin[_n_blocks_d], Real],  # pyright: ignore
    is_c: Const[bool],  # pyright: ignore
) -> None:
    """Compute real or complex Frobenius (0) or 10-iter spectral (1) norms."""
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
                av = abs(data[base + k])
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
                av = abs(data[base + i * n + j])
                c2 += av * av
            if c2 > best_c2:
                best_c2 = c2
                best_j = j
        if best_c2 <= 1e-300:
            out_norms[b] = 0.0
            continue
        for j in range(n):
            work_v[v_off + j] = 1.0 if j == best_j else 0.0
        sigma = 0.0
        for _it in range(10):
            wn2 = 0.0
            for i in range(m):
                row_off = base + i * n
                acc = data[row_off] * work_v[v_off]
                for j in range(1, n):
                    acc += data[row_off + j] * work_v[v_off + j]
                work_w[w_off + i] = acc
                aw = abs(acc)
                wn2 += aw * aw
            if wn2 <= 1e-300:
                sigma = 0.0
                break
            inv_w = 1.0 / math.sqrt(wn2)
            for i in range(m):
                work_w[w_off + i] = work_w[w_off + i] * inv_w
            vn2 = 0.0
            for j in range(n):
                if is_c:
                    d0 = data[base + j]
                    acc = complex(d0.real, -d0.imag) * work_w[w_off]
                    for i in range(1, m):
                        di = data[base + i * n + j]
                        acc += complex(di.real, -di.imag) * work_w[w_off + i]
                else:
                    acc = data[base + j] * work_w[w_off]
                    for i in range(1, m):
                        acc += data[base + i * n + j] * work_w[w_off + i]
                work_v[v_off + j] = acc
                av2 = abs(acc)
                vn2 += av2 * av2
            if vn2 <= 1e-300:
                sigma = 0.0
                break
            sigma = math.sqrt(vn2)
            inv_v = 1.0 / sigma
            for j in range(n):
                work_v[v_off + j] = work_v[v_off + j] * inv_v
        out_norms[b] = sigma


@kernel(non_polyhedral=True)
def mg_batched_leaf_topo_bfs_lir_kernel(
    has_node_elem: Int,  # pyright: ignore
    has_comp_ids: Int,  # pyright: ignore
    has_straddling: Int,  # pyright: ignore
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    perm: Arr[Fin[_n_nodes_d], np.int64],  # pyright: ignore
    nbr_indptr: Arr[Fin[_n_ent_d + 1], np.int32],  # pyright: ignore
    nbr_indices: Arr[Fin[_n_nbr_d], np.int32],  # pyright: ignore
    node_elem: Arr[Fin[_n_nodes_d], np.int64],  # pyright: ignore
    comp_ids: Arr[Fin[_n_nodes_d], np.int64],  # pyright: ignore
    straddling_flags: Arr[Fin[_n_ent_d], np.int32],  # pyright: ignore
    stamp: Arr[Fin[_n_ent_d], np.int32],  # pyright: ignore
    ent_label: Arr[Fin[_n_ent_d], np.int32],  # pyright: ignore
    ent_comp: Arr[Fin[_n_ent_d], np.int32],  # pyright: ignore
    bfs_queue: Arr[Fin[_n_ent_d], np.int32],  # pyright: ignore
    loc_ents: Arr[Fin[_n_ent_d], np.int32],  # pyright: ignore
    out_sheet_id: Arr[Fin[_n_nodes_d], np.int32],  # pyright: ignore
    out_leaf_n_sheets: Arr[Fin[_n_leaves_d], np.int32],  # pyright: ignore
    out_is_boundary: Arr[Fin[_n_nodes_d], np.int32],  # pyright: ignore
) -> None:
    """Pure-Loopty leaf topological BFS sheet partitioner and boundary detector."""
    for b in Fin[_n_leaves_d]:
        s0 = leaf_starts[b]
        s1 = leaf_ends[b]
        m = s1 - s0
        st = b + 1
        n_loc_e = 0
        for p in range(m):
            gi = perm[s0 + p]
            ent = node_elem[gi] if has_node_elem != 0 else gi
            if stamp[ent] != st:
                stamp[ent] = st
                ent_label[ent] = -1
                ent_comp[ent] = comp_ids[gi] if has_comp_ids != 0 else -1
                loc_ents[n_loc_e] = ent
                n_loc_e += 1
        cur_sh = 0
        for idx in range(n_loc_e):
            e0 = loc_ents[idx]
            if ent_label[e0] != -1:
                continue
            ent_label[e0] = cur_sh
            c0 = ent_comp[e0]
            qh = 0
            qt = 1
            bfs_queue[0] = e0
            while qh < qt:
                ec = bfs_queue[qh]
                qh += 1
                for p in csr_segment_for(nbr_indptr, ec):
                    en = nbr_indices[p]
                    if stamp[en] != st or ent_label[en] != -1:
                        continue
                    if has_comp_ids != 0 and ent_comp[en] != c0:
                        continue
                    ent_label[en] = cur_sh
                    bfs_queue[qt] = en
                    qt += 1
            cur_sh += 1
        out_leaf_n_sheets[b] = cur_sh
        for p in range(m):
            gi = perm[s0 + p]
            ent = node_elem[gi] if has_node_elem != 0 else gi
            lbl = ent_label[ent]
            out_sheet_id[s0 + p] = lbl
            is_b = (
                1
                if (has_straddling != 0 and straddling_flags[ent] != 0)
                else 0
            )
            if is_b == 0:
                for q in csr_segment_for(nbr_indptr, ent):
                    en = nbr_indices[q]
                    if stamp[en] != st or ent_label[en] != lbl:
                        is_b = 1
                        break
            out_is_boundary[s0 + p] = is_b


@kernel(non_polyhedral=True)
def mg_extract_leaf_curl_csr_lir_kernel(
    phase: Int,  # pyright: ignore
    same_pattern: Int,  # pyright: ignore
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    perm: Arr[Fin[_n_nodes_d], np.int64],  # pyright: ignore
    c0_ip: Arr[Fin[_n_c0_ip_d], np.int32],  # pyright: ignore
    c0_ix: Arr[Fin[_n_c0_nz_d], np.int32],  # pyright: ignore
    c0_dt: Arr[Fin[_n_c0_nz_d], Real],  # pyright: ignore
    c1_ip: Arr[Fin[_n_c0_ip_d], np.int32],  # pyright: ignore
    c1_ix: Arr[Fin[_n_c1_nz_d], np.int32],  # pyright: ignore
    c1_dt: Arr[Fin[_n_c1_nz_d], Real],  # pyright: ignore
    c2_ip: Arr[Fin[_n_c0_ip_d], np.int32],  # pyright: ignore
    c2_ix: Arr[Fin[_n_c2_nz_d], np.int32],  # pyright: ignore
    c2_dt: Arr[Fin[_n_c2_nz_d], Real],  # pyright: ignore
    raw_offsets: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    ws_row: Arr[Fin[_n_raw_d], np.int64],  # pyright: ignore
    ws_col: Arr[Fin[_n_raw_d], np.int32],  # pyright: ignore
    ws_v0: Arr[Fin[_n_raw_d], Real],  # pyright: ignore
    ws_v1: Arr[Fin[_n_raw_d], Real],  # pyright: ignore
    ws_v2: Arr[Fin[_n_raw_d], Real],  # pyright: ignore
    aq_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    nnz_starts: Arr[Fin[_n_leaves_d], np.int64],  # pyright: ignore
    out_aq_idx: Arr[Fin[_n_out_aq_d], np.int64],  # pyright: ignore
    out_row_counts: Arr[Fin[_n_out_aq_d], np.int64],  # pyright: ignore
    out_col_idx: Arr[Fin[_n_out_nz_d], np.int32],  # pyright: ignore
    out_v0: Arr[Fin[_n_out_nz_d], Real],  # pyright: ignore
    out_v1: Arr[Fin[_n_out_nz_d], Real],  # pyright: ignore
    out_v2: Arr[Fin[_n_out_nz_d], Real],  # pyright: ignore
) -> None:
    """Pure-Loopty 2-phase heapsort-merge leaf surface-curl CSR extractor."""
    for b in Fin[_n_leaves_d]:
        s0 = leaf_starts[b]
        s1 = leaf_ends[b]
        nb = s1 - s0
        base = raw_offsets[b]
        pos = 0
        if same_pattern != 0:
            for j in range(nb):
                gc = perm[s0 + j]
                for p in csr_segment_for(c0_ip, gc):
                    ws_row[base + pos] = c0_ix[p]
                    ws_col[base + pos] = j
                    ws_v0[base + pos] = c0_dt[p]
                    ws_v1[base + pos] = c1_dt[p]
                    ws_v2[base + pos] = c2_dt[p]
                    pos += 1
        else:
            for j in range(nb):
                gc = perm[s0 + j]
                for p in csr_segment_for(c0_ip, gc):
                    ws_row[base + pos] = c0_ix[p]
                    ws_col[base + pos] = j
                    ws_v0[base + pos] = c0_dt[p]
                    ws_v1[base + pos] = 0.0
                    ws_v2[base + pos] = 0.0
                    pos += 1
                for p in csr_segment_for(c1_ip, gc):
                    ws_row[base + pos] = c1_ix[p]
                    ws_col[base + pos] = j
                    ws_v0[base + pos] = 0.0
                    ws_v1[base + pos] = c1_dt[p]
                    ws_v2[base + pos] = 0.0
                    pos += 1
                for p in csr_segment_for(c2_ip, gc):
                    ws_row[base + pos] = c2_ix[p]
                    ws_col[base + pos] = j
                    ws_v0[base + pos] = 0.0
                    ws_v1[base + pos] = 0.0
                    ws_v2[base + pos] = c2_dt[p]
                    pos += 1
        if pos == 0:
            if phase == 0:
                aq_starts[b] = 0
                nnz_starts[b] = 0
            continue
        # In-place heapsort by (row, col) lexicographic key
        start_idx = (pos - 2) // 2
        while start_idx >= 0:
            root = start_idx
            while 2 * root + 1 < pos:
                ch = 2 * root + 1
                sw = root
                r_sw = ws_row[base + sw]
                c_sw = ws_col[base + sw]
                r_ch = ws_row[base + ch]
                c_ch = ws_col[base + ch]
                if r_sw < r_ch or (r_sw == r_ch and c_sw < c_ch):
                    sw = ch
                    r_sw = r_ch
                    c_sw = c_ch
                if ch + 1 < pos:
                    r_c2 = ws_row[base + ch + 1]
                    c_c2 = ws_col[base + ch + 1]
                    if r_sw < r_c2 or (r_sw == r_c2 and c_sw < c_c2):
                        sw = ch + 1
                if sw == root:
                    break
                tr = ws_row[base + root]
                tc = ws_col[base + root]
                t0 = ws_v0[base + root]
                t1 = ws_v1[base + root]
                t2 = ws_v2[base + root]
                ws_row[base + root] = ws_row[base + sw]
                ws_col[base + root] = ws_col[base + sw]
                ws_v0[base + root] = ws_v0[base + sw]
                ws_v1[base + root] = ws_v1[base + sw]
                ws_v2[base + root] = ws_v2[base + sw]
                ws_row[base + sw] = tr
                ws_col[base + sw] = tc
                ws_v0[base + sw] = t0
                ws_v1[base + sw] = t1
                ws_v2[base + sw] = t2
                root = sw
            start_idx -= 1
        end_idx = pos - 1
        while end_idx > 0:
            tr = ws_row[base + end_idx]
            tc = ws_col[base + end_idx]
            t0 = ws_v0[base + end_idx]
            t1 = ws_v1[base + end_idx]
            t2 = ws_v2[base + end_idx]
            ws_row[base + end_idx] = ws_row[base]
            ws_col[base + end_idx] = ws_col[base]
            ws_v0[base + end_idx] = ws_v0[base]
            ws_v1[base + end_idx] = ws_v1[base]
            ws_v2[base + end_idx] = ws_v2[base]
            ws_row[base] = tr
            ws_col[base] = tc
            ws_v0[base] = t0
            ws_v1[base] = t1
            ws_v2[base] = t2
            root = 0
            while 2 * root + 1 < end_idx:
                ch = 2 * root + 1
                sw = root
                r_sw = ws_row[base + sw]
                c_sw = ws_col[base + sw]
                r_ch = ws_row[base + ch]
                c_ch = ws_col[base + ch]
                if r_sw < r_ch or (r_sw == r_ch and c_sw < c_ch):
                    sw = ch
                    r_sw = r_ch
                    c_sw = c_ch
                if ch + 1 < end_idx:
                    r_c2 = ws_row[base + ch + 1]
                    c_c2 = ws_col[base + ch + 1]
                    if r_sw < r_c2 or (r_sw == r_c2 and c_sw < c_c2):
                        sw = ch + 1
                if sw == root:
                    break
                tr2 = ws_row[base + root]
                tc2 = ws_col[base + root]
                u0 = ws_v0[base + root]
                u1 = ws_v1[base + root]
                u2 = ws_v2[base + root]
                ws_row[base + root] = ws_row[base + sw]
                ws_col[base + root] = ws_col[base + sw]
                ws_v0[base + root] = ws_v0[base + sw]
                ws_v1[base + root] = ws_v1[base + sw]
                ws_v2[base + root] = ws_v2[base + sw]
                ws_row[base + sw] = tr2
                ws_col[base + sw] = tc2
                ws_v0[base + sw] = u0
                ws_v1[base + sw] = u1
                ws_v2[base + sw] = u2
                root = sw
            end_idx -= 1
        # Coalesce duplicates and count/emit CSR rows
        n_u = 0
        n_rows = 0
        prev_r = -1
        q_base = aq_starts[b] if phase == 1 else 0
        z_base = nnz_starts[b] if phase == 1 else 0
        i = 0
        while i < pos:
            r_id = ws_row[base + i]
            c_id = ws_col[base + i]
            a0 = ws_v0[base + i]
            a1 = ws_v1[base + i]
            a2 = ws_v2[base + i]
            i += 1
            while i < pos and ws_row[base + i] == r_id and ws_col[base + i] == c_id:
                a0 += ws_v0[base + i]
                a1 += ws_v1[base + i]
                a2 += ws_v2[base + i]
                i += 1
            if a0 == 0.0 and a1 == 0.0 and a2 == 0.0:
                continue
            if r_id != prev_r:
                if phase == 1:
                    out_aq_idx[q_base + n_rows] = r_id
                    out_row_counts[q_base + n_rows] = 0
                prev_r = r_id
                n_rows += 1
            if phase == 1:
                out_row_counts[q_base + n_rows - 1] += 1
                out_col_idx[z_base + n_u] = c_id
                out_v0[z_base + n_u] = a0
                out_v1[z_base + n_u] = a1
                out_v2[z_base + n_u] = a2
            n_u += 1
        if phase == 0:
            aq_starts[b] = n_rows
            nnz_starts[b] = n_u
