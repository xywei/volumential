# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
# pyright: reportGeneralTypeIssues=false
"""Checked Loopty LIR CSR smoothers, topology/curl builders, and pair kernels."""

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

from volumential.fmm._omg_bie_kernels._special_sub import (
    _omg_eval_scalar_greens_sub,
    _omg_eval_vec_greens_sub,
    _T_lir,
)


(
    _n_d, _nnz_d, _n_verts_d, _n_unsplit_d, _n_split_d, _n_vids_d, _n_inv_d,
    _n_leaves_d, _n_dof_d, _n_pidx_d, _n_pinv_d, _n_aq_d, _n_qflat_d, _n_cp_d,
    _n_blocks_d, _n_data_d, _n_wv_d, _n_ww_d, _n_nodes_d, _n_ent_d, _n_nbr_d,
    _n_c0_ip_d, _n_c0_nz_d, _n_c1_nz_d, _n_c2_nz_d, _n_raw_d, _n_out_aq_d,
    _n_out_nz_d, _n_pairs_d, _n_tri_t_d, _n_tri_s_d, _n_q_d, _n_hi_d, _n_loc_d,
    _n_qt_d, _n_qs_d, _n_r1_d, _n_out_d, _n_box_d, _r_pad_d, _s_pad_d, _dim_d,
    _r_vec_d, _r_sc_d, _n_ws_ksl_d, _n_ws_dlf_d, _n_ws_tr_d, _n_ws_vec_d,
    _n_ws_gdl_d, _n_m_dip_d, _n_m_curl_d, _n_m_vmt_d, _n_m_vms_d, _n_r1v_d,
    _n_rev_d,
) = dims(
    "n_d nnz_d n_verts_d n_unsplit_d n_split_d n_vids_d n_inv_d n_leaves_d "
    "n_dof_d n_pidx_d n_pinv_d n_aq_d n_qflat_d n_cp_d n_blocks_d n_data_d "
    "n_wv_d n_ww_d n_nodes_d n_ent_d n_nbr_d n_c0_ip_d n_c0_nz_d n_c1_nz_d "
    "n_c2_nz_d n_raw_d n_out_aq_d n_out_nz_d n_pairs_d n_tri_t_d n_tri_s_d "
    "n_q_d n_hi_d n_loc_d n_qt_d n_qs_d n_r1_d n_out_d n_box_d r_pad_d "
    "s_pad_d dim_d r_vec_d r_sc_d n_ws_ksl_d n_ws_dlf_d n_ws_tr_d n_ws_vec_d "
    "n_ws_gdl_d n_m_dip_d n_m_curl_d n_m_vmt_d n_m_vms_d n_r1v_d n_rev_d"
)


@kernel(non_polyhedral=True)
def mg_csr_gs_sweep_lir_kernel(
    indptr: Arr[Fin[_n_d + 1], np.int32], indices: Arr[Fin[_nnz_d], np.int32],
    data: Arr[Fin[_nnz_d], _T_lir], diag_inv: Arr[Fin[_n_d], _T_lir],
    omega: Real, direction: Int,
    rhs: Arr[Fin[_n_d], _T_lir], u: Arr[Fin[_n_d], _T_lir],
) -> None:
    """Apply a sequential forward (``>= 0``) or backward (``< 0``) CSR GS sweep."""
    for step in Fin[_n_d]:
        i = step if direction >= 0 else (_n_d - 1 - step)
        di = diag_inv[i]
        if abs(di) == 0.0:
            u[i] = 0.0
            continue
        acc = rhs[i]
        for p in csr_segment_for(indptr, i):
            j = indices[p]
            if (direction >= 0 and j < i) or (direction < 0 and j > i):
                acc -= data[p] * u[j]
        u[i] = omega * di * acc


@kernel(non_polyhedral=True)
def mg_apply_vertex_sheet_block_lir_kernel(
    unsplit_idx: Arr[Fin[_n_unsplit_d], np.int32],
    unsplit_diag_inv: Arr[Fin[_n_unsplit_d], Real],
    split_grp_offsets: Arr[Fin[_n_split_d + 1], np.int32],
    split_grp_vids: Arr[Fin[_n_vids_d], np.int32],
    split_inv_offsets: Arr[Fin[_n_split_d], np.int64],
    split_inv_data: Arr[Fin[_n_inv_d], Real], omega: Real,
    rhs: Arr[Fin[_n_verts_d], Real], out: Arr[Fin[_n_verts_d], Real],
) -> None:
    """Apply damped unsplit-diagonal + split-sheet block smoother on hat vertices."""
    for v in Fin[_n_verts_d]:
        out[v] = 0.0
    for i in Fin[_n_unsplit_d]:
        v = unsplit_idx[i]
        out[v] = omega * unsplit_diag_inv[i] * rhs[v]
    for g in Fin[_n_split_d]:
        o0, o1 = split_grp_offsets[g], split_grp_offsets[g + 1]
        kv, io = o1 - o0, split_inv_offsets[g]
        for i in range(kv):
            ro, acc = io + i * kv, 0.0
            for j in range(kv):
                acc += split_inv_data[ro + j] * rhs[split_grp_vids[o0 + j]]
            out[split_grp_vids[o0 + i]] = omega * acc


@kernel(non_polyhedral=True)
def _mg_leaf_smoother_core(
    starts: Arr[Fin[_n_leaves_d], np.int64], ends: Arr[Fin[_n_leaves_d], np.int64],
    d0_inv_offsets: Arr[Fin[_n_leaves_d], np.int64],
    d0_inv_data: Arr[Fin[_n_inv_d], _T_lir],
    omega: Real,
    rhs: Arr[Fin[_n_dof_d], _T_lir], out: Arr[Fin[_n_dof_d], _T_lir],
    is_coupled: Arr[Fin[_n_leaves_d], np.int32] | None = None,
    patch_idx_offsets: Arr[Fin[_n_leaves_d + 1], np.int64] | None = None,
    patch_idx_data: Arr[Fin[_n_pidx_d], np.int64] | None = None,
    patch_inv_offsets: Arr[Fin[_n_leaves_d], np.int64] | None = None,
    patch_inv_data: Arr[Fin[_n_pinv_d], _T_lir] | None = None,
    *,
    is_ras: Const[bool] = False,
) -> None:
    """Apply variable-size leaf block-Jacobi or RAS smoother in parallel."""
    for b in Fin[_n_leaves_d]:
        s0, nb = starts[b], ends[b] - starts[b]
        if (
            is_ras and is_coupled is not None and patch_idx_offsets is not None
            and patch_idx_data is not None and patch_inv_offsets is not None
            and patch_inv_data is not None and is_coupled[b] != 0
        ):
            tmp_r = local_scratch((256,), _T_lir)
            p0, p1 = patch_idx_offsets[b], patch_idx_offsets[b + 1]
            nps, io = p1 - p0, patch_inv_offsets[b]
            if nps <= 256:
                for j in range(nps):
                    tmp_r[j] = rhs[patch_idx_data[p0 + j]]
            for i in range(nb):
                ro = io + i * nps
                acc = (
                    patch_inv_data[ro]
                    * (tmp_r[0] if nps <= 256 else rhs[patch_idx_data[p0]])
                    if nps > 0 else 0.0
                )
                for j in range(1, nps):
                    acc += patch_inv_data[ro + j] * (
                        tmp_r[j] if nps <= 256 else rhs[patch_idx_data[p0 + j]]
                    )
                out[s0 + i] = omega * acc
        else:
            io = d0_inv_offsets[b]
            for i in range(nb):
                ro = io + i * nb
                acc = d0_inv_data[ro] * rhs[s0] if nb > 0 else 0.0
                for j in range(1, nb):
                    acc += d0_inv_data[ro + j] * rhs[s0 + j]
                out[s0 + i] = omega * acc


mg_apply_leaf_block_jacobi_lir_kernel = _mg_leaf_smoother_core.specialize(
    is_ras=False, is_coupled=None, patch_idx_offsets=None, patch_idx_data=None,
    patch_inv_offsets=None, patch_inv_data=None,
)
mg_apply_leaf_block_jacobi_lir_kernel.__name__ = (
    "mg_apply_leaf_block_jacobi_lir_kernel"
)
mg_apply_leaf_ras_lir_kernel = _mg_leaf_smoother_core.specialize(
    is_ras=True, is_coupled=True, patch_idx_offsets=True, patch_idx_data=True,
    patch_inv_offsets=True, patch_inv_data=True,
)
mg_apply_leaf_ras_lir_kernel.__name__ = "mg_apply_leaf_ras_lir_kernel"


@kernel(non_polyhedral=True)
def mg_leaf_curl_spmm_batched_lir_kernel(
    aq_starts: Arr[Fin[_n_leaves_d], np.int64],
    aq_ends: Arr[Fin[_n_leaves_d], np.int64],
    c_row_ptr: Arr[Fin[_n_aq_d + 1], np.int64],
    c_col_idx: Arr[Fin[_nnz_d], np.int32], c_v0: Arr[Fin[_nnz_d], Real],
    c_v1: Arr[Fin[_nnz_d], Real], c_v2: Arr[Fin[_nnz_d], Real],
    leaf_ranks: Arr[Fin[_n_leaves_d], np.int64],
    q_offsets: Arr[Fin[_n_leaves_d], np.int64], q_flat: Arr[Fin[_n_qflat_d], Real],
    cproj_offsets: Arr[Fin[_n_leaves_d], np.int64],
    cp0_out: Arr[Fin[_n_cp_d], Real], cp1_out: Arr[Fin[_n_cp_d], Real],
    cp2_out: Arr[Fin[_n_cp_d], Real],
) -> None:
    """Compute batched 3-component sparse surface-curl SpMM over leaves."""
    for b in Fin[_n_leaves_d]:
        q0, q1, rb = aq_starts[b], aq_ends[b], leaf_ranks[b]
        if q1 <= q0 or rb <= 0:
            continue
        qb_off, ob = q_offsets[b], cproj_offsets[b]
        for iq in range(q0, q1):
            roff = ob + (iq - q0) * rb
            for c in range(rb):
                cp0_out[roff + c] = 0.0
                cp1_out[roff + c] = 0.0
                cp2_out[roff + c] = 0.0
            for p in csr_segment_for(c_row_ptr, iq):
                qo = qb_off + c_col_idx[p] * rb
                v0, v1, v2 = c_v0[p], c_v1[p], c_v2[p]
                for c in range(rb):
                    qv = q_flat[qo + c]
                    cp0_out[roff + c] += v0 * qv
                    cp1_out[roff + c] += v1 * qv
                    cp2_out[roff + c] += v2 * qv


@kernel(non_polyhedral=True)
def mg_compute_block_norms_lir_kernel(
    nrows: Arr[Fin[_n_blocks_d], np.int64], ncols: Arr[Fin[_n_blocks_d], np.int64],
    offsets: Arr[Fin[_n_blocks_d], np.int64], data: Arr[Fin[_n_data_d], _T_lir],
    norm_mode: Int, out_norms: Arr[Fin[_n_blocks_d], Real],
    v_offsets: Arr[Fin[_n_blocks_d], np.int64] | None = None,
    w_offsets: Arr[Fin[_n_blocks_d], np.int64] | None = None,
    work_v: Arr[Fin[_n_wv_d], _T_lir] | None = None,
    work_w: Arr[Fin[_n_ww_d], _T_lir] | None = None,
    *,
    is_c: Const[bool] = False,
) -> None:
    """Compute real or complex Frobenius (0) or 10-iter spectral (1) norms."""
    for b in Fin[_n_blocks_d]:
        m, n = nrows[b], ncols[b]
        if m <= 0 or n <= 0:
            out_norms[b] = 0.0
            continue
        base = offsets[b]
        if (
            norm_mode == 0 or v_offsets is None or w_offsets is None
            or work_v is None or work_w is None
        ):
            s2 = 0.0
            for k in range(m * n):
                av = abs(data[base + k])
                s2 += av * av
            out_norms[b] = math.sqrt(s2)
        else:
            vo, wo, bj, bc2 = v_offsets[b], w_offsets[b], 0, -1.0
            for j in range(n):
                c2 = 0.0
                for i in range(m):
                    av = abs(data[base + i * n + j])
                    c2 += av * av
                if c2 > bc2:
                    bc2, bj = c2, j
            if bc2 <= 1e-300:
                out_norms[b] = 0.0
                continue
            for j in range(n):
                work_v[vo + j] = 1.0 if j == bj else 0.0
            sig = 0.0
            for _it in range(10):
                wn2 = 0.0
                for i in range(m):
                    ro = base + i * n
                    acc = data[ro] * work_v[vo]
                    for j in range(1, n):
                        acc += data[ro + j] * work_v[vo + j]
                    work_w[wo + i] = acc
                    aw = abs(acc)
                    wn2 += aw * aw
                if wn2 <= 1e-300:
                    sig = 0.0
                    break
                iw = 1.0 / math.sqrt(wn2)
                for i in range(m):
                    work_w[wo + i] = work_w[wo + i] * iw
                vn2 = 0.0
                for j in range(n):
                    d0 = data[base + j]
                    acc = (complex(d0.real, -d0.imag) if is_c else d0) * work_w[wo]
                    for i in range(1, m):
                        di = data[base + i * n + j]
                        acc += (
                            complex(di.real, -di.imag) if is_c else di
                        ) * work_w[wo + i]
                    work_v[vo + j] = acc
                    av2 = abs(acc)
                    vn2 += av2 * av2
                if vn2 <= 1e-300:
                    sig = 0.0
                    break
                sig = math.sqrt(vn2)
                iv = 1.0 / sig
                for j in range(n):
                    work_v[vo + j] = work_v[vo + j] * iv
            out_norms[b] = sig


@kernel(non_polyhedral=True)
def mg_batched_leaf_topo_bfs_lir_kernel(
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],
    perm: Arr[Fin[_n_nodes_d], np.int64],
    nbr_indptr: Arr[Fin[_n_ent_d + 1], np.int32],
    nbr_indices: Arr[Fin[_n_nbr_d], np.int32],
    stamp: Arr[Fin[_n_ent_d], np.int32], ent_label: Arr[Fin[_n_ent_d], np.int32],
    ent_comp: Arr[Fin[_n_ent_d], np.int32], bfs_queue: Arr[Fin[_n_ent_d], np.int32],
    loc_ents: Arr[Fin[_n_ent_d], np.int32],
    out_sheet_id: Arr[Fin[_n_nodes_d], np.int32],
    out_leaf_n_sheets: Arr[Fin[_n_leaves_d], np.int32],
    out_is_boundary: Arr[Fin[_n_nodes_d], np.int32],
    node_elem: Arr[Fin[_n_nodes_d], np.int64] | None = None,
    comp_ids: Arr[Fin[_n_nodes_d], np.int64] | None = None,
    straddling_flags: Arr[Fin[_n_ent_d], np.int32] | None = None,
) -> None:
    """Pure-Loopty leaf topological BFS sheet partitioner and boundary detector."""
    for b in Fin[_n_leaves_d]:
        s0, m, st, nle = leaf_starts[b], leaf_ends[b] - leaf_starts[b], b + 1, 0
        for p in range(m):
            gi = perm[s0 + p]
            ent = node_elem[gi] if node_elem is not None else gi
            if stamp[ent] != st:
                stamp[ent] = st
                ent_label[ent] = -1
                ent_comp[ent] = comp_ids[gi] if comp_ids is not None else -1
                loc_ents[nle] = ent
                nle += 1
        csh = 0
        for idx in range(nle):
            e0 = loc_ents[idx]
            if ent_label[e0] != -1:
                continue
            ent_label[e0] = csh
            c0, qh, qt = ent_comp[e0], 0, 1
            bfs_queue[0] = e0
            while qh < qt:
                ec = bfs_queue[qh]
                qh += 1
                for p in csr_segment_for(nbr_indptr, ec):
                    en = nbr_indices[p]
                    if stamp[en] != st or ent_label[en] != -1:
                        continue
                    if comp_ids is not None and ent_comp[en] != c0:
                        continue
                    ent_label[en] = csh
                    bfs_queue[qt] = en
                    qt += 1
            csh += 1
        out_leaf_n_sheets[b] = csh
        for p in range(m):
            gi = perm[s0 + p]
            ent = node_elem[gi] if node_elem is not None else gi
            lbl = ent_label[ent]
            out_sheet_id[s0 + p] = lbl
            is_b = (
                1 if (straddling_flags is not None and straddling_flags[ent] != 0)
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
def _omg_swap_raw_sub(
    a: Int, b: Int, ws_row: Arr[Fin[_n_raw_d], np.int64],
    ws_col: Arr[Fin[_n_raw_d], np.int32], ws_v0: Arr[Fin[_n_raw_d], Real],
    ws_v1: Arr[Fin[_n_raw_d], Real], ws_v2: Arr[Fin[_n_raw_d], Real],
) -> None:
    """Swap 5 parallel workspace entries at indices ``a`` and ``b``."""
    tr, tc, t0, t1, t2 = ws_row[a], ws_col[a], ws_v0[a], ws_v1[a], ws_v2[a]
    ws_row[a] = ws_row[b]
    ws_col[a] = ws_col[b]
    ws_v0[a] = ws_v0[b]
    ws_v1[a] = ws_v1[b]
    ws_v2[a] = ws_v2[b]
    ws_row[b] = tr
    ws_col[b] = tc
    ws_v0[b] = t0
    ws_v1[b] = t1
    ws_v2[b] = t2


@kernel(non_polyhedral=True)
def _omg_heap_sift_sub(
    base: Int, root_in: Int, limit: Int,
    ws_row: Arr[Fin[_n_raw_d], np.int64], ws_col: Arr[Fin[_n_raw_d], np.int32],
    ws_v0: Arr[Fin[_n_raw_d], Real], ws_v1: Arr[Fin[_n_raw_d], Real],
    ws_v2: Arr[Fin[_n_raw_d], Real],
) -> None:
    """Sift down max-heap by lexicographic ``(row, col)`` key."""
    root = root_in
    while 2 * root + 1 < limit:
        ch, sw = 2 * root + 1, root
        r_sw, c_sw = ws_row[base + sw], ws_col[base + sw]
        r_ch, c_ch = ws_row[base + ch], ws_col[base + ch]
        if r_sw < r_ch or (r_sw == r_ch and c_sw < c_ch):
            sw, r_sw, c_sw = ch, r_ch, c_ch
        if ch + 1 < limit:
            r_c2, c_c2 = ws_row[base + ch + 1], ws_col[base + ch + 1]
            if r_sw < r_c2 or (r_sw == r_c2 and c_sw < c_c2):
                sw = ch + 1
        if sw == root:
            break
        _omg_swap_raw_sub(
            base + root, base + sw, ws_row, ws_col, ws_v0, ws_v1, ws_v2,
        )
        root = sw


@kernel(non_polyhedral=True)
def mg_extract_leaf_curl_csr_lir_kernel(
    phase: Int, same_pattern: Int,
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],
    perm: Arr[Fin[_n_nodes_d], np.int64],
    c0_ip: Arr[Fin[_n_c0_ip_d], np.int32], c0_ix: Arr[Fin[_n_c0_nz_d], np.int32],
    c0_dt: Arr[Fin[_n_c0_nz_d], Real], c1_ip: Arr[Fin[_n_c0_ip_d], np.int32],
    c1_ix: Arr[Fin[_n_c1_nz_d], np.int32], c1_dt: Arr[Fin[_n_c1_nz_d], Real],
    c2_ip: Arr[Fin[_n_c0_ip_d], np.int32], c2_ix: Arr[Fin[_n_c2_nz_d], np.int32],
    c2_dt: Arr[Fin[_n_c2_nz_d], Real], raw_offsets: Arr[Fin[_n_leaves_d], np.int64],
    ws_row: Arr[Fin[_n_raw_d], np.int64], ws_col: Arr[Fin[_n_raw_d], np.int32],
    ws_v0: Arr[Fin[_n_raw_d], Real], ws_v1: Arr[Fin[_n_raw_d], Real],
    ws_v2: Arr[Fin[_n_raw_d], Real], aq_starts: Arr[Fin[_n_leaves_d], np.int64],
    nnz_starts: Arr[Fin[_n_leaves_d], np.int64],
    out_aq_idx: Arr[Fin[_n_out_aq_d], np.int64] | None = None,
    out_row_counts: Arr[Fin[_n_out_aq_d], np.int64] | None = None,
    out_col_idx: Arr[Fin[_n_out_nz_d], np.int32] | None = None,
    out_v0: Arr[Fin[_n_out_nz_d], Real] | None = None,
    out_v1: Arr[Fin[_n_out_nz_d], Real] | None = None,
    out_v2: Arr[Fin[_n_out_nz_d], Real] | None = None,
) -> None:
    """Pure-Loopty 2-phase heapsort-merge leaf surface-curl CSR extractor."""
    for b in Fin[_n_leaves_d]:
        s0, base, pos = leaf_starts[b], raw_offsets[b], 0
        for j in range(leaf_ends[b] - s0):
            gc = perm[s0 + j]
            for p in csr_segment_for(c0_ip, gc):
                k = base + pos
                ws_row[k] = c0_ix[p]
                ws_col[k] = j
                ws_v0[k] = c0_dt[p]
                ws_v1[k] = c1_dt[p] if same_pattern != 0 else 0.0
                ws_v2[k] = c2_dt[p] if same_pattern != 0 else 0.0
                pos += 1
            if same_pattern == 0:
                for p in csr_segment_for(c1_ip, gc):
                    k = base + pos
                    ws_row[k] = c1_ix[p]
                    ws_col[k] = j
                    ws_v0[k] = 0.0
                    ws_v1[k] = c1_dt[p]
                    ws_v2[k] = 0.0
                    pos += 1
                for p in csr_segment_for(c2_ip, gc):
                    k = base + pos
                    ws_row[k] = c2_ix[p]
                    ws_col[k] = j
                    ws_v0[k] = 0.0
                    ws_v1[k] = 0.0
                    ws_v2[k] = c2_dt[p]
                    pos += 1
        if pos == 0:
            if phase == 0:
                aq_starts[b] = 0
                nnz_starts[b] = 0
            continue
        si = (pos - 2) // 2
        while si >= 0:
            _omg_heap_sift_sub(base, si, pos, ws_row, ws_col, ws_v0, ws_v1, ws_v2)
            si -= 1
        ei = pos - 1
        while ei > 0:
            _omg_swap_raw_sub(base + ei, base, ws_row, ws_col, ws_v0, ws_v1, ws_v2)
            _omg_heap_sift_sub(base, 0, ei, ws_row, ws_col, ws_v0, ws_v1, ws_v2)
            ei -= 1
        nu, nr, pr, i = 0, 0, -1, 0
        qb = aq_starts[b] if phase == 1 else 0
        zb = nnz_starts[b] if phase == 1 else 0
        while i < pos:
            k = base + i
            rid, cid, a0, a1, a2 = (
                ws_row[k], ws_col[k], ws_v0[k], ws_v1[k], ws_v2[k],
            )
            i += 1
            while i < pos and ws_row[base + i] == rid and ws_col[base + i] == cid:
                k2 = base + i
                a0, a1, a2, i = a0 + ws_v0[k2], a1 + ws_v1[k2], a2 + ws_v2[k2], i + 1
            if a0 == 0.0 and a1 == 0.0 and a2 == 0.0:
                continue
            if rid != pr:
                if (
                    phase == 1 and out_aq_idx is not None
                    and out_row_counts is not None
                ):
                    out_aq_idx[qb + nr] = rid
                    out_row_counts[qb + nr] = 0
                pr, nr = rid, nr + 1
            if (
                phase == 1 and out_row_counts is not None
                and out_col_idx is not None and out_v0 is not None
                and out_v1 is not None and out_v2 is not None
            ):
                out_row_counts[qb + nr - 1] += 1
                out_col_idx[zb + nu] = cid
                out_v0[zb + nu] = a0
                out_v1[zb + nu] = a1
                out_v2[zb + nu] = a2
            nu += 1
        if phase == 0:
            aq_starts[b] = nr
            nnz_starts[b] = nu


@kernel(non_polyhedral=True)
def _mg_tri_near_pairs_core(
    family_code: Int, param: Real, mu: Real, nu: Real,
    a_inv: Arr[Fin[9], Real], aniso_pref: Real, k_tbl: Arr[Fin[68], Real],
    beta: _T_lir, gamma: _T_lir,
    pair_t: Arr[Fin[_n_pairs_d], np.int64], pair_s: Arr[Fin[_n_pairs_d], np.int64],
    tgt_xyz: Arr[Fin[_n_tri_t_d], Fin[_n_q_d], Fin[3], Real],
    hi_xyz: Arr[Fin[_n_tri_s_d], Fin[_n_hi_d], Fin[3], Real],
    hi_nrm: Arr[Fin[_n_tri_s_d], Fin[_n_hi_d], Fin[3], Real],
    hi_wts: Arr[Fin[_n_tri_s_d], Fin[_n_hi_d], Real],
    l_hi: Arr[Fin[_n_hi_d], Fin[_n_q_d], Real],
    out_flat: Arr[Fin[_n_out_d], _T_lir], is_vec: Const[bool], is_c: Const[bool],
) -> None:
    """Evaluate 3D scalar (real/complex) or vector triangle near-singular pairs."""
    bs = _n_q_d * (3 if is_vec else 1)
    usl, udl = (1 if abs(gamma) > 0.0 else 0), (1 if abs(beta) > 0.0 else 0)
    for p in Fin[_n_pairs_d]:
        g4 = local_scratch((4,), Real)
        k9 = local_scratch((9,), Real)
        ti, tj, base = pair_t[p], pair_s[p], p * bs * bs
        for z in range(bs * bs):
            out_flat[base + z] = 0.0
        for a in Fin[_n_q_d]:
            ax, ay, az = tgt_xyz[ti, a, 0], tgt_xyz[ti, a, 1], tgt_xyz[ti, a, 2]
            for h in Fin[_n_hi_d]:
                dx = ax - hi_xyz[tj, h, 0]
                dy = ay - hi_xyz[tj, h, 1]
                dz = az - hi_xyz[tj, h, 2]
                wv = hi_wts[tj, h]
                if is_vec:
                    _omg_eval_vec_greens_sub(
                        3, family_code, mu, nu, beta, gamma, dx, dy, dz,
                        hi_nrm[tj, h, 0], hi_nrm[tj, h, 1], hi_nrm[tj, h, 2], k9,
                    )
                    for ci in range(3):
                        ro = base + (3 * a + ci) * bs
                        k0, k1, k2 = (
                            k9[3 * ci] * wv, k9[3 * ci + 1] * wv,
                            k9[3 * ci + 2] * wv,
                        )
                        for b in Fin[_n_q_d]:
                            lb = l_hi[h, b]
                            out_flat[ro + 3 * b] += k0 * lb
                            out_flat[ro + 3 * b + 1] += k1 * lb
                            out_flat[ro + 3 * b + 2] += k2 * lb
                else:
                    _omg_eval_scalar_greens_sub(
                        3, family_code, param, dx, dy, dz,
                        a_inv, aniso_pref, k_tbl, g4,
                    )
                    dn = (
                        dx * hi_nrm[tj, h, 0] + dy * hi_nrm[tj, h, 1]
                        + dz * hi_nrm[tj, h, 2]
                    )
                    val = complex(0.0, 0.0) if is_c else 0.0
                    if usl != 0:
                        val += gamma * (complex(g4[0], g4[1]) if is_c else g4[0])
                    if udl != 0:
                        val += beta * (complex(g4[2], g4[3]) if is_c else g4[2]) * dn
                    kv, ro = val * wv, base + a * _n_q_d
                    for b in Fin[_n_q_d]:
                        out_flat[ro + b] += kv * l_hi[h, b]


mg_eval_tri_near_pairs_lir_kernel = _mg_tri_near_pairs_core.specialize(is_vec=False)
mg_eval_tri_near_pairs_lir_kernel.__name__ = "mg_eval_tri_near_pairs_lir_kernel"
mg_eval_vec_tri_near_pairs_lir_kernel = _mg_tri_near_pairs_core.specialize(
    is_vec=True, is_c=False, T_lir=np.dtype("<f8"),
)
mg_eval_vec_tri_near_pairs_lir_kernel.__name__ = (
    "mg_eval_vec_tri_near_pairs_lir_kernel"
)


@kernel(non_polyhedral=True)
def mg_eval_maue_pairs_lir_kernel(
    pair_t: Arr[Fin[_n_pairs_d], np.int64], pair_s: Arr[Fin[_n_pairs_d], np.int64],
    t_xyz: Arr[Fin[_n_tri_t_d], Fin[_n_qt_d], Fin[3], Real],
    t_curl: Arr[Fin[_n_tri_t_d], Fin[_n_qt_d], Fin[_n_loc_d], Fin[3], Real],
    s_xyz: Arr[Fin[_n_tri_s_d], Fin[_n_qs_d], Fin[3], Real],
    s_curl: Arr[Fin[_n_tri_s_d], Fin[_n_qs_d], Fin[_n_loc_d], Fin[3], Real],
    out_blocks: Arr[Fin[_n_pairs_d], Fin[_n_loc_d], Fin[_n_loc_d], Real],
) -> None:
    """Evaluate hypersingular Maue curl-curl triangle pair blocks."""
    inv_4pi = 1.0 / (4.0 * 3.14159265358979323846)
    for p in Fin[_n_pairs_d]:
        ti, tj = pair_t[p], pair_s[p]
        for a in Fin[_n_loc_d]:
            for b in Fin[_n_loc_d]:
                out_blocks[p, a, b] = 0.0
        for iq in Fin[_n_qt_d]:
            ax, ay, az = t_xyz[ti, iq, 0], t_xyz[ti, iq, 1], t_xyz[ti, iq, 2]
            for jq in Fin[_n_qs_d]:
                dx = ax - s_xyz[tj, jq, 0]
                dy = ay - s_xyz[tj, jq, 1]
                dz = az - s_xyz[tj, jq, 2]
                r2 = dx * dx + dy * dy + dz * dz
                if r2 <= 1e-28:
                    continue
                g = inv_4pi / math.sqrt(r2)
                for a in Fin[_n_loc_d]:
                    c0, c1, c2 = (
                        t_curl[ti, iq, a, 0] * g, t_curl[ti, iq, a, 1] * g,
                        t_curl[ti, iq, a, 2] * g,
                    )
                    for b in Fin[_n_loc_d]:
                        out_blocks[p, a, b] += (
                            c0 * s_curl[tj, jq, b, 0] + c1 * s_curl[tj, jq, b, 1]
                            + c2 * s_curl[tj, jq, b, 2]
                        )


@kernel(non_polyhedral=True)
def mg_eval_vec_leaf_pairs_lir_kernel(
    dim: Int, vec_family: Int, mu: Real, nu: Real, beta: Real, gamma: Real,
    use_weight_scaling: Int, r1_n_comp: Int, r1_alpha: Real,
    pair_tgt: Arr[Fin[_n_pairs_d], np.int64],
    pair_src: Arr[Fin[_n_pairs_d], np.int64],
    leaf_starts: Arr[Fin[_n_leaves_d], np.int64],
    leaf_ends: Arr[Fin[_n_leaves_d], np.int64],
    xyz_p: Arr[Fin[_n_nodes_d], Fin[_dim_d], Real],
    nrm_p: Arr[Fin[_n_nodes_d], Fin[_dim_d], Real],
    w_p: Arr[Fin[_n_nodes_d], Real], sw_p: Arr[Fin[_n_nodes_d], Real],
    isw_p: Arr[Fin[_n_nodes_d], Real], r1_vecs_p: Arr[Fin[_n_r1_d], Real],
    n_fine_dofs: Int, out_offsets: Arr[Fin[_n_pairs_d], np.int64],
    out_flat: Arr[Fin[_n_out_d], Real],
) -> None:
    """Evaluate 2D/3D Stokes/Navier vector leaf-pair blocks into ``out_flat``."""
    for kp in Fin[_n_pairs_d]:
        k9 = local_scratch((9,), Real)
        bt, bs = pair_tgt[kp], pair_src[kp]
        s0t, s0s = leaf_starts[bt], leaf_starts[bs]
        nt, ns = leaf_ends[bt] - s0t, leaf_ends[bs] - s0s
        ntd, nsd, mo = dim * nt, dim * ns, out_offsets[kp]
        for i in range(nt):
            gi = s0t + i
            ax, ay = xyz_p[gi, 0], xyz_p[gi, 1]
            az = xyz_p[gi, 2] if dim == 3 else 0.0
            swt = sw_p[gi] if use_weight_scaling != 0 else 1.0
            for j in range(ns):
                gj = s0s + j
                dz = (az - xyz_p[gj, 2]) if dim == 3 else 0.0
                nz = nrm_p[gj, 2] if dim == 3 else 0.0
                _omg_eval_vec_greens_sub(
                    dim, vec_family, mu, nu, beta, gamma,
                    ax - xyz_p[gj, 0], ay - xyz_p[gj, 1], dz,
                    nrm_p[gj, 0], nrm_p[gj, 1], nz, k9,
                )
                fac = w_p[gj] * (
                    (swt * isw_p[gj]) if use_weight_scaling != 0 else 1.0
                )
                for ci in range(dim):
                    ro = mo + (dim * i + ci) * nsd + dim * j
                    for cj in range(dim):
                        out_flat[ro + cj] = k9[dim * ci + cj] * fac
        if r1_n_comp > 0 and r1_alpha != 0.0:
            d0t, d0s = dim * s0t, dim * s0s
            for k in range(r1_n_comp):
                vk = k * n_fine_dofs
                for rt in range(ntd):
                    swt = (
                        sw_p[s0t + (rt // dim)] if use_weight_scaling != 0 else 1.0
                    )
                    vtr = r1_alpha * r1_vecs_p[vk + d0t + rt] * swt
                    mro = mo + rt * nsd
                    for cs in range(nsd):
                        sws = (
                            sw_p[s0s + (cs // dim)]
                            if use_weight_scaling != 0 else 1.0
                        )
                        out_flat[mro + cs] += vtr * r1_vecs_p[vk + d0s + cs] * sws


@kernel(non_polyhedral=True)
def mg_eval_list2_scalar_lir_kernel(
    dim: Int, family_code: Int, param: Real, a_inv: Arr[Fin[9], Real],
    aniso_pref: Real, k_tbl: Arr[Fin[68], Real], beta: _T_lir, gamma: _T_lir,
    use_hyper: Int, r1_n_comp: Int, r1_alpha: Real, has_rev_pair: Int,
    pair_start: Int, n_chunk: Int,
    tgt_idx: Arr[Fin[_n_pairs_d], np.int64], src_idx: Arr[Fin[_n_pairs_d], np.int64],
    rev_pair_idx: Arr[Fin[_n_rev_d], np.int64],
    skel_coords: Arr[Fin[_n_box_d], Fin[_s_pad_d], Fin[_dim_d], Real],
    mono_tgt: Arr[Fin[_n_box_d], Fin[_r_pad_d], Fin[_s_pad_d], Real],
    mono_src: Arr[Fin[_n_box_d], Fin[_r_pad_d], Fin[_s_pad_d], _T_lir],
    dip_src: Arr[Fin[_n_m_dip_d], _T_lir], curl_m: Arr[Fin[_n_m_curl_d], _T_lir],
    r1_vecs: Arr[Fin[_n_r1v_d], Real], k_sl_ws: Arr[Fin[_n_ws_ksl_d], _T_lir],
    dl_f_ws: Arr[Fin[_n_ws_dlf_d], _T_lir], tr_ws: Arr[Fin[_n_ws_tr_d], _T_lir],
    out_blocks: Arr[Fin[_n_pairs_d], Fin[_r_pad_d], Fin[_r_pad_d], _T_lir],
    is_c: Const[bool],
) -> None:
    """Evaluate 2D/3D real or complex scalar List-2 skeleton interaction blocks."""
    usl, udl = (1 if abs(gamma) > 0.0 else 0), (1 if abs(beta) > 0.0 else 0)
    sp2, rs = _s_pad_d * _s_pad_d, _r_pad_d * _s_pad_d
    for loc_p in range(n_chunk):
        g4 = local_scratch((4,), Real)
        kp = pair_start + loc_p
        bt, bs = tgt_idx[kp], src_idx[kp]
        rkp = rev_pair_idx[kp] if has_rev_pair != 0 else -1
        if rkp >= 0 and bt > bs:
            continue
        for r in Fin[_r_pad_d]:
            for c in Fin[_r_pad_d]:
                out_blocks[kp, r, c] = 0.0
        kb, tb = loc_p * sp2, loc_p * _s_pad_d
        if usl != 0 or use_hyper != 0 or udl != 0:
            for ii in Fin[_s_pad_d]:
                x0, x1 = skel_coords[bt, ii, 0], skel_coords[bt, ii, 1]
                x2 = skel_coords[bt, ii, 2] if dim == 3 else 0.0
                for jj in Fin[_s_pad_d]:
                    dz = (x2 - skel_coords[bs, jj, 2]) if dim == 3 else 0.0
                    _omg_eval_scalar_greens_sub(
                        dim, family_code, param, x0 - skel_coords[bs, jj, 0],
                        x1 - skel_coords[bs, jj, 1], dz,
                        a_inv, aniso_pref, k_tbl, g4,
                    )
                    oij = kb + ii * _s_pad_d + jj
                    if usl != 0 or use_hyper != 0:
                        k_sl_ws[oij] = complex(g4[0], g4[1]) if is_c else g4[0]
                    if udl != 0:
                        dl_f_ws[oij] = complex(g4[2], g4[3]) if is_c else g4[2]
        if usl != 0:
            for r in Fin[_r_pad_d]:
                for jj in Fin[_s_pad_d]:
                    tr_ws[tb + jj] = 0.0
                for ii in Fin[_s_pad_d]:
                    mv = mono_tgt[bt, r, ii]
                    if mv != 0.0:
                        kr = kb + ii * _s_pad_d
                        for jj in Fin[_s_pad_d]:
                            tr_ws[tb + jj] += mv * k_sl_ws[kr + jj]
                for c in Fin[_r_pad_d]:
                    acc = gamma * 0.0
                    for jj in Fin[_s_pad_d]:
                        acc += tr_ws[tb + jj] * mono_src[bs, c, jj]
                    out_blocks[kp, r, c] += gamma * acc
        if use_hyper != 0:
            for a in range(dim):
                ot, os_ = (bt * dim + a) * rs, (bs * dim + a) * rs
                for r in Fin[_r_pad_d]:
                    for jj in Fin[_s_pad_d]:
                        tr_ws[tb + jj] = 0.0
                    for ii in Fin[_s_pad_d]:
                        cmv = curl_m[ot + r * _s_pad_d + ii]
                        if abs(cmv) != 0.0:
                            kr = kb + ii * _s_pad_d
                            for jj in Fin[_s_pad_d]:
                                tr_ws[tb + jj] += cmv * k_sl_ws[kr + jj]
                    for c in Fin[_r_pad_d]:
                        ah, cr = gamma * 0.0, os_ + c * _s_pad_d
                        for jj in Fin[_s_pad_d]:
                            ah += tr_ws[tb + jj] * curl_m[cr + jj]
                        out_blocks[kp, r, c] += ah
        if udl != 0:
            for a in range(dim):
                ods = (bs * dim + a) * rs
                for r in Fin[_r_pad_d]:
                    for jj in Fin[_s_pad_d]:
                        tr_ws[tb + jj] = 0.0
                    for ii in Fin[_s_pad_d]:
                        mv = mono_tgt[bt, r, ii]
                        if mv != 0.0:
                            xa, kr = skel_coords[bt, ii, a], kb + ii * _s_pad_d
                            for jj in Fin[_s_pad_d]:
                                tr_ws[tb + jj] += (
                                    mv * (xa - skel_coords[bs, jj, a])
                                    * dl_f_ws[kr + jj]
                                )
                    for c in Fin[_r_pad_d]:
                        ad, dr = beta * 0.0, ods + c * _s_pad_d
                        for jj in Fin[_s_pad_d]:
                            ad += tr_ws[tb + jj] * dip_src[dr + jj]
                        out_blocks[kp, r, c] += beta * ad
        if r1_n_comp > 0 and r1_alpha != 0.0:
            r1s = r1_n_comp * _r_pad_d
            for k in range(r1_n_comp):
                vtk, vsk = bt * r1s + k * _r_pad_d, bs * r1s + k * _r_pad_d
                for r in Fin[_r_pad_d]:
                    vtr = r1_alpha * r1_vecs[vtk + r]
                    for c in Fin[_r_pad_d]:
                        out_blocks[kp, r, c] += vtr * r1_vecs[vsk + c]
        if rkp >= 0 and bt < bs:
            for r in Fin[_r_pad_d]:
                for c in Fin[_r_pad_d]:
                    out_blocks[rkp, c, r] = out_blocks[kp, r, c]


@kernel(non_polyhedral=True)
def mg_eval_list2_vec_lir_kernel(
    dim: Int, vec_family: Int, mu: Real, nu: Real, beta: Real, gamma: Real,
    use_vec_m: Int, r1_n_comp: Int, r1_alpha: Real, pair_start: Int, n_chunk: Int,
    tgt_idx: Arr[Fin[_n_pairs_d], np.int64], src_idx: Arr[Fin[_n_pairs_d], np.int64],
    skel_coords: Arr[Fin[_n_box_d], Fin[_s_pad_d], Fin[_dim_d], Real],
    mono_sc_tgt: Arr[Fin[_n_box_d], Fin[_r_sc_d], Fin[_s_pad_d], Real],
    mono_sc_src: Arr[Fin[_n_box_d], Fin[_r_sc_d], Fin[_s_pad_d], Real],
    dip_sc_src: Arr[Fin[_n_m_dip_d], Real], vec_mono_tgt: Arr[Fin[_n_m_vmt_d], Real],
    vec_mono_src: Arr[Fin[_n_m_vms_d], Real], r1_vecs: Arr[Fin[_n_r1v_d], Real],
    k_sl_ws: Arr[Fin[_n_ws_ksl_d], Real], tmp_ws: Arr[Fin[_n_ws_vec_d], Real],
    g_dl_ws: Arr[Fin[_n_ws_gdl_d], Real],
    out_blocks: Arr[Fin[_n_pairs_d], Fin[_r_vec_d], Fin[_r_vec_d], Real],
) -> None:
    """Evaluate 2D/3D Stokes/Navier vector List-2 skeleton interaction blocks."""
    d2, sp2, gs = dim * dim, _s_pad_d * _s_pad_d, _s_pad_d * _r_sc_d
    rs_sc, rs_v, srv = _r_sc_d * _s_pad_d, _r_vec_d * _s_pad_d, _s_pad_d * _r_vec_d
    for loc_p in range(n_chunk):
        k9 = local_scratch((9,), Real)
        dv = local_scratch((3,), Real)
        kp = pair_start + loc_p
        bt, bs = tgt_idx[kp], src_idx[kp]
        for r in Fin[_r_vec_d]:
            for c in Fin[_r_vec_d]:
                out_blocks[kp, r, c] = 0.0
        kb = loc_p * sp2 * d2
        if gamma != 0.0:
            for ii in Fin[_s_pad_d]:
                ax, ay = skel_coords[bt, ii, 0], skel_coords[bt, ii, 1]
                az = skel_coords[bt, ii, 2] if dim == 3 else 0.0
                for jj in Fin[_s_pad_d]:
                    dz = (az - skel_coords[bs, jj, 2]) if dim == 3 else 0.0
                    _omg_eval_vec_greens_sub(
                        dim, vec_family, mu, nu, 0.0, gamma,
                        ax - skel_coords[bs, jj, 0], ay - skel_coords[bs, jj, 1],
                        dz, 0.0, 0.0, 0.0, k9,
                    )
                    ok = kb + (ii * _s_pad_d + jj) * d2
                    for q in range(d2):
                        k_sl_ws[ok + q] = k9[q]
            if use_vec_m != 0:
                tb, vmtb, vmsb = loc_p * srv, bt * dim * rs_v, bs * dim * rs_v
                for ci in range(dim):
                    for z in range(srv):
                        tmp_ws[tb + z] = 0.0
                    for ii in Fin[_s_pad_d]:
                        tro = tb + ii * _r_vec_d
                        for jj in Fin[_s_pad_d]:
                            ok = kb + (ii * _s_pad_d + jj) * d2
                            for cj in range(dim):
                                kc, vc = (
                                    k_sl_ws[ok + dim * ci + cj],
                                    vmsb + cj * rs_v + jj,
                                )
                                for c in Fin[_r_vec_d]:
                                    tmp_ws[tro + c] += (
                                        kc * vec_mono_src[vc + c * _s_pad_d]
                                    )
                    mtc = vmtb + ci * rs_v
                    for r in Fin[_r_vec_d]:
                        for ii in Fin[_s_pad_d]:
                            mv = vec_mono_tgt[mtc + r * _s_pad_d + ii]
                            if mv != 0.0:
                                tro = tb + ii * _r_vec_d
                                for c in Fin[_r_vec_d]:
                                    out_blocks[kp, r, c] += mv * tmp_ws[tro + c]
            else:
                tb = loc_p * _s_pad_d
                for ci in range(dim):
                    for cj in range(dim):
                        kij = dim * ci + cj
                        for r in Fin[_r_sc_d]:
                            for jj in Fin[_s_pad_d]:
                                tmp_ws[tb + jj] = 0.0
                            for ii in Fin[_s_pad_d]:
                                mv = mono_sc_tgt[bt, r, ii]
                                if mv != 0.0:
                                    ko = kb + ii * _s_pad_d * d2 + kij
                                    for jj in Fin[_s_pad_d]:
                                        tmp_ws[tb + jj] += (
                                            mv * k_sl_ws[ko + jj * d2]
                                        )
                            ro = dim * r + ci
                            for c in Fin[_r_sc_d]:
                                acc = 0.0
                                for jj in Fin[_s_pad_d]:
                                    acc += tmp_ws[tb + jj] * mono_sc_src[bs, c, jj]
                                out_blocks[kp, ro, dim * c + cj] += acc
        if beta != 0.0:
            gb = loc_p * d2 * gs
            for z in range(d2 * gs):
                g_dl_ws[gb + z] = 0.0
            for ii in Fin[_s_pad_d]:
                ax, ay = skel_coords[bt, ii, 0], skel_coords[bt, ii, 1]
                az = skel_coords[bt, ii, 2] if dim == 3 else 0.0
                for jj in Fin[_s_pad_d]:
                    dx = ax - skel_coords[bs, jj, 0]
                    dy = ay - skel_coords[bs, jj, 1]
                    dz = (az - skel_coords[bs, jj, 2]) if dim == 3 else 0.0
                    for c in Fin[_r_sc_d]:
                        co = c * _s_pad_d + jj
                        dv[0] = dip_sc_src[(bs * dim) * rs_sc + co]
                        dv[1] = dip_sc_src[(bs * dim + 1) * rs_sc + co]
                        dv[2] = (
                            dip_sc_src[(bs * dim + 2) * rs_sc + co]
                            if dim == 3 else 0.0
                        )
                        _omg_eval_vec_greens_sub(
                            dim, vec_family, mu, nu, beta, 0.0,
                            dx, dy, dz, dv[0], dv[1], dv[2], k9,
                        )
                        ic = ii * _r_sc_d + c
                        for q in range(d2):
                            g_dl_ws[gb + q * gs + ic] += k9[q]
            for ci in range(dim):
                for cj in range(dim):
                    gij = gb + (dim * ci + cj) * gs
                    for r in Fin[_r_sc_d]:
                        ro = dim * r + ci
                        for ii in Fin[_s_pad_d]:
                            mv = mono_sc_tgt[bt, r, ii]
                            if mv != 0.0:
                                gro = gij + ii * _r_sc_d
                                for c in Fin[_r_sc_d]:
                                    out_blocks[kp, ro, dim * c + cj] += (
                                        mv * g_dl_ws[gro + c]
                                    )
        if r1_n_comp > 0 and r1_alpha != 0.0:
            r1s = r1_n_comp * _r_vec_d
            for k in range(r1_n_comp):
                vtk, vsk = bt * r1s + k * _r_vec_d, bs * r1s + k * _r_vec_d
                for r in Fin[_r_vec_d]:
                    vtr = r1_alpha * r1_vecs[vtk + r]
                    for c in Fin[_r_vec_d]:
                        out_blocks[kp, r, c] += vtr * r1_vecs[vsk + c]
