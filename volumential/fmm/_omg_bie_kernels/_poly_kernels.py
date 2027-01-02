# SPDX-License-Identifier: MIT
# pyright: reportInvalidTypeArguments=false, reportInvalidTypeForm=false
"""Multi-target polyhedral Loopty ``@kernel`` operators for octree BIE multigrid."""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import numpy as np
from loopty import (
    Arr,
    Const,
    Distinct,
    DType,
    Fin,
    Ragged,
    Real,
    Rows,
    Schedule,
    dims,
    kernel,
    let,
    reduce_sum,
)
from loopty.math import log, sqrt
from loopty.runtime import set_num_threads as _loopty_set_num_threads

from volumential._runtime.native_c_backend import (
    NativeCKernel,
    compile_native_c_kernel,
)
from volumential.fmm._bie_common.dispatch import (
    DUMMY_F64 as _DUMMY_F64,
    DUMMY_I32 as _DUMMY_I32,
    DUMMY_I64 as _DUMMY_I64,
)


(
    _n_box, _n_cbox, _n_verts, _n_unsplit, _n_bm, _n_pairs, _n_blk, _n_blk2,
    _n_p, _n_c, _n_g, _n_q, _n_nodes, _k_ch, _r_pad, _r_row, _r_col, _r_p,
    _r_c, _s_pad, _v_dim,
) = dims(
    "n_box n_cbox n_verts n_unsplit n_bm n_pairs n_blk n_blk2 "
    "n_p n_c n_g n_q n_nodes k_ch r_pad r_row r_col r_p r_c s_pad v_dim"
)
_rag_l1, _rag_l2, _rag_bsr = Ragged("omg_l1"), Ragged("omg_l2"), Ragged("omg_bsr")
_rag_v2b, _rag_grp = Ragged("omg_v2b"), Ragged("omg_grp")
_rag_curl, _rag_vl2 = Ragged("omg_curl"), Ragged("omg_vl2")
_T_omg = DType("T_omg", default=Real, kind="real_or_complex")
_DUMMY_I8: np.ndarray = np.zeros(1, dtype=np.int8)


@kernel
def mg_modal_to_skel_kernel(
    m_arr: Arr[Fin[_n_box], Fin[_r_pad], Fin[_s_pad], _T_omg],
    u_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],
    q_skel: Arr[Fin[_n_box], Fin[_s_pad], _T_omg],
):
    """Map box modal coefficients ``u_box`` to skeleton charges ``q_skel``."""
    for b in q_skel.dom:
        for s in q_skel.dom[0]:
            q_skel[b, s] = reduce_sum(
                m_arr[b, r, s] * u_box[b, r] for r in u_box.dom[0]
            )


@kernel
def mg_skel_to_modal_add_kernel(
    m_arr: Arr[Fin[_n_box], Fin[_r_pad], Fin[_s_pad], _T_omg],
    loc_skel: Arr[Fin[_n_box], Fin[_s_pad], _T_omg], scale: _T_omg,
    y_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],
):
    """Accumulate scaled skeleton locals ``loc_skel`` into box modes ``y_box``."""
    for b in y_box.dom:
        for r in y_box.dom[0]:
            y_box[b, r] += scale * reduce_sum(
                m_arr[b, r, s] * loc_skel[b, s] for s in loc_skel.dom[0]
            )


@kernel
def mg_hat_gather_kernel(
    safe_vid: Arr[Fin[_n_box], Fin[_r_pad], Fin[_n_verts]],
    valid_mask: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],
    u_vert: Arr[Fin[_n_verts], _T_omg],
    u_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],
):
    """Gather vertex-space trilinear-hat values into padded box slots."""
    for b in u_box.dom:
        for m in u_box.dom[0]:
            u_box[b, m] = valid_mask[b, m] * u_vert[let(safe_vid[b, m])]


@kernel
def mg_hat_scatter_add_csr_kernel(
    v2b_idx: Arr[Fin[_n_verts], _rag_v2b, Fin[_n_bm]],
    y_box_flat: Arr[Fin[_n_bm], _T_omg], y_vert: Arr[Fin[_n_verts], _T_omg],
):
    """Lock-free parallel vertex gather-sum replacing box-to-vertex scatter-add."""
    for v in y_vert.dom:
        y_vert[v] = reduce_sum(y_box_flat[v2b_idx[v, e]] for e in v2b_idx.dom[v])


@kernel
def mg_apply_vertex_sheet_unsplit_kernel(
    unsplit_idx: Arr[Fin[_n_unsplit], Distinct[Fin[_n_verts]]],
    unsplit_diag_inv: Arr[Fin[_n_unsplit], _T_omg], omega: _T_omg,
    rhs: Arr[Fin[_n_verts], _T_omg], out: Arr[Fin[_n_verts], _T_omg],
):
    """Apply damped diagonal Jacobi smoothing on all unsplit hat vertices."""
    for i in unsplit_idx.dom:
        v = let(unsplit_idx[i])
        out[v] = omega * unsplit_diag_inv[i] * rhs[v]


@kernel
def mg_symmetrize_box_pairs_kernel(
    rev_idx: Arr[Fin[_n_pairs], Fin[_n_pairs]],
    blocks_in: Arr[Fin[_n_pairs], Fin[_r_pad], Fin[_r_pad], _T_omg],
    blocks_out: Arr[Fin[_n_pairs], Fin[_r_pad], Fin[_r_pad], _T_omg],
):
    """Enforce exact pairwise symmetry ``0.5 * (B_{ts} + B_{st}^T)``."""
    for kp in blocks_out.dom:
        rk = let(rev_idx[kp])
        for r in blocks_out.dom[0]:
            for c in blocks_out.dom[0, 0]:
                blocks_out[kp, r, c] = 0.5 * (
                    blocks_in[kp, r, c] + blocks_in[rk, c, r]
                )


@kernel
def mg_apply_box_l1_kernel(
    l1_col: Arr[Fin[_n_box], _rag_l1, Fin[_n_box]],
    l1_blk: Arr[Fin[_n_box], _rag_l1, Fin[_n_blk]],
    l1_data: Arr[Fin[_n_blk], Fin[_r_pad], Fin[_r_pad], _T_omg],
    u_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],
    y_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],
):
    """Apply coarse-level List-1 BSR operator ``y_box = L1 @ u_box``."""
    for b in y_box.dom:
        for r in y_box.dom[0]:
            y_box[b, r] = 0.0
        for p in l1_col.dom[b]:
            bs, bi = let(l1_col[b, p]), let(l1_blk[b, p])
            for r in y_box.dom[0]:
                y_box[b, r] += reduce_sum(
                    l1_data[bi, r, c] * u_box[bs, c] for c in u_box.dom[0]
                )


@kernel
def mg_apply_box_l12_kernel(
    l1_col: Arr[Fin[_n_box], _rag_l1, Fin[_n_box]],
    l1_blk: Arr[Fin[_n_box], _rag_l1, Fin[_n_blk]],
    l1_data: Arr[Fin[_n_blk], Fin[_r_pad], Fin[_r_pad], _T_omg],
    l2_col: Arr[Fin[_n_box], _rag_l2, Fin[_n_box]],
    l2_blk: Arr[Fin[_n_box], _rag_l2, Fin[_n_blk2]],
    l2_data: Arr[Fin[_n_blk2], Fin[_r_pad], Fin[_r_pad], _T_omg],
    u_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],
    y_box: Arr[Fin[_n_box], Fin[_r_pad], _T_omg],
):
    """Apply fused coarse-level List-1 + List-2 BSR operator ``(L1 + L2) u``."""
    for b in y_box.dom:
        for r in y_box.dom[0]:
            y_box[b, r] = 0.0
        for p in l1_col.dom[b]:
            bs, bi = let(l1_col[b, p]), let(l1_blk[b, p])
            for r in y_box.dom[0]:
                y_box[b, r] += reduce_sum(
                    l1_data[bi, r, c] * u_box[bs, c] for c in u_box.dom[0]
                )
        for q in l2_col.dom[b]:
            bs2, bi2 = let(l2_col[b, q]), let(l2_blk[b, q])
            for r in y_box.dom[0]:
                y_box[b, r] += reduce_sum(
                    l2_data[bi2, r, c] * u_box[bs2, c] for c in u_box.dom[0]
                )


@kernel
def mg_apply_bsr_matvec_k_kernel(
    bsr_col: Arr[Fin[_n_box], _rag_bsr, Fin[_n_cbox]],
    bsr_blk: Arr[Fin[_n_box], _rag_bsr, Fin[_n_blk]],
    bsr_data: Arr[Fin[_n_blk], Fin[_r_row], Fin[_r_col], _T_omg],
    x_ch: Arr[Fin[_k_ch], Fin[_n_cbox], Fin[_r_col], _T_omg],
    y_ch: Arr[Fin[_k_ch], Fin[_n_box], Fin[_r_row], _T_omg], add_to_y: Const[bool],
):
    """Apply multi-channel BSR matvec across ``k_ch`` skeleton channels."""
    for b in bsr_col.dom:
        for ch in x_ch.dom:
            for r in y_ch.dom[0, 0]:
                if not add_to_y:
                    y_ch[ch, b, r] = 0.0
                for p in bsr_col.dom[b]:
                    bs, bi = let(bsr_col[b, p]), let(bsr_blk[b, p])
                    y_ch[ch, b, r] += reduce_sum(
                        bsr_data[bi, r, c] * x_ch[ch, bs, c]
                        for c in x_ch.dom[0, 0]
                    )


@kernel
def mg_galerkin_upward_stage1_kernel(
    ct_idx: Arr[Fin[_n_g], Fin[_n_c]], bk_idx: Arr[Fin[_n_g], Fin[_n_blk]],
    t_mat: Arr[Fin[_n_c], Fin[_r_p], Fin[_r_c], _T_omg],
    c_blks: Arr[Fin[_n_blk], Fin[_r_c], Fin[_r_c], _T_omg],
    tmp_out: Arr[Fin[_n_g], Fin[_r_p], Fin[_r_c], _T_omg],
):
    """Stage 1 of upward Galerkin projection: ``tmp[g] = T[ct[g]] @ C[bk[g]]``."""
    for g in tmp_out.dom:
        ct, bk = let(ct_idx[g]), let(bk_idx[g])
        for r in tmp_out.dom[0]:
            for j in tmp_out.dom[0, 0]:
                tmp_out[g, r, j] = reduce_sum(
                    t_mat[ct, r, k] * c_blks[bk, k, j] for k in c_blks.dom[0]
                )


@kernel
def mg_galerkin_upward_stage2_kernel(
    cs_idx: Arr[Fin[_n_p], _rag_grp, Fin[_n_c]],
    g_idx: Arr[Fin[_n_p], _rag_grp, Fin[_n_g]],
    tmp_in: Arr[Fin[_n_g], Fin[_r_p], Fin[_r_c], _T_omg],
    t_mat: Arr[Fin[_n_c], Fin[_r_p], Fin[_r_c], _T_omg],
    p_l1: Arr[Fin[_n_p], Fin[_r_p], Fin[_r_p], _T_omg],
):
    """Stage 2 of upward Galerkin projection: ``p_l1[p] += tmp[g] @ T[cs[g]]^T``."""
    for pidx in cs_idx.dom:
        for e in cs_idx.dom[pidx]:
            cs, gi = let(cs_idx[pidx, e]), let(g_idx[pidx, e])
            for r in p_l1.dom[0]:
                for c in p_l1.dom[0, 0]:
                    p_l1[pidx, r, c] += reduce_sum(
                        tmp_in[gi, r, j] * t_mat[cs, c, j]
                        for j in tmp_in.dom[0, 0]
                    )


@kernel
def mg_leaf_curl_spmm_kernel(
    c_col: Arr[Fin[_n_q], _rag_curl, Fin[_n_nodes]],
    c_v0: Arr[Fin[_n_q], _rag_curl, _T_omg],
    c_v1: Arr[Fin[_n_q], _rag_curl, _T_omg],
    c_v2: Arr[Fin[_n_q], _rag_curl, _T_omg],
    q_rows: Arr[Fin[_n_nodes], Fin[_r_pad], _T_omg],
    cp0: Arr[Fin[_n_q], Fin[_r_pad], _T_omg],
    cp1: Arr[Fin[_n_q], Fin[_r_pad], _T_omg],
    cp2: Arr[Fin[_n_q], Fin[_r_pad], _T_omg],
):
    """Fused 3-component sparse surface-curl SpMM over active quadrature rows."""
    for iq in cp0.dom:
        for c in cp0.dom[0]:
            cp0[iq, c], cp1[iq, c], cp2[iq, c] = 0.0, 0.0, 0.0
        for p in c_col.dom[iq]:
            col = let(c_col[iq, p])
            v0, v1, v2 = let(c_v0[iq, p]), let(c_v1[iq, p]), let(c_v2[iq, p])
            for c in cp0.dom[0]:
                qv = let(q_rows[col, c])
                cp0[iq, c] += v0 * qv
                cp1[iq, c] += v1 * qv
                cp2[iq, c] += v2 * qv


@kernel
def mg_apply_vec_list2_sl_kernel(
    l2_src: Arr[Fin[_n_box], _rag_vl2, Fin[_n_box]],
    skel_coords: Arr[Fin[_n_box], Fin[_s_pad], Fin[_v_dim], _T_omg],
    q_sl: Arr[Fin[_n_box], Fin[_v_dim], Fin[_s_pad], _T_omg],
    c_sl: _T_omg, kap: _T_omg,
    loc_skel: Arr[Fin[_n_box], Fin[_v_dim], Fin[_s_pad], _T_omg], dim: Const[int],
):
    """Matrix-free 2D/3D Stokeslet/Kelvinlet List-2 skeleton M2L contraction."""
    for bt in l2_src.dom:
        for st in skel_coords.dom[0]:
            for p in l2_src.dom[bt]:
                bs = let(l2_src[bt, p])
                for ss in skel_coords.dom[0]:
                    r2 = let(reduce_sum(
                        (skel_coords[bt, st, a] - skel_coords[bs, ss, a]) ** 2
                        for a in Fin.unrolled(dim)
                    ))
                    if r2 > 1e-28:
                        rf = let(reduce_sum(
                            (skel_coords[bt, st, a] - skel_coords[bs, ss, a])
                            * q_sl[bs, a, ss]
                            for a in Fin.unrolled(dim)
                        ) / r2)
                        fac = let(c_sl) if dim == 2 else let(c_sl / sqrt(r2))
                        kf = let(kap * (-0.5 * log(r2))) if dim == 2 else let(kap)
                        for a in Fin.unrolled(dim):
                            da = let(skel_coords[bt, st, a] - skel_coords[bs, ss, a])
                            loc_skel[bt, a, st] += fac * (
                                kf * q_sl[bs, a, ss] + da * rf
                            )


@kernel
def mg_apply_vec_list2_dl_kernel(
    l2_src: Arr[Fin[_n_box], _rag_vl2, Fin[_n_box]],
    skel_coords: Arr[Fin[_n_box], Fin[_s_pad], Fin[_v_dim], _T_omg],
    q_dl: Arr[Fin[_n_box], Fin[_v_dim], Fin[_v_dim], Fin[_s_pad], _T_omg],
    c_d3: _T_omg, c_om2: _T_omg,
    loc_skel: Arr[Fin[_n_box], Fin[_v_dim], Fin[_s_pad], _T_omg], dim: Const[int],
):
    """Matrix-free 2D/3D Stresslet/Navier-Traction List-2 skeleton M2L."""
    for bt in l2_src.dom:
        for st in skel_coords.dom[0]:
            for p in l2_src.dom[bt]:
                bs = let(l2_src[bt, p])
                for ss in skel_coords.dom[0]:
                    r2 = let(reduce_sum(
                        (skel_coords[bt, st, a] - skel_coords[bs, ss, a]) ** 2
                        for a in Fin.unrolled(dim)
                    ))
                    if r2 > 1e-28:
                        ir2 = let(1.0 / r2)
                        irp = let(ir2) if dim == 2 else let(ir2 / sqrt(r2))
                        dj = let(reduce_sum(
                            (skel_coords[bt, st, a] - skel_coords[bs, ss, a])
                            * (skel_coords[bt, st, b] - skel_coords[bs, ss, b])
                            * q_dl[bs, a, b, ss]
                            for a in Fin.unrolled(dim) for b in Fin.unrolled(dim)
                        ))
                        tq = let(reduce_sum(
                            q_dl[bs, a, a, ss] for a in Fin.unrolled(dim)
                        ))
                        f3, fom = let(c_d3 * irp * ir2 * dj), let(c_om2 * irp)
                        for a in Fin.unrolled(dim):
                            da = let(skel_coords[bt, st, a] - skel_coords[bs, ss, a])
                            rsa = let(reduce_sum(
                                (skel_coords[bt, st, b] - skel_coords[bs, ss, b])
                                * (q_dl[bs, a, b, ss] + q_dl[bs, b, a, ss])
                                for b in Fin.unrolled(dim)
                            ))
                            loc_skel[bt, a, st] += f3 * da + fom * (rsa - da * tq)


@kernel
def mg_apply_vec_far_direct_kernel(
    xyz: Arr[Fin[_n_nodes], Fin[_v_dim], _T_omg],
    nrm: Arr[Fin[_n_nodes], Fin[_v_dim], _T_omg],
    sw_vec: Arr[Fin[_n_nodes], Fin[_v_dim], _T_omg],
    c_sl: _T_omg, kap: _T_omg, c_d3: _T_omg, c_om2: _T_omg,
    out_vec: Arr[Fin[_n_nodes], Fin[_v_dim], _T_omg], dim: Const[int],
):
    """Direct O(N^2) 2D/3D Stokes / Navier elasticity boundary matvec."""
    for i in out_vec.dom:
        for a in Fin.unrolled(dim):
            out_vec[i, a] = 0.0
        for j in xyz.dom:
            r2 = let(reduce_sum(
                (xyz[i, a] - xyz[j, a]) ** 2 for a in Fin.unrolled(dim)
            ))
            if r2 > 1e-28:
                ir2 = let(1.0 / r2)
                rs = let(reduce_sum(
                    (xyz[i, a] - xyz[j, a]) * sw_vec[j, a]
                    for a in Fin.unrolled(dim)
                ))
                rn = let(reduce_sum(
                    (xyz[i, a] - xyz[j, a]) * nrm[j, a] for a in Fin.unrolled(dim)
                ))
                ns = let(reduce_sum(
                    nrm[j, a] * sw_vec[j, a] for a in Fin.unrolled(dim)
                ))
                ir = let(1.0) if dim == 2 else let(1.0 / sqrt(r2))
                irp = let(ir2) if dim == 2 else let(ir * ir2)
                fsl = let(c_sl) if dim == 2 else let(c_sl * ir)
                kf = let(kap * (-0.5 * log(r2))) if dim == 2 else let(kap)
                fd3, fom = let(c_d3 * rn * irp * ir2 * rs), let(c_om2 * irp)
                for a in Fin.unrolled(dim):
                    da = let(xyz[i, a] - xyz[j, a])
                    out_vec[i, a] += (
                        fsl * (kf * sw_vec[j, a] + da * rs * ir2) + fd3 * da
                        + fom * (rn * sw_vec[j, a] + nrm[j, a] * rs - da * ns)
                    )


_OMG_BIE_KERNELS: dict[str, Any] = {
    "modal_to_skel": mg_modal_to_skel_kernel,
    "skel_to_modal_add": mg_skel_to_modal_add_kernel,
    "hat_gather": mg_hat_gather_kernel,
    "hat_scatter_add_csr": mg_hat_scatter_add_csr_kernel,
    "vertex_sheet_unsplit": mg_apply_vertex_sheet_unsplit_kernel,
    "symmetrize_box_pairs": mg_symmetrize_box_pairs_kernel,
    "box_l1": mg_apply_box_l1_kernel, "box_l12": mg_apply_box_l12_kernel,
    "bsr_matvec_k": mg_apply_bsr_matvec_k_kernel,
    "galerkin_upward_stage1": mg_galerkin_upward_stage1_kernel,
    "galerkin_upward_stage2": mg_galerkin_upward_stage2_kernel,
    "leaf_curl_spmm": mg_leaf_curl_spmm_kernel,
    "vec_list2_sl": mg_apply_vec_list2_sl_kernel,
    "vec_list2_dl": mg_apply_vec_list2_dl_kernel,
    "vec_far_direct": mg_apply_vec_far_direct_kernel,
}
_DIM_KERNELS = frozenset({"vec_list2_sl", "vec_list2_dl", "vec_far_direct"})
_OUTER_LOOP_NAME: dict[str, str] = {
    "modal_to_skel": "b", "skel_to_modal_add": "b", "hat_gather": "b",
    "hat_scatter_add_csr": "v", "vertex_sheet_unsplit": "i",
    "symmetrize_box_pairs": "kp", "box_l1": "b", "box_l12": "b",
    "bsr_matvec_k": "b", "galerkin_upward_stage1": "g",
    "galerkin_upward_stage2": "pidx", "leaf_curl_spmm": "iq",
    "vec_list2_sl": "bt", "vec_list2_dl": "bt", "vec_far_direct": "i",
}


def _specialize_omg_bie_kernel(
    kind: str, dtype_str: str = "<f8", *, add_to_y: bool = False, dim: int = 3,
) -> Any:
    """Specialize one symbolic OMG-BIE ``@kernel`` for dtype, dim, and flags."""
    if kind not in _OMG_BIE_KERNELS:
        raise ValueError(f"Unknown OMG-BIE kernel kind: {kind!r}")
    kw: dict[str, Any] = {"T_omg": np.dtype(dtype_str)}
    if kind == "bsr_matvec_k":
        kw["add_to_y"] = bool(add_to_y)
    elif kind in _DIM_KERNELS:
        kw["dim"] = int(dim)
    return _OMG_BIE_KERNELS[kind].specialize(**kw)


def _apply_omg_bie_c_schedule(
    sched: Schedule, kind: str, *, parallel: bool, kern: Any | None = None,
    dim: int = 3,
) -> Schedule:
    """Apply checked CPU schedule (dim assumption, parallelism, host SIMD)."""
    if kind in _DIM_KERNELS and kern is not None:
        sched = sched.assume(kern.v_dim == int(dim))
    if parallel:
        sched = sched.parallel(sched.loop(_OUTER_LOOP_NAME[kind]))
    return sched.with_host_isa()


@lru_cache(maxsize=256)
def omg_bie_schedule(
    kind: str, dtype_str: str = "<f8", *, target: str = "c",
    parallel: bool = True, add_to_y: bool = False, dim: int = 3,
) -> Schedule:
    """Build a checked multi-target :class:`~loopty.Schedule` for OMG-BIE."""
    kern = _specialize_omg_bie_kernel(kind, dtype_str, add_to_y=add_to_y, dim=dim)
    sched = Schedule(kern, target=target)
    if target == "c":
        return _apply_omg_bie_c_schedule(
            sched, kind, parallel=parallel, kern=kern, dim=dim,
        )
    if kind in _DIM_KERNELS:
        sched = sched.assume(kern.v_dim == int(dim))
    return (
        sched.on_groups(sched.loop(_OUTER_LOOP_NAME[kind]), axis=0)
        if target == "opencl" else sched
    )


@lru_cache(maxsize=256)
def native_c_omg_bie_kernel(
    kind: str, dtype_str: str = "<f8", *, parallel: bool = True,
    add_to_y: bool = False, dim: int = 3,
) -> NativeCKernel:
    """Compile and cache one Native-C OMG-BIE Loopty kernel."""
    kern = _specialize_omg_bie_kernel(kind, dtype_str, add_to_y=add_to_y, dim=dim)
    return compile_native_c_kernel(
        kern,
        lambda s: _apply_omg_bie_c_schedule(
            s, kind, parallel=parallel, kern=kern, dim=dim,
        ),
    ).auto_checking_once()


def rows_view(values: np.ndarray, *, offsets: np.ndarray) -> Any:
    """Construct a :class:`loopty.Rows` ragged wrapper for CSR/BSR kernels."""
    return Rows(values, offsets=offsets)


def set_omg_omp_threads(n_threads: int) -> None:
    """Configure OpenMP thread count via :func:`loopty.runtime.set_num_threads`."""
    if n_threads > 0:
        _loopty_set_num_threads(int(n_threads))


_ = (_DUMMY_F64, _DUMMY_I32, _DUMMY_I64)
